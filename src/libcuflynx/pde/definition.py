'''
A 1D PDE definition (``<name>_pde.json``, ``schemas/pde_definition.schema.json``) read into SymPy.

:func:`load_pde_definition` validates the file against its schema, parses every expression with
the file's own names (a parameter called ``S`` or ``E`` stays a symbol, never SymPy's constant)
and checks what the schema cannot: that names are defined once and used where they are
available, that each field has one equation of the form ``c * Derivative(u, t) = rhs``, that
every free domain end has its boundary conditions, and that the membranes' CellML variables
exist. Fields are SymPy functions ``u(x, t)``; everything else is a plain symbol. Discretisers
read the returned :class:`PDEDefinition`.
'''

import ast
import json
import os
from dataclasses import dataclass, field as dc_field

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from libcuflynx.errors import CAInputError
from libcuflynx.schemas import PDE_DEFINITION_SCHEMA
from libcuflynx.schemas.validation import SchemaValidationError, validate

X, T = sp.symbols('x t', real=True)

#: SymPy functions an expression may call (Derivative is checked separately)
FUNCTIONS = ('Derivative', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh',
             'Abs', 'sign', 'Min', 'Max', 'Heaviside', 'Piecewise')
#: names an expression may use without defining them
CONSTANTS = {'pi': sp.pi}


@dataclass
class Domain:
    name: str
    length: sp.Expr
    parameters: dict  # name -> Expr, overriding the defaults on this domain


@dataclass
class BoundaryCondition:
    domain: str
    end: str  # 'start' or 'end'
    field: str
    type: str  # 'dirichlet' or 'neumann' (outward normal derivative)
    value: sp.Expr


@dataclass
class Region:
    domain: str
    start: sp.Expr
    stop: sp.Expr


@dataclass
class LocalTerm:
    name: str
    expression: sp.Expr
    regions: list


@dataclass
class Coupling:
    name: str
    expression: sp.Expr
    source_domain: str
    source_x: sp.Expr
    targets: list
    delay: sp.Expr


@dataclass
class Membrane:
    name: str
    cellml: str  # absolute path
    domains: list
    inputs: dict  # 'component/variable' -> Expr
    outputs: dict  # symbol -> 'component/variable'


@dataclass
class Output:
    name: str
    expression: sp.Expr
    domain: str
    x: sp.Expr


@dataclass
class PDEDefinition:
    name: str
    parameters: dict  # name -> default value
    fields: list  # field names, in file order
    initial: dict  # field -> Expr in x and parameters, or 'steady_state'
    time_coefficients: dict  # field -> Expr: lhs = coefficient * Derivative(field, t)
    rhs: dict  # field -> Expr
    domains: list
    boundary_conditions: list
    interfaces: list  # each a list of (domain, end)
    local_terms: list
    couplings: list
    membranes: list
    outputs: list
    path: str = ''
    symbols: dict = dc_field(default_factory=dict)  # every name -> its SymPy object

    def function(self, name):
        '''The SymPy function ``name(x, t)`` of field ``name``.'''
        return self.symbols[name]

    def domain(self, name):
        return next(d for d in self.domains if d.name == name)

    def domain_parameters(self, name):
        '''``{parameter: value}`` on domain ``name``: the defaults with its own values
        substituted in.'''
        values = dict(self.parameters)
        for key, expr in self.domain(name).parameters.items():
            values[key] = float(expr.subs({self.symbols[k]: v for k, v in self.parameters.items()}))
        return values

    def membrane_on(self, domain):
        return next((m for m in self.membranes if domain in m.domains), None)

    def max_x_order(self, field):
        '''The highest derivative in x of ``field`` in any equation.'''
        u = self.function(field)
        orders = [d.variable_count[0][1] for rhs in self.rhs.values()
                  for d in rhs.atoms(sp.Derivative) if d.expr == u]
        return max(orders, default=0)


def _names(text, where):
    '''The names ``text`` uses as values, and those it calls.'''
    try:
        tree = ast.parse(text, mode='eval')
    except SyntaxError as err:
        raise CAInputError(f'{where}: {text!r} is not an expression ({err.msg}).') from None
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - called
    return used, called


class _Parser:
    def __init__(self, symbols, where_file):
        self.symbols = symbols
        self.where_file = where_file
        self.functions = {name: getattr(sp, name) for name in FUNCTIONS}

    def __call__(self, value, allowed, where):
        '''Parse ``value`` (a string or a number), which may use the names in ``allowed``
        (plus x and t when listed there).'''
        where = f'{self.where_file}: {where}'
        if not isinstance(value, str):
            return sp.sympify(value)
        used, called = _names(value, where)
        unknown = sorted(n for n in called if n not in self.functions)
        if unknown:
            raise CAInputError(f'{where}: {value!r} calls {", ".join(unknown)}, which is not one '
                               f'of the functions an expression may use ({", ".join(FUNCTIONS)}).')
        bad = sorted(n for n in used if n not in allowed and n not in CONSTANTS)
        if bad:
            known = [n for n in bad if n in self.symbols or n in ('x', 't')]
            if known:
                raise CAInputError(f'{where}: {value!r} uses {", ".join(known)}, which cannot be '
                                   f'used here; this expression may use: {", ".join(sorted(allowed))}.')
            raise CAInputError(f'{where}: {value!r} uses {", ".join(bad)}, which is not defined '
                               f'(define it as a parameter, field, local term, coupling or '
                               f'membrane output).')
        names = {n: self.symbols[n] for n in used if n in self.symbols}
        names.update(x=X, t=T, **CONSTANTS)
        try:
            return parse_expr(value, local_dict={**self.functions, **names})
        except Exception as err:
            raise CAInputError(f'{where}: {value!r} cannot be read ({err}).') from None


def _check_unique(names, what, where):
    seen = set()
    for name in names:
        if name in seen:
            raise CAInputError(f'{where}: {what} {name!r} is defined more than once.')
        seen.add(name)


def _cellml_variables(path, where):
    '''``{'component/variable'}`` of the CellML model at ``path``, its imports flattened.'''
    import libcellml
    if not os.path.isfile(path):
        raise CAInputError(f'{where}: the CellML file {path} does not exist.')
    with open(path, encoding='utf-8') as f:
        model = libcellml.Parser(False).parseModel(f.read())
    if model is None or model.componentCount() == 0:
        raise CAInputError(f'{where}: {path} is not a CellML model.')
    if model.hasImports():
        importer = libcellml.Importer(False)
        importer.resolveImports(model, os.path.dirname(path))
        if model.hasUnresolvedImports():
            raise CAInputError(f'{where}: {path} has imports that cannot be resolved.')
        model = importer.flattenModel(model)
    found = set()

    def walk(component):
        for i in range(component.variableCount()):
            found.add(f'{component.name()}/{component.variable(i).name()}')
        for i in range(component.componentCount()):
            walk(component.component(i))

    for i in range(model.componentCount()):
        walk(model.component(i))
    return found


def _region(entry, lengths, parse, params, where):
    domain = entry['domain']
    if domain not in lengths:
        raise CAInputError(f'{where}: domain {domain!r} is not one of the domains.')
    start = parse(entry.get('from', 0), params, f'{where}, from')
    stop = parse(entry['to'], params, f'{where}, to') if 'to' in entry else lengths[domain]
    return Region(domain, start, stop)


def parse_pde_definition(doc, path=''):
    '''A :class:`PDEDefinition` from the parsed JSON ``doc`` of the file at ``path`` (CellML
    paths are relative to it). Raises :class:`CAInputError` for a definition that is not
    well formed.'''
    where = path or 'the PDE definition'
    try:
        validate(PDE_DEFINITION_SCHEMA, doc, source=where, what='PDE definition')
    except SchemaValidationError as err:
        raise CAInputError(str(err)) from None

    parameters = {p['name']: float(p['value']) for p in doc.get('parameters', [])}
    fields = [f['name'] for f in doc['fields']]
    local_names = [term['name'] for term in doc.get('local_terms', [])]
    coupling_names = [c['name'] for c in doc.get('couplings', [])]
    membrane_outputs = [name for m in doc.get('membranes', []) for name in m['outputs']]
    domain_names = [d['name'] for d in doc['domains']]
    _check_unique(domain_names, 'domain', where)
    _check_unique(list(parameters) + fields + local_names + coupling_names
                  + list(dict.fromkeys(membrane_outputs)), 'name', where)
    if len(parameters) != len(doc.get('parameters', [])):
        _check_unique([p['name'] for p in doc['parameters']], 'parameter', where)

    symbols = {name: sp.Symbol(name, real=True)
               for name in list(parameters) + local_names + coupling_names + membrane_outputs}
    symbols.update({name: sp.Function(name)(X, T) for name in fields})
    parse = _Parser(symbols, where)

    params = set(parameters)
    params_t = params | {'t'}
    state = params | set(fields) | {'x', 't'}
    with_outputs = state | set(membrane_outputs)
    everything = with_outputs | set(local_names) | set(coupling_names)

    domains, lengths = [], {}
    for d in doc['domains']:
        here = f'domain {d["name"]}'
        own = {}
        for key, value in d.get('parameters', {}).items():
            if key not in parameters:
                raise CAInputError(f'{where}: {here} sets {key!r}, which is not a parameter.')
            own[key] = parse(value, params, f'{here}, parameter {key}')
        lengths[d['name']] = parse(d['length'], params, f'{here}, length')
        domains.append(Domain(d['name'], lengths[d['name']], own))

    def check_domain(name, here):
        if name not in lengths:
            raise CAInputError(f'{where}: {here} names domain {name!r}, which is not one of the '
                               f'domains ({", ".join(domain_names)}).')

    def check_field(name, here):
        if name not in fields:
            raise CAInputError(f'{where}: {here} names field {name!r}, which is not one of the '
                               f'fields ({", ".join(fields)}).')

    initial = {}
    for f in doc['fields']:
        value = f['initial']
        initial[f['name']] = (value if value == 'steady_state' else
                              parse(value, params | {'x'}, f'field {f["name"]}, initial'))

    time_coefficients, rhs = {}, {}
    for eq in doc['equations']:
        name = eq['field']
        here = f'the equation for {name}'
        check_field(name, here)
        if name in rhs:
            raise CAInputError(f'{where}: field {name!r} has more than one equation.')
        u = symbols[name]
        du_dt = sp.Derivative(u, T)
        lhs = sp.expand(parse(eq['lhs'], everything, f'{here}, lhs'))
        coefficient = sp.simplify(lhs / du_dt)
        if (coefficient.atoms(sp.Derivative) or coefficient.has(u) or coefficient == 0
                or not lhs.has(du_dt)):
            raise CAInputError(f'{where}: {here} has lhs {eq["lhs"]!r}; it must be a coefficient '
                               f'free of derivatives times Derivative({name}, t).')
        right = parse(eq['rhs'], everything, f'{here}, rhs')
        for d in right.atoms(sp.Derivative):
            variables = [v for v, _ in d.variable_count]
            if T in variables:
                raise CAInputError(f'{where}: {here} has a time derivative on its rhs; only the '
                                   f'lhs may have one.')
            if not (isinstance(d.expr, sp.core.function.AppliedUndef) and str(d.expr.func) in fields):
                raise CAInputError(f'{where}: {here} differentiates {d.expr}; only fields may be '
                                   f'differentiated.')
            if d.derivative_count > 2:
                raise CAInputError(f'{where}: {here} has a derivative of order '
                                   f'{d.derivative_count} in x; the highest allowed is 2.')
        time_coefficients[name], rhs[name] = coefficient, right
    missing = [f for f in fields if f not in rhs]
    if missing:
        raise CAInputError(f'{where}: field(s) {", ".join(missing)} have no equation.')

    interfaces, joined = [], set()
    for i, entry in enumerate(doc.get('interfaces', [])):
        ends = []
        for e in entry['ends']:
            check_domain(e['domain'], f'interface {i + 1}')
            key = (e['domain'], e['end'])
            if key in joined:
                raise CAInputError(f'{where}: the {e["end"]} of domain {e["domain"]!r} is in more '
                                   f'than one interface, or twice in one.')
            joined.add(key)
            ends.append(key)
        interfaces.append(ends)

    bcs, seen = [], set()
    for bc in doc['boundary_conditions']:
        here = f'the boundary condition on {bc["field"]} at the {bc["end"]} of {bc["domain"]}'
        check_domain(bc['domain'], here)
        check_field(bc['field'], here)
        key = (bc['domain'], bc['end'], bc['field'])
        if key in seen:
            raise CAInputError(f'{where}: {here} is given more than once.')
        if key[:2] in joined:
            raise CAInputError(f'{where}: {here} is at an end an interface joins; an interface '
                               f'sets the conditions there.')
        seen.add(key)
        bcs.append(BoundaryCondition(bc['domain'], bc['end'], bc['field'], bc['type'],
                                     parse(bc['value'], params_t, f'{here}, value')))

    definition = PDEDefinition(
        name=doc.get('name', os.path.splitext(os.path.basename(path))[0] if path else 'pde'),
        parameters=parameters, fields=fields, initial=initial,
        time_coefficients=time_coefficients, rhs=rhs, domains=domains, boundary_conditions=bcs,
        interfaces=interfaces, local_terms=[], couplings=[], membranes=[], outputs=[],
        path=path, symbols=symbols)
    for name in fields:
        if definition.max_x_order(name) == 2:
            for d in domain_names:
                for end in ('start', 'end'):
                    if (d, end) not in joined and (d, end, name) not in seen:
                        raise CAInputError(f'{where}: the {end} of domain {d!r} needs a boundary '
                                           f'condition on {name} (its equation is second order '
                                           f'in x), or an interface.')

    for term in doc.get('local_terms', []):
        here = f'local term {term["name"]}'
        definition.local_terms.append(LocalTerm(
            term['name'], parse(term['expression'], state, f'{here}, expression'),
            [_region(r, lengths, parse, params, here) for r in term['regions']]))

    for c in doc.get('couplings', []):
        here = f'coupling {c["name"]}'
        check_domain(c['source']['domain'], here)
        definition.couplings.append(Coupling(
            c['name'], parse(c['expression'], with_outputs - {'x', 't'}, f'{here}, expression'),
            c['source']['domain'], parse(c['source']['x'], params, f'{here}, source x'),
            [_region(r, lengths, parse, params, here) for r in c['targets']],
            parse(c.get('delay', 0), params, f'{here}, delay')))

    on_domain = {}
    base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    inputs_allowed = state | set(local_names) | set(coupling_names)
    for i, m in enumerate(doc.get('membranes', [])):
        name = m.get('name', f'membrane{i + 1}')
        here = f'membrane {name}'
        for d in m['domains']:
            check_domain(d, here)
            if d in on_domain:
                raise CAInputError(f'{where}: domain {d!r} has two membranes, {on_domain[d]} and '
                                   f'{name}; a domain has at most one.')
            on_domain[d] = name
        cellml = os.path.join(base, m['cellml'])
        variables = _cellml_variables(cellml, f'{where}: {here}')
        absent = sorted(v for v in list(m['inputs']) + list(m['outputs'].values())
                        if v not in variables)
        if absent:
            raise CAInputError(f'{where}: {here}: {", ".join(absent)} not in {m["cellml"]}.')
        definition.membranes.append(Membrane(
            name, cellml, list(m['domains']),
            {v: parse(e, inputs_allowed, f'{here}, input {v}') for v, e in m['inputs'].items()},
            dict(m['outputs'])))

    for o in doc.get('outputs', []):
        here = f'output {o["name"]}'
        check_domain(o['point']['domain'], here)
        definition.outputs.append(Output(
            o['name'], parse(o['expression'], with_outputs - {'x', 't'}, f'{here}, expression'),
            o['point']['domain'], parse(o['point']['x'], params, f'{here}, x')))

    used_outputs = {s.name for e in rhs.values() for s in e.free_symbols} & set(membrane_outputs)
    for d in domain_names:
        membrane = definition.membrane_on(d)
        given = set(membrane.outputs) if membrane else set()
        if used_outputs - given:
            raise CAInputError(f'{where}: the equations use {", ".join(sorted(used_outputs - given))}'
                               f' on domain {d!r}, but no membrane there gives it.')
    return definition


def load_pde_definition(path):
    '''The :class:`PDEDefinition` in the JSON file at ``path``.'''
    try:
        with open(path, encoding='utf-8') as f:
            doc = json.load(f)
    except FileNotFoundError:
        raise CAInputError(f'The PDE definition {path} does not exist.') from None
    except json.JSONDecodeError as err:
        raise CAInputError(f'{path} is not JSON: {err}') from None
    return parse_pde_definition(doc, path)
