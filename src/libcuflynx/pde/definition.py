'''
A PDE definition (``<name>_pde.json``, ``schemas/pde_definition.schema.json``) read into SymPy.

:func:`load_pde_definition` validates the file against its schema, parses every expression with
the file's own names (a parameter called ``S`` or ``E`` stays a symbol, never SymPy's constant)
and checks what the schema cannot: that names are defined once and used where they are
available, that derived parameters have no cycles, that each field has one equation of the form
``c * Derivative(u, t) = rhs``, that every free domain end has its boundary conditions, and that
the membranes' CellML variables exist. Fields are SymPy functions ``u(x, t)``; everything else
is a plain symbol.

The equations keep the coordinate-free operators ``laplace``, ``grad`` and ``div`` as written
(:attr:`PDEDefinition.rhs_written`, for a discretiser that works on them, such as finite
elements); :attr:`PDEDefinition.rhs` has them in x, as every domain is a segment in this
version. Discretisers read the returned :class:`PDEDefinition`; its in variables stay symbols in
the equations, set by the module they are connected to.
'''

import ast
import json
import os
from dataclasses import dataclass, field as dc_field, replace

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from libcuflynx.errors import CAInputError
from libcuflynx.schemas import PDE_DEFINITION_SCHEMA
from libcuflynx.schemas.validation import SchemaValidationError, validate

X, T = sp.symbols('x t', real=True)

#: SymPy functions an expression may call (Derivative is checked separately)
FUNCTIONS = ('Derivative', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh',
             'Abs', 'sign', 'Min', 'Max', 'Heaviside', 'Piecewise')
#: the coordinate-free operators, kept unevaluated until a geometry gives them coordinates
OPERATORS = {name: sp.Function(name) for name in ('laplace', 'grad', 'div')}
#: names an expression may use without defining them
CONSTANTS = {'pi': sp.pi}


def on_segment(expr):
    '''``expr`` with the operators written in x: ``grad(u)`` is ``Derivative(u, x)``,
    ``div(F)`` is ``Derivative(F, x)`` (evaluated, so ``div(D*grad(u))`` with a constant D is
    ``D*Derivative(u, (x, 2))``) and ``laplace(u)`` is ``div(grad(u))``.'''
    rules = {'grad': lambda u: sp.Derivative(u, X),
             'div': lambda F: sp.diff(F, X),
             'laplace': lambda u: sp.diff(u, X, 2)}
    return expr.replace(lambda e: isinstance(e, sp.core.function.AppliedUndef)
                        and str(e.func) in rules, lambda e: rules[str(e.func)](*e.args))


@dataclass
class Domain:
    name: str
    length: sp.Expr
    parameters: dict  # name -> Expr, overriding the defaults on this domain
    geometry: str = 'segment'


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
class CouplingVariable:
    name: str
    direction: str  # 'in' or 'out'
    expression: sp.Expr = None  # out: the value, read at (domain, x)
    domain: str = None
    x: sp.Expr = None
    delay: sp.Expr = sp.S.Zero
    regions: list = None  # in: where the value acts (weighted by overlap); None: everywhere
    default: float = None  # in: the value when nothing is connected (None: none given)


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
    x: sp.Expr = None  # None: recorded at every node of the domain


@dataclass
class PDEDefinition:
    name: str
    parameters: dict  # name -> value, or None when the definition gives none
    derived: dict  # name -> Expr in the parameters, fully expanded
    fields: list  # field names, in file order
    initial: dict  # field -> Expr in x and parameters, or 'steady_state'
    time_coefficients: dict  # field -> Expr: lhs = coefficient * Derivative(field, t)
    rhs: dict  # field -> Expr, the operators written in x
    rhs_written: dict  # field -> Expr, with laplace, grad and div as written
    domains: list
    boundary_conditions: list
    interfaces: list  # each a list of (domain, end)
    local_terms: list
    membranes: list
    coupling_variables: list  # CouplingVariable, in and out
    outputs: list
    path: str = ''
    symbols: dict = dc_field(default_factory=dict)  # every name -> its SymPy object

    def function(self, name):
        '''The SymPy function ``name(x, t)`` of field ``name``.'''
        return self.symbols[name]

    def domain(self, name):
        return next(d for d in self.domains if d.name == name)

    def in_variables(self):
        return [p for p in self.coupling_variables if p.direction == 'in']

    def out_variables(self):
        return [p for p in self.coupling_variables if p.direction == 'out']

    def substitutions(self, domain):
        '''``{Symbol: Expr}`` taking every derived parameter, and every parameter domain
        ``domain`` sets, to an expression in the parameters' defaults (applied at once, with
        xreplace). A derived parameter on the domain uses the domain's values.'''
        sym = self.symbols
        own = {sym[k]: e.xreplace(self._derived_subs()) for k, e in self.domain(domain).parameters.items()}
        base = {s: e for s, e in own.items() if s.name in self.parameters}
        out = {sym[k]: e.xreplace(base) for k, e in self.derived.items()}
        out.update(own)
        return out

    def _derived_subs(self):
        return {self.symbols[k]: e for k, e in self.derived.items()}

    def resolve(self, expr, domain):
        '''``expr`` on domain ``domain``, in the parameters' defaults only.'''
        return sp.sympify(expr).xreplace(self.substitutions(domain))

    def domain_parameters(self, name):
        '''``{parameter: value}`` on domain ``name``, derived parameters included: the defaults
        with its own values substituted in.'''
        defaults = {self.symbols[k]: v for k, v in self.parameters.items()}
        values = dict(self.parameters)
        for s, e in self.substitutions(name).items():
            values[s.name] = float(e.xreplace(defaults))
        return values

    def with_values(self, values):
        '''This definition with ``values`` ({name: number}) for its parameters and in
        defaults (a PDE module takes them from the model's parameters file).'''
        unknown = sorted(set(values) - set(self.parameters) - {p.name for p in self.in_variables()})
        if unknown:
            raise CAInputError(f'{self.path or "the PDE definition"}: {", ".join(unknown)} is not '
                               f'a parameter or in variable.')
        parameters = {k: float(values[k]) if k in values else v for k, v in self.parameters.items()}
        coupling = [replace(p, default=float(values[p.name])) if p.name in values else p
                    for p in self.coupling_variables]
        return replace(self, parameters=parameters, coupling_variables=coupling)

    def require_values(self):
        '''Raise unless every parameter and in variable has a value (discretising needs them).'''
        lacking = [k for k, v in self.parameters.items() if v is None] + \
            [p.name for p in self.in_variables() if p.default is None]
        if lacking:
            raise CAInputError(f'{self.path or "the PDE definition"}: {", ".join(lacking)} has no '
                               f'value: give one with with_values (a PDE module takes it from '
                               f'the parameters file).')
        return self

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
        self.functions.update(OPERATORS)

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
                               f'of the functions an expression may use '
                               f'({", ".join(FUNCTIONS + tuple(OPERATORS))}).')
        bad = sorted(n for n in used if n not in allowed and n not in CONSTANTS)
        if bad:
            known = [n for n in bad if n in self.symbols or n in ('x', 't')]
            if known:
                raise CAInputError(f'{where}: {value!r} uses {", ".join(known)}, which cannot be '
                                   f'used here; this expression may use: {", ".join(sorted(allowed))}.')
            raise CAInputError(f'{where}: {value!r} uses {", ".join(bad)}, which is not defined '
                               f'(define it as a parameter, field, local term, in variable or '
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


def _derived(doc, parse, params, where):
    '''``{name: Expr}`` of the derived parameters, each expanded into the parameters with values.
    Raises for a cycle.'''
    written = {p['name']: parse(p['expression'], params - {p['name']}, f'parameter {p["name"]}')
               for p in doc.get('parameters', []) if 'expression' in p}
    expanded, pending = {}, dict(written)
    while pending:
        ready = {k: e for k, e in pending.items()
                 if not {s.name for s in e.free_symbols} & set(pending)}
        if not ready:
            raise CAInputError(f'{where}: derived parameters {", ".join(sorted(pending))} depend '
                               f'on one another in a cycle.')
        for k, e in ready.items():
            expanded[k] = e.xreplace({sp.Symbol(n, real=True): v for n, v in expanded.items()})
            del pending[k]
    return {k: expanded[k] for k in written}


def parse_pde_definition(doc, path=''):
    '''A :class:`PDEDefinition` from the parsed JSON ``doc`` of the file at ``path`` (CellML
    paths are relative to it). Raises :class:`CAInputError` for a definition that is not
    well formed.'''
    where = path or 'the PDE definition'
    try:
        validate(PDE_DEFINITION_SCHEMA, doc, source=where, what='PDE definition')
    except SchemaValidationError as err:
        raise CAInputError(str(err)) from None

    parameter_names = [p['name'] for p in doc.get('parameters', [])]
    parameters = {p['name']: float(p['value']) if 'value' in p else None
                  for p in doc.get('parameters', []) if 'expression' not in p}
    fields = [f['name'] for f in doc['fields']]
    local_names = [term['name'] for term in doc.get('local_terms', [])]
    coupling = doc.get('coupling_variables', [])
    in_names = [p['name'] for p in coupling if p['direction'] == 'in']
    global_in = {p['name'] for p in coupling if p['direction'] == 'in' and 'regions' not in p}
    membrane_outputs = [name for m in doc.get('membranes', []) for name in m['outputs']]
    domain_names = [d['name'] for d in doc['domains']]
    _check_unique(domain_names, 'domain', where)
    _check_unique(parameter_names + fields + local_names + [p['name'] for p in coupling]
                  + list(dict.fromkeys(membrane_outputs)), 'name', where)

    symbols = {name: sp.Symbol(name, real=True)
               for name in parameter_names + local_names + in_names + membrane_outputs}
    symbols.update({name: sp.Function(name)(X, T) for name in fields})
    parse = _Parser(symbols, where)

    params = set(parameter_names)
    derived = _derived(doc, parse, params, where)
    state = params | set(fields) | {'x', 't'}
    with_outputs = state | set(membrane_outputs)
    everything = with_outputs | set(local_names) | set(in_names)

    domains, lengths = [], {}
    for d in doc['domains']:
        here = f'domain {d["name"]}'
        own = {}
        for key, value in d.get('parameters', {}).items():
            if key not in params:
                raise CAInputError(f'{where}: {here} sets {key!r}, which is not a parameter.')
            own[key] = parse(value, params, f'{here}, parameter {key}')
        lengths[d['name']] = parse(d['length'], params, f'{here}, length')
        domains.append(Domain(d['name'], lengths[d['name']], own, d.get('geometry', 'segment')))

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

    time_coefficients, rhs, rhs_written = {}, {}, {}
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
        written = parse(eq['rhs'], everything, f'{here}, rhs')
        for op in written.atoms(sp.core.function.AppliedUndef):
            bad = sorted({s.name for s in op.args[0].free_symbols} - params - {'x', 't'})
            if str(op.func) == 'div' and bad:
                raise CAInputError(f'{where}: {here} takes div of {op.args[0]}, which uses '
                                   f'{", ".join(bad)}; inside div only fields, parameters, x and '
                                   f't may appear.')
        right = on_segment(written)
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
        time_coefficients[name], rhs[name], rhs_written[name] = coefficient, right, written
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
                                     parse(bc['value'], params | {'t'} | global_in,
                                           f'{here}, value')))

    definition = PDEDefinition(
        name=doc.get('name', os.path.splitext(os.path.basename(path))[0] if path else 'pde'),
        parameters=parameters, derived=derived, fields=fields, initial=initial,
        time_coefficients=time_coefficients, rhs=rhs, rhs_written=rhs_written, domains=domains,
        boundary_conditions=bcs, interfaces=interfaces, local_terms=[], membranes=[], coupling_variables=[],
        outputs=[], path=path, symbols=symbols)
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
            term['name'], parse(term['expression'], state | set(in_names), f'{here}, expression'),
            [_region(r, lengths, parse, params, here) for r in term['regions']]))

    for p in coupling:
        here = f'{p["direction"]} variable {p["name"]}'
        if p['direction'] == 'in':
            definition.coupling_variables.append(CouplingVariable(
                p['name'], 'in', regions=[_region(r, lengths, parse, params, here)
                                          for r in p['regions']] if 'regions' in p else None,
                default=float(p['default']) if 'default' in p else None))
            continue
        check_domain(p['point']['domain'], here)
        definition.coupling_variables.append(CouplingVariable(
            p['name'], 'out', parse(p['expression'], with_outputs - {'x', 't'},
                                    f'{here}, expression'),
            p['point']['domain'], parse(p['point']['x'], params, f'{here}, x'),
            parse(p.get('delay', 0), params, f'{here}, delay')))

    on_domain = {}
    base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    inputs_allowed = state | set(local_names) | set(in_names)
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
        domain = o['point']['domain'] if 'point' in o else o['domain']
        check_domain(domain, here)
        definition.outputs.append(Output(
            o['name'], parse(o['expression'], with_outputs - {'x', 't'}, f'{here}, expression'),
            domain, parse(o['point']['x'], params, f'{here}, x') if 'point' in o else None))

    for d in domain_names:
        membrane = definition.membrane_on(d)
        given = set(membrane.outputs) if membrane else set()
        used = {s.name for e in rhs.values() for s in e.free_symbols}
        used |= {s.name for o in definition.out_variables() + definition.outputs if o.domain == d
                 for s in o.expression.free_symbols}
        lacking = (used & set(membrane_outputs)) - given
        if lacking:
            raise CAInputError(f'{where}: {", ".join(sorted(lacking))} is used on domain {d!r}, '
                               f'but no membrane there gives it.')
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
