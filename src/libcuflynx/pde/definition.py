'''
A PDE definition (``<name>_pde.json``, ``schemas/pde_definition.schema.json``) read into SymPy.

:func:`load_pde_definition` validates the file against its schema, parses every expression with
the file's own names (a parameter called ``S`` or ``E`` stays a symbol, never SymPy's constant)
and checks what the schema cannot: that names are defined once and used where they are
available, that derived parameters have no cycles, that each field has one equation of the form
``c * Derivative(u, t) = rhs``, that every free domain boundary has its boundary conditions, and
that the membranes' CellML variables exist.

Each domain is a mesh shape (:data:`SHAPES`): a ``straight_line`` from ``a`` to ``b`` in x
(boundaries ``start`` and ``end``) or a ``rectangle`` with corners ``(x0, y0)``, ``(x1, y1)``
(boundaries ``left``, ``right``, ``bottom``, ``top``). Every domain of a definition has the same
dimension; fields are SymPy functions ``u(x, t)`` in 1D and ``u(x, y, t)`` in 2D, everything else
a plain symbol. Regions (where a local term or a membrane acts) are shapes of the same kind,
points are coordinates.

The equations keep the coordinate-free operators ``laplace``, ``grad`` and ``div`` as written
(:attr:`PDEDefinition.rhs_written`, for a discretiser that works on them, such as finite
elements); :attr:`PDEDefinition.rhs` has them in the coordinates (:func:`in_coordinates`).
Discretisers read the returned :class:`PDEDefinition`; its parameters stay symbols in the
equations, so a solver can set those a module config puts on a port at every step.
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

X, Y, T = sp.symbols('x y t', real=True)
#: the coordinates, by axis
COORDINATES = (X, Y)
#: mesh and region shapes: type -> (dimension, {boundary name: (axis, 0 at the lower end or 1
#: at the upper)})
SHAPES = {'straight_line': (1, {'start': (0, 0), 'end': (0, 1)}),
          'rectangle': (2, {'left': (0, 0), 'right': (0, 1), 'bottom': (1, 0), 'top': (1, 1)})}

#: SymPy functions an expression may call (Derivative is checked separately)
FUNCTIONS = ('Derivative', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh',
             'Abs', 'sign', 'Min', 'Max', 'Heaviside', 'Piecewise')
#: the coordinate-free operators, kept unevaluated until a geometry gives them coordinates
OPERATORS = {name: sp.Function(name) for name in ('laplace', 'grad', 'div')}
#: names an expression may use without defining them
CONSTANTS = {'pi': sp.pi}


def _applied(name):
    return lambda e: isinstance(e, sp.core.function.AppliedUndef) and str(e.func) == name


def in_coordinates(expr, dim, where='the equation'):
    '''``expr`` with the operators written in the first ``dim`` coordinates: ``laplace(u)`` is
    the sum of ``Derivative(u, (x_i, 2))``; ``div(F)`` the sum of ``Derivative(F_i, x_i)``, with
    ``F_i`` being ``F`` with each ``grad(u)`` replaced by ``Derivative(u, x_i)`` (evaluated, so
    ``div(D*grad(u))`` with a constant D is ``D*laplace(u)``). In 1D, ``grad(u)`` is
    ``Derivative(u, x)`` and a flux in div may be any scalar (``div(D*grad(c) - v*c)``). In 2D
    a flux must be a sum of coefficients times gradients, and ``grad`` appears only inside
    ``div`` (a vector velocity is not supported yet).'''
    xs = COORDINATES[:dim]
    is_grad = _applied('grad')

    def component(F, x):
        return F.replace(is_grad, lambda e: sp.Derivative(e.args[0], x))

    def div(F):
        if dim > 1 and sp.expand(F.replace(is_grad, lambda e: sp.S.Zero)) != 0:
            raise CAInputError(f'{where}: div({F}) has a flux that is not a coefficient times '
                               f'grad of a field; in {dim}D only such fluxes are supported.')
        return sp.Add(*[sp.diff(component(F, x), x) for x in xs])

    def grad(u):
        if dim > 1:
            raise CAInputError(f'{where}: grad({u}) is a vector in {dim}D; use it inside div '
                               f'(div(D*grad({u}))).')
        return sp.Derivative(u, X)

    out = expr.replace(_applied('laplace'), lambda e: sp.Add(*[sp.diff(e.args[0], x, 2)
                                                               for x in xs]))
    out = out.replace(_applied('div'), lambda e: div(e.args[0]))
    return out.replace(is_grad, lambda e: grad(e.args[0]))


@dataclass
class Shape:
    '''A mesh or a region: a ``straight_line`` or a ``rectangle`` (:data:`SHAPES`), from its
    lower corner to its upper corner (expressions in the parameters, one per axis).'''
    type: str
    lower: tuple
    upper: tuple

    @property
    def dim(self):
        return len(self.lower)

    @property
    def boundaries(self):
        '''``{name: (axis, 0 or 1)}``: the lower (0) or upper (1) side on that axis.'''
        return SHAPES[self.type][1]

    @property
    def length(self):
        return self.upper[0] - self.lower[0]

    def xreplace(self, subs):
        return Shape(self.type, tuple(sp.sympify(v).xreplace(subs) for v in self.lower),
                     tuple(sp.sympify(v).xreplace(subs) for v in self.upper))


@dataclass
class Domain:
    name: str
    mesh: Shape
    parameters: dict  # name -> Expr, overriding the defaults on this domain

    @property
    def length(self):
        '''A straight line's length.'''
        return self.mesh.length


@dataclass
class BoundaryCondition:
    domain: str
    boundary: str  # a name of the domain's boundaries (start, end; left, right, bottom, top)
    field: str
    type: str  # 'dirichlet' or 'neumann' (outward normal derivative)
    value: sp.Expr


@dataclass
class Region:
    domain: str
    shape: Shape


@dataclass
class LocalTerm:
    name: str
    expression: sp.Expr
    regions: list


@dataclass
class Membrane:
    name: str
    cellml: str  # absolute path
    domains: list  # the domains it is on (those of its regions, when it has regions)
    inputs: dict  # 'component/variable' -> Expr
    outputs: dict  # symbol -> 'component/variable'
    regions: list = None  # Region; None: every node of its domains


@dataclass
class Output:
    name: str
    expression: sp.Expr
    domain: str
    coordinates: tuple = None  # None: recorded at every node of the domain (an output only)

    @property
    def x(self):
        '''The point's x (all of it on a straight line).'''
        return None if self.coordinates is None else self.coordinates[0]


@dataclass
class PDEDefinition:
    name: str
    parameters: dict  # name -> value, or None when the definition gives none
    derived: dict  # name -> Expr in the parameters, fully expanded
    fields: list  # field names, in file order
    initial: dict  # field -> Expr in the coordinates and parameters, or 'steady_state'
    time_coefficients: dict  # field -> Expr: lhs = coefficient * Derivative(field, t)
    rhs: dict  # field -> Expr, the operators written in the coordinates
    rhs_written: dict  # field -> Expr, with laplace, grad and div as written
    domains: list
    boundary_conditions: list
    interfaces: list  # each a list of (domain, boundary)
    local_terms: list
    membranes: list
    point_values: list  # Output, each read at a point
    outputs: list
    path: str = ''
    symbols: dict = dc_field(default_factory=dict)  # every name -> its SymPy object

    @property
    def dim(self):
        return self.domains[0].mesh.dim

    @property
    def coordinates(self):
        return COORDINATES[:self.dim]

    def function(self, name):
        '''The SymPy function ``name(x, t)`` (``name(x, y, t)`` in 2D) of field ``name``.'''
        return self.symbols[name]

    def domain(self, name):
        return next(d for d in self.domains if d.name == name)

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

    def geometry_parameters(self):
        '''The parameters that place things: in a domain's or region's bounds or a point's
        coordinates, derived parameters and domain values followed. A discretisation's nodes,
        and the nodes its regions reach, are fixed by their values.'''
        placed = [(d.name, d.mesh.lower + d.mesh.upper) for d in self.domains]
        for item in self.local_terms + self.membranes:
            placed += [(r.domain, r.shape.lower + r.shape.upper) for r in item.regions or []]
        placed += [(o.domain, o.coordinates) for o in self.point_values + self.outputs if o.coordinates]
        return {s.name for domain, exprs in placed for e in exprs
                for s in sp.sympify(e).xreplace(self.substitutions(domain)).free_symbols
                if s.name in self.parameters}

    def with_values(self, values):
        '''This definition with ``values`` ({name: number}) for its parameters (a PDE module
        takes them from the model's parameters file).'''
        unknown = sorted(set(values) - set(self.parameters))
        if unknown:
            raise CAInputError(f'{self.path or "the PDE definition"}: {", ".join(unknown)} is not '
                               f'a parameter.')
        parameters = {k: float(values[k]) if k in values else v for k, v in self.parameters.items()}
        return replace(self, parameters=parameters)

    def require_values(self):
        '''Raise unless every parameter has a value (discretising needs them).'''
        lacking = [k for k, v in self.parameters.items() if v is None]
        if lacking:
            raise CAInputError(f'{self.path or "the PDE definition"}: {", ".join(lacking)} has no '
                               f'value: give one with with_values (a PDE module takes it from '
                               f'the parameters file).')
        return self

    def membranes_on(self, domain):
        return [m for m in self.membranes if domain in m.domains]

    def max_x_order(self, field):
        '''The highest derivative in the coordinates of ``field`` in any equation.'''
        u = self.function(field)
        orders = [d.derivative_count for rhs in self.rhs.values()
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
        (plus the coordinates and t when listed there).'''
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
            known = [n for n in bad if n in self.symbols or n in ('x', 'y', 'z', 't')]
            if known:
                raise CAInputError(f'{where}: {value!r} uses {", ".join(known)}, which cannot be '
                                   f'used here; this expression may use: {", ".join(sorted(allowed))}.')
            raise CAInputError(f'{where}: {value!r} uses {", ".join(bad)}, which is not defined '
                               f'(define it as a parameter, field, local term or membrane '
                               f'output).')
        names = {n: self.symbols[n] for n in used if n in self.symbols}
        names.update(x=X, y=Y, t=T, **CONSTANTS)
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


def _shape(spec, parse, params, where):
    '''The :class:`Shape` a mesh or subdomain ``spec`` gives, its bounds in ``params``.'''
    if spec['type'] == 'straight_line':
        a, b = (parse(v, params, f'{where}, boundaries') for v in spec['boundaries'])
        return Shape('straight_line', (a,), (b,))
    lower, upper = (tuple(parse(v, params, f'{where}, corners') for v in corner)
                    for corner in spec['corners'])
    return Shape(spec['type'], lower, upper)


def _region(entry, meshes, parse, params, where):
    '''A :class:`Region`: ``entry['subdomain']`` of its domain, or all of it.'''
    domain = entry['domain']
    if domain not in meshes:
        raise CAInputError(f'{where}: domain {domain!r} is not one of the domains.')
    if 'subdomain' not in entry:
        return Region(domain, meshes[domain])
    shape = _shape(entry['subdomain'], parse, params, f'{where}, subdomain')
    if shape.type != meshes[domain].type:
        raise CAInputError(f'{where}: a subdomain of domain {domain!r} is a '
                           f'{meshes[domain].type}, like its mesh, not a {shape.type}.')
    return Region(domain, shape)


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
    membrane_outputs = [name for m in doc.get('membranes', []) for name in m['outputs']]
    domain_names = [d['name'] for d in doc['domains']]
    _check_unique(domain_names, 'domain', where)
    dims = {d['mesh']['dim'] for d in doc['domains']}
    if len(dims) > 1:
        raise CAInputError(f'{where}: the domains have meshes of dimensions '
                           f'{", ".join(map(str, sorted(dims)))}; all have the same.')
    dim = dims.pop()
    coordinates = COORDINATES[:dim]
    coordinate_names = {str(x) for x in coordinates}
    _check_unique(parameter_names + fields + local_names
                  + [p['name'] for p in doc.get('point_values', [])]
                  + list(dict.fromkeys(membrane_outputs)), 'name', where)

    symbols = {name: sp.Symbol(name, real=True)
               for name in parameter_names + local_names + membrane_outputs}
    symbols.update({name: sp.Function(name)(*coordinates, T) for name in fields})
    parse = _Parser(symbols, where)

    params = set(parameter_names)
    derived = _derived(doc, parse, params, where)
    state = params | set(fields) | coordinate_names | {'t'}
    with_outputs = state | set(membrane_outputs)
    at_point = with_outputs - coordinate_names - {'t'}
    everything = with_outputs | set(local_names)

    domains, meshes = [], {}
    for d in doc['domains']:
        here = f'domain {d["name"]}'
        own = {}
        for key, value in d.get('parameters', {}).items():
            if key not in params:
                raise CAInputError(f'{where}: {here} sets {key!r}, which is not a parameter.')
            own[key] = parse(value, params, f'{here}, parameter {key}')
        meshes[d['name']] = _shape(d['mesh'], parse, params, f'{here}, mesh')
        domains.append(Domain(d['name'], meshes[d['name']], own))

    def check_domain(name, here):
        if name not in meshes:
            raise CAInputError(f'{where}: {here} names domain {name!r}, which is not one of the '
                               f'domains ({", ".join(domain_names)}).')

    def check_boundary(domain, name, here):
        check_domain(domain, here)
        if name not in meshes[domain].boundaries:
            raise CAInputError(f'{where}: {here} names boundary {name!r}; a '
                               f'{meshes[domain].type} has boundaries '
                               f'{", ".join(meshes[domain].boundaries)}.')

    def check_field(name, here):
        if name not in fields:
            raise CAInputError(f'{where}: {here} names field {name!r}, which is not one of the '
                               f'fields ({", ".join(fields)}).')

    initial = {}
    for f in doc['fields']:
        value = f['initial']
        initial[f['name']] = (value if value == 'steady_state' else
                              parse(value, params | coordinate_names,
                                    f'field {f["name"]}, initial'))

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
            bad = sorted({s.name for s in op.args[0].free_symbols} - params - coordinate_names
                         - {'t'})
            if str(op.func) == 'div' and bad:
                raise CAInputError(f'{where}: {here} takes div of {op.args[0]}, which uses '
                                   f'{", ".join(bad)}; inside div only fields, parameters, the '
                                   f'coordinates and t may appear.')
        right = in_coordinates(written, dim, f'{where}: {here}')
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
                                   f'{d.derivative_count} in space; the highest allowed is 2.')
        time_coefficients[name], rhs[name], rhs_written[name] = coefficient, right, written
    missing = [f for f in fields if f not in rhs]
    if missing:
        raise CAInputError(f'{where}: field(s) {", ".join(missing)} have no equation.')

    interfaces, joined = [], set()
    if dim > 1 and doc.get('interfaces'):
        raise CAInputError(f'{where}: interfaces join straight_line domains; in {dim}D make the '
                           f'domains one mesh.')
    for i, entry in enumerate(doc.get('interfaces', [])):
        ends = []
        for e in entry['ends']:
            check_boundary(e['domain'], e['boundary'], f'interface {i + 1}')
            key = (e['domain'], e['boundary'])
            if key in joined:
                raise CAInputError(f'{where}: the {e["boundary"]} of domain {e["domain"]!r} is in '
                                   f'more than one interface, or twice in one.')
            joined.add(key)
            ends.append(key)
        interfaces.append(ends)

    bcs, seen = [], set()
    for bc in doc['boundary_conditions']:
        here = (f'the boundary condition on {bc["field"]} at the {bc["boundary"]} of '
                f'{bc["domain"]}')
        check_boundary(bc['domain'], bc['boundary'], here)
        check_field(bc['field'], here)
        key = (bc['domain'], bc['boundary'], bc['field'])
        if key in seen:
            raise CAInputError(f'{where}: {here} is given more than once.')
        if key[:2] in joined:
            raise CAInputError(f'{where}: {here} is at a boundary an interface joins; an '
                               f'interface sets the conditions there.')
        seen.add(key)
        bcs.append(BoundaryCondition(bc['domain'], bc['boundary'], bc['field'], bc['type'],
                                     parse(bc['value'], params | {'t'},
                                           f'{here}, value')))

    definition = PDEDefinition(
        name=doc.get('name', os.path.splitext(os.path.basename(path))[0] if path else 'pde'),
        parameters=parameters, derived=derived, fields=fields, initial=initial,
        time_coefficients=time_coefficients, rhs=rhs, rhs_written=rhs_written, domains=domains,
        boundary_conditions=bcs, interfaces=interfaces, local_terms=[], membranes=[],
        point_values=[], outputs=[], path=path, symbols=symbols)
    for name in fields:
        if definition.max_x_order(name) == 2:
            for d in domain_names:
                for side in meshes[d].boundaries:
                    if (d, side) not in joined and (d, side, name) not in seen:
                        raise CAInputError(f'{where}: the {side} of domain {d!r} needs a '
                                           f'boundary condition on {name} (its equation is '
                                           f'second order in space), or an interface.')

    for term in doc.get('local_terms', []):
        here = f'local term {term["name"]}'
        definition.local_terms.append(LocalTerm(
            term['name'], parse(term['expression'], state, f'{here}, expression'),
            [_region(r, meshes, parse, params, here) for r in term['regions']]))

    gives = {}  # (domain, output) -> the membrane giving it there
    base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    inputs_allowed = state | set(local_names)
    for i, m in enumerate(doc.get('membranes', [])):
        name = m.get('name', f'membrane{i + 1}')
        here = f'membrane {name}'
        regions = ([_region(r, meshes, parse, params, here) for r in m['regions']]
                   if 'regions' in m else None)
        on = list(dict.fromkeys(r.domain for r in regions)) if regions else m['domains']
        for d in on:
            check_domain(d, here)
            for out in m['outputs']:
                if (d, out) in gives:
                    raise CAInputError(f'{where}: membranes {gives[(d, out)]} and {name} both give '
                                       f'{out} on domain {d!r}; a node takes each output from '
                                       f'one membrane.')
                gives[(d, out)] = name
        cellml = os.path.join(base, m['cellml'])
        variables = _cellml_variables(cellml, f'{where}: {here}')
        absent = sorted(v for v in list(m['inputs']) + list(m['outputs'].values())
                        if v not in variables)
        if absent:
            raise CAInputError(f'{where}: {here}: {", ".join(absent)} not in {m["cellml"]}.')
        definition.membranes.append(Membrane(
            name, cellml, list(on),
            {v: parse(e, inputs_allowed, f'{here}, input {v}') for v, e in m['inputs'].items()},
            dict(m['outputs']), regions))

    def point(spec, here):
        check_domain(spec['domain'], here)
        if len(spec['coordinates']) != dim:
            raise CAInputError(f'{where}: {here} has {len(spec["coordinates"])} coordinates; a '
                               f'point of a {dim}D domain has {dim}.')
        return tuple(parse(v, params, f'{here}, coordinates') for v in spec['coordinates'])

    for o in doc.get('point_values', []):
        here = f'point value {o["name"]}'
        definition.point_values.append(Output(
            o['name'], parse(o['expression'], at_point, f'{here}, expression'),
            o['point']['domain'], point(o['point'], here)))

    for o in doc.get('outputs', []):
        here = f'output {o["name"]}'
        domain = o['point']['domain'] if 'point' in o else o['domain']
        check_domain(domain, here)
        definition.outputs.append(Output(
            o['name'], parse(o['expression'], at_point, f'{here}, expression'),
            domain, point(o['point'], here) if 'point' in o else None))

    for d in domain_names:
        given = {out for m in definition.membranes_on(d) for out in m.outputs}
        used = {s.name for e in rhs.values() for s in e.free_symbols}
        used |= {s.name for o in definition.point_values + definition.outputs if o.domain == d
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
