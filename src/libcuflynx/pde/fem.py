'''
Finite elements: a :class:`~libcuflynx.pde.definition.PDEDefinition` turned into ODEs at the
degrees of freedom of a Lagrange space, assembled with FEniCSx (dolfinx). dolfinx comes from
conda (``conda install -c conda-forge fenics-dolfinx``), not from pip: install libcuflynx into
that environment to use this discretiser. It is imported only when a discretiser is made.

Each domain is a mesh of equal cells: ``straight_line`` domains are cut into intervals and
``rectangle`` domains into quadrilaterals (``cells`` per axis), with a Lagrange space of the degree
the user chooses (``degree``, 1 or more). The equations, as written (:attr:`PDEDefinition.rhs_written`),
are split into two kinds of term:

* **operator terms**, a coefficient times ``div(F)``, ``laplace(u)`` or ``grad(u)`` (in 1D a
  ``Derivative`` in x counts as one of these), assembled once into the sparse matrix
  :attr:`operator`. ``div`` and ``laplace`` are integrated by parts, so a neumann condition enters
  as the flux through the boundary, in :attr:`load`. These terms must be linear in the fields,
  and their coefficients may depend on the coordinates and the parameters but not on t, the
  fields or the ports.
* **pointwise terms**, everything else (membrane currents, reactions, local terms),
  kept as one SymPy expression per degree of freedom, like the finite-difference rates, and
  interpolated in the space (the nodal values times :attr:`source_mass`). The membrane is one
  instance per degree of freedom.

The time derivative's coefficient weights :attr:`mass`. ``mass='lumped'`` sums each row onto the
diagonal (for degree 1, the usual mass lumping), so the system is explicit in the rates.

The system is ``mass[F, :] u' = operator[F, :] u + load[F] + source_mass[F, :] pointwise``, over
the free rows F: ``u`` is every field at every degree of freedom, a state or, where a dirichlet
condition holds, the condition's value (:attr:`FiniteElementSystem.values`), so a solver moves
the dirichlet columns to the right-hand side with the conditions' time derivatives. Degrees of
freedom are numbered by domain, then position (along a line; on a rectangle by y, then x), then
field, so each domain's matrices are banded.

Matrices hold numbers: a parameter in an operator's coefficient, the time coefficient or a
domain's mesh takes its value at discretisation (calibrating one means discretising again).
The pointwise terms and load keep the parameters as symbols. A local term, or a membrane on
regions, acts at a degree of freedom in proportion to ``int(f phi_i) / int(phi_i)``, ``f`` the
fraction of each cell the regions cover. A degree of freedom on a dirichlet boundary takes that
condition's value, also where it meets a neumann boundary.
'''

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.pde.definition import COORDINATES, X, T, OPERATORS
from libcuflynx.pde.fd import MembraneNode, NodeValues, overlap

MASSES = ('consistent', 'lumped')


@dataclass
class DomainSpace:
    name: str
    cells: tuple  # per axis
    degree: int
    points: list  # coordinates of each degree of freedom (a tuple of floats), in order
    values: dict  # (field, dof) -> its Symbol, or the dirichlet expression standing for it
    index: dict  # (field, dof) -> its row in the system's matrices

    @property
    def x(self):
        '''Each degree of freedom's x.'''
        return [p[0] for p in self.points]


@dataclass
class FiniteElementSystem:
    '''``mass[F, :] u' = operator[F, :] u + load[F] + source_mass[F, :] pointwise`` on the free
    rows ``F`` (:attr:`free`); ``u`` is :attr:`values`, in the parameters and t.'''
    parameters: list  # Symbols, in the definition's order, less the in variables
    states: list  # Symbols, the free unknowns, in row order
    free: list  # the row of each state
    values: list  # per row: its state Symbol, or its dirichlet Expr in the parameters and t
    mass: object  # scipy.sparse csr
    operator: object
    source_mass: object
    load: list  # per row, Expr (neumann fluxes through the boundaries)
    pointwise: list  # per row, Expr in the states, membrane outputs, parameters, t
    initial: list  # Expr per state, or 'steady_state'
    spaces: list
    membrane_nodes: list
    in_variables: list = field(default_factory=list)  # (Symbol, its value)
    point_values: list = field(default_factory=list)  # NodeValues, with the basis weights at x
    outputs: list = field(default_factory=list)


def _dolfinx():
    try:
        from mpi4py import MPI
        import dolfinx
        import ufl
    except ImportError as e:
        raise CAInputError('The finite-element discretiser needs FEniCSx: '
                           '`conda install -c conda-forge fenics-dolfinx`, then install '
                           'libcuflynx into that environment.') from e
    return MPI, dolfinx, ufl


def _as_operators(expr, dim, where):
    '''``expr`` with each ``Derivative`` in x written as ``grad`` (first) or ``div(grad)``
    (second, the highest a definition allows); in 2D a derivative in the coordinates is refused
    (write laplace, or div of grad).'''
    def rewrite(d):
        grad = OPERATORS['grad'](d.expr)
        return grad if d.derivative_count == 1 else OPERATORS['div'](grad)
    spatial = lambda e: (isinstance(e, sp.Derivative)  # noqa: E731
                         and set(e.variables) & set(COORDINATES))
    if dim > 1 and any(spatial(e) for e in sp.preorder_traversal(expr)):
        raise CAInputError(f'{where}: finite elements in {dim}D take derivatives in the '
                           f'coordinates as laplace or div(D*grad(u)), not Derivative.')
    return expr.replace(spatial, rewrite)


def _operator(e):
    return isinstance(e, sp.core.function.AppliedUndef) and str(e.func) in OPERATORS


def _has_operator(e):
    return any(_operator(a) for a in sp.preorder_traversal(e))


class _UFL:
    '''SymPy to UFL: ``fields`` maps a field's function to its UFL value, x and y to the mesh's
    coordinates; parameters must already be numbers.'''
    UNARY = ('exp', 'log', 'sqrt', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'sign')

    def __init__(self, ufl, mesh, fields):
        self.ufl, self.x, self.fields = ufl, ufl.SpatialCoordinate(mesh), fields

    def __call__(self, e):
        ufl = self.ufl
        if e in self.fields:
            return self.fields[e]
        if e in COORDINATES:
            return self.x[COORDINATES.index(e)]
        if e.is_Number or e.is_NumberSymbol:
            return float(e)
        if isinstance(e, sp.Symbol):
            raise CAInputError(f'{e} has no value where finite elements need a number.')
        args = [self(a) for a in e.args]
        if isinstance(e, sp.Add):
            if any(_shape(a) == (1,) for a in args):  # a flux: scalars lie along the segment
                args = [_along(ufl, a) for a in args]
            return sum(args[1:], args[0])
        if isinstance(e, sp.Mul):
            out = args[0]
            for a in args[1:]:
                out = out * a
            return out
        if isinstance(e, sp.Pow):
            return args[0] ** args[1]
        name = type(e).__name__
        if _operator(e) and str(e.func) == 'grad':
            return ufl.grad(args[0])
        if name in self.UNARY:
            return getattr(ufl, name)(args[0])
        if name == 'Abs':
            return abs(args[0])
        if name in ('Min', 'Max'):
            f = ufl.min_value if name == 'Min' else ufl.max_value
            out = args[0]
            for a in args[1:]:
                out = f(out, a)
            return out
        if name == 'Heaviside':
            return ufl.conditional(ufl.gt(args[0], 0), 1.0, 0.0)
        if name in ('StrictLessThan', 'LessThan', 'StrictGreaterThan', 'GreaterThan'):
            op = {'StrictLessThan': ufl.lt, 'LessThan': ufl.le,
                  'StrictGreaterThan': ufl.gt, 'GreaterThan': ufl.ge}[name]
            return op(*args)
        if name == 'Piecewise':
            out = None
            for (value, cond) in reversed(e.args):
                v = self(value)
                out = v if cond == sp.true else ufl.conditional(self(cond), v, out)
            return out
        raise CAInputError(f'Finite elements cannot assemble {e}.')


def _shape(a):
    return getattr(a, 'ufl_shape', ())


def _along(ufl, a):
    '''``a`` as a vector along the segment: a scalar flux (``v*c``) becomes ``[v*c]``.'''
    return ufl.as_vector([a]) if _shape(a) == () else a


def _scalar(u):
    return u[0] if u.ufl_shape == (1,) else u


def _linear_in(expr, functions, where):
    '''Refuse ``expr`` unless it is linear in ``functions`` (and their gradients).'''
    grad = OPERATORS['grad']
    dummies = {f: sp.Dummy() for f in functions}
    dummies.update({grad(f): sp.Dummy() for f in functions})
    flat = expr.xreplace({grad(f): dummies[grad(f)] for f in functions}).xreplace(
        {f: dummies[f] for f in functions})
    for d in dummies.values():
        if not flat.has(d):
            continue
        if sp.diff(flat, d, 2) != 0 or any(sp.diff(flat, d).has(o) for o in dummies.values()):
            raise CAInputError(f'{where}: finite elements need operator terms linear in the '
                               f'fields; {expr} is not.')


class FiniteElement:
    '''A finite-element discretiser: Lagrange elements of ``degree`` on equal cells, ``cells``
    per axis on every domain (a count for every axis, a tuple of counts per axis, or ``{domain:
    either}``), with a ``'consistent'`` or ``'lumped'`` mass matrix.'''

    @classmethod
    def from_spacing(cls, pde, dx, minimum=3, degree=1, mass='consistent'):
        '''A discretiser whose cells are at most ``dx`` long on each axis (at the parameters'
        defaults), at least ``minimum`` per axis (a count, or ``{domain: count}``).'''
        pde.require_values()
        cells = {}
        for d in pde.domains:
            least = int(minimum[d.name] if isinstance(minimum, dict) else minimum)
            lower, upper = cls._corners(pde, d)
            cells[d.name] = tuple(max(least, int(math.ceil((b - a) / dx - 1e-9)))
                                  for a, b in zip(lower, upper))
        return cls(pde, cells, degree, mass)

    def __init__(self, pde, cells, degree=1, mass='consistent'):
        if mass not in MASSES:
            raise CAInputError(f'mass is one of {", ".join(MASSES)}, not {mass!r}.')
        if int(degree) < 1:
            raise CAInputError(f'A Lagrange element has degree 1 or more, not {degree}.')
        if pde.interfaces:
            raise CAInputError('The finite-element discretiser does not handle interfaces yet: '
                               'join the domains into one.')
        pde.require_values()
        self.pde, self.degree, self.mass = pde, int(degree), mass
        self.cells = {}
        for d in pde.domains:
            n = cells[d.name] if isinstance(cells, dict) else cells
            n = tuple(int(c) for c in n) if isinstance(n, (tuple, list)) else (int(n),) * pde.dim
            if len(n) != pde.dim or min(n) < 1:
                raise CAInputError(f'Domain {d.name!r} needs {pde.dim} cell count(s) of at least '
                                   f'1, one per axis, not {n}.')
            self.cells[d.name] = n

    @staticmethod
    def _corners(pde, domain):
        '''The lower and upper corners of ``domain``'s mesh, at the parameters' values.'''
        values = {pde.symbols[k]: v for k, v in pde.domain_parameters(domain.name).items()}
        mesh = domain.mesh.xreplace(values)
        return [float(v) for v in mesh.lower], [float(v) for v in mesh.upper]

    def _numbers(self, expr, domain):
        '''``expr`` on ``domain`` with every parameter at its value.'''
        values = {self.pde.symbols[k]: v for k, v in self.pde.domain_parameters(domain).items()}
        return sp.sympify(sp.sympify(expr).xreplace(values))

    def _split(self, field_name, domain):
        '''The equation of ``field_name`` on ``domain`` as ``(operator terms, pointwise)``: each
        operator term ``(kind, coefficient, argument)``, kind ``'div'`` or ``'grad'``, the
        coefficient and argument with the parameters at their values.'''
        pde = self.pde
        where = f'equation of {field_name}'
        rhs = _as_operators(pde.rhs_written[field_name], pde.dim, where)
        coordinates = set(pde.coordinates)
        terms, pointwise = [], sp.S.Zero
        functions = [pde.function(f) for f in pde.fields]
        for term in sp.Add.make_args(sp.expand(rhs, deep=False)):
            if not _has_operator(term):
                pointwise += term
                continue
            ops = [a for a in sp.Mul.make_args(term) if _has_operator(a)]
            outer = ops[0] if len(ops) == 1 else None
            if outer is None or not _operator(outer):
                raise CAInputError(f'{where}: finite elements need each operator term to be a '
                                   f'coefficient times one operator; {term} is not.')
            coefficient = self._numbers(term / outer, domain)
            kind = str(outer.func)
            argument = outer.args[0]
            if kind == 'laplace':
                kind, argument = 'div', OPERATORS['grad'](argument)
            argument = self._numbers(argument, domain)
            if coefficient.free_symbols - coordinates or any(coefficient.has(f) for f in functions):
                raise CAInputError(f'{where}: the coefficient of {outer} may depend only on the '
                                   f'coordinates and the parameters, not {coefficient}.')
            stand_ins = {f: sp.Dummy() for f in functions}
            if argument.xreplace(stand_ins).free_symbols - coordinates - set(stand_ins.values()):
                raise CAInputError(f'{where}: {outer} may depend only on the fields, the '
                                   f'coordinates and the parameters on finite elements.')
            if kind == 'div' and any(_operator(a) and str(a.func) == 'div'
                                     for a in sp.preorder_traversal(argument)):
                raise CAInputError(f'{where}: {outer} nests div.')
            _linear_in(argument, functions, where)
            terms.append((kind, coefficient, argument))
        return terms, pointwise

    def _mesh(self, domain):
        '''The dolfinx mesh of ``domain``, with its boundaries tagged 1, 2, ... in the order of
        ``domain.mesh.boundaries``, and its lower and upper corners.'''
        MPI, dolfinx, _ = _dolfinx()
        from dolfinx import mesh as dmesh
        lower, upper = self._corners(self.pde, domain)
        n = self.cells[domain.name]
        if domain.mesh.type == 'straight_line':
            mesh = dmesh.create_interval(MPI.COMM_SELF, n[0], [lower[0], upper[0]])
        elif domain.mesh.type == 'rectangle':
            mesh = dmesh.create_rectangle(MPI.COMM_SELF, [lower, upper], list(n),
                                          dmesh.CellType.quadrilateral)
        else:
            raise CAInputError(f'Finite elements cannot mesh a {domain.mesh.type}.')
        fdim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(fdim, mesh.topology.dim)
        facets, tags = [], []
        for tag, (axis, side) in enumerate(domain.mesh.boundaries.values(), 1):
            at = (lower, upper)[side][axis]
            found = dmesh.locate_entities_boundary(
                mesh, fdim, lambda x, a=axis, b=at: np.isclose(x[a], b))
            facets.append(found)
            tags.append(np.full(len(found), tag, dtype=np.int32))
        facets, tags = np.concatenate(facets), np.concatenate(tags)
        by = np.argsort(facets)
        return mesh, dmesh.meshtags(mesh, fdim, facets[by], tags[by]), lower, upper

    def discretise(self, in_variables=()):
        MPI, dolfinx, ufl = _dolfinx()
        from dolfinx import fem
        pde = self.pde
        unknown = sorted(set(in_variables) - set(pde.parameters))
        if unknown:
            raise CAInputError(f'{", ".join(unknown)} is not a parameter of {pde.name}.')
        params = [pde.symbols[name] for name in pde.parameters if name not in in_variables]
        nf, dim = len(pde.fields), pde.dim
        functions = [pde.function(f) for f in pde.fields]
        blocks = {'mass': [], 'operator': [], 'source_mass': []}
        values, load, pointwise, states, free, initial = [], [], [], [], [], []
        spaces, membrane_nodes, node_outputs, bases = [], [], {}, {}
        offset = 0
        for domain in pde.domains:
            d = domain.name
            own = pde.substitutions(d)
            mesh, facet_tags, lower, upper = self._mesh(domain)
            V = fem.functionspace(mesh, ('Lagrange', self.degree))
            scale = max(b - a for a, b in zip(lower, upper))
            coords = np.round(V.tabulate_dof_coordinates()[:, :dim] / scale, 12) * scale + 0.0
            order = np.lexsort(coords.T)  # position k <- dolfinx dof order[k]
            ndof = len(order)
            points = [tuple(float(c) for c in coords[j]) for j in order]
            rows = {(f, k): offset + k * nf + i for k in range(ndof) for i, f in enumerate(pde.fields)}
            space = DomainSpace(d, self.cells[d], self.degree, points, {}, rows)
            u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
            ds = ufl.Measure('ds', domain=mesh, subdomain_data=facet_tags)
            to_ufl = lambda fields: _UFL(ufl, mesh, fields)  # noqa: E731
            at_point = lambda k: dict(zip(pde.coordinates, points[k]))  # noqa: E731

            def assemble(form):
                '''A dolfinx bilinear form as a scipy matrix over the positions.'''
                A = fem.assemble_matrix(fem.form(form)).to_scipy()
                return A[order][:, order]

            def place(block, i, j, A):
                '''Put ``A`` (positions x positions) at field rows i, columns j.'''
                A = sps.coo_matrix(A)
                blocks[block].append((offset + A.row * nf + i, offset + A.col * nf + j, A.data))

            plain = assemble(u * v * ufl.dx)
            for i, f in enumerate(pde.fields):
                c = self._numbers(pde.time_coefficients[f], d)
                if c.has(T) or c.free_symbols - set(pde.coordinates):
                    raise CAInputError(f'The time coefficient of {f} may depend only on the '
                                       f'coordinates and the parameters on finite elements, not '
                                       f'{c}.')
                M = assemble(to_ufl({})(c) * u * v * ufl.dx)
                lump = self.mass == 'lumped'
                place('mass', i, i, sps.diags(np.asarray(M.sum(axis=1)).ravel()) if lump else M)
                place('source_mass', i, i,
                      sps.diags(np.asarray(plain.sum(axis=1)).ravel()) if lump else plain)

            # the degrees of freedom on each boundary; a dirichlet condition sets its own
            on = {name: {k for k in range(ndof)
                         if abs(points[k][axis] - (lower, upper)[side][axis]) <= 1e-9 * scale}
                  for name, (axis, side) in domain.mesh.boundaries.items()}
            dirichlet = {(bc.field, bc.boundary): bc for bc in pde.boundary_conditions
                         if bc.domain == d and bc.type == 'dirichlet'}
            neumann = {(bc.field, bc.boundary): bc for bc in pde.boundary_conditions
                       if bc.domain == d and bc.type == 'neumann'}
            for f in pde.fields:
                for k in range(ndof):
                    set_by = next((dirichlet[(f, b)] for b in on
                                   if k in on[b] and (f, b) in dirichlet), None)
                    space.values[(f, k)] = (set_by.value.xreplace(own) if set_by else
                                            sp.Symbol(f'{f}__{d}_{k}', real=True))

            # operator terms: volume forms in the matrix, boundary fluxes in the load
            flux = {}
            splits = {f: self._split(f, d) for f in pde.fields}
            for i, f in enumerate(pde.fields):
                terms = splits[f][0]
                for j, g in enumerate(pde.fields):
                    others = {pde.function(h): 0.0 for h in pde.fields if h != g}
                    forms = []
                    for kind, coefficient, argument in terms:
                        if not argument.has(pde.function(g)):
                            continue
                        convert = to_ufl({pde.function(g): u, **others})
                        c, F = convert(coefficient), convert(argument)
                        if kind == 'grad':
                            forms.append(c * _scalar(ufl.grad(F)) * v * ufl.dx)
                        else:
                            forms.append(-ufl.inner(_along(ufl, F), ufl.grad(c * v)) * ufl.dx)
                    if forms:
                        place('operator', i, j, assemble(sum(forms[1:], forms[0])))
                for kind, coefficient, argument in terms:
                    if kind != 'div':
                        continue
                    for tag, b in enumerate(domain.mesh.boundaries, 1):
                        if (f, b) in dirichlet:
                            continue
                        for k, value in self._flux(coefficient, argument, b, neumann, space,
                                                   lambda form: fem.assemble_vector(fem.form(
                                                       form * v * ds(tag))).array[order],
                                                   to_ufl({}), on[b], own, lower, upper).items():
                            flux[(f, k)] = flux.get((f, k), sp.S.Zero) + value

            # pointwise terms at every degree of freedom
            weights = self._region_weights(fem, ufl, V, order)
            membranes = pde.membranes_on(d)
            node_outputs[d] = []
            for k in range(ndof):
                node = {pde.function(f): space.values[(f, k)] for f in pde.fields}
                local = {pde.symbols[t.name]: weights(t.regions, d)[k] * t.expression
                         for t in pde.local_terms}
                at = lambda e: (sp.sympify(e).xreplace(local)  # noqa: E731
                                .xreplace(node).xreplace(own).subs(at_point(k)))
                out_subs = {}
                for membrane in membranes:
                    w = sp.S.One if membrane.regions is None else weights(membrane.regions, d)[k]
                    if w == 0:  # outside its regions: its outputs are 0 here
                        out_subs.update({pde.symbols[n]: sp.S.Zero for n in membrane.outputs})
                        continue
                    outs = {name: sp.Symbol(f'{name}__{d}_{k}', real=True)
                            for name in membrane.outputs}
                    membrane_nodes.append(MembraneNode(
                        membrane, d, k, {var: at(e) for var, e in membrane.inputs.items()}, outs))
                    out_subs.update({pde.symbols[n]: w * s for n, s in outs.items()})
                node_outputs[d].append(out_subs)
                for f in pde.fields:
                    row = rows[(f, k)]
                    value = space.values[(f, k)]
                    values.append(value)
                    pointwise.append(at(splits[f][1].xreplace(out_subs)))
                    load.append(flux.get((f, k), sp.S.Zero))
                    if isinstance(value, sp.Symbol):
                        states.append(value)
                        free.append(row)
                        start = pde.initial[f]
                        initial.append(start if start == 'steady_state'
                                       else start.xreplace(own).subs(at_point(k)))
            bases[d] = (mesh, V, order)
            spaces.append(space)
            offset += ndof * nf

        def matrix(block):
            parts = blocks[block]
            if not parts:
                return sps.csr_matrix((offset, offset))
            r, c, x = (np.concatenate(p) for p in zip(*parts))
            return sps.csr_matrix((x, (r, c)), shape=(offset, offset))

        def node_values(o):
            space = next(s for s in spaces if s.name == o.domain)
            own = pde.substitutions(o.domain)
            vals = [o.expression.xreplace(node_outputs[o.domain][k]).xreplace(
                {pde.function(f): space.values[(f, k)] for f in pde.fields}).xreplace(own)
                for k in range(len(space.points))]
            if o.coordinates is None:
                return NodeValues(o.name, o.domain, vals, None)
            where = tuple(c.xreplace(own) for c in o.coordinates)
            point = [float(self._numbers(c, o.domain)) for c in where]
            return NodeValues(o.name, o.domain, vals, where[0] if dim == 1 else where,
                              _basis_at(*bases[o.domain], point))

        return FiniteElementSystem(
            params, states, free, values, matrix('mass'), matrix('operator'),
            matrix('source_mass'), load, pointwise, initial, spaces, membrane_nodes,
            in_variables=[(pde.symbols[k], float(pde.parameters[k])) for k in in_variables],
            point_values=[node_values(p) for p in pde.point_values],
            outputs=[node_values(o) for o in pde.outputs])

    def _flux(self, coefficient, argument, boundary, neumann, space, integrate, to_ufl, dofs,
              own, lower, upper):
        '''``{dof: int(coefficient * F . n * phi_dof)}`` over ``boundary`` (``F`` =
        ``argument``): each field's normal gradient there is its neumann condition's value
        (``integrate(form)`` gives ``int(form * phi_k)`` over the boundary, per position).
        A part of the flux that is no gradient (1D only, ``v*c``) is taken at the boundary's
        degree of freedom, each field at its value there.'''
        grad = OPERATORS['grad']
        out = {}
        for f in self.pde.fields:
            g = grad(self.pde.function(f))
            if not argument.has(g):
                continue
            bc = neumann.get((f, boundary))
            if bc is None:
                raise CAInputError(f'The flux {argument} through the {boundary} of '
                                   f'{space.name!r} needs a neumann condition on {f}.')
            stand_in = sp.Dummy()
            along = sp.diff(argument.xreplace({g: stand_in}), stand_in)
            weights = integrate(to_ufl(coefficient * along))
            for k in np.flatnonzero(np.abs(weights) > 1e-14):
                out[int(k)] = out.get(int(k), sp.S.Zero) + float(weights[k]) * bc.value.xreplace(own)
        rest = argument.xreplace({grad(f): 0 for f in (self.pde.function(h)
                                                       for h in self.pde.fields)})
        if rest != 0:  # a scalar flux in 1D: the boundary is the one degree of freedom there
            (k,) = dofs
            axis, side = self.pde.domain(space.name).mesh.boundaries[boundary]
            n = 1 if side else -1
            at = {X: (lower, upper)[side][0]}
            value = (n * coefficient * rest).subs(at).xreplace(
                {self.pde.function(f): space.values[(f, k)] for f in self.pde.fields})
            out[k] = out.get(k, sp.S.Zero) + value
        return out

    def _region_weights(self, fem, ufl, V, order):
        '''``weights(regions, domain)``: per position, ``int(f phi_k) / int(phi_k)``, ``f``
        each cell's covered fraction (at the parameters' values).'''
        mesh, dim = V.mesh, self.pde.dim
        DG = fem.functionspace(mesh, ('DG', 0))
        corners = mesh.geometry.x[:, :dim][mesh.geometry.dofmap]  # cell, vertex, axis
        lo, hi = corners.min(axis=1), corners.max(axis=1)
        v = ufl.TestFunction(V)
        mass = fem.assemble_vector(fem.form(v * ufl.dx)).array[order]
        cache = {}

        def weights(regions, domain):
            key = id(regions)
            if key not in cache:
                values = {self.pde.symbols[k]: x
                          for k, x in self.pde.domain_parameters(domain).items()}
                mine = [r.shape.xreplace(values) for r in regions if r.domain == domain]
                frac = fem.Function(DG)
                cells = DG.dofmap.list[:, 0]
                frac.x.array[cells] = [float(overlap(mine, tuple(a), tuple(b))) if mine else 0.0
                                       for a, b in zip(lo, hi)]
                cache[key] = fem.assemble_vector(fem.form(frac * v * ufl.dx)).array[order] / mass
            return cache[key]
        return weights


def _basis_at(mesh, V, order, point):
    '''Each basis function of ``V`` at ``point`` (its coordinates), by position.'''
    from dolfinx import fem, geometry
    point = np.array([list(point) + [0.0] * (3 - len(point))])
    tree = geometry.bb_tree(mesh, mesh.topology.dim)
    cells = geometry.compute_colliding_cells(mesh, geometry.compute_collisions_points(tree, point),
                                             point)
    cell = cells.links(0)[0]
    out = np.zeros(len(order))
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    phi = fem.Function(V)
    for j in V.dofmap.cell_dofs(cell):
        phi.x.array[:] = 0.0
        phi.x.array[j] = 1.0
        out[position[j]] = phi.eval(point, [cell])[0]
    return out.tolist()
