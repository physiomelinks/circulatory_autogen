'''
Finite differences: a :class:`~libcuflynx.pde.definition.PDEDefinition` turned into ODEs at the
nodes of a grid (the method of lines), built symbolically with SymPy so that a solver can print
them as code and differentiate them.

Every domain is a ``straight_line`` from ``a`` to ``b`` (a rectangle is for
:class:`~libcuflynx.pde.fem.FiniteElement`). Each gets ``nodes`` equally spaced nodes. On the
default vertex grid they lie at both its ends (``x_i = a + i h``, ``h = (b - a) / (nodes - 1)``);
on the cell grid (``grid='cell'``) the domain is split into ``nodes`` equal cells with a node at
each centre (``x_i = a + (i + 1/2) h``, ``h = (b - a) / nodes``), so the end faces lie half a cell
beyond the end nodes. The node counts are fixed; the spacing, the stencils' weights, the regions'
weights and the point values' weights stay expressions in the parameters, so a length, a
region's bound or a point can be set at run time. Membrane nodes outside a region at the
parameters' values are left out, and :attr:`SemiDiscreteSystem.placement` holds the conditions
under which they stay out. :meth:`FiniteDifference.from_cells` takes the cell counts.

Each derivative in x is replaced by a stencil the user chooses per term (``schemes``):
``{'order': p}``, a centred stencil accurate to order p, or ``{'offsets': [...]}``, the node
offsets to use (``[-1, 0]`` is first-order upwind). The weights come from
:func:`sympy.finite_diff_weights`. Near an end, a stencil is shifted to stay on the nodes it
may use: the domain's nodes and one ghost node beyond each end with a condition, set by the
condition at the end face to the stencil's order (a neumann condition by a first-derivative
stencil there, a dirichlet condition on the cell grid by interpolation to the face). On the
second-order cell grid a sealed end is zero flux through the end face, the usual
compartmental cable. A dirichlet end's node on the vertex grid is not a state: its value is the
condition.

What the definition leaves to the solver stays as symbols in the rates: each membrane output at
each node (``I_ion__cable_3``), the parameters and the in variables (the parameters a solver sets
at every evaluation). A local term, or a membrane on regions, acts at a node in proportion to the
overlap of the node's cell (``[x_i - h/2, x_i + h/2]``, clipped to the domain on the vertex grid)
with its regions, so a region that ends between nodes gives a result that converges with the
grid instead of jumping as a node crosses its end; a membrane on regions has an instance only at
the nodes whose cell they overlap, and its outputs are 0 elsewhere. Derived parameters and each
domain's own parameter values are substituted. Point values and outputs are given as their
expression at every node of their domain, for the solver to interpolate at their point, and
at each ghost node, so a point between an end node and its face is read using the boundary
condition (a sealed end's face value on the cell grid is the end node's).
'''

from dataclasses import dataclass, field

import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.pde.definition import X, T

DEFAULT_ORDER = 2


@dataclass
class DomainGrid:
    name: str
    nodes: int
    spacing: sp.Expr  # in the parameters
    x: list  # node positions, expressions in the parameters
    values: dict  # (field, node) -> the Symbol or the dirichlet expression standing for it


@dataclass
class MembraneNode:
    membrane: object  # definition.Membrane
    domain: str
    node: int
    inputs: dict  # 'component/variable' -> Expr in states, parameters, t
    outputs: dict  # output name -> Symbol in the rates


@dataclass
class NodeValues:
    '''A point value or output: its expression at each node of its domain.'''
    name: str
    domain: str
    values: list  # Expr in the states, membrane output symbols, parameters and t, per node
    x: sp.Expr = None  # where it is read (the solver interpolates); None: at every node
    weights: list = None  # each node's weight in the value at x, where the discretiser gives it
    ghosts: dict = None  # ghost node (-1 or nodes) -> the value there, at an end where every
    # field it reads has a ghost node (its fields from the boundary condition, its membrane
    # outputs the end node's), so a value read between the end node and the end face meets
    # the boundary condition


@dataclass
class SemiDiscreteSystem:
    '''``d states[k] / dt = rates[k]``, in the parameters ``parameters``, the in variables
    and t.'''
    parameters: list  # Symbols, in the definition's order, less the in variables
    states: list  # Symbols: each field at each node that is not set by a dirichlet condition
    rates: list
    initial: list  # Expr per state, or 'steady_state'
    grids: list
    membrane_nodes: list
    in_variables: list = field(default_factory=list)  # (Symbol in the rates, its value)
    point_values: list = field(default_factory=list)  # NodeValues
    outputs: list = field(default_factory=list)  # NodeValues
    defaults: list = field(default_factory=list)  # each parameter's default value
    # (Expr in the parameters, what it means): each must stay <= 0 for the nodes chosen at the
    # defaults to hold (a membrane node left out, a point value's node pair)
    placement: list = field(default_factory=list)


def line_mesh(start, length, nodes, grid='vertex'):
    '''The mesh of a straight line from ``start`` of ``length`` with ``nodes`` equally spaced
    nodes: ``(spacing, positions)``, expressions in the parameters. On the vertex grid the nodes
    lie at both ends; on the cell grid at the centres of ``nodes`` equal cells.'''
    cell = grid == 'cell'
    h = sp.simplify(length / (nodes if cell else nodes - 1))
    return h, [start + ((i + sp.Rational(1, 2)) * h if cell else i * h) for i in range(nodes)]


def stencil(derivative, offsets, at=0):
    '''The weights of the ``derivative``-th derivative (0: interpolation) at ``at`` on nodes
    ``offsets`` (unit spacing): exact rationals.'''
    offsets = [sp.Integer(o) for o in offsets]
    return sp.finite_diff_weights(derivative, offsets, sp.nsimplify(at))[derivative][-1]


def centred_offsets(derivative, order):
    '''The fewest symmetric offsets giving a centred stencil of accuracy ``order`` (even).'''
    if order < 2 or order % 2:
        raise CAInputError(f'A centred stencil has an even order of at least 2, not {order}.')
    half = (derivative + order - 1) // 2
    return list(range(-half, half + 1))


def _fit(offsets, i, lo, hi):
    '''``offsets`` shifted as little as possible so that ``i + offsets`` lies in [lo, hi].'''
    shift = max(0, lo - (i + min(offsets))) - max(0, (i + max(offsets)) - hi)
    if i + min(offsets) + shift < lo:
        raise CAInputError(f'A stencil of {len(offsets)} nodes does not fit on a domain of '
                           f'{hi - lo + 1} nodes: use more nodes.')
    return [o + shift for o in offsets]


def overlap(shapes, lo, hi):
    '''The fraction of the cell from corner ``lo`` to corner ``hi`` (a coordinate each per
    axis) inside the union of ``shapes`` (:class:`~libcuflynx.pde.definition.Shape`, assumed
    not to overlap one another): per shape, the product of its overlaps on each axis.'''
    size = sp.Mul(*[h - l for l, h in zip(lo, hi)])
    return sp.Add(*[sp.Mul(*[sp.Max(0, sp.Min(h, s.upper[k]) - sp.Max(l, s.lower[k]))
                             for k, (l, h) in enumerate(zip(lo, hi))]) for s in shapes]) / size


GRIDS = ('vertex', 'cell')


class FiniteDifference:
    '''A finite-difference discretiser. ``nodes`` is the node count of every domain, or
    ``{domain: count}``. ``schemes`` maps a derivative as the definition writes it after
    parsing (``'Derivative(V(x, t), (x, 2))'``) or a field's name with its derivative order
    (``'V:2'``), or ``'default'``, to ``{'order': p}`` or ``{'offsets': [...]}``. ``grid`` is
    ``'vertex'`` (nodes at the ends) or ``'cell'`` (nodes at cell centres).'''

    @classmethod
    def from_cells(cls, pde, cells, schemes=None, grid='vertex'):
        '''A discretiser with ``cells`` equal cells along each domain (a count, or
        ``{domain: count}``): ``cells + 1`` nodes on the vertex grid, ``cells`` on the cell grid.'''
        per = {d.name: int(cells[d.name] if isinstance(cells, dict) else cells) for d in pde.domains}
        return cls(pde, {d: n if grid == 'cell' else n + 1 for d, n in per.items()}, schemes, grid)

    def __init__(self, pde, nodes, schemes=None, grid='vertex'):
        if grid not in GRIDS:
            raise CAInputError(f'grid is one of {", ".join(GRIDS)}, not {grid!r}.')
        self.grid = grid
        if any(d.mesh.type != 'straight_line' for d in pde.domains):
            raise CAInputError('Finite differences handle straight_line domains; discretise a '
                               'rectangle with FiniteElement.')
        if pde.interfaces:
            raise CAInputError('The finite-difference discretiser does not handle interfaces yet: '
                               'join the domains into one.')
        pde.require_values()
        self.pde = pde
        self.nodes = {d.name: (nodes[d.name] if isinstance(nodes, dict) else int(nodes))
                      for d in pde.domains}
        for name, n in self.nodes.items():
            if n < 3:
                raise CAInputError(f'Domain {name!r} needs at least 3 nodes, not {n}.')
        self.schemes = dict(schemes or {})

    def _offsets(self, derivative):
        '''``(offsets, accuracy)`` of the stencil the schemes give ``derivative``.'''
        field_name, order = str(derivative.expr.func), derivative.derivative_count
        scheme = (self.schemes.get(str(derivative)) or self.schemes.get(f'{field_name}:{order}')
                  or self.schemes.get('default') or {'order': DEFAULT_ORDER})
        if 'offsets' not in scheme:
            p = int(scheme.get('order', DEFAULT_ORDER))
            return centred_offsets(order, p), p
        offsets = sorted(int(o) for o in scheme['offsets'])
        accuracy = len(offsets) - order
        if accuracy < 1:
            raise CAInputError(f'{derivative}: offsets {offsets} are too few for a derivative '
                               f'of order {order}.')
        symmetric = offsets == [-o for o in reversed(offsets)]
        return offsets, accuracy + (symmetric and accuracy % 2)

    def _ghost_points(self, field_name):
        '''The node count (ghost included) of the stencil that sets a ghost node from the
        condition at the end face. On the vertex grid, a first-derivative stencil one order
        above the field's scheme accuracy plus its highest x derivative's order less one (the
        ghost's error is divided by h to that power), so the end node keeps the order. On the
        cell grid at order 2, the two nodes either side of the face (the finite-volume flux: a
        sealed end mirrors its end node, the compartmental cable), whose solution keeps order 2
        though the end cell's local error is lower; at higher orders, one node more than the
        scheme's accuracy, which keeps that order.'''
        u = self.pde.function(field_name)
        found = [d for rhs in self.pde.rhs.values() for d in rhs.atoms(sp.Derivative)
                 if d.expr == u]
        if not found:
            return DEFAULT_ORDER + 1
        d = max(found, key=lambda d: d.derivative_count)
        accuracy = self._offsets(d)[1]
        if self.grid == 'cell':
            return 2 if accuracy <= 2 else accuracy + 1
        return accuracy + d.derivative_count

    def discretise(self, in_variables=()):
        '''The semi-discrete system. ``in_variables`` names the parameters a solver sets at
        every evaluation (those on a module's in ports): they stay out of the coefficients.'''
        pde = self.pde
        unknown = sorted(set(in_variables) - set(pde.parameters))
        if unknown:
            raise CAInputError(f'{", ".join(unknown)} is not a parameter of {pde.name}.')
        params = [pde.symbols[name] for name in pde.parameters if name not in in_variables]
        states, rates, initial, grids, membrane_nodes = [], [], [], [], []
        node_states = set()  # a dirichlet value may itself be a symbol (an in variable)
        node_outputs = {}  # domain -> per node {membrane output Symbol: its node Symbol}
        defaults = {pde.symbols[k]: v for k, v in pde.parameters.items()}
        placement = []

        for domain in pde.domains:
            d, n = domain.name, self.nodes[domain.name]
            own = pde.substitutions(d)
            a = domain.mesh.lower[0].xreplace(own)
            cell = self.grid == 'cell'
            length = domain.length.xreplace(own)
            h, xs = line_mesh(a, length, n, self.grid)
            grid = DomainGrid(d, n, h, xs, {})
            dirichlet = {(bc.field, bc.boundary): bc for bc in pde.boundary_conditions
                         if bc.domain == d and bc.type == 'dirichlet'}
            neumann = {(bc.field, bc.boundary): bc for bc in pde.boundary_conditions
                       if bc.domain == d and bc.type == 'neumann'}
            for f in pde.fields:
                for i in range(n):
                    end = 'start' if i == 0 else 'end' if i == n - 1 else None
                    if end and (f, end) in dirichlet and not cell:
                        grid.values[(f, i)] = dirichlet[(f, end)].value.xreplace(own)
                    else:
                        grid.values[(f, i)] = sp.Symbol(f'{f}__{d}_{i}', real=True)
                        node_states.add(grid.values[(f, i)])
                # a ghost node beyond each end with a condition at its face (a neumann end, or
                # on the cell grid a dirichlet end), from the condition at the field's order
                points = self._ghost_points(f)
                for end, ghost, sign in (('start', -1, -1), ('end', n, 1)):
                    bc = neumann.get((f, end)) or (dirichlet.get((f, end)) if cell else None)
                    if bc is None:
                        continue
                    k = 1 if bc.type == 'neumann' else 0
                    face = ((-sp.Rational(1, 2) if end == 'start' else n - sp.Rational(1, 2))
                            if cell else (0 if end == 'start' else n - 1))
                    nodes = (list(range(-1, points - 1)) if end == 'start'
                             else list(range(n - points + 1, n + 1)))
                    if not all(i == ghost or 0 <= i < n for i in nodes):
                        raise CAInputError(f'Domain {d!r} has too few nodes for the boundary '
                                           f'condition stencil on {f}: use more nodes.')
                    g = sp.Symbol('ghost')
                    terms = [w * (g if i == ghost else grid.values[(f, i)])
                             for i, w in zip(nodes, stencil(k, nodes, face))]
                    value = bc.value.xreplace(own) * (sign if k else 1)
                    grid.values[(f, ghost)] = sp.solve(sp.Add(*terms) / h ** k - value, g)[0]
            grids.append(grid)

            def weight(regions, i):
                mine = [r for r in regions if r.domain == d]
                if not mine:
                    return sp.S.Zero
                if cell:
                    lo, hi = a + i * h, a + (i + 1) * h
                else:
                    lo = xs[i] - h / 2 if i else a
                    hi = xs[i] + h / 2 if i < n - 1 else a + length
                return overlap([r.shape.xreplace(own) for r in mine], (lo,), (hi,))

            membranes = pde.membranes_on(d)
            node_outputs[d] = []
            for i in range(n):
                x_i = xs[i]
                node = {pde.function(f): grid.values[(f, i)] for f in pde.fields}
                local = {pde.symbols[term.name]: weight(term.regions, i) * term.expression
                         for term in pde.local_terms}
                at = dict(node=node, local=local, own=own, x_i=x_i)
                out_subs = {}
                for membrane in membranes:
                    w = sp.S.One if membrane.regions is None else weight(membrane.regions, i)
                    if not float(w.xreplace(defaults)):  # outside its regions (at the
                        # parameters' values): its outputs are 0 here, while w stays 0
                        out_subs.update({pde.symbols[k]: sp.S.Zero for k in membrane.outputs})
                        if w.free_symbols:
                            placement.append((w, f'membrane {membrane.name} reaches node {i} of '
                                                 f'domain {d}, outside its regions when generated'))
                        continue
                    outs = {name: sp.Symbol(f'{name}__{d}_{i}', real=True)
                            for name in membrane.outputs}
                    inputs = {v: self._at_node(e, **at) for v, e in membrane.inputs.items()}
                    membrane_nodes.append(MembraneNode(membrane, d, i, inputs, outs))
                    out_subs.update({pde.symbols[k]: w * v for k, v in outs.items()})
                node_outputs[d].append(out_subs)
                for f in pde.fields:
                    u_i = grid.values[(f, i)]
                    if u_i not in node_states:
                        continue
                    rhs = self._derivatives(pde.rhs[f], grid, f, i)
                    rhs = self._at_node(rhs.xreplace(out_subs), **at)
                    coefficient = self._at_node(pde.time_coefficients[f], **at)
                    states.append(u_i)
                    rates.append(rhs / coefficient)
                    start = pde.initial[f]
                    initial.append(start if start == 'steady_state'
                                   else start.xreplace(own).subs(X, x_i))

        def node_values(o):
            grid = next(g for g in grids if g.name == o.domain)
            own = pde.substitutions(o.domain)
            values = [o.expression.xreplace(node_outputs[o.domain][i]).xreplace(
                {pde.function(f): grid.values[(f, i)] for f in pde.fields}).xreplace(own)
                for i in range(grid.nodes)]
            x = None if o.x is None else o.x.xreplace(own)
            read = [f for f in pde.fields if o.expression.has(pde.function(f))]
            ghosts = {ghost: o.expression.xreplace(node_outputs[o.domain][end]).xreplace(
                {pde.function(f): grid.values[(f, ghost)] for f in read}).xreplace(own)
                for ghost, end in ((-1, 0), (grid.nodes, grid.nodes - 1))
                if all((f, ghost) in grid.values for f in read)}
            return NodeValues(o.name, o.domain, values, x, ghosts=ghosts)

        return SemiDiscreteSystem(
            params, states, rates, initial, grids, membrane_nodes,
            in_variables=[(pde.symbols[k], float(pde.parameters[k])) for k in in_variables],
            point_values=[node_values(p) for p in pde.point_values],
            outputs=[node_values(o) for o in pde.outputs],
            defaults=[float(v) for k, v in pde.parameters.items() if k not in in_variables],
            placement=placement)

    def _derivatives(self, expr, grid, f, i):
        '''``expr`` with each derivative in x replaced by its stencil at node ``i``.'''
        n = grid.nodes
        subs = {}
        for d in expr.atoms(sp.Derivative):
            g = str(d.expr.func)
            lo_g = -1 if (g, -1) in grid.values else 0
            hi_g = n if (g, n) in grid.values else n - 1
            centred, _ = self._offsets(d)
            offsets = _fit(centred, i, lo_g, hi_g)
            if offsets != centred:
                # a shifted centred stencil loses an order: one more node on the inner side
                inner = max(centred) + 1 if offsets[0] > centred[0] else min(centred) - 1
                offsets = _fit(sorted(centred + [inner]), i, lo_g, hi_g)
            weights = stencil(d.derivative_count, offsets)
            subs[d] = sp.Add(*[w * grid.values[(g, i + o)] for o, w in zip(offsets, weights)]
                             ) / grid.spacing ** d.derivative_count
        return expr.xreplace(subs)

    def _at_node(self, expr, node, local, own, x_i):
        return expr.xreplace(local).xreplace(node).xreplace(own).subs(X, x_i)
