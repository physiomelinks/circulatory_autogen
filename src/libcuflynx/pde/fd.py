'''
Finite differences: a :class:`~libcuflynx.pde.definition.PDEDefinition` turned into ODEs at the
nodes of a grid (the method of lines), built symbolically with SymPy so that a solver can print
them as code and differentiate them.

Each domain gets ``nodes`` equally spaced nodes, at both its ends (``x_i = i h``,
``h = length / (nodes - 1)``); the spacing stays an expression in the parameters, so a geometry
parameter can be calibrated. Each derivative in x is replaced by a stencil the user chooses per
term (``schemes``): ``{'order': p}``, a centred stencil accurate to order p, or
``{'offsets': [...]}``, the node offsets to use (``[-1, 0]`` is first-order upwind). The weights
come from :func:`sympy.finite_diff_weights`. Near an end, a stencil is shifted to stay on the
nodes it may use: the domain's nodes and, at a neumann end, one ghost node set by the boundary
condition, discretised to the stencil's order. A dirichlet end's node is not a state: its value
is the condition.

What the definition leaves to the solver stays as symbols in the rates: each membrane output at
each node (``I_ion__cable_3``) and each in port (its own name). A local term or an in port with
regions acts at a node in proportion to the overlap of the node's cell (``[x_i - h/2,
x_i + h/2]``, clipped to the domain) with its regions, so a region that ends between nodes
gives a result that converges with the grid instead of jumping as a node crosses its end.
Derived parameters and each domain's own parameter values are substituted, so the rates are in
the parameters' defaults only. Out ports and outputs are given as their expression at every
node of their domain, for the solver to interpolate at their point (and delay).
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
    '''An out port or output: its expression at each node of its domain.'''
    name: str
    domain: str
    values: list  # Expr in the states, membrane output symbols, parameters and t, per node
    x: sp.Expr = None  # where it is read (the solver interpolates); None: at every node
    delay: sp.Expr = sp.S.Zero


@dataclass
class SemiDiscreteSystem:
    '''``d states[k] / dt = rates[k]``, in the parameters ``parameters`` and t.'''
    parameters: list  # Symbols, in the definition's order
    states: list  # Symbols: each field at each node that is not set by a dirichlet condition
    rates: list
    initial: list  # Expr per state, or 'steady_state'
    grids: list
    membrane_nodes: list
    in_ports: list = field(default_factory=list)  # (Symbol in the rates, default value)
    out_ports: list = field(default_factory=list)  # NodeValues
    outputs: list = field(default_factory=list)  # NodeValues


def stencil(derivative, offsets):
    '''The weights of the ``derivative``-th derivative at offset 0 on nodes ``offsets``
    (unit spacing): exact rationals.'''
    offsets = [sp.Integer(o) for o in offsets]
    return sp.finite_diff_weights(derivative, offsets, 0)[derivative][-1]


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


def overlap(regions, lo, hi):
    '''The fraction of the cell ``[lo, hi]`` inside the union of ``regions`` (intervals
    assumed not to overlap one another).'''
    return sp.Add(*[sp.Max(0, sp.Min(hi, r.stop) - sp.Max(lo, r.start)) for r in regions]) / (hi - lo)


class FiniteDifference:
    '''A finite-difference discretiser. ``nodes`` is the node count of every domain, or
    ``{domain: count}``. ``schemes`` maps a derivative as the definition writes it after
    parsing (``'Derivative(V(x, t), (x, 2))'``) or a field's name with its derivative order
    (``'V:2'``), or ``'default'``, to ``{'order': p}`` or ``{'offsets': [...]}``.'''

    def __init__(self, pde, nodes, schemes=None):
        if any(d.geometry != 'segment' for d in pde.domains):
            raise CAInputError('The finite-difference discretiser handles segments only.')
        if pde.interfaces:
            raise CAInputError('The finite-difference discretiser does not handle interfaces yet: '
                               'join the domains into one, or use the FEniCS discretiser.')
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

    def _ghost_order(self, field_name):
        '''The accuracy the first-derivative condition setting a neumann ghost node needs: the
        field's scheme accuracy plus its highest x derivative's order less one (the ghost's
        error is divided by h to that power).'''
        u = self.pde.function(field_name)
        found = [d for rhs in self.pde.rhs.values() for d in rhs.atoms(sp.Derivative)
                 if d.expr == u]
        if not found:
            return DEFAULT_ORDER
        d = max(found, key=lambda d: d.derivative_count)
        return self._offsets(d)[1] + d.derivative_count - 1

    def discretise(self):
        pde = self.pde
        params = [pde.symbols[name] for name in pde.parameters]
        states, rates, initial, grids, membrane_nodes = [], [], [], [], []
        node_outputs = {}  # domain -> per node {membrane output Symbol: its node Symbol}

        for domain in pde.domains:
            d, n = domain.name, self.nodes[domain.name]
            own = pde.substitutions(d)
            length = domain.length.xreplace(own)
            h = sp.simplify(length / (n - 1))
            xs = [i * h for i in range(n)]
            grid = DomainGrid(d, n, h, xs, {})
            dirichlet = {(bc.field, bc.end): bc for bc in pde.boundary_conditions
                         if bc.domain == d and bc.type == 'dirichlet'}
            neumann = {(bc.field, bc.end): bc for bc in pde.boundary_conditions
                       if bc.domain == d and bc.type == 'neumann'}
            for f in pde.fields:
                for i in range(n):
                    end = 'start' if i == 0 else 'end' if i == n - 1 else None
                    if end and (f, end) in dirichlet:
                        grid.values[(f, i)] = dirichlet[(f, end)].value.xreplace(own)
                    else:
                        grid.values[(f, i)] = sp.Symbol(f'{f}__{d}_{i}', real=True)
                # a ghost node beyond each neumann end, from the condition at the field's order
                p = self._ghost_order(f)
                for end, ghost, sign in (('start', -1, -1), ('end', n, 1)):
                    if (f, end) not in neumann:
                        continue
                    base = 0 if end == 'start' else n - 1
                    offsets = list(range(-1, p)) if end == 'start' else list(range(-p + 1, 2))
                    weights = stencil(1, offsets)
                    g = sp.Symbol('ghost')
                    terms = [w * (g if base + o == ghost else grid.values[(f, base + o)])
                             for o, w in zip(offsets, weights)]
                    value = neumann[(f, end)].value.xreplace(own)
                    grid.values[(f, ghost)] = sp.solve(sp.Add(*terms) / h - sign * value, g)[0]
            grids.append(grid)

            def weight(regions, i):
                mine = [r for r in regions if r.domain == d]
                if not mine:
                    return sp.S.Zero
                lo, hi = (xs[i] - h / 2 if i else 0), (xs[i] + h / 2 if i < n - 1 else length)
                return overlap([type(r)(d, r.start.xreplace(own), r.stop.xreplace(own))
                                for r in mine], lo, hi)

            membrane = pde.membrane_on(d)
            node_outputs[d] = []
            for i in range(n):
                x_i = xs[i]
                node = {pde.function(f): grid.values[(f, i)] for f in pde.fields}
                regional = {pde.symbols[p.name]: weight(p.regions, i) * pde.symbols[p.name]
                            for p in pde.in_ports() if p.regions is not None}
                local = {pde.symbols[term.name]: weight(term.regions, i)
                         * term.expression.xreplace(regional)
                         for term in pde.local_terms}
                at = dict(node=node, local=local, regional=regional, own=own, x_i=x_i)
                outs = {}
                if membrane:
                    outs = {name: sp.Symbol(f'{name}__{d}_{i}', real=True) for name in membrane.outputs}
                    inputs = {v: self._at_node(e, **at) for v, e in membrane.inputs.items()}
                    membrane_nodes.append(MembraneNode(membrane, d, i, inputs, outs))
                out_subs = {pde.symbols[k]: v for k, v in outs.items()}
                node_outputs[d].append(out_subs)
                for f in pde.fields:
                    u_i = grid.values[(f, i)]
                    if not isinstance(u_i, sp.Symbol):
                        continue
                    rhs = self._derivatives(pde.rhs[f], grid, f, i)
                    rhs = self._at_node(rhs.xreplace(out_subs), **at)
                    coefficient = self._at_node(pde.time_coefficients[f], **at)
                    states.append(u_i)
                    rates.append(rhs / coefficient)
                    start = pde.initial[f]
                    initial.append(start if start == 'steady_state'
                                   else start.xreplace(own).subs(X, x_i))

        def node_values(o, delay=sp.S.Zero):
            grid = next(g for g in grids if g.name == o.domain)
            own = pde.substitutions(o.domain)
            values = [o.expression.xreplace(node_outputs[o.domain][i]).xreplace(
                {pde.function(f): grid.values[(f, i)] for f in pde.fields}).xreplace(own)
                for i in range(grid.nodes)]
            x = None if o.x is None else o.x.xreplace(own)
            return NodeValues(o.name, o.domain, values, x, delay.xreplace(own))

        return SemiDiscreteSystem(
            params, states, rates, initial, grids, membrane_nodes,
            in_ports=[(pde.symbols[p.name], p.default) for p in pde.in_ports()],
            out_ports=[node_values(p, p.delay) for p in pde.out_ports()],
            outputs=[node_values(o) for o in pde.outputs])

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

    def _at_node(self, expr, node, local, regional, own, x_i):
        # in ports first: a local term's value already has its in ports weighted
        return expr.xreplace(regional).xreplace(local).xreplace(node).xreplace(own).subs(X, x_i)
