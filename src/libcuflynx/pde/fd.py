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
each node (``I_ion__cable_3``), and each coupling's (possibly delayed) value
(``V_pre__coupling``), zeroed outside the coupling's targets by an indicator of the region.
Local terms are written into the rates with the same indicators.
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
class CouplingSource:
    coupling: object  # definition.Coupling
    symbol: sp.Symbol  # its value in the rates
    domain: str
    values: list  # the coupled expression at each node of the source domain
    x: sp.Expr  # where on the source domain it is read (the solver interpolates)


@dataclass
class SemiDiscreteSystem:
    '''``d states[k] / dt = rates[k]``, in the parameters ``parameters`` and t.'''
    parameters: list  # Symbols, in the definition's order
    states: list  # Symbols: each field at each node that is not set by a dirichlet condition
    rates: list
    initial: list  # Expr per state, or 'steady_state'
    grids: list
    membrane_nodes: list
    couplings: list
    outputs: list = field(default_factory=list)  # (name, Expr in the states) at its point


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


def _indicator(region, x):
    return sp.Piecewise((1, sp.And(x >= region.start, x <= region.stop)), (0, True))


class FiniteDifference:
    '''A finite-difference discretiser. ``nodes`` is the node count of every domain, or
    ``{domain: count}``. ``schemes`` maps a derivative as the definition writes it after
    parsing (``'Derivative(V(x, t), (x, 2))'``) or a field's name with its derivative order
    (``'V:2'``), or ``'default'``, to ``{'order': p}`` or ``{'offsets': [...]}``.'''

    def __init__(self, pde, nodes, schemes=None):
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
        states, rates, initial, grids = [], [], [], []
        membrane_nodes, couplings, outputs = [], [], []

        coupling_symbols = {c.name: sp.Symbol(f'{c.name}__coupling', real=True)
                            for c in pde.couplings}

        for domain in pde.domains:
            d, n = domain.name, self.nodes[domain.name]
            own = {pde.symbols[k]: v for k, v in domain.parameters.items()}
            h = sp.simplify(domain.length.subs(own) / (n - 1))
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
                        grid.values[(f, i)] = dirichlet[(f, end)].value.subs(own)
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
                    value = neumann[(f, end)].value.subs(own)
                    grid.values[(f, ghost)] = sp.solve(sp.Add(*terms) / h - sign * value, g)[0]
            grids.append(grid)

            membrane = pde.membrane_on(d)
            for i in range(n):
                x_i = xs[i]
                node = {pde.function(f): grid.values[(f, i)] for f in pde.fields}
                local = {pde.symbols[term.name]: sp.Add(*[
                    _indicator(r, x_i) for r in term.regions if r.domain == d]) * term.expression
                    for term in pde.local_terms}
                coupled = {pde.symbols[c.name]: sp.Add(*[
                    _indicator(r, x_i) for r in c.targets if r.domain == d]) * coupling_symbols[c.name]
                    for c in pde.couplings}
                outs = {}
                if membrane:
                    outs = {name: sp.Symbol(f'{name}__{d}_{i}', real=True) for name in membrane.outputs}
                    inputs = {v: self._at_node(e, node, local, coupled, own, x_i)
                              for v, e in membrane.inputs.items()}
                    membrane_nodes.append(MembraneNode(membrane, d, i, inputs, outs))
                out_subs = {pde.symbols[k]: v for k, v in outs.items()}
                for f in pde.fields:
                    u_i = grid.values[(f, i)]
                    if not isinstance(u_i, sp.Symbol):
                        continue
                    rhs = self._derivatives(pde.rhs[f], grid, f, i)
                    rhs = self._at_node(rhs.subs(out_subs), node, local, coupled, own, x_i)
                    coefficient = self._at_node(pde.time_coefficients[f], node, local, coupled,
                                                own, x_i)
                    states.append(u_i)
                    rates.append(rhs / coefficient)
                    start = pde.initial[f]
                    initial.append(start if start == 'steady_state'
                                   else start.subs(own).subs(X, x_i))

        for c in pde.couplings:
            grid = next(g for g in grids if g.name == c.source_domain)
            own = {pde.symbols[k]: v for k, v in pde.domain(c.source_domain).parameters.items()}
            values = []
            for i in range(grid.nodes):
                node = {pde.function(f): grid.values[(f, i)] for f in pde.fields}
                values.append(c.expression.subs(node).subs(own))
            couplings.append(CouplingSource(c, coupling_symbols[c.name], c.source_domain, values,
                                            c.source_x.subs(own)))
        for o in pde.outputs:
            outputs.append(o)
        return SemiDiscreteSystem(params, states, rates, initial, grids, membrane_nodes, couplings,
                                  outputs)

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

    def _at_node(self, expr, node, local, coupled, own, x_i):
        return expr.xreplace(local).xreplace(coupled).xreplace(node).subs(own).subs(X, x_i)
