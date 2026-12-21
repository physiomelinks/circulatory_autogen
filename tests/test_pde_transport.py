'''A transport equation through every discretiser and solver: a Gaussian pulse carried along a
tube, diffusing and decaying (advection_diffusion_pde.json), checked against its exact solution.
The cable tests cover diffusion with reaction; this covers a first derivative in x (advection,
upwind or centred) and a flux div(D grad(c) - v c) that is not a gradient alone.'''

import shutil

import numpy as np
import pytest
import sympy as sp

from libcuflynx.pde import load_pde_definition
from libcuflynx.pde.definition import X, T
from libcuflynx.pde.verification import boundary_residual, observed_orders

from test_pde_definition import _path, _solution_error

T_END = 0.4  # the pulse moves from x = 0.25 to 0.65, well inside the tube
UPWIND = {'c:1': {'offsets': [-1, 0]}}


def _pde():
    return load_pde_definition(_path('advection_diffusion_pde.json'))


def pulse(pde):
    v, D, k, c0, x0, s0 = (pde.symbols[n] for n in ('v', 'D', 'k', 'c0', 'x0', 's0'))
    s2 = s0 ** 2 + 2 * D * T
    return {'c': c0 * s0 / sp.sqrt(s2) * sp.exp(-(X - x0 - v * T) ** 2 / (2 * s2) - k * T)}


def test_the_pulse_solves_the_transport_equation():
    pde = _pde()
    exact = pulse(pde)
    c = pde.function('c')
    # symbolic in the parameters: their float values would leave round-off in simplify
    assert sp.simplify(sp.diff(exact['c'], T) - pde.rhs['c'].subs(c, exact['c']).doit()) == 0
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    for value in boundary_residual(pde, exact).values():
        assert abs(float(value.subs(T, 0.3))) < 1e-14
    assert sp.simplify((exact['c'].subs(T, 0) - pde.initial['c']).subs(values)) == 0
    v, D, k = (pde.symbols[n] for n in ('v', 'D', 'k'))
    assert sp.expand(pde.rhs['c'] - (D * sp.Derivative(c, (X, 2)) - v * sp.Derivative(c, X)
                                     - k * c)) == 0


@pytest.mark.parametrize('schemes, grid, counts, order', [
    (UPWIND, 'vertex', (81, 161, 321), 1),
    ({'default': {'order': 2}}, 'vertex', (41, 81, 161), 2),
    ({'default': {'order': 2}}, 'cell', (40, 80, 160), 2),
    ({'default': {'order': 4}}, 'vertex', (41, 81, 161), 4),
])
def test_fd_transport_converges_at_the_schemes_order(schemes, grid, counts, order):
    pde = _pde()
    h, e = zip(*[_solution_error(pde, pulse(pde), {}, n, schemes, grid, T_END)[::-1]
                 for n in counts])
    orders = observed_orders(h, e)
    assert min(orders) > order - 0.3, (orders, e)


@pytest.mark.skipif(shutil.which('cmake') is None or not (shutil.which('cc') or shutil.which('gcc')),
                    reason='needs CMake and a C compiler')
@pytest.mark.parametrize('schemes, counts, order', [
    (UPWIND, (81, 161, 321), 1),
    ({'default': {'order': 2}}, (41, 81, 161), 2),
])
def test_cvode_transport_converges_at_the_schemes_order(tmp_path, schemes, counts, order):
    from libcuflynx.generators.cpp.batched import BatchedBuildError
    from libcuflynx.pde.cvode import MethodOfLines
    from libcuflynx.pde.fd import FiniteDifference
    pde = _pde()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify((X, T), pulse(pde)['c'].subs(values))
    h, e = [], []
    for n in counts:
        system = FiniteDifference(pde, n, schemes).discretise()
        try:
            mol = MethodOfLines(system, parent=str(tmp_path))
        except BatchedBuildError as exc:
            pytest.skip(f'needs SUNDIALS 6 or later with KLU (set SUNDIALS_DIR): {exc}'[:500])
        (g,) = system.grids
        x = np.array([float(g.x[int(str(s).rsplit('_', 1)[1])].subs(values)) for s in system.states])
        index = [mol.index[s] for s in system.states]
        y = mol.run([T_END], rtol=1e-10, atol=1e-12)[-1, index]
        h.append(float(g.spacing.subs(values)))
        e.append(np.max(np.abs(y - u(x, T_END))))
    orders = observed_orders(h, e)
    assert min(orders) > order - 0.3, (orders, e)


@pytest.mark.parametrize('degree, order', [(1, 2), (2, 3)])
def test_fe_transport_converges_at_the_elements_order(degree, order):
    pytest.importorskip('dolfinx', reason='dolfinx not installed (conda install fenics-dolfinx)')
    from libcuflynx.pde.fem import FiniteElement
    from test_pde_fem import _solve, _state_x
    pde = _pde()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify((X, T), pulse(pde)['c'].subs(values))
    h, e = [], []
    for cells in (20, 40, 80):
        system = FiniteElement(pde, cells, degree).discretise()
        x = _state_x(system)
        e.append(np.max(np.abs(_solve(pde, system, {}, u(x, 0), T_END) - u(x, T_END))))
        h.append(1.0 / cells)
    orders = observed_orders(h, e)
    assert min(orders) > order - 0.3, (orders, e)
