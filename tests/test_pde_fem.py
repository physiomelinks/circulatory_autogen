'''The finite-element discretiser (libcuflynx.pde.fem): its solutions of the reference cases
converge at the element's order and agree with finite differences. Needs FEniCSx (dolfinx), from
conda: the module skips without it.'''

import numpy as np
import pytest
import sympy as sp

pytest.importorskip('dolfinx', reason='dolfinx not installed (conda install fenics-dolfinx)')

from scipy.integrate import solve_ivp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

from libcuflynx.errors import CAInputError  # noqa: E402
from libcuflynx.pde import load_pde_definition, parse_pde_definition  # noqa: E402
from libcuflynx.pde.definition import X, T  # noqa: E402
from libcuflynx.pde.fd import FiniteDifference  # noqa: E402
from libcuflynx.pde.fem import FiniteElement  # noqa: E402
from libcuflynx.pde.verification import observed_orders  # noqa: E402
from test_pde_definition import (CABLE_IN_VARIABLES, EXAMPLE, REFERENCE_CASES, _cable_with_in_variables, _doc,  # noqa: E402
                                 _fd_solution, _path)


def _solve(pde, system, outputs, initial, t_end, in_variables=None):
    '''The states at t_end: the system integrated by scipy (DOP853, tolerances far below the
    spatial error), each membrane output in closed form, the mass matrix solved by sparse LU.'''
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    values.update({s: v for s, v in system.in_variables})
    values.update(in_variables or {})
    closed = {s: outputs[name].subs(pde.function('V'), m.inputs['membrane/V'])
              for m in system.membrane_nodes for name, s in m.outputs.items()}
    args = (T, system.states)
    u_all = sp.lambdify(args, [sp.sympify(v).subs(values) for v in system.values])
    du_all = sp.lambdify(args, [sp.diff(sp.sympify(v).subs(values), T) for v in system.values])
    point = sp.lambdify(args, [p.xreplace(closed).subs(values) for p in system.pointwise])
    load = sp.lambdify(args, [ld.xreplace(closed).subs(values) for ld in system.load])
    F = system.free
    lu = splu(system.mass[F][:, F].tocsc())
    mass, operator, source = system.mass[F], system.operator[F], system.source_mass[F]

    def rates(t, y):
        u, du = np.array(u_all(t, y), float), np.array(du_all(t, y), float)
        du[F] = 0.0  # the states' own rates are the unknowns: only the dirichlet columns move
        right = (operator @ u + np.array(load(t, y), float)[F]
                 + source @ np.array(point(t, y), float) - mass @ du)
        return lu.solve(right)

    sol = solve_ivp(rates, (0, t_end), initial, method='DOP853', rtol=1e-12, atol=1e-13)
    assert sol.success
    return sol.y[:, -1]


def _state_x(system):
    return np.concatenate([s.x for s in system.spaces])[system.free]


def _fe_error(name, cells, degree, mass, t_end=2.0):
    '''(max over states of |solution - exact| at t_end, the cell length).'''
    pde = load_pde_definition(_path(name))
    exact, outputs = REFERENCE_CASES[name](pde)
    system = FiniteElement(pde, cells, degree, mass).discretise()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify((X, T), exact[pde.fields[0]].subs(values))
    x = _state_x(system)
    y = _solve(pde, system, outputs, u(x, 0), t_end)
    return np.max(np.abs(y - u(x, t_end))), system.spaces[0].x[-1] / cells


@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
@pytest.mark.parametrize('degree, mass, order', [(1, 'consistent', 2), (1, 'lumped', 2),
                                                 (2, 'consistent', 3)])
def test_fe_solutions_converge_at_the_elements_order(name, degree, mass, order):
    errors, h = zip(*[_fe_error(name, n, degree, mass) for n in (20, 40, 80)])
    orders = observed_orders(h, errors)
    assert min(orders) > order - 0.3, (orders, errors)


@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
def test_linear_elements_and_finite_differences_agree(name):
    '''On the same nodes, linear elements with a lumped mass and second-order finite differences
    on the vertex grid are one scheme in the interior: with dirichlet ends (Nagumo) they agree to
    round-off; at a neumann end (the cable) they differ, by a gap that falls at order 2.'''
    pde = load_pde_definition(_path(name))
    exact, outputs = REFERENCE_CASES[name](pde)
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify((X, T), exact['V'].subs(values))
    gaps, spacings = [], []
    for cells in (20, 40, 80):
        fe = FiniteElement(pde, cells, 1, 'lumped').discretise()
        x = _state_x(fe)
        y_fe = _solve(pde, fe, outputs, u(x, 0), 2.0)
        x_fd, y_fd, h = _fd_solution(pde, exact, outputs, cells + 1, {'default': {'order': 2}},
                                     'vertex', 2.0)
        np.testing.assert_allclose(x_fd, x, atol=1e-12)
        gaps.append(np.max(np.abs(y_fe - y_fd)))
        spacings.append(h)
    if name.startswith('nagumo'):
        assert max(gaps) < 1e-12, gaps
    else:
        assert min(observed_orders(spacings, gaps)) > 1.7, gaps


@pytest.mark.parametrize('degree', [1, 2])
def test_the_matrices_conserve_and_order_dofs_along_the_domain(degree):
    pde = load_pde_definition(_path('passive_cable_pde.json'))  # Cm = 1, L = 0.2
    system = FiniteElement(pde, 10, degree).discretise()
    (space,) = system.spaces
    assert len(space.x) == 10 * degree + 1 and space.x == sorted(space.x)
    assert [str(s) for s in system.states] == [f'V__cable_{k}' for k in range(len(space.x))]
    assert system.mass.sum() == pytest.approx(0.2)  # the integral of Cm
    np.testing.assert_allclose(system.operator.sum(axis=1), 0, atol=1e-9)  # constants: no flux
    lumped = FiniteElement(pde, 10, degree, 'lumped').discretise().mass
    assert lumped.nnz == len(space.x) and lumped.sum() == pytest.approx(0.2)


def test_dirichlet_ends_are_values_and_neumann_ends_are_states():
    nagumo = FiniteElement(load_pde_definition(_path('nagumo_front_pde.json')), 8).discretise()
    assert len(nagumo.states) == 7 and nagumo.free == list(range(1, 8))
    assert nagumo.values[0].has(T) and nagumo.values[-1].has(T)
    cable = FiniteElement(load_pde_definition(_path('passive_cable_pde.json')), 8).discretise()
    assert len(cable.states) == 9


def test_fe_weights_regions_in_variables_and_point_values():
    pde = _cable_with_in_variables()  # r acts on [0, 0.066] of 0.2; I_end everywhere and at the end
    system = FiniteElement(pde, 10).discretise(in_variables=CABLE_IN_VARIABLES)
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    r, I_end = pde.symbols['r'], pde.symbols['I_end']
    g_L = values[pde.symbols['g_L']]
    weights = [float((-sp.diff(p, r) / (2 * g_L * s)).subs(values))
               for p, s in zip(system.pointwise, system.states)]
    # int(f phi_k) / int(phi_k): cells 0-2 covered, 0.3 of cell 3
    np.testing.assert_allclose(weights, [1, 1, 1, 0.65, 0.15] + [0] * 6, atol=1e-12)
    assert system.in_variables == [(r, 0.0), (I_end, 0.5)]
    # the neumann value I_end is the flux through the end, a/(2 R_a) I_end
    assert system.load[0] == 0
    assert float(system.load[-1].subs(I_end, 1)) == pytest.approx(1e-4 / 0.2)
    (tip,) = system.point_values
    assert (tip.x, tip.weights) == (pde.symbols['L'], [0.0] * 10 + [1.0])
    assert tip.values[3] == system.states[3] - system.membrane_nodes[3].outputs['I_ion']


@pytest.mark.parametrize('degree', [1, 2])
def test_a_point_value_between_nodes_interpolates_with_the_basis(degree):
    doc = _doc('passive_cable_pde.json')
    doc['point_values'] = [{'name': 'V_p', 'expression': 'V',
                            'point': {'domain': 'cable', 'x': '0.27*L'}}]
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    system = FiniteElement(pde, 10, degree).discretise()
    (port,) = system.point_values
    w, x = np.array(port.weights), np.array(system.spaces[0].x)
    assert w.sum() == pytest.approx(1) and w @ x == pytest.approx(0.27 * 0.2)  # exact on lines
    assert np.count_nonzero(w) == degree + 1  # the nodes of the one cell holding the point
    if degree == 2:
        assert w @ x ** 2 == pytest.approx((0.27 * 0.2) ** 2)  # and on parabolas


@pytest.mark.parametrize('rhs, message', [
    ('a/(2*R_a)*div(V*grad(V)) - I_ion', 'linear in the fields'),
    ('exp(-t)*laplace(V) - I_ion', 'coefficient of laplace'),
    ('V*laplace(V) - I_ion', 'coefficient of laplace'),
])
def test_fe_refuses_what_it_cannot_assemble(rhs, message):
    doc = _doc('passive_cable_pde.json')
    doc['equations'][0]['rhs'] = rhs
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    with pytest.raises(CAInputError, match=message):
        FiniteElement(pde, 5).discretise()


def test_fe_refuses_bad_options_and_interfaces():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    with pytest.raises(CAInputError, match='mass is one of'):
        FiniteElement(pde, 5, mass='diagonal')
    with pytest.raises(CAInputError, match='degree 1 or more'):
        FiniteElement(pde, 5, degree=0)
    with pytest.raises(CAInputError, match='interfaces'):
        FiniteElement(load_pde_definition(EXAMPLE), 5)


def test_fe_from_spacing():
    pde = load_pde_definition(_path('passive_cable_pde.json'))  # L = 0.2
    assert FiniteElement.from_spacing(pde, 0.03).cells == {'cable': 7}
    assert FiniteElement.from_spacing(pde, 0.1, minimum={'cable': 10}, degree=2).cells == {'cable': 10}


def test_each_domain_is_its_own_block_with_its_own_parameters():
    doc = _doc('passive_cable_pde.json')
    doc['domains'].append({'name': 'thin', 'length': 'L/2', 'parameters': {'a': '0.5*a'}})
    doc['boundary_conditions'] += [dict(bc, domain='thin') for bc in doc['boundary_conditions']]
    doc['membranes'][0]['domains'].append('thin')
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    system = FiniteElement(pde, 4).discretise()
    A = system.operator.toarray()
    assert A.shape == (10, 10) and not A[:5, 5:].any() and not A[5:, :5].any()
    # stiffness a/(2 R_a) / h: the thin domain has half the radius and half the cell length
    assert A[6, 5] == pytest.approx(A[1, 0])
    assert [str(s) for s in system.states[4:6]] == ['V__cable_4', 'V__thin_0']


def test_a_gradient_outside_div_is_assembled_as_it_stands():
    doc = _doc('passive_cable_pde.json')
    doc['parameters'].append({'name': 'b', 'value': 3.0})
    doc['equations'][0]['rhs'] = 'a/(2*R_a)*laplace(V) - b*grad(V) - I_ion'
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    system = FiniteElement(pde, 8, 2).discretise()
    x = np.array(system.spaces[0].x)
    # on V = x the diffusion's interior rows vanish and the advection is -b int(phi_k)
    expected = -3.0 * np.asarray(system.source_mass.sum(axis=1)).ravel()
    np.testing.assert_allclose((system.operator @ x)[1:-1], expected[1:-1], atol=1e-12)
