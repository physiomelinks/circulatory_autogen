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
from libcuflynx.pde.definition import X, Y, T  # noqa: E402
from libcuflynx.pde.fd import FiniteDifference  # noqa: E402
from libcuflynx.pde.fem import FiniteElement  # noqa: E402
from libcuflynx.pde.verification import observed_orders  # noqa: E402
from test_pde_definition import (CABLE_IN_VARIABLES, EXAMPLE, REFERENCE_CASES, _cable_with_in_variables, _doc,  # noqa: E402
                                 _fd_solution, _path, diffusion_2d_exact)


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
                            'point': {'domain': 'cable', 'coordinates': ['0.27*L']}}]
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


def test_each_domain_is_its_own_block_with_its_own_parameters():
    doc = _doc('passive_cable_pde.json')
    doc['domains'].append({'name': 'thin', 'parameters': {'a': '0.5*a'}, 'mesh': {
        'dim': 1, 'type': 'straight_line', 'boundaries': [0, 'L/2']}})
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


# --------------------------------------------------------------------------------------------
# a rectangle (diffusion_2d_pde.json): quadrilaterals, named boundaries, subdomains, points
# --------------------------------------------------------------------------------------------

def _linear_solution(system, initial, t_end):
    '''The free states at t_end of a system with no pointwise terms and constant dirichlet
    values: ``u_F(t) = expm(t M_FF^-1 A_FF) u_F(0)`` plus the constant part.'''
    from scipy.linalg import expm, solve
    F = system.free
    fixed = np.array([0.0 if isinstance(v, sp.Symbol) else float(v) for v in system.values])
    M, A = system.mass[F][:, F].toarray(), system.operator[F][:, F].toarray()
    assert not fixed.any() and not any(system.pointwise) and not any(system.load)
    return expm(t_end * solve(M, A)) @ np.asarray(initial, float)


def _points(system):
    return np.concatenate([s.points for s in system.spaces])[system.free]


def test_fe_solutions_on_a_rectangle_converge_at_order_2():
    pde = load_pde_definition(_path('diffusion_2d_pde.json'))
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify((X, Y, T), diffusion_2d_exact(pde)['u'].subs(values))
    errors, spacings = [], []
    for n in (8, 16, 32):
        system = FiniteElement(pde, n).discretise()
        xy = _points(system)
        assert np.allclose([float(i.subs(values)) for i in system.initial], u(*xy.T, 0))
        y = _linear_solution(system, [float(i.subs(values)) for i in system.initial], 1.0)
        errors.append(np.max(np.abs(y - u(*xy.T, 1.0))))
        spacings.append(1.0 / n)
    orders = observed_orders(spacings, errors)
    assert min(orders) > 1.8, (orders, errors)


def test_a_rectangles_dofs_run_by_y_then_x_and_dirichlet_sides_hold_the_corners():
    pde = load_pde_definition(_path('diffusion_2d_pde.json'))  # 2 x 1
    system = FiniteElement(pde, (4, 2)).discretise()
    (space,) = system.spaces
    assert space.cells == (4, 2) and len(space.points) == 15
    assert space.points == sorted(space.points, key=lambda p: (p[1], p[0]))
    # left and right are dirichlet, bottom and top neumann: the corners are left or right
    assert [space.points[k] for k in range(15) if (system.free.count(k) == 0)] == [
        (0.0, 0.0), (2.0, 0.0), (0.0, 0.5), (2.0, 0.5), (0.0, 1.0), (2.0, 1.0)]
    assert system.mass.sum() == pytest.approx(2.0)  # the area
    np.testing.assert_allclose(system.operator.sum(axis=1), 0, atol=1e-12)
    with pytest.raises(CAInputError, match='needs 2 cell count'):
        FiniteElement(pde, (4, 2, 1))


@pytest.mark.parametrize('width', [2.0, 2.000002, 1.999998])
def test_a_rectangles_rows_hold_one_y_whatever_its_width(width):
    '''Coordinates differing in their last bits are one: each row of dofs has one y.'''
    pde = load_pde_definition(_path('diffusion_2d_pde.json')).with_values({'Lx': width})
    (space,) = FiniteElement(pde, (5, 3)).discretise().spaces
    assert space.points == sorted(space.points, key=lambda p: (p[1], p[0]))
    assert len({y for _, y in space.points}) == 4 and space.points[-1] == (width, 1.0)


def test_a_neumann_value_on_a_side_is_its_flux_spread_along_it():
    doc = _doc('diffusion_2d_pde.json')
    doc['parameters'].append({'name': 'g', 'value': 0.0})
    doc['boundary_conditions'][3]['value'] = 'g'  # top: du/dn = g
    pde = parse_pde_definition(doc, _path('diffusion_2d_pde.json'))
    system = FiniteElement(pde, (4, 2), degree=2).discretise(in_variables=['g'])
    g = pde.symbols['g']
    flux = np.array([float(ld.subs(g, 1)) for ld in system.load])
    (space,) = system.spaces
    top = [k for k, p in enumerate(space.points) if p[1] == 1.0]
    assert flux.sum() == pytest.approx(0.1 * 2.0)  # D g times the top's length
    assert set(np.flatnonzero(flux)) <= set(top)


def test_a_local_term_on_a_rectangle_acts_by_its_overlap_and_integrates_to_its_area():
    doc = _doc('diffusion_2d_pde.json')
    doc['parameters'].append({'name': 'r', 'value': 0.0})
    doc['equations'][0]['rhs'] = 'div(D*grad(u)) + r_on'
    doc['local_terms'] = [{'name': 'r_on', 'expression': 'r', 'regions': [{
        'domain': 'sheet', 'subdomain': {'type': 'rectangle', 'corners': [[0.3, 0.2], [1.1, 0.7]]}}]}]
    pde = parse_pde_definition(doc, _path('diffusion_2d_pde.json'))
    for degree in (1, 2):
        system = FiniteElement(pde, (8, 4), degree).discretise(in_variables=['r'])
        r = pde.symbols['r']
        weights = np.array([float(sp.diff(p, r)) for p in system.pointwise])
        assert weights.min() == 0 and weights.max() <= 1 + 1e-12
        integral = np.asarray(system.source_mass.sum(axis=1)).ravel()  # int(phi_k)
        assert weights @ integral == pytest.approx(0.8 * 0.5)


@pytest.mark.parametrize('degree', [1, 2])
def test_a_point_on_a_rectangle_interpolates_with_the_basis(degree):
    pde = load_pde_definition(_path('diffusion_2d_pde.json'))
    system = FiniteElement(pde, (5, 3), degree).discretise()
    centre, every = system.outputs
    assert centre.x == (pde.symbols['Lx'] / 2, pde.symbols['Ly'] / 4) and every.x is None
    w, (x, y) = np.array(centre.weights), np.array(system.spaces[0].points).T
    assert w.sum() == pytest.approx(1)
    assert (w @ x, w @ y, w @ (x * y)) == pytest.approx((1.0, 0.25, 0.25))  # exact on bilinears
    assert np.count_nonzero(np.abs(w) > 1e-14) <= (degree + 1) ** 2


def test_fe_refuses_a_derivative_in_the_coordinates_in_2d():
    doc = _doc('diffusion_2d_pde.json')
    doc['equations'][0]['rhs'] = 'D*Derivative(u, x, 2) + D*Derivative(u, y, 2)'
    pde = parse_pde_definition(doc, _path('diffusion_2d_pde.json'))
    with pytest.raises(CAInputError, match='laplace or div'):
        FiniteElement(pde, 4).discretise()


# --------------------------------------------------------------------------------------------
# derivatives by a parameter (discretise(sensitivities=...)): against central differences
# --------------------------------------------------------------------------------------------

def _evaluated(pde, system, seed=0, t=0.3):
    '''Every part of ``system`` as numbers, at the definition's values, random states and
    membrane outputs, and t.'''
    rng = np.random.default_rng(seed)
    outs = sorted({s for m in system.membrane_nodes for s in m.outputs.values()}, key=str)
    held = {s: sp.Float(x) for s, x in zip(system.states + outs,
                                           rng.uniform(-1, 1, len(system.states) + len(outs)))}
    held[T] = sp.Float(t)
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    num = lambda e: float(sp.sympify(e).xreplace(held).xreplace(values))  # noqa: E731
    points = system.point_values + system.outputs
    return {
        **{m: getattr(system, m).toarray() for m in ('mass', 'operator', 'source_mass')},
        **{e: np.array([num(x) for x in getattr(system, e)]) for e in ('values', 'load',
                                                                       'pointwise', 'initial')},
        'membrane inputs': np.array([num(x) for m in system.membrane_nodes
                                     for x in m.inputs.values()]),
        'point values': np.array([num(x) for o in points for x in o.values]),
        'basis weights': np.array([w for o in points for w in (o.weights or [])])}


def _check_derivatives(pde, discretiser, names, rel=1e-6):
    system = discretiser(pde).discretise(sensitivities=names)
    for name in names:
        exact = _evaluated(pde, system.derivatives[pde.symbols[name]])
        v, h = pde.parameters[name], rel * abs(pde.parameters[name])
        up, down = (_evaluated(moved, discretiser(moved).discretise()) for moved in
                    (pde.with_values({name: v + s}) for s in (h, -h)))
        for part, d in exact.items():
            assert d.shape == up[part].shape, (name, part)
            difference = (up[part] - down[part]) / (2 * h)
            scale = max(np.abs(difference).max(initial=0), 1e-3 * np.abs(up[part]).max(initial=0))
            np.testing.assert_allclose(d, difference, rtol=0, atol=1e-5 * scale + 1e-9,
                                       err_msg=f'd {part} / d {name}')


@pytest.mark.parametrize('degree', [1, 2])
def test_fe_derivatives_by_a_length_and_coefficients_on_a_line(degree):
    '''The cable with an x-varying diffusion, an advection, a local term on a region (its bound
    in L), a neumann flux, a membrane, a point value at L/2 and one still: by the length,
    coefficients in the operator and time terms, the region's bound and the flux.'''
    doc = _doc('passive_cable_pde.json')
    doc['parameters'] += [{'name': 'b', 'value': 3.0}, {'name': 'r', 'value': 2.0},
                          {'name': 'q', 'value': 0.37}, {'name': 'g', 'value': 0.5}]
    doc['equations'][0]['rhs'] = 'a/(2*R_a)*(1 + x/L)*laplace(V) - b*grad(V) - I_ion + r_on'
    doc['local_terms'] = [{'name': 'r_on', 'expression': 'r*V', 'regions': [{
        'domain': 'cable',
        'subdomain': {'type': 'straight_line', 'boundaries': ['0.21*L', 'q*L']}}]}]
    doc['boundary_conditions'][1]['value'] = 'g'
    doc['outputs'].append({'name': 'V_fixed', 'expression': 'V', 'point': {
        'domain': 'cable', 'coordinates': ['0.077']}})  # still while the mesh moves
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    _check_derivatives(pde, lambda p: FiniteElement(p, 7, degree),
                       ['L', 'a', 'Cm', 'b', 'r', 'q', 'g', 'V0'])


@pytest.mark.parametrize('degree', [1, 2])
def test_fe_derivatives_by_lengths_and_coefficients_on_a_rectangle(degree):
    '''The rectangle with an x- and y-varying diffusion, a neumann flux on its top, a local
    term on a subdomain whose corner is in Lx, and points between nodes: by both lengths, the
    diffusivity and the corner.'''
    doc = _doc('diffusion_2d_pde.json')
    doc['parameters'] += [{'name': 'g', 'value': 0.4}, {'name': 'r', 'value': 2.0}]
    doc['equations'][0]['rhs'] = 'div(D*(1 + x*y)*grad(u)) + r_on'
    doc['boundary_conditions'][3]['value'] = 'g'
    doc['local_terms'] = [{'name': 'r_on', 'expression': 'r', 'regions': [{
        'domain': 'sheet', 'subdomain': {'type': 'rectangle',
                                         'corners': [[0.3, 0.2], ['0.57*Lx', 0.7]]}}]}]
    doc['outputs'].append({'name': 'u_fixed', 'expression': 'u', 'point': {
        'domain': 'sheet', 'coordinates': ['0.71', '0.29']}})
    pde = parse_pde_definition(doc, _path('diffusion_2d_pde.json'))
    _check_derivatives(pde, lambda p: FiniteElement(p, (5, 3), degree), ['Lx', 'Ly', 'D', 'g'])


@pytest.mark.parametrize('degree', [1, 2])
@pytest.mark.parametrize('name', ['advection_diffusion_pde.json', 'diffusion_2d_pde.json',
                                  'fhn_cable_pde.json', 'nagumo_front_pde.json',
                                  'passive_cable_pde.json'])
def test_fe_derivatives_of_every_example_by_each_parameter(name, degree):
    '''Each example definition as written (constant neumann fluxes, outputs on the mesh's
    edge), plus a point value at the rectangle's far corner, by each parameter alone.'''
    doc = _doc(name)
    if name == 'diffusion_2d_pde.json':
        doc['outputs'].append({'name': 'u_corner', 'expression': 'u', 'point': {
            'domain': 'sheet', 'coordinates': ['Lx', 'Ly']}})
    pde = parse_pde_definition(doc, _path(name))
    for parameter in pde.parameters:
        _check_derivatives(pde, lambda p: FiniteElement(p, (5, 3) if p.dim == 2 else 7, degree),
                           [parameter])


@pytest.mark.parametrize('degree', [1, 2])
def test_fe_derivative_of_a_region_bound_on_a_cell_face_is_the_mean_of_its_sides(degree):
    '''A local term's region ends at q*L, exactly on a cell face: the pointwise rows'
    derivative by q is the mean of the one-sided differences.'''
    doc = _doc('passive_cable_pde.json')
    doc['parameters'] += [{'name': 'q', 'value': 0.5}, {'name': 'r', 'value': 2.0}]
    doc['equations'][0]['rhs'] = 'a/(2*R_a)*laplace(V) - I_ion + r_on'
    doc['local_terms'] = [{'name': 'r_on', 'expression': 'r*V', 'regions': [{
        'domain': 'cable',
        'subdomain': {'type': 'straight_line', 'boundaries': ['0.21*L', 'q*L']}}]}]
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    rows = lambda p, **kw: _evaluated(p, FiniteElement(p, 8, degree).discretise(**kw))  # noqa: E731
    h = 1e-6
    base, up, down = (rows(pde.with_values({'q': 0.5 + s}))['pointwise'] for s in (0, h, -h))
    system = FiniteElement(pde, 8, degree).discretise(sensitivities=['q'])
    exact = _evaluated(pde, system.derivatives[pde.symbols['q']])['pointwise']
    above, below = (up - base) / h, (base - down) / h
    assert np.abs(above - below).max() > 1e-3  # the bound is on a face: the sides differ
    np.testing.assert_allclose(exact, (above + below) / 2, rtol=0, atol=1e-6)


def _membrane_on(bound):
    '''The cable with its membrane on [0, bound] only.'''
    doc = _doc('passive_cable_pde.json')
    doc['parameters'].append({'name': 'q', 'value': 0.5})
    doc['membranes'][0].pop('domains')
    doc['membranes'][0]['regions'] = [{'domain': 'cable', 'subdomain': {
        'type': 'straight_line', 'boundaries': [0, bound]}}]
    return parse_pde_definition(doc, _path('passive_cable_pde.json'))


@pytest.mark.parametrize('degree', [1, 2])
def test_fe_membrane_on_a_region_has_nodes_only_where_its_cells_meet_it(degree):
    '''A membrane on [0, 0.45 L], 8 cells: instances only at the nodes of the cells it covers
    (0.45 L is inside cell 3), the same in the system and its derivative, outputs 0 elsewhere.'''
    pde = _membrane_on('0.45*L')
    system = FiniteElement(pde, 8, degree).discretise(sensitivities=['L'])
    nodes = [m.node for m in system.membrane_nodes]
    assert nodes == list(range(4 * degree + 1))
    assert [m.node for m in system.derivatives[pde.symbols['L']].membrane_nodes] == nodes
    assert all(not sp.sympify(e).free_symbols & {o for m in system.membrane_nodes
                                                 for o in m.outputs.values()}
               for e in system.pointwise[len(nodes):])


@pytest.mark.parametrize('degree', [1, 2])
def test_fe_derivative_of_a_membrane_region_bound_on_a_cell_face_is_the_mean_of_its_sides(
        degree):
    '''A membrane's region ends at q*L, exactly on a cell face: the node past the face keeps
    an instance (weight 0, rate not), and the pointwise rows' derivative by q, every membrane
    output 1, is the mean of the one-sided differences.'''
    pde = _membrane_on('q*L')
    states = np.random.default_rng(0).uniform(-1, 1, 8 * degree + 1)

    def rows(system, q):
        held = {o: 1.0 for m in system.membrane_nodes for o in m.outputs.values()}
        held.update(zip(system.states, states))
        held.update({pde.symbols[k]: v for k, v in pde.parameters.items()})
        held[pde.symbols['q']] = q
        return np.array([float(sp.sympify(e).xreplace(held)) for e in system.pointwise])
    h = 1e-6
    base, up, down = (rows(FiniteElement(pde.with_values({'q': 0.5 + s}), 8, degree)
                           .discretise(), 0.5 + s) for s in (0, h, -h))
    system = FiniteElement(pde, 8, degree).discretise(sensitivities=['q'])
    derivative = system.derivatives[pde.symbols['q']]
    assert [m.node for m in derivative.membrane_nodes] == \
        [m.node for m in system.membrane_nodes] == list(range(5 * degree + 1))
    above, below = (up - base) / h, (base - down) / h
    assert np.abs(above - below).max() > 1e-3  # the bound is on a face: the sides differ
    np.testing.assert_allclose(rows(derivative, 0.5), (above + below) / 2, rtol=0, atol=1e-5)


def test_fe_derivatives_refuse_an_unknown_parameter():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    with pytest.raises(CAInputError, match='nope is not a parameter'):
        FiniteElement(pde, 4).discretise(sensitivities=['nope'])
