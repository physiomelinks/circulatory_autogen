'''The 1D PDE definition (libcuflynx.pde): reading and checking a definition, and the reference
cases every discretiser and solver pair is verified on (their exact solutions are checked here).'''

import copy
import json
import os

import numpy as np
import pytest
import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.pde import load_pde_definition, parse_pde_definition
from libcuflynx.pde.definition import X, Y, T
from libcuflynx.pde.verification import (boundary_residual, convergence_study, observed_orders,
                                         residual)

HERE = os.path.dirname(os.path.abspath(__file__))
PDE_DIR = os.path.join(HERE, 'test_inputs', 'resources', 'pde')
EXAMPLE = os.path.join(HERE, 'test_inputs', 'schema_examples', 'fibre_with_synapse_pde.json')


def _path(name):
    return os.path.join(PDE_DIR, name)


def _doc(name):
    with open(_path(name)) as f:
        return json.load(f)


def _symbols(pde, *names):
    return [pde.symbols[n] for n in names]


# --------------------------------------------------------------------------------------------
# reference cases: their exact solutions solve their definitions
# --------------------------------------------------------------------------------------------

def passive_cable_exact(pde):
    Cm, a, R_a, g_L, L, V0 = _symbols(pde, 'Cm', 'a', 'R_a', 'g_L', 'L', 'V0')
    rate = (g_L + a / (2 * R_a) * (sp.pi / L) ** 2) / Cm
    return ({'V': V0 * sp.cos(sp.pi * X / L) * sp.exp(-rate * T)},
            {'I_ion': g_L * pde.function('V')})


def nagumo_front_exact(pde):
    D, k, alpha, x0 = _symbols(pde, 'D', 'k', 'alpha', 'x0')
    V = pde.function('V')
    c, w = sp.sqrt(k * D / 2) * (1 - 2 * alpha), sp.sqrt(2 * D / k)
    return ({'V': 1 / (1 + sp.exp((X - x0 - c * T) / w))},
            {'I_ion': -k * V * (1 - V) * (V - alpha)})


REFERENCE_CASES = {'passive_cable_pde.json': passive_cable_exact,
                   'nagumo_front_pde.json': nagumo_front_exact}


@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
def test_a_reference_solution_solves_its_equations(name):
    pde = load_pde_definition(_path(name))
    exact, outputs = REFERENCE_CASES[name](pde)
    domain = pde.domains[0].name
    assert residual(pde, exact, domain, outputs) == {'V': 0}
    assert set(boundary_residual(pde, exact).values()) == {0}
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    assert sp.simplify((exact['V'].subs(T, 0) - pde.initial['V']).subs(values)) == 0


def test_a_wrong_solution_leaves_a_residual():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    exact, outputs = passive_cable_exact(pde)
    wrong = {'V': exact['V'] * sp.exp(-T)}
    assert residual(pde, wrong, 'cable', outputs)['V'] != 0


def test_observed_orders():
    h = np.array([0.1, 0.05, 0.025])
    np.testing.assert_allclose(observed_orders(h, 3 * h ** 2), [2, 2])
    errors, orders = convergence_study(lambda h: h, lambda h, u: u ** 4, h)
    np.testing.assert_allclose(errors, h ** 4)
    np.testing.assert_allclose(orders, [4, 4])


# --------------------------------------------------------------------------------------------
# what a definition reads as
# --------------------------------------------------------------------------------------------

def test_the_passive_cable_reads_as_sympy():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    V = pde.function('V')
    a, R_a, I_ion, Cm = _symbols(pde, 'a', 'R_a', 'I_ion', 'Cm')
    assert pde.fields == ['V'] and pde.max_x_order('V') == 2
    assert pde.time_coefficients['V'] == Cm
    assert sp.simplify(pde.rhs['V'] - (a / (2 * R_a) * sp.Derivative(V, (X, 2)) - I_ion)) == 0
    assert [(b.boundary, b.type) for b in pde.boundary_conditions] == [('start', 'neumann'),
                                                                   ('end', 'neumann')]
    (m,) = pde.membranes
    assert m.cellml == _path('passive_membrane.cellml') and m.outputs == {'I_ion': 'membrane/I_ion'}
    assert m.inputs['membrane/V'] == V
    assert pde.outputs[0].x == pde.symbols['L'] / 2


def test_the_example_reads_with_its_point_value_derived_parameters_and_domain_parameters():
    pde = load_pde_definition(EXAMPLE)
    assert pde.domain_parameters('trunk')['a'] == pytest.approx(0.92e-4)
    assert pde.domain_parameters('branch')['a'] == pytest.approx(1.2e-4)
    assert pde.domain_parameters('branch')['g_L'] == pytest.approx(0.35 * 3.0 ** 1.5)
    assert 'g_L' not in pde.parameters and 'g_L' in pde.derived
    assert pde.interfaces == [[('trunk', 'end'), ('branch', 'start')]]
    assert pde.initial['V'] == 'steady_state'
    assert pde.parameters['r_syn'] is None  # its module's parameters file, or a module, sets it
    (tip,) = pde.point_values
    assert (tip.domain, tip.x) == ('branch', pde.symbols['L_TRUNK'] / 2)
    stim, syn = pde.local_terms
    assert stim.regions[0].shape.upper == (pde.symbols['STIM_LEN'],)
    assert stim.regions[0].domain == 'trunk'
    assert syn.regions[0].shape.upper == (pde.symbols['SYN_LEN'],) and syn.regions[0].shape.lower == (0,)
    assert [m.name for m in pde.membranes_on('branch')] == ['leak']
    assert [(o.name, o.domain, o.x) for o in pde.outputs][1] == ('V_trunk', 'trunk', None)
    # div(a/(2 R_a) grad(V)) is kept as written, and read on a segment as a second derivative
    a, R_a = _symbols(pde, 'a', 'R_a')
    V = pde.function('V')
    assert pde.rhs_written['V'].has(sp.Function('div'))
    assert pde.rhs['V'].coeff(sp.Derivative(V, (X, 2))) == a / (2 * R_a)


def test_derived_parameters_follow_domain_values():
    doc = _doc('passive_cable_pde.json')
    doc['parameters'] += [{'name': 'lam', 'expression': 'sqrt(a/(2*R_a*g_L))'},
                          {'name': 'lam2', 'expression': '2*lam'}]
    doc['domains'][0]['parameters'] = {'a': '4*a'}
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    a, R_a, g_L = _symbols(pde, 'a', 'R_a', 'g_L')
    assert pde.derived['lam2'] == 2 * sp.sqrt(a / (2 * R_a * g_L))
    subs = pde.substitutions('cable')
    assert subs[pde.symbols['lam2']] == 2 * sp.sqrt(4 * a / (2 * R_a * g_L))
    assert pde.domain_parameters('cable')['lam'] == pytest.approx((4e-4 / (2 * 0.1 * 0.1)) ** 0.5)


@pytest.mark.parametrize('rhs', ['a/(2*R_a)*laplace(V) - I_ion', 'div(a/(2*R_a)*grad(V)) - I_ion',
                                 'a/(2*R_a)*div(grad(V)) - I_ion'])
def test_the_operators_read_as_derivatives_on_a_segment(rhs):
    doc = _doc('passive_cable_pde.json')
    doc['equations'][0]['rhs'] = rhs
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    written = load_pde_definition(_path('passive_cable_pde.json'))
    assert sp.simplify(pde.rhs['V'] - written.rhs['V']) == 0


def test_names_sympy_knows_stay_the_files_own():
    doc = _doc('nagumo_front_pde.json')
    doc['parameters'] += [{'name': 'S', 'value': 2.0}, {'name': 'E', 'value': 3.0}]
    doc['equations'][0]['rhs'] = 'D*Derivative(V, x, 2) - I_ion + S*E'
    pde = parse_pde_definition(doc, _path('nagumo_front_pde.json'))
    assert {s.name for s in pde.rhs['V'].free_symbols} >= {'S', 'E'}
    assert not pde.rhs['V'].has(sp.E)


# --------------------------------------------------------------------------------------------
# what it refuses
# --------------------------------------------------------------------------------------------

def _refused(edit, message, name='passive_cable_pde.json'):
    doc = copy.deepcopy(_doc(name))
    edit(doc)
    with pytest.raises(CAInputError, match=message):
        parse_pde_definition(doc, _path(name))


def _set(path, value):
    def edit(doc):
        node = doc
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return edit


@pytest.mark.parametrize('edit, message', [
    (_set(('equations', 0, 'rhs'), 'a*Derivative(V, x, 2) - g_X'), 'g_X, which is not defined'),
    (_set(('equations', 0, 'rhs'), 'gamma(V)'), 'calls gamma'),
    (_set(('equations', 0, 'rhs'), 'Derivative(V, x, 2) +'), 'is not an expression'),
    (_set(('equations', 0, 'lhs'), 'Cm*V'), 'must be a coefficient'),
    (_set(('equations', 0, 'lhs'), 'V*Derivative(V, t)'), 'must be a coefficient'),
    (_set(('equations', 0, 'rhs'), 'Derivative(V, t)'), 'time derivative on its rhs'),
    (_set(('equations', 0, 'rhs'), 'Derivative(V, x, 3)'), 'order 3'),
    (_set(('equations', 0, 'rhs'), 'Derivative(I_ion, x)'), 'only fields may be differentiated'),
    (_set(('equations', 0, 'field'), 'W'), "field 'W'"),
    (_set(('fields', 0, 'initial'), 'V0*t'), 't, which cannot be used here'),
    (_set(('domains', 0, 'mesh', 'boundaries', 1), 'x'), 'x, which cannot be used here'),
    (_set(('domains', 0, 'parameters'), {'b': 1}), "'b', which is not a parameter"),
    (lambda d: d['boundary_conditions'].pop(), 'the end of domain .cable. needs a boundary'),
    (lambda d: d['boundary_conditions'].append(d['boundary_conditions'][0]), 'more than once'),
    (_set(('boundary_conditions', 0, 'domain'), 'axon'), "domain 'axon'"),
    (_set(('boundary_conditions', 0, 'value'), 'V'), 'V, which cannot be used here'),
    (lambda d: d['parameters'].append({'name': 'V', 'value': 1}), "name 'V' is defined more"),
    (lambda d: d['membranes'].append(dict(d['membranes'][0], name='other')), 'both give I_ion'),
    (lambda d: d['membranes'].append(dict(d['membranes'][0], name='other', domains=None)), 'problem'),
    (_set(('membranes', 0, 'outputs'), {'I_ion': 'membrane/I_K'}), 'membrane/I_K not in'),
    (_set(('membranes', 0, 'cellml'), 'missing.cellml'), 'does not exist'),
    (_set(('membranes', 0, 'domains'), ['axon']), "domain 'axon'"),
    (lambda d: d.pop('membranes'), 'I_ion, which is not defined'),
    (_set(('outputs', 0, 'point', 'domain'), 'axon'), "domain 'axon'"),
    (_set(('outputs', 0, 'domain'), 'cable'), 'problem'),
    (lambda d: d['parameters'].extend([{'name': 'p', 'expression': 'q'},
                                       {'name': 'q', 'expression': '2*p'}]), 'in a cycle'),
    (lambda d: d['parameters'].append({'name': 'p', 'value': 1, 'expression': 'a'}), 'problem'),
    (lambda d: d['parameters'].append({'name': 'p', 'expression': 'p + 1'}),
     'p, which cannot be used here'),
    (_set(('equations', 0, 'rhs'), 'div(I_ion*grad(V))'), 'inside div only'),
    (_set(('equations', 0, 'rhs'), 'curl(V)'), 'calls curl'),
    (_set(('equations', 0, 'rhs'), 'y*V'), 'y, which cannot be used here.*may use: .*x\\.$'),
    (_set(('point_values',), [{'name': 'Vout', 'expression': 'V'}]), 'problem'),
    (_set(('point_values',), [{'name': 'Vout', 'expression': 'V', 'delay': 1,
                               'point': {'domain': 'cable', 'coordinates': [0]}}]), 'problem'),
    (_set(('coupling_variables',), []), 'problem'),
    (_set(('point_values',), [{'name': 'Vout', 'expression': 'V*t',
                               'point': {'domain': 'cable', 'coordinates': [0]}}]), 't, which cannot be used here'),
    (_set(('point_values',), [{'name': 'Vout', 'expression': 'V',
                               'point': {'domain': 'axon', 'coordinates': [0]}}]), "domain 'axon'"),
    (_set(('point_values',), [{'name': 'V', 'expression': 'V',
                               'point': {'domain': 'cable', 'coordinates': [0]}}]), "name 'V' is defined more"),
    (lambda d: (d.__setitem__('point_values', [{'name': 'J', 'expression': 'V',
                                                'point': {'domain': 'cable', 'coordinates': [0]}}]),
                d['boundary_conditions'][0].__setitem__('value', 'J')),
     'J, which is not defined'),
    (_set(('pde_definition_version',), 2), 'problem'),
])
def test_a_malformed_definition_is_refused(edit, message):
    _refused(edit, message)


def test_an_equation_using_a_membrane_output_needs_a_membrane_on_every_domain():
    def edit(doc):
        doc['domains'].append({'name': 'bare', 'mesh': {'dim': 1, 'type': 'straight_line', 'boundaries': [0, 'L']}})
        doc['boundary_conditions'] += [
            {'domain': 'bare', 'boundary': e, 'field': 'V', 'type': 'neumann', 'value': 0}
            for e in ('start', 'end')]
    _refused(edit, "I_ion is used on domain 'bare', but no membrane there")


def test_an_interface_end_takes_no_boundary_condition():
    def edit(doc):
        doc['domains'].append({'name': 'b', 'mesh': {'dim': 1, 'type': 'straight_line', 'boundaries': [0, 'L']}})
        doc['membranes'][0]['domains'].append('b')
        doc['interfaces'] = [{'ends': [{'domain': 'cable', 'boundary': 'end'},
                                       {'domain': 'b', 'boundary': 'start'}]}]
    _refused(edit, 'an interface sets the conditions there')

    def joined_twice(doc):
        edit(doc)
        doc['boundary_conditions'].pop()
        doc['interfaces'].append(doc['interfaces'][0])
    _refused(joined_twice, 'more than one interface')


def diffusion_2d_exact(pde):
    D, Lx, Ly, u0 = _symbols(pde, 'D', 'Lx', 'Ly', 'u0')
    rate = D * sp.pi ** 2 * (1 / Lx ** 2 + 1 / Ly ** 2)
    return {'u': u0 * sp.sin(sp.pi * X / Lx) * sp.cos(sp.pi * Y / Ly) * sp.exp(-rate * T)}


def test_the_2d_example_reads_on_a_rectangle_and_its_solution_solves_it():
    pde = load_pde_definition(_path('diffusion_2d_pde.json'))
    D, Lx, Ly = _symbols(pde, 'D', 'Lx', 'Ly')
    u = pde.function('u')
    assert pde.dim == 2 and pde.coordinates == (X, Y) and u.args == (X, Y, T)
    assert pde.domains[0].mesh.type == 'rectangle' and pde.domains[0].mesh.upper == (Lx, Ly)
    assert pde.rhs['u'] == D * sp.Derivative(u, (X, 2)) + D * sp.Derivative(u, (Y, 2))
    assert pde.outputs[0].coordinates == (Lx / 2, Ly / 4)
    exact = diffusion_2d_exact(pde)
    assert residual(pde, exact, 'sheet') == {'u': 0}
    assert boundary_residual(pde, exact) == {('sheet', b, 'u'): 0
                                             for b in ('left', 'right', 'bottom', 'top')}
    with pytest.raises(CAInputError, match='discretise a rectangle with FiniteElement'):
        FiniteDifference(pde, 5)


@pytest.mark.parametrize('edit, message', [
    (_set(('domains', 0, 'mesh', 'dim'), 1), 'problem'),  # a rectangle is 2D
    (_set(('domains', 0, 'mesh', 'type'), 'box'), 'problem'),
    (_set(('domains', 0, 'mesh', 'corners'), [[0, 0, 0], [1, 1, 1]]), 'problem'),
    (lambda d: d['domains'].append({'name': 'line', 'mesh': {
        'dim': 1, 'type': 'straight_line', 'boundaries': [0, 1]}}), 'dimensions 1, 2'),
    (_set(('boundary_conditions', 0, 'boundary'), 'start'), "boundary 'start'; a rectangle has"),
    (lambda d: d['boundary_conditions'].pop(), 'the top of domain .sheet. needs a boundary'),
    (_set(('outputs', 0, 'point', 'coordinates'), [0]), 'has 1 coordinates; a point of a 2D'),
    (_set(('equations', 0, 'rhs'), 'D*laplace(u) - grad(u)'), 'grad.* is a vector in 2D'),
    (_set(('equations', 0, 'rhs'), 'div(D*grad(u) - u)'), 'not a coefficient times grad'),
    (lambda d: d.__setitem__('local_terms', [{'name': 's', 'expression': 'u', 'regions': [
        {'domain': 'sheet', 'subdomain': {'type': 'straight_line', 'boundaries': [0, 1]}}]}]),
     'a subdomain of domain .sheet. is a rectangle, like its mesh, not a straight_line'),
    (lambda d: d.__setitem__('interfaces', [{'ends': [{'domain': 'sheet', 'boundary': 'left'},
                                                      {'domain': 'sheet', 'boundary': 'right'}]}]),
     'in 2D make the domains one mesh'),
])
def test_a_malformed_2d_definition_is_refused(edit, message):
    _refused(edit, message, 'diffusion_2d_pde.json')


def test_a_straight_line_needs_its_one_coordinate_and_start_and_end():
    _refused(_set(('outputs', 0, 'point', 'coordinates'), [0, 0]), 'has 2 coordinates; a point of')
    _refused(_set(('boundary_conditions', 0, 'boundary'), 'left'), "boundary 'left'; a "
             'straight_line has boundaries start, end')
    _refused(_set(('domains', 0, 'mesh', 'dim'), 2), 'problem')  # a straight_line is 1D


def test_a_missing_or_broken_file_is_refused(tmp_path):
    with pytest.raises(CAInputError, match='does not exist'):
        load_pde_definition(str(tmp_path / 'none_pde.json'))
    bad = tmp_path / 'bad_pde.json'
    bad.write_text('{')
    with pytest.raises(CAInputError, match='is not JSON'):
        load_pde_definition(str(bad))


# --------------------------------------------------------------------------------------------
# finite differences: the discretised rates converge to the exact ones at the scheme's order
# --------------------------------------------------------------------------------------------

from libcuflynx.pde.fd import FiniteDifference, centred_offsets, line_mesh, stencil  # noqa: E402


def _truncation_error(pde, exact, outputs, nodes, schemes, t=0.7, grid='vertex'):
    '''(max over states of |rate(exact at nodes) - exact du/dt| at time t, the spacing).'''
    system = FiniteDifference(pde, nodes, schemes, grid).discretise()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify(X, exact['V'].subs(values).subs(T, t))
    du_dt = sp.lambdify(X, sp.diff(exact['V'], T).subs(values).subs(T, t))
    (grid,) = system.grids
    x = np.array([float(xi.subs(values)) for xi in grid.x])
    out_symbols = [s for m in system.membrane_nodes for s in m.outputs.values()]
    out_exprs = [outputs[name].subs(pde.function('V'), m.inputs['membrane/V'])
                 for m in system.membrane_nodes for name in m.outputs]
    args = list(system.states) + out_symbols
    rates = sp.lambdify(args, [r.subs(values).subs(T, t) for r in system.rates])
    outs = sp.lambdify(system.states, [e.subs(values).subs(T, t) for e in out_exprs])
    index = [int(str(s).rsplit('_', 1)[1]) for s in system.states]
    y = list(u(x[index]))
    got = np.array(rates(*y, *outs(*y)), float)
    return np.max(np.abs(got - du_dt(x[index]))), float(grid.spacing.subs(values))


def _solution_error(pde, exact, outputs, nodes, schemes, grid, t_end):
    '''(max over states of |solution - exact| at t_end, the spacing).'''
    x, y, h = _fd_solution(pde, exact, outputs, nodes, schemes, grid, t_end)
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    u = sp.lambdify((X, T), exact[pde.fields[0]].subs(values))
    return np.max(np.abs(y - u(x, t_end))), h


def _fd_solution(pde, exact, outputs, nodes, schemes, grid, t_end):
    '''(the states' positions, their values at t_end, the spacing), started from the exact
    solution: the discretised system, membrane outputs in closed form, integrated by scipy with
    tolerances far below the spatial error.'''
    from scipy.integrate import solve_ivp
    system = FiniteDifference(pde, nodes, schemes, grid).discretise()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    closed = {s: outputs[name].subs(pde.function('V'), m.inputs['membrane/V'])
              for m in system.membrane_nodes for name, s in m.outputs.items()}
    rates = sp.lambdify((T, system.states),
                        [r.xreplace(closed).subs(values) for r in system.rates])
    (grid_,) = system.grids
    x = np.array([float(xi.subs(values)) for xi in grid_.x])
    index = [int(str(s).rsplit('_', 1)[1]) for s in system.states]
    u = sp.lambdify((X, T), exact[pde.fields[0]].subs(values))
    sol = solve_ivp(lambda t, y: rates(t, y), (0, t_end), u(x[index], 0), method='DOP853',
                    rtol=1e-12, atol=1e-13)
    assert sol.success
    return x[index], sol.y[:, -1], float(grid_.spacing.subs(values))


@pytest.mark.parametrize('grid', ['vertex', 'cell'])
@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
@pytest.mark.parametrize('order', [2, 4])
def test_fd_solutions_converge_at_the_schemes_order(name, order, grid):
    pde = load_pde_definition(_path(name))
    exact, outputs = REFERENCE_CASES[name](pde)
    counts = (20, 40, 80) if grid == 'cell' else (21, 41, 81)
    h, e = zip(*[_solution_error(pde, exact, outputs, n, {'default': {'order': order}}, grid,
                                 t_end=2.0)[::-1] for n in counts])
    orders = observed_orders(h, e)
    assert min(orders) > order - 0.3, (orders, e)


@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
@pytest.mark.parametrize('order', [2, 4])
def test_fd_rates_converge_at_the_schemes_order(name, order):
    pde = load_pde_definition(_path(name))
    exact, outputs = REFERENCE_CASES[name](pde)
    h, e = zip(*[_truncation_error(pde, exact, outputs, n, {'default': {'order': order}})[::-1]
                 for n in (21, 41, 81)])
    orders = observed_orders(h, e)
    # on the vertex grid the ghost node at a neumann end keeps the order (a first derivative
    # condition one order up); a one-sided stencil next to a dirichlet end keeps it too
    assert min(orders) > order - 0.3, (orders, e)


def test_fd_stencils():
    assert centred_offsets(2, 2) == [-1, 0, 1] and centred_offsets(2, 4) == [-2, -1, 0, 1, 2]
    assert centred_offsets(1, 2) == [-1, 0, 1]
    assert stencil(2, [-1, 0, 1]) == [1, -2, 1]
    assert stencil(1, [-1, 0]) == [-1, 1]


def test_fd_dirichlet_nodes_are_not_states_and_neumann_nodes_are():
    pde = load_pde_definition(_path('nagumo_front_pde.json'))
    system = FiniteDifference(pde, 11).discretise()
    assert [str(s) for s in system.states] == [f'V__line_{i}' for i in range(1, 10)]
    assert len(system.membrane_nodes) == 11
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    system = FiniteDifference(pde, 11).discretise()
    assert len(system.states) == 11 and len(system.initial) == 11


@pytest.mark.parametrize('schemes, message', [
    ({'default': {'order': 3}}, 'even order'),
    ({'V:2': {'offsets': [0, 1]}}, 'too few'),
])
def test_fd_refuses_bad_schemes(schemes, message):
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    with pytest.raises(CAInputError, match=message):
        FiniteDifference(pde, 11, schemes).discretise()


def test_fd_refuses_too_few_nodes_and_interfaces():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    with pytest.raises(CAInputError, match='at least 3 nodes'):
        FiniteDifference(pde, 2)
    with pytest.raises(CAInputError, match='interfaces'):
        FiniteDifference(load_pde_definition(EXAMPLE), 11)


CABLE_IN_VARIABLES = ['r', 'I_end']


def _cable_with_in_variables():
    '''The passive cable with two parameters a module could set (CABLE_IN_VARIABLES): r acting on
    its first R_LEN through a local term, and I_end, a source and the end's neumann value; and
    the point value V_tip.'''
    doc = _doc('passive_cable_pde.json')
    doc['parameters'] += [{'name': 'R_LEN', 'value': 0.066},
                          {'name': 'g_eff', 'expression': '2*g_L'},
                          {'name': 'r', 'value': 0}, {'name': 'I_end', 'value': 0.5}]
    doc['equations'][0]['rhs'] = 'a/(2*R_a)*laplace(V) - I_ion - g_eff*r_on*V + I_end'
    doc['local_terms'] = [{'name': 'r_on', 'expression': 'r',
                           'regions': [{'domain': 'cable', 'subdomain': {
                               'type': 'straight_line', 'boundaries': [0, 'R_LEN']}}]}]
    doc['point_values'] = [{'name': 'V_tip', 'expression': 'V - I_ion',
                            'point': {'domain': 'cable', 'coordinates': ['L']}}]
    doc['boundary_conditions'][1]['value'] = 'I_end'
    doc['outputs'].append({'name': 'V_all', 'expression': 'V', 'domain': 'cable'})
    return parse_pde_definition(doc, _path('passive_cable_pde.json'))


def test_fd_on_a_shifted_line_gives_the_same_solution_shifted():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    exact, outputs = passive_cable_exact(pde)
    doc = _doc('passive_cable_pde.json')
    doc['parameters'].append({'name': 's', 'value': 0.3})
    doc['domains'][0]['mesh']['boundaries'] = ['s', 's + L']
    doc['fields'][0]['initial'] = 'V0*cos(pi*(x - s)/L)'
    doc['outputs'] = []
    shifted = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    moved = {'V': exact['V'].xreplace({X: X - shifted.symbols['s']})}
    x, y, _ = _fd_solution(pde, exact, outputs, 11, None, 'vertex', 0.5)
    x_s, y_s, _ = _fd_solution(shifted, moved, outputs, 11, None, 'vertex', 0.5)
    np.testing.assert_allclose(x_s, x + 0.3, atol=1e-12)
    np.testing.assert_allclose(y_s, y, rtol=1e-9, atol=1e-12)


def test_a_parameter_or_in_port_without_a_value_is_given_one_before_discretising():
    '''A PDE module's definition has no values (they come from the parameters file); one used on
    its own is given them with with_values.'''
    doc = _doc('passive_cable_pde.json')
    for p in doc['parameters']:
        p.pop('value', None)
    doc['parameters'].append({'name': 'r'})
    pde = parse_pde_definition(doc, _path('passive_cable_pde.json'))
    assert set(pde.parameters.values()) == {None}
    with pytest.raises(CAInputError, match=r'has no value: give one with with_values'):
        FiniteDifference(pde, 11)
    full = load_pde_definition(_path('passive_cable_pde.json'))
    given = pde.with_values({**full.parameters, 'r': 0.25})
    assert given.parameters == {**full.parameters, 'r': 0.25}
    FiniteDifference(given, 11).discretise()
    assert set(pde.parameters.values()) == {None}  # the original is unchanged


def test_fd_weights_a_region_by_its_overlap_with_each_cell():
    pde = _cable_with_in_variables()
    n = 11
    system = FiniteDifference(pde, n).discretise()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    r = pde.symbols['r']
    g_L, Cm = values[pde.symbols['g_L']], values[pde.symbols['Cm']]
    weights = [float((-sp.diff(rate, r) * Cm / (2 * g_L * state)).subs(values))
               for rate, state in zip(system.rates, system.states)]
    h = 0.2 / (n - 1)
    cells = [h / 2] + [h] * (n - 2) + [h / 2]
    # the region [0, 0.066] covers the cells of nodes 0-2 and 0.8 of node 3's, [0.05, 0.07]
    np.testing.assert_allclose(weights, [1, 1, 1, 0.8] + [0] * 7, atol=1e-12)
    assert sum(w * c for w, c in zip(weights, cells)) == pytest.approx(0.066)


SYNAPSE_CELLML = os.path.join(HERE, 'data', 'pde_coupling', 'modules',
                              'synapse_current_membrane.cellml')


def _with_synapse(name, L_syn, membrane_to=None):
    '''The cable of ``name`` with a second membrane, the synapse (I_syn = g_syn*r_syn*(V - E_syn)),
    on its first L_syn; with ``membrane_to``, its own membrane acts only on its first
    ``membrane_to`` too.'''
    doc = _doc(name)
    (domain,) = [d['name'] for d in doc['domains']]
    doc['parameters'] += [{'name': 'L_syn', 'value': L_syn}, {'name': 'r_syn', 'value': 0.5},
                          {'name': 'g_syn', 'value': 1.0}, {'name': 'E_syn', 'value': 1.0}]
    doc['equations'][0]['rhs'] += ' - I_syn'
    doc['membranes'].append({
        'name': 'synapse', 'cellml': SYNAPSE_CELLML,
        'regions': [{'domain': domain, 'subdomain': {'type': 'straight_line',
                                                    'boundaries': [0, 'L_syn']}}],
        'inputs': {f'synapse_current/{v}': v for v in ('V', 'r_syn', 'g_syn', 'E_syn')},
        'outputs': {'I_syn': 'synapse_current/I_syn'}})
    if membrane_to is not None:
        doc['parameters'].append({'name': 'L_mem', 'value': membrane_to})
        own = doc['membranes'][0]
        own.pop('domains')
        own['regions'] = [{'domain': domain, 'subdomain': {'type': 'straight_line',
                                                       'boundaries': [0, 'L_mem']}}]
    return parse_pde_definition(doc, _path(name))


def test_fd_puts_a_membrane_on_regions_only_at_the_nodes_it_overlaps_weighted_by_the_overlap():
    pde = _with_synapse('passive_cable_pde.json', 0.066)
    n = 11
    system = FiniteDifference(pde, n).discretise()
    on = {name: [m for m in system.membrane_nodes if m.membrane.name == name]
          for name in ('leak', 'synapse')}
    assert [m.node for m in on['leak']] == list(range(n))
    assert [m.node for m in on['synapse']] == [0, 1, 2, 3]  # [0, 0.066] ends in node 3's cell
    I_syn = [m.outputs['I_syn'] for m in on['synapse']]
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    # each node's rate has its own I_syn, weighted by the overlap as a local term is (the test
    # above); I_syn is absent (0) at the nodes outside
    weights = [float((-sp.diff(rate, s) * pde.symbols['Cm']).subs(values))
               for rate, s in zip(system.rates, I_syn)]
    np.testing.assert_allclose(weights, [1, 1, 1, 0.8], atol=1e-12)
    for rate in system.rates[4:]:
        assert not rate.free_symbols & set(I_syn)


def test_fd_leaves_in_variables_as_symbols_and_gives_point_values_and_outputs_at_every_node():
    pde = _cable_with_in_variables()
    system = FiniteDifference(pde, 6).discretise(in_variables=CABLE_IN_VARIABLES)
    r, I_end = pde.symbols['r'], pde.symbols['I_end']
    assert system.in_variables == [(r, 0.0), (I_end, 0.5)]
    # derived parameters are substituted: the rates use only the parameters with values
    free = set().union(*[rate.free_symbols for rate in system.rates])
    assert pde.symbols['g_eff'] not in free and {r, I_end} <= free
    assert free <= (set(system.parameters) | set(system.states) | {r, I_end, T}
                    | {s for m in system.membrane_nodes for s in m.outputs.values()})
    # I_end is a source everywhere, and at the end also sets the neumann condition (the ghost)
    assert sp.simplify(sp.diff(system.rates[-1], I_end) - sp.diff(system.rates[2], I_end)) != 0
    assert sp.simplify(sp.diff(system.rates[0], I_end) - sp.diff(system.rates[2], I_end)) == 0
    assert r not in system.parameters and pde.symbols['R_LEN'] in system.parameters
    (tip,) = system.point_values
    assert (tip.name, tip.domain, tip.x) == ('V_tip', 'cable', pde.symbols['L'])
    assert tip.values[5] == system.states[5] - system.membrane_nodes[5].outputs['I_ion']
    v_all = system.outputs[1]
    assert (v_all.name, v_all.x) == ('V_all', None) and v_all.values == system.states


def test_the_cell_grid_puts_nodes_at_cell_centres_and_seals_ends_by_zero_face_flux():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    system = FiniteDifference(pde, 5, grid='cell').discretise()
    (grid,) = system.grids
    L = pde.symbols['L']
    assert grid.spacing == L / 5 and grid.x[0] == L / 10 and grid.x[-1] == 9 * L / 10
    # second order: a sealed end node couples to its one neighbour only, g (V_1 - V_0)
    V0, V1 = system.states[:2]
    a, R_a, Cm = _symbols(pde, 'a', 'R_a', 'Cm')
    I0 = system.membrane_nodes[0].outputs['I_ion']
    assert sp.simplify(system.rates[0] - (a / (2 * R_a) * (V1 - V0) / (L / 5) ** 2 - I0) / Cm) == 0
    # a nagumo dirichlet end node is a state on the cell grid
    pde = load_pde_definition(_path('nagumo_front_pde.json'))
    assert len(FiniteDifference(pde, 5, grid='cell').discretise().states) == 5


def test_the_cell_grid_weights_a_region_by_its_cells():
    pde = _cable_with_in_variables()  # r acts on [0, 0.066] of a cable of 0.2
    system = FiniteDifference(pde, 10, grid='cell').discretise()
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    r = pde.symbols['r']
    weights = [float((-sp.diff(rate, r) / (2 * state)).subs(values) / values[pde.symbols['g_L']])
               for rate, state in zip(system.rates, system.states)]
    np.testing.assert_allclose(weights, [1, 1, 1, 0.3] + [0] * 6, atol=1e-12)


def test_from_cells_gives_cells_plus_one_vertex_nodes_or_cells_cell_nodes():
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    assert FiniteDifference.from_cells(pde, 7, grid='cell').nodes == {'cable': 7}
    assert FiniteDifference.from_cells(pde, 10).nodes == {'cable': 11}
    assert FiniteDifference.from_cells(pde, {'cable': 4}).nodes == {'cable': 5}
    with pytest.raises(CAInputError, match='grid is one of'):
        FiniteDifference(pde, 5, grid='staggered')


def test_line_mesh_gives_the_spacing_and_node_positions_in_the_parameters():
    """The mesh is its own step: spacing and positions from the line's start, length (here a
    symbol, so set at run time) and node count."""
    a, L = sp.symbols('a L')
    h, xs = line_mesh(a, L, 5)
    assert h == L / 4 and xs == [a, a + L / 4, a + L / 2, a + 3 * L / 4, a + L]
    h, xs = line_mesh(0, L, 4, grid='cell')
    assert h == L / 4 and xs == [L / 8, 3 * L / 8, 5 * L / 8, 7 * L / 8]


def test_the_finite_element_discretiser_says_how_to_get_fenicsx(monkeypatch):
    import sys
    from libcuflynx.pde.fem import FiniteElement
    monkeypatch.setitem(sys.modules, 'dolfinx', None)
    pde = load_pde_definition(_path('passive_cable_pde.json'))
    with pytest.raises(CAInputError, match='conda install -c conda-forge fenics-dolfinx'):
        FiniteElement(pde, 5).discretise()


def test_a_stateless_membranes_output_program_reads_its_external_inputs():
    '''A membrane with no states (algebraic: no variable of integration) still gives the program
    computing its outputs from the inputs the PDE sets.'''
    from libcuflynx.generators import kernel_ir
    _, am = kernel_ir.analyse_cellml(_path('nagumo_membrane.cellml'),
                                     [('membrane', 'V'), ('membrane', 'k'), ('membrane', 'alpha')])
    ((index, expr),) = kernel_ir.outputs_program(am, ['membrane/I_ion'])
    names = {v.index: v.name for v in kernel_ir._Variables(am).variables}
    assert names[index] == 'I_ion' and {names[r[1]] for r in kernel_ir.references(expr, set())
                                         if r[0] == 'in'} == {'V', 'k', 'alpha'}
