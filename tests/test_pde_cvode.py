'''The method of lines with CVODE (libcuflynx.pde.cvode): the generated C's rates equal the
discretised system's, and its solutions converge at the schemes' orders, as scipy's do in
test_pde_definition.py.'''

import dataclasses
import math
import os
import shutil

import numpy as np
import pytest
import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.generators.cpp.batched import BatchedBuildError
from libcuflynx.pde import load_pde_definition
from libcuflynx.pde.cvode import LINEAR_SOLVERS, MethodOfLines, point_value
from libcuflynx.pde.definition import X, T
from libcuflynx.pde.fd import FiniteDifference
from libcuflynx.pde.verification import observed_orders

from test_pde_definition import (CABLE_IN_VARIABLES, REFERENCE_CASES, _cable_with_in_variables, _path,
                                 _with_synapse)

pytestmark = pytest.mark.skipif(
    shutil.which('cmake') is None or not (shutil.which('cc') or shutil.which('gcc')),
    reason='needs CMake and a C compiler')


@pytest.fixture(scope='module')
def build(tmp_path_factory):
    parent = str(tmp_path_factory.mktemp('pde_c'))

    def make(system):
        try:
            return MethodOfLines(system, parent=parent)
        except BatchedBuildError as exc:
            pytest.skip(f'needs SUNDIALS 6 or later with KLU (set SUNDIALS_DIR): {exc}'[:500])
    return make


def fhn_outputs(pde):
    '''The FitzHugh-Nagumo membrane of fhn_membrane.cellml in closed form: I_ion and dw/dt.'''
    V, w = pde.function('V'), sp.Symbol('w')
    return -V * (1 - V) * (V - sp.Rational(1, 10)) + w, sp.Rational(8, 100) * (V - w / 2)


def _closed_form(system, pde, mol, name):
    '''The system with its membranes in closed form, as ``f(t, y)`` in the solver's state order,
    at the parameters ``mol`` holds.'''
    params = dict(zip(system.parameters, mol.p))
    rates = [None] * mol.size
    closed = {}
    for m in system.membrane_nodes:
        base = mol.membrane_states.get((m.domain, m.node, mol.membrane_of(m)))
        if m.membrane.name == 'synapse':
            i = {k.split('/')[1]: e for k, e in m.inputs.items()}
            closed[m.outputs['I_syn']] = i['g_syn'] * i['r_syn'] * (i['V'] - i['E_syn'])
        elif name == 'fhn':
            I_ion, dw = fhn_outputs(pde)
            w = sp.Symbol(f'w_{base}')
            V = m.inputs['membrane/V']
            closed[m.outputs['I_ion']] = I_ion.subs(pde.function('V'), V).subs(sp.Symbol('w'), w)
            rates[base] = dw.subs(pde.function('V'), V).subs(sp.Symbol('w'), w)
        else:
            closed[m.outputs['I_ion']] = REFERENCE_CASES[name](pde)[1]['I_ion'].subs(
                pde.function('V'), m.inputs['membrane/V'])
    for s, r in zip(system.states, system.rates):
        rates[mol.index[s]] = r.xreplace(closed)
    ins = {s: d for s, d in system.in_variables}
    y = [None] * mol.size
    for s, k in mol.index.items():
        y[k] = s
    for (_, _, m), base in mol.membrane_states.items():
        if mol.membranes[m][1].n_states:
            y[base] = sp.Symbol(f'w_{base}')
    return sp.lambdify((T, y), [sp.sympify(r).xreplace(ins).xreplace(params) for r in rates])


CASES = {
    'passive vertex order 2': ('passive_cable_pde.json', 'vertex', 2, {'g_L': 0.3, 'L': 0.25}),
    'nagumo vertex order 4': ('nagumo_front_pde.json', 'vertex', 4, {'D': 1.5, 'alpha': 0.3}),
    'nagumo cell order 4': ('nagumo_front_pde.json', 'cell', 4, {'k': 2.0}),
    'fhn cell order 2': ('fhn_cable_pde.json', 'cell', 2, {'D': 0.7}),
}


def _load(name):
    return load_pde_definition(_path(name))


@pytest.mark.parametrize('case', sorted(CASES))
def test_the_c_rates_equal_the_systems_at_any_parameters(build, case):
    name, grid, order, changed = CASES[case]
    pde = _load(name)
    system = FiniteDifference(pde, 13, {'default': {'order': order}}, grid).discretise()
    mol = build(system)
    rng = np.random.default_rng(1)
    for values in ({}, changed):  # new values reach the coefficients without a rebuild
        mol.set_parameters(values)
        f = _closed_form(system, pde, mol, 'fhn' if 'fhn' in name else name)
        for t in (0.0, 0.7):
            y = mol.initial_states() + 0.1 * rng.standard_normal(mol.size)
            np.testing.assert_allclose(mol.rates(t, y), f(t, y), rtol=1e-11, atol=1e-11)


def test_in_variables_and_region_weights_reach_the_rates(build):
    pde = _cable_with_in_variables()
    system = FiniteDifference(pde, 11).discretise(in_variables=CABLE_IN_VARIABLES)
    mol = build(system)
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    ins = {pde.symbols['r']: 0.7, pde.symbols['I_end']: -0.2}
    mol.set_in_variables({'r': 0.7, 'I_end': -0.2})
    y = np.linspace(0.3, 1.1, mol.size)
    closed = {m.outputs['I_ion']: values[pde.symbols['g_L']] * m.inputs['membrane/V']
              for m in system.membrane_nodes}
    subs = dict(zip(system.states, y))
    expected = [float(r.xreplace(closed).xreplace(ins).xreplace(values).xreplace(subs))
                for r in system.rates]
    np.testing.assert_allclose(mol.rates(0.0, y)[[mol.index[s] for s in system.states]], expected,
                               rtol=1e-12)


@pytest.mark.parametrize('case', ['cable with ports', 'fhn cell order 2'])
def test_the_pattern_holds_every_row_a_state_or_an_in_variable_changes(build, case):
    if case == 'cable with ports':
        pde, ports = _cable_with_in_variables(), {'r': 0.7, 'I_end': -0.2}
    else:
        pde, ports = _load(CASES[case][0]), {}
    system = FiniteDifference(pde, 11).discretise(in_variables=list(ports))
    mol = build(system)
    rng = np.random.default_rng(2)
    y = mol.initial_states() + 0.1 * rng.standard_normal(mol.size)
    mol.set_in_variables(ports)
    f0 = mol.rates(0.3, y)
    for j in range(mol.size):
        dy = y.copy()
        dy[j] += 1e-3
        changed = set(np.flatnonzero(mol.rates(0.3, dy) != f0))
        assert changed <= {r for r, cols in enumerate(mol.pattern) if j in cols}, j
    changed = set()
    for name, value in ports.items():
        mol.set_in_variables({**ports, name: value + 0.5})
        changed |= set(np.flatnonzero(mol.rates(0.3, y) != f0))
    assert changed <= set(mol.in_variable_rows)
    assert bool(changed) == bool(ports) == bool(mol.in_variable_rows)


def _cvode_error(pde, exact, nodes, order, grid, build, t_end=2.0):
    system = FiniteDifference(pde, nodes, {'default': {'order': order}}, grid).discretise()
    mol = build(system)
    values = {pde.symbols[k]: v for k, v in pde.parameters.items()}
    (g,) = system.grids
    x = np.array([float(g.x[int(str(s).rsplit('_', 1)[1])].subs(values)) for s in system.states])
    u = sp.lambdify((X, T), exact[pde.fields[0]].subs(values))
    index = [mol.index[s] for s in system.states]
    y0 = np.zeros(mol.size)
    y0[index] = u(x, 0)
    y = mol.run([t_end], y0=y0, rtol=1e-11, atol=1e-13)[-1, index]
    return float(g.spacing.subs(values)), np.max(np.abs(y - u(x, t_end)))


@pytest.mark.parametrize('grid', ['vertex', 'cell'])
@pytest.mark.parametrize('name', sorted(REFERENCE_CASES))
@pytest.mark.parametrize('order', [2, 4])
def test_cvode_solutions_converge_at_the_schemes_order(build, name, order, grid):
    pde = _load(name)
    exact, _ = REFERENCE_CASES[name](pde)
    counts = (20, 40, 80) if grid == 'cell' else (21, 41, 81)
    h, e = zip(*[_cvode_error(pde, exact, n, order, grid, build) for n in counts])
    orders = observed_orders(h, e)
    assert min(orders) > order - 0.3, (orders, e)


@pytest.mark.parametrize('linear_solver', LINEAR_SOLVERS)
def test_a_membrane_with_states_runs_with_each_linear_solver_as_scipy_does(build, linear_solver):
    from scipy.integrate import solve_ivp
    pde = _load('fhn_cable_pde.json')
    system = FiniteDifference(pde, 40, {'default': {'order': 2}}, 'cell').discretise()
    mol = build(system)
    mol.set_parameters()
    y0 = mol.initial_states()
    assert y0[mol.membrane_states[('cable', 0, 0)]] == 0.05  # w's initial value names w_init
    times = [0.0, 5.0, 10.0]
    got = mol.run(times, rtol=1e-9, atol=1e-11, linear_solver=linear_solver)
    f = _closed_form(system, pde, mol, 'fhn')
    ref = solve_ivp(lambda t, y: f(t, y), (0, 10.0), y0, method='Radau', t_eval=times,
                    rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(got, ref.y.T, atol=1e-6)
    stats = mol.stats()
    assert stats['steps'] > 0 and stats['jacobians'] > 0
    if linear_solver == 'klu':  # a coloured Jacobian takes a few rate evaluations, not one per column
        assert stats['linear_solver_rate_evaluations'] <= 5 * stats['jacobians']


def test_a_second_build_of_the_same_system_is_loaded_not_rebuilt(build):
    system = FiniteDifference(_load('passive_cable_pde.json'), 9).discretise()
    build(system)
    assert build(system).build_seconds == 0.0


def test_two_membranes_on_a_node_and_one_ending_mid_domain_keep_the_systems_rates_and_loops(build):
    '''fhn (with its state w) on the first 13.3 of the cable and the synapse on its first 6.1: the
    nodes hold V and w, then only V, and up to three membranes' outputs.'''
    pde = _with_synapse('fhn_cable_pde.json', 6.1, membrane_to=13.3)
    lines = []
    for n in (20, 40):
        system = FiniteDifference(pde, n, {'default': {'order': 2}}, 'cell').discretise()
        mol = build(system)
        mol.set_parameters()
        assert {mol.node_size[('cable', i)] for i in range(n)} == {1, 2}
        f = _closed_form(system, pde, mol, 'fhn')
        rng = np.random.default_rng(3)
        y = mol.initial_states() + 0.1 * rng.standard_normal(mol.size)
        np.testing.assert_allclose(mol.rates(0.2, y), f(0.2, y), rtol=1e-11, atol=1e-11)
        lines.append(len(mol.context['membrane_code']) + len(mol.context['rate_code']))
    assert lines[0] == lines[1]  # runs of nodes are loops: twice the nodes, the same code


def test_a_membrane_on_a_region_ending_between_nodes_converges_with_the_grid(build):
    '''The charge on the passive cable with the synapse on its first 0.0737 (inside a cell, at a
    different place in it on each grid) converges to the finest grid's at first order or better
    (second when the region ends on a cell face).'''
    pde = _with_synapse('passive_cable_pde.json', 0.0737)
    counts = (20, 40, 80, 160, 640)
    charge = []
    for n in counts:
        system = FiniteDifference(pde, n, {'default': {'order': 2}}, 'cell').discretise()
        mol = build(system)
        index = [mol.index[s] for s in system.states]
        charge.append(np.sum(mol.run([2.0], rtol=1e-11, atol=1e-13)[-1, index]) * 0.2 / n)
    errors = np.abs(np.array(charge[:-1]) - charge[-1])
    orders = observed_orders([0.2 / n for n in counts[:-1]], errors)
    assert min(orders) > 0.9, (orders, errors)


def test_a_length_set_at_run_time_gives_a_fresh_discretisations_rates_unless_it_moves_a_region(build):
    '''The synapse on the first 0.0737 of the cable (L 0.2, 20 cells): nodes 0-7 carry it, node 8
    on is left out. L 0.21 keeps that (the rates equal the system discretised at L 0.21); L 0.1
    would put it on nodes 8-14, so it is refused and the parameters stay.'''
    pde = _with_synapse('passive_cable_pde.json', 0.0737)

    def discretise(values):
        return FiniteDifference(pde.with_values(values), 20, {'default': {'order': 2}},
                                'cell').discretise()
    mol = build(discretise({}))
    mol.set_parameters({'L': 0.21})
    fresh = build(discretise({'L': 0.21}))
    fresh.set_parameters()
    assert mol.index == fresh.index
    y = fresh.initial_states() + 0.1 * np.random.default_rng(5).standard_normal(fresh.size)
    np.testing.assert_allclose(mol.rates(0.3, y), fresh.rates(0.3, y), rtol=1e-12, atol=1e-12)
    before = mol.p.copy()
    with pytest.raises(CAInputError, match='membrane synapse reaches node 8 of domain cable'):
        mol.set_parameters({'L': 0.1})
    np.testing.assert_array_equal(mol.p, before)
    mol.set_parameters({'L': 0.1, 'L_syn': 0.0737 / 2})  # the region scaled with the cable


COUPLING_MODULES = os.path.join(os.path.dirname(__file__), 'data', 'pde_coupling', 'modules')
RELAY_VALUES = {'D': 1.0, 'L': 2.0, 'eps': 0.01, 'I_stim': 0.0, 'L_stim': 0.2, 'r_syn': 0.0,
                'g_syn': 1.0, 'E_syn': 1.0, 'L_syn': 0.2}


def _point_at(name, values, nodes, x=None):
    '''The point value of definition ``name`` on a cell grid of ``nodes`` nodes, read at ``x``
    (default: its point), and the grid.'''
    pde = load_pde_definition(os.path.join(COUPLING_MODULES, name)).with_values(values)
    system = FiniteDifference(pde, nodes, {'default': {'order': 2}}, 'cell').discretise()
    o = system.point_values[0]
    if x is not None:
        o = dataclasses.replace(o, x=sp.sympify(x))
    grid = next(g for g in system.grids if g.name == o.domain)
    p = {s: v for s, v in zip(system.parameters, system.defaults)}
    xs = [float(xi.subs(p)) for xi in grid.x]
    _, value, _ = point_value(o, grid, float(o.x.subs(p)), xs)
    return value.subs(p), grid, xs


def test_a_point_value_between_an_end_node_and_its_face_meets_the_boundary_condition():
    # a sealed end: the face value is the end node's, not extrapolated from the two last nodes
    value, grid, _ = _point_at('relay_fibre_pde.json', RELAY_VALUES, 10)
    assert sp.simplify(value - grid.values[('V', 9)]) == 0
    value, grid, _ = _point_at('relay_fibre_pde.json', RELAY_VALUES, 10, x=0)
    assert sp.simplify(value - grid.values[('V', 0)]) == 0
    # a dirichlet end: the face value is the condition's
    tube = {'v': 1.0, 'D': 0.1, 'k': 0.5, 'L': 1.0, 'c_in': 0.7}
    value, _, _ = _point_at('tube_transport_pde.json', tube, 8, x=0)
    assert float(value) == pytest.approx(0.7)
    # past the last node, a smooth sealed field is read to second order
    errors, spacings = [], []
    for n in (10, 20, 40):
        x = 2.0 - 2.0 / n / 4
        value, grid, xs = _point_at('relay_fibre_pde.json', RELAY_VALUES, n, x=x)
        nodes = {grid.values[('V', i)]: math.cos(math.pi * xi / 2.0) for i, xi in enumerate(xs)}
        errors.append(abs(float(value.subs(nodes)) - math.cos(math.pi * x / 2.0)))
        spacings.append(2.0 / n)
    assert min(observed_orders(spacings, errors)) > 1.7, errors


def test_a_point_value_reading_a_membrane_output_refuses_sensitivities(tmp_path):
    '''A point value of a membrane output reads it from the last evaluation of the rates, so a cpp model
    with one has no forward sensitivities (their difference quotients would read it at other states); the
    relay's V_tip, of a field, keeps them.'''
    import json
    import types
    from libcuflynx.generators.cpp.generator import CVS0DCppGenerator
    from libcuflynx.pde.cvode import NodeCode

    doc = json.load(open(os.path.join(COUPLING_MODULES, 'relay_fibre_pde.json')))
    for m in doc['membranes']:
        m['cellml'] = os.path.normpath(os.path.join(COUPLING_MODULES, m['cellml']))
    doc['point_values'].append({'name': 'I_tip', 'expression': 'I_ion',
                                'point': {'domain': 'fibre', 'coordinates': ['L']}})
    path = tmp_path / 'relay_fibre_pde.json'
    path.write_text(json.dumps(doc))
    pde = load_pde_definition(str(path)).with_values(RELAY_VALUES)
    code = NodeCode(FiniteDifference.from_cells(pde, 10).discretise())
    assert code.lagged_point_values == ['I_tip']

    def why(*modules):
        return CVS0DCppGenerator._no_sensitivities(types.SimpleNamespace(solver='CVODE'), (), {}, (), (), (), modules)
    assert why(types.SimpleNamespace(row='fibre_A', code=code)).startswith(
        'point value fibre_A/I_tip reads a membrane output from the previous evaluation')
    doc['point_values'].pop()
    path.write_text(json.dumps(doc))
    relay = NodeCode(FiniteDifference.from_cells(load_pde_definition(str(path)).with_values(RELAY_VALUES), 10)
                     .discretise())
    assert relay.lagged_point_values == [] and why(types.SimpleNamespace(row='fibre_A', code=relay)) == ''
