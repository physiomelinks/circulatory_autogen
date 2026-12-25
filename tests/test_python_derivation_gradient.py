'''Gradients and sensitivities to a parameter a python derivation reads: those of the same
equation written as a coupled CellML component (#1030).'''

import json
import os
import shutil

import numpy as np
import pytest

from derivation_toy import BATCHED, toy_param_id

CASES = {
    'one run': (['drv/k', 'cell/u'], ((2.0,),), {}),
    'two sub-experiments': (['drv/k', 'cell/u'], ((1.0, 1.0),), {}),
    'two experiments': (['drv/k', 'cell/u'], ((2.0,), (1.0,)), {}),
    # tau differs between the runs and depends on the calibrated q too
    'the other input set by params_to_change': (
        ['drv/q', 'cell/u'], ((1.0, 1.0), (1.0, 1.0)),
        {'params_to_change': {'drv/k': [[1.0, 3.0], [2.0, 0.5]]}}),
    # null is the model's value: the calibrated one for a calibrated parameter
    'the calibrated input null': (
        ['drv/k', 'cell/u'], ((1.0, 1.0), (1.0, 1.0)),
        {'params_to_change': {'drv/k': [[None, None], [None, None]]}}),
    'the calibrated input null in some sub-experiments': (
        ['drv/k', 'cell/u'], ((1.0, 1.0), (1.0, 1.0)),
        {'params_to_change': {'drv/k': [[None, 3.0], [2.0, None]]}}),
    'the other input null in some sub-experiments': (
        ['drv/q', 'cell/u'], ((1.0, 1.0), (1.0, 1.0)),
        {'params_to_change': {'drv/k': [[None, 3.0], [2.0, None]]}}),
    # null on the derivation's output is what the derivation gives; the model's file has 2
    'the output null': (
        ['drv/k', 'cell/u'], ((1.0, 1.0), (1.0, 1.0)),
        {'params_to_change': {'cell/tau': [[None, None], [None, None]]}}),
    'the output null in some sub-experiments': (
        ['drv/k', 'cell/u'], ((1.0, 1.0), (1.0, 1.0)),
        {'params_to_change': {'cell/tau': [[None, 3.0], [2.0, None]]}}),
    # k is 3 in both sub-experiments, so setting it does not change it in the second
    'the output null, an input set': (
        ['drv/q', 'cell/u'], ((1.0, 1.0),),
        {'params_to_change': {'cell/tau': [[None, None]], 'drv/k': [[3.0, 3.0]]}}),
}
# the coupled model has no parameter tau = k q (q is 2): the k that gives the same tau
COUPLED = {
    'the output null': {},
    'the output null in some sub-experiments': {
        'params_to_change': {'drv/k': [[None, 1.5], [1.0, None]]}},
    'the output null, an input set': {
        'params_to_change': {'drv/k': [[3.0, 3.0]]}},
}
POINTS = [(3.0, 1.0), (1.5, 2.0), (3.0, 1.0)]


def _engines(tmp_path, backend, case):
    calibrated, sim_times, protocol = CASES[case]
    return [toy_param_id(tmp_path, backend, coupled, calibrated, sim_times, do_ad=True,
                         **(COUPLED.get(case, protocol) if coupled else protocol))
            for coupled in (True, False)]


@pytest.mark.integration
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('backend', ['casadi', 'myokit', 'aadc'])
def test_cost_and_gradient(tmp_path, request, backend, case):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
        if case != 'one run':
            pytest.skip('the AADC gradient takes one experiment of one sub-experiment')
    if backend == 'myokit' and case in ('the calibrated input null in some sub-experiments',
                                        'the output null in some sub-experiments'):
        pytest.skip('the Myokit gradient refuses a calibrated parameter set to a number')
    coupled, python = _engines(tmp_path, backend, case)
    for point in map(np.array, POINTS):
        assert float(python.get_cost(point)) == pytest.approx(float(coupled.get_cost(point)),
                                                              rel=1e-5)
        assert np.ravel(python.get_gradient(point)) == pytest.approx(
            np.ravel(coupled.get_gradient(point)), rel=2e-3, abs=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize('backend, case', [
    ('myokit', 'one run'),  # the FSA arm takes one sub-experiment
    ('casadi', 'one run'), ('casadi', 'two sub-experiments'), ('casadi', 'two experiments')])
def test_observable_sensitivities(tmp_path, backend, case):
    coupled, python = _engines(tmp_path, backend, case)
    for point in map(np.array, POINTS):
        expected = coupled.get_observable_sensitivities(point)
        found = python.get_observable_sensitivities(point)
        assert found.keys() == expected.keys()
        assert len(found) == sum(len(times) for times in CASES[case][1])
        values = [tuple(row.values()) for row in expected.values()]
        assert len(set(values)) == len(values)  # each run's own
        for observable, row in expected.items():
            assert abs(row['drv/k']) > 1e-3
            assert found[observable] == pytest.approx(row, rel=2e-3)


@pytest.mark.integration
@pytest.mark.parametrize('case', COUPLED)
@pytest.mark.parametrize('backend', ['casadi', 'myokit', 'solve_ivp'])
def test_the_costs_with_a_null_output_agree(tmp_path, backend, case):
    calibrated, sim_times, protocol = CASES[case]
    coupled, python = [
        toy_param_id(tmp_path, backend, c, calibrated, sim_times, do_ad=backend == 'casadi', **p)
        for c, p in ((True, COUPLED[case]), (False, protocol))]
    for point in map(np.array, POINTS):
        expected = float(np.ravel(coupled.get_cost_from_params(point))[0])
        for cost in (python.get_cost, python.get_cost_from_params, python.get_cost):
            assert float(np.ravel(cost(point))[0]) == pytest.approx(expected, rel=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['casadi', 'myokit', 'solve_ivp'])
def test_none_is_the_derived_value_only_for_an_output(tmp_path, backend):
    '''An ordinary parameter and an unknown name given None do what they do on a model without
    python derivations.'''
    def outcome(engine, name):
        try:
            engine.sim_helper.set_param_vals([name], [None])
        except Exception as error:  # noqa: BLE001 - whatever the backend raises is compared
            return type(error)  # the message has the path of the model
        return None

    engines = [toy_param_id(tmp_path, backend, coupled, ['drv/k', 'cell/u'])
               for coupled in (True, False)]
    for name in ('cell/u', 'cell/nosuch'):
        plain, python = [outcome(engine, name) for engine in engines]
        assert python == plain
        assert plain is not None or (backend, name) == ('casadi', 'cell/u')
    assert outcome(engines[1], 'cell/tau') is None


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['casadi', 'myokit', 'solve_ivp'])
@pytest.mark.parametrize('changes', [
    {'cell/tau': [[None, None], [None, None]], 'drv/k': [[1.0, 3.0], [2.0, 0.5]]},
    {'cell/tau': [[None, 3.0], [2.0, None]], 'drv/k': [[3.0, 3.0], [None, 0.5]]},
    {'cell/tau': [[None, None], [None, None]]}])
def test_a_pooled_plot_places_a_null_output_at_the_value_simulated(tmp_path, backend, changes):
    from types import SimpleNamespace

    from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs
    engine = toy_param_id(tmp_path, backend, False, ['drv/q', 'cell/u'],
                          ((1.0, 1.0), (1.0, 1.0)), params_to_change=changes)
    engine.best_param_vals = np.array([1.5, 2.0])
    helper = engine.sim_helper
    simulated, run = [], helper.run

    def recording_run(*args, **kwargs):
        simulated.append(helper.python_derivations.values['tau_cell'])
        return run(*args, **kwargs)
    helper.run = recording_run
    engine.get_cost_from_params(engine.best_param_vals)
    assert len(simulated) == 4
    plotter = ParamIDPlotOutputs(SimpleNamespace(param_id=engine,
                                                 protocol_info=engine.protocol_info))
    for i, (e, s) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        if changes['cell/tau'][e][s] is None:
            assert plotter._model_param_value('cell/tau', e, s) == pytest.approx(simulated[i])


@pytest.mark.unit
def test_an_output_given_null_is_derived_again_with_the_chain_that_reads_it(tmp_path):
    from test_python_derivations_runtime import _runtime

    def entry(name, x, y):
        return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
                'units': {'x': 'dimensionless', 'y': 'dimensionless'}}
    runtime = _runtime(tmp_path, [entry('a', 'm/a', 'm/b'), entry('b', 'm/b', 'm/c')])
    assert runtime.update(['m/b'], [5.0]) == (['m/c'], [10.0])
    # no input changed since, and b is derived from a = 1 again, then c from b
    assert runtime.update([], [], derive={'b_m'}) == (['m/b', 'm/c'], [2.0, 4.0])
    assert runtime.changed_by(['m/b']) == {'b_m', 'c_m'}


@pytest.mark.unit
def test_downstream_follows_a_chain_of_derivations(tmp_path):
    from test_python_derivations_runtime import _runtime

    def entry(name, x, y):
        return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
                'units': {'x': 'dimensionless', 'y': 'dimensionless'}}
    runtime = _runtime(tmp_path, [entry('a', 'm/a', 'm/b'), entry('b', 'm/b', 'm/c'),
                                  entry('d', 'm/d', 'm/e')])
    assert runtime.downstream(['m/a']) == {'b_m', 'c_m'}
    assert runtime.downstream(['m/d']) == {'e_m'}
    assert runtime.downstream([]) == set()


@pytest.mark.integration
def test_a_simulated_cost_after_a_gradient(tmp_path):
    '''The finite differences simulate after the CasADi functions were built: the helper then
    runs with numbers, whatever the CasADi version (the lowest allowed one refuses to turn a
    symbol into a number).'''
    coupled, python = _engines(tmp_path, 'casadi', 'two experiments')
    for engine in (coupled, python):
        for point in map(np.array, POINTS):
            expected = float(engine.get_cost(point))
            engine.get_gradient(point)
            assert float(np.ravel(engine.get_cost_from_params(point))[0]) == pytest.approx(
                expected, rel=1e-5)


#: the toy's parameters as set_param_vals and as the generated model name them
HOISTED = {'drv/k': 'parameters/k_drv', 'drv/q': 'parameters/q_drv',
           'cell/tau': 'parameters/tau_cell'}


@pytest.mark.integration
@pytest.mark.parametrize('case', ['one run', 'the other input set by params_to_change',
                                  'the other input null in some sub-experiments',
                                  'the output null, an input set'])
@pytest.mark.parametrize('names', ['vessel', 'model'])
@pytest.mark.parametrize('backend', ['casadi', 'myokit', 'solve_ivp', *BATCHED])
def test_a_parameter_is_the_derivations_by_either_name(tmp_path, backend, names, case):
    '''``parameters/k_drv``, the generated model's own name of ``drv/k``: calibrated, set by
    params_to_change, null, and differentiated.'''
    if backend in BATCHED and shutil.which('cmake') is None:
        pytest.skip('cmake not found, which the batched C solvers need')
    calibrated, sim_times, protocol = CASES[case]

    def named(name):
        return HOISTED.get(name, name) if names == 'model' else name
    do_ad = backend in ('casadi', 'myokit')
    coupled = toy_param_id(tmp_path, backend, True, calibrated, sim_times, do_ad=do_ad,
                           **COUPLED.get(case, protocol))
    python = toy_param_id(
        tmp_path, backend, False, [named(name) for name in calibrated], sim_times, do_ad=do_ad,
        hoisted=True, params_to_change={named(name): rows for name, rows in
                                        protocol.get('params_to_change', {}).items()})
    for point in map(np.array, POINTS):
        assert float(np.ravel(python.get_cost_from_params(point))[0]) == pytest.approx(
            float(np.ravel(coupled.get_cost_from_params(point))[0]), rel=1e-5)
        if do_ad:
            assert np.ravel(python.get_gradient(point)) == pytest.approx(
                np.ravel(coupled.get_gradient(point)), rel=2e-3, abs=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize('listed, in_model', [
    ('heart/C', 'parameters/C_heart'), ('G', 'parameters_global/G'),
    ('heart/C', 'instance_parameters/heart_C'), ('G', 'global_parameters/G')])
def test_a_derivations_parameter_has_every_name_the_solver_takes(tmp_path, listed, in_model):
    from types import SimpleNamespace

    from test_python_derivations_runtime import _runtime

    from libcuflynx.solver_wrappers.name_resolver import VariableNameResolver
    runtime = _runtime(tmp_path, [{
        'name': 'a', 'python': 'f.py:double', 'inputs': {'x': listed}, 'outputs': {'y': 'm/b'},
        'units': {'x': 'dimensionless', 'y': 'dimensionless'}}])
    component, name = in_model.split('/')
    resolver = VariableNameResolver([], [{'component': component, 'name': name},
                                         {'component': 'other', 'name': 'x'}])
    runtime.use_names_of(SimpleNamespace(_resolve_name=resolver.resolve))
    (key,) = runtime.inputs
    helper_name = listed if '/' in listed else f'global/{listed}'
    assert {runtime.key(n) for n in (helper_name, in_model)} == {key}
    assert runtime.key('other/x') not in runtime.inputs | runtime.outputs
    assert runtime.key('not/there') not in runtime.inputs | runtime.outputs


@pytest.mark.integration
@pytest.mark.parametrize('solver', ['CVODE_myokit', 'CVODES_batched_c', 'solve_ivp',
                                    'casadi_integrator', 'aadc_semi_implicit'])
@pytest.mark.parametrize('one, other', [('global/k', 'parameters_global/k'),
                                        ('tank/a', 'parameters/a_tank')])
def test_a_derivation_knows_a_global_and_a_vessel_parameter_by_either_name(
        tmp_path, solver, one, other):
    '''a = 2 k, with k a global: setting k, or giving a null, by either name gives 2 k.'''
    from test_params_to_change_null import (HOISTED, MODEL_TYPE, SOLVER_INFO, _model,
                                            _skip_unless_available)

    from libcuflynx.solver_wrappers import get_simulation_helper
    _skip_unless_available(solver)
    model = _model(str(tmp_path), MODEL_TYPE[solver], HOISTED)
    (tmp_path / 'f.py').write_text('def f(inputs, units):\n    return {"a": 2 * inputs["k"]}\n')
    with open(os.path.splitext(model)[0] + '_python_derivations.json', 'w') as f:
        json.dump({'derivations': [{'name': 'a_of_k', 'python': 'f.py:f', 'inputs': {'k': 'k'},
                                    'outputs': {'a': 'tank/a'},
                                    'units': {'k': 'per_s', 'a': 'dimensionless'}}]}, f)
    helper = get_simulation_helper(
        model_path=model, model_type=MODEL_TYPE[solver], solver=solver, dt=0.01, sim_time=1.0,
        solver_info={'solver': solver, **SOLVER_INFO[solver]})
    for name in (one, other):
        if one == 'global/k':
            helper.set_param_vals([name], [0.7 if name == one else 0.9])
            expected = 1.4 if name == one else 1.8
        else:
            helper.set_param_vals(['global/k', name], [0.6, 5.0])
            helper.set_param_vals([name], [None])
            expected = 1.2
        assert helper.run()
        a_x, x = (np.ravel(helper.get_results([v], flatten=True)[0]) for v in ('tank/y', 'tank/x'))
        assert a_x / x == pytest.approx(np.full(len(x), expected), rel=1e-6)
