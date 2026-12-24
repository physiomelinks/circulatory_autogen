'''Gradients and sensitivities to a parameter a python derivation reads: those of the same
equation written as a coupled CellML component (#1030).'''

import numpy as np
import pytest

from derivation_toy import toy_param_id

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
}
POINTS = [(3.0, 1.0), (1.5, 2.0), (3.0, 1.0)]


def _engines(tmp_path, backend, case):
    calibrated, sim_times, protocol = CASES[case]
    return [toy_param_id(tmp_path, backend, coupled, calibrated, sim_times, do_ad=True,
                         **protocol) for coupled in (True, False)]


@pytest.mark.integration
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('backend', ['casadi', 'myokit', 'aadc'])
def test_cost_and_gradient(tmp_path, request, backend, case):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
        if case != 'one run':
            pytest.skip('the AADC gradient takes one experiment of one sub-experiment')
    if backend == 'myokit' and case == 'the calibrated input null in some sub-experiments':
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
