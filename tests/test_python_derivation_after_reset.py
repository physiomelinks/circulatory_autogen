'''A python derivation's output after the reset that follows every experiment: the costs of the
same equation written as a coupled CellML component (#1028).'''

import numpy as np
import pytest

from derivation_toy import BACKENDS, costs, toy_model, toy_param_id

CASES = {
    'one experiment, twice': (((1.0, 1.0),), {}, [(3.0,), (3.0,)]),
    'pre_time': (((1.0, 1.0),), {'pre_times': [1.0]}, [(3.0,), (3.0,)]),
    'two experiments': (((2.0,), (2.0,)), {}, [(3.0,), (4.0,), (1.0,)]),
    'input set by params_to_change': (
        ((2.0,), (2.0,)), {'params_to_change': {'drv/k': [[4.0], [4.0]]}}, [(3.0,), (3.0,)]),
}


@pytest.mark.integration
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('backend', BACKENDS)
def test_every_cost_is_that_of_the_coupled_component(tmp_path, request, backend, case):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    sim_times, protocol, points = CASES[case]
    # an input that params_to_change sets is not calibrated here
    calibrated = ['cell/u'] if 'params_to_change' in protocol else ['drv/k']
    coupled, python = (costs(toy_param_id(tmp_path, backend, kind, calibrated, sim_times,
                                          **protocol), *points) for kind in (True, False))
    assert python == pytest.approx(coupled, rel=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['solve_ivp', 'casadi'])
def test_after_an_offline_warm_up(tmp_path, backend):
    '''The outputs are set again and runs still start from the end of the warm-up.'''
    coupled, python = (costs(toy_param_id(tmp_path, backend, kind, ['cell/u'],
                                          offline_pre_time=1.0,
                                          params_to_change={'drv/k': [[4.0]]}),
                             (1.0,), (1.0,), (2.0,)) for kind in (True, False))
    assert python == pytest.approx(coupled, rel=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize('backend', BACKENDS)
def test_a_reset_helper_has_the_derived_value_not_the_stored_one(tmp_path, request, backend):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = BACKENDS[backend]
    path = toy_model(tmp_path, backend, coupled=False)
    (tmp_path / 'f.py').write_text(
        'def f(inputs, units):\n    return {"tau": 5 * inputs["k"] * inputs["q"]}\n')
    helper = get_simulation_helper(path, solver, model_type=model_type, dt=0.01, sim_time=1.0,
                                   solver_info={'solver': solver, **solver_info})

    def x():
        assert helper.run()
        return np.array(helper.get_results([['cell/x']])[0][0], dtype=float)

    first = x()   # tau = 5 k q = 10; the model stores 2
    for _ in range(2):
        helper.reset_and_clear()
        assert x() == pytest.approx(first, rel=1e-7)
    assert first[-1] == pytest.approx(10 - 9 * np.exp(-0.1), rel=1e-3)
