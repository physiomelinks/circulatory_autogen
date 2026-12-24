'''A simulation helper, or a calibration engine, gives the same answer each time it is run.'''

import numpy as np
import pytest

from derivation_toy import BACKENDS, costs, toy_model, toy_param_id

from libcuflynx.solver_wrappers import get_simulation_helper


def _skip_without(backend):
    if backend == 'aadc':
        pytest.importorskip('aadc')


@pytest.mark.integration
@pytest.mark.parametrize('pre_time', [0.0, 0.5])
@pytest.mark.parametrize('backend', list(BACKENDS))
def test_a_run_after_reset_and_clear_and_update_times_starts_at_the_initial_state(
        tmp_path, backend, pre_time):
    _skip_without(backend)
    solver, model_type, solver_info = BACKENDS[backend]
    helper = get_simulation_helper(
        model_path=toy_model(tmp_path, backend, coupled=True), model_type=model_type,
        solver=solver, dt=0.01, sim_time=1.0, pre_time=pre_time,
        solver_info={'solver': solver, **solver_info})

    def run(u):
        helper.reset_and_clear()
        helper.update_times(0.01, 0.0, 1.0, pre_time)
        helper.set_param_vals(['cell/u'], [u])
        assert helper.run()
        return np.array(helper.get_results(['cell/x'], flatten=True)[0])

    # x' = u - x/tau, x(0) = 1, tau = 2
    t = pre_time + np.linspace(0, 1, 101)
    for u in (1.0, 1.0, 3.0, 1.0):
        np.testing.assert_allclose(run(u), 2 * u + (1 - 2 * u) * np.exp(-t / 2), rtol=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize('sim_times', [((1.0,),), ((0.5, 0.5), (1.0,))],
                         ids=['one run', 'sub-experiments'])
@pytest.mark.parametrize('backend', list(BACKENDS))
def test_a_repeated_cost_is_the_same(tmp_path, backend, sim_times):
    _skip_without(backend)
    engine = toy_param_id(tmp_path, backend, True, ['cell/u'], sim_times=sim_times)
    first, again, _, last = costs(engine, [1.0], [1.0], [3.0], [1.0])
    assert again == pytest.approx(first, rel=1e-9) and last == pytest.approx(first, rel=1e-9)
