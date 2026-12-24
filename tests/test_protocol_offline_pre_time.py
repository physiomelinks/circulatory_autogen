"""A protocol run applies ``offline_pre_time`` as calibration does (#1048).

The toy model's x obeys dx/dt = 1 - x/tau with tau = 2 and x(0) = 1, so a warm-up of 1 s ends at
2 - exp(-0.5).
"""
import numpy as np
import pytest

from derivation_toy import BACKENDS, SOLVERS, costs, toy_model, toy_param_id
from libcuflynx.protocol_runners import ProtocolRunner

pytestmark = [pytest.mark.integration, pytest.mark.solver]

COLD, WARM = 1.0, 2 - np.exp(-0.5)


def protocol(experiments=1, **extra):
    return {'pre_times': [0.0] * experiments, 'sim_times': [[1.0]] * experiments,
            'params_to_change': {}, **extra}


@pytest.fixture(params=[*BACKENDS, pytest.param('libopencor', marks=pytest.mark.need_libopencor)])
def backend(request):
    if request.param in ('casadi', 'aadc'):
        pytest.importorskip(request.param)
    return request.param


@pytest.fixture
def runner(backend, tmp_path):
    solver, model_type, solver_info = SOLVERS[backend]
    return ProtocolRunner(toy_model(tmp_path, backend, coupled=True), solver=solver,
                          inp_data_dict={'dt': 0.01, 'solver_info': {'solver': solver, **solver_info}},
                          model_type=model_type)


def x_of(runner, protocol_info, **kwargs):
    """x over each experiment."""
    _, results, _ = runner.run_protocols(protocol_info=protocol_info,
                                         result_variables=[['cell/x']], **kwargs)
    return [np.ravel(np.asarray(r[0], dtype=float)) for r in results]


def test_every_experiment_starts_from_the_warm_up(runner):
    for x in x_of(runner, protocol(experiments=2, offline_pre_time=1.0)):
        assert x[0] == pytest.approx(WARM, rel=1e-3)


def test_a_repeated_run_starts_from_the_same_state(runner):
    info = protocol(offline_pre_time=1.0)
    first, = x_of(runner, info)
    again, = x_of(runner, info)
    np.testing.assert_allclose(again, first, rtol=1e-9)


def test_a_protocol_without_a_warm_up_after_one_with_it_starts_cold(runner):
    assert x_of(runner, protocol(offline_pre_time=1.0))[0][0] == pytest.approx(WARM, rel=1e-3)
    assert x_of(runner, protocol())[0][0] == pytest.approx(COLD, rel=1e-6)


def test_the_executor_called_directly_applies_the_warm_up(runner):
    """CUFLynx binds the protocol itself, then calls the runner's executor."""
    info = protocol(offline_pre_time=1.0)
    runner.sim_helper.set_protocol_info(info)
    runner._applied_protocol_info = info
    ok, results, _, _ = runner._executor.run_protocol(info, result_variables=[['cell/x']])
    assert ok
    assert np.ravel(results[(0, 0)][0])[0] == pytest.approx(WARM, rel=1e-3)


def test_the_cost_of_a_protocol_run_is_the_calibrations(backend, runner, tmp_path):
    engine = toy_param_id(tmp_path / 'calibration', backend, True, ['drv/k'], offline_pre_time=1.0)
    x, = x_of(runner, protocol(offline_pre_time=1.0),
              id_param_names=[['drv/k']], id_param_vals=[1.0])
    assert ((np.mean(x) - 3.0) / 0.5) ** 2 == pytest.approx(costs(engine, [1.0])[0], rel=1e-4)


def test_a_parameter_that_sets_an_initial_state_is_refused_as_in_calibration(runner):
    with pytest.raises(ValueError, match="offline_pre_time can't be used"):
        x_of(runner, protocol(offline_pre_time=1.0),
             id_param_names=[['cell/x_init']], id_param_vals=[3.0])
