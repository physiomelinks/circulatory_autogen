"""``modify_params_and_run_and_get_results`` with relative factors scales the value as loaded,
on every solver that has it (#1084): repeated calls agree, a value written by set_param_vals is
not what is scaled, and a grouped row scales each of its members."""
import numpy as np
import pytest

from libcuflynx.solver_wrappers import get_simulation_helper
from test_params_to_change_null import _model, _skip_unless_available

pytestmark = [pytest.mark.integration, pytest.mark.solver]

SOLVERS = ['CVODE_myokit', 'CVODE_libopencor', 'CVODES_batched_c']
INFO = {'rtol': 1e-10, 'atol': 1e-12, 'MaximumStep': 0.01}


def mean_y(u, a=1.0, k=0.5, x0=2.0, T=1.0, dt=0.01):
    """Closed-form mean of y = a x over the run, dx/dt = u - 2 k x."""
    kk = 2 * k
    t = np.linspace(0, T, int(round(T / dt)) + 1)
    return a * np.mean(u / kk + (x0 - u / kk) * np.exp(-kk * t))


@pytest.fixture(params=SOLVERS)
def helper(request, tmp_path):
    _skip_unless_available(request.param)
    info = dict(INFO)
    if request.param == 'CVODE_libopencor':
        info['MaximumNumberOfSteps'] = 100000
    return get_simulation_helper(model_path=_model(str(tmp_path), 'cellml'),
                                 solver=request.param, model_type='cellml', dt=0.01,
                                 sim_time=1.0, solver_info=info, pre_time=0.0)


def _run(helper, names, factors):
    return float(np.mean(helper.modify_params_and_run_and_get_results(names, factors,
                                                                      [['tank/y']])))


def test_repeated_calls_scale_the_value_as_loaded(helper):
    for _ in range(3):
        assert _run(helper, ['tank/u'], [0.5]) == pytest.approx(mean_y(0.5), rel=1e-6)
    assert helper.get_default_param_vals(['tank/u']) == [1.0]


def test_a_value_set_since_loading_is_not_what_is_scaled(helper):
    helper.set_param_vals(['tank/u'], [3.0])
    assert _run(helper, ['tank/u'], [0.5]) == pytest.approx(mean_y(0.5), rel=1e-6)


def test_an_integer_factor(helper):
    assert _run(helper, ['tank/u'], [2]) == pytest.approx(mean_y(2.0), rel=1e-6)


def test_a_grouped_row_scales_each_member(helper):
    # u loads as 1 and a as 1: a factor of 0.5 on the row sets both to 0.5.
    assert _run(helper, [['tank/u', 'tank/a']], [0.5]) == pytest.approx(mean_y(0.5, a=0.5),
                                                                       rel=1e-6)


def test_repeated_calls_on_an_initial_state_scale_its_loaded_value(helper):
    # x loads as 2: a factor of 0.5 starts every run from x = 1, the steady state for u = 1.
    for _ in range(3):
        assert _run(helper, ['tank/x'], [0.5]) == pytest.approx(mean_y(1.0, x0=1.0), rel=1e-6)
