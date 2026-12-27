"""A calibrated state starts every experiment at its calibrated value, on every backend (#1154).

The decay model of test_params_to_change_null (dx/dt = u - 2 k x, y = a x) with its state x and
k calibrated. The data are the closed-form means of y, so the cost is 0 only at the x the data
were made with. In ``COMPUTED_START`` x starts at the computed constant x0 = c d (= 2).
"""
import contextlib
import io

import numpy as np
import pytest

from test_params_to_change_null import (CELLML, MODEL_TYPE, SOLVER_INFO, _cost, _engine, _model,
                                        _skip_unless_available)

pytestmark = [pytest.mark.integration]

M = 'http://www.w3.org/1998/Math/MathML'
COMPUTED_START = CELLML.replace(
    '<variable name="x" units="dimensionless" initial_value="2"/>',
    '<variable name="c" units="dimensionless" initial_value="1"/>'
    '<variable name="d" units="dimensionless" initial_value="2"/>'
    '<variable name="x0" units="dimensionless"/>'
    '<variable name="x" units="dimensionless" initial_value="x0"/>').replace(
    f'<math xmlns="{M}">',
    f'<math xmlns="{M}"><apply><eq/><ci>x0</ci><apply><times/><ci>c</ci><ci>d</ci></apply></apply>')
assert COMPUTED_START.count('x0') == 3

SIM_TIMES = [[1.0], [1.5]]  # two experiments: each starts x again
PARAMS = [{'targets': [f'tank/{c}'], 'min': 0.05, 'max': 5, 'name_for_plotting': c,
           'prior': 'uniform'} for c in ('x', 'k')]


def closed_form_means(x0, k, u=1.0, sim_times=SIM_TIMES):
    """``u`` is one value, or one per experiment."""
    us = np.broadcast_to(u, len(sim_times))
    t = {T: np.linspace(0, T, int(round(T / 0.01)) + 1) for (T,) in sim_times}
    return {(e, 0): float((ue / (2 * k) + (x0 - ue / (2 * k)) * np.exp(-2 * k * t[T])).mean())
            for e, ((T,), ue) in enumerate(zip(sim_times, us))}


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_a_calibrated_state_starts_at_its_calibrated_value(backend, tmp_path):
    _skip_unless_available(backend)
    truth = np.array([3.0, 0.7])
    engine = _engine(tmp_path, backend, values=closed_form_means(*truth), ptc={},
                     sim_times=SIM_TIMES, params=PARAMS)
    assert _cost(engine, truth) < 1e-4
    assert _cost(engine, [2.0, 0.7]) > 1  # 2 is x's CellML value
    assert _cost(engine, truth) < 1e-4


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_a_calibrated_computed_start_beside_a_protocol_constant(backend, tmp_path):
    """x starts at x0 = c d; experiment 0 gives u its own value in its first sub-experiment.
    The calibrated x still starts there, in both experiments."""
    _skip_unless_available(backend)
    truth = np.array([3.0, 0.7])
    engine = _engine(tmp_path, backend, ptc={'tank/u': [[4.0], [None]]}, sim_times=SIM_TIMES,
                     values=closed_form_means(*truth, u=[4.0, 1.0]), params=PARAMS,
                     cellml_text=COMPUTED_START)
    assert _cost(engine, truth) < 1e-4
    assert _cost(engine, [2.0, 0.7]) > 1


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_a_state_set_keeps_its_value_when_constants_are_set(backend, tmp_path):
    """As on CVODE_myokit: a state set by set_param_vals starts every later run there when
    another constant is set, also one its start reads (c in x0 = c d), until reset_and_clear."""
    _skip_unless_available(backend)
    from libcuflynx.solver_wrappers import get_simulation_helper
    model_type = MODEL_TYPE[backend]
    with contextlib.redirect_stdout(io.StringIO()):
        helper = get_simulation_helper(
            model_path=_model(str(tmp_path), model_type, COMPUTED_START), model_type=model_type,
            solver=backend, dt=0.01, sim_time=1.0, pre_time=0.0,
            solver_info=dict(SOLVER_INFO[backend], solver=backend))

    def start():
        helper.update_times(0.01, 0.0, 1.0, 0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            assert helper.run() is not False
        return float(np.ravel(helper.get_results(['tank/x'], flatten=True)[0])[0])

    helper.set_param_vals(['tank/x'], [5.0])
    helper.reset_states()
    assert start() == pytest.approx(5.0)
    for name, value in (('tank/u', 1.5), ('tank/c', 3.0)):
        helper.reset_states()
        helper.set_param_vals([name], [value])
        assert start() == pytest.approx(5.0), name
        helper.reset_states()
        assert start() == pytest.approx(5.0), name
    helper.reset_and_clear()
    helper.set_param_vals(['tank/c'], [3.0])
    helper.reset_states()
    assert start() == pytest.approx(6.0)


def test_the_aadc_gradient_refuses_a_calibrated_state(tmp_path):
    """Its gradient would miss the state's start, so it says so rather than give 0."""
    _skip_unless_available('aadc_semi_implicit')
    sim_times = [[1.0]]
    engine = _engine(tmp_path, 'aadc_semi_implicit', do_ad=True, ptc={}, sim_times=sim_times,
                     values=closed_form_means(3.0, 0.7, sim_times=sim_times), params=PARAMS)
    with pytest.raises(ValueError, match="'tank/x' resolves to a state"):
        with contextlib.redirect_stdout(io.StringIO()):
            engine.get_gradient(np.array([2.5, 0.8]))


def test_solve_ivp_keeps_a_state_set_until_reset_and_clear(tmp_path):
    """set_param_vals on a state: every reset_states starts it there, also after an offline
    warm-up, until reset_and_clear returns it to the warm-up's end state."""
    from test_params_to_change_null import _model
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(
        model_path=_model(str(tmp_path), 'python'), model_type='python', solver='solve_ivp',
        dt=0.01, sim_time=1.0, pre_time=0.0, solver_info={'method': 'BDF', 'rtol': 1e-10,
                                                          'atol': 1e-12})

    def start():
        helper.update_times(0.01, 0.0, 1.0, 0.0)
        assert helper.run()
        return float(np.ravel(helper.get_results(['tank/x'], flatten=True)[0])[0])

    helper.run_offline_pre_and_set_default_state(0.7)
    warm = start()  # x(0.7) from x = 2, with u / (2 k) = 1
    assert warm == pytest.approx(1 + np.exp(-0.7), rel=1e-6)
    helper.set_param_vals(['tank/x'], [5.0])
    for _ in range(2):  # two experiments
        helper.reset_states()
        assert start() == pytest.approx(5.0)
    helper.reset_and_clear()
    helper.reset_states()
    assert start() == pytest.approx(warm)


#: a state set in one experiment, and in the other a constant its start x0 = c d reads
SET_THEN_CONSTANT = {'tank/x': [[5.0], [None]], 'tank/c': [[None], [4.0]]}
CONSTANT_THEN_SET = {'tank/c': [[4.0], [None]], 'tank/x': [[None], [5.0]]}


@pytest.mark.parametrize('offline_pre_time', [0, 0.7])
@pytest.mark.parametrize('ptc', [SET_THEN_CONSTANT, CONSTANT_THEN_SET],
                         ids=['set-then-constant', 'constant-then-set'])
def test_a_state_set_under_do_ad_lasts_for_its_own_experiment(tmp_path, ptc, offline_pre_time):
    """casadi do_ad runs the protocol without reset_and_clear between experiments: a state the
    protocol sets reaches no other experiment, and nothing get_gradient set is left for the
    next run. AD cost = run cost, AD gradient = central differences of the run cost."""
    _skip_unless_available('casadi_integrator')
    engine = _engine(tmp_path, 'casadi_integrator', do_ad=True, ptc=ptc, sim_times=SIM_TIMES,
                     values={(0, 0): 1.0, (1, 0): 1.0}, params=PARAMS[1:],
                     cellml_text=COMPUTED_START, offline_pre_time=offline_pre_time)
    k, h = np.array([0.9]), 1e-5
    with contextlib.redirect_stdout(io.StringIO()):
        run = _cost(engine, k)
        assert float(np.ravel(engine.get_cost_ca(k))[0]) == pytest.approx(run, rel=1e-6)
        gradient = float(np.ravel(engine.get_gradient(k))[0])
        assert _cost(engine, k) == pytest.approx(run, rel=1e-9)
    fd = (_cost(engine, k + h) - _cost(engine, k - h)) / (2 * h)
    assert gradient == pytest.approx(fd, rel=1e-4)
