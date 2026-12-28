"""
CVODE_myokit on a state whose initial value depends on constants through computed variables:
``x(0) = x_init``, ``x_init = a * b_init``, ``b_init = 10^log10_b`` and ``dx/dt = -k x``
(``test_inputs/resources/initial_value_chain.cellml``), so ``x = a 10^log10_b exp(-k t)``.
"""
import os

import numpy as np
import pytest

from libcuflynx.solver_wrappers import get_simulation_helper

K = 0.5


@pytest.fixture
def helper(resources_dir):
    return get_simulation_helper(
        model_path=os.path.join(resources_dir, 'initial_value_chain.cellml'),
        solver='CVODE_myokit', model_type='cellml_only', dt=0.1, sim_time=1.0,
        solver_info={'solver': 'CVODE_myokit', 'rtol': 1e-9, 'atol': 1e-12})


def _x(helper):
    t = np.asarray(helper.get_time()).ravel()
    return t, np.asarray(helper.get_results([['main/x']], flatten=True)).ravel()


@pytest.mark.unit
def test_a_constant_moves_a_state_initialised_through_computed_variables(helper):
    helper.reset_and_clear()
    helper.set_param_vals(['main/a', 'main/log10_b'], [2.0, 1.0])
    assert helper.run()
    t, x = _x(helper)
    np.testing.assert_allclose(x, 20.0 * np.exp(-K * t), rtol=1e-6)


@pytest.mark.unit
def test_fsa_with_only_initial_value_constants_leaves_them_to_finite_differences(helper):
    """Constants that reach the dynamics only through an initial value cannot be CVODES
    independents; with none left, the run still gives the trace and no sensitivities."""
    helper.enable_fsa(['main/x'], ['main/a', 'main/log10_b'])
    assert helper.get_fsa_ineligible_params() == ['main/a', 'main/log10_b']
    helper.reset_and_clear()
    helper.set_param_vals(['main/a', 'main/log10_b'], [2.0, 1.0])
    assert helper.run()
    t, x = _x(helper)
    np.testing.assert_allclose(x, 20.0 * np.exp(-K * t), rtol=1e-6)
    assert helper.get_sensitivities(['main/x'], ['main/a', 'main/log10_b']) == {'main/x': {}}


@pytest.mark.unit
def test_a_segment_shorter_than_dt_is_integrated(resources_dir):
    """#1128: segments of 1.0, 0.1 and 0.3 s at dt 0.25. The 0.1 s one logs only its start, and
    the next segment started from that start instead of its end (x 5 % high). Every segment now
    follows x0 exp(-k t), and the FSA sensitivity carried across it gives dx/dk = -t x."""
    helper = get_simulation_helper(
        model_path=os.path.join(resources_dir, 'initial_value_chain.cellml'),
        solver='CVODE_myokit', model_type='cellml_only', dt=0.25, sim_time=1.0,
        solver_info={'solver': 'CVODE_myokit', 'rtol': 1e-9, 'atol': 1e-12})
    helper.enable_fsa(['main/x'], ['main/k'])
    helper.reset_states()
    x0 = None
    for start, sim_time in [(0.0, 1.0), (1.0, 0.1), (1.1, 0.3)]:
        helper.update_times(0.25, start, sim_time, 0.0)
        assert helper.run()
        t, x = _x(helper)
        x0 = x[0] if x0 is None else x0
        np.testing.assert_allclose(x, x0 * np.exp(-K * t), rtol=1e-6)
    np.testing.assert_allclose(t, [1.1, 1.4])
    dx_dk = np.asarray(helper.get_sensitivities(['main/x'], ['main/k'])['main/x']['main/k'])
    np.testing.assert_allclose(dx_dk.ravel(), -t * x, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize('start', [2.3e4 + 0.4321, 3.7e5 + 0.5678, 6.1e7 + 0.9012])
def test_a_segment_at_a_large_protocol_time_logs_its_end(helper, start):
    """#1133: at protocol times of 1e4 s and more, shifting the cumulative output times onto
    Myokit's clock rounded the last one past the end of the integration, so a segment returned
    one output too few and the next one started a dt early. Each of these segments of 5 to 40 dt
    now logs all its outputs, and the next starts at the end of the one before."""
    dt = 0.001
    helper.update_times(dt, 0.0, dt, 0.0)
    rng = np.random.default_rng(1)
    for _ in range(20):
        helper.reset_states()
        a, b = int(rng.integers(5, 40)) * dt, int(rng.integers(5, 40)) * dt
        helper.update_times(dt, start, a, 0.0)
        assert helper.run()
        t, x = _x(helper)
        assert len(x) == len(helper.tSim) == int(a / dt) + 1
        helper.update_times(dt, start + a, b, 0.0)
        assert helper.run()
        np.testing.assert_allclose(_x(helper)[1][0], x[0] * np.exp(-K * a), rtol=1e-6)


@pytest.mark.unit
def test_a_refused_trace_of_a_start_constant_leaves_later_protocols_running(helper):
    """Myokit refuses to trace ``a``, which only sets x's start; the bindings it was given
    are undone, so a later trace of ``k`` runs on the same helper (#1188)."""
    import myokit
    with pytest.raises(Exception, match='not constant'):
        helper._bind_trace_inputs(['main.a'])
    assert helper.trace_labels == {} and helper.qname_to_var['main.a'].binding() is None
    helper._bind_trace_inputs(['main.k'])
    helper._set_trace_protocol('main.k', myokit.TimeSeriesProtocol([0.0, 2.0], [K, K]))
    helper.reset_and_clear()
    assert helper.run()
    t, x = _x(helper)
    np.testing.assert_allclose(x, np.exp(-K * t), rtol=1e-6)
