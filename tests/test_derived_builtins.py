"""Built-in operations for obs_data ``derived_series``: ``expression``, ``arrival_slope``,
``gaussian_delay_convolution`` and ``weighted_sum``, alone and chained through the executor as a
compound action potential is built from a simulated cable."""
import textwrap

import numpy as np
import pytest
from scipy.stats import truncnorm

from libcuflynx.errors import CAInputError
from libcuflynx.funcs import operation_funcs_user as U
from libcuflynx.param_id.operation_funcs import get_operation_funcs_dict_for_mode
from libcuflynx.protocol_runners.derived_series import check_derived_series
from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from libcuflynx.solver_wrappers.external_simulation_helper import SimulationHelper
from libcuflynx.utilities.arithmetic import eval_arithmetic

pytestmark = pytest.mark.unit

T = np.arange(0.0, 20.0, 0.01)


def _pulse(t, at, width=0.4):
    return np.exp(-((t - at) / width) ** 2)


# ---------------------------------------------------------------------------
# expression / eval_arithmetic
# ---------------------------------------------------------------------------
def test_arithmetic_on_numbers_and_arrays():
    x = np.array([1.0, 2.0])
    assert eval_arithmetic("-(a + 1) ** 2 / b", {"a": 1.0, "b": 2.0}) == -2.0
    np.testing.assert_allclose(eval_arithmetic("2 * x - 1", {"x": x}), [1.0, 3.0])
    assert U.expression(expr="L * s", L=3.0, s=0.5) == 1.5


def test_a_power_that_is_not_real_is_nan():
    assert np.isnan(eval_arithmetic("a ** 0.5", {"a": -8.0}))
    assert np.isnan(eval_arithmetic("1 + (-8) ** 0.5", {}))
    assert eval_arithmetic("(-2) ** 3", {}) == -8.0


@pytest.mark.parametrize("expr, value", [
    ("1 / z", np.inf), ("-1 / z", -np.inf), ("z / z", np.nan), ("z ** -1", np.inf),
    ("10 ** 400", np.inf), ("1 + 1 / z", np.inf)])
def test_a_zero_division_or_an_overflow_is_numpys_inf_or_nan(expr, value):
    np.testing.assert_equal(eval_arithmetic(expr, {"z": 0.0}), value)


@pytest.mark.parametrize("expr, match", [
    ("L * q", "'q' has no value"),
    ("__import__('os')", "Call is not supported"),
    ("L.real", "Attribute is not supported"),
    ("L *", "not valid arithmetic"),
    ("L\0", "not valid arithmetic"),
    ("'a' + L", "not a number"),
])
def test_arithmetic_refuses_anything_else(expr, match):
    with pytest.raises(CAInputError, match=match):
        U.expression(expr=expr, L=1.0)


# ---------------------------------------------------------------------------
# arrival_slope
# ---------------------------------------------------------------------------
def _cable(slope, n=40, dx=0.025, t0=2.0, rest=-70.0):
    """An action potential travelling along n cells: cell i peaks at t0 + slope * x_i."""
    x = (np.arange(n) + 0.5) * dx
    return rest + 100.0 * np.vstack([_pulse(T, t0 + slope * xi) for xi in x])


def test_arrival_slope_recovers_a_travelling_pulse():
    # 12.34 puts the peaks between samples: the parabola finds them.
    assert U.arrival_slope(_cable(12.34), T, 0.025) == pytest.approx(12.34, rel=1e-4)


def test_arrival_slope_ignores_the_ends_x_min_and_cells_that_did_not_fire():
    V = _cable(10.0)
    V[:4] = 30.0 * _pulse(T, 0.0)    # the first 10% of the cable (edge_frac): never read
    V[-8:] = -70.0                   # the far end never fired
    assert U.arrival_slope(V, T, 0.025) == pytest.approx(10.0, rel=1e-4)
    V[10:16] = 30.0 * _pulse(T, 0.0)    # before x_min
    assert U.arrival_slope(V, T, 0.025, x_min=0.5) == pytest.approx(10.0, rel=1e-4)
    # Past x_min = 0.75 only cells 30 and 31 fired (32 onward are the dead end): too few.
    assert np.isnan(U.arrival_slope(V, T, 0.025, x_min=0.75))
    assert np.isnan(U.arrival_slope(_cable(10.0) - 100.0, T, 0.025))   # none above 0 mV


# ---------------------------------------------------------------------------
# gaussian_delay_convolution
# ---------------------------------------------------------------------------
def _sampled_fibres(x_at, delays, cvs, lags, n=400_000, seed=1):
    """The mean of x(t - s) over fibres whose shift s is the sum of each leg's truncated Gaussian
    (mean lag, sd cv * delay, above lag - delay)."""
    rng = np.random.default_rng(seed)
    s = np.zeros(n)
    for tau, cv, mu in zip(delays, cvs, lags):
        sd = cv * tau
        s += truncnorm.rvs(-tau / sd, np.inf, loc=mu, scale=sd, size=n, random_state=rng)
    return np.array([x_at(ti - s).mean() for ti in T[::50]])


def test_the_convolution_is_the_mean_over_sampled_fibres():
    # The second leg's cv is large enough that the truncation (no negative conduction time) cuts
    # off a visible part of its Gaussian.
    delays, cvs, lags = [3.0, 2.0], [0.2, 0.6], [0.5, 0.0]
    out = U.gaussian_delay_convolution(_pulse(T, 4.0), T, delays, cvs, lags)
    expected = _sampled_fibres(lambda t: _pulse(t, 4.0), delays, cvs, lags)
    np.testing.assert_allclose(out[::50], expected, atol=3e-3)
    # Spreading keeps the area under the pulse (all of it lands inside the grid).
    assert out.sum() == pytest.approx(_pulse(T, 4.0).sum(), rel=1e-5)


def test_a_zero_spread_leg_shifts_by_its_lag_and_a_null_leg_does_nothing():
    x = _pulse(T, 4.0)
    np.testing.assert_allclose(U.gaussian_delay_convolution(x, T, [1.0], [0.0], [1.5]),
                               _pulse(T, 5.5), atol=1e-12)
    assert U.gaussian_delay_convolution(x, T, [1.0], [0.0]) is x
    rows = U.gaussian_delay_convolution(np.vstack([x, 2 * x]), T, [3.0], [0.2])
    np.testing.assert_allclose(rows[1], 2 * rows[0])


def test_a_nan_delay_gives_nan_or_is_left_unspread():
    x = _pulse(T, 4.0)
    spread = U.gaussian_delay_convolution(x, T, [3.0], [0.2])
    assert np.isnan(U.gaussian_delay_convolution(x, T, [3.0, np.nan], [0.2, 0.2])).all()
    np.testing.assert_allclose(
        U.gaussian_delay_convolution(x, T, [3.0, np.nan], [0.2, 0.2], if_nan_delay='unspread'),
        spread)
    # a negative delay is no conduction either
    assert np.isnan(U.gaussian_delay_convolution(x, T, [-3.0], [0.2])).all()
    np.testing.assert_allclose(
        U.gaussian_delay_convolution(x, T, [3.0, -1.0], [0.2, 0.2], if_nan_delay='unspread'),
        spread)
    with pytest.raises(CAInputError, match="if_nan_delay"):
        U.gaussian_delay_convolution(x, T, [3.0], [0.2], if_nan_delay='drop')
    with pytest.raises(CAInputError, match="uniform"):
        U.gaussian_delay_convolution(x, T ** 1.01, [3.0], [0.2])


# ---------------------------------------------------------------------------
# Chained through the executor: a CAP from a simulated cable
# ---------------------------------------------------------------------------
_MODEL = '''
    import numpy as np

    class Cable:
        parameters = {"ax/slope": 12.0, "ax/L": 1.0, "ax/count": 50.0, "ax/gain": 0.02,
                      "ax/frac": 0.25, "ax/thresh": 0.0}
        output_names = ["ax/V__cable_%d" % i for i in range(40)]

        def init_solver(self, config):
            self.vals = dict(self.parameters)
            self.update_times(config['dt'], config['start_time'], config['sim_time'],
                              config['pre_time'])

        def update_times(self, dt, start_time, sim_time, pre_time):
            self.t = start_time + np.arange(int(round(sim_time / dt)) + 1) * dt

        def set_param_vals(self, param_dict):
            self.vals.update(param_dict)

        def run(self):
            return True

        def get_results(self):
            dx = self.vals["ax/L"] / 40
            return {"ax/V__cable_%d" % i:
                    -70.0 + 100.0 * np.exp(-((self.t - 2.0 - self.vals["ax/slope"] * (i + 0.5) * dx)
                                             / 0.4) ** 2)
                    for i in range(40)}

    SIM_HELPER = Cable
'''

_CAP = [
    {"name": "slope", "operation": "arrival_slope", "operands": ["ax/V__cable_*", "time"],
     "operation_kwargs": {"dx": 0.025}},
    {"name": "delay", "operation": "expression", "operands": [],
     "operation_kwargs": {"expr": "L * slope", "L": "ax/L", "slope": "slope"}},
    {"name": "coll", "operation": "expression", "operands": [],
     "operation_kwargs": {"expr": "f / (1 - f) * n", "f": "ax/frac", "n": "ax/count"}},
    {"name": "cap_a", "operation": "gaussian_delay_convolution",
     "operands": ["ax/V__cable_0", "time"],
     "operation_kwargs": {"delays": ["delay"], "cvs": [0.1]}},
    {"name": "cap_b", "operation": "gaussian_delay_convolution",
     "operands": ["ax/V__cable_0", "time"],
     "operation_kwargs": {"delays": ["delay", 1.0], "cvs": [0.1, 0.3]}},
    {"name": "cap", "operation": "weighted_sum", "operands": ["cap_a", "cap_b"],
     "operation_kwargs": {"weights": ["ax/count", "coll"]}},
]


@pytest.fixture
def cable(tmp_path):
    (tmp_path / "model.py").write_text(textwrap.dedent(_MODEL))
    sim = SimulationHelper(str(tmp_path / "model.py"), 0.01, 20.0,
                           {"solver": "external", "method": "external"})
    return ProtocolExecutor(sim, get_operation_funcs_dict_for_mode("numpy"))


def test_a_cap_chain_through_the_executor(cable):
    protocol = {"pre_times": [0.0, 0.0], "sim_times": [[20.0], [20.0]],
                "params_to_change": {"ax/count": [[50.0], [80.0]]},
                "derived_series": [dict(e) for e in _CAP]}
    ok, by_sub, _, _ = cable.run_protocol(
        protocol, id_param_names=["ax/slope"], id_param_vals=[10.0],
        result_variables=[["slope", "delay", "coll", "cap", "ax/V__cable_0", "time"]])
    assert ok
    for exp_idx, count in enumerate((50.0, 80.0)):
        slope, delay, coll, cap, v0, t = by_sub[(exp_idx, 0)][0]
        assert slope == pytest.approx(10.0, rel=1e-4)          # the calibrated value reached it
        assert delay == pytest.approx(1.0 * slope)
        assert coll == pytest.approx(count / 3)
        a = U.gaussian_delay_convolution(v0, t, [delay], [0.1])
        b = U.gaussian_delay_convolution(v0, t, [delay, 1.0], [0.1, 0.3])
        np.testing.assert_allclose(cap, count * a + coll * b)


# ---------------------------------------------------------------------------
# Peak features in a time window, and the missed-spike check
# ---------------------------------------------------------------------------
def _two_peaks():
    """Peaks of 1 at t = 2 and 3 at t = 6 on a base of 0, with a dip to 0.5 at t = 4."""
    t = np.arange(0.0, 10.0001, 0.5)
    x = np.interp(t, [0, 2, 4, 6, 8, 10], [0, 1, 0.5, 3, 0, 0])
    return t, x


def test_peak_features_in_a_window():
    t, x = _two_peaks()
    assert U.max_between(t, x) == 3.0
    assert U.t_at_max_between(t, x) == 6.0
    assert U.prominence_between(t, x) == 3.0                    # down to 0 on both sides
    # Only the first peak: both ends of the window are included.
    assert U.max_between(t, x, t_start=0.0, t_end=4.0) == 1.0
    assert U.t_at_max_between(t, x, t_start=0.0, t_end=4.0) == 2.0
    assert U.prominence_between(t, x, t_start=0.0, t_end=4.0) == 0.5   # above the dip at 4
    # A window where x only rises has its maximum at an end: no peak inside.
    assert U.prominence_between(t, x, t_start=4.0, t_end=5.0) == 0.0
    assert U.max_between(t, x, t_start=4.0, t_end=5.0) == pytest.approx(1.75)
    with pytest.raises(CAInputError, match="No sample"):
        U.max_between(t, x, t_start=20.0, t_end=30.0)


@pytest.mark.parametrize("t_end", [4.35, 4.6, 4.85])
def test_a_time_window_includes_the_samples_at_its_ends(t_end):
    """The sample a user calls 4.35 is at 4.3500000000000005 on a 0.01 grid."""
    t = np.arange(501) * 0.01
    assert U.t_at_max_between(t, t, t_end=t_end) == pytest.approx(t_end)
    assert U.t_at_max_between(t, -t, t_start=t_end) == pytest.approx(t_end)


@pytest.mark.parametrize("name", ["max_between", "t_at_max_between", "prominence_between"])
def test_a_peak_feature_of_a_window_with_a_nan_is_nan(name):
    t = np.arange(2.0, 8.0, 0.01)
    x = np.where(t > 5.0, np.nan, _pulse(t, 4.0))
    func = getattr(U, name)
    assert np.isnan(func(t, np.full_like(t, np.nan), t_start=3.0))
    assert np.isnan(func(t, x, t_start=3.0))
    assert np.isfinite(func(t, x, t_end=4.9))


def test_spike_missing():
    t = np.arange(0.0, 20.0001, 0.1)
    trigger = np.where((t > 2.0) & (t < 3.0), 10.0, -70.0)
    assert U.spike_missing(trigger, t, slope=np.nan, delay=1.0, window=5.0)
    assert not U.spike_missing(trigger, t, slope=0.5, delay=1.0, window=5.0)     # it arrived
    assert not U.spike_missing(trigger, t, slope=np.nan, delay=10.0, window=8.0)  # too late to see
    assert not U.spike_missing(trigger, t, slope=np.nan, threshold=20.0)          # never triggered
    with pytest.raises(CAInputError, match="slope"):
        U.spike_missing(trigger, t)


def test_the_new_operations_are_registered():
    funcs = get_operation_funcs_dict_for_mode("numpy")
    for name in ("max_between", "t_at_max_between", "prominence_between", "spike_missing"):
        assert name in funcs


def test_a_spike_that_never_arrives_rejects_the_run(cable):
    """Sub-experiment 1 raises arrival_slope's threshold above every cell's peak, so the slope is
    NaN while cell 0 still fired: spike_missing is true and that sub-experiment is rejected."""
    derived = [
        {"name": "slope", "operation": "arrival_slope", "operands": ["ax/V__cable_*", "time"],
         "operation_kwargs": {"dx": 0.025, "threshold": "ax/thresh"}},
        {"name": "no_relay", "operation": "spike_missing", "operands": ["ax/V__cable_0", "time"],
         "operation_kwargs": {"slope": "slope", "delay": 1.0, "window": 5.0},
         "reject_if_true": True},
    ]
    protocol = {"pre_times": [0.0, 0.0], "sim_times": [[20.0], [20.0]],
                "params_to_change": {"ax/thresh": [[0.0], [200.0]]}, "derived_series": derived}
    variables = [["slope", "ax/V__cable_0"]]
    ok, _, _, _ = cable.run_protocol(protocol, result_variables=variables)
    assert not ok
    ok, by_sub, _, _ = cable.run_protocol(protocol, result_variables=variables,
                                          continue_on_failure=True)
    assert by_sub[(0, 0)] is not None and by_sub[(1, 0)] is None
    slope, v0 = by_sub[(0, 0)][0]
    assert slope == pytest.approx(12.0, rel=1e-4)
    t = np.arange(len(v0)) * 0.01
    assert U.t_at_max_between(t, v0, t_start=1.0, t_end=4.0) == pytest.approx(2.0 + 12.0 * 0.0125)


def _run_last(cable, entries):
    ok, by_sub, _, _ = cable.run_protocol(
        {"pre_times": [0.0], "sim_times": [[20.0]], "params_to_change": {},
         "derived_series": entries}, result_variables=[[entries[-1]["name"]]])
    assert ok
    return by_sub[(0, 0)][0][0]


@pytest.mark.parametrize("expr, value", [("L/s", 0.5), ("L", 1.0), ("later", 7.0)])
def test_the_expr_of_expression_is_always_text(cable, expr, value):
    """Not the model name ``L/s``, nor the value of an entry called ``L`` or ``later``."""
    entries = [{"name": "L", "operation": "expression", "operands": [],
                "operation_kwargs": {"expr": "99"}},
               {"name": "d", "operation": "expression", "operands": [],
                "operation_kwargs": {"expr": expr, "L": "ax/L", "s": 2.0, "later": 7.0}}]
    check_derived_series(entries + [{"name": "later", "operation": "expression", "operands": [],
                                     "operation_kwargs": {"expr": "1"}}])
    assert _run_last(cable, entries) == value


@pytest.mark.parametrize("entry, match", [
    ({"operation": "mean"}, "'d'.*operation 'mean'.*missing a required argument"),
    ({"operation": "weighted_sum"}, "'d'.*operation 'weighted_sum'.*'weights'"),
    ({"operation": "weighted_sum", "operation_kwargs": {"weights": [1.0]}},
     "'d'.*0 operands but 1 weights"),
    ({"operation": "expression", "operation_kwargs": {"expr": "q + 1"}}, "'d'.*'q' has no value"),
])
def test_an_entry_its_operation_cannot_take_is_named(cable, entry, match):
    with pytest.raises(CAInputError, match=match):
        _run_last(cable, [{"name": "d", "operands": [], **entry}])
