"""The ``*_in_range`` window [start_frac, end_frac] includes both end samples (Q-0319)."""
import numpy as np
import pytest

from libcuflynx.funcs import operation_funcs_user as ops
from libcuflynx.param_id.math_backend import bind_backend, make_math_backend

pytestmark = pytest.mark.unit

# 11 samples: [0.0, 0.5] is indices 0..5, [0.5, 1.0] is indices 5..10.
X = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 50.0, 6.0, 7.0, 8.0, 9.0, -20.0])


def test_window_includes_its_last_sample():
    assert ops.max_in_range(X, 0.0, 0.5) == 50.0
    assert ops.min_in_range(X, 0.0, 1.0) == -20.0
    assert ops.mean_in_range(X, 0.0, 0.5) == pytest.approx(np.mean(X[:6]))
    assert ops.max_minus_min_in_range(X, 0.0, 0.5) == 50.0
    assert ops.max_minus_mean_in_range(X, 0.0, 0.5) == pytest.approx(50.0 - np.mean(X[:6]))
    assert ops.mean_in_range_minus_initial(X, 0.9, 1.0) == pytest.approx(np.mean(X[9:]))


def test_a_one_sample_window_is_that_sample():
    assert ops.mean_in_range(X, 0.5, 0.5) == 50.0


def test_steady_state_ops_are_the_second_half_window():
    assert ops.steady_state_min(X) == ops.min_in_range(X, 0.5, 1.0) == -20.0
    assert ops.steady_state_avg(X) == pytest.approx(np.mean(X[5:]))


def test_casadi_window_matches_numpy():
    ca = pytest.importorskip("casadi")
    sym = ca.SX.sym("x", len(X))
    fn = bind_backend(ops.mean_in_range, make_math_backend("casadi"))
    value = ca.Function("f", [sym], [fn(sym, 0.0, 0.5)])(X)
    assert float(value) == pytest.approx(ops.mean_in_range(X, 0.0, 0.5))


def test_windowed_spike_rate_uses_the_window_length():
    t = np.linspace(0.0, 1.0, 11)
    V = np.zeros(11)
    V[[2, 4]] = 10.0
    assert ops.calc_spike_count_windowed(t, V, start_frac=0.0, end_frac=0.5) == 2.0
    assert ops.calc_spike_frequency_windowed(t, V, start_frac=0.0, end_frac=0.5) == pytest.approx(2 / 0.5)


def test_spike_count_min_gap_counts_a_shoulder_once():
    # 0.1 ms samples: a spike at 10 ms with a second peak 0.5 ms later, and a spike at 30 ms.
    t = np.arange(500) * 1e-4
    V = np.full(500, -60.0)
    V[[100, 105, 300]] = [30.0, 20.0, 30.0]
    assert ops.calc_spike_count_windowed(t, V) == 3.0
    assert ops.calc_spike_count_windowed(t, V, min_gap_s=0.002) == 2.0
    # The gap applies within the window, and one below the sample step changes nothing.
    assert ops.calc_spike_count_windowed(t, V, end_frac=0.5, min_gap_s=0.002) == 1.0
    assert ops.calc_spike_count_windowed(t, V, min_gap_s=1e-6) == 3.0
