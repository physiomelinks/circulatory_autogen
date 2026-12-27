"""The best-fit figure draws each sub-experiment's trace over that sub-experiment, at every sample
the solver returns, also when rounding puts the sub-experiment's length a hair under a whole
number of steps (0.29 s at dt 0.01, #982).

Model: the toy of ``derivation_toy`` (``dx/dt`` relaxing to ``u`` with time constant ``k q``),
one experiment of two 0.29 s sub-experiments, dt 0.01.
"""
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from derivation_toy import toy_calibration

from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs
from libcuflynx.utilities.step_count import step_count

SUB_TIME, DT = 0.29, 0.01


def test_step_count_takes_the_step_rounding_hides():
    assert SUB_TIME / DT < 29
    assert step_count(SUB_TIME, DT) == 29


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["solve_ivp", "myokit", "aadc"])
def test_each_trace_spans_its_subexperiment_at_every_sample(tmp_path, monkeypatch, backend):
    if backend == "aadc":
        pytest.importorskip("aadc")
    pid = toy_calibration(tmp_path, backend, False, ["drv/k"], ((SUB_TIME, SUB_TIME),))
    traces = []
    real_plot = matplotlib.axes.Axes.plot

    def recording_plot(self, *args, **kwargs):
        if kwargs.get("label") in ("output", "_nolegend_"):
            traces.append((np.asarray(args[0]), np.asarray(args[1])))
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", recording_plot)
    try:
        pid.set_best_param_vals(np.array([1.5]))
        ParamIDPlotOutputs(pid).plot_outputs()
    finally:
        pid.close_simulation()

    assert len(traces) == 2
    for sub, (times, values) in enumerate(traces):
        assert len(times) == len(values) >= 29
        np.testing.assert_allclose([times[0], times[-1]], [sub * SUB_TIME, (sub + 1) * SUB_TIME],
                                   atol=1e-12)
        np.testing.assert_allclose(np.diff(times), np.diff(times)[0], rtol=1e-9)
    if backend == "solve_ivp":   # it counts with step_count: a sample every dt
        np.testing.assert_allclose(np.diff(traces[0][0]), DT, rtol=1e-9)
