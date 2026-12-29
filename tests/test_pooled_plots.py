"""utilities.pooled_plots: which points a pooled figure holds and where they go (Q-0383)."""
import json

import matplotlib
import numpy as np
import pytest

from libcuflynx.utilities.obs_data_helpers import VALID_PLOT_TYPES
from libcuflynx.utilities.pooled_plots import draw_pooled, pooled_groups, pooled_layout

matplotlib.use("Agg")
pytestmark = pytest.mark.unit


def _points(*exp_subs):
    return [{"exp": e, "sub": s, "value": 1.0 + n, "std": 0.1, "model": 1.1 + n}
            for n, (e, s) in enumerate(exp_subs)]


def _no_model(key, exp, sub):
    raise AssertionError(f"the model's value of {key} was read")


def test_the_pooled_types_are_valid_and_the_separate_ones_are_gone():
    assert {"pooled", "pooled_vs_exp_name"} <= set(VALID_PLOT_TYPES)
    assert not any(t.startswith("separate_vs") for t in VALID_PLOT_TYPES)


def test_groups_are_per_label_and_kind_across_experiments():
    groups = pooled_groups(["a", "b", "a", "a"],
                           [["horizontal", "pooled"], ["horizontal"],
                            ["pooled", "pooled_vs_exp_name"], []])
    assert groups == {("a", "pooled"): [0, 2], ("a", "pooled_vs_exp_name"): [2]}


def test_dose_response_a_null_dose_is_the_models_value_marked():
    """Example 1: one dose per experiment; the control leaves it null."""
    ptc = {"drug/dose": [[None], [1.0], [3.0]]}
    layout = pooled_layout("pooled", _points((0, 0), (1, 0), (2, 0)), ptc,
                           lambda key, e, sub: 0.0)
    assert layout["xs"] == [0.0, 1.0, 3.0]
    assert layout["xlabel"] == "drug/dose"
    assert layout["from_model"] == [True, False, False]
    assert layout["series"] is None and layout["ticks"] is None
    assert layout["step"] == 1.0


def test_a_null_differs_between_the_subexperiments_of_one_experiment():
    """A python derivation's output does, when an input of it is set in each."""
    layout = pooled_layout("pooled", _points((0, 0), (0, 1), (1, 0)),
                           {"m/tau": [[None, None], [None]]}, lambda key, e, sub: 10.0 * e + sub)
    assert layout["xs"] == [0.0, 1.0, 10.0]


def test_factorial_the_second_varying_key_is_the_series():
    """Example 2: E_max varies within each experiment, V0 between them."""
    ptc = {"heart/lv/E_max": [[2.5, 3.0, 3.5]] * 2,
           "heart/lv/V0": [[1.0e-5] * 3, [1.3e-5] * 3]}
    points = _points(*[(e, s) for e in range(2) for s in range(3)])
    layout = pooled_layout("pooled", points, ptc, _no_model)
    assert layout["xlabel"] == "heart/lv/E_max"
    assert layout["xs"] == [2.5, 3.0, 3.5] * 2
    assert layout["series"] == ["heart/lv/V0 = 1e-05"] * 3 + ["heart/lv/V0 = 1.3e-05"] * 3
    assert layout["step"] == 0.5


def test_plot_vs_overrides_the_first_varying_key():
    ptc = {"heart/HR": [[60.0, 80.0]] * 2, "systemic/R_scale": [[1.0] * 2, [0.6] * 2]}
    layout = pooled_layout("pooled", _points((0, 0), (0, 1), (1, 0), (1, 1)), ptc, _no_model,
                           plot_vs="systemic/R_scale")
    assert layout["xlabel"] == "systemic/R_scale"
    assert layout["xs"] == [1.0, 1.0, 0.6, 0.6]
    assert layout["series"] == ["heart/HR = 60", "heart/HR = 80"] * 2


def test_a_key_fixed_by_x_makes_no_series_and_a_constant_key_none():
    ptc = {"a/k": [[1.0, 2.0]], "a/twice_k": [[2.0, 4.0]], "a/same": [[5.0, 5.0]]}
    layout = pooled_layout("pooled", _points((0, 0), (0, 1)), ptc, _no_model)
    assert layout["xlabel"] == "a/k" and layout["series"] is None


def test_a_key_that_is_a_trace_at_any_point_is_not_an_x():
    ptc = {"a/input": [["pulse", 1.0]], "a/k": [[1.0, 2.0]]}
    layout = pooled_layout("pooled", _points((0, 0), (0, 1)), ptc, _no_model)
    assert layout["xlabel"] == "a/k"


def test_nothing_varies_falls_back_to_the_experiment_names():
    ptc = {"a/k": [[1.0], [1.0]]}
    layout = pooled_layout("pooled", _points((0, 0), (1, 0)), ptc, _no_model, ["rest", None])
    assert layout["xlabel"] == "experiment"
    assert layout["ticks"] == ([0.0, 1.0], ["rest", "experiment 1"])


def test_an_unreadable_model_value_leaves_the_point_out_with_a_warning():
    ptc = {"drug/dose": [[None], [1.0], [3.0]]}
    with pytest.warns(UserWarning, match="left out"):
        layout = pooled_layout("pooled", _points((0, 0), (1, 0), (2, 0)), ptc,
                               lambda key, e, sub: None)
    assert layout["xs"] == [None, 1.0, 3.0]


def test_vs_exp_name_ticks_one_per_experiment_or_per_subexperiment():
    layout = pooled_layout("pooled_vs_exp_name", _points((1, 0), (0, 0), (0, 1)), {},
                           _no_model, ["rest", "exercise"])
    assert layout["ticks"] == ([0.0, 1.0, 2.0], ["rest / sub 0", "rest / sub 1", "exercise"])
    assert layout["xs"] == [2.0, 0.0, 1.0]


def test_draw_pooled_marks_model_values_and_offsets_data_and_model():
    import matplotlib.pyplot as plt
    points = _points((0, 0), (1, 0))
    layout = pooled_layout("pooled", points, {"d": [[None], [2.0]]}, lambda key, e, sub: 0.0)
    fig, ax = plt.subplots()
    assert draw_pooled(ax, points, layout, "b")
    assert [t.get_text() for t in ax.texts] == ["model value"]
    assert [line.get_xdata()[0] for line in ax.lines if line.get_marker() == "o"] == [
        pytest.approx(0.2), pytest.approx(2.2)]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["data", "model"]
    plt.close(fig)


def test_draw_pooled_with_series_has_a_legend_entry_per_series():
    import matplotlib.pyplot as plt
    ptc = {"x": [[1.0, 2.0], [1.0, 2.0]], "s": [[0.0, 0.0], [1.0, 1.0]]}
    points = _points((0, 0), (0, 1), (1, 0), (1, 1))
    layout = pooled_layout("pooled", points, ptc, _no_model)
    fig, ax = plt.subplots()
    assert draw_pooled(ax, points, layout, "b")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "s = 0", "s = 1", "data", "model"]
    plt.close(fig)


def _six_experiments(pairs):
    """One point per experiment, experiment e at params_to_change (u, v) = pairs[e]."""
    ptc = {"drug/u": [[float(u)] for u, _ in pairs], "load/v": [[float(v)] for _, v in pairs]}
    return _points(*[(e, 0) for e in range(len(pairs))]), ptc


def _drawn(points, layout):
    """(data xs, model xs, legend labels) of the drawn figure."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    assert draw_pooled(ax, points, layout, "b")
    marks = {m: [line.get_xdata()[0] for line in ax.lines if line.get_marker() == m]
             for m in ("s", "o")}
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    plt.close(fig)
    return marks["s"], marks["o"], legend


def _assert_side_by_side(data, model, xs):
    """Every point drawn at its own place, within 0.3 of the step (1 here) of its x."""
    assert len(data) == len(model) == 6 and len(set(data + model)) == 12
    for d, m in zip(sorted(data), sorted(model)):
        assert d < m
    assert all(min(abs(d - x) for x in xs) < 0.3 for d in data + model)


def test_a_two_by_three_design_one_output_per_experiment():
    """Six experiments, (u, v) in [0, 1] x [1, 2, 3]: x is u, v the series, and the three
    series at each u side by side rather than on one vertical line."""
    points, ptc = _six_experiments([(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)])
    layout = pooled_layout("pooled", points, ptc, _no_model)
    assert layout["xlabel"] == "drug/u" and layout["xs"] == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert layout["series"] == ["load/v = 1", "load/v = 2", "load/v = 3"] * 2
    data, model, legend = _drawn(points, layout)
    _assert_side_by_side(data, model, [0.0, 1.0])
    assert legend == ["load/v = 1", "load/v = 2", "load/v = 3", "data", "model"]
    names = pooled_layout("pooled_vs_exp_name", points, ptc, _no_model)
    assert names["xs"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_an_irregular_design_with_a_repeated_experiment():
    """(u, v) = (0, 1), (1, 2), (2, 3), (0, 0), (1, 2), (1, 4): a repeated (1, 2), a v of 0
    after larger ones, and gaps. The repeat is drawn beside its twin, not on top of it, and
    the legend is in order of v."""
    points, ptc = _six_experiments([(0, 1), (1, 2), (2, 3), (0, 0), (1, 2), (1, 4)])
    layout = pooled_layout("pooled", points, ptc, _no_model)
    assert layout["xlabel"] == "drug/u" and layout["xs"] == [0.0, 1.0, 2.0, 0.0, 1.0, 1.0]
    assert layout["series_order"] == [f"load/v = {v}" for v in range(5)]
    data, model, legend = _drawn(points, layout)
    _assert_side_by_side(data, model, [0.0, 1.0, 2.0])
    assert legend == [f"load/v = {v}" for v in range(5)] + ["data", "model"]
    names = pooled_layout("pooled_vs_exp_name", points, ptc, _no_model)
    assert names["xs"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]   # the twins keep a tick each


def test_draw_pooled_draws_a_points_own_bars_in_place_of_its_std():
    import matplotlib.pyplot as plt
    points = [dict(_points((0, 0))[0], bars=(0.5, 2.0)), dict(_points((1, 0))[0], bars=None)]
    layout = pooled_layout("pooled_vs_exp_name", points, None, _no_model, ["a", "b"])
    fig, ax = plt.subplots()
    assert draw_pooled(ax, points, layout, "b")
    (bar,) = [c for c in ax.collections if len(c.get_segments())]
    assert sorted(bar.get_segments()[0][:, 1]) == [pytest.approx(0.5), pytest.approx(3.0)]
    plt.close(fig)


@pytest.mark.parametrize("bars, bar_label, expected", [
    ((0.5, 2.0), "80% interval", "data (80% interval)"),
    ((0.5, 2.0), None, "data"),
    (None, "80% interval", "data"),   # no bar drawn, none named
])
def test_draw_pooled_names_the_bars_it_draws(bars, bar_label, expected):
    import matplotlib.pyplot as plt
    points = [dict(_points((0, 0))[0], bars=bars)]
    layout = pooled_layout("pooled_vs_exp_name", points, None, _no_model, ["a"])
    fig, ax = plt.subplots()
    assert draw_pooled(ax, points, layout, "b", bar_label=bar_label)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [expected, "model"]
    plt.close(fig)


def _workflow_xs(folder, monkeypatch, backend, plot_vs, params_to_change):
    """The xs of the pooled figure a calibration workflow draws of the toy model's best fit,
    one experiment of two sub-experiments, with drv/k calibrated to 1.5."""
    from derivation_toy import toy_param_id

    from libcuflynx.calibration_workflow import figures, standard_figures
    from libcuflynx.utilities import pooled_plots

    engine = toy_param_id(folder, backend, False, ["drv/k"], ((1.0, 1.0),),
                          params_to_change=params_to_change)
    engine.output_dir = str(folder / "python")
    engine.save_all_outputs_per_experiment(np.array([1.5]))
    obs = json.loads((folder / "python" / "obs.json").read_text())
    for item in obs["data_items"]:
        item.update(item_name_for_plotting="x", plot_type="pooled", plot_vs=plot_vs)
    (folder / "obs.json").write_text(json.dumps(obs))
    monkeypatch.setattr(figures, "_step_result", lambda run_dir, step_id: {
        "kind": "calibration", "param_id_output_dir": engine.output_dir,
        "inputs": {"obs_data": {"path": str(folder / "obs.json")}}})
    fit = figures.load_inputs(str(folder), {"f": {"kind": "best_fit", "step": "fit"}})["f"]
    layouts = []
    monkeypatch.setattr(pooled_plots, "pooled_layout",
                        lambda *args, **kwargs: layouts.append(pooled_layout(*args, **kwargs))
                        or layouts[-1])
    standard_figures._pooled(fit["items"], fit, str(folder))
    return layouts[0]["xs"]


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["solve_ivp", "casadi"])
@pytest.mark.parametrize("plot_vs, params_to_change, xs", [
    ("cell/u", {"cell/u": [[5.0, None]]}, [5.0, 1.0]),
    ("cell/u", {"cell/u": [[None, 5.0]]}, [1.0, 5.0]),
    # a python derivation's output, tau = k q
    ("cell/tau", {"cell/tau": [[None, None]], "drv/q": [[2.0, 3.0]]}, [3.0, 4.5]),
], ids=["number_then_null", "null_then_number", "derived_output"])
def test_a_workflows_pooled_figure_puts_a_null_at_its_own_subexperiments_value(
        tmp_path, monkeypatch, backend, plot_vs, params_to_change, xs):
    """A null in a later sub-experiment is at the value simulated there. CasADi's outputs hold
    a constant in the first one only, so there the point is left out with a warning."""
    if backend == "casadi":
        pytest.importorskip("casadi")
    if backend == "casadi" and params_to_change[plot_vs][0][1] is None:
        with pytest.warns(UserWarning, match=r"could not be read, so 1 point\(s\) are left out"):
            found = _workflow_xs(tmp_path, monkeypatch, backend, plot_vs, params_to_change)
        assert found == [pytest.approx(xs[0]), None]
    else:
        found = _workflow_xs(tmp_path, monkeypatch, backend, plot_vs, params_to_change)
        assert found == pytest.approx(xs)


@pytest.mark.unit
def test_a_parameters_value_per_subexperiment_is_read_where_it_is_held():
    """The point at a join is the earlier sub-experiment's; a trace that varies in a later
    sub-experiment (a state) has no one value there."""
    from libcuflynx.calibration_workflow.figures import _value_per_sub
    times = np.linspace(0.0, 3.0, 7)
    held = np.array([2.0, 2.0, 2.0, 4.0, 4.0, 7.0, 7.0])
    assert _value_per_sub(held, times, [1, 1, 1]) == [2.0, 4.0, 7.0]
    assert _value_per_sub(times + 1, times, [1, 1, 1]) == [1.0, None, None]
    assert _value_per_sub(held[:3], times, [1, 1, 1]) == [2.0, None, None]
    assert _value_per_sub(held, None, [3]) == [2.0]
