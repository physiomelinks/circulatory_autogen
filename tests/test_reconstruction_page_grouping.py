"""One reconstruction page per trace, not per feature (issue #515).

Before #466 a data_item's ``variable`` was both its identity and the name of the model
variable it reduced, so ``max`` and ``min`` of the same pressure shared a ``variable`` and
were grouped onto one page. #466 split those jobs and made ``data_item_name`` unique by
construction -- and the page grouping still keyed on it, so every feature got a page of its
own and the merged figures disappeared.

The key is ``trace_name_for_plotting``: the series a feature is measured on, allowed to
repeat, and already what the y-axis is labelled with. Subexperiment is deliberately not part
of it, so a trace measured on several subexperiments is drawn as one figure with a segment
each.

No model and no MPI: the plotting method is driven directly with a synthetic obs_info.
"""
import os

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from libcuflynx.param_id.paramID import ParamID
from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs


N_STEPS = 4
DT = 0.25
SUB_SIM_TIME = 1.0


class _Client:
    def __init__(self, plot_dir, obs_info, protocol_info):
        self.obs_info = obs_info
        self.protocol_info = protocol_info
        self.plot_dir = str(plot_dir)
        self.output_dir = str(plot_dir)
        self.file_name_prefix = "model"
        self.param_id_obs_file_prefix = "obs"
        self.dt = DT
        self.param_id = self  # the plots align series through client.param_id

    def _align_series_to_ground_truth(self, series, series_idx):
        return ParamID._align_series_to_ground_truth(self, series, series_idx)


def _obs_info(items, data_references=None):
    """``items`` are ``(data_item_name, trace_name_for_plotting, subexperiment_idx)``."""
    num_obs = len(items)
    return {
        "data_references": list(data_references or [None] * num_obs),
        "num_obs": num_obs,
        "data_item_names": [name for name, _, _ in items],
        "trace_names_for_plotting": [trace for _, trace, _ in items],
        "item_names_for_plotting": [f"{name} (max)" for name, _, _ in items],
        "experiment_idxs": [0] * num_obs,
        "subexperiment_idxs": [sub for _, _, sub in items],
        "data_types": ["constant"] * num_obs,
        "operations": ["max"] * num_obs,
        "operation_kwargs": [{} for _ in range(num_obs)],
        "units": ["J_per_m3"] * num_obs,
        "plot_type": ["horizontal"] * num_obs,
        "plot_colors": ["tab:blue"] * num_obs,
        "ground_truth_const": np.ones(num_obs),
        "std_const_vec": np.ones(num_obs),
        "weight_const_vec": np.ones(num_obs),
        "ground_truth_prob_dist_params": [None] * num_obs,
        "ground_truth_series": [],
        "obs_dt": [],
        "freqs": [None] * num_obs,
    }


def _protocol_info(num_sub):
    return {
        "num_experiments": 1,
        "num_sub_per_exp": [num_sub],
        "sim_times": [[SUB_SIM_TIME] * num_sub],
        "pre_times": [0.0],
        "experiment_colors": ["tab:green"],
    }


def _run(tmp_path, items, num_sub, monkeypatch, data_references=None, obs_info=None):
    """Drive ``plot_reconstruction_pages`` and capture each page's axes before it closes."""
    obs_info = obs_info or _obs_info(items, data_references)
    protocol_info = _protocol_info(num_sub)

    plotter = ParamIDPlotOutputs.__new__(ParamIDPlotOutputs)
    plotter.client = _Client(tmp_path, obs_info, protocol_info)

    pages = []

    def _capture(plot_dir, prefix, obs_stub, plot_idx, fig, axs, fig_phase, axs_phase, phase):
        pages.append(
            {
                "xlim": axs.get_xlim(),
                "labels": [line.get_label() for line in axs.get_lines()],
                "ylabel": axs.get_ylabel(),
                "n_lines": len(axs.get_lines()),
                "source_line": axs.get_title(loc="left"),
            }
        )

    monkeypatch.setattr(
        ParamIDPlotOutputs, "_save_reconstruction_figure_bundle", staticmethod(_capture)
    )

    num_obs = obs_info["num_obs"]
    # One time grid per subexperiment, laid end to end along the experiment's timeline --
    # the same absolute axis _compute_subexperiment_time_axes builds.
    tSim_per_sub_count = [
        np.linspace(sub * SUB_SIM_TIME, (sub + 1) * SUB_SIM_TIME, N_STEPS + 1)
        for sub in range(num_sub)
    ]
    # A reconstruction per item, per subexperiment: series_per_sub[II] is item II's trace.
    list_of_all_series = [
        np.ones((num_obs, N_STEPS + 1)) * (sub + 1) for sub in range(num_sub)
    ]
    list_of_obs_dicts = [
        {
            "const": np.ones(num_obs),
            "series": np.ones((num_obs, N_STEPS + 1)),
            "amp": [],
            "phase": [],
        }
        for _ in range(num_sub)
    ]

    percent, std, phase_err = plotter.plot_reconstruction_pages(
        False,
        list_of_obs_dicts,
        list_of_all_series,
        tSim_per_sub_count,
        [SUB_SIM_TIME * num_sub],
        [N_STEPS] * num_sub,
    )
    return pages, percent, std


def test_two_features_of_one_trace_share_a_page(tmp_path, monkeypatch):
    """The regression in the issue: max and min of one pressure are one figure, not two."""
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max", "u_ar", 0), ("u_ar_min", "u_ar", 0)],
        num_sub=1,
        monkeypatch=monkeypatch,
    )
    assert len(pages) == 1


def test_distinct_traces_stay_on_separate_pages(tmp_path, monkeypatch):
    """Grouping merges a trace's features; it does not merge two different traces."""
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max", "u_ar", 0), ("u_ar_min", "u_ar", 0), ("q_lv_mean", "q_lv", 0)],
        num_sub=1,
        monkeypatch=monkeypatch,
    )
    assert len(pages) == 2
    assert sorted(page["ylabel"] for page in pages) == [
        "$q_lv$ $[kPa]$",
        "$u_ar$ $[kPa]$",
    ]


def test_a_trace_measured_on_two_subexperiments_is_one_page(tmp_path, monkeypatch):
    """The issue's "even across different subexperiments"."""
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max_sub0", "u_ar", 0), ("u_ar_max_sub1", "u_ar", 1)],
        num_sub=2,
        monkeypatch=monkeypatch,
    )
    assert len(pages) == 1


def test_both_subexperiment_segments_are_drawn(tmp_path, monkeypatch):
    """Merging the pages is only half of it -- the combined trace has to be drawn.

    A single "already plotted" flag per page would draw the first segment and silently
    drop the second, which looks like a correct plot of the wrong window.
    """
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max_sub0", "u_ar", 0), ("u_ar_max_sub1", "u_ar", 1)],
        num_sub=2,
        monkeypatch=monkeypatch,
    )
    outputs = [lab for lab in pages[0]["labels"] if lab == "output"]
    segments = [lab for lab in pages[0]["labels"] if lab in ("output", "_nolegend_")]
    assert len(segments) == 2, "expected one trace segment per subexperiment"
    assert len(outputs) == 1, "the trace should take one legend entry, not one per segment"


def test_the_x_axis_spans_every_subexperiment_the_trace_was_measured_on(
    tmp_path, monkeypatch
):
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max_sub0", "u_ar", 0), ("u_ar_max_sub1", "u_ar", 1)],
        num_sub=2,
        monkeypatch=monkeypatch,
    )
    lo, hi = pages[0]["xlim"]
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(2 * SUB_SIM_TIME)


def test_a_subexperiment_nothing_was_measured_on_is_still_left_out(
    tmp_path, monkeypatch
):
    """The #474 behaviour this must not undo: a settle window the ground truth says
    nothing about does not stretch the axis."""
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max_sub1", "u_ar", 1)],
        num_sub=2,
        monkeypatch=monkeypatch,
    )
    lo, hi = pages[0]["xlim"]
    assert lo == pytest.approx(SUB_SIM_TIME)
    assert hi == pytest.approx(2 * SUB_SIM_TIME)


def test_an_item_with_no_trace_name_falls_back_to_its_own_name(tmp_path, monkeypatch):
    """An item built from other items has no operand, so its trace name defaults to its
    own name -- it gets a page of its own rather than joining an unrelated group.

    The parser fills this in (``default_trace_names_for_plotting``), so an empty one only
    reaches here from a hand-assembled obs_info. It still must not collapse every such item
    onto one nameless page, nor label that page '$$'.
    """
    pages, _, _ = _run(
        tmp_path,
        [("u_ar_max", "u_ar", 0), ("difference", "", 0)],
        num_sub=1,
        monkeypatch=monkeypatch,
    )
    assert len(pages) == 2
    assert sorted(page["ylabel"] for page in pages) == [
        "$difference$ $[kPa]$",
        "$u_ar$ $[kPa]$",
    ]


def test_the_error_vectors_stay_one_entry_per_item(tmp_path, monkeypatch):
    """Pages are grouped; the error vectors are not. Entry i still belongs to
    data_items[i], which every consumer of these artefacts depends on (#341)."""
    items = [("u_ar_max", "u_ar", 0), ("u_ar_min", "u_ar", 0), ("q_lv_mean", "q_lv", 0)]
    pages, percent, std = _run(tmp_path, items, num_sub=1, monkeypatch=monkeypatch)
    assert len(pages) == 2
    assert percent.shape == (len(items),)
    assert std.shape == (len(items),)


def test_a_series_std_error_is_its_mean_misfit_in_stds(tmp_path, monkeypatch):
    """A series item's "error in stds" is mean(|obs - fit| / std): here |3 - 1| / 2 = 1,
    where dividing only the fit by the std would give |3 - 1/2| = 2.5."""
    items = [("p_trace", "p", 0)]
    n = N_STEPS + 1
    info = _obs_info(items)
    info.update(data_types=["series"], operations=[None], plot_type=["series"],
                item_names_for_plotting=["p_trace"], ground_truth_const=np.array([]),
                std_const_vec=np.array([]), weight_const_vec=np.array([]),
                ground_truth_series=[np.full(n, 3.0)], std_series_vec=[np.full(n, 2.0)],
                weight_series_vec=np.ones(1), obs_dt=[DT])
    _, percent, std = _run(tmp_path, items, 1, monkeypatch, obs_info=info)
    assert std[0] == pytest.approx(1.0)
    assert percent[0] == pytest.approx(100 * 2.0 / 3.0)


def _pooled_case(tmp_path):
    """p_max on the trace, and a period measured on subexperiments 0 and 1 drawn pooled:
    data 1.0 and 2.0 (std 0.1, 0.2), best fit 1.5 and 2.5."""
    items = [("p_max", "p", 0), ("T_0", "p", 0), ("T_1", "p", 1)]
    info = _obs_info(items)
    info.update(plot_type=[["horizontal"], ["pooled"], ["pooled"]],
                item_names_for_plotting=["p (max)", "period", "period"],
                units=["J_per_m3", "second", "second"],
                ground_truth_const=np.array([1.0, 1.0, 2.0]),
                std_const_vec=np.array([1.0, 0.1, 0.2]))
    obs_dicts = [{"const": np.array([1.0, 1.5, 2.5]), "series": None, "amp": [], "phase": []}
                 for _ in range(2)]
    plotter = ParamIDPlotOutputs.__new__(ParamIDPlotOutputs)
    plotter.client = _Client(tmp_path, info, _protocol_info(2))
    return items, info, plotter, obs_dicts


def _pooled_axes(plotter, obs_dicts, monkeypatch):
    """The paths plot_pooled_pages saves and the axes of each figure."""
    import matplotlib.figure
    axes = []
    save = matplotlib.figure.Figure.savefig

    def _capture(fig, *args, **kwargs):
        if not axes or axes[-1] is not fig.axes[0]:
            axes.append(fig.axes[0])
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)
    return plotter.plot_pooled_pages(obs_dicts), axes


def test_pooled_items_are_off_the_trace_page_but_scored(tmp_path, monkeypatch):
    """Their units are not the trace's, so no line is drawn on it; they still have errors."""
    items, info, _, _ = _pooled_case(tmp_path)
    pages, _, std = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    (page,) = pages
    assert [label for label in page["labels"] if not label.startswith("_")].count("max output") == 1
    assert page["labels"].count("max gt") == 1
    # _run's best fit is 1.0 for every item
    np.testing.assert_allclose(std, [0.0, 0.0, (1.0 - 2.0) / 0.2])


def test_a_plot_type_list_draws_each_type(tmp_path, monkeypatch):
    """[pooled, horizontal]: on the trace page as well as on the pooled figure."""
    items, info, plotter, obs_dicts = _pooled_case(tmp_path)
    info["plot_type"] = [["horizontal"]] + [["pooled", "horizontal"]] * 2
    pages, _, _ = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    (page,) = pages
    assert page["labels"].count("max gt") == 3
    paths = plotter.plot_pooled_pages(obs_dicts)
    assert [os.path.basename(path) for path in paths] == ["pooled_model_obs_0.png"]


def test_pooled_items_with_no_varying_input_are_drawn_against_the_experiment(
        tmp_path, monkeypatch):
    """No params_to_change: one tick per subexperiment of the experiment, the data with its
    std bar a tenth of a step left and the best fit a tenth right."""
    _, _, plotter, obs_dicts = _pooled_case(tmp_path)
    paths, axes = _pooled_axes(plotter, obs_dicts, monkeypatch)
    assert [os.path.basename(path) for path in paths] == ["pooled_model_obs_0.png"]
    assert os.path.isfile(paths[0])
    ax = axes[-1]
    data = ax.containers
    np.testing.assert_allclose([c.lines[0].get_xdata()[0] for c in data], [-0.1, 0.9])
    np.testing.assert_allclose([c.lines[0].get_ydata()[0] for c in data], [1.0, 2.0])
    np.testing.assert_allclose([c.lines[2][0].get_segments()[0][:, 1] for c in data],
                               [[0.9, 1.1], [1.8, 2.2]])
    model = [line for line in ax.get_lines() if line.get_marker() == "o"]
    np.testing.assert_allclose([m.get_xdata()[0] for m in model], [0.1, 1.1])
    np.testing.assert_allclose([m.get_ydata()[0] for m in model], [1.5, 2.5])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("experiment", "period [second]")
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "experiment 0 / sub 0", "experiment 0 / sub 1"]


def test_a_page_of_only_pooled_items_is_not_saved(tmp_path, monkeypatch):
    """A period whose first operand is time groups on a page of its own; with every item on
    it drawn pooled, that page would only repeat another trace. Its items are still scored."""
    items, info, _, _ = _pooled_case(tmp_path)
    items = [items[0], ("T_0", "time", 0), ("T_1", "time", 1)]
    info["trace_names_for_plotting"] = ["p", "time", "time"]
    pages, _, std = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    assert len(pages) == 1 and "time" not in pages[0]["ylabel"]
    np.testing.assert_allclose(std, [0.0, 0.0, (1.0 - 2.0) / 0.2])


class _ParamID:
    """A calibration of cell/g_K (best fit 7) on a model whose cell/g_Na is 20."""
    param_id_info = {"param_names": [["cell/g_K", "cell/g_K_copy"]]}
    best_param_vals = np.array([7.0])

    class sim_helper:
        @staticmethod
        def get_default_param_vals(names):
            return [{"cell/g_Na": 20.0}[name] for name in names]


def test_pooled_items_are_drawn_against_the_input_that_varies(tmp_path, monkeypatch):
    """The x of each point is the value params_to_change sets in its subexperiment (a trace
    key is no x); a null one is the model's value, marked; offset a tenth of the spacing."""
    _, info, plotter, obs_dicts = _pooled_case(tmp_path)
    plotter.client.param_id = _ParamID()
    plotter.client.protocol_info["params_to_change"] = {
        "cell/I_fixed": [["trace_a", "trace_b"]],
        "cell/g_Na": [[None, 30.0]]}
    _, axes = _pooled_axes(plotter, obs_dicts, monkeypatch)
    ax = axes[-1]
    np.testing.assert_allclose([c.lines[0].get_xdata()[0] for c in ax.containers], [19.0, 29.0])
    model = [line for line in ax.get_lines() if line.get_marker() == "o"]
    np.testing.assert_allclose([m.get_xdata()[0] for m in model], [21.0, 31.0])
    assert ax.get_xlabel() == "cell/g_Na"
    assert list(ax.get_xticks()) == [20.0, 30.0]
    assert [t.get_text() for t in ax.texts] == ["model value"]


def test_a_calibrated_x_is_its_best_fit_value(tmp_path, monkeypatch):
    _, info, plotter, obs_dicts = _pooled_case(tmp_path)
    plotter.client.param_id = _ParamID()
    plotter.client.protocol_info["params_to_change"] = {"cell/g_K": [[None, 9.0]]}
    _, axes = _pooled_axes(plotter, obs_dicts, monkeypatch)
    assert list(axes[-1].get_xticks()) == [7.0, 9.0]


def test_pooled_items_of_several_experiments_share_one_figure(tmp_path, monkeypatch):
    """The label pools across experiments; plot_vs picks x over the first varying key."""
    _, info, plotter, _ = _pooled_case(tmp_path)
    info["experiment_idxs"] = [0, 0, 1]
    info["subexperiment_idxs"] = [0, 0, 0]
    info["plot_vs"] = [None, None, "b/y"]
    plotter.client.protocol_info.update(
        num_experiments=2, num_sub_per_exp=[1, 1], experiment_labels=["rest", "exercise"],
        params_to_change={"a/x": [[1.0], [2.0]], "b/y": [[5.0], [3.0]]})
    obs_dicts = [{"const": np.array([1.0, 1.5, 9.9])}, {"const": np.array([1.0, 9.9, 2.5])}]
    paths, axes = _pooled_axes(plotter, obs_dicts, monkeypatch)
    assert len(paths) == 1
    ax = axes[-1]
    assert ax.get_xlabel() == "b/y"
    model = [line for line in ax.get_lines() if line.get_marker() == "o"]
    np.testing.assert_allclose([(m.get_xdata()[0], m.get_ydata()[0]) for m in model],
                               [(5.2, 1.5), (3.2, 2.5)])
