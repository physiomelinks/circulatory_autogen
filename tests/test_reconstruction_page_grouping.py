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


def _separate_vs_subexp_case(tmp_path):
    """p_max on the trace, and a period measured on subexperiments 0 and 1 drawn
    separate_vs_subexp: data 1.0 and 2.0 (std 0.1, 0.2), best fit 1.5 and 2.5."""
    items = [("p_max", "p", 0), ("T_0", "p", 0), ("T_1", "p", 1)]
    info = _obs_info(items)
    info.update(plot_type=["horizontal", "separate_vs_subexp", "separate_vs_subexp"],
                item_names_for_plotting=["p (max)", "period", "period"],
                units=["J_per_m3", "second", "second"],
                ground_truth_const=np.array([1.0, 1.0, 2.0]),
                std_const_vec=np.array([1.0, 0.1, 0.2]))
    obs_dicts = [{"const": np.array([1.0, 1.5, 2.5]), "series": None, "amp": [], "phase": []}
                 for _ in range(2)]
    plotter = ParamIDPlotOutputs.__new__(ParamIDPlotOutputs)
    plotter.client = _Client(tmp_path, info, _protocol_info(2))
    return items, info, plotter, obs_dicts


def test_separate_vs_subexp_items_are_off_the_trace_page_but_scored(tmp_path, monkeypatch):
    """Their units are not the trace's, so no line is drawn on it; they still have errors."""
    items, info, _, _ = _separate_vs_subexp_case(tmp_path)
    pages, _, std = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    (page,) = pages
    assert [label for label in page["labels"] if not label.startswith("_")].count("max output") == 1
    assert page["labels"].count("max gt") == 1
    # _run's best fit is 1.0 for every item
    np.testing.assert_allclose(std, [0.0, 0.0, (1.0 - 2.0) / 0.2])


def test_a_plot_type_list_draws_each_type(tmp_path, monkeypatch):
    """[separate_vs_subexp, horizontal]: on the trace page as well as on a page of its own."""
    items, info, plotter, obs_dicts = _separate_vs_subexp_case(tmp_path)
    info["plot_type"] = [["horizontal"]] + [["separate_vs_subexp", "horizontal"]] * 2
    pages, _, _ = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    (page,) = pages
    assert page["labels"].count("max gt") == 3
    paths = plotter.plot_subexp_feature_pages(obs_dicts)
    assert [os.path.basename(path) for path in paths] == ["subexp_features_model_obs_0.png"]


def test_separate_vs_subexp_items_get_a_page_against_the_subexperiment(tmp_path, monkeypatch):
    """One page per group: the data at each subexperiment index with its std bar, and the
    best fit beside it."""
    import matplotlib.figure
    _, _, plotter, obs_dicts = _separate_vs_subexp_case(tmp_path)
    axes = []
    save = matplotlib.figure.Figure.savefig

    def _capture(fig, *args, **kwargs):
        axes.append(fig.axes[0])
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)
    paths = plotter.plot_subexp_feature_pages(obs_dicts)
    assert [os.path.basename(path) for path in paths] == ["subexp_features_model_obs_0.png"]
    assert os.path.isfile(paths[0])
    ax = axes[-1]
    (data,) = ax.containers
    np.testing.assert_allclose(data.lines[0].get_xdata(), [-0.1, 0.9])
    np.testing.assert_allclose(data.lines[0].get_ydata(), [1.0, 2.0])
    segments = data.lines[2][0].get_segments()
    np.testing.assert_allclose([seg[:, 1] for seg in segments], [[0.9, 1.1], [1.8, 2.2]])
    (model,) = [line for line in ax.get_lines() if line.get_label() == "model output"]
    np.testing.assert_allclose(model.get_xdata(), [0.1, 1.1])
    np.testing.assert_allclose(model.get_ydata(), [1.5, 2.5])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("subexperiment", "period [second]")
    assert list(ax.get_xticks()) == [0, 1]



def test_a_page_of_only_separate_vs_subexp_items_is_not_saved(tmp_path, monkeypatch):
    """A period whose first operand is time groups on a page of its own; with every item on
    it drawn against the subexperiment, that page would only repeat another trace. Its
    items are still scored."""
    items, info, _, _ = _separate_vs_subexp_case(tmp_path)
    items = [items[0], ("T_0", "time", 0), ("T_1", "time", 1)]
    info["trace_names_for_plotting"] = ["p", "time", "time"]
    pages, _, std = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    assert len(pages) == 1 and "time" not in pages[0]["ylabel"]
    np.testing.assert_allclose(std, [0.0, 0.0, (1.0 - 2.0) / 0.2])


def test_separate_vs_params_to_change_items_are_drawn_against_the_input(tmp_path, monkeypatch):
    """The x of each point is the value the protocol's params_to_change entry sets in its
    subexperiment (a number in each, not the same in all), offset a tenth of the spacing."""
    import matplotlib.figure
    _, info, plotter, obs_dicts = _separate_vs_subexp_case(tmp_path)
    info["plot_type"] = ["horizontal"] + ["separate_vs_params_to_change"] * 2
    plotter.client.protocol_info["params_to_change"] = {
        "cell/I_fixed": [["trace_a", "trace_b"]],  # a trace: not a constant entry
        "cell/g_Na": [[10.0, 30.0]]}
    axes = []
    save = matplotlib.figure.Figure.savefig

    def _capture(fig, *args, **kwargs):
        axes.append(fig.axes[0])
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)
    plotter.plot_subexp_feature_pages(obs_dicts)
    ax = axes[-1]
    (data,) = ax.containers
    np.testing.assert_allclose(data.lines[0].get_xdata(), [8.0, 28.0])
    (model,) = [line for line in ax.get_lines() if line.get_label() == "model output"]
    np.testing.assert_allclose(model.get_xdata(), [12.0, 32.0])
    np.testing.assert_allclose(model.get_ydata(), [1.5, 2.5])
    assert ax.get_xlabel() == "cell/g_Na"
    assert list(ax.get_xticks()) == [10.0, 30.0]


def test_separate_vs_params_to_change_items_are_off_the_trace_page(tmp_path, monkeypatch):
    items, info, _, _ = _separate_vs_subexp_case(tmp_path)
    info["plot_type"] = ["horizontal"] + ["separate_vs_params_to_change"] * 2
    pages, _, std = _run(tmp_path, items, 2, monkeypatch, obs_info=info)
    (page,) = pages
    assert page["labels"].count("max gt") == 1
    np.testing.assert_allclose(std, [0.0, 0.0, (1.0 - 2.0) / 0.2])
