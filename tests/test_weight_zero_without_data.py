"""A data_item with weight 0 and ``value: null`` needs no std (#544).

Such an item is carried for its plot (the model's trace or feature, with no data beside it)
and never scored. Its ground truth is NaN for a constant and an empty series for a series;
every cost path skips it on its weight, so a study with it costs exactly what it costs
without it.
"""
import json
import os

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from libcuflynx.parsers.PrimitiveParsers import (ObsAndParamDataParser, has_no_data,
                                                  scriptFunctionParser)


def _const(name, value=5.0, std=1.0, weight=1.0):
    item = {"data_item_name": f"a/{name}", "data_type": "constant", "unit": "mV",
            "operands": [f"a/{name}"], "weight": weight, "trace_name_for_plotting": name}
    if value is not None or std is not None:
        item.update(value=value, std=std)
    return item


def _series(name, value=(2.0, 2.0), std=1.0, weight=1.0, obs_dt=0.01):
    item = {"data_item_name": f"a/{name}", "data_type": "series", "unit": "mV",
            "operands": [f"a/{name}"], "weight": weight, "trace_name_for_plotting": name}
    if value is not None:
        item.update(value=list(value), std=std)
    if obs_dt is not None:
        item["obs_dt"] = obs_dt
    return item


def _no_data(item):
    item = dict(item, weight=0, value=None)
    item.pop("std", None)
    return item


def _parsed(items, tmp_path, dt=0.01):
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(obs_data_dict={
        "data_items": items, "protocol_info": {"pre_times": [0.0], "sim_times": [[1.0]]}})
    obs_info = parser.process_obs_info(gt_df=parsed["gt_df"], output_dir=str(tmp_path), dt=dt)
    protocol_info = parser.process_protocol_and_weights(
        gt_df=parsed["gt_df"], protocol_info=parsed["protocol_info"], dt=dt)
    return obs_info, protocol_info


# ---------------------------------------------------------------------------
# what the reader accepts and refuses
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_a_weight_zero_constant_and_series_need_no_value_or_std(tmp_path):
    items = [_const("c"), _no_data(_const("c0")), _no_data(_series("s0", obs_dt=None)),
             _series("s")]
    obs_info, _ = _parsed(items, tmp_path)

    assert obs_info["ground_truth_const"][0] == 5.0
    assert np.isnan(obs_info["ground_truth_const"][1])
    assert np.isnan(obs_info["std_const_vec"][1])
    assert obs_info["ground_truth_series"][0].size == 0
    assert obs_info["std_series_vec"][0].size == 0
    np.testing.assert_allclose(obs_info["ground_truth_series"][1], [2.0, 2.0])


@pytest.mark.unit
@pytest.mark.parametrize("item", [
    _const("c", value=None, std=None),                          # weighted, no data
    _series("s", value=None),                                   # weighted series, no data
    {**_no_data(_const("f")), "data_type": "frequency"},        # frequency: not covered
])
def test_an_item_that_is_scored_or_not_constant_or_series_still_needs_its_data(tmp_path, item):
    with pytest.raises(ValueError):
        _parsed([item], tmp_path)


@pytest.mark.unit
def test_a_weight_zero_series_with_no_data_sets_no_bound_on_dt(tmp_path):
    """No obs_dt and nothing to compare: the dt check must neither read it nor fail on it."""
    _parsed([_const("c"), _no_data(_series("s0", obs_dt=1e-6))], tmp_path, dt=0.01)


@pytest.mark.unit
def test_has_no_data_reads_items_and_rows():
    assert has_no_data(_no_data(_const("c")))
    assert has_no_data(_no_data(_series("s")))
    assert has_no_data({**_no_data(_const("c")), "value": float("nan")})   # a filled-in row
    assert not has_no_data(_const("c", weight=0))                         # has its data
    assert not has_no_data({**_no_data(_series("s")), "value_path": "y.npy"})
    assert not has_no_data({**_no_data(_series("s")), "weight": [0, 0]})


# ---------------------------------------------------------------------------
# the cost is the study's without the item
# ---------------------------------------------------------------------------
def _cost(items, obs_dict, tmp_path, symbolic=False):
    from libcuflynx.param_id.paramID import ParamID

    obs_info, protocol_info = _parsed(items, tmp_path)
    pid = ParamID.__new__(ParamID)
    pid.obs_info = obs_info
    pid.protocol_info = protocol_info
    pid.cost_type = obs_info["cost_type"]
    pid._num_weighted_obs_by_exp_sub = None
    pid.dt = 0.01
    pid.cost_funcs_dict = scriptFunctionParser().get_cost_funcs_dict(
        "casadi" if symbolic else "numpy")
    pid.cost_funcs_dict_symbolic = pid.cost_funcs_dict
    pid._cost_kwargs_for = lambda obs_idx: {}
    return pid.cost_calc(obs_dict, exp_idx=0, sub_idx=0, is_symbolic=symbolic)


@pytest.mark.unit
@pytest.mark.parametrize("symbolic", [False, True])
def test_no_data_items_leave_the_cost_unchanged(tmp_path, symbolic):
    if symbolic:
        ca = pytest.importorskip("casadi")
    with_items = [_const("c"), _no_data(_const("c0")), _series("s"),
                  _no_data(_series("s0", obs_dt=None))]
    without = [_const("c"), _series("s")]
    const_with, const_without = np.array([8.0, 3.0]), np.array([8.0])
    series_with = [np.array([2.5, 1.0]), np.array([4.0, 4.0, 4.0])]
    series_without = [np.array([2.5, 1.0])]
    if symbolic:
        const_with, const_without = ca.DM(const_with), ca.DM(const_without)

    cost_with = _cost(with_items, {"const": const_with, "series": series_with,
                                   "amp": None, "phase": None}, tmp_path, symbolic)
    cost_without = _cost(without, {"const": const_without, "series": series_without,
                                   "amp": None, "phase": None}, tmp_path, symbolic)

    cost_with, cost_without = float(cost_with), float(cost_without)
    assert np.isfinite(cost_with)
    assert cost_with > 0.0
    assert cost_with == pytest.approx(cost_without, rel=1e-12)


# ---------------------------------------------------------------------------
# through a real calibration object: same cost, and plotted without data
# ---------------------------------------------------------------------------
SIM_TIME = 2.0


def _benchmark_obs(tmp_path, resources_dir, with_no_data):
    with open(os.path.join(resources_dir, "Simple_ODE_Benchmark_obs_data.json")) as f:
        doc = json.load(f)
    doc["protocol_info"]["sim_times"] = [[SIM_TIME]]
    if with_no_data:
        doc["data_items"] += [
            {"data_item_name": "x mean", "trace_name_for_plotting": "xm",
             "data_type": "constant", "operation": "mean", "operands": ["benchmark/x"],
             "unit": "dimensionless", "weight": 0, "value": None, "plot_type": "horizontal"},
            {"data_item_name": "y trace", "trace_name_for_plotting": "yt",
             "data_type": "series", "operands": ["benchmark/y"],
             "unit": "dimensionless", "weight": 0, "value": None},
        ]
    path = tmp_path / f"obs_data_{int(with_no_data)}.json"
    path.write_text(json.dumps(doc))
    return str(path)


@pytest.mark.integration
@pytest.mark.mpi
def test_a_calibration_costs_the_same_and_plots_no_data_for_them(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir, tmp_path,
        monkeypatch):
    from libcuflynx.param_id.paramID import CVS0DParamID
    from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs
    from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from libcuflynx.utilities.mpi_utils import get_MPI

    comm = get_MPI().COMM_WORLD

    def config_for(with_no_data):
        config = base_user_inputs.copy()
        config.update({
            "file_prefix": "Simple_ODE_Benchmark",
            "input_param_file": "Simple_ODE_Benchmark_parameters.json",
            "model_type": "cellml", "solver": "CVODE_myokit",
            "param_id_method": "genetic_algorithm",
            "pre_time": 0.0, "sim_time": SIM_TIME, "dt": 0.05, "DEBUG": True,
            "do_uq": False, "do_ia": False, "plot_predictions": False,
            "solver_info": {"MaximumStep": 0.01},
            "param_id_obs_path": _benchmark_obs(tmp_path, resources_dir, with_no_data),
            "params_for_id_path": os.path.join(resources_dir,
                                               "Simple_ODE_Benchmark_params_for_id.json"),
            "param_id_output_dir": os.path.join(temp_output_dir, str(int(with_no_data))),
            "resources_dir": resources_dir,
            "generated_models_dir": temp_generated_models_dir,
        })
        return YamlFileParser().parse_user_inputs_file(
            config, obs_path_needed=True, do_generation_with_fit_parameters=False)

    if comm.Get_rank() == 0:
        assert generate_with_new_architecture(False, config_for(False)), "generation failed"
    comm.Barrier()

    pages = {}
    save = ParamIDPlotOutputs._save_reconstruction_figure_bundle

    def _capture(plot_dir, prefix, obs_stub, plot_idx, fig, axs, *rest):
        pages[axs.get_ylabel()] = {line.get_label() for line in axs.get_lines()}
        save(plot_dir, prefix, obs_stub, plot_idx, fig, axs, *rest)

    monkeypatch.setattr(
        ParamIDPlotOutputs, "_save_reconstruction_figure_bundle", staticmethod(_capture))

    theta = np.array([1.5, 1.0])
    costs = {}
    for with_no_data in (False, True):
        pid = CVS0DParamID.init_from_dict(config_for(with_no_data))
        try:
            costs[with_no_data] = float(pid.param_id.get_cost_from_params(theta))
            if with_no_data and comm.Get_rank() == 0:
                pid.set_best_param_vals(theta)
                pid.plot_outputs()
        finally:
            pid.close_simulation()
    if comm.Get_rank() != 0:
        return

    assert np.isfinite(costs[True])
    assert costs[True] == pytest.approx(costs[False], rel=1e-12)
    xm = next(labels for ylabel, labels in pages.items() if ylabel.startswith("$xm$"))
    yt = next(labels for ylabel, labels in pages.items() if ylabel.startswith("$yt$"))
    assert "mean output" in xm and "mean gt" not in xm
    assert "gt" not in yt and any("output" in label for label in yt)
