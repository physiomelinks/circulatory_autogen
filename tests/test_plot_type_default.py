"""A data_item's plot_type, read as the list of types it draws: a list as written, one type as
a one-item list, an explicit null or "None" as [] (no marker), and a missing one the default
(resolved_plot_types): series / frequency for those items; for a constant, horizontal with one
subexperiment, else a separate_vs_* type, followed by horizontal when its unit is its
trace's."""
import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.utilities.obs_data_helpers import draws_only_off_trace, plot_type_list

pytestmark = pytest.mark.unit


def _constant(name, **extra):
    return {"data_item_name": name, "operands": ["main/c"], "data_type": "constant",
            "operation": "max", "unit": "dimensionless", "value": 1.0, "std": 0.1, **extra}


def _series(name, unit="dimensionless", operand="main/c"):
    return {"data_item_name": name, "operands": [operand], "data_type": "series",
            "unit": unit, "value": [1.0, 2.0], "std": [0.1, 0.1], "obs_dt": 1.0}


def _plot_types(data_items, tmp_path, sim_times=((2.0,),), params_to_change=None):
    protocol = {"pre_times": [0.0] * len(sim_times), "sim_times": [list(t) for t in sim_times]}
    if params_to_change:
        protocol["params_to_change"] = params_to_change
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(obs_data_dict={
        "data_items": data_items, "protocol_info": protocol})
    return parser.process_obs_info(parsed["gt_df"], str(tmp_path), 0.01)["plot_type"]


def test_a_constant_without_a_plot_type_in_one_subexperiment_is_drawn_horizontal(tmp_path):
    assert _plot_types([_constant("a")], tmp_path) == [["horizontal"]]


def test_a_constant_in_another_unit_in_one_subexperiment_gets_only_its_own_figure(tmp_path):
    """Q-0370: a different unit cannot sit on the trace, whatever the subexperiment count."""
    items = [_constant("period", unit="second"), _series("trace")]
    assert _plot_types(items, tmp_path) == [["separate_vs_subexp"], ["series"]]


def test_absent_null_none_explicit_and_list_plot_types_in_one_obs_data(tmp_path):
    items = [_constant("absent"), _constant("null", plot_type=None),
             _constant("none", plot_type="None"), _constant("vertical", plot_type="vertical"),
             _constant("list", plot_type=["separate_vs_subexp", "horizontal"]),
             _series("s")]
    assert _plot_types(items, tmp_path) == [
        ["horizontal"], [], [], ["vertical"], ["separate_vs_subexp", "horizontal"], ["series"]]


def test_several_subexperiments_add_a_separate_figure(tmp_path):
    """Same unit as the trace (a series on the operand, or a max): both; another unit: only
    the separate figure. separate_vs_params_to_change when params_to_change varies."""
    items = [_constant("same", experiment_idx=0),
             _constant("other_unit", unit="second", experiment_idx=0),
             _constant("no_series_same_scale", operands=["main/d"], operation="mean",
                       experiment_idx=0),
             _constant("no_series_other_scale", operands=["main/d"], operation="period",
                       experiment_idx=0),
             _constant("varied", experiment_idx=1),
             _series("trace")]
    types = _plot_types(items, tmp_path, sim_times=((1.0, 1.0), (1.0, 1.0)),
                        params_to_change={"main/k": [[1.0, 1.0], [1.0, 2.0]]})
    assert types == [
        ["separate_vs_subexp", "horizontal"],
        ["separate_vs_subexp"],
        ["separate_vs_subexp", "horizontal"],
        ["separate_vs_subexp"],
        ["separate_vs_params_to_change", "horizontal"],
        ["series"]]


def test_a_list_with_two_separate_types_is_refused(tmp_path):
    with pytest.raises(CAInputError, match="at most one"):
        _plot_types([_constant("a", plot_type=["separate_vs_subexp",
                                               "separate_vs_params_to_change"])], tmp_path)


def test_a_hand_built_gt_df_without_plot_types_gets_the_default(tmp_path):
    import pandas as pd
    gt_df = pd.DataFrame([_constant("a", experiment_idx=0, subexperiment_idx=0, weight=1.0)])
    obs_info = ObsAndParamDataParser().process_obs_info(gt_df, str(tmp_path), 0.01)
    assert obs_info["plot_type"] == [["horizontal"]]


def test_plot_type_list_and_off_trace():
    assert plot_type_list("horizontal") == ["horizontal"]
    assert plot_type_list(None) == plot_type_list("None") == plot_type_list(float("nan")) == []
    assert plot_type_list(["separate_vs_subexp", "horizontal"]) == [
        "separate_vs_subexp", "horizontal"]
    assert draws_only_off_trace("separate_vs_subexp")
    assert draws_only_off_trace(["separate_vs_subexp"])
    assert not draws_only_off_trace(["separate_vs_subexp", "horizontal"])
    assert not draws_only_off_trace(None)
