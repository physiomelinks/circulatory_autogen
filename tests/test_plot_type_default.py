"""A data_item's plot_type, read as the list of types it draws: a list as written, one type as
a one-item list, an explicit null or "None" as [] (no marker), and a missing one the default
(resolved_plot_types): series / frequency for those items; for a constant in its trace's unit,
horizontal, plus pooled when another constant shares its label; in another unit, pooled only.
plot_vs names a params_to_change key, the same one across a label."""
import json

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


def _obs_info(data_items, tmp_path, sim_times=((2.0,),), params_to_change=None):
    protocol = {"pre_times": [0.0] * len(sim_times), "sim_times": [list(t) for t in sim_times]}
    if params_to_change:
        protocol["params_to_change"] = params_to_change
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(obs_data_dict={
        "data_items": data_items, "protocol_info": protocol})
    return parser.process_obs_info(parsed["gt_df"], str(tmp_path), 0.01)


def _plot_types(*args, **kwargs):
    return _obs_info(*args, **kwargs)["plot_type"]


def test_a_constant_without_a_plot_type_alone_in_its_label_is_drawn_horizontal(tmp_path):
    assert _plot_types([_constant("a")], tmp_path) == [["horizontal"]]


def test_a_constant_in_another_unit_gets_only_the_pooled_figure(tmp_path):
    """Q-0370: a different unit cannot sit on the trace."""
    items = [_constant("period", unit="second"), _series("trace")]
    assert _plot_types(items, tmp_path) == [["pooled"], ["series"]]


def test_absent_null_none_explicit_and_list_plot_types_in_one_obs_data(tmp_path):
    items = [_constant("absent"), _constant("null", plot_type=None, operation="min"),
             _constant("none", plot_type="None"), _constant("vertical", plot_type="vertical"),
             _constant("list", plot_type=["pooled_vs_exp_name", "horizontal"]),
             _series("s")]
    # "absent" shares its label (main/c (max)) with none, vertical and list
    assert _plot_types(items, tmp_path) == [
        ["horizontal", "pooled"], [], [], ["vertical"], ["pooled_vs_exp_name", "horizontal"],
        ["series"]]


def test_constants_sharing_a_label_add_the_pooled_figure(tmp_path):
    """Q-0383: the label (item_name_for_plotting, or the trace and operation) decides it, not
    the subexperiment count; another unit is pooled only."""
    items = [_constant("same_0", experiment_idx=0, subexperiment_idx=0),
             _constant("same_1", experiment_idx=1, subexperiment_idx=1),
             _constant("other_unit", unit="second", operation="period"),
             _constant("alone", operands=["main/d"], operation="mean"),
             _constant("named_0", operands=["main/d"], operation="min",
                       item_name_for_plotting="d low"),
             _constant("named_1", operands=["main/e"], operation="min",
                       item_name_for_plotting="d low", experiment_idx=1),
             _series("trace")]
    types = _plot_types(items, tmp_path, sim_times=((1.0, 1.0), (1.0, 1.0)))
    assert types == [["horizontal", "pooled"], ["horizontal", "pooled"], ["pooled"],
                     ["horizontal"], ["horizontal", "pooled"], ["horizontal", "pooled"],
                     ["series"]]


def test_plot_vs_reaches_obs_info(tmp_path):
    info = _obs_info([_constant("a", plot_vs="main/k"), _constant("b")], tmp_path,
                     params_to_change={"main/k": [[1.0]]})
    assert info["plot_vs"] == ["main/k", None]


def test_a_plot_vs_that_is_not_a_params_to_change_key_is_refused(tmp_path):
    with pytest.raises(CAInputError, match="not a params_to_change entry"):
        _plot_types([_constant("a", plot_vs="main/q")], tmp_path,
                    params_to_change={"main/k": [[1.0]]})


def test_two_plot_vs_on_one_label_are_refused(tmp_path):
    with pytest.raises(CAInputError, match="different plot_vs"):
        _plot_types([_constant("a", plot_vs="main/k"), _constant("b", plot_vs="main/j")],
                    tmp_path, params_to_change={"main/k": [[1.0]], "main/j": [[2.0]]})


def test_a_hand_built_gt_df_without_plot_types_gets_the_default(tmp_path):
    import pandas as pd
    gt_df = pd.DataFrame([_constant("a", experiment_idx=0, subexperiment_idx=0, weight=1.0)])
    obs_info = ObsAndParamDataParser().process_obs_info(gt_df, str(tmp_path), 0.01)
    assert obs_info["plot_type"] == [["horizontal"]]
    assert obs_info["plot_vs"] == [None]


def test_plot_type_list_and_off_trace():
    assert plot_type_list("horizontal") == ["horizontal"]
    assert plot_type_list(None) == plot_type_list("None") == plot_type_list(float("nan")) == []
    assert plot_type_list(["pooled", "horizontal"]) == ["pooled", "horizontal"]
    assert draws_only_off_trace("pooled")
    assert draws_only_off_trace(["pooled", "pooled_vs_exp_name"])
    assert not draws_only_off_trace(["pooled", "horizontal"])
    assert not draws_only_off_trace(None)


@pytest.mark.parametrize("plot_type", ["horizontl", ["horizontal", "horizontl"]])
def test_an_unknown_plot_type_is_refused_when_read(tmp_path, plot_type):
    with pytest.raises(CAInputError, match="data_item 'a' has plot_type 'horizontl', which is "
                                           "not one of horizontal, "):
        _obs_info([_constant("a", plot_type=plot_type)], tmp_path)


@pytest.mark.parametrize("plot_types, named", [
    (["separate_vs_subexp"], "separate_vs_subexp"),
    ([["horizontal", "separate_vs_subexp"], "separate_vs_params_to_change"],
     "separate_vs_params_to_change, separate_vs_subexp"),
])
def test_an_older_plot_type_is_refused_naming_the_file_and_the_new_type(tmp_path, plot_types,
                                                                        named):
    path = tmp_path / "m_obs_data.json"
    path.write_text(json.dumps({
        "protocol_info": {"pre_times": [0.0], "sim_times": [[2.0]]},
        "data_items": [_constant(f"a{i}", plot_type=t) for i, t in enumerate(plot_types)]}))
    with pytest.raises(CAInputError) as refused:
        ObsAndParamDataParser().parse_obs_data_json(param_id_obs_path=str(path))
    assert str(refused.value) == (
        f'{path} has items with the older plot_type {named}, which libcuflynx no longer reads. '
        f'Change to the new name "pooled".')
