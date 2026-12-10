"""A data_item's plot_type when the obs_data leaves it out: the schema's default (horizontal
for a constant, series for a series), while an explicit null or "None" still draws no marker."""
import pytest

from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser


def _constant(name, **extra):
    return {"data_item_name": name, "operands": ["main/c"], "data_type": "constant",
            "operation": "max", "unit": "dimensionless", "value": 1.0, "std": 0.1, **extra}


def _plot_types(data_items, tmp_path):
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(obs_data_dict={
        "data_items": data_items,
        "protocol_info": {"pre_times": [0.0], "sim_times": [[2.0]]}})
    return parser.process_obs_info(parsed["gt_df"], str(tmp_path), 0.01)["plot_type"]


@pytest.mark.unit
def test_a_constant_without_a_plot_type_is_drawn_horizontal(tmp_path):
    assert _plot_types([_constant("a")], tmp_path) == ["horizontal"]


@pytest.mark.unit
def test_absent_null_none_and_explicit_plot_types_in_one_obs_data(tmp_path):
    series = {"data_item_name": "s", "operands": ["main/c"], "data_type": "series",
              "unit": "dimensionless", "value": [1.0, 2.0], "std": [0.1, 0.1], "obs_dt": 1.0}
    items = [_constant("absent"), _constant("null", plot_type=None),
             _constant("none", plot_type="None"), _constant("vertical", plot_type="vertical"),
             series]
    assert _plot_types(items, tmp_path) == ["horizontal", None, None, "vertical", "series"]


@pytest.mark.unit
def test_a_hand_built_gt_df_without_plot_types_gets_the_default(tmp_path):
    import pandas as pd
    gt_df = pd.DataFrame([_constant("a", experiment_idx=0, subexperiment_idx=0, weight=1.0)])
    obs_info = ObsAndParamDataParser().process_obs_info(gt_df, str(tmp_path), 0.01)
    assert obs_info["plot_type"] == ["horizontal"]
