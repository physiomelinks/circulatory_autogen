"""obs_data items are scored in their model variable's units (#243, Q-0371).

An item that reads one variable directly has its value and std scaled from its own unit to the
variable's; units of another dimension are refused; an item with an operation is left as
written. Plots divide by the recorded factor, so they draw in the item's unit.
"""
import json
import os
import re

import numpy as np
import pytest
from test_best_fit_errors import config  # noqa: F401  (generates Simple_ODE_Benchmark)

from libcuflynx.errors import CAInputError
from libcuflynx.param_id.paramID import CVS0DParamID
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.utilities.obs_units import UNIT_FACTOR, cellml_for, to_model_units

CELLML = """<?xml version='1.0' encoding='UTF-8'?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="units_toy">
  <units name="m3_per_s"><unit units="metre" exponent="3"/><unit units="second" exponent="-1"/></units>
  <units name="J_per_m3"><unit units="joule"/><unit units="metre" exponent="-3"/></units>
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <units name="per_ms"><unit prefix="milli" units="second" exponent="-1"/></units>
  <component name="a">
    <variable name="q" units="m3_per_s" interface="public" initial_value="1"/>
    <variable name="u" units="J_per_m3" interface="public" initial_value="1"/>
    <variable name="k" units="per_s" interface="public" initial_value="1"/>
  </component>
</model>
"""


def _item(name, unit, value, std, data_type="constant", operation=None, **extra):
    item = {"data_item_name": name, "data_type": data_type, "unit": unit,
            "operands": [name], "value": value, "std": std, "weight": 1.0, **extra}
    if operation:
        item["operation"] = operation
    if data_type == "series":
        item["obs_dt"] = 0.1
    return item


def _converted(items, tmp_path):
    model = tmp_path / "toy.cellml"
    model.write_text(CELLML)
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(obs_data_dict={
        "data_items": items, "protocol_info": {"pre_times": [0.0], "sim_times": [[1.0]]}})
    gt_df = to_model_units(parsed["gt_df"], str(model))
    return gt_df, parser.process_obs_info(gt_df=gt_df, output_dir=str(tmp_path), dt=0.01)


@pytest.mark.unit
def test_a_directly_read_item_is_scored_in_its_variables_units(tmp_path):
    _, obs_info = _converted([
        _item("a/q", "mL_per_s", 5.0, 1.0),                      # pint: mL/s -> m3/s
        _item("a/u", "mmHg", [10.0, 20.0], 2.0, "series"),       # pint: mmHg -> J/m3
        _item("a/k", "per_ms", 2.0, 0.5),                        # the model's own units
    ], tmp_path)
    np.testing.assert_allclose(obs_info["ground_truth_const"], [5e-6, 2000.0])
    np.testing.assert_allclose(obs_info["std_const_vec"], [1e-6, 500.0])
    mmHg = 133.322387415
    np.testing.assert_allclose(obs_info["ground_truth_series"][0], [10 * mmHg, 20 * mmHg])
    np.testing.assert_allclose(obs_info["std_series_vec"][0], [2 * mmHg, 2 * mmHg])
    np.testing.assert_allclose(obs_info["unit_factors"], [1e-6, mmHg, 1000.0])
    assert obs_info["units"] == ["mL_per_s", "mmHg", "per_ms"]   # labels keep the item's


@pytest.mark.unit
def test_an_item_in_its_variables_units_or_with_an_operation_is_left_as_written(tmp_path):
    gt_df, obs_info = _converted([
        _item("a/q", "m3_per_s", 5.0, 1.0),
        _item("a/u", "Hz", 3.0, 1.0, operation="steady_state_avg"),
        _item("a/missing", "mL", 4.0, 1.0),          # no such variable: nothing to convert to
    ], tmp_path)
    np.testing.assert_allclose(obs_info["ground_truth_const"], [5.0, 3.0, 4.0])
    assert list(gt_df[UNIT_FACTOR]) == [1.0, 1.0, 1.0]


@pytest.mark.unit
def test_an_item_in_units_of_another_dimension_is_refused(tmp_path):
    with pytest.raises(CAInputError, match=r"'a/q'.*'m3'.*'m3_per_s'"):
        _converted([_item("a/q", "m3", 5.0, 1.0)], tmp_path)


@pytest.mark.unit
def test_a_distribution_in_other_units_is_refused(tmp_path):
    item = _item("a/q", "mL_per_s", 5.0, 1.0, cost_type="multimodal_gaussian",
                 prob_dist_params={"means": [5.0], "stds": [1.0], "weights": [1.0]})
    with pytest.raises(CAInputError, match="prob_dist_params"):
        _converted([item], tmp_path)


@pytest.mark.unit
def test_a_model_without_a_cellml_file_is_not_converted(tmp_path):
    (tmp_path / "toy.cellml").write_text(CELLML)
    (tmp_path / "toy.py").write_text("")
    assert cellml_for(tmp_path / "toy.py") == str(tmp_path / "toy.cellml")
    assert cellml_for(tmp_path / "external_model.py") is None
    parsed = ObsAndParamDataParser().parse_obs_data_json(obs_data_dict={
        "data_items": [_item("a/q", "mL_per_s", 5.0, 1.0)],
        "protocol_info": {"pre_times": [0.0], "sim_times": [[1.0]]}})
    gt_df = to_model_units(parsed["gt_df"], str(tmp_path / "external_model.py"))
    assert gt_df is parsed["gt_df"]


def _benchmark_study(config, tmp_path, unit, scale):
    """Simple_ODE_Benchmark's obs_data with benchmark/x a series read directly (no operation),
    in ``unit`` with its values and std times ``scale``."""
    with open(os.path.join(config["resources_dir"], "Simple_ODE_Benchmark_obs_data.json")) as f:
        study = json.load(f)
    x = study["data_items"][0]
    x.pop("operation")
    x.update(unit=unit, data_type="series", obs_dt=1.0, plot_type="series",
             value=[v * scale for v in (0.0, 0.6, 0.85, 0.95, 0.98, 0.99, 1.0, 1.0, 1.0)],
             std=x["std"] * scale)
    path = tmp_path / f"obs_{unit}.json"
    path.write_text(json.dumps(study))
    return str(path)


def test_a_calibration_scores_an_item_in_other_units_as_in_the_models(config, tmp_path):
    """ParamID on a generated CellML model: benchmark/x (dimensionless) given in percent is
    scored exactly as the same study given in the model's units."""
    costs, obs = [], []
    for unit, scale in (("dimensionless", 1.0), ("percent", 100.0)):
        pid = CVS0DParamID.init_from_dict(
            {**config, "param_id_obs_path": _benchmark_study(config, tmp_path, unit, scale)})
        obs.append(pid.param_id.obs_info)
        costs.append(pid.param_id.get_cost_from_params(np.array([1.2, 0.8])))
    np.testing.assert_allclose(obs[1]["ground_truth_series"][0], obs[0]["ground_truth_series"][0])
    np.testing.assert_allclose(obs[1]["std_series_vec"][0], obs[0]["std_series_vec"][0])
    np.testing.assert_allclose(obs[1]["unit_factors"], [0.01, 1.0])
    np.testing.assert_allclose(costs[1], costs[0])


@pytest.mark.unit
def test_a_nested_vessels_variable_is_found_by_its_path(tmp_path):
    from libcuflynx.utilities.obs_units import ModelUnits
    model = tmp_path / "nested.cellml"
    model.write_text(CELLML.replace('<component name="a">', '<component name="SN__soma">'))
    units = ModelUnits(str(model))
    assert units.of("SN/soma/q") == units.of("SN__soma/q") == "m3_per_s"


@pytest.mark.unit
def test_scale_factor_names_a_unit_that_is_not_a_cellml_name():
    """A unit that is not a CellML name is refused with a message saying so, not read as a
    product; spaces around a name, '' and '1', and identical strings still convert (#1117)."""
    from libcuflynx.utilities.utility_funcs import UnitConverter
    converter = UnitConverter()
    for from_units, to_units, factor in [
            ('m_per_s', 'mm_per_s', 1.0e3), ('  J_per_m3', 'J_per_m3', 1.0),
            (' mmHg', 'Pa ', 133.322), ('', 'dimensionless', 1.0), ('1', 'dimensionless', 1.0),
            ('m3/s', 'm3/s', 1.0)]:
        assert np.isclose(converter.get_scale_factor(from_units, to_units), factor, rtol=1e-5)
    # 'm/s' -> 'm_s' and 'µm' -> 'm' gave 1 on master, '%' -> 'dimensionless' too: a wrong
    # factor, now an error.
    for from_units, to_units in [('m/s', 'm_per_s'), ('m/s', 'm_s'), ('mm per s', 'm_per_s'),
                                 ('1_per_s', 'per_s'), ('m*s', 'mm_s'), ('\u00b5m', 'm'),
                                 ('-', 'dimensionless'), ('%', 'dimensionless')]:
        message = (re.escape(f"'{from_units}' is not a CellML unit name")
                   + ".*'m_per_s'.*'dimensionless' for a quantity with no unit")
        with pytest.raises(ValueError, match=message):
            converter.get_scale_factor(from_units, to_units)
