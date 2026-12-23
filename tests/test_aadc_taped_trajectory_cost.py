"""The cost AADC records on its tape is the forward run's cost, for items over time.

    dx/dt = u - k x,  y = 2 x,  x(0) = 2,  k and u calibrated,  a warm-up before the scored run

A tape that keeps only the final state scores a mean, max, min or max_minus_min as the final value
and leaves a series out. The gradient is then exact for the wrong cost (#988).
"""
import json

import numpy as np
import pytest

pytest.importorskip("aadc")
from libcuflynx.parsers.PrimitiveParsers import AADC_TAPE_CONSISTENT_METHODS  # noqa: E402

_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="taped">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="2"/>
    <variable name="y" units="dimensionless"/>
    <variable name="u" units="per_s" initial_value="1"/>
    <variable name="k" units="per_s" initial_value="0.7"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML"
          xmlns:cellml="http://www.cellml.org/cellml/2.0#">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><ci>u</ci><apply><times/><ci>k</ci><ci>x</ci></apply></apply></apply>
      <apply><eq/><ci>y</ci>
        <apply><times/><cn cellml:units="dimensionless">2</cn><ci>x</ci></apply></apply>
    </math>
  </component>
</model>"""
_DT, _PRE, _SIM = 0.02, 0.1, 0.6
_SERIES = [1.9, 1.7, 1.6, 1.5]


def _engine(tmp_path, method, operation, operand):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.param_id.paramID import CVS0DParamID
    cellml = tmp_path / "taped.cellml"
    cellml.write_text(_CELLML)
    item = {"data_item_name": "item", "operands": [operand], "unit": "dimensionless",
            "weight": 1.0, "std": 0.1, "experiment_idx": 0, "subexperiment_idx": 0}
    if operation == "series":
        item.update(data_type="series", value=_SERIES, obs_dt=0.2, std=[0.1] * len(_SERIES))
    else:
        item.update(data_type="constant", operation=operation, value=1.2)
    obs, params = tmp_path / "obs.json", tmp_path / "params.json"
    obs.write_text(json.dumps({"protocol_info": {"pre_times": [_PRE], "sim_times": [[_SIM]],
                                                 "params_to_change": {}},
                               "data_items": [item]}))
    params.write_text(json.dumps({"version": 1, "params": [
        {"targets": [f"m/{n}"], "min": 0.05, "max": 20.0} for n in ("k", "u")]}))
    model = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="taped_aadc",
                            aadc_compat=True).generate()
    out = tmp_path / "out"
    out.mkdir()
    outer = CVS0DParamID(
        model_path=model, model_type="aadc_python", param_id_method="sp_minimize",
        file_name_prefix="taped", params_for_id_path=str(params), param_id_obs_path=str(obs),
        sim_time=_SIM, pre_time=_PRE, dt=_DT, do_ad=True, param_id_output_dir=str(out),
        solver_info={"solver": "aadc_semi_implicit", "method": method})
    outer.param_id.output_dir = str(out)
    return outer.param_id


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize("operand", ["m/x", "m/y"])
@pytest.mark.parametrize("operation", ["mean", "max", "min", "max_minus_min", "series"])
@pytest.mark.parametrize("method", AADC_TAPE_CONSISTENT_METHODS)
def test_taped_cost_and_gradient_are_the_forward_costs(
        aadc_licensed, tmp_path, method, operation, operand):
    engine = _engine(tmp_path, method, operation, operand)

    def forward(p):
        return float(np.ravel(engine.get_cost_from_params(np.asarray(p, dtype=float)))[0])

    for u in (1.0, 3.0):                       # x falls with u = 1 and rises with u = 3
        point = np.array([0.7, u])
        cost, gradient = engine._aadc_cost_and_grad(point)
        assert float(np.ravel(cost)[0]) == pytest.approx(forward(point), rel=1e-6)
        step = 1e-4
        differences = [(forward(point + step * e) - forward(point - step * e)) / (2 * step)
                       for e in np.eye(2)]
        assert np.ravel(gradient) == pytest.approx(differences, rel=1e-3, abs=1e-3)
