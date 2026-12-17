"""The AADC rk4 forward reports the state at the END of pre_time as its first sample.

Every other AADC integrator returns ``traj[pre_steps:]`` -- n_steps + 1 samples starting at
t = pre_time, matching ``tSim``. rk4 kept the initial state x(0) as its first sample and then
appended the steps after pre_time, so with pre_time > 0 its first "post-pre" sample was the
state at t = 0 (and the AADC tape recorded the same thing, so the two agreed with each other
while both scored the wrong sample).

    dx/dt = -k x, x(0) = 1   =>   x(t) = exp(-k t)
"""
import numpy as np
import pytest

_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="rk4pre">
  <units name="per_second"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="1"/>
    <variable name="k" units="per_second" initial_value="0.5"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><apply><times/><ci>k</ci><ci>x</ci></apply></apply>
      </apply>
    </math>
  </component>
</model>
"""


@pytest.mark.unit
@pytest.mark.parametrize("pre_time", [0.0, 0.5])
def test_rk4_samples_start_at_the_end_of_pre_time(tmp_path, pre_time):
    pytest.importorskip("aadc")
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.solver_wrappers import get_simulation_helper
    cellml = tmp_path / "rk4pre.cellml"
    cellml.write_text(_CELLML)
    path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="rk4pre_aadc",
                           aadc_compat=True).generate()
    h = get_simulation_helper(model_path=path, solver="aadc_semi_implicit",
                              model_type="aadc_python", dt=0.01, sim_time=0.5,
                              pre_time=pre_time, solver_info={"method": "rk4"})
    h.run()
    x = np.asarray(h.get_results([["m/x"]], flatten=True)[0], float).ravel()
    t = pre_time + np.arange(51) * 0.01
    assert len(x) == 51 == len(h.tSim)
    np.testing.assert_allclose(x, np.exp(-0.5 * t), rtol=1e-9)
