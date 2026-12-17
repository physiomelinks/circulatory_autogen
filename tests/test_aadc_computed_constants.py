"""The AADC helper keeps computed constants in step with the parameters they are computed from.

libCellML evaluates a computed constant (3compartment's ``R_v = 0.01 / C``) once, in
``compute_computed_constants``. The AADC helper stored the result at initialisation and never
refreshed it, so calibrating ``C`` moved ``C`` but integrated the stale ``R_v``: the forward
solve and the cost were of a model the parameter vector did not describe. The python and CasADi
helpers already recompute on every ``set_param_vals``.

    dx/dt = -g x,   g = k / C,   x(0) = 1     =>   x(t) = exp(-k t / C)
"""
import numpy as np
import pytest

_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="ccdecay">
  <units name="per_second"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="1"/>
    <variable name="k" units="dimensionless" initial_value="0.5"/>
    <variable name="C" units="second" initial_value="1"/>
    <variable name="g" units="per_second"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>g</ci><apply><divide/><ci>k</ci><ci>C</ci></apply></apply>
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><apply><times/><ci>g</ci><ci>x</ci></apply></apply>
      </apply>
    </math>
  </component>
</model>
"""


@pytest.fixture
def helper(tmp_path):
    pytest.importorskip("aadc")
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.solver_wrappers import get_simulation_helper
    cellml = tmp_path / "ccdecay.cellml"
    cellml.write_text(_CELLML)
    path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="ccdecay_aadc",
                           aadc_compat=True).generate()
    return get_simulation_helper(model_path=path, solver="aadc_semi_implicit",
                                 model_type="aadc_python", dt=0.001, sim_time=1.0,
                                 pre_time=0.0, solver_info={"method": "rk4"})


def _x_end(h):
    h.run()
    return float(np.asarray(h.get_results([["m/x"]], flatten=True)[0]).ravel()[-1])


@pytest.mark.unit
def test_setting_a_parameter_refreshes_the_computed_constant_it_feeds(helper):
    assert _x_end(helper) == pytest.approx(np.exp(-0.5), rel=1e-9)
    helper.reset_states()
    helper.set_param_vals(["m/C"], [0.5])
    assert float(helper.get_init_param_vals(["m/g"])[0]) == pytest.approx(1.0, rel=1e-15)
    assert _x_end(helper) == pytest.approx(np.exp(-1.0), rel=1e-9)


@pytest.mark.unit
def test_mid_protocol_update_also_refreshes_the_computed_constant(helper):
    """change_states=False keeps the evolved state, not a stale computed constant."""
    helper.set_param_vals(["m/C"], [0.25], change_states=False)
    assert float(helper.get_init_param_vals(["m/g"])[0]) == pytest.approx(2.0, rel=1e-15)


@pytest.mark.unit
def test_a_computed_constant_named_directly_keeps_the_given_value(helper):
    """Naming the computed constant itself is an explicit override; recomputing it from C would
    silently discard the value the caller set."""
    helper.set_param_vals(["m/g"], [3.0])
    assert float(helper.get_init_param_vals(["m/g"])[0]) == 3.0
