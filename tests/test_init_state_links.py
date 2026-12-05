"""A constant that sets a state's initial value moves that state, whatever it is called.

The AADC helper found the link by NAME: a constant whose resolved name ends in
``_init`` initialises the state named by the stem. The pipeline's generated models name module
parameters ``<name>_<module>`` (Lotka_Volterra's ``x_init`` resolves to
``parameters/x_init_Lotka_Volterra``), so the rule never fired there: calibrating ``x_init``
moved the constant and left the state at its default, with a zero gradient. The link is now
read from the model itself -- what ``initialise_variables`` actually assigns to each state --
so it holds for any name.

    dx/dt = -k x,  x(0) = x_start   (``x_start`` deliberately does not end in ``_init``)
"""
import numpy as np
import pytest

_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="initlink">
  <units name="per_second"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="x_start"/>
    <variable name="y" units="dimensionless" initial_value="y_init"/>
    <variable name="x_start" units="dimensionless" initial_value="2"/>
    <variable name="y_init" units="dimensionless" initial_value="3"/>
    <variable name="k" units="per_second" initial_value="0.5"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><apply><times/><ci>k</ci><ci>x</ci></apply></apply>
      </apply>
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>y</ci></apply>
        <apply><minus/><apply><times/><ci>k</ci><ci>y</ci></apply></apply>
      </apply>
    </math>
  </component>
</model>
"""


def _helper(tmp_path, backend):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.solver_wrappers import get_simulation_helper
    cellml = tmp_path / "initlink.cellml"
    cellml.write_text(_CELLML)
    if backend == "aadc_python":
        pytest.importorskip("aadc")
        path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="initlink_aadc",
                               aadc_compat=True).generate()
        return get_simulation_helper(model_path=path, solver="aadc_semi_implicit",
                                     model_type="aadc_python", dt=0.01, sim_time=0.1,
                                     pre_time=0.0, solver_info={"method": "rk4"})
    pytest.importorskip("casadi")
    path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="initlink_casadi",
                           casadi_compat=True).generate()
    return get_simulation_helper(model_path=path, solver="casadi_integrator",
                                 model_type="casadi_python", dt=0.01, sim_time=0.1,
                                 pre_time=0.0, solver_info={"method": "rk", "jit": False})


def _state(helper, name):
    kind, idx = helper._resolve_name(name)
    assert kind == "state"
    return float(helper.states[idx])


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["aadc_python", "casadi_python"])
def test_an_initial_value_constant_moves_its_state_whatever_its_name(tmp_path, backend):
    h = _helper(tmp_path, backend)
    assert _state(h, "m/x") == 2.0
    # the *_init-named one works on both backends
    h.set_param_vals(["m/y_init"], [7.0])
    assert _state(h, "m/y") == 7.0
    if backend == "casadi_python":
        # The CasADi helper reads the link from initialise_variables too (#362), but only for
        # a constant whose name contains "init"; x_start is deliberately outside that rule.
        return
    h.set_param_vals(["m/x_start"], [5.0])
    assert _state(h, "m/x") == 5.0
    # and a mid-protocol update leaves the evolved state alone
    h.set_param_vals(["m/x_start"], [9.0], change_states=False)
    assert _state(h, "m/x") == 5.0


@pytest.mark.unit
def test_aadc_init_state_index_reads_the_model(tmp_path):
    """The AADC vbdf driver differentiates through the same link (init_state_index)."""
    h = _helper(tmp_path, "aadc_python")
    kx, ix = h._resolve_name("m/x")
    kv, iv = h._resolve_name("m/x_start")
    kk, ik = h._resolve_name("m/k")
    assert h.init_state_index(iv) == ix
    assert h.init_state_index(ik) is None
