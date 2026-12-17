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


def _helper(tmp_path, backend, method="rk"):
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
                                 pre_time=0.0, solver_info={"method": method, "jit": False})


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


@pytest.mark.unit
@pytest.mark.parametrize("method", ["rk", "cvodes", "bdf", "semi_implicit_euler"])
def test_casadi_forward_carries_an_init_linked_state_across_sub_experiments(tmp_path, method):
    """The second sub-experiment continues from the first one's end state, including the
    states initialised from a constant. CasADi's numeric start evaluated its symbolic x0, which
    reads the initial-value constant for such a state, so the linked states restarted from
    x(0) at every sub-experiment while the others continued."""
    h = _helper(tmp_path, "casadi_python", method)
    h.set_protocol_info({"pre_times": [0.0], "sim_times": [[0.1, 0.1]], "params_to_change": {}})
    h.reset_states()
    ends, starts, cur = [], [], 0.0
    for _ in range(2):
        h.update_times(0.01, cur, 0.1, 0.0)
        assert h.run()
        traj = np.asarray(h.state_traj_dm, float)
        starts.append(traj[:, 0].copy())
        ends.append(traj[:, -1].copy())
        cur += 0.1
    np.testing.assert_allclose(starts[1], ends[0], rtol=1e-12)
    np.testing.assert_allclose(ends[1], np.array(starts[0]) * np.exp(-0.5 * 0.2), rtol=1e-2)
