"""implicit_euler_ift raises when its Levenberg-Marquardt solve stops short of a step (#348).

On 3compartment from cold initial values, aadc.least_squares stops on xtol (status 3) at the
first step while a valve state's residual is ~100 % of its scale. The run used to complete with
a smooth, wrong trace (u_lv mean -42 %, max -57 % against Radau at rtol 1e-9, sim_time 0.2 s,
dt 1e-3), and the method is AD-suitable, so a calibration would converge onto it."""
import os

import numpy as np
import pytest


@pytest.fixture(scope="module")
def aadc_3compartment(tmp_path_factory, aadc_licensed):
    from libcuflynx.utilities.utility_funcs import get_default_inp_data_dict
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture

    resources = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_inputs", "resources"))
    out = str(tmp_path_factory.mktemp("ift_3compartment"))
    inp = get_default_inp_data_dict("3compartment", "3compartment_parameters.json", resources)
    inp.update({"model_type": "aadc_python", "generated_models_dir": out,
                "solver": "aadc_semi_implicit", "solver_info": {"method": "implicit_euler_ift"}})
    assert generate_with_new_architecture(False, inp), "3compartment aadc model generation failed"
    return os.path.join(out, "3compartment", "3compartment.py")


def _helper(model_path):
    from libcuflynx.solver_wrappers import get_simulation_helper
    return get_simulation_helper(model_path=model_path, solver="aadc_semi_implicit",
                                 model_type="aadc_python", dt=0.001, sim_time=0.005,
                                 pre_time=0.0, solver_info={"method": "implicit_euler_ift"})


@pytest.mark.integration
def test_forward_solve_raises_on_an_unsolved_step(aadc_3compartment):
    sim = _helper(aadc_3compartment)
    with pytest.raises(RuntimeError, match="implicit_euler_ift did not solve step 0"):
        sim.run()


@pytest.mark.integration
def test_tape_raises_on_an_unsolved_step(aadc_3compartment):
    sim = _helper(aadc_3compartment)
    kind, idx = sim._resolve_name("aortic_root/C")
    assert kind == "var"
    sim._ad_param_names = ["aortic_root/C"]
    sim._ad_param_var_indices = [idx]
    with pytest.raises(RuntimeError, match="implicit_euler_ift did not solve step 0"):
        sim.compute_cost_and_gradient_tape(lambda st, p: st[0] * st[0])


@pytest.mark.unit
def test_a_solved_step_passes():
    """The check accepts a point that solves the implicit Euler equation, and names the state
    that does not."""
    import types
    from libcuflynx.solver_wrappers.aadc_python_solver_helper import SimulationHelper

    helper = SimulationHelper.__new__(SimulationHelper)
    helper.STATE_COUNT = 2
    helper.model = types.SimpleNamespace(
        STATE_INFO=[{"name": "a"}, {"name": "b"}],
        compute_rates=lambda t, y, r, v: r.__setitem__(slice(None), [-y[0], -10.0 * y[1]]))
    dt, y_n = 0.1, [1.0, 2.0]
    solved = types.SimpleNamespace(x=[1.0 / 1.1, 2.0 / 2.0], status=1)
    helper._check_implicit_euler_step(solved, y_n, [], 0.0, dt, 0)
    unsolved = types.SimpleNamespace(x=[1.0 / 1.1, 1.5], status=3)
    with pytest.raises(RuntimeError, match="state 'b'"):
        helper._check_implicit_euler_step(unsolved, y_n, [], 0.0, dt, 0)
