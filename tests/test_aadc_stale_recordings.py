"""AADC recordings are replayed only for the constants they were recorded with (#265).

Each AADC recording marks only the calibrated parameters as inputs and captures every other
variable as a float. Recorded once and never invalidated, a recording replayed old values after
one of those changed: bdf_newton's forward solve kept the parameters of its first run (x(2) on
Lotka-Volterra stayed 36.043 after alpha went from 5 to 2; rk4 gives 15.64), the standard tape
kept its first horizon and constants, and the aadc-ode kernel kept its first constants."""
import os
import types

import numpy as np
import pytest

_X = "Lotka_Volterra/x"


@pytest.fixture(scope="module")
def lv_model(tmp_path_factory, aadc_licensed):
    from libcuflynx.utilities.utility_funcs import get_default_inp_data_dict
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture

    resources = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_inputs", "resources"))
    out = str(tmp_path_factory.mktemp("aadc_stale"))
    inp = get_default_inp_data_dict("Lotka_Volterra", "Lotka_Volterra_parameters.json", resources)
    inp.update({"model_type": "aadc_python", "generated_models_dir": out,
                "solver": "aadc_semi_implicit", "solver_info": {"method": "rk4"}})
    assert generate_with_new_architecture(False, inp), "Lotka_Volterra aadc model generation failed"
    return os.path.join(out, "Lotka_Volterra", "Lotka_Volterra.py")


def _helper(model_path, solver_info, sim_time=2.0, **values):
    from libcuflynx.solver_wrappers import get_simulation_helper
    sim = get_simulation_helper(model_path=model_path, solver="aadc_semi_implicit",
                                model_type="aadc_python", dt=0.01, sim_time=sim_time,
                                pre_time=0.0, solver_info=dict(solver_info))
    if values:
        sim.set_param_vals([f"Lotka_Volterra/{k}" for k in values], list(values.values()))
    return sim


def _x_end(sim):
    sim.reset_states()
    sim.run()
    x = float(np.asarray(sim.get_results([_X])[0][0])[-1])
    sim.reset_and_clear()
    return x


@pytest.mark.integration
def test_bdf_newton_forward_follows_a_parameter_change(lv_model):
    solver_info = {"method": "bdf_newton", "max_step": 0.001}
    sim = _helper(lv_model, solver_info, alpha=5.0)
    x5 = _x_end(sim)
    sim.set_param_vals(["Lotka_Volterra/alpha"], [2.0])
    x2 = _x_end(sim)
    fresh = _x_end(_helper(lv_model, solver_info, alpha=2.0))
    assert x2 == pytest.approx(fresh, rel=1e-12)
    assert abs(x2 - x5) > 1.0


def _tape_cost(sim, param="alpha"):
    """The standard tape's J = x(T)^2 and dJ/dp for one AD parameter."""
    kind, idx = sim._resolve_name(f"Lotka_Volterra/{param}")
    assert kind == "var"
    sim._ad_param_names = [f"Lotka_Volterra/{param}"]
    sim._ad_param_var_indices = [idx]
    x_idx = sim._resolve_name(_X)[1]
    return sim.compute_cost_and_gradient_tape(lambda st, p: st[x_idx] * st[x_idx])


@pytest.mark.integration
def test_standard_tape_is_rerecorded_for_new_constants_and_times(lv_model):
    sim = _helper(lv_model, {"method": "rk4"})
    _tape_cost(sim)

    sim.set_param_vals(["Lotka_Volterra/gamma"], [2.0])        # a non-AD constant
    cost, grad = _tape_cost(sim)
    fresh_cost, fresh_grad = _tape_cost(_helper(lv_model, {"method": "rk4"}, gamma=2.0))
    assert cost == pytest.approx(fresh_cost, rel=1e-12)
    assert grad == pytest.approx(fresh_grad, rel=1e-12)

    sim.update_times(sim.dt, 0.0, 1.0, 0.0)                    # another horizon
    cost, _ = _tape_cost(sim)
    fresh_cost, _ = _tape_cost(_helper(lv_model, {"method": "rk4"}, sim_time=1.0, gamma=2.0))
    assert cost == pytest.approx(fresh_cost, rel=1e-12)


def _pid(sim, param="alpha"):
    return types.SimpleNamespace(
        sim_helper=sim, param_id_info={"param_names": [f"Lotka_Volterra/{param}"]},
        obs_info={"ground_truth_const": [0.0], "std_const_vec": [1.0], "operations": ["mean"],
                  "operands": [_X], "data_types": ["constant"]},
        protocol_info=None, cost_type=["gaussian_MLE"])


@pytest.mark.integration
@pytest.mark.parametrize("solver_info", [
    {"method": "bdf_newton", "max_step": 0.01},
    {"method": "semi_implicit_signed", "gradient_strategy": "kernel", "max_step": 0.01},
], ids=["bdf_newton", "signed-kernel"])
def test_gradient_recordings_follow_a_constant_change(lv_model, solver_info):
    if solver_info.get("gradient_strategy") == "kernel":
        pytest.importorskip("aadc_ode")
    from libcuflynx.param_id import aadc_backend

    sim = _helper(lv_model, solver_info)
    # a forward run first: bdf_newton used to keep the kernel it recorded here, with no AD
    # parameter, and then fail with IndexError in the gradient
    sim.run()
    sim.reset_and_clear()
    pid = _pid(sim)
    aadc_backend.cost_and_grad(pid, [5.0])
    sim.set_param_vals(["Lotka_Volterra/gamma"], [2.0])
    cost, grad = aadc_backend.cost_and_grad(pid, [5.0])

    fresh = _pid(_helper(lv_model, solver_info, gamma=2.0))
    fresh_cost, fresh_grad = aadc_backend.cost_and_grad(fresh, [5.0])
    assert cost == pytest.approx(fresh_cost, rel=1e-10)
    assert grad == pytest.approx(fresh_grad, rel=1e-8)
