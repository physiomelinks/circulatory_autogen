"""AADC gradients on a model whose rates depend on the variable of integration (#359).

The semi_implicit_signed tape recorded compute_rates at t = 0 on every sub-step while its forward
twin passes the real time, so on a non-autonomous model the cost and the gradient were of a
system frozen at t = 0. bdf_newton's Jacobian kernel and the aadc-ode kernel have no time input
at all. The tape now passes the time; the two kernels refuse such a model."""
import os
import shutil
import types

import numpy as np
import pytest

_X = "Lotka_Volterra/x"
_FORCING = " + 3.0 * voi"


@pytest.fixture(scope="module")
def lv_models(tmp_path_factory, aadc_licensed):
    """The generated aadc Lotka-Volterra model, and a copy with a forcing term in t."""
    from libcuflynx.utilities.utility_funcs import get_default_inp_data_dict
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture

    resources = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_inputs", "resources"))
    out = str(tmp_path_factory.mktemp("aadc_time"))
    inp = get_default_inp_data_dict("Lotka_Volterra", "Lotka_Volterra_parameters.json", resources)
    inp.update({"model_type": "aadc_python", "generated_models_dir": out,
                "solver": "aadc_semi_implicit", "solver_info": {"method": "rk4"}})
    assert generate_with_new_architecture(False, inp), "Lotka_Volterra aadc model generation failed"
    model_dir = os.path.join(out, "Lotka_Volterra")
    forced_dir = os.path.join(out, "forced")
    shutil.copytree(model_dir, forced_dir)
    path = os.path.join(forced_dir, "Lotka_Volterra.py")
    with open(path) as f:
        source = f.read()
    rate_x = next(line for line in source.splitlines()
                  if line.strip().startswith("rate.lotka_volterra_module_x ="))
    with open(path, "w") as f:
        f.write(source.replace(rate_x, rate_x + _FORCING))
    return os.path.join(model_dir, "Lotka_Volterra.py"), path


def _pid(model_path, solver_info):
    from libcuflynx.solver_wrappers import get_simulation_helper
    sim = get_simulation_helper(model_path=model_path, solver="aadc_semi_implicit",
                                model_type="aadc_python", dt=0.01, sim_time=2.0, pre_time=0.0,
                                solver_info=dict(solver_info))
    pid = types.SimpleNamespace(
        sim_helper=sim, param_id_info={"param_names": ["Lotka_Volterra/alpha"]},
        obs_info={"ground_truth_const": [0.0], "std_const_vec": [1.0], "operations": ["mean"],
                  "operands": [_X], "data_types": ["constant"]},
        protocol_info=None, cost_type=["gaussian_MLE"])
    return pid, sim


@pytest.mark.unit
def test_rates_depend_on_time_detects_a_forcing_term():
    from libcuflynx.solver_wrappers.aadc_python_solver_helper import rates_depend_on_time

    def autonomous(voi, states, rates, variables):
        rates[0] = -states[0]

    def forced(voi, states, rates, variables):
        rates[0] = -states[0] + 0.5 * voi

    assert not rates_depend_on_time(types.SimpleNamespace(compute_rates=autonomous), [1.0], [])
    assert rates_depend_on_time(types.SimpleNamespace(compute_rates=forced), [1.0], [])


@pytest.mark.integration
def test_signed_tape_integrates_the_forced_model(lv_models):
    """The tape's cost is the forward twin's cost on the forced model, and is not the
    autonomous model's."""
    from libcuflynx.param_id import aadc_backend

    plain, forced = lv_models
    solver_info = {"method": "semi_implicit_signed", "gradient_strategy": "tape", "max_step": 0.01}
    costs = {}
    for label, path in (("plain", plain), ("forced", forced)):
        pid, sim = _pid(path, solver_info)
        tape_cost, _ = aadc_backend.cost_and_grad(pid, [5.0])
        sim.set_param_vals(["Lotka_Volterra/alpha"], [5.0])
        sim.reset_states()
        sim.run()
        x = np.asarray(sim.get_results([_X])[0][0], dtype=float)
        # the tape's mean runs over the sim_time samples, after each step: x[1:]
        forward_cost = 0.5 * float(np.mean(x[1:])) ** 2
        # (the tape and its twin bump the Jacobian diagonal by different FD steps: ~3e-9)
        assert tape_cost == pytest.approx(forward_cost, rel=1e-7), label
        costs[label] = tape_cost
    assert abs(costs["forced"] - costs["plain"]) > 1e-3 * costs["plain"]


@pytest.mark.integration
@pytest.mark.parametrize("solver_info", [
    {"method": "bdf_newton", "max_step": 0.01},
    {"method": "semi_implicit_signed", "gradient_strategy": "kernel", "max_step": 0.01},
], ids=["bdf_newton", "signed-kernel"])
def test_kernels_without_a_time_input_refuse_the_forced_model(lv_models, solver_info):
    if solver_info.get("gradient_strategy") == "kernel":
        pytest.importorskip("aadc_ode")
    from libcuflynx.param_id import aadc_backend

    plain, forced = lv_models
    pid, _ = _pid(plain, solver_info)
    cost, grad = aadc_backend.cost_and_grad(pid, [5.0])
    assert np.isfinite(cost) and np.all(np.isfinite(grad))

    pid, sim = _pid(forced, solver_info)
    with pytest.raises(NotImplementedError, match="depend on the variable of integration"):
        aadc_backend.cost_and_grad(pid, [5.0])
    if solver_info["method"] == "bdf_newton":
        with pytest.raises(NotImplementedError, match="depend on the variable of integration"):
            sim.run()
