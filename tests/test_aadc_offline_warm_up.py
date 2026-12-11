"""offline_pre_time with the AADC gradient (#267), and the warm-up surviving reset_and_clear.

Measured on Lotka-Volterra (offline_pre_time 1.3 s, sim_time 5 s) before the fix:
  * the python and AADC helpers dropped the warm-up after the first evaluation: ProtocolExecutor
    calls reset_and_clear after every experiment and _init_state rebuilt the reset state from
    the model's initial values (cost 18.8973 on the first evaluation, 18.8920 = cold after);
  * the AADC gradient integrated the warm-up's horizon (130 steps, not 500), because it read
    the times off the helper, which the warm-up had left there;
  * the standard tape seeded from the cold initial values while the forward cost started warm.
"""
import json
import os

import numpy as np
import pytest

from test_param_id import _aadc_lotka_volterra_config, _init_aadc_param_id


def _obs(resources_dir, out_dir, offline_pre_time):
    with open(os.path.join(resources_dir, "Lotka_Volterra_obs_data.json")) as f:
        doc = json.load(f)
    doc["protocol_info"] = {"pre_times": [0.0], "sim_times": [[5.0]], "params_to_change": {},
                            "offline_pre_time": offline_pre_time}
    os.makedirs(os.path.join(out_dir, "obs_data"), exist_ok=True)
    path = os.path.join(out_dir, "obs_data", "Lotka_Volterra_obs_data.json")
    with open(path, "w") as f:
        json.dump(doc, f)
    return path


def _param_id(base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
              **overrides):
    config = _aadc_lotka_volterra_config(base_user_inputs, resources_dir, temp_output_dir,
                                         temp_generated_models_dir)
    config["param_id_obs_path"] = _obs(resources_dir, temp_output_dir, 1.3)
    config.update(overrides)
    return _init_aadc_param_id(config, resources_dir)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["aadc_python", "python", "casadi_python"])
def test_offline_warm_up_survives_every_evaluation(
        backend, aadc_licensed, base_user_inputs, resources_dir, temp_output_dir,
        temp_generated_models_dir):
    overrides = {}
    if backend == "python":
        overrides = {"model_type": "python", "solver": "solve_ivp", "do_ad": False,
                     "solver_info": {"method": "RK45", "rtol": 1e-9, "atol": 1e-9}}
    elif backend == "casadi_python":
        pytest.importorskip("casadi")
        overrides = {"model_type": "casadi_python", "solver": "casadi_integrator",
                     "do_ad": False, "solver_info": {"method": "cvodes", "rtol": 1e-9,
                                                     "atol": 1e-9}}
    inner = _param_id(base_user_inputs, resources_dir, temp_output_dir,
                      temp_generated_models_dir, **overrides)
    warm = list(inner.sim_helper.default_state_inits)
    p0 = np.asarray(inner.param_init, dtype=float)
    first = float(inner.get_cost_from_params(p0))
    second = float(inner.get_cost_from_params(p0))
    assert second == pytest.approx(first, rel=1e-12)
    assert np.allclose(inner.sim_helper.default_state_inits, warm, rtol=1e-12)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("solver_info", [
    {"method": "rk4"},
    {"method": "semi_implicit"},
    {"method": "semi_implicit_signed", "gradient_strategy": "tape", "max_step": 0.01},
    {"method": "semi_implicit_signed", "gradient_strategy": "kernel", "max_step": 0.01},
], ids=["rk4", "semi_implicit", "signed-tape", "signed-kernel"])
def test_aadc_cost_is_the_forward_cost_after_an_offline_warm_up(
        solver_info, aadc_licensed, base_user_inputs, resources_dir, temp_output_dir,
        temp_generated_models_dir):
    if solver_info.get("gradient_strategy") == "kernel":
        pytest.importorskip("aadc_ode")
    inner = _param_id(base_user_inputs, resources_dir, temp_output_dir,
                      temp_generated_models_dir, solver_info=dict(solver_info))
    p0 = np.asarray(inner.param_init, dtype=float)
    for _ in range(2):  # and again, after a forward evaluation reset the helper
        tape = float(inner.get_cost_aadc(p0))
        forward = float(inner.get_cost_from_params(p0))
        assert tape == pytest.approx(forward, rel=1e-8)

    if solver_info["method"] == "rk4":
        # the gradient is that of the warm-started cost
        grad = np.asarray(inner.get_gradient(p0), dtype=float).flatten()
        for j in range(len(p0)):
            up, down = p0.copy(), p0.copy()
            up[j] += 1e-6
            down[j] -= 1e-6
            fd = (float(inner.get_cost(up)) - float(inner.get_cost(down))) / 2e-6
            assert grad[j] == pytest.approx(fd, rel=1e-3, abs=1e-6)


@pytest.mark.integration
@pytest.mark.slow
def test_tape_follows_a_calibrated_init_parameter(
        aadc_licensed, base_user_inputs, resources_dir, temp_output_dir,
        temp_generated_models_dir):
    """The standard tape seeds a calibrated <state>_init parameter's state from its input.

    initialise_variables assigns the literal default to q_lv_init before copying it into q_lv,
    so seeding through it left the tape blind to q_lv_init: tape cost unchanged by it, gradient
    0, while the forward cost moves (finite difference ~7.6e6 on this config)."""
    from test_param_id import _aadc_3compartment_config

    inner = _init_aadc_param_id(
        _aadc_3compartment_config(base_user_inputs, resources_dir, temp_output_dir,
                                  temp_generated_models_dir), resources_dir)
    names = [n[0] if isinstance(n, (list, tuple)) else n
             for n in inner.param_id_info["param_names"]]
    j = names.index("global/q_lv_init")
    p0 = np.asarray(inner.param_init, dtype=float)
    up = p0.copy()
    up[j] *= 1.05
    for p in (p0, up):
        assert float(inner.get_cost_aadc(p)) == pytest.approx(
            float(inner.get_cost_from_params(p)), rel=1e-6)
    grad = np.asarray(inner.get_gradient(p0), dtype=float).flatten()
    step = 1e-6 * abs(p0[j])
    lo, hi = p0.copy(), p0.copy()
    lo[j] -= step
    hi[j] += step
    fd = (float(inner.get_cost_from_params(hi)) - float(inner.get_cost_from_params(lo))) / (2 * step)
    assert abs(fd) > 0
    assert grad[j] == pytest.approx(fd, rel=1e-3)
