"""Every AADC gradient method refuses a protocol with several sub-experiments (#258).

Only the standard tape used to refuse. bdf_newton and both semi_implicit_signed strategies read
the first segment's observables and weights only, so on a two-sub-experiment protocol they
returned the cost of sub-experiment 0 alone (measured on Lotka-Volterra: 44.95 against the
forward cost 90.82) and its gradient, with no error."""
import json
import os

import numpy as np
import pytest

from libcuflynx.param_id import aadc_backend


@pytest.mark.unit
@pytest.mark.parametrize("protocol_info", [
    {"num_experiments": 1, "num_sub_per_exp": [2], "cost_experiment_idxs": [0]},
    {"num_experiments": 2, "num_sub_per_exp": [1, 1], "cost_experiment_idxs": [0, 1]},
])
def test_multi_segment_protocols_are_refused(protocol_info):
    with pytest.raises(NotImplementedError, match="single straight-line segment"):
        aadc_backend.refuse_multi_segment_protocol(protocol_info)


@pytest.mark.unit
@pytest.mark.parametrize("protocol_info", [
    None,
    {"num_experiments": 1, "num_sub_per_exp": [1], "cost_experiment_idxs": [0]},
    # a second experiment that only predictions use is not part of the cost
    {"num_experiments": 2, "num_sub_per_exp": [1, 1], "cost_experiment_idxs": [0]},
    # a hand-built protocol carrying only the weights
    {"scaled_weight_const_from_exp_sub": [[np.ones(1)]]},
])
def test_single_segment_protocols_pass(protocol_info):
    aadc_backend.refuse_multi_segment_protocol(protocol_info)


def _two_sub_obs(resources_dir, out_dir):
    with open(os.path.join(resources_dir, "Lotka_Volterra_obs_data.json")) as f:
        doc = json.load(f)
    items = []
    for sub in (0, 1):
        for item in doc["data_items"]:
            item = dict(item, subexperiment_idx=sub,
                        data_item_name=f"{item['data_item_name']}_s{sub}")
            items.append(item)
    doc["data_items"] = items
    doc["protocol_info"] = {"pre_times": [0.0], "sim_times": [[2.5, 2.5]], "params_to_change": {}}
    os.makedirs(os.path.join(out_dir, "obs_data"), exist_ok=True)
    path = os.path.join(out_dir, "obs_data", "Lotka_Volterra_obs_data.json")
    with open(path, "w") as f:
        json.dump(doc, f)
    return path


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("solver_info", [
    {"method": "rk4"},
    {"method": "bdf_newton", "max_step": 0.01},
    {"method": "semi_implicit_signed", "gradient_strategy": "tape", "max_step": 0.01},
    {"method": "semi_implicit_signed", "gradient_strategy": "kernel", "max_step": 0.01},
], ids=["rk4", "bdf_newton", "signed-tape", "signed-kernel"])
def test_every_aadc_method_refuses_a_two_sub_protocol(
        solver_info, aadc_licensed, base_user_inputs, resources_dir, temp_output_dir,
        temp_generated_models_dir):
    from test_param_id import _aadc_lotka_volterra_config, _init_aadc_param_id

    config = _aadc_lotka_volterra_config(base_user_inputs, resources_dir, temp_output_dir,
                                         temp_generated_models_dir)
    config["solver_info"] = dict(solver_info)
    config["param_id_obs_path"] = _two_sub_obs(resources_dir, temp_output_dir)
    inner = _init_aadc_param_id(config, resources_dir)
    p0 = np.asarray(inner.param_init, dtype=float)
    with pytest.raises(NotImplementedError, match="single straight-line segment"):
        inner.get_cost_aadc(p0)
    with pytest.raises(NotImplementedError, match="single straight-line segment"):
        inner.get_gradient(p0)
