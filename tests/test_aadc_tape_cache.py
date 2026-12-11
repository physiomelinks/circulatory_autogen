"""The tape gradient strategy's tape cache (#748): a tape is replayed only for the study it
records, and nothing is written to disk."""
import os
import types

import numpy as np
import pytest

_PNAME = "q_lv_us"
_SNAME = "q_lv"


@pytest.fixture(scope="module")
def aadc_model(tmp_path_factory, aadc_licensed):
    from libcuflynx.utilities.utility_funcs import get_default_inp_data_dict
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture

    resources = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests", "test_inputs", "resources"))
    out = str(tmp_path_factory.mktemp("aadc_tape_cache"))
    inp = get_default_inp_data_dict("3compartment", "3compartment_parameters.json", resources)
    inp.update({"model_type": "aadc_python", "generated_models_dir": out,
                "solver": "aadc_semi_implicit", "solver_info": {"method": "semi_implicit_signed"}})
    assert generate_with_new_architecture(False, inp), "3compartment aadc model generation failed"
    return os.path.join(out, "3compartment", "3compartment.py")


def _pid(model_path, ground_truth):
    """A minimal param-id object whose cost_and_grad takes the tape strategy."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    sim = get_simulation_helper(
        model_path=model_path, solver="aadc_semi_implicit", model_type="aadc_python",
        dt=0.01, sim_time=0.1, pre_time=0.0,
        solver_info={"method": "semi_implicit_signed", "gradient_strategy": "tape",
                     "max_step": 0.001})
    sim.run()
    pid = types.SimpleNamespace(
        sim_helper=sim, param_id_info={"param_names": [_PNAME]},
        obs_info={"ground_truth_const": [ground_truth], "std_const_vec": [1.0],
                  "operations": ["mean"], "operands": [_SNAME], "data_types": ["constant"]},
        protocol_info=None, cost_type=["gaussian_MLE"])
    p0 = float(sim._numeric_variables_all[sim._resolve_name(_PNAME)[1]])
    return pid, p0


@pytest.mark.integration
def test_each_study_on_a_model_gets_its_own_tape(aadc_model):
    from libcuflynx.param_id import aadc_backend

    aadc_backend._tape_cache.clear()
    pid, p0 = _pid(aadc_model, 0.0)
    cost = aadc_backend.cost_and_grad(pid, [p0])[0]
    # cost = 0.5 * ((mean - gt) / std)^2 for one MLE item, so a second study with another
    # ground truth on the same model has a cost of its own
    q_mean = np.sqrt(2.0 * cost)
    other, p0 = _pid(aadc_model, q_mean)
    assert aadc_backend.cost_and_grad(other, [p0])[0] == pytest.approx(0.0, abs=1e-12 + 1e-9 * cost)
    assert len(aadc_backend._tape_cache) == 2

    # the same study again replays its tape rather than recording another
    again, p0 = _pid(aadc_model, 0.0)
    assert aadc_backend.cost_and_grad(again, [p0])[0] == pytest.approx(cost, rel=1e-12)
    assert len(aadc_backend._tape_cache) == 2
    assert not os.path.exists(os.path.join(os.path.dirname(aadc_model), ".aadc_tape_cache"))
