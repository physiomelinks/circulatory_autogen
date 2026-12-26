"""A recorded series in the figures and the error vectors (param_id/plot_outputs.py): sample k is
at k * obs_dt from its sub-experiment's start, as the cost places it, also when the data cover
less than the run and obs_dt differs from dt (#1070).

Model: ``Simple_ODE_Benchmark`` (``dx/dt = -x + p``), run 2 s at dt 0.05; the data are its own x
every 0.1 s over the first 1 s, so the fit at the model's parameters is exact.
"""
import json
import os

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from libcuflynx.param_id.paramID import CVS0DParamID
from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser

DT, SIM_TIME, OBS_DT, N_OBS = 0.05, 2.0, 0.1, 11


def _config(base_user_inputs, resources_dir, out, models, obs_path):
    config = base_user_inputs.copy()
    config.update({
        "file_prefix": "Simple_ODE_Benchmark",
        "input_param_file": "Simple_ODE_Benchmark_parameters.json",
        "model_type": "cellml", "solver": "CVODE_myokit", "param_id_method": "genetic_algorithm",
        "pre_time": 0.0, "sim_time": SIM_TIME, "dt": DT, "DEBUG": True,
        "debug_optimiser_options": {"num_calls_to_function": 10, "cost_type": "gaussian_MLE"},
        "do_uq": False, "do_ia": False, "plot_predictions": False,
        "solver_info": {"MaximumStep": 0.01, "rtol": 1e-10, "atol": 1e-12},
        "param_id_obs_path": obs_path,
        "params_for_id_path": os.path.join(resources_dir, "Simple_ODE_Benchmark_params_for_id.json"),
        "param_id_output_dir": out, "resources_dir": resources_dir, "generated_models_dir": models,
    })
    return YamlFileParser().parse_user_inputs_file(
        config, obs_path_needed=True, do_generation_with_fit_parameters=False)


@pytest.mark.integration
def test_a_series_shorter_than_the_run_is_drawn_and_scored_at_its_own_times(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir, tmp_path,
        monkeypatch):
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from libcuflynx.solver_wrappers import get_simulation_helper
    config = _config(base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
                     os.path.join(resources_dir, "Simple_ODE_Benchmark_obs_data.json"))
    assert generate_with_new_architecture(False, config)
    model = os.path.join(temp_generated_models_dir, "Simple_ODE_Benchmark", "Simple_ODE_Benchmark.cellml")
    helper = get_simulation_helper(model, "CVODE_myokit", "cellml", DT,
                                   SIM_TIME, config["solver_info"], pre_time=0.0)
    assert helper.run()
    x = np.asarray(helper.get_results(["benchmark/x"], flatten=True)[0])
    recorded = x[::round(OBS_DT / DT)][:N_OBS]
    model_params = np.asarray(helper.get_init_param_vals(["benchmark/p", "benchmark/q"]), dtype=float)

    obs = json.load(open(os.path.join(resources_dir, "Simple_ODE_Benchmark_obs_data.json")))
    obs["protocol_info"]["sim_times"] = [[SIM_TIME]]
    obs["data_items"] = [{
        "data_item_name": "benchmark/x_series", "trace_name_for_plotting": "x",
        "data_type": "series", "operation": None, "operands": ["benchmark/x"],
        "unit": "dimensionless", "cost_type": "gaussian_MLE", "weight": 1.0,
        "value": recorded.tolist(), "std": [0.1] * N_OBS, "obs_dt": OBS_DT,
        "experiment_idx": 0, "subexperiment_idx": 0}]
    obs_path = str(tmp_path / "obs_data.json")
    json.dump(obs, open(obs_path, "w"))

    drawn = []
    real_plot = matplotlib.axes.Axes.plot

    def recording_plot(self, *args, **kwargs):
        if len(args) >= 3 and args[2] == "k--":
            drawn.append((np.asarray(args[0]), np.asarray(args[1])))
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", recording_plot)
    pid = CVS0DParamID.init_from_dict(_config(base_user_inputs, resources_dir, temp_output_dir,
                                              temp_generated_models_dir, obs_path))
    try:
        pid.set_best_param_vals(model_params)
        ParamIDPlotOutputs(pid).plot_outputs()
        [(t_drawn, values)] = drawn
        np.testing.assert_allclose(t_drawn, np.arange(N_OBS) * OBS_DT, atol=1e-12)
        np.testing.assert_allclose(values, recorded)
        errors = np.load(os.path.join(pid.output_dir, "percent_error_vec.npy"))
        assert errors[0] < 1e-6, errors
    finally:
        pid.close_simulation()
