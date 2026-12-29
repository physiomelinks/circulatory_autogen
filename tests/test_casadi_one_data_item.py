"""CasADi with one constant data_item gives its best-fit constants as an array, as the numpy
path does, so a calibration writes its error vectors and plot_outputs draws the reconstruction
page (#1058).

Model: ``Simple_ODE_Benchmark`` (``dx/dt = -x + p``, ``dy/dt = -3y + q``), its obs_data cut to
the one item ``benchmark/x``.
"""
import json
import os

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from libcuflynx.param_id.paramID import CVS0DParamID
from libcuflynx.param_id.plot_outputs import ERROR_VEC_FILES
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser

@pytest.fixture
def config(base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir):
    pytest.importorskip("casadi")
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from libcuflynx.utilities.mpi_utils import get_MPI
    comm = get_MPI().COMM_WORLD
    with open(os.path.join(resources_dir, "Simple_ODE_Benchmark_obs_data.json")) as f:
        obs_data = json.load(f)
    obs_data["data_items"] = obs_data["data_items"][:1]
    obs_path = os.path.join(temp_output_dir, "Simple_ODE_Benchmark_one_item_obs_data.json")
    if comm.Get_rank() == 0:
        os.makedirs(temp_output_dir, exist_ok=True)
        with open(obs_path, "w") as f:
            json.dump(obs_data, f)
    comm.Barrier()
    config = base_user_inputs.copy()
    config.update({
        "file_prefix": "Simple_ODE_Benchmark",
        "input_param_file": "Simple_ODE_Benchmark_parameters.json",
        "model_type": "casadi_python", "solver": "casadi_integrator",
        "solver_info": {"method": "bdf"},
        "param_id_method": "genetic_algorithm", "do_ad": False,
        "pre_time": 0.0, "sim_time": 8.0, "dt": 0.05, "DEBUG": True,
        "debug_optimiser_options": {"num_calls_to_function": 30, "cost_type": "gaussian_MLE"},
        "do_uq": False, "do_ia": False, "plot_predictions": False,
        "param_id_obs_path": obs_path,
        "params_for_id_path": os.path.join(resources_dir,
                                           "Simple_ODE_Benchmark_params_for_id.json"),
        "param_id_output_dir": temp_output_dir,
        "resources_dir": resources_dir,
        "generated_models_dir": temp_generated_models_dir,
    })
    config = YamlFileParser().parse_user_inputs_file(
        config, obs_path_needed=True, do_generation_with_fit_parameters=False)
    if comm.Get_rank() == 0:
        assert generate_with_new_architecture(False, config), "benchmark generation failed"
    comm.Barrier()
    return config


@pytest.mark.integration
@pytest.mark.mpi
def test_one_data_item_writes_its_errors_and_plots(config):
    pid = CVS0DParamID.init_from_dict(config)
    try:
        pid.run()
        if pid.rank != 0:
            return
        written = {key: np.load(os.path.join(pid.output_dir, name), allow_pickle=True)
                   for key, name in ERROR_VEC_FILES.items()}
        assert list(written["names"]) == ["x_{SS} (steady_state_avg)"]

        best = np.load(os.path.join(pid.output_dir, "best_param_vals.npy"))
        const = pid.param_id.get_obs_ca(best)[0]["const"]
        assert isinstance(const, np.ndarray) and const.shape == (1,)
        _, operands = pid.param_id.get_cost_and_obs_from_params(best)
        numeric = pid.param_id.get_obs_output_dict(operands[0])["const"]
        np.testing.assert_allclose(const, numeric, rtol=1e-4)
        np.testing.assert_allclose(written["percent_error"], 100 * (numeric - 1.0), rtol=1e-3)

        pid.set_best_param_vals(best)
        pid.simulate_with_best_param_vals()
        pid.plot_outputs()
        drawn = {key: np.load(os.path.join(pid.output_dir, name), allow_pickle=True)
                 for key, name in ERROR_VEC_FILES.items()}
        np.testing.assert_allclose(drawn["percent_error"], written["percent_error"], rtol=1e-6)
    finally:
        pid.close_simulation()
