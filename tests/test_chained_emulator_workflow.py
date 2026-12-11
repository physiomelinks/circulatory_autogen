"""A calibration workflow step on a chained emulator (``emulator_from`` an emulation step whose
obs_data has sub-experiment types) scoring another obs_data: the same types and features at
other values is calibrated on the emulator; a type or feature it was not trained on is
refused when the step starts."""

import copy
import glob
import json
import os

import numpy as np
import pytest

from test_chained_calibration import STEPS_OBS
from test_chained_emulator import _least_squares_fit
from test_subexperiment_samples import STEPS_PARAMS, _config

#: the value of benchmark/p the second obs_data's values are the model's features at
P_TRUE = 3.0
SETTINGS = {'dt': 0.01, 'solver': 'CVODE_myokit', 'solver_info': {'MaximumStep': 0.01},
            'param_id_method': 'CMA-ES',
            'optimiser_options': {'num_calls_to_function': 200, 'max_patience': 60, 'seed': 1,
                                  'cost_type': 'gaussian_MLE'}}
# a linear stand-in fitted on a few runs: accept any R2, and clip the states it predicts
# outside training
EMULATOR = {'num_train_samples': 8, 'random_seed': 1, 'test_fraction': 0.25,
            'min_r2': -1e9, 'out_of_bounds': 'clip'}


def _write(path, doc):
    with open(path, 'w') as f:
        json.dump(doc, f, indent=1)
    return path


def _read(path):
    with open(path) as f:
        return json.load(f)


@pytest.fixture
def chained_workflow(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, monkeypatch):
    """Simple_ODE_Benchmark's CellML, a workflow on it whose emulation step trains a chained
    emulator on the steps obs_data (the least-squares stand-in for autoemulate), and a
    function adding a calibration step on that emulator with another obs_data and running it."""
    from libcuflynx.calibration_workflow import WorkflowBuilder, cellml_model
    from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture

    config = _config(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, STEPS_OBS)
    assert generate_with_new_architecture(False, config)
    cellml, = glob.glob(os.path.join(temp_generated_models_dir, '**',
                                     'Simple_ODE_Benchmark.cellml'), recursive=True)
    monkeypatch.setattr(EmulatorTrainer, 'fit', staticmethod(_least_squares_fit))
    for module in ('emulators.emulator_trainer', 'scripts.train_emulator_run_script'):
        monkeypatch.setattr(f'libcuflynx.{module}.require_autoemulate', lambda: None)

    directory = os.path.join(temp_output_dir, 'workflow')
    os.makedirs(directory, exist_ok=True)
    wf = WorkflowBuilder('chained', target=cellml_model(cellml), directory=directory,
                         settings=SETTINGS)
    wf.add_emulation('emulate', obs_data=STEPS_OBS, params_for_id=STEPS_PARAMS,
                     emulator_settings=EMULATOR)
    out = os.path.join(temp_output_dir, 'run')

    def run(obs_data=None):
        from libcuflynx.calibration_workflow import run_calibration_workflow
        if obs_data is not None:
            wf.add_calibration('fit', obs_data=obs_data, params_for_id=STEPS_PARAMS,
                               emulator_from='emulate', settings={'emulator_settings': EMULATOR})
        wf.write(overwrite=True)
        return run_calibration_workflow(wf.path, output_dir=out, stale_only=True)

    return {'run': run, 'out': out, 'directory': directory, 'config': config}


def _features_at(config, p):
    """The steps obs_data's weighted features of the model (the solver, no emulator) at
    benchmark/p = ``p``, in data_item order."""
    from libcuflynx.param_id.fd_backend import observable_features
    from libcuflynx.param_id.paramID import CVS0DParamID
    pid = CVS0DParamID.init_from_dict(copy.deepcopy(config)).param_id
    return [float(v) for v in observable_features(pid, np.array([p]))]


@pytest.mark.integration
@pytest.mark.one_rank_task
def test_a_step_on_a_chained_emulator_calibrates_to_another_obs_datas_values(
        chained_workflow):
    """The second obs_data has the steps obs_data's types, protocol and features, with the
    model's values at p = 3 (the first has every value 1): the step on the emulator finds
    p = 3, so it scored the second file's values."""
    wf = chained_workflow
    wf['run']()
    emulator_dir = _read(os.path.join(wf['out'], 'emulate', 'step_result.json'))['emulator_dir']
    assert os.path.isfile(os.path.join(emulator_dir, 'chained_emulator.json'))

    doc = _read(STEPS_OBS)
    for item, value in zip(doc['data_items'], _features_at(wf['config'], P_TRUE)):
        item.update(value=value, std=0.01 * max(abs(value), 1.0), weight=2.0)
    second = _write(os.path.join(wf['directory'], 'second_obs_data.json'), doc)
    wf['run'](second)

    fit = _read(os.path.join(wf['out'], 'fit', 'step_result.json'))
    (row,) = fit['calibrated']
    assert row['value'] == pytest.approx(P_TRUE, rel=0.02)


@pytest.mark.integration
@pytest.mark.one_rank_task
@pytest.mark.parametrize('change, message', [
    (lambda d: d['protocol_info']['subexperiment_types'][0].__setitem__(3, 'ramp'),
     r"sub-experiment 3: type 'ramp' is not one of the trained types"),
    (lambda d: d['data_items'][1].update(operation='min'),
     r"data_item 'max y step 1' \(step\): min\(benchmark/y\) .* is not one of the trained "
     r"'step' features"),
])
def test_a_step_on_a_chained_emulator_refuses_what_it_was_not_trained_on(
        chained_workflow, change, message):
    from libcuflynx.calibration_workflow.runner import WorkflowStepError
    wf = chained_workflow
    doc = _read(STEPS_OBS)
    change(doc)
    other = _write(os.path.join(wf['directory'], 'other_obs_data.json'), doc)
    with pytest.raises(WorkflowStepError, match=message):
        wf['run'](other)
