"""A calibration workflow's run as a model's parameter set, and its calibration record
(libcuflynx.calibration_workflow.default_set)."""
import json
import os

import pytest

from libcuflynx.calibration_workflow import (WorkflowError, default_set, default_set_paths,
                                             default_set_stale, read_calibration_record,
                                             run_calibration_workflow, workflow_inputs,
                                             write_default_set)
from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.schemas.validation import SchemaValidationError


def _write(path, text='x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


@pytest.fixture
def model(tmp_path, monkeypatch):
    """parameterisations/{default,uncalibrated}/ of a model; the workflow run is stubbed (the
    real one is test_a_workflow_run_is_written_as_the_default_set)."""
    default = tmp_path / 'parameterisations' / 'default'
    workflow = str(default / 'm_calibration_workflow.json')
    _write(workflow, '{}')
    _write(str(default / 'data' / 'm_obs_data.json'), '{"a": 1}')
    _write(str(default / 'notes.md'))
    _write(str(default / '.hidden'))
    _write(str(default / '.ipynb_checkpoints' / 'notes-checkpoint.ipynb'))
    _write(str(default / 'output' / 'step' / 'result.json'))
    _write(str(tmp_path / 'parameterisations' / 'uncalibrated' /
               'uncalibrated_parameters.json'), '[]')
    monkeypatch.setattr(default_set, 'write_calibrated_parameters_to',
                        lambda wf, run_dir, path, module_library_dirs=None: _write(path, '[]'))
    return workflow


def test_the_inputs_are_the_workflow_folder_and_uncalibrated_but_not_its_outputs(model):
    write_default_set(model, 'run')
    assert sorted(workflow_inputs(model)) == ['../uncalibrated/uncalibrated_parameters.json',
                                              'data/m_obs_data.json', 'm_calibration_workflow.json']


def test_a_written_set_is_current_until_an_input_changes(model):
    params, record = default_set_paths(model)
    assert write_default_set(model, 'run') == params
    assert os.path.basename(record) == 'default_calibration.json'
    assert set(read_calibration_record(record)) == {'date', 'libcuflynx_version', 'inputs'}
    assert default_set_stale(model) == []
    root = os.path.dirname(model)
    _write(os.path.join(root, 'output', 'other.json'))              # a run's result: no input
    _write(os.path.join(root, 'notes.md'), 'more notes')
    _write(os.path.join(root, '.ipynb_checkpoints', 'other.ipynb'))      # an editor's copy
    assert default_set_stale(model) == []
    _write(os.path.join(root, 'data', 'm_obs_data.json'), '{"a": 2}')
    _write(os.path.join(root, '..', 'uncalibrated', 'uncalibrated_parameters.json'), '[1]')
    _write(os.path.join(root, 'data', 'new.json'))
    os.remove(model)
    assert default_set_stale(model) == ['../uncalibrated/uncalibrated_parameters.json changed',
                                        'data/m_obs_data.json changed', 'data/new.json added',
                                        'm_calibration_workflow.json removed']
    write_default_set(model, 'run')
    assert default_set_stale(model) == []


def test_a_set_not_written_by_the_workflow_is_stale(model):
    assert default_set_stale(model) == [
        'default has no default_calibration.json: it was not written by the workflow']
    _write(default_set_paths(model)[1], json.dumps({'date': '2026-12-27', 'passed': True}))
    assert default_set_stale(model) == [
        'default_calibration.json records no inputs: it was not written by the workflow']


def test_a_record_that_is_not_a_calibration_record_is_refused(model):
    _write(default_set_paths(model)[1], json.dumps({'date': '2026-12-27', 'inputs': {'a': 'b'}}))
    with pytest.raises(SchemaValidationError, match='calibration record'):
        default_set_stale(model)


def test_other_input_folders_and_parameterisations_may_be_named(model):
    root = os.path.dirname(model)
    _write(os.path.join(root, '..', 'shared', 'k.json'))
    write_default_set(model, 'run', parameterisation='fit', extra_input_dirs=('../shared',))
    assert os.path.isfile(os.path.join(root, 'fit_parameters.json'))
    assert sorted(read_calibration_record(os.path.join(root, 'fit_calibration.json'))['inputs']) \
        == ['../shared/k.json', 'data/m_obs_data.json', 'm_calibration_workflow.json']
    assert default_set_stale(model, 'fit', extra_input_dirs=('../shared',)) == []
    # the default set's files are inputs of another set
    _write(os.path.join(root, 'default_parameters.json'))
    assert default_set_stale(model, 'fit', extra_input_dirs=('../shared',)) == [
        'default_parameters.json added']


@pytest.mark.integration
def test_a_workflow_run_is_written_as_the_default_set(tmp_path):
    library = build_workflow_library(str(tmp_path / 'library'))
    workflow, out = library['chain_array'], str(tmp_path / 'run')
    params, record = default_set_paths(workflow)
    run_calibration_workflow(workflow, output_dir=out, only='a-alone')
    with pytest.raises(WorkflowError, match=r"steps \['chain'\] have no current result"):
        write_default_set(workflow, out)
    assert not os.path.exists(params) and not os.path.exists(record)
    run_calibration_workflow(workflow, output_dir=out, from_step='chain')
    assert write_default_set(workflow, out) == params
    with open(params) as f:
        assert 'value' in json.load(f)['A']['p']
    assert 'chain_array.json' in read_calibration_record(record)['inputs']
    assert default_set_stale(workflow) == []
