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
    # the stubbed parameters file holds the run's name, so a test can tell which run wrote it
    monkeypatch.setattr(default_set, 'write_calibrated_parameters_to',
                        lambda wf, run_dir, path, module_library_dirs=None:
                        _write(path, json.dumps(run_dir)))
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


def test_moving_a_box_on_the_chart_does_not_make_the_set_stale(model):
    """CUFLynx keeps the chart's layout in <workflow>.layout.json beside the workflow: drawing,
    not an input."""
    write_default_set(model, 'run')
    layout = model.replace('.json', '.layout.json')
    _write(layout, '{"step": [0, 0]}')
    assert default_set_stale(model) == []
    _write(layout, '{"step": [10, 20]}')
    assert default_set_stale(model) == []
    assert 'm_calibration_workflow.layout.json' not in workflow_inputs(model)


def test_moving_a_box_in_another_workflow_in_the_folder_does_not_make_the_set_stale(model):
    """A folder may hold several workflows, each with its own <workflow>.layout.json: none of
    them is an input of any workflow there."""
    root = os.path.dirname(model)
    _write(os.path.join(root, 'other_workflow.json'), '{}')
    write_default_set(model, 'run')
    other_layout = os.path.join(root, 'other_workflow.layout.json')
    _write(other_layout, '{"step": [0, 0]}')
    assert default_set_stale(model) == []
    _write(other_layout, '{"step": [10, 20]}')
    assert default_set_stale(model) == []
    assert sorted(workflow_inputs(model)) == [
        '../uncalibrated/uncalibrated_parameters.json', 'data/m_obs_data.json',
        'm_calibration_workflow.json', 'other_workflow.json']


@pytest.mark.skipif(os.name == 'nt', reason='POSIX symbolic links and permissions')
def test_a_set_that_is_a_link_is_written_through_to_its_target_keeping_its_mode(model, tmp_path):
    """A file of the set that is a symbolic link stays a link and its target gets the new
    values, written from the target's folder; an existing file keeps its permissions."""
    params, record = default_set_paths(model)
    write_default_set(model, 'run 1')
    elsewhere = tmp_path / 'shared'
    elsewhere.mkdir()
    target = str(elsewhere / 'default_parameters.json')
    os.replace(params, target)
    os.symlink(target, params)
    os.chmod(target, 0o600)
    os.chmod(record, 0o640)
    write_default_set(model, 'run 2')
    assert os.path.islink(params) and os.readlink(params) == target
    assert json.load(open(target)) == 'run 2'
    assert os.stat(target).st_mode & 0o777 == 0o600
    assert os.stat(record).st_mode & 0o777 == 0o640
    assert not [f for d in (str(elsewhere), os.path.dirname(model)) for f in os.listdir(d)
                if f.startswith('.saving-')]


@pytest.mark.skipif(os.name == 'nt' or (hasattr(os, 'geteuid') and os.geteuid() == 0),
                    reason='POSIX permissions, not root')
def test_a_linked_set_whose_target_folder_is_read_only_is_not_saved(model, tmp_path):
    """The folder checked for writing is the target's, not the link's."""
    params, record = default_set_paths(model)
    write_default_set(model, 'run 1')
    elsewhere = tmp_path / 'shared'
    elsewhere.mkdir()
    target = str(elsewhere / 'default_parameters.json')
    os.replace(params, target)
    os.symlink(target, params)
    before = {p: open(p).read() for p in (params, record)}
    os.chmod(elsewhere, 0o555)
    try:
        with pytest.raises(PermissionError) as err:
            write_default_set(model, 'run 2')
    finally:
        os.chmod(elsewhere, 0o755)
    assert str(elsewhere) in str(err.value)
    assert {p: open(p).read() for p in (params, record)} == before


def _unwritable(model, what):
    """Make ``what`` fail; return the path the error must name."""
    params, record = default_set_paths(model)
    root = os.path.dirname(model)
    if what == 'record read-only':
        os.chmod(record, 0o444)
        return record
    if what == 'parameters read-only':
        os.chmod(params, 0o444)
        return params
    if what == 'folder read-only':
        os.chmod(root, 0o555)
        return root
    if what == 'input unreadable':
        path = os.path.join(root, 'data', 'm_obs_data.json')
        os.chmod(path, 0)
        return path
    path = os.path.join(root, 'data', 'gone.json')                     # a dangling link
    os.symlink(os.path.join(root, 'data', 'missing.json'), path)
    return path


@pytest.mark.skipif(os.name == 'nt' or (hasattr(os, 'geteuid') and os.geteuid() == 0),
                    reason='POSIX permissions, not root')
@pytest.mark.parametrize('what', ['record read-only', 'parameters read-only', 'folder read-only',
                                  'input unreadable', 'dangling link'])
def test_a_set_that_cannot_be_saved_leaves_both_files_as_they_were(model, what):
    """Both files are replaced or neither is, and the error names the file: after a failed save
    the old parameters keep their own record, so the set cannot count as current with values
    its record does not belong to."""
    params, record = default_set_paths(model)
    write_default_set(model, 'run 1')
    before = {p: open(p).read() for p in (params, record)}
    _write(os.path.join(os.path.dirname(model), 'data', 'm_obs_data.json'), '{"a": 2}')
    path = _unwritable(model, what)
    try:
        with pytest.raises(OSError) as err:
            write_default_set(model, 'run 2')
    finally:
        os.chmod(os.path.dirname(model), 0o755)
    assert path in str(err.value)
    assert {p: open(p).read() for p in (params, record)} == before
    assert not [f for f in os.listdir(os.path.dirname(model)) if f.startswith('.saving-')]


def test_a_record_that_fails_to_move_puts_the_parameters_back(model, monkeypatch):
    """The parameters are moved into place first; if the record's move then fails, the old
    parameters are put back."""
    params, record = default_set_paths(model)
    write_default_set(model, 'run 1')
    before = {p: open(p).read() for p in (params, record)}
    real_replace = os.replace

    def replace(src, dst):
        if dst == record:
            raise OSError(f'cannot move onto {dst}')
        real_replace(src, dst)

    monkeypatch.setattr(os, 'replace', replace)
    with pytest.raises(OSError, match='default_calibration.json'):
        write_default_set(model, 'run 2')
    assert {p: open(p).read() for p in (params, record)} == before
    assert not [f for f in os.listdir(os.path.dirname(model)) if f.startswith('.saving-')]


def test_a_set_not_written_by_the_workflow_is_stale(model):
    assert default_set_stale(model) == [
        'the parameter set default has no default_calibration.json: it was not written by the '
        'workflow']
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
