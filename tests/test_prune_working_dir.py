"""Listing a working dir's runs and pruning the ones not kept (cuflynx_study)."""
import json
import os

import pytest

from libcuflynx.utilities import cuflynx_study


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        if isinstance(data, str):
            handle.write(data)
        else:
            json.dump(data, handle)


def _read(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def _version(folder, runs):
    return {'kind': 'obs_data', 'file': 'obs.json', 'folder': folder, 'hash': folder,
            'first_used': '2026-12-01T00:00:00', 'runs': runs, 'files': {'obs.json': 'x'}}


@pytest.fixture
def working(tmp_path):
    """A study with two calibrations and a sensitivity run, and a workflow run of two steps."""
    w = tmp_path / 'W'
    for run in ('CMA-ES_old', 'CMA-ES_new', 'sensitivity/sobol'):
        _write(str(w / run / 'best_cost.npy'), 'x' * 100)
    for folder in ('only_old', 'shared', 'unrecorded', 'named'):
        _write(str(w / 'inputs' / 'obs_data' / folder / 'obs.json'), '{}')
    _write(str(w / 'inputs' / 'index.json'), {'schema': 1, 'versions': [
        _version('inputs/obs_data/only_old', ['CMA-ES_old']),
        _version('inputs/obs_data/shared', ['CMA-ES_old', 'CMA-ES_new']),
        _version('inputs/obs_data/unrecorded', []),
        _version('inputs/obs_data/named', ['CMA-ES_old'])]})
    _write(str(w / 'study_cuflynx_study.json'), {
        'schema': 1, 'study_name': 'study', 'obs_data': 'inputs/obs_data/named/obs.json',
        'runs': [{'dir': 'CMA-ES_new', 'method': 'CMA-ES', 'status': 'finished',
                  'updated': '2026-12-03T00:00:00'},
                 {'dir': 'CMA-ES_old', 'method': 'CMA-ES', 'status': 'finished',
                  'updated': '2026-12-01T00:00:00'},
                 {'dir': '/elsewhere/run', 'outside': True, 'updated': '2026-12-04T00:00:00'}],
        'sensitivity': [{'dir': 'sensitivity/sobol', 'method': 'sobol',
                         'updated': '2026-12-02T00:00:00'}]})
    out = w / 'workflow' / 'wf' / 'output'
    _write(str(out / 'wf_cuflynx_study.json'), {
        'schema': 1, 'updated': '2026-11-30T00:00:00',
        'workflow': {'name': 'wf', 'file': 'calibration_workflow.json', 'complete': True,
                     'source': 'inputs/workflows/wf/new/calibration_workflow.json',
                     'steps': [{'id': 'fit', 'kind': 'calibration'},
                               {'id': 'sweep', 'kind': 'sweep'}]}})
    for pack in ('old', 'named_by_step', 'new'):
        _write(str(out / 'inputs' / 'workflows' / 'wf' / pack / 'calibration_workflow.json'), '{}')
    _write(str(out / 'inputs' / 'index.json'), {'schema': 1, 'versions': [
        {**_version(f'inputs/workflows/wf/{pack}', ['fit/param_id/CMA-ES_fit']),
         'kind': 'workflows/wf', 'file': 'calibration_workflow.json'}
        for pack in ('old', 'named_by_step', 'new')]})
    for step, case in (('fit', 'CMA-ES_fit'), ('sweep', 'sobol_sweep')):
        _write(str(out / step / 'param_id' / case / 'best_cost.npy'), 'x')
        _write(str(out / step / 'param_id' / f'{step}_cuflynx_study.json'), {
            'schema': 1, 'workflow': {'manifest': '../../wf_cuflynx_study.json', 'step': step},
            'obs_data': '../../inputs/workflows/wf/named_by_step/calibration_workflow.json',
            'runs': [{'dir': case, 'method': 'CMA-ES', 'updated': '2026-11-29T00:00:00'}]})
    return w


@pytest.fixture
def needs(monkeypatch):
    """The workflow's needs, as its spec would give them: the target takes fit's values."""
    monkeypatch.setattr(cuflynx_study, '_workflow_needs',
                        lambda raw, here: {'fit': 'the target takes its values', 'sweep': None})


def _by_id(runs):
    return {run['id']: run for run in runs}


def test_it_lists_runs_newest_first_and_leaves_out_outside_ones(working, needs):
    runs = cuflynx_study.working_dir_runs(str(working))
    assert [r['id'] for r in runs[:3]] == ['CMA-ES_new', 'sensitivity/sobol', 'CMA-ES_old']
    by_id = _by_id(runs)
    assert '/elsewhere/run' not in by_id
    assert by_id['CMA-ES_new']['bytes'] == 100
    assert by_id['sensitivity/sobol']['kind'] == 'sensitivity'
    assert by_id['workflow/wf/output']['kind'] == 'workflow'


def test_a_step_the_target_needs_is_locked_and_one_nothing_needs_is_not(working, needs):
    by_id = _by_id(cuflynx_study.working_dir_runs(str(working)))
    fit = by_id['workflow/wf/output/fit/param_id/CMA-ES_fit']
    assert fit['locked'] and 'target' in fit['reason'] and fit['within'] == 'workflow/wf/output'
    assert not by_id['workflow/wf/output/sweep/param_id/sobol_sweep']['locked']


def test_every_run_of_a_workflow_that_cannot_be_read_is_locked(working):
    by_id = _by_id(cuflynx_study.working_dir_runs(str(working)))
    assert 'could not be read' in by_id['workflow/wf/output/fit/param_id/CMA-ES_fit']['reason']


def test_in_use_locks_a_folder(working, needs):
    by_id = _by_id(cuflynx_study.working_dir_runs(
        str(working), in_use={'CMA-ES_old': 'it is open'}))
    assert by_id['CMA-ES_old']['locked'] and by_id['CMA-ES_old']['reason'] == 'it is open'


def test_a_dry_run_deletes_nothing(working, needs):
    said = cuflynx_study.prune_working_dir(str(working), ['CMA-ES_new'], dry_run=True)
    assert said['runs'] == ['sensitivity/sobol', 'CMA-ES_old', 'workflow/wf/output']
    assert said['inputs'] == ['inputs/obs_data/only_old']
    assert os.path.isdir(working / 'CMA-ES_old') and said['bytes'] > 200


def test_pruning_deletes_runs_and_the_inputs_only_they_used(working, needs):
    cuflynx_study.prune_working_dir(str(working), ['CMA-ES_new', 'workflow/wf/output'])
    assert not (working / 'CMA-ES_old').exists()
    assert not (working / 'sensitivity' / 'sobol').exists()
    assert (working / 'CMA-ES_new').is_dir()
    out = working / 'workflow' / 'wf' / 'output'
    assert (out / 'fit' / 'param_id' / 'CMA-ES_fit').is_dir()
    assert not (out / 'sweep' / 'param_id' / 'sobol_sweep').exists()

    obs = working / 'inputs' / 'obs_data'
    assert not (obs / 'only_old').exists()
    assert {p.name for p in obs.iterdir()} == {'shared', 'unrecorded', 'named'}
    index = {v['folder']: v['runs'] for v in _read(working / 'inputs' / 'index.json')['versions']}
    assert index == {'inputs/obs_data/shared': ['CMA-ES_new'], 'inputs/obs_data/unrecorded': [],
                     'inputs/obs_data/named': []}

    manifest = _read(working / 'study_cuflynx_study.json')
    assert [e['dir'] for e in manifest['runs']] == ['CMA-ES_new', '/elsewhere/run']
    assert manifest['sensitivity'] == []
    step = _read(out / 'sweep' / 'param_id' / 'sweep_cuflynx_study.json')
    assert step['runs'] == []


def test_a_needed_run_is_kept_even_when_not_ticked(working, needs):
    cuflynx_study.prune_working_dir(str(working), ['workflow/wf/output'])
    assert (working / 'workflow' / 'wf' / 'output' / 'fit' / 'param_id' / 'CMA-ES_fit').is_dir()


def test_a_deleted_workflow_run_takes_its_steps_with_it(working, needs):
    said = cuflynx_study.prune_working_dir(str(working), ['CMA-ES_new'])
    assert 'workflow/wf/output' in said['runs']
    assert not any(r.startswith('workflow/wf/output/') for r in said['runs'])
    assert not (working / 'workflow' / 'wf' / 'output').exists()


def test_a_pruned_working_dir_still_exports(working, needs, tmp_path):
    cuflynx_study.prune_working_dir(str(working), ['CMA-ES_new'])
    target = tmp_path / 'study.zip'
    cuflynx_study.export_working_dir(str(working), str(target))
    assert target.is_file()


def test_keeping_a_run_it_does_not_hold_is_refused(working, needs):
    with pytest.raises(ValueError, match='no run nowhere'):
        cuflynx_study.prune_working_dir(str(working), ['nowhere'])
    assert (working / 'CMA-ES_old').is_dir()


def _zipped(path):
    import zipfile
    with zipfile.ZipFile(path) as zf:
        return set(zf.namelist()), zf


def test_a_replaced_workflow_pack_goes_unless_a_manifest_names_it(working, needs):
    said = cuflynx_study.prune_working_dir(str(working), ['CMA-ES_new', 'workflow/wf/output'])
    packs = working / 'workflow' / 'wf' / 'output' / 'inputs' / 'workflows' / 'wf'
    assert 'workflow/wf/output/inputs/workflows/wf/old' in said['inputs']
    assert {p.name for p in packs.iterdir()} == {'named_by_step', 'new'}


def test_an_export_can_leave_out_the_traces_of_sweep_steps(working, needs, tmp_path):
    import zipfile
    target = tmp_path / 'study.zip'
    cuflynx_study.export_working_dir(str(working), str(target), leave_out='traces')
    with zipfile.ZipFile(target) as zf:
        names = set(zf.namelist())
    assert not any(n.startswith('workflow/wf/output/sweep/') for n in names)
    assert 'workflow/wf/output/fit/param_id/CMA-ES_fit/best_cost.npy' in names
    assert 'CMA-ES_old/best_cost.npy' in names
    assert (working / 'workflow' / 'wf' / 'output' / 'sweep').is_dir()


def test_an_export_can_leave_out_every_result(working, needs, tmp_path):
    import zipfile
    target = tmp_path / 'study.zip'
    cuflynx_study.export_working_dir(str(working), str(target), leave_out='results')
    with zipfile.ZipFile(target) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read('study_cuflynx_study.json'))
        index = json.loads(zf.read('inputs/index.json'))
    assert not any(n.startswith(('CMA-ES_', 'sensitivity/', 'workflow/wf/output')) for n in names)
    assert 'inputs/obs_data/shared/obs.json' in names
    assert manifest['runs'] == [] and manifest['sensitivity'] == []
    assert all(v['runs'] == [] for v in index['versions'])
    assert (working / 'CMA-ES_old').is_dir()


def test_an_export_refuses_an_unknown_leave_out(working, tmp_path):
    with pytest.raises(ValueError, match='leave_out'):
        cuflynx_study.export_working_dir(str(working), str(tmp_path / 's.zip'), leave_out='all')
