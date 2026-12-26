"""The ``simulate`` kind of a calibration workflow: one run of a model through its protocol.

The fixture library is libcuflynx.external_testing.workflow_library: in ``chain``, C reads A's
output, z = 2 p_A^2 + k q^2 (k = 1, q = 1 unless a step sets it).
"""
import json
import os
import shutil

import numpy as np
import pytest

from libcuflynx.calibration_workflow import (WorkflowError, load_workflow_run, plan_workflow,
                                             run_calibration_workflow)
from libcuflynx.calibration_workflow.pack import pack_workflow
from libcuflynx.calibration_workflow.spec import parse_workflow
from libcuflynx.external_testing.workflow_library import Y_A, Z_C, build_workflow_library
from libcuflynx.reporting.methods import workflow_methods_latex
from libcuflynx.reporting.provenance import provenance_graph


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _raw(library):
    return _read_json(library['chain_rest'])


def _write(library, raw):
    with open(library['chain_rest'], 'w') as f:
        json.dump(raw, f, indent=1)
    return library['chain_rest']


def _parse(library, raw):
    return parse_workflow(raw, path=library['chain_rest'])


def _simulate_step(raw, **keys):
    return dict({'id': 'run', 'kind': 'simulate', 'model': raw['steps'][1]['model'],
                 'settings': {'sim_time': 1.0}, 'simulate': {'outputs': ['mod__C/z']}}, **keys)


def _obs_with_features(path):
    with open(path, 'w') as f:
        json.dump({'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]]},
                   'data_items': [],
                   'prediction_items': [
                       {'data_item_name': 'z_max', 'operands': ['mod__C/z'],
                        'unit': 'dimensionless', 'operation': 'max', 'data_type': 'constant'}]}, f)
    return path


@pytest.mark.unit
def test_a_simulate_step_is_a_sweep_of_no_parameters(library):
    raw = _raw(library)
    raw['steps'].append(_simulate_step(raw, fixed_from=['fit_a']))
    step = _parse(library, raw).step('run')
    assert step.kind == 'simulate'
    assert step.sweep == {'design': 'grid', 'outputs': ['mod__C/z'], 'parameters': {}, 'zip': []}
    assert step.depends_on == ['fit_a']
    plan = {s['id']: s for s in plan_workflow(_write(library, raw))['steps']}
    assert plan['run']['sweep']['parameters'] == {}


@pytest.mark.unit
@pytest.mark.parametrize('edit, message', [
    (lambda s: s.update(sweep={'parameters': {}}), '"sweep" .* is for a sweep step'),
    (lambda s: s.update(params_for_id='p.json'), 'this combination of keys is not allowed'),
    (lambda s: s.pop('simulate'), 'records nothing'),
    (lambda s: s.update(settings={}), r"simulate step \"run\" needs \['sim_time'\]"),
    (lambda s: s.update(model={'select': ['A']}), 'not as a selection'),
    (lambda s: s.update(on_target=True), r"names no \['model'\]"),
    (lambda s: s['simulate'].update(parameters={}), "'parameters' was unexpected"),
    (lambda s: s.pop('model'), 'model'),
])
def test_invalid_simulate_steps_say_why(library, edit, message):
    raw = _raw(library)
    step = _simulate_step(raw)
    edit(step)
    raw['steps'].append(step)
    with pytest.raises(WorkflowError, match=message):
        _parse(library, raw)


@pytest.mark.unit
def test_simulate_options_are_for_a_simulate_step(library):
    raw = _raw(library)
    raw['steps'][1]['simulate'] = {'outputs': ['mod__C/z']}
    with pytest.raises(WorkflowError, match='"simulate" .* is for a simulate step'):
        _parse(library, raw)


@pytest.mark.unit
def test_a_simulate_step_cannot_pass_values_on(library):
    raw = _raw(library)
    raw['steps'].append(_simulate_step(raw))
    raw['steps'][1]['fixed_from'] = ['run']
    with pytest.raises(WorkflowError, match='a simulate step; it takes a calibration or set'):
        _parse(library, raw)


@pytest.mark.integration
def test_a_simulate_step_writes_what_a_sweep_of_nothing_writes(library, tmp_path):
    raw = _raw(library)
    raw['steps'].append(_simulate_step(raw, fixed_from=['fit_a']))
    out = str(tmp_path / 'out')
    result = run_calibration_workflow(_write(library, raw), output_dir=out)
    assert sorted(r['parameterisation_name'] for r in result['merged_parameters']) == ['A/p',
                                                                                       'C/q']
    step = _read_json(os.path.join(out, 'run', 'step_result.json'))
    assert (step['kind'], step['n_points'], step['n_failed'], step['parameters']) == (
        'simulate', 1, 0, [])
    assert [f['from_step'] for f in step['fixed']] == ['fit_a']
    with np.load(step['sweep_results']) as results:
        assert results['points'].shape == (1, 0)
        assert results['outputs'].tolist() == ['mod__C/z']
        np.testing.assert_allclose(results['trace_0'][0, 0, -1], Y_A + 1.0, rtol=1e-6)
    graph = provenance_graph(out)
    node = next(n for n in graph['nodes'] if n['id'] == 'run')
    assert node['kind'] == 'analysis' and node['mark'] is None
    assert 'one run of the protocol' in node['lines']
    assert ('run', 'run/files') in {(e['from'], e['to']) for e in graph['edges']}
    latex = workflow_methods_latex(library['chain_rest'], run_dir=out)
    assert 'This step simulates' in latex
    assert 'was run through the protocol once' in latex


@pytest.mark.integration
def test_a_simulate_step_on_the_target_runs_the_merged_model(library, tmp_path):
    """The target has fit_a's p and rest's q, so z is the value rest was fitted to."""
    raw = _raw(library)
    obs = _obs_with_features(str(tmp_path / 'features_obs.json'))
    raw['steps'].append({'id': 'run', 'kind': 'simulate', 'on_target': True, 'obs_data': obs,
                         'settings': {'dt': 0.01}})
    out = str(tmp_path / 'out')
    run_calibration_workflow(_write(library, raw), output_dir=out)
    step = _read_json(os.path.join(out, 'run', 'step_result.json'))
    assert step['features'] == ['z_max'] and step['outputs'] == []
    assert sorted({f['from_step'] for f in step['fixed']}) == ['fit_a', 'rest']
    with np.load(step['sweep_results']) as results:
        np.testing.assert_allclose(results['feature_values'].ravel(), [Z_C], rtol=1e-3)
    node = next(n for n in provenance_graph(out)['nodes'] if n['id'] == 'run')
    assert node['lines'][:2] == ['the merged target', 'one run of the protocol']


@pytest.mark.integration
def test_a_packed_workflow_with_a_simulate_step_runs(library, tmp_path):
    raw = _raw(library)
    obs = _obs_with_features(str(tmp_path / 'features_obs.json'))
    raw['steps'].append(_simulate_step(raw, obs_data=obs, fixed_from=['fit_a']))
    packed = pack_workflow(_write(library, raw), str(tmp_path / 'pack'))
    shutil.rmtree(library['modules'])
    run_calibration_workflow(packed['workflow'], output_dir=str(tmp_path / 'out'))
    assert load_workflow_run(str(tmp_path / 'out'))['steps']['run']['features'] == ['z_max']


@pytest.mark.integration
def test_a_moved_run_directory_reads_its_own_outputs(library, tmp_path):
    """#735: a run moved (or unzipped, or cloned) elsewhere reads its step outputs from where
    they are now, and keeps the inputs it recorded outside the run."""
    raw = _raw(library)
    raw['steps'].append(_simulate_step(raw, fixed_from=['fit_a']))
    run_calibration_workflow(_write(library, raw), output_dir=str(tmp_path / 'out'))
    moved = str(tmp_path / 'elsewhere' / 'out')
    shutil.move(str(tmp_path / 'out'), moved)
    run = load_workflow_run(moved)
    steps = run['steps']
    # workflow_result.json's paths too (#774)
    written_in = str(tmp_path / 'out')
    assert written_in + os.sep in open(os.path.join(moved, 'workflow_result.json')).read()
    assert run['result']['output_dir'] == moved
    assert written_in + os.sep not in json.dumps(run['result'])
    assert steps['run']['step_dir'] == os.path.join(moved, 'run')
    assert steps['run']['sweep_results'].startswith(os.path.join(moved, 'run') + os.sep)
    assert os.path.isfile(steps['run']['sweep_results'])
    assert steps['fit_a']['param_id_output_dir'].startswith(os.path.join(moved, 'fit_a', 'param_id'))
    assert os.path.isdir(steps['fit_a']['param_id_output_dir'])
    raw_record = _read_json(os.path.join(moved, 'fit_a', 'step_result.json'))
    outside = [v for v in raw_record['inputs'].values() if isinstance(v, str)
               and v.startswith(str(tmp_path / 'library'))]
    assert all(v in json.dumps(steps['fit_a']['inputs']) for v in outside)


@pytest.mark.unit
@pytest.mark.parametrize('recorded', [True, False])
def test_rebase_step_paths(recorded, tmp_path):
    """With the step_dir it recorded, or (written before step_dir) the first path with a
    directory named the step's id. A parent named like the step is not mistaken for it when
    step_dir is recorded."""
    from libcuflynx.calibration_workflow.runner import rebase_step_paths
    old = '/runs/fit/out/fit' if recorded else '/runs/out/fit'
    result = {'step': 'fit', 'param_id_output_dir': old + '/param_id',
              'figures': [old + '/figure/a.png'], 'obs': '/data/fit_obs.json',
              'nested': {'emulator_dir': old + '/emulator'}}
    if recorded:
        result['step_dir'] = old
    here = str(tmp_path / 'fit')
    moved = rebase_step_paths(result, here)
    assert moved['param_id_output_dir'] == os.path.join(here, 'param_id')
    assert moved['figures'] == [os.path.join(here, 'figure', 'a.png')]
    assert moved['nested']['emulator_dir'] == os.path.join(here, 'emulator')
    assert moved['obs'] == '/data/fit_obs.json'
    assert rebase_step_paths(result, old) is result


@pytest.mark.unit
def test_read_workflow_result_moves_the_paths_under_its_run_directory(tmp_path):
    """Paths under the output_dir it recorded move onto where the file is now; others stay."""
    from libcuflynx.calibration_workflow.runner import read_workflow_result
    old = '/runs/out'
    here = tmp_path / 'out'
    here.mkdir()
    (here / 'workflow_result.json').write_text(json.dumps({
        'output_dir': old, 'workflow_file': '/data/workflow.json',
        'calibrated_parameters_file': old + '/calibrated_parameters.json',
        'target_model': {'parameters_path': old + '/_target/model/p.json'}}))
    result = read_workflow_result(str(here / 'workflow_result.json'))
    assert result['output_dir'] == str(here)
    assert result['calibrated_parameters_file'] == str(here / 'calibrated_parameters.json')
    assert result['target_model']['parameters_path'] == str(here / '_target' / 'model' / 'p.json')
    assert result['workflow_file'] == '/data/workflow.json'


@pytest.mark.unit
def test_study_move_finds_the_folder_that_moved_with_the_run(tmp_path):
    """The run directory's recorded and current paths, less their shared ending, give where
    the study was and is; only a path whose new place exists is moved (#1001)."""
    from libcuflynx.calibration_workflow.runner import _move_paths, _study_move
    now = tmp_path / 'b' / 'study2' / 'out'
    assert _study_move('/a/study/out', str(now)) == ('/a/study', str(tmp_path / 'b' / 'study2'))
    assert _study_move(str(now), str(now)) == (None, None)
    assert _study_move(None, str(now)) == (None, None)
    (tmp_path / 'b' / 'study2').mkdir(parents=True)
    (tmp_path / 'b' / 'study2' / 'obs.json').write_text('{}')
    record = {'obs': '/a/study/obs.json', 'gone': '/a/study/left.json', 'other': '/x/y.json'}
    assert _move_paths(record, '/a/study', str(tmp_path / 'b' / 'study2'), True) == {
        'obs': str(tmp_path / 'b' / 'study2' / 'obs.json'), 'gone': '/a/study/left.json',
        'other': '/x/y.json'}
