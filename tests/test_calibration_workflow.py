"""Calibration workflows (libcuflynx.calibration_workflow, cuflynx-calibration-workflow).

A workflow runs calibrations in order -- each a model, an obs_data and a params_for_id -- and
merges the results into one target model. A model is a library module or a module array. The
fixture library is
libcuflynx.external_testing.workflow_library (shared with CUFLynx's tests): algebraic modules
whose optima are known in closed form.

* ``twin``: A and B are independent, so calibrating them apart (the ``twin/split`` workflow)
  must give what one calibration of both does (``twin/joint``: one obs_data, one
  params_for_id).
* ``chain``: C reads A's output (z = 2 p_A^2 + q^2), so the value fit_a fixes for p_A decides
  what ``rest`` finds for q: q = sqrt(Z_C - Y_A).
* ``chain_analysed``: the steps that are not calibrations -- a Sobol screen of p_A and q, a
  reduction that keeps q, the calibration of what it kept, and a Laplace analysis at that fit,
  whose std is known in closed form.
* ``chain_pipeline``: a whole study in one workflow -- a submodule calibration, a Sobol screen,
  a reduction, an emulator of what was kept, and MCMC on that emulator.
"""
import copy
import glob
import json
import os
import re
import shutil
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from _supermodules import write_supermodule
from _windows_os import WindowsOs
from _parameters import MODULE, read_parameters, write_parameters
from _params_for_id import params_for_id_entries, write_params_for_id
from libcuflynx.calibration_workflow import (StoredDistribution, WorkflowError,
                                             generate_parameterisation, load_workflow,
                                             load_workflow_run, plan_workflow, resolve_workflow,
                                             run_calibration_workflow, workflow_model)
from libcuflynx.calibration_workflow import naming
from libcuflynx.calibration_workflow.distributions import (DistributionParameter,
                                                           transform_for_bounds)
from libcuflynx.calibration_workflow.runner import _write_params_for_id_with_priors
from libcuflynx.calibration_workflow.spec import ModuleArray, Target, parse_workflow
from libcuflynx.external_testing.workflow_library import (OPTIMISER_SETTINGS, STD_A, STD_B,
                                                          STD_C, Y_A, Y_B, Z_C,
                                                          build_workflow_library)
from libcuflynx.schemas import CALIBRATION_WORKFLOW_SCHEMA, load_schema
from libcuflynx.utilities.parameters_file import model_parameter_rows


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


def _raw(library, which='chain_rest'):
    return _read_json(library[which])


def _merged(result):
    return {r['parameterisation_name']: r['value'] for r in result['merged_parameters']}


# --------------------------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_a_library_module_comes_from_the_pinned_release_when_no_library_is_named(
        library, monkeypatch, tmp_path):
    """A workflow of library modules that names no module library takes them from the pinned
    physiome-modules release; with nothing pinned it is refused."""
    from libcuflynx.utilities import library_download
    pinned_library_dir = library_download.pinned_library_dir
    raw = _read_json(library['twin_split'])
    del raw['module_library_dirs']
    _write_json(library['twin_split'], raw)
    workflow = load_workflow(library['twin_split'])
    assert workflow.module_library_dirs == []
    # the test library stands in for the pinned release
    monkeypatch.setattr(library_download, 'pinned_release', lambda: {'tag': 'test'})
    monkeypatch.setattr(library_download, 'pinned_library_dir', lambda **_: library['modules'])
    resolved = resolve_workflow(workflow)
    assert set(resolved.steps) == {'fit_a', 'fit_b'}
    # a step's results record the pinned release as their module library, so a new pin marks
    # them library_changed
    from libcuflynx.calibration_workflow.runner import LIBRARY_INPUT, _Run

    class _Comm:
        def Get_rank(self):
            return 0
    run = _Run(resolved, str(tmp_path / 'run'), _Comm(), progress=None)
    assert run.library_input()[LIBRARY_INPUT]['path'] == library['modules']
    # a result recorded before the pinned release was recorded is not library_changed; one
    # recorded with another release is
    inputs = run.inputs('fit_a')
    old = {key: value for key, value in inputs.items() if key != LIBRARY_INPUT}
    assert run.changed_inputs('fit_a', {'inputs': old}) == []
    other = {**inputs, LIBRARY_INPUT: {**inputs[LIBRARY_INPUT], 'sha256': '0' * 64}}
    assert run.changed_inputs('fit_a', {'inputs': other}) == [LIBRARY_INPUT]
    # a pinned release that cannot be downloaded says so
    unreachable = {'url': (tmp_path / 'offline.tar.gz').as_uri(), 'sha256': '0' * 64}
    monkeypatch.setenv(library_download.CACHE_ENV, str(tmp_path / 'cache'))
    monkeypatch.setattr(library_download, 'pinned_release', lambda: unreachable)
    monkeypatch.setattr(library_download, 'pinned_library_dir', pinned_library_dir)
    with pytest.raises(library_download.LibraryDownloadError, match='could not download'):
        resolve_workflow(workflow)
    monkeypatch.setattr(library_download, 'pinned_release', lambda: None)
    monkeypatch.setattr(library_download, 'pinned_library_dir', lambda **_: None)
    with pytest.raises(WorkflowError, match='pins no physiome-modules release'):
        resolve_workflow(workflow)


@pytest.mark.unit
def test_a_cellml_workflow_runs_offline_without_the_pinned_release(monkeypatch, tmp_path):
    """A workflow on a plain CellML model that names no module library reads no module
    library: with an empty cache and the download failing, it resolves, plans and records no
    module_library, and the pinned release is never asked for."""
    from libcuflynx.calibration_workflow import cellml_model
    from libcuflynx.calibration_workflow.runner import _Run
    from libcuflynx.utilities import library_download
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'workflow_parity')
    lv = tmp_path / 'lv'
    shutil.copytree(data, lv)
    monkeypatch.setenv(library_download.CACHE_ENV, str(tmp_path / 'cache'))
    unreachable = {'url': (tmp_path / 'offline.tar.gz').as_uri(), 'sha256': '0' * 64}
    monkeypatch.setattr(library_download, 'pinned_release', lambda: unreachable)
    with pytest.raises(library_download.LibraryDownloadError):
        library_download.pinned_library_dir()    # the download does fail

    def asked(release):
        raise AssertionError(f'the workflow asked for the pinned release {release}')
    monkeypatch.setattr(library_download, 'library_dir', asked)
    model = cellml_model('lotka_volterra.cellml')
    path = lv / 'workflow.json'
    _write_json(str(path), {'schema_version': 1, 'workflow_name': 'lv', 'target': model,
                            'settings': {'param_id_method': 'CMA-ES'},
                            'steps': [{'id': 'fit', 'model': model,
                                       'obs_data': 'lv_obs_data.json',
                                       'params_for_id': 'lv_params_for_id.json'}]})
    resolved = resolve_workflow(load_workflow(str(path)))
    assert set(resolved.steps) == {'fit'}
    plan_workflow(str(path))

    class _Comm:
        def Get_rank(self):
            return 0
    run = _Run(resolved, str(tmp_path / 'run'), _Comm(), progress=None)
    assert run.library_input() == {}


@pytest.mark.unit
def test_a_workflow_on_external_modules_runs_offline_without_the_pinned_release(
        library, monkeypatch, tmp_path):
    """A module-array workflow whose modules are all in settings.external_modules_dir, with no
    module_library_dirs: offline with an empty cache it resolves, plans and records no
    module_library, warning that the pinned release is unavailable, as ModuleSources does."""
    from libcuflynx.calibration_workflow.runner import _Run
    from libcuflynx.utilities import library_download
    ext = tmp_path / 'ext'
    ext.mkdir()
    for path in glob.glob(os.path.join(library['modules'], '**', '*'), recursive=True):
        if os.path.isfile(path) and f'{os.sep}lin_' in path \
                and path.endswith(('.cellml', '_config.json')):
            name = os.path.basename(path)
            if (ext / name).exists() and (ext / name).read_text() != open(path).read():
                name = os.path.relpath(path, library['modules']).replace(os.sep, '_')
            shutil.copy(path, ext / name)
    folder = os.path.dirname(library['chain_array'])
    raw = _read_json(library['chain_array'])
    del raw['module_library_dirs']
    raw['settings']['external_modules_dir'] = str(ext)
    for array in glob.glob(os.path.join(folder, '*_module_array.json')):
        _write_json(array, [{k: v for k, v in e.items() if k != 'parameterisation'}
                            for e in _read_json(array)])
    path = os.path.join(folder, 'ext.json')
    _write_json(path, raw)
    monkeypatch.setenv(library_download.CACHE_ENV, str(tmp_path / 'cache'))
    monkeypatch.setattr(library_download, 'pinned_release', lambda: {
        'url': (tmp_path / 'offline.tar.gz').as_uri(), 'sha256': '0' * 64})
    with pytest.warns(library_download.PinnedLibraryUnavailableWarning):
        resolved = resolve_workflow(load_workflow(path))
        plan_workflow(path)

    class _Comm:
        def Get_rank(self):
            return 0
    run = _Run(resolved, str(tmp_path / 'run'), _Comm(), progress=None)
    with pytest.warns(library_download.PinnedLibraryUnavailableWarning):
        assert run.library_input() == {}


@pytest.mark.unit
def test_a_step_names_its_files_relative_to_the_workflow(library):
    workflow = load_workflow(library['twin_split'])
    assert workflow.target == Target('twin', 'v1', 'split')
    assert [s.id for s in workflow.topological_order()] == ['fit_a', 'fit_b']
    assert workflow.module_library_dirs == [library['modules']]
    fit_a = workflow.step('fit_a')
    assert fit_a.model == Target('lin_a', 'v1', 'fit_a')
    assert fit_a.obs_data == os.path.join(library['lin_a/fit_a'], 'fit_a_obs_data.json')
    array = load_workflow(library['chain_array'])
    assert array.target == ModuleArray(
        os.path.join(library['arrays'], 'chain_module_array.json'),
        os.path.join(library['arrays'], 'chain_parameters.json'))
    assert array.step('a-alone').params_for_id == os.path.join(library['arrays'], 'data',
                                                                'a_params.json')


@pytest.mark.unit
def test_the_shipped_schema_accepts_the_fixture_workflows_and_rejects_unknown_keys(library):
    jsonschema = pytest.importorskip('jsonschema')
    schema = load_schema(CALIBRATION_WORKFLOW_SCHEMA)
    for which in ('twin_split', 'chain_rest', 'chain_array', 'chain_analysed', 'chain_pipeline'):
        jsonschema.validate(_raw(library, which), schema)
    raw = _raw(library)
    raw['steps'][0]['fixed_values'] = {}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(raw, schema)
    with pytest.raises(WorkflowError, match="'fixed_values' was unexpected"):
        parse_workflow(raw, path=library['chain_rest'])


@pytest.mark.unit
@pytest.mark.parametrize('at', ['workflow', 'step'])
def test_use_builtin_modules_in_settings_is_refused(library, at):
    raw = _raw(library)
    holder = raw if at == 'workflow' else raw['steps'][0]
    holder.setdefault('settings', {})['use_builtin_modules'] = False
    where = 'settings' if at == 'workflow' else f'step "{raw["steps"][0]["id"]}" settings'
    with pytest.raises(WorkflowError, match=f'{where}: use_builtin_modules is no longer needed'):
        parse_workflow(raw, path=library['chain_rest'])


@pytest.mark.unit
def test_a_target_names_its_parameterisation_not_an_instance(library):
    jsonschema = pytest.importorskip('jsonschema')
    raw = _raw(library)
    target = raw['target']
    target['instance'] = target.pop('parameterisation')
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(raw, load_schema(CALIBRATION_WORKFLOW_SCHEMA))
    with pytest.raises(WorkflowError, match=r"(?s)at target: .*'instance' was unexpected.*"
                                            r"'parameterisation' is a required property"):
        parse_workflow(raw, path=library['chain_rest'])


@pytest.mark.unit
def test_a_step_runs_after_the_steps_it_takes_values_from(library):
    raw = _raw(library)
    raw['steps'].reverse()
    workflow = parse_workflow(raw, path=library['chain_rest'])
    assert [s.id for s in workflow.topological_order()] == ['fit_a', 'rest']


def _edit(library, edit):
    raw = _raw(library)
    edit(raw)
    return lambda: parse_workflow(raw, path=library['chain_rest'])


@pytest.mark.unit
@pytest.mark.parametrize('edit, message', [
    (lambda w: w['steps'][0].update(fixed_from=['rest']), 'cycle'),
    (lambda w: w['steps'][1].update(fixed_from=['nope']), 'unknown step "nope"'),
    (lambda w: w['steps'][0].update(fixed_from=['fit_a']), 'from itself'),
    (lambda w: w['steps'][1].update(depends_on=['fit_a']), r"'depends_on' was unexpected"),
    (lambda w: w['steps'].append(dict(w['steps'][0])), 'more than once'),
    (lambda w: w['steps'][0].update(target=w['steps'][0]['model']), r"steps\[0\] \('fit_a'\): .*'target' was unexpected"),
    (lambda w: w['steps'][0].pop('obs_data'), r"'obs_data' is a required property"),
    (lambda w: w.pop('target'), r"'target' is a required property"),
    (lambda w: w['steps'][0].update(module_map={'A': 'B'}), '"module_map" is for a module-array'),
    (lambda w: w['steps'][0].update(model='a_module_array.csv', module='A'),
     '"module" place a library module'),
    (lambda w: w['settings'].update(param_id_obs_path='x.json'), 'cannot be set'),
    (lambda w: w['steps'][1].update(priors_from=['fit_a'], fixed_from=[]),
     'does not store its distribution'),
    (lambda w: (w['steps'][0].update(store_distribution=True)), 'UQ_options'),
    (lambda w: (w['steps'][0].update(store_distribution=True, settings={'UQ_options': {
        'num_steps': 10}}), w['steps'][1].update(priors_from=['fit_a'])), 'both as fixed'),
    (lambda w: (w['steps'][0].update(store_distribution=True, settings={'UQ_options': {
        'num_steps': 10}}), w['steps'][1].update(priors_from=['fit_a'], fixed_from=[])),
     'would ignore the priors'),
    (lambda w: w['steps'][1].update(priors_from=[{'step': 'fit_a', 'kind': 'gmm'}]),
     'not one of'),
    (lambda w: w.update(schema_version=2), 'schema_version'),
])
def test_invalid_workflows_say_why(library, edit, message):
    with pytest.raises(WorkflowError, match=message):
        _edit(library, edit)()


@pytest.mark.unit
def test_a_step_with_priors_may_instead_optimise_the_log_posterior(library):
    raw = _raw(library)
    raw['steps'][0].update(store_distribution=True, settings={'UQ_options': {'num_steps': 10}})
    raw['steps'][1].update(priors_from=['fit_a'], fixed_from=[], settings={
        'param_id_method': 'genetic_algorithm',
        'optimiser_options': {'objective_function': 'likelihood'}})
    parse_workflow(raw, path=library['chain_rest'])


# --------------------------------------------------------------------------------------------
# naming
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_names_move_into_the_supermodule_as_supermodule_expansion_renames_them():
    assert naming.map_vessel('mod', 'i_M') == 'mod__i_M'
    assert naming.map_vessel('mod__A', 'soma') == 'mod__soma__A'
    assert naming.map_vessel('mod', '') == 'mod'
    assert naming.map_vessel('global', 'soma') == 'global'
    assert naming.model_name(naming.map_vessel('mod', 'i_M'), 'rho_M') == 'rho_M_mod__i_M'
    assert naming.model_name('global', 'R') == 'R'
    paths = [('soma',), ('soma', 'i_M'), ('soma_i',)]
    assert naming.parameterisation_name('mod__soma__i_M', 'rho_M', paths) == 'soma/i_M/rho_M'
    assert naming.parameterisation_name('mod__soma', 'rho_M', paths) == 'soma/rho_M'
    with pytest.raises(ValueError, match='not a submodule'):
        naming.parameterisation_name('mod__heart', 'E', paths)
    assert naming.parameterisation_name('mod', 'p') == 'p'
    assert naming.relative_path('soma__i_M', 'soma') == 'i_M'
    assert naming.relative_path('i_M', '') == 'i_M'
    assert naming.relative_path('B', 'A') is None
    with pytest.raises(ValueError, match='not part of the step model'):
        naming.map_vessel('aorta', 'i_M')


# --------------------------------------------------------------------------------------------
# resolving against the library (no generation)
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_plan_names_every_parameter_in_the_target(library):
    plan = plan_workflow(library['chain_rest'])
    steps = {s['id']: s for s in plan['steps']}
    assert steps['fit_a']['place'] == 'A'
    assert steps['fit_a']['calibrates'] == [{'model_name': 'p_mod', 'target_model_name': 'p_mod__A',
                                             'target_parameterisation_name': 'A/p'}]
    assert steps['rest']['place'] == ''
    assert steps['rest']['fixed_from'] == [{'from_step': 'fit_a', 'model_name': 'p_mod',
                                            'in_step': 'p_mod__A'}]
    assert run_calibration_workflow(library['chain_rest'], dry_run=True) == plan


@pytest.mark.unit
@pytest.mark.parametrize('which, fit_p, fit_q', [('chain_rest', 'fit_a', 'rest'),
                                                 ('chain_array', 'a-alone', 'chain')])
def test_the_plan_lists_every_value_of_the_target_and_what_calibrates_it(library, which, fit_p,
                                                                         fit_q):
    values = {v['name']: v for v in plan_workflow(library[which])['target_values']}
    assert list(values) == ['A/p', 'C/q', 'C/k']
    assert [values[n]['calibrated_by'] for n in values] == [[fit_p], [fit_q], []]
    assert values['C/k'] == {'name': 'C/k', 'value': 1.0, 'units': 'dimensionless',
                             'origin': None, 'reason': '', 'calibrated_by': [],
                             'estimated_by': [], 'set_by': [], 'used_by': [fit_q],
                             'in_target': True, 'source': '',
                             'data_reference': 'doe2020gain; Table 1: the gain of C',
                             'derivation': None, 'constant_of': None}


@pytest.mark.unit
def test_the_plan_lists_a_module_arrays_library_values_by_their_libraries_origin(library):
    # the target's parameters file leaves C/k to lin_c's default parameterisation, which records
    # where its value comes from
    target_path = os.path.join(library['arrays'], 'chain_parameters.json')
    target = _read_json(target_path)
    del target['C']['k']
    _write_json(target_path, target)
    library_path = os.path.join(library['modules'], 'lin_c', 'versions', 'v1',
                                'parameterisations', 'default', 'default_parameters.json')
    module = _read_json(library_path)
    module['k'].update(origin='measured', data_reference='smith2024; Fig. 2')
    _write_json(library_path, module)

    values = {v['name']: v for v in plan_workflow(library['chain_array'])['target_values']}
    assert list(values) == ['A/p', 'C/q', 'C/k']
    assert values['C/k'] == {'name': 'C/k', 'value': 1.0, 'units': 'dimensionless',
                             'origin': 'measured', 'reason': '', 'calibrated_by': [],
                             'estimated_by': [], 'set_by': [], 'used_by': ['chain'],
                             'in_target': True, 'source': 'lin_c/v1 parameterisation default',
                             'data_reference': 'smith2024; Fig. 2', 'derivation': None,
                             'constant_of': None}
    # what the target's own file sets is its own, though the library sets it too
    assert values['C/q']['source'] == '' and values['C/q']['calibrated_by'] == ['chain']


@pytest.mark.unit
def test_the_plan_names_the_derivation_that_sets_a_target_value_unless_it_is_set_by_hand(
        library):
    arrays = library['arrays']
    with open(os.path.join(arrays, 'k.py'), 'w') as f:
        f.write('def from_p(inputs, units):\n'
                '    return {"k": 2 * inputs["p"], "q": inputs["p"]}\n')
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'from_p', 'inputs': {'p': {'parameter': 'A/p'}},
         'outputs': {'k': 'C/k', 'q': 'C/q'}, 'python': 'k.py:from_p'}]})
    target_path = os.path.join(arrays, 'chain_parameters.json')
    target = _read_json(target_path)
    target['C']['q'].update(origin='set_by_hand', reason='for the test')
    _write_json(target_path, target)

    values = {v['name']: v for v in plan_workflow(library['chain_array'])['target_values']}
    assert {n: v['derivation'] for n, v in values.items()} == {
        'A/p': None, 'C/q': None, 'C/k': 'from_p'}


SCALE_CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="scale">
  <component name="derivation">
    <variable name="p" units="dimensionless" initial_value="0"/>
    <variable name="G" units="dimensionless" initial_value="0"/>
    <variable name="frac" units="dimensionless" initial_value="0.8"/>
    <variable name="k" units="dimensionless"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>k</ci><apply><times/><ci>frac</ci><ci>p</ci><ci>G</ci></apply></apply>
    </math>
  </component>
</model>
'''


@pytest.mark.unit
def test_the_plan_lists_an_embedded_derivations_own_parameters_with_their_derivation(library):
    # k = frac * p * G: p a parameter of the model, G an obs_data input, frac a fixed constant
    arrays = library['arrays']
    with open(os.path.join(arrays, 'scale.cellml'), 'w') as f:
        f.write(SCALE_CELLML)
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'scale', 'inputs': {'p': {'parameter': 'A/p'}, 'G': {'input_item': 'G'}},
         'fixed_constants': [{'name': 'frac', 'origin': 'set_by_hand', 'reason': 'a share'}],
         'outputs': {'k': 'C/k'}, 'cellml': 'scale.cellml'}]})

    values = {v['name']: v for v in plan_workflow(library['chain_array'])['target_values']}
    assert list(values) == ['A/p', 'C/q', 'C/k', 'derivation_scale/G', 'derivation_scale/frac']
    assert {n: v['constant_of'] for n, v in values.items()} == {
        'A/p': None, 'C/q': None, 'C/k': None,
        'derivation_scale/G': 'scale', 'derivation_scale/frac': 'scale'}
    assert values['C/k']['derivation'] == 'scale'
    # each step's obs_data gives G its own value, so the plan gives none
    assert {k: values['derivation_scale/G'][k] for k in ('value', 'origin', 'data_reference')} \
        == {'value': None, 'origin': 'measured', 'data_reference': 'obs_data input_item G'}
    assert {k: values['derivation_scale/frac'][k] for k in ('value', 'origin', 'reason')} \
        == {'value': 0.8, 'origin': 'set_by_hand', 'reason': 'a share'}

    # a value the parameters file holds is listed once, in its place, as the file gives it
    target_path = os.path.join(arrays, 'chain_parameters.json')
    target = _read_json(target_path)
    target['derivation_scale'] = {'frac': {'value': 0.5, 'units': 'dimensionless',
                                           'origin': 'measured', 'data_reference': 'x2025'}}
    _write_json(target_path, target)
    values = {v['name']: v for v in plan_workflow(library['chain_array'])['target_values']}
    assert list(values) == ['A/p', 'C/q', 'C/k', 'derivation_scale/frac', 'derivation_scale/G']
    assert values['derivation_scale/frac']['value'] == 0.5
    assert values['derivation_scale/frac']['constant_of'] == 'scale'


@pytest.mark.unit
def test_the_plan_lists_a_python_derivations_own_parameters_with_their_derivation(library):
    # k = c * p * G: G an obs_data input, c a fixed constant with its value
    arrays = library['arrays']
    with open(os.path.join(arrays, 'k.py'), 'w') as f:
        f.write('def scale(inputs, units):\n'
                '    return {"k": inputs["c"] * inputs["p"] * inputs["G"]}\n')
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'scale', 'inputs': {'p': {'parameter': 'A/p'}, 'G': {'input_item': 'G'}},
         'fixed_constants': [{'name': 'c', 'value': 3.0, 'units': 'dimensionless',
                              'origin': 'set_by_hand', 'reason': 'a factor'}],
         'outputs': {'k': 'C/k'}, 'python': 'k.py:scale'}]})

    values = {v['name']: v for v in plan_workflow(library['chain_array'])['target_values']}
    assert list(values) == ['A/p', 'C/q', 'C/k', 'derivation_scale/G', 'derivation_scale/c']
    assert {n: v['constant_of'] for n, v in values.items()} == {
        'A/p': None, 'C/q': None, 'C/k': None,
        'derivation_scale/G': 'scale', 'derivation_scale/c': 'scale'}
    assert values['C/k']['derivation'] == 'scale'
    assert values['derivation_scale/G']['value'] is None
    assert {k: values['derivation_scale/c'][k] for k in ('value', 'units', 'origin', 'reason')} \
        == {'value': 3.0, 'units': 'dimensionless', 'origin': 'set_by_hand',
            'reason': 'a factor'}


@pytest.mark.unit
def test_the_plan_lists_a_library_value_only_where_some_model_of_the_workflow_uses_it(library):
    # lin_c's default parameterisation gives its port's x a value, used when the port is
    # unconnected; in the chain target A supplies x, so the target does not use it
    library_path = os.path.join(library['modules'], 'lin_c', 'versions', 'v1',
                                'parameterisations', 'default', 'default_parameters.json')
    module = _read_json(library_path)
    module['x'] = {'value': 0.5, 'units': 'dimensionless'}
    _write_json(library_path, module)
    names = [v['name'] for v in plan_workflow(library['chain_array'])['target_values']]
    assert names == ['A/p', 'C/q', 'C/k']

    # a step that runs C alone leaves the port unconnected, so the workflow uses x
    arrays = library['arrays']
    _write_json(os.path.join(arrays, 'c_only_module_array.json'),
                [{'name': 'C', 'module_type': 'lin_c', 'module_subtype': 'v1',
                  'parameterisation': 'default', 'inp_instances': [], 'out_instances': []}])
    write_parameters(os.path.join(arrays, 'c_only_parameters.json'),
                     [{'variable_name': 'C/q', 'value': '1.0', 'units': 'dimensionless'}])
    raw = _raw(library, 'chain_array')
    raw['steps'].append({'id': 'c-alone', 'model': 'c_only_module_array.json',
                         'obs_data': 'data/chain_obs.json',
                         'params_for_id': 'data/chain_params.json', 'fixed_from': ['chain']})
    _write_json(library['chain_array'], raw)
    values = {v['name']: v for v in plan_workflow(library['chain_array'])['target_values']}
    assert list(values) == ['A/p', 'C/q', 'C/k', 'C/x']
    assert values['C/x']['value'] == 0.5
    assert values['C/x']['source'] == 'lin_c/v1 parameterisation default'
    # each value names the steps whose model uses it; x only c-alone's, the target replaces it
    assert {n: (v['used_by'], v['in_target']) for n, v in values.items()} == {
        'A/p': (['a-alone', 'chain'], True), 'C/q': (['chain', 'c-alone'], True),
        'C/k': (['chain', 'c-alone'], True), 'C/x': (['c-alone'], False)}


@pytest.mark.unit
def test_every_step_needs_its_own_params_for_id(library):
    os.remove(os.path.join(library['lin_b/fit_b'], 'fit_b_params_for_id.json'))
    with pytest.raises(WorkflowError, match='params_for_id file .* does not exist'):
        resolve_workflow(load_workflow(library['twin_split']))


def _library_step(library, step_id, module_type, name):
    directory = library[f'{module_type}/{name}']
    return {'id': step_id,
            'model': {'module_type': module_type, 'version': 'v1', 'parameterisation': name},
            'obs_data': os.path.join(directory, f'{name}_obs_data.json'),
            'params_for_id': os.path.join(directory, f'{name}_params_for_id.json')}


def _with_joint_step(library, **keys):
    raw = _raw(library, 'twin_split')
    raw['steps'].append(dict(_library_step(library, 'joint', 'twin', 'joint'), **keys))
    path = os.path.join(library['twin/split'], 'recalibrated_workflow.json')
    with open(path, 'w') as f:
        json.dump(raw, f)
    return path


@pytest.mark.unit
def test_a_parameter_calibrated_by_unrelated_steps_is_refused(library):
    """joint calibrates p of A and of B, as fit_a and fit_b do, and takes from neither: the
    target would be given two values of each. A step that takes from the others replaces
    theirs, with no warning."""
    import warnings
    with pytest.raises(WorkflowError) as refused:
        resolve_workflow(load_workflow(_with_joint_step(library)), target_overlap='error')
    message = str(refused.value)
    assert 'the target twin/v1/split is given 2 parameter(s)' in message
    assert '"p_mod__A" by \'fit_a\' and \'joint\'' in message
    assert '"p_mod__B" by \'fit_b\' and \'joint\'' in message
    assert '"kind": "combine", "combine_from": ["fit_a", "joint"]' in message
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        resolve_workflow(load_workflow(_with_joint_step(library, fixed_from=['fit_a', 'fit_b'])))


@pytest.mark.integration
def test_a_posterior_is_the_prior_of_a_parameter_the_step_also_calibrates(library, tmp_path):
    # #835: fit_a's posterior is rest's prior on p of A, which rest's params_for_id lists too
    raw = _raw(library)
    raw['workflow_name'] = 'chain_prior_own'
    raw['steps'][0].update(store_distribution=True, settings={
        'UQ_options': {'num_steps': 40, 'num_walkers': 4, 'burn_in': 0.5}})
    raw['steps'][1].pop('fixed_from')
    raw['steps'][1].update(priors_from=['fit_a'], settings={
        'param_id_method': 'genetic_algorithm',
        'optimiser_options': {'objective_function': 'likelihood', 'num_calls_to_function': 800}})
    params = os.path.join(library['chain/rest'], 'rest_params_for_id.json')
    write_params_for_id(params, params_for_id_entries(params) + [
        {'targets': ['mod/A/p'], 'min': 0.5, 'max': 4.0, 'prior': 'normal',
         'prior_params': {'prior_mean': 1.0}}])
    path = os.path.join(library['chain/rest'], 'prior_own_workflow.json')
    _write_json(path, raw)
    out = str(tmp_path / 'run')
    assert run_calibration_workflow(path, output_dir=out)['complete']
    rest = _read_json(os.path.join(out, 'rest', 'step_result.json'))
    assert rest['priors'][0]['parameters'] == ['p_mod__A']
    entries = params_for_id_entries(os.path.join(out, 'rest', 'rest_params_for_id.json'))
    assert [e['targets'] for e in entries] == [['mod/C/q'], ['mod/A/p']]
    assert {k: entries[1][k] for k in ('min', 'max', 'prior')} == \
        {'min': 0.5, 'max': 4.0, 'prior': 'uniform'}
    assert 'prior_params' not in entries[1]


@pytest.mark.integration
def test_the_later_calibration_of_a_parameter_is_merged(library, tmp_path):
    result = run_calibration_workflow(_with_joint_step(library, fixed_from=['fit_a', 'fit_b']),
                                      output_dir=str(tmp_path / 'run'))
    assert result['complete']
    sources = {r['parameterisation_name']: r['from_step'] for r in result['merged_parameters']}
    assert sources == {'A/p': 'joint', 'B/p': 'joint'}


@pytest.mark.integration
def test_a_step_calibrates_a_parameter_it_would_be_given_fixed(library, tmp_path):
    # rest takes fit_a's values as fixed but also calibrates p of A itself: its own wins
    params = os.path.join(library['chain/rest'], 'rest_params_for_id.json')
    write_params_for_id(params, params_for_id_entries(params) + [
        {'targets': ['mod/A/p'], 'min': 0.1, 'max': 5.0, 'name_for_plotting': 'p_mod__A'}])
    result = run_calibration_workflow(library['chain_rest'], output_dir=str(tmp_path / 'run'))
    sources = {r['parameterisation_name']: r['from_step'] for r in result['merged_parameters']}
    assert sources == {'A/p': 'rest', 'C/q': 'rest'}
    step = _read_json(str(tmp_path / 'run' / 'rest' / 'step_result.json'))
    assert step['fixed'] == []


@pytest.mark.unit
def test_a_step_must_land_in_the_target(library):
    raw = _raw(library)
    raw['steps'].append(_library_step(library, 'fit_b', 'lin_b', 'fit_b'))
    with pytest.raises(WorkflowError, match='not a submodule of chain'):
        resolve_workflow(parse_workflow(raw, path=library['chain_rest']))


@pytest.mark.unit
def test_an_ambiguous_submodule_must_be_named(library):
    version_dir = os.path.join(library['modules'], 'double', 'versions', 'v1')
    os.makedirs(os.path.join(version_dir, 'parameterisations', 'default'))
    sub = {'module_type': 'lin_a', 'module_subtype': 'v1', 'inp_instances': [], 'out_instances': []}
    write_supermodule(version_dir, {
        'module_type': 'double', 'module_subtype': 'v1', 'module_format': 'supermodule',
        'default_parameterisation': 'default',
        'submodules': [dict(sub, name='A1'), dict(sub, name='A2')]})
    write_parameters(os.path.join(version_dir, 'parameterisations', 'default',
                                  'default_parameters.json'), [], MODULE)
    raw = {'workflow_name': 'double', 'module_library_dirs': [library['modules']],
           'target': {'module_type': 'double', 'version': 'v1', 'parameterisation': 'default'},
           'steps': [_library_step(library, 'fit_a', 'lin_a', 'fit_a')]}
    with pytest.raises(WorkflowError, match=r"\['A1', 'A2'\] in double/v1/default; say which"):
        resolve_workflow(parse_workflow(raw))
    raw['steps'][0]['submodule'] = 'A2'
    resolved = resolve_workflow(parse_workflow(raw))
    assert resolved.steps['fit_a'].place == 'A2'


@pytest.mark.unit
def test_a_type_in_two_libraries_resolves_to_the_one_generation_uses(library, tmp_path):
    """A (module_type, version) defined in two module sources is taken from the most specific
    one (the first module_library_dir), as generation takes it. The workflow read every config
    file into one registry before, so the copy it resolved could differ from the copy generation
    used. The copies here are identical, so no ModuleShadowWarning is given."""
    import shutil
    first = str(tmp_path / 'first' / 'modules')
    shutil.copytree(library['modules'], first)
    with open(library['twin_split']) as f:
        raw = json.load(f)
    raw['module_library_dirs'] = [first, library['modules']]
    from libcuflynx.utilities.module_library import ModuleShadowWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        resolved = resolve_workflow(parse_workflow(raw, path=library['twin_split']))
    assert not [w for w in caught if isinstance(w.message, ModuleShadowWarning)]
    assert resolved.target.entry['config_path'].startswith(first)
    assert all(step.model.entry['config_path'].startswith(first)
               for step in resolved.steps.values())


# --------------------------------------------------------------------------------------------
# stored distributions and joint priors (no simulation)
# --------------------------------------------------------------------------------------------

def _distribution(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    cov = np.array([[0.04, 0.03], [0.03, 0.09]])
    samples = rng.multivariate_normal([2.0, 3.0], cov, size=n)
    parameters = [DistributionParameter([['mod', 'a']], 0.1, 5.0, transform_for_bounds(0.1, 5.0)),
                  DistributionParameter([['mod', 'b']], 0.0, np.inf,
                                        transform_for_bounds(0.0, np.inf))]
    return StoredDistribution(parameters, samples), samples


@pytest.mark.unit
@pytest.mark.parametrize('kind', ['mvnormal', 'normal', 'kde'])
def test_a_stored_distribution_reproduces_its_samples(kind):
    distribution, samples = _distribution()
    draws = distribution.sample(4000, rng=1, kind=kind)
    assert np.allclose(draws.mean(axis=0), samples.mean(axis=0), atol=0.03)
    assert np.allclose(draws.std(axis=0), samples.std(axis=0), rtol=0.1)
    correlation = np.corrcoef(draws.T)[0, 1]
    if kind == 'normal':
        assert abs(correlation) < 0.1
    else:
        assert correlation == pytest.approx(np.corrcoef(samples.T)[0, 1], abs=0.1)
    # draws respect the bounds, and the density is zero outside them
    assert np.all((draws[:, 0] > 0.1) & (draws[:, 0] < 5.0) & (draws[:, 1] > 0.0))
    assert distribution.logpdf([0.05, 3.0], kind=kind) == -np.inf
    assert distribution.logpdf([2.0, -1.0], kind=kind) == -np.inf
    assert np.isfinite(distribution.logpdf([2.0, 3.0], kind=kind))
    # inflating the variance widens it
    wide = distribution.sample(4000, rng=1, kind=kind, inflate=4.0)
    assert wide[:, 1].std() > 1.5 * draws[:, 1].std()


def _model_name(target):
    return naming.model_name(*target.split('/', 1))


@pytest.mark.unit
def test_a_prior_replaces_the_prior_of_a_parameter_the_step_calibrates(tmp_path):
    # the step's own a keeps its bounds and becomes uniform; b, not its own, gets the prior's
    source = write_params_for_id(tmp_path / 'own.json', [
        {'targets': ['mod/a'], 'min': 1.0, 'max': 4.0, 'prior': 'normal',
         'prior_params': {'prior_mean': 2.5}},
        {'targets': ['mod/c'], 'min': 0.0, 'max': 1.0}])
    distribution, _ = _distribution()
    distribution.parameters[1] = DistributionParameter([['mod', 'b']], 0.0, 9.0, 'logit')
    out = tmp_path / 'out.json'
    _write_params_for_id_with_priors(str(source), str(out), [(None, distribution)], 's',
                                     _model_name)
    assert params_for_id_entries(out) == [
        {'targets': ['mod/a'], 'min': 1.0, 'max': 4.0, 'prior': 'uniform'},
        {'targets': ['mod/c'], 'min': 0.0, 'max': 1.0},
        {'targets': ['mod/b'], 'min': 0.0, 'max': 9.0, 'name_for_plotting': 'b_mod',
         'prior': 'uniform'}]


@pytest.mark.unit
@pytest.mark.parametrize('own', [[['mod/a', 'mod/c']], [['mod/a'], ['mod/b']]])
def test_a_prior_grouped_unlike_the_step_s_entries_is_refused(tmp_path, own):
    source = write_params_for_id(tmp_path / 'own.json', [
        {'targets': targets, 'min': 0.1, 'max': 4.0} for targets in own])
    distribution, _ = _distribution()
    distribution.parameters = [DistributionParameter([['mod', 'a'], ['mod', 'b']], 0.1, 5.0,
                                                     'logit')]
    from types import SimpleNamespace
    with pytest.raises(WorkflowError, match='Group them in one entry'):
        _write_params_for_id_with_priors(str(source), str(tmp_path / 'out.json'),
                                         [(SimpleNamespace(step='fit'), distribution)], 's',
                                         _model_name)


@pytest.mark.unit
def test_the_density_integrates_to_one_on_the_parameter_scale():
    distribution, _ = _distribution()
    a = np.linspace(0.1, 5.0, 401)[1:-1]
    b = np.linspace(0.0, 8.0, 401)[1:]
    grid = np.array(np.meshgrid(a, b, indexing='ij')).reshape(2, -1).T
    density = np.exp(distribution.logpdf(grid)).reshape(len(a), len(b))
    from scipy.integrate import trapezoid
    total = trapezoid(trapezoid(density, b, axis=1), a)
    assert total == pytest.approx(1.0, abs=0.01)


@pytest.mark.unit
def test_a_stored_distribution_round_trips_and_renames(tmp_path):
    distribution, samples = _distribution(n=50)
    chain = samples.reshape(25, 2, 2)
    distribution.save(str(tmp_path / 'distribution'), chain=chain)
    loaded = StoredDistribution.load(str(tmp_path))
    assert np.array_equal(loaded.samples, samples)
    assert loaded.names == ['a_mod', 'b_mod']
    assert set(_read_json(str(tmp_path / 'distribution' / 'stats.json'))['parameters']) == \
        {'a_mod', 'b_mod'}
    mapped = loaded.mapped_into('soma__i_M')
    assert mapped.names == ['a_mod__soma__i_M', 'b_mod__soma__i_M']
    assert mapped.subset(['b_mod__soma__i_M']).names == ['b_mod__soma__i_M']
    from_chain = StoredDistribution.from_chain(chain, distribution.parameters, burn_in_index=5)
    assert from_chain.samples.shape == (40, 2)


@pytest.mark.unit
def test_joint_priors_add_to_the_log_prior():
    from libcuflynx.param_id.paramID import ParamID
    engine = object.__new__(ParamID)
    engine.param_id_info = {'param_prior_types': None, 'param_mins': np.array([0.0, 0.0, 0.0]),
                            'param_maxs': np.array([10.0, 10.0, 10.0]),
                            'param_names_for_gen': [['x_mod'], ['a_mod'], ['b_mod']]}
    engine.joint_priors = []
    assert engine.get_lnprior_from_params([1.0, 2.0, 3.0]) == 0.0
    seen = []
    engine.set_joint_priors([(['b_mod', 'a_mod'], lambda v: seen.append(list(v)) or -1.5)])
    assert engine.get_lnprior_from_params([1.0, 2.0, 3.0]) == -1.5
    assert seen == [[3.0, 2.0]]
    engine.set_joint_priors([(['a_mod'], lambda v: -np.inf)])
    assert engine.get_lnprior_from_params([1.0, 2.0, 3.0]) == -np.inf
    # the per-parameter bounds still apply
    engine.set_joint_priors([(['a_mod'], lambda v: 0.0)])
    assert engine.get_lnprior_from_params([1.0, 20.0, 3.0]) == -np.inf
    with pytest.raises(ValueError, match='not a calibrated parameter'):
        engine.set_joint_priors([(['nope'], lambda v: 0.0)])


# --------------------------------------------------------------------------------------------
# running (generation + calibration; each run is a few seconds)
# --------------------------------------------------------------------------------------------

def _simulate(model_path, names):
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(model_path=model_path, model_type='cellml',
                                   solver='CVODE_myokit', dt=0.1, sim_time=1.0, pre_time=0.0)
    helper.run()
    return {n: float(np.asarray(helper.get_results([n], flatten=True)[0]).ravel()[-1])
            for n in names}


def _calibrate_joint(library, out_dir):
    """The twin/joint parameterisation calibrated the ordinary way: one obs_data, one
    params_for_id."""
    from libcuflynx.scripts.param_id_run_script import run_param_id
    target = Target('twin', 'v1', 'joint')
    generated = generate_parameterisation(target, os.path.join(out_dir, 'model'), 'joint',
                                          library_inputs={'module_library_dirs':
                                                          [library['modules']]})
    inp = copy.deepcopy(OPTIMISER_SETTINGS)
    inp.update({'file_prefix': 'joint', 'model_type': 'cellml', 'DEBUG': False, 'do_ad': False,
                'do_ia': False, 'do_uq': False, 'UQ_options': {},
                'resources_dir': generated['resources_dir'],
                'generated_models_dir': generated['generated_models_dir'],
                'input_param_file': 'joint_parameters.json',
                'param_id_obs_path': os.path.join(library['twin/joint'], 'joint_obs_data.json'),
                'params_for_id_file': os.path.join(library['twin/joint'],
                                                   'joint_params_for_id.json'),
                'param_id_output_dir': os.path.join(out_dir, 'param_id')})
    outcome = run_param_id(inp)
    best = np.load(os.path.join(outcome['output_dir'], 'best_param_vals.npy'))
    return {'A/p': float(best[0]), 'B/p': float(best[1])}


@pytest.mark.integration
def test_calibrating_independent_parts_apart_matches_calibrating_them_together(library,
                                                                               tmp_path):
    result = run_calibration_workflow(library['twin_split'],
                                      output_dir=str(tmp_path / 'split'))
    assert result['complete'] and result['order'] == ['fit_a', 'fit_b']
    split = _merged(result)

    joint = _calibrate_joint(library, str(tmp_path / 'joint'))

    assert split.keys() == joint.keys() == {'A/p', 'B/p'}
    for name in split:
        assert split[name] == pytest.approx(joint[name], rel=1e-4)
    assert split['A/p'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)
    assert split['B/p'] == pytest.approx(np.sqrt(Y_B / 3), rel=1e-4)

    # the merged target model and the jointly calibrated model predict the same observables
    calibrated_joint = generate_parameterisation(
        Target('twin', 'v1', 'joint'), str(tmp_path / 'joint_calibrated'), 'joint_calibrated',
        [{'variable_name': f'mod__{sub}/p', 'units': 'dimensionless',
          'value': repr(joint[f'{sub}/p']), 'data_reference': 'joint calibration'}
         for sub in ('A', 'B')],
        library_inputs={'module_library_dirs': [library['modules']]})
    names = ['mod__A/y', 'mod__B/y']
    merged_outputs = _simulate(result['target_model']['model_path'], names)
    joint_outputs = _simulate(calibrated_joint['model_path'], names)
    for name in names:
        assert merged_outputs[name] == pytest.approx(joint_outputs[name], rel=1e-4)
    assert merged_outputs['mod__A/y'] == pytest.approx(Y_A, abs=STD_A * 1e-3)
    assert merged_outputs['mod__B/y'] == pytest.approx(Y_B, abs=STD_B * 1e-3)

    # each step was calibrated with its own params_for_id, and only its own parameter
    for step_id, param_vessel in (('fit_a', 'mod'), ('fit_b', 'mod')):
        step = _read_json(str(tmp_path / 'split' / step_id / 'step_result.json'))
        assert step['inputs']['params_for_id']['path'].endswith(f'{step_id}_params_for_id.json')
        # the copy the run used: the one its manifest names, in the working dir's inputs/
        from libcuflynx.utilities.cuflynx_study import read_study
        study = read_study(os.path.join(os.path.dirname(step['param_id_output_dir']),
                                        f'{step_id}_cuflynx_study.json'))
        assert os.path.basename(study['params_for_id']) == f'{step_id}_params_for_id.json'
        entries = params_for_id_entries(study['params_for_id'])
        assert [e['targets'] for e in entries] == [[f'{param_vessel}/p']]
        assert [c['model_name'] for c in step['calibrated']] == ['p_mod']


@pytest.mark.integration
def test_fixed_values_flow_into_the_supermodule_and_editing_obs_data_redoes_it(library,
                                                                              tmp_path):
    out = str(tmp_path / 'chain')
    events = []
    result = run_calibration_workflow(library['chain_rest'], output_dir=out,
                                      progress=events.append)
    merged = _merged(result)
    assert merged['A/p'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)
    assert merged['C/q'] == pytest.approx(np.sqrt(Z_C - Y_A), rel=1e-4)
    assert [(e['event'], e.get('step')) for e in events] == [
        ('workflow_started', None), ('step_started', 'fit_a'), ('step_finished', 'fit_a'),
        ('step_started', 'rest'), ('step_finished', 'rest'), ('workflow_finished', None)]

    rest = _read_json(os.path.join(out, 'rest', 'step_result.json'))
    assert [(f['model_name'], f['from_step']) for f in rest['fixed']] == [('p_mod__A', 'fit_a')]
    # the generated step model's parameters, named as the model names them
    generated = {r['variable_name']: float(r['value']) for r in model_parameter_rows(
        os.path.join(os.path.dirname(rest['model_path']), 'rest_parameters.json'))}
    assert generated['p_mod__A'] == pytest.approx(merged['A/p'], rel=1e-12)

    # change fit_a's data: everything downstream changes with it
    obs_path = os.path.join(library['lin_a/fit_a'], 'fit_a_obs_data.json')
    obs = _read_json(obs_path)
    obs['data_items'][0]['value'] = 4.5
    _write_json(obs_path, obs)
    with pytest.raises(WorkflowError, match='has changed since "fit_a" ran'):
        run_calibration_workflow(library['chain_rest'], output_dir=out, from_step='rest')
    merged = _merged(run_calibration_workflow(library['chain_rest'], output_dir=out))
    assert merged['A/p'] == pytest.approx(1.5, rel=1e-4)
    assert merged['C/q'] == pytest.approx(np.sqrt(Z_C - 4.5), rel=1e-4)

    # rerunning only the last step reuses fit_a; editing rest's own data needs no more
    obs_path = os.path.join(library['chain/rest'], 'rest_obs_data.json')
    obs = _read_json(obs_path)
    obs['data_items'][0]['value'] = 20.5
    _write_json(obs_path, obs)
    events = []
    result = run_calibration_workflow(library['chain_rest'], output_dir=out, only='rest',
                                      progress=events.append, write_calibrated=True)
    assert ('step_skipped', 'fit_a') in [(e['event'], e.get('step')) for e in events]
    assert _merged(result)['C/q'] == pytest.approx(4.0, rel=1e-4)

    # the merged set, in the target parameterisation's naming, next to its parameters
    written = {r['variable_name']: r
               for r in read_parameters(result['calibrated_parameters_file'], MODULE)}
    assert result['calibrated_parameters_file'] == os.path.join(
        library['chain/rest'], 'rest_calibrated_parameters.json')
    assert float(written['A/p']['value']) == pytest.approx(1.5, rel=1e-6)
    assert float(written['C/q']['value']) == pytest.approx(4.0, rel=1e-6)
    assert 'step rest' in written['C/q']['data_reference']

    run = load_workflow_run(out)
    assert run['result']['complete'] and set(run['steps']) == {'fit_a', 'rest'}

    from libcuflynx.calibration_workflow import workflow_status
    status = workflow_status(library['chain_rest'], out)
    assert status['complete'] and status['steps']['rest']['status'] == 'done'
    # fit_a's data changes: fit_a is stale, and so is rest, which took its value
    obs_path = os.path.join(library['lin_a/fit_a'], 'fit_a_obs_data.json')
    obs = _read_json(obs_path)
    obs['data_items'][0]['value'] = 5.0
    _write_json(obs_path, obs)
    status = workflow_status(library['chain_rest'], out)
    assert status['steps']['fit_a']['stale'] and status['steps']['rest']['stale']
    assert not status['complete']


@pytest.mark.integration
def test_each_step_result_keeps_the_libcuflynx_version_that_ran_it(library, tmp_path,
                                                                   monkeypatch):
    from libcuflynx.calibration_workflow import runner
    out = str(tmp_path / 'chain')
    monkeypatch.setattr(runner, '_libcuflynx_version', lambda: '0.9.2')
    run_calibration_workflow(library['chain_rest'], output_dir=out)
    monkeypatch.setattr(runner, '_libcuflynx_version', lambda: '0.9.3')
    events = []
    run_calibration_workflow(library['chain_rest'], output_dir=out, only='rest',
                             progress=events.append)
    assert ('step_skipped', 'fit_a') in [(e['event'], e.get('step')) for e in events]
    versions = {s: _read_json(os.path.join(out, s, 'step_result.json'))['libcuflynx_version']
                for s in ('fit_a', 'rest')}
    assert versions == {'fit_a': '0.9.2', 'rest': '0.9.3'}
    assert _read_json(os.path.join(out, 'workflow_result.json'))['libcuflynx_version'] == '0.9.3'


@pytest.mark.integration
def test_a_result_from_a_model_the_step_no_longer_runs_never_reaches_the_target(library, tmp_path):
    """#852: after a step's model changes, its old result's parameters stayed in the target."""
    from libcuflynx.calibration_workflow import workflow_status
    from libcuflynx.calibration_workflow.runner import workflow_model
    out = str(tmp_path / 'run')
    path, raw = library['twin_split'], _raw(library, 'twin_split')
    assert run_calibration_workflow(path, output_dir=out)['left_out'] == []

    # fit_a becomes another parameterisation, with the same files otherwise
    raw['steps'][0]['model']['parameterisation'] = 'default'
    _write_json(path, raw)
    status = workflow_status(path, out)
    assert {s: (v['stale'], v['model_changed']) for s, v in status['steps'].items()} == {
        'fit_a': (True, True), 'fit_b': (False, False)}
    with pytest.warns(UserWarning, match=r"takes nothing from \['fit_a'\]"):
        result = run_calibration_workflow(path, output_dir=out, only='fit_b')
    assert set(_merged(result)) == {'B/p'}
    assert result['left_out'] == ['fit_a'] and not result['complete']
    view = workflow_model(path, 'target', output_dir=out, work_dir=str(tmp_path / 'view'))
    assert view['stale'] == ['fit_a'] and [c['from_step'] for c in view['calibrated']] == ['fit_b']
    with pytest.raises(WorkflowError, match='a model they no longer run'):
        with pytest.warns(UserWarning, match='takes nothing from'):
            run_calibration_workflow(path, output_dir=out, only='fit_b', write_calibrated=True)

    # a run of the stale steps runs it again, and only it
    events = []
    result = run_calibration_workflow(path, output_dir=out, stale_only=True,
                                      progress=events.append)
    assert [e['step'] for e in events if e['event'] == 'step_started'] == ['fit_a']
    assert set(_merged(result)) == {'A/p', 'B/p'} and result['complete']

    # a result recorded before library_modules was an input is judged by its model alone
    result_path = os.path.join(out, 'fit_a', 'step_result.json')
    old = _read_json(result_path)
    del old['inputs']['library_modules']
    _write_json(result_path, old)
    assert workflow_status(path, out)['complete']
    raw['steps'][0]['model']['parameterisation'] = 'fit_a'
    _write_json(path, raw)
    assert workflow_status(path, out)['steps']['fit_a']['model_changed']


@pytest.mark.integration
def test_a_step_that_took_values_from_a_changed_model_gives_the_target_nothing(library, tmp_path):
    """A combine step's inputs do not change with the model of the step it takes from."""
    out = str(tmp_path / 'run')
    run_calibration_workflow(library['chain_rest'], output_dir=out)
    raw = _raw(library, 'chain_rest')
    raw['steps'][0]['model']['parameterisation'] = 'default'
    _write_json(library['chain_rest'], raw)
    from libcuflynx.calibration_workflow import workflow_status
    steps = workflow_status(library['chain_rest'], out)['steps']
    assert steps['fit_a']['model_changed'] and steps['rest']['model_changed']


@pytest.mark.integration
def test_a_failing_step_is_reported_and_stops_the_workflow(library, tmp_path):
    write_params_for_id(os.path.join(library['lin_a/fit_a'], 'fit_a_params_for_id.json'),
                        [{'targets': ['mod/not_a_param'], 'min': 0.1, 'max': 5,
                          'name_for_plotting': 'x'}])
    events = []
    with pytest.raises(Exception):
        run_calibration_workflow(library['chain_rest'], output_dir=str(tmp_path / 'fail'),
                                 progress=events.append)
    kinds = [(e['event'], e.get('step')) for e in events]
    assert ('step_failed', 'fit_a') in kinds
    assert ('step_started', 'rest') not in kinds


@pytest.mark.integration
@pytest.mark.slow
def test_a_stored_posterior_becomes_the_prior_of_a_later_step(library, tmp_path):
    uq = {'num_steps': 200, 'num_walkers': 8, 'burn_in': 0.5}
    raw = _raw(library)
    raw['workflow_name'] = 'chain_prior'
    raw['steps'][0].update(store_distribution=True, settings={'UQ_options': uq})
    raw['steps'][1].pop('fixed_from')
    raw['steps'][1].update(priors_from=[{'step': 'fit_a', 'kind': 'mvnormal'}],
                           store_distribution=True, settings={'UQ_options': uq})
    path = os.path.join(library['chain/rest'], 'prior_workflow.json')
    _write_json(path, raw)
    out = str(tmp_path / 'prior')
    result = run_calibration_workflow(path, output_dir=out)

    fit_a = StoredDistribution.load(os.path.join(out, 'fit_a'))
    assert fit_a.names == ['p_mod']
    # y = 2 p^2, std 0.08 at y = 8: sd(p) = 0.08 / (4 p) = 0.01
    assert np.median(fit_a.samples) == pytest.approx(2.0, abs=0.01)
    assert np.std(fit_a.samples) == pytest.approx(0.01, rel=0.5)

    rest = _read_json(os.path.join(out, 'rest', 'step_result.json'))
    assert rest['priors'][0]['parameters'] == ['p_mod__A']
    # with priors and a cost-minimising optimiser, the values are the posterior's medians
    assert rest['point_estimate'] == 'posterior_median'
    targets = [e['targets'] for e in
               params_for_id_entries(os.path.join(out, 'rest', 'rest_params_for_id.json'))]
    assert targets == [['mod/C/q'], ['mod/A/p']]
    posterior = StoredDistribution.load(os.path.join(out, 'rest'))
    p_a = posterior.marginal('p_mod__A')
    # z = 2 p_A^2 + q^2 alone is a ridge; the prior from fit_a is what pins p_A
    assert np.median(p_a) == pytest.approx(2.0, abs=0.03)
    assert np.std(p_a) < 0.03
    merged = _merged(result)
    assert merged['A/p'] == pytest.approx(2.0, abs=0.03)
    assert merged['C/q'] == pytest.approx(3.0, abs=0.1)


@pytest.mark.integration
def test_a_tab_shows_each_model_with_the_values_available_so_far(library, tmp_path):
    from libcuflynx.calibration_workflow import workflow_model

    out, work = str(tmp_path / 'run'), str(tmp_path / 'views')

    def parameters(view):
        return {r['variable_name']: float(r['value'])
                for r in model_parameter_rows(view['parameters_path'])}

    rest = workflow_model(library['chain_rest'], 'rest', output_dir=out, work_dir=work)
    assert rest['kind'] == 'step' and rest['waiting_for'] == ['fit_a'] and rest['fixed'] == []
    assert rest['obs_data_path'].endswith('rest_obs_data.json')
    assert os.path.isfile(rest['flat_model_path'])
    assert parameters(rest)['p_mod__A'] == 1.0     # the parameterisation default, nothing fixed yet

    run_calibration_workflow(library['chain_rest'], output_dir=out, only='fit_a')
    rest = workflow_model(library['chain_rest'], 'rest', output_dir=out, work_dir=work)
    assert rest['waiting_for'] == [] and rest['calibrated'] == []
    assert [(f['model_name'], f['from_step']) for f in rest['fixed']] == [('p_mod__A', 'fit_a')]
    assert parameters(rest)['p_mod__A'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)

    fit_a = workflow_model(library['chain_rest'], 'fit_a', output_dir=out, work_dir=work)
    assert fit_a['place'] == 'A' and fit_a['param_id_output_dir']
    assert parameters(fit_a)['p_mod'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)

    target = workflow_model(library['chain_rest'], 'target', output_dir=out, work_dir=work)
    assert target['kind'] == 'target' and target['step_id'] == 'rest'
    assert target['waiting_for'] == ['rest']
    assert [c['model_name'] for c in target['calibrated']] == ['p_mod__A']
    assert parameters(target)['p_mod__A'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)

    # an edited input marks the result it fed as stale
    obs_path = os.path.join(library['lin_a/fit_a'], 'fit_a_obs_data.json')
    obs = _read_json(obs_path)
    obs['data_items'][0]['std'] = 0.1
    _write_json(obs_path, obs)
    assert workflow_model(library['chain_rest'], 'rest', output_dir=out,
                          work_dir=work)['stale'] == ['fit_a']


@pytest.mark.integration
def test_a_steps_best_fit_npz_holds_the_whole_experiment(library, tmp_path):
    """A calibration step run by the workflow saves every sub-experiment of an experiment in
    its best-fit npz, on one time axis after the warm-up, not the last sub-experiment alone."""
    from libcuflynx.calibration_workflow import workflow_model

    obs_path = os.path.join(library['lin_a/fit_a'], 'fit_a_obs_data.json')
    obs = _read_json(obs_path)
    obs['protocol_info'].update({'pre_times': [5.0], 'sim_times': [[1.0, 2.0]]})
    _write_json(obs_path, obs)
    out = str(tmp_path / 'run')
    run_calibration_workflow(library['chain_rest'], output_dir=out, only='fit_a')

    fit_a = workflow_model(library['chain_rest'], 'fit_a', output_dir=out,
                           work_dir=str(tmp_path / 'views'))
    with np.load(os.path.join(fit_a['param_id_output_dir'],
                              'all_outputs_with_best_param_vals_exp_0.npz')) as data:
        t = data['environment.time']
        assert t[0] == pytest.approx(0.0) and t[-1] == pytest.approx(3.0), (t[0], t[-1])
        assert np.all(np.diff(t) > 0)
        for key in data.files:
            assert data[key].size in (1, t.size), (key, data[key].shape, t.shape)


@pytest.mark.integration
def test_the_target_waits_only_for_steps_that_give_it_values(library, tmp_path):
    """A sweep, or a point step, that has not run gives the target nothing: the target's tab
    does not list it among the steps it is waiting for."""
    from libcuflynx.calibration_workflow import workflow_model
    path = _hand_then_rest(library, ['hand'])
    raw = _read_json(path)
    raw['steps'].append({'id': 'dose', 'kind': 'sweep', 'on_target': True,
                         'settings': {'dt': 1.0, 'sim_time': 2.0},
                         'sweep': {'outputs': ['mod__C/z'], 'parameters': {}}})
    _write_json(path, raw)
    target = workflow_model(path, 'target', output_dir=str(tmp_path / 'run'),
                            work_dir=str(tmp_path / 'views'), validate=False)
    assert target['waiting_for'] == ['rest']


@pytest.mark.integration
def test_a_tab_can_skip_the_trial_run_of_the_model_it_generates(library, tmp_path, monkeypatch):
    """validate=False: the same model files, without the Myokit compile generation ends with
    (the caller runs the model itself)."""
    from libcuflynx.calibration_workflow import workflow_model
    from libcuflynx.generators.CVSCellMLGenerator import CVS0DCellMLGenerator

    out = str(tmp_path / 'run')
    trial_runs = []
    validate_with_myokit = CVS0DCellMLGenerator._validate_with_myokit

    def counted(self, cellml_path):
        trial_runs.append(cellml_path)
        return validate_with_myokit(self, cellml_path)

    monkeypatch.setattr(CVS0DCellMLGenerator, '_validate_with_myokit', counted)
    checked = workflow_model(library['chain_rest'], 'rest', output_dir=out,
                             work_dir=str(tmp_path / 'checked'))
    assert len(trial_runs) == 1
    quick = workflow_model(library['chain_rest'], 'rest', output_dir=out,
                           work_dir=str(tmp_path / 'quick'), validate=False)
    assert len(trial_runs) == 1
    for key in ('model_path', 'flat_model_path', 'parameters_path'):
        with open(checked[key]) as a, open(quick[key]) as b:
            assert a.read() == b.read(), key
    target = workflow_model(library['chain_rest'], 'target', output_dir=out,
                            work_dir=str(tmp_path / 'quick'), validate=False)
    assert os.path.isfile(target['flat_model_path']) and len(trial_runs) == 1


@pytest.mark.integration
def test_a_run_made_step_by_step_writes_its_calibrated_parameters_where_asked(library,
                                                                              tmp_path):
    from libcuflynx.calibration_workflow import write_calibrated_parameters_to

    out, path = str(tmp_path / 'run'), str(tmp_path / 'send' / 'chain_parameters.json')
    run_calibration_workflow(library['chain_array'], output_dir=out, only='a-alone')
    with pytest.raises(WorkflowError, match=r"steps \['chain'\] have no current result"):
        write_calibrated_parameters_to(library['chain_array'], out, path)
    run_calibration_workflow(library['chain_array'], output_dir=out, from_step='chain')
    before = {name: open(os.path.join(library['arrays'], name), 'rb').read()
              for name in sorted(os.listdir(library['arrays']))
              if os.path.isfile(os.path.join(library['arrays'], name))}
    assert write_calibrated_parameters_to(library['chain_array'], out, path) == path
    rows = {r['variable_name']: r for r in read_parameters(path)}
    assert float(rows['A/p']['value']) == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)
    assert float(rows['C/q']['value']) == pytest.approx(np.sqrt(Z_C - Y_A), rel=1e-4)
    assert rows['C/k']['value'] == '1.0'                # not calibrated: as in the target
    assert 'step chain' in rows['C/q']['data_reference']
    # only path is written: the target's own files are as they were, and nothing is added
    assert {name: open(os.path.join(library['arrays'], name), 'rb').read()
            for name in sorted(os.listdir(library['arrays']))
            if os.path.isfile(os.path.join(library['arrays'], name))} == before

    obs_path = os.path.join(library['arrays'], 'data', 'chain_obs.json')
    obs = _read_json(obs_path)
    obs['data_items'][0]['std'] = 0.2
    _write_json(obs_path, obs)
    with pytest.raises(WorkflowError, match=r"steps \['chain'\]"):
        write_calibrated_parameters_to(library['chain_array'], out, path)


@pytest.mark.integration
def test_a_module_array_steps_derivations_read_the_steps_obs_data(library, tmp_path):
    '''A module array's derivations file, and the files it names, go with it into a step's
    model, and the step's obs_data gives the series a python derivation reads: here C/k is the
    mean of the series input item k_trace, so z = 2 + k q^2 = Z_C at q = 2.'''
    arrays = library['arrays']
    os.makedirs(os.path.join(arrays, 'derivations'))
    with open(os.path.join(arrays, 'derivations', 'gain.py'), 'w') as f:
        f.write("def gain(inputs, units):\n    return {'k': inputs['trace']['value'].mean()}\n")
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'k_C', 'inputs': {'trace': {'input_item': 'k_trace'}},
         'outputs': {'k': 'C/k'}, 'python': 'derivations/gain.py:gain'}]})
    obs_path = os.path.join(arrays, 'data', 'chain_obs.json')
    obs = _read_json(obs_path)
    k = (Z_C - 2.0) / 4.0
    obs['input_items'] = [{'data_item_name': 'k_trace', 'data_type': 'series',
                           'value': [k - 0.5, k, k + 0.5], 'obs_dt': 0.1,
                           'unit': 'dimensionless', 'data_reference': 'for the test'}]
    _write_json(obs_path, obs)
    raw = _read_json(library['chain_array'])
    raw['steps'] = [dict(raw['steps'][1], fixed_from=[])]
    path = os.path.join(arrays, 'chain_k.json')
    _write_json(path, raw)

    result = run_calibration_workflow(path, output_dir=str(tmp_path / 'run'))
    merged = _merged(result)
    assert merged['C/q'] == pytest.approx(2.0, rel=1e-4)
    # the value the derivation gave at the fit goes to the target, which has no obs_data
    (row,) = [r for r in result['merged_parameters'] if r['parameterisation_name'] == 'C/k']
    assert row['value'] == pytest.approx(k) and row['origin'] == 'derived'
    from libcuflynx.utilities.parameters_file import read_parameter_rows
    target = {r['variable_name']: r for r in
              read_parameter_rows(result['target_model']['parameters_path'])}
    assert float(target[row['host_name']]['value']) == pytest.approx(k)
    # and is in the step's calibrated model
    (step_id,) = result['steps']
    step = _read_json(os.path.join(str(tmp_path / 'run'), result['steps'][step_id]['result']))
    (derived,) = step['derived']
    assert derived['model_name'] == row['model_name'] and derived['value'] == pytest.approx(k)
    with open(step['calibrated_model']) as f:
        values = re.findall(rf'<variable[^>]*name="{derived["model_name"]}"[^>]*initial_value="([^"]+)"',
                            f.read())
    assert [float(v) for v in values] == [pytest.approx(k)]


GAIN_CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="gain">
  <component name="derivation">
    <variable name="K" units="dimensionless" initial_value="0"/>
    <variable name="frac" units="dimensionless" initial_value="0.8"/>
    <variable name="H" units="dimensionless" initial_value="0"/>
    <variable name="k" units="dimensionless"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>k</ci><apply><times/><ci>frac</ci><ci>K</ci><ci>H</ci></apply></apply>
    </math>
  </component>
</model>
'''


@pytest.mark.integration
def test_a_cellml_derivations_value_at_the_fit_reaches_the_target(library, tmp_path):
    '''A step's CellML derivation sets C/k = frac K H, from the input item K, its own fixed
    constant frac, which the parameters file sets (derivation_k_C/frac), and the global H = 1
    that only it reads; z = 2 + k q^2 = Z_C at q = 2. The target, generated without the
    derivation, gets the derived k and leaves out the derivation's own parameter and H (#950).'''
    arrays = library['arrays']
    os.makedirs(os.path.join(arrays, 'derivations'))
    with open(os.path.join(arrays, 'derivations', 'gain.cellml'), 'w') as f:
        f.write(GAIN_CELLML)
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'k_C', 'inputs': {'K': {'input_item': 'K'}, 'H': {'parameter': 'H'}},
         'fixed_constants': ['frac'],
         'outputs': {'k': 'C/k'}, 'cellml': 'derivations/gain.cellml'}]})
    parameters_path = os.path.join(arrays, 'chain_parameters.json')
    parameters = _read_json(parameters_path)
    parameters['derivation_k_C'] = {'frac': {'value': 0.5, 'units': 'dimensionless',
                                             'data_reference': 'for the test'}}
    parameters.setdefault('global', {})['H'] = {'value': 1.0, 'units': 'dimensionless',
                                                'data_reference': 'for the test'}
    _write_json(parameters_path, parameters)
    obs_path = os.path.join(arrays, 'data', 'chain_obs.json')
    obs = _read_json(obs_path)
    k = (Z_C - 2.0) / 4.0
    obs['input_items'] = [{'data_item_name': 'K', 'value': 2 * k, 'std': 0.1,
                           'unit': 'dimensionless', 'data_reference': 'for the test'}]
    _write_json(obs_path, obs)
    raw = _read_json(library['chain_array'])
    raw['steps'] = [dict(raw['steps'][1], fixed_from=[])]
    path = os.path.join(arrays, 'chain_k.json')
    _write_json(path, raw)

    result = run_calibration_workflow(path, output_dir=str(tmp_path / 'run'))
    assert _merged(result)['C/q'] == pytest.approx(2.0, rel=1e-4)
    (row,) = [r for r in result['merged_parameters'] if r['parameterisation_name'] == 'C/k']
    assert row['value'] == pytest.approx(k) and row['origin'] == 'derived'
    from libcuflynx.utilities.parameters_file import read_parameter_rows
    target = {r['variable_name']: r for r in
              read_parameter_rows(result['target_model']['parameters_path'])}
    assert float(target[row['host_name']]['value']) == pytest.approx(k)
    assert not [name for name in target if 'derivation_' in name]
    assert 'H' not in target


DOUBLE_CELLML = GAIN_CELLML.replace('name="gain"', 'name="double"').replace(
    '<variable name="K" units="dimensionless" initial_value="0"/>\n', '').replace(
    '<variable name="frac" units="dimensionless" initial_value="0.8"/>\n', '').replace(
    '<variable name="H" units="dimensionless" initial_value="0"/>',
    '<variable name="a" units="dimensionless" initial_value="0"/>').replace(
    '<variable name="k" units="dimensionless"/>', '<variable name="H" units="dimensionless"/>').replace(
    '<apply><eq/><ci>k</ci><apply><times/><ci>frac</ci><ci>K</ci><ci>H</ci></apply></apply>',
    '<apply><eq/><ci>H</ci><apply><plus/><ci>a</ci><ci>a</ci></apply></apply>')


@pytest.mark.integration
@pytest.mark.parametrize('case', ['python_H', 'kept_H', 'intermediate_H'])
def test_a_cellml_derivation_reading_another_derivations_value_reaches_the_target(
        library, tmp_path, case):
    """C/k = frac K H (the CellML derivation k_C), with H from a derivation h: a Python one
    (H = 2 a), a CellML one whose H the parameters file sets by hand (so the model uses the
    file's 1, not h's 2 a), or a CellML one setting a global H with no row. In each the model
    has H = 1, so the fit gives q = 2, and the target gets the k the model had (#954)."""
    arrays = library['arrays']
    os.makedirs(os.path.join(arrays, 'derivations'))
    with open(os.path.join(arrays, 'derivations', 'gain.cellml'), 'w') as f:
        f.write(GAIN_CELLML)
    with open(os.path.join(arrays, 'derivations', 'double.cellml'), 'w') as f:
        f.write(DOUBLE_CELLML)
    with open(os.path.join(arrays, 'derivations', 'double.py'), 'w') as f:
        f.write("def double(inputs, units):\n    return {'H': 2 * inputs['a']}\n")
    a = 3.0 if case == 'kept_H' else 0.5
    h = {'name': 'h', 'inputs': {'a': {'input_item': 'a'}}, 'outputs': {'H': 'global/H'}}
    h.update({'python': 'derivations/double.py:double'} if case == 'python_H'
             else {'cellml': 'derivations/double.cellml'})
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'k_C', 'inputs': {'K': {'input_item': 'K'}, 'H': {'parameter': 'global/H'}},
         'fixed_constants': ['frac'], 'outputs': {'k': 'C/k'},
         'cellml': 'derivations/gain.cellml'}, h]})
    parameters_path = os.path.join(arrays, 'chain_parameters.json')
    parameters = _read_json(parameters_path)
    parameters['derivation_k_C'] = {'frac': {'value': 0.5, 'units': 'dimensionless',
                                             'data_reference': 'for the test'}}
    if case == 'python_H':
        # a stale stored value: the model and the target take the derivation's
        parameters.setdefault('global', {})['H'] = {
            'value': 7.0, 'units': 'dimensionless', 'data_reference': 'derived; derivation h',
            'origin': 'derived', 'derivation': 'h'}
    elif case == 'kept_H':
        parameters.setdefault('global', {})['H'] = {
            'value': 1.0, 'units': 'dimensionless', 'data_reference': 'for the test',
            'origin': 'set_by_hand', 'reason': 'for the test'}
    _write_json(parameters_path, parameters)
    obs_path = os.path.join(arrays, 'data', 'chain_obs.json')
    obs = _read_json(obs_path)
    k = (Z_C - 2.0) / 4.0
    obs['input_items'] = [
        {'data_item_name': name, 'value': value, 'std': 0.1, 'unit': 'dimensionless',
         'data_reference': 'for the test'} for name, value in (('K', 2 * k), ('a', a))]
    _write_json(obs_path, obs)
    raw = _read_json(library['chain_array'])
    raw['steps'] = [dict(raw['steps'][1], fixed_from=[])]
    path = os.path.join(arrays, 'chain_k.json')
    _write_json(path, raw)

    result = run_calibration_workflow(path, output_dir=str(tmp_path / 'run'))
    assert _merged(result)['C/q'] == pytest.approx(2.0, rel=1e-4)
    from libcuflynx.utilities.parameters_file import read_parameter_rows
    target = {r['variable_name']: r for r in
              read_parameter_rows(result['target_model']['parameters_path'])}
    (row,) = [r for r in result['merged_parameters'] if r['parameterisation_name'] == 'C/k']
    assert float(target[row['host_name']]['value']) == pytest.approx(k, rel=1e-6)
    if case == 'intermediate_H':
        assert 'H' not in target


TWICE_CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="twice">
  <component name="derivation">
    <variable name="a" units="dimensionless" initial_value="0.5"/>
    <variable name="q" units="dimensionless"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>q</ci><apply><plus/><ci>a</ci><ci>a</ci></apply></apply>
    </math>
  </component>
</model>
'''


@pytest.fixture
def derived_chain(library, tmp_path):
    """``run(how, later=..., steps=..., calibrates=...)``: a workflow whose step ``derives`` fits C/q
    to z = Z_C in a chain that derives C/k = 2 C/q (a ``how`` derivation), and whose step ``later``
    fits A/p to z = 2 Z_C, by default in the target, a chain that stores k = 1. Returns the
    result, ``later``'s step result and its workflow file."""
    arrays = library['arrays']
    for name in ('module_array', 'parameters'):
        shutil.copy(os.path.join(arrays, f'chain_{name}.json'),
                    os.path.join(arrays, f'derived_{name}.json'))
    with open(os.path.join(arrays, 'twice.cellml'), 'w') as f:
        f.write(TWICE_CELLML)
    with open(os.path.join(arrays, 'twice.py'), 'w') as f:
        f.write("def twice(inputs, units):\n    return {'q': 2 * inputs['a']}\n")
    obs = _read_json(os.path.join(arrays, 'data', 'chain_obs.json'))
    for item in obs['data_items']:
        item['value'] = 2 * Z_C
    _write_json(os.path.join(arrays, 'data', 'later_obs.json'), obs)

    def run(how, later=None, steps=(), calibrates='A/p'):
        _write_json(os.path.join(arrays, 'derived_derivations.json'), {'derivations': [
            {'name': 'k_C', 'inputs': {'a': {'parameter': 'C/q'}}, 'outputs': {'q': 'C/k'},
             how: {'cellml': 'twice.cellml', 'python': 'twice.py:twice'}[how]}]})
        _write_json(os.path.join(arrays, 'data', 'later_params.json'), {'version': 1, 'params': [
            {'targets': [calibrates], 'min': 0.1, 'max': 20.0, 'name_for_plotting': 'v'}]})
        raw = _read_json(library['chain_array'])
        raw['steps'] = [
            {'id': 'derives', 'model': 'derived_module_array.json',
             'obs_data': 'data/chain_obs.json', 'params_for_id': 'data/chain_params.json'},
            *steps,
            {'id': 'later', 'model': 'chain_module_array.json', 'obs_data': 'data/later_obs.json',
             'params_for_id': 'data/later_params.json', 'fixed_from': ['derives'], **(later or {})}]
        raw['steps'][-1] = {k: v for k, v in raw['steps'][-1].items() if v is not None}
        path = os.path.join(arrays, 'derived_chain.json')
        _write_json(path, raw)
        result = run_calibration_workflow(path, output_dir=str(tmp_path / 'run'))
        return result, _read_json(str(tmp_path / 'run' / 'later' / 'step_result.json')), path
    return run


def _generated_values(generated):
    """``{(module, parameter): value}`` of A/p, C/q and C/k in a generated model's parameters."""
    from libcuflynx.utilities.parameters_file import read_parameter_rows
    rows = {r['variable_name']: float(r['value'])
            for r in read_parameter_rows(generated['parameters_path'])}
    return rows['A/p'], rows['C/q'], rows['C/k']


@pytest.mark.integration
@pytest.mark.parametrize('how', ['cellml', 'python'])
def test_a_derived_value_reaches_a_later_step_whose_model_does_not_derive_it(
        derived_chain, tmp_path, how):
    """The later step is fitted at the k the first derived at its fit, as the target is: the
    target then gives the z the later step fitted (#957)."""
    result, step, path = derived_chain(how)
    p, q, k = _generated_values(result['target_model'])
    assert k == pytest.approx(2 * q, rel=1e-6) and k != pytest.approx(1.0, rel=0.1)
    assert 2 * p ** 2 + k * q ** 2 == pytest.approx(2 * Z_C, rel=1e-3)
    fixed = {r['model_name']: r for r in step['fixed']}
    assert fixed['k_C']['value'] == pytest.approx(k)
    assert (fixed['k_C']['origin'], fixed['k_C']['from_step']) == ('derived', 'derives')
    # the views show the models the steps ran and the target
    for view, listed in (('later', 'fixed'), ('target', 'calibrated')):
        shown = workflow_model(path, view, output_dir=str(tmp_path / 'run'),
                               work_dir=str(tmp_path / 'views'))
        assert _generated_values(shown) == pytest.approx((p, q, k)), view
        row, = [r for r in shown[listed] if r['model_name'] == 'k_C']
        assert row['value'] == pytest.approx(k) and row['origin'] == 'derived'


@pytest.mark.integration
def test_an_on_target_step_is_given_the_targets_derived_value(derived_chain):
    result, step, _ = derived_chain('python', {'kind': 'simulate', 'on_target': True,
                                               'simulate': {'outputs': ['C/z']},
                                               'params_for_id': None, 'model': None,
                                               'fixed_from': None})
    assert _generated_values(step['generated']) == pytest.approx(
        _generated_values(result['target_model']))
    assert {r['model_name']: r.get('origin') for r in step['fixed']} == {
        'q_C': None, 'k_C': 'derived'}


@pytest.mark.integration
@pytest.mark.parametrize('case, how', [('own_derivation', 'cellml'), ('own_derivation', 'python'),
                                       ('set_by_hand', 'python'), ('calibrates_it', 'python'),
                                       ('subset', 'python')])
def test_a_derived_value_gives_way(derived_chain, case, how):
    """To the later model's own derivation, a value set by hand (whichever source comes first),
    the later step's own calibration, and a ``fixed_from`` that names what to fix."""
    hand = {'id': 'hand', 'kind': 'set', 'set': [
        {'parameter': 'C/k', 'value': 5.0, 'reason': 'a test'}]}
    _, step, _ = {
        'own_derivation': lambda: derived_chain(how, {'model': 'derived_module_array.json'}),
        'set_by_hand': lambda: derived_chain(how, {'fixed_from': ['hand', 'derives']}, [hand]),
        'calibrates_it': lambda: derived_chain(how, calibrates='C/k'),
        'subset': lambda: derived_chain(
            how, {'fixed_from': [{'step': 'derives', 'parameters': ['q_C']}]})}[case]()
    fixed = {r['model_name']: r for r in step['fixed']}
    assert 'q_C' in fixed
    assert fixed.get('k_C', {}).get('origin') == ('set_by_hand' if case == 'set_by_hand' else None)
    if case in ('set_by_hand', 'subset'):
        assert _generated_values(step['generated'])[2] == (5.0 if case == 'set_by_hand' else 1.0)


SHADOW_CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="shadow">
  <component name="parameters_global">
    <variable name="q" units="dimensionless" initial_value="5" interface="public"/>
  </component>
  <component name="lib">
    <variable name="q" units="dimensionless" interface="public"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><ci>q</ci><cn xmlns:cellml="http://www.cellml.org/cellml/2.0#" cellml:units="dimensionless">1</cn></apply></math>
  </component>
  <component name="C"><variable name="q" units="dimensionless" interface="public"/></component>
  <connection component_1="lib" component_2="C"><map_variables variable_1="q" variable_2="q"/></connection>
</model>
'''


@pytest.mark.unit
@pytest.mark.parametrize('name, value', [('C/q', 1.0), ('global/q', 5.0), ('q', 5.0)])
def test_a_library_derived_input_is_never_taken_from_a_global_of_its_name(tmp_path, name, value):
    '''C/q (a library derivation's 1) is read from C, never from the model's global q = 5;
    a global name is read from the globals (#954, review-backend's r_shadow).'''
    from types import SimpleNamespace
    from libcuflynx.calibration_workflow.runner import _fill_from_model
    path = tmp_path / 'shadow_calibrated.cellml'
    path.write_text(SHADOW_CELLML)
    doc = {'schema_version': 1}
    derivation = SimpleNamespace(inputs={'a': ('parameter', name)})
    _fill_from_model(doc, [derivation], str(path), SimpleNamespace(in_model=lambda p: p))
    where = doc['C']['q'] if name == 'C/q' else doc['global']['q']
    assert where == {'value': value, 'units': 'dimensionless'}


@pytest.mark.integration
@pytest.mark.parametrize('q_from', ['fixed', 'calibrated_k'])
def test_a_cellml_derivation_reading_a_library_derived_parameter_reaches_the_target(
        library, tmp_path, q_from):
    '''lin_c's default parameterisation derives C/q = 2 a, with a its fixed 0.5 (q = 1) or C/k
    (q = 2 k); the array's own CellML derivation sets A/p = 2 C/q, and the step calibrates C/k
    to z = 2 p^2 + k q^2 = Z_C. C/q is not a parameter of the generated model, so A/p is taken
    from the step's calibrated model: the target gets the fitted model's p (#954).'''
    params_dir = os.path.join(library['modules'], 'lin_c', 'versions', 'v1',
                              'parameterisations', 'default')
    with open(os.path.join(params_dir, 'twice.cellml'), 'w') as f:
        f.write(TWICE_CELLML)
    libq = {'name': 'libq', 'outputs': {'q': 'q'}, 'cellml': 'twice.cellml'}
    libq.update({'inputs': {}, 'fixed_constants': ['a']} if q_from == 'fixed'
                else {'inputs': {'a': {'parameter': 'k'}}})
    _write_json(os.path.join(params_dir, 'default_derivations.json'), {'derivations': [libq]})
    arrays = library['arrays']
    os.makedirs(os.path.join(arrays, 'derivations'))
    with open(os.path.join(arrays, 'derivations', 'twice.cellml'), 'w') as f:
        f.write(TWICE_CELLML)
    _write_json(os.path.join(arrays, 'chain_derivations.json'), {'derivations': [
        {'name': 'ownp', 'inputs': {'a': {'parameter': 'C/q'}}, 'outputs': {'q': 'A/p'},
         'cellml': 'derivations/twice.cellml'}]})
    parameters_path = os.path.join(arrays, 'chain_parameters.json')
    parameters = _read_json(parameters_path)
    del parameters['C']['q']
    parameters['A']['p'].update(origin='derived', derivation='ownp')
    _write_json(parameters_path, parameters)
    _write_json(os.path.join(arrays, 'data', 'k_params.json'), {'version': 1, 'params': [
        {'targets': ['C/k'], 'min': 0.1, 'max': 20.0, 'name_for_plotting': 'k_C'}]})
    raw = _read_json(library['chain_array'])
    raw['steps'] = [dict(raw['steps'][1], fixed_from=[], params_for_id='data/k_params.json')]
    path = os.path.join(arrays, 'chain_k.json')
    _write_json(path, raw)

    result = run_calibration_workflow(path, output_dir=str(tmp_path / 'run'))
    k = _merged(result)['C/k']
    q = 1.0 if q_from == 'fixed' else 2 * k
    assert 2 * (2 * q) ** 2 + k * q ** 2 == pytest.approx(Z_C, rel=1e-3)
    from libcuflynx.utilities.parameters_file import read_parameter_rows
    target = {r['variable_name']: r for r in
              read_parameter_rows(result['target_model']['parameters_path'])}
    (row,) = [r for r in result['merged_parameters'] if r['parameterisation_name'] == 'A/p']
    assert row['origin'] == 'derived'
    assert float(target[row['host_name']]['value']) == pytest.approx(2 * q, rel=1e-6)


@pytest.mark.unit
def test_calibrated_values_replace_their_rows_and_new_ones_are_added(tmp_path):
    from libcuflynx.calibration_workflow.runner import write_calibrated_parameters

    class _Target:
        kind = 'library'
        paths = (('A',), ('C',))
        parameters_path = str(tmp_path / 'rest_parameters.json')

        def file(self, suffix):
            return str(tmp_path / f'rest_{suffix}')

    write_parameters(_Target.parameters_path, 'variable_name,units,value,data_reference,sourced\n'
                     'A/p,dimensionless,1.0,a,yes\nC/q,dimensionless,1.0,c,\n'
                     'global/T,kelvin,300,t,\n', MODULE)
    before = open(_Target.parameters_path).read()
    # what the target's model used: its file's values, and C/s from a submodule's default
    generated = str(tmp_path / 'target_parameters.json')
    write_parameters(generated, 'variable_name,units,value,data_reference\n'
                     'mod__A/p,dimensionless,1.0,a\nmod__C/q,dimensionless,1.0,c\n'
                     'mod__C/s,dimensionless,5.0,from c/v1 parameterisation default: s\n'
                     'T,kelvin,300,t\n')
    merged = [{'model_name': 'p_mod__A', 'parameterisation_name': 'A/p', 'value': 2.0,
               'units': 'dimensionless', 'from_step': 'fit_a'},
              {'model_name': 'q_mod__C', 'parameterisation_name': 'C/q', 'value': 3.0,
               'units': 'dimensionless', 'from_step': 'rest'},
              {'model_name': 'r_mod__A', 'parameterisation_name': 'A/r', 'value': 4.0,
               'units': 'dimensionless', 'from_step': 'fit_a'},
              {'model_name': 'T', 'parameterisation_name': 'global/T', 'value': 310.0,
               'units': 'kelvin', 'from_step': 'rest'}]
    path = write_calibrated_parameters(_Target(), merged, 'wf', generated_path=generated)
    assert path == str(tmp_path / 'rest_calibrated_parameters.json')
    rows = {r['variable_name']: r for r in read_parameters(path, MODULE)}
    assert {n: float(r['value']) for n, r in rows.items()} == \
        {'global/T': 310.0, 'A/p': 2.0, 'C/q': 3.0, 'C/s': 5.0, 'A/r': 4.0}
    # a value the target's file does not set keeps its source; a calibrated one has its own
    assert rows['C/s']['data_reference'] == 'from c/v1 parameterisation default: s'
    assert rows['C/q']['data_reference'].startswith('calibrated by workflow wf, step rest')
    # a calibrated value is no longer sourced; its data_reference says where it came from
    assert rows['A/p']['sourced'] == 'no' and 'step fit_a' in rows['A/p']['data_reference']
    # a calibrated value says so in its origin
    assert {n for n, r in rows.items() if r.get('origin') == 'calibrated'} == \
        {'global/T', 'A/p', 'C/q', 'A/r'}
    assert rows['A/r']['units'] == 'dimensionless'
    assert open(_Target.parameters_path).read() == before


@pytest.mark.unit
def test_a_nested_submodule_is_named_as_a_path():
    from types import SimpleNamespace
    from libcuflynx.calibration_workflow.resolve import _submodule_path
    target = {'submodules': [{'name': 'soma', 'module_type': 'S', 'module_subtype': 'v'},
                             {'name': 'x', 'module_type': 'M', 'module_subtype': 'v'}],
              'module_format': 'supermodule'}
    supermodules = {('S', 'v'): {'submodules': [{'name': 'i_M', 'module_type': 'M',
                                                 'module_subtype': 'v'}]}}

    def step(submodule):
        return SimpleNamespace(id='s', submodule=submodule,
                               model=Target('M', 'v', 'p'))

    workflow_target = Target('T', 'v', 'p')
    for name in ('soma/i_M', 'soma__i_M'):
        assert _submodule_path(step(name), workflow_target, target, supermodules) == 'soma__i_M'
    with pytest.raises(WorkflowError, match='"submodule" is "soma_i_M"'):
        _submodule_path(step('soma_i_M'), workflow_target, target, supermodules)
    assert _submodule_path(step('x'), workflow_target, target, supermodules) == 'x'
    with pytest.raises(WorkflowError, match=r"is at \['soma/i_M', 'x'\]"):
        _submodule_path(step('i_M'), workflow_target, target, supermodules)
    with pytest.raises(WorkflowError, match='say which with "submodule"'):
        _submodule_path(step(None), workflow_target, target, supermodules)


# --------------------------------------------------------------------------------------------
# module arrays: a workflow outside the module library's layout
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_module_array_steps_keep_their_vessel_names(library):
    steps = {s['id']: s for s in plan_workflow(library['chain_array'])['steps']}
    assert steps['a-alone']['calibrates'] == [{'model_name': 'p_A', 'target_model_name': 'p_A',
                                               'target_parameterisation_name': 'A/p'}]
    assert steps['chain']['fixed_from'] == [{'from_step': 'a-alone', 'model_name': 'p_A',
                                             'in_step': 'p_A'}]


@pytest.mark.unit
def test_a_vessel_map_renames_a_module_array_into_the_target(library):
    arrays = library['arrays']
    _write_json(os.path.join(arrays, 'aorta_module_array.json'), [
        {'name': 'aorta', 'module_type': 'lin_a', 'module_subtype': 'v1',
         'parameterisation': 'default', 'inp_instances': [], 'out_instances': []}])
    write_parameters(os.path.join(arrays, 'aorta_parameters.json'),
                     'variable_name,units,value,data_reference\naorta/p,dimensionless,1.0,x\n')
    write_params_for_id(os.path.join(arrays, 'data', 'aorta_params.json'),
                        [{'targets': ['aorta/p'], 'min': 0.1, 'max': 5.0,
                          'name_for_plotting': 'p'}])
    raw = _raw(library, 'chain_array')
    raw['steps'][0].update(model='aorta_module_array.json', params_for_id='data/aorta_params.json')
    with pytest.raises(WorkflowError, match='lands on module "aorta"'):
        resolve_workflow(parse_workflow(raw, path=library['chain_array']))
    raw['steps'][0]['module_map'] = {'aorta': 'A'}
    steps = {s['id']: s for s in plan_workflow(parse_workflow(raw, path=library['chain_array']))
             ['steps']}
    assert steps['a-alone']['calibrates'][0]['target_model_name'] == 'p_A'
    # the chain receives the value under its own name
    assert steps['chain']['fixed_from'][0]['in_step'] == 'p_A'


@pytest.mark.unit
def test_a_library_module_is_placed_in_a_module_array_target(library):
    raw = _raw(library, 'chain_array')
    raw['steps'][0] = _library_step(library, 'a-alone', 'lin_a', 'fit_a')
    workflow = parse_workflow(raw, path=library['chain_array'])
    steps = {s['id']: s for s in plan_workflow(workflow)['steps']}
    # lin_a occurs once in the chain array, as record A
    assert steps['a-alone']['place'] == 'A'
    assert steps['a-alone']['calibrates'][0]['target_model_name'] == 'p_A'
    assert steps['chain']['fixed_from'][0]['in_step'] == 'p_A'
    raw['steps'][0]['module'] = 'C'
    with pytest.raises(WorkflowError, match=r"lin_a v1 is at \['A'\]"):
        resolve_workflow(parse_workflow(raw, path=library['chain_array']))


@pytest.mark.integration
def test_a_workflow_of_module_arrays_runs_and_writes_beside_the_target(library, tmp_path):
    result = run_calibration_workflow(library['chain_array'], output_dir=str(tmp_path / 'run'),
                                      write_calibrated=True)
    merged = _merged(result)
    assert merged['A/p'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)
    assert merged['C/q'] == pytest.approx(np.sqrt(Z_C - Y_A), rel=1e-4)
    chain = _read_json(str(tmp_path / 'run' / 'chain' / 'step_result.json'))
    assert [(f['model_name'], f['from_step']) for f in chain['fixed']] == [('p_A', 'a-alone')]
    assert set(chain['inputs']) == {'obs_data', 'params_for_id', 'parameters', 'module_array',
                                    'settings', 'module_library', 'library_modules'}
    assert result['calibrated_parameters_file'] == os.path.join(
        library['arrays'], 'chain_calibrated_parameters.json')
    written = {r['variable_name']: r for r in read_parameters(result['calibrated_parameters_file'])}
    # the target's own rows take the values; the uncalibrated k keeps its own and its source
    assert float(written['A/p']['value']) == pytest.approx(np.sqrt(Y_A / 2), rel=1e-6)
    assert float(written['C/q']['value']) == pytest.approx(np.sqrt(Z_C - Y_A), rel=1e-6)
    assert written['C/k']['value'] == '1.0' and 'doe2020gain' in written['C/k']['data_reference']


@pytest.mark.integration
def test_a_workflow_in_a_one_copy_working_dir_is_used_where_it_is(library, tmp_path):
    """In a working dir keeping one copy per input (a git repo), the workflow is not packed and
    its steps' inputs are named where they are, so a rerun adds no file under inputs/."""
    from libcuflynx.utilities.cuflynx_study import keep_one_copy, read_study
    keep_one_copy(str(tmp_path))
    out = str(tmp_path / 'run')
    run_calibration_workflow(library['chain_array'], output_dir=out)
    assert not os.path.exists(os.path.join(out, 'inputs', 'workflows'))
    study = read_study(os.path.join(out, 'chain_array_cuflynx_study.json'))
    assert study['workflow']['source'] == library['chain_array']
    steps = {s['id']: s for s in study['workflow']['steps']}
    assert os.path.realpath(steps['a-alone']['obs_data']).startswith(
        os.path.realpath(tmp_path / 'library'))

    def inputs():
        return sorted(os.path.join(root, f) for root, _, names in
                      os.walk(os.path.join(out, 'inputs')) for f in names
                      if not f.endswith('.yaml') and f != 'index.json')
    first = inputs()
    run_calibration_workflow(library['chain_array'], output_dir=out)
    assert inputs() == first


@pytest.mark.integration
def test_a_workflow_records_itself_in_one_study_manifest(library, tmp_path):
    from libcuflynx.utilities.cuflynx_study import read_index, read_study
    out = str(tmp_path / 'run')
    run_calibration_workflow(library['chain_array'], output_dir=out, write_calibrated=True)
    study = read_study(os.path.join(out, 'chain_array_cuflynx_study.json'))
    workflow = study['workflow']
    # the workflow's inputs are packed into the working dir, in a folder dated when it was
    # first used, and the manifest names the copies
    [dated] = os.listdir(os.path.join(out, 'inputs', 'workflows', 'chain_array'))
    packed = os.path.join(out, 'inputs', 'workflows', 'chain_array', dated)
    [version] = [v for v in read_index(out) if v['kind'] == os.path.join('workflows', 'chain_array')]
    assert version['folder'] == os.path.relpath(packed, out)
    assert version['file'] == 'calibration_workflow.json'
    assert workflow['name'] == 'chain_array' and workflow['complete']
    assert workflow['file'] == os.path.join(out, 'calibration_workflow.json')
    assert workflow['source'] == os.path.join(packed, 'calibration_workflow.json')
    assert workflow['result'] == os.path.join(out, 'workflow_result.json')
    # the target, as the workflow names it and as it was generated with the merged values
    assert workflow['target']['model']['module_array'] == os.path.join(
        packed, 'inputs', '_target', 'chain_module_array.json')
    assert workflow['target']['generated_model'] == study['model']
    assert os.path.isfile(study['model'])
    # an output written outside the working dir, beside the target, is named where it is
    assert workflow['target']['calibrated_parameters'] == os.path.join(
        library['arrays'], 'chain_calibrated_parameters.json')
    steps = {s['id']: s for s in workflow['steps']}
    assert [s['id'] for s in workflow['steps']] == ['a-alone', 'chain']
    assert steps['chain']['fixed_from'] == ['a-alone'] and steps['chain']['status'] == 'done'
    assert steps['a-alone']['obs_data'] == os.path.join(packed, 'inputs', 'a-alone', 'a_obs.json')
    # each step's own manifest, a single calibration, links back to the workflow's
    for step_id, step in steps.items():
        own = read_study(step['manifest'])
        assert own['workflow'] == {'manifest': os.path.join(out, 'chain_array_cuflynx_study.json'),
                                   'step': step_id}
        assert own['runs'][0]['dir'] == step['run']
        # its inputs are the workflow's packed copies, not new ones
        assert own['obs_data'] == step['obs_data']

    # every input is in the working dir: a second run copies none again, and the folder
    # zipped and unzipped elsewhere, with the originals gone, resolves inside itself
    def inputs():
        return sorted(os.path.join(root, f) for root, _, names in
                      os.walk(os.path.join(out, 'inputs')) for f in names)
    first = inputs()
    run_calibration_workflow(library['chain_array'], output_dir=out)
    assert inputs() == first
    archive = shutil.make_archive(str(tmp_path / 'run'), 'zip', out)
    moved = str(tmp_path / 'moved' / 'run')
    shutil.unpack_archive(archive, moved)
    shutil.rmtree(out)
    aside = str(tmp_path / 'arrays_aside')
    os.rename(library['arrays'], aside)
    manifests = [os.path.join(root, f) for root, _, names in os.walk(moved) for f in names
                 if f.endswith('_cuflynx_study.json')]
    assert len(manifests) == 3
    for manifest in manifests:
        with open(manifest) as handle:
            text = handle.read()
        # the one absolute path: the calibrated parameters written beside the target
        assert text.count('"/') == text.count('chain_calibrated_parameters.json'), \
            [line for line in text.splitlines() if '"/' in line]
        moved_study = read_study(manifest)
        paths = [moved_study[k] for k in ('model', 'obs_data', 'params_for_id')
                 if moved_study.get(k)]
        paths += [e['dir'] for e in moved_study['runs']]
        block = moved_study['workflow']
        paths += [block['manifest']] if 'manifest' in block else [
            block['file'], block['source'], block['result'],
            block['target']['model']['module_array']] + [
            p for s in block['steps'] for p in (s['obs_data'], s['run'], s['manifest'],
                                               s['model']['module_array'])]
        for path in paths:
            assert os.path.commonpath([path, moved]) == moved and os.path.exists(path), path
    os.rename(aside, library['arrays'])

    # cuflynx_study_copy_inputs: false packs nothing and names the inputs where they are
    raw = _read_json(library['chain_array'])
    raw['settings']['cuflynx_study_copy_inputs'] = False
    in_place = os.path.join(library['arrays'], 'in_place.json')
    _write_json(in_place, raw)
    run_calibration_workflow(in_place, output_dir=str(tmp_path / 'in_place'))
    assert not os.path.exists(str(tmp_path / 'in_place' / 'inputs'))
    raw_study = _read_json(str(tmp_path / 'in_place' / 'chain_array_cuflynx_study.json'))
    assert raw_study['study_dir'] == str(tmp_path / 'in_place')
    assert raw_study['workflow']['source'] == in_place

    # write_cuflynx_study: false writes no manifest, for the workflow or its steps
    raw = _read_json(library['chain_array'])
    raw['settings']['write_cuflynx_study'] = False
    quiet = os.path.join(library['arrays'], 'quiet.json')
    _write_json(quiet, raw)
    run_calibration_workflow(quiet, output_dir=str(tmp_path / 'quiet'))
    found = [f for _, _, files in os.walk(str(tmp_path / 'quiet')) for f in files
             if f.endswith('_cuflynx_study.json')]
    assert found == []


# --------------------------------------------------------------------------------------------
# steps that are not calibrations: sensitivity, reduction, emulation, identifiability
# --------------------------------------------------------------------------------------------

def _analysed(library, edit):
    raw = _raw(library, 'chain_analysed')
    edit(raw)
    return lambda: parse_workflow(raw, path=library['chain_analysed'])


def _steps(raw):
    return {s['id']: s for s in raw['steps']}


def _reduce_options(raw):
    return _steps(raw)['reduce']['settings']['param_reduction_options']


@pytest.mark.unit
@pytest.mark.parametrize('edit, message', [
    (lambda w: _steps(w)['screen'].update(kind='screening'), r"kind: 'screening' is not one of"),
    (lambda w: _steps(w)['reduce'].update(model=_steps(w)['screen']['model']),
     "a reduction step reads a sensitivity step's results and has no \['model'\]"),
    (lambda w: _steps(w)['reduce'].pop('sensitivity_from'), "needs sensitivity_from and has no params_for_id"),
    (lambda w: _reduce_options(w).update(n_params=0), r"n_params: 0 is less than the minimum of 1"),
    (lambda w: _reduce_options(w).update(criterion='median'), r"criterion: 'median' is not one of"),
    (lambda w: _reduce_options(w).update(method='pca', criterion='mean'),
     "criterion is not read by method 'pca'"),
    (lambda w: _reduce_options(w).pop('n_params'), 'a "sobol" reduction needs n_params'),
    (lambda w: _reduce_options(w).update(output_dir='elsewhere'),
     r"'output_dir' was unexpected"),
    (lambda w: _steps(w)['reduce'].update(settings={}),
     "'param_reduction_options' is a required property"),
    (lambda w: w.update(settings={'param_reduction_options': {}}),
     "workflow's settings have no param_reduction_options; .*that step's \"settings\""),
    (lambda w: _steps(w)['fit'].update(settings={'param_reduction_options': {}}),
     'step "fit" is not a reduction step'),
    (lambda w: _steps(w)['reduce']['settings'].update(sa_options={'method': 'sobol'}),
     "'sa_options' was unexpected"),
    (lambda w: _steps(w)['reduce'].update(reduction={'top_n': 1}), "'reduction' was unexpected"),
    (lambda w: _steps(w)['reduce'].update(sensitivity_from='fit_a'),
     '"sensitivity_from" names "fit_a", a calibration step; it takes a sensitivity step'),
    (lambda w: _steps(w)['screen']['settings']['sa_options'].update(method='local'),
     'reads Sobol indices'),
    (lambda w: _steps(w)['screen'].update(settings={}), 'needs "sa_options"'),
    (lambda w: _steps(w)['ia'].update(result_from='screen'),
     '"result_from" names "screen", a sensitivity step'),
    (lambda w: _steps(w)['fit'].update(fixed_from=['screen']),
     '"fixed_from" names "screen", a sensitivity step'),
    (lambda w: _steps(w)['fit'].update(params_for_id=_steps(w)['ia']['params_for_id']),
     'not both'),
    (lambda w: _steps(w)['fit'].update(result_from='fit_a'), 'a calibration step has no '
                                                             '"result_from"'),
    (lambda w: _steps(w)['screen'].update(store_distribution=True), 'for calibration steps'),
    (lambda w: _steps(w)['fit'].update(model={'module_type': 'lin_a', 'version': 'v1',
                                              'parameterisation': 'fit_a'}),
     'which is of a different model'),
    (lambda w: _steps(w)['fit'].update(reduction={'top_n': 1}), "'reduction' was unexpected"),
])
def test_invalid_analysis_steps_say_why(library, edit, message):
    with pytest.raises(WorkflowError, match=message):
        _analysed(library, edit)()


def _emulated(library):
    """chain_rest with ``rest`` calibrated, and Sobol-screened, on an emulator of the chain."""
    raw = _raw(library)
    fit_a, rest = raw['steps']
    on_emulator = {k: v for k, v in rest.items() if k != 'fixed_from'}
    raw['steps'] = [
        fit_a,
        dict(rest, id='emulate', kind='emulation', settings={'emulator_settings': {
            'num_train_samples': 32, 'sample_type': 'sobol', 'random_seed': 0, 'min_r2': 0.9,
            'n_iter': 2, 'n_splits': 2, 'models': 'PolynomialRegression'}}),
        dict(on_emulator, emulator_from='emulate'),
        dict(on_emulator, id='screen', kind='sensitivity', emulator_from='emulate',
             settings={'sa_options': {'method': 'sobol', 'sample_type': 'saltelli',
                                      'num_samples': 16}})]
    return raw


@pytest.mark.unit
@pytest.mark.parametrize('edit, message', [
    (lambda w: w['steps'][2].update(fixed_from=['fit_a']), 'no "fixed_from" or'),
    (lambda w: w['steps'][3].update(result_from='fit_a'), 'no "fixed_from" or "result_from"'),
    (lambda w: w['steps'][2].update(model=w['steps'][0]['model']),
     'names a different model'),
    (lambda w: w['steps'][2].update(emulator_from='fit_a'),
     '"emulator_from" names "fit_a", a calibration step; it takes a emulation step'),
])
def test_a_step_on_an_emulator_runs_on_what_it_was_trained_on(library, edit, message):
    raw = _emulated(library)
    edit(raw)
    with pytest.raises(WorkflowError, match=message):
        parse_workflow(raw, path=library['chain_rest'])


@pytest.mark.unit
def test_a_step_on_an_emulator_may_score_another_obs_data(library):
    """Another subject's obs_data on the emulator plans: whether it has the operations and
    protocol the emulator was trained on is checked when the step starts (its fingerprint)."""
    raw = _emulated(library)
    raw['steps'][2].update(obs_data=raw['steps'][0]['obs_data'])
    workflow = parse_workflow(raw, path=library['chain_rest'])
    assert workflow.step(raw['steps'][2]['id']).emulator_from == 'emulate'


@pytest.mark.unit
def test_a_step_on_a_reduced_emulator_names_the_same_reduction(library):
    raw = _raw(library, 'chain_pipeline')
    posterior = raw['steps'][-1]
    posterior.pop('params_for_id_from')
    posterior['params_for_id'] = os.path.relpath(
        os.path.join(library['chain/pipeline'], 'pipeline_params_for_id.json'),
        library['chain/pipeline'])
    with pytest.raises(WorkflowError, match='different params_for_id and params_for_id_from'):
        parse_workflow(raw, path=library['chain_pipeline'])


@pytest.mark.unit
def test_a_reduction_keeps_the_top_parameters_by_its_options(tmp_path):
    from libcuflynx.sensitivity_analysis.parameter_reduction import (ParamReduction,
                                                                     SobolReduction)
    from libcuflynx.sensitivity_analysis.sobol_ranking import (rank_sobol_parameters,
                                                               read_sobol_indices)
    indices = tmp_path / 'all_outputs_n8_Sobol_indices.csv'
    # a matters most to y1, b on average, c to neither
    indices.write_text('Parameter,S1_y1,ST_y1,S1_y2,ST_y2\n'
                       'm/a,0.9,0.95,0.0,0.01\n'
                       'm/b,0.4,0.5,0.4,0.5\n'
                       'm/c,0.01,0.02,0.0,0.01\n')
    read = read_sobol_indices(str(indices))
    assert read['ST']['y2'] == {'m/a': 0.01, 'm/b': 0.5, 'm/c': 0.01}
    names = lambda ranked: [n for n, _ in ranked]  # noqa: E731
    assert names(rank_sobol_parameters(read, top_n=1)) == ['m/a']
    assert names(rank_sobol_parameters(read, top_n=1, criterion='mean')) == ['m/b']
    assert names(rank_sobol_parameters(read, top_n=3, index_type='S1')) == ['m/a', 'm/b', 'm/c']
    assert names(rank_sobol_parameters(read, top_n=3, threshold=0.1)) == ['m/a', 'm/b']

    source = tmp_path / 'params_for_id.json'
    entry = lambda v, lo, hi: {'targets': [f'm/{v}'], 'min': lo, 'max': hi,  # noqa: E731
                               'name_for_plotting': f'{v}_m'}
    write_params_for_id(source, [entry('a', 0.1, 1.0), entry('b', 0.2, 2.0),
                                 entry('c', 0.3, 3.0)])
    out = tmp_path / 'reduced.json'
    assert SobolReduction.write_params_for_id(str(source), str(out), ['m/c', 'm/a']) == 2
    # whole entries, bounds and all, in the source's order
    assert params_for_id_entries(out) == [entry('a', 0.1, 1.0), entry('c', 0.3, 3.0)]

    # the class a "sobol" reduction step is: ranks, keeps and writes in one call, reading the
    # Sobol run's directory and writing its report beside the params_for_id
    reduction = SobolReduction(n_params=2, criterion='mean')
    kept = tmp_path / 'reduction' / 'kept.json'
    assert reduction.reduce(str(tmp_path), str(source), str(kept)) == [
        {'parameter': 'm/b', 'score': 0.5}, {'parameter': 'm/a', 'score': pytest.approx(0.48)}]
    assert params_for_id_entries(kept) == [entry('a', 0.1, 1.0), entry('b', 0.2, 2.0)]
    report = json.loads((tmp_path / 'reduction' / 'param_reduction.json').read_text())
    assert [row['parameter'] for row in report['selected']] == ['m/b', 'm/a']
    assert ParamReduction.from_options(reduction.as_dict()).as_dict() == {
        'method': 'sobol', 'n_params': 2, 'index_type': 'ST', 'criterion': 'mean',
        'threshold': None}
    with pytest.raises(ValueError, match='kept no parameter'):
        SobolReduction(n_params=2, threshold=0.99).reduce(str(tmp_path), str(source), str(kept))
    for bad in ({'n_params': 0}, {'n_params': 1, 'index_type': 'S2'}, {},
                {'n_params': 1, 'criterion': 'median'}, {'n_params': 1, 'threshold': -1}):
        with pytest.raises(ValueError):
            SobolReduction(**bad)


@pytest.mark.unit
def test_a_pca_reduction_keeps_one_parameter_per_mode_the_data_resolve(library, tmp_path):
    """chain_analysed with its reduction by PCA modes: z is one observable, so there is one
    mode, and q drives it."""
    raw = _raw(library, 'chain_analysed')
    _reduce_options(raw).clear()
    _reduce_options(raw).update(method='pca')
    path = os.path.join(os.path.dirname(library['chain_analysed']), 'pca_workflow.json')
    _write_json(path, raw)
    out = str(tmp_path / 'run')
    assert run_calibration_workflow(path, output_dir=out)['complete']
    step = lambda sid: _read_json(os.path.join(out, sid, 'step_result.json'))  # noqa: E731

    # the Sobol step saved what a PCA needs: samples and outputs in Saltelli order
    sensitivity_dir = step('screen')['sensitivity_dir']
    n_rows = 64 * (2 * 2 + 2)       # num_samples (2M + 2), M = 2 parameters
    samples = glob.glob(os.path.join(sensitivity_dir, '*_Sobol_samples.csv'))
    outputs = glob.glob(os.path.join(sensitivity_dir, '*_Sobol_outputs.csv'))
    assert len(pd.read_csv(samples[0])) == len(pd.read_csv(outputs[0])) == n_rows
    problem = _read_json(os.path.join(sensitivity_dir, 'sobol_problem.json'))
    assert [o['std'] for o in problem['outputs']] == [STD_C]

    reduce = step('reduce')
    assert reduce['reduction']['method'] == 'pca'
    assert [(s['parameter'], s['mode']) for s in reduce['selected']] == [('mod/C/q', 1)]
    assert [e['targets'] for e in params_for_id_entries(reduce['params_for_id'])] == [
        ['mod/C/q']]
    report = _read_json(reduce['report'])
    assert report['n_informative_modes'] == 1


@pytest.mark.unit
def test_a_workflow_screens_reduces_calibrates_and_analyses_the_fit(library, tmp_path):
    out = str(tmp_path / 'run')
    plan = {s['id']: s for s in plan_workflow(library['chain_analysed'])['steps']}
    assert [plan[i]['kind'] for i in ('fit_a', 'screen', 'reduce', 'fit', 'ia')] == [
        'calibration', 'sensitivity', 'reduction', 'calibration', 'identifiability']
    assert plan['fit']['params_for_id_from'] == 'reduce' and plan['ia']['result_from'] == 'fit'
    # only calibrations land in the target
    assert plan['screen']['calibrates'] == [] and plan['ia']['calibrates'] == []

    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = run_calibration_workflow(library['chain_analysed'], output_dir=out)
    # screen's p_A is only a candidate of fit: reduce keeps q alone, so p_A is fit_a's alone
    assert not [w for w in caught if 'more than one step' in str(w.message)]
    assert result['complete'] and result['order'] == ['fit_a', 'screen', 'reduce', 'fit', 'ia']
    step = lambda sid: _read_json(os.path.join(out, sid, 'step_result.json'))  # noqa: E731

    # q drives z over its range and p_A barely does: the reduction keeps q alone
    assert os.path.isfile(step('screen')['sobol_indices'])
    reduce = step('reduce')
    assert [s['parameter'] for s in reduce['selected']] == ['mod/C/q']
    assert [e['targets'] for e in params_for_id_entries(reduce['params_for_id'])] == [
        ['mod/C/q']]

    # fit calibrates what was kept, with p_A fixed from fit_a, as chain/rest does
    fit = step('fit')
    assert fit['params_for_id_used'] == reduce['params_for_id']
    assert _merged(result) == pytest.approx({'A/p': np.sqrt(Y_A / 2),
                                             'C/q': np.sqrt(Z_C - Y_A)}, rel=1e-5)
    assert {r['parameterisation_name']: r['from_step'] for r in result['merged_parameters']} \
        == {'A/p': 'fit_a', 'C/q': 'fit'}

    # the Laplace analysis is at fit's q: dz/dq = 2 q, so std(q) = STD_C / (2 q) (to the
    # finite-difference error; at the model's own q = 1 it would be three times as wide)
    ia = step('ia')
    # every step that runs a solver records the solver settings it ran with
    for sid in ('fit_a', 'screen', 'fit', 'ia'):
        assert step(sid)['solver_info']['solver'] == 'CVODE_myokit', sid
    q = np.sqrt(Z_C - Y_A)
    assert ia['at'] == pytest.approx([q], rel=1e-5)
    # q is the point analysed, in `at`; only what ia does not analyse is fixed, in the result
    # and in the tab's view, whose model has both
    from libcuflynx.calibration_workflow import workflow_model
    assert [(f['model_name'], f['from_step']) for f in ia['fixed']] == [('p_mod__A', 'fit_a')]
    view = workflow_model(library['chain_analysed'], 'ia', output_dir=out,
                          work_dir=str(tmp_path / 'views'))
    assert [(f['model_name'], f['from_step']) for f in view['fixed']] == [('p_mod__A', 'fit_a')]
    in_view = {r['variable_name']: float(r['value'])
               for r in model_parameter_rows(view['parameters_path'])}
    assert in_view['q_mod__C'] == pytest.approx(q, rel=1e-5)
    assert in_view['p_mod__A'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-4)
    assert ia['laplace']['std'] == pytest.approx([STD_C / (2 * q)], rel=1e-2)

    # the manifest lists every step's kind, what it took from where, and its outputs
    from libcuflynx.utilities.cuflynx_study import read_study
    study = read_study(os.path.join(out, 'chain_analysed_cuflynx_study.json'))
    steps = {s['id']: s for s in study['workflow']['steps']}
    assert {i: s['kind'] for i, s in steps.items()} == {
        'fit_a': 'calibration', 'screen': 'sensitivity', 'reduce': 'reduction',
        'fit': 'calibration', 'ia': 'identifiability'}
    assert steps['reduce']['sensitivity_from'] == ['screen']
    assert steps['reduce']['reduction'] == {'method': 'sobol', 'n_params': 1,
                                            'index_type': 'ST', 'criterion': 'max',
                                            'threshold': None}
    assert steps['fit']['params_for_id_from'] == ['reduce']
    assert steps['ia']['result_from'] == ['fit']
    assert steps['reduce']['outputs'] == {'params_for_id': reduce['params_for_id']}
    assert steps['ia']['outputs']['laplace']['std'] == ia['laplace']['std']

    # editing the screen's params_for_id makes everything downstream of it stale
    from libcuflynx.calibration_workflow.runner import workflow_status
    screened = os.path.join(library['chain/screened'], 'screened_params_for_id.json')
    with open(screened, 'a') as f:
        f.write('\n')
    status = workflow_status(library['chain_analysed'], out)['steps']
    assert {i: s['stale'] for i, s in status.items()} == {
        'fit_a': False, 'screen': True, 'reduce': True, 'fit': True, 'ia': True}


@pytest.mark.unit
def test_an_identifiability_step_gets_the_user_operation_its_obs_data_names(library, tmp_path):
    """The identifiability stage was built without the user-funcs paths, so an obs_data naming
    a user operation failed there only."""
    raw = _raw(library, 'chain_analysed')
    ops = tmp_path / 'my_ops.py'
    ops.write_text('import numpy as np\n'
                   'from libcuflynx.param_id.operation_funcs import series_to_constant\n\n\n'
                   '@series_to_constant\n'
                   'def my_mean(x, series_output=False):\n'
                   '    if series_output:\n'
                   '        return x\n'
                   '    return float(np.mean(x))\n')
    obs = _read_json(os.path.join(os.path.dirname(library['chain_analysed']),
                                  'screened_obs_data.json'))
    obs['data_items'][0]['operation'] = 'my_mean'
    obs_path = os.path.join(os.path.dirname(library['chain_analysed']), 'ia_user_op_obs.json')
    _write_json(obs_path, obs)
    ia = next(s for s in raw['steps'] if s['id'] == 'ia')
    ia['obs_data'] = 'ia_user_op_obs.json'
    ia['settings']['operation_funcs_external_path'] = str(ops)
    path = os.path.join(os.path.dirname(library['chain_analysed']), 'ia_user_op_workflow.json')
    _write_json(path, raw)
    result = run_calibration_workflow(path, output_dir=str(tmp_path / 'run'))
    assert result['complete']
    ia_result = _read_json(os.path.join(str(tmp_path / 'run'), 'ia', 'step_result.json'))
    q = np.sqrt(Z_C - Y_A)
    assert ia_result['laplace']['std'] == pytest.approx([STD_C / (2 * q)], rel=1e-2)


@pytest.mark.unit
def test_a_value_a_reduction_kept_is_checked_after_the_run(library, tmp_path):
    """Whether a step fitting a reduction's choice calibrates a parameter is known only once the
    reduction ran, so the merge checks it. A set step replaces the value with no warning; an
    unrelated calibration of it is refused, and a combine step of the two settles it."""
    import warnings
    from libcuflynx.calibration_workflow.resolve import resolve_workflow
    raw = _raw(library, 'chain_analysed')
    raw['steps'].append({'id': 'by_hand', 'kind': 'set', 'set': [
        {'parameter': 'mod__C/q', 'value': 2.5, 'reason': 'the slider position'}]})
    path = os.path.join(library['chain/screened'], 'by_hand.json')
    _write_json(path, raw)
    out = str(tmp_path / 'run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', category=UserWarning)
        resolve_workflow(parse_workflow(raw, path=path))   # q is only a candidate of fit here
    result = run_calibration_workflow(path, output_dir=out)
    assert _merged(result)['C/q'] == 2.5

    # q alone clashes: p_A was a candidate of fit, which the reduction left out
    raw['steps'][-1] = dict(_library_step(library, 'other', 'chain', 'rest'),
                            fixed_from=['fit_a'])
    _write_json(path, raw)
    resolve_workflow(parse_workflow(raw, path=path))
    with pytest.raises(WorkflowError, match=r'is given 1 parameter\(s\) by steps that do not '
                                            r'take from each other: "q_mod__C" by \'fit\' and '
                                            r'\'other\''):
        run_calibration_workflow(path, output_dir=out, stale_only=True)
    assert not os.path.isfile(os.path.join(out, 'workflow_result.json')) or \
        'other' not in _read_json(os.path.join(out, 'workflow_result.json'))['order']

    raw['steps'].append({'id': 'both', 'kind': 'combine', 'combine_from': ['fit', 'other'],
                         'combine': {'method': 'mean'}})
    _write_json(path, raw)
    result = run_calibration_workflow(path, output_dir=out, stale_only=True)
    steps = {s: _read_json(os.path.join(out, s, 'step_result.json')) for s in ('fit', 'other')}
    assert _merged(result)['C/q'] == pytest.approx(
        np.mean([steps[s]['calibrated'][0]['value'] for s in steps]))


@pytest.mark.unit
def test_steps_on_an_emulator_run_the_emulation_steps_model(library, tmp_path):
    pytest.importorskip('autoemulate')
    raw = _emulated(library)
    path = os.path.join(library['chain/rest'], 'emulated.json')
    _write_json(path, raw)
    out = str(tmp_path / 'run')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = run_calibration_workflow(path, output_dir=out)
    # a calibration on an emulator simulates no traces: it draws no trace plots, quietly
    assert not [w for w in caught if 'trace plots' in str(w.message)]
    step = lambda sid: _read_json(os.path.join(out, sid, 'step_result.json'))  # noqa: E731
    emulate = step('emulate')
    assert os.path.isdir(emulate['emulator_dir'])
    assert emulate['solver_info']['solver'] == 'CVODE_myokit'
    # rest runs a copy of emulate's model, so the emulator's fingerprint of it matches
    rest = step('rest')
    assert os.path.basename(rest['model_path']) == 'emulate.cellml'
    assert rest['model_path'].startswith(os.path.join(out, 'rest') + os.sep)
    with open(rest['model_path'], 'rb') as a, open(emulate['model_path'], 'rb') as b:
        assert a.read() == b.read()
    # rest's own fixed_from was dropped; the emulator was trained with p_A fixed from fit_a
    assert _merged(result)['C/q'] == pytest.approx(np.sqrt(Z_C - Y_A), rel=0.03)
    assert os.path.isfile(step('screen')['sobol_indices'])


# --------------------------------------------------------------------------------------------
# packing: every file a run needs, in one directory
# --------------------------------------------------------------------------------------------

def _files_under(directory):
    """The files under ``directory``, named as a pack names them (with ``/``)."""
    return sorted(os.path.relpath(os.path.join(root, f), directory).replace(os.sep, '/')
                  for root, _, names in os.walk(directory) for f in names)


@pytest.mark.unit
@pytest.mark.parametrize('which, expected', [
    ('chain_analysed', {'A/p': np.sqrt(Y_A / 2), 'C/q': np.sqrt(Z_C - Y_A)}),
    ('chain_array', {'A/p': np.sqrt(Y_A / 2), 'C/q': np.sqrt(Z_C - Y_A)}),
])
def test_a_packed_workflow_runs_without_the_files_it_was_packed_from(tmp_path, which,
                                                                     expected):
    from libcuflynx.calibration_workflow import pack_workflow
    root = tmp_path / 'library'
    library = build_workflow_library(str(root))
    pack = str(tmp_path / 'pack')
    packed = pack_workflow(library[which], pack)
    assert packed['workflow'] == os.path.join(pack, 'calibration_workflow.json')
    assert packed['files'] == _files_under(pack)
    # inputs only: no step output directories, results or study manifests
    assert not any(f.endswith(('step_result.json', 'workflow_result.json',
                               '_cuflynx_study.json')) for f in packed['files'])
    raw = _read_json(packed['workflow'])
    assert raw['module_library_dirs'] == ['modules']
    if which == 'chain_analysed':
        # the module versions the workflow uses, not the whole library
        assert packed['modules'] == [f'modules/{t}/versions/v1'
                                     for t in ('chain', 'lin_a', 'lin_c')]
        steps = {s['id']: s for s in raw['steps']}
        assert steps['screen']['obs_data'] == 'inputs/screen/screened_obs_data.json'
        assert steps['fit']['obs_data'] == steps['screen']['obs_data']   # packed once
        assert 'params_for_id' not in steps['fit'] and 'obs_data' not in steps['reduce']
    else:
        assert raw['target'] == {'module_array': 'inputs/_target/chain_module_array.json',
                                 'parameters': 'inputs/_target/chain_parameters.json'}

    os.rename(str(root), str(tmp_path / 'moved'))      # the originals are gone
    result = run_calibration_workflow(packed['workflow'], output_dir=str(tmp_path / 'run'))
    assert result['complete']
    assert _merged(result) == pytest.approx(expected, rel=1e-5)



@pytest.mark.unit
@pytest.mark.parametrize('which', ['chain_analysed', 'chain_array'])
def test_a_workflow_packed_on_windows_names_its_files_with_forward_slashes(
        tmp_path, monkeypatch, which):
    """A pack made on Windows opens on every system: calibration_workflow.json and the files
    list name every file (target, step inputs, obs_data, settings, modules) with ``/``, as the
    zip members are (CUFLynx #765)."""
    from libcuflynx.calibration_workflow import pack
    library = build_workflow_library(str(tmp_path / 'library'))
    raw = _raw(library, which)
    funcs = os.path.join(os.path.dirname(library[which]), 'funcs', 'my_operations.py')
    os.makedirs(os.path.dirname(funcs))
    with open(funcs, 'w') as f:
        f.write('# user operation funcs\n')
    raw['settings']['operation_funcs_external_path'] = 'funcs/my_operations.py'
    path = os.path.join(os.path.dirname(library[which]), 'with_funcs.json')
    _write_json(path, raw)
    monkeypatch.setattr(pack, 'os', WindowsOs())
    packed = pack.pack_workflow(path, str(tmp_path / 'pack'))
    monkeypatch.undo()

    names = [packed['files'], packed['modules'], list(packed['sources'].values())]
    with open(packed['workflow']) as f:
        written = f.read()
    assert '\\\\' not in written and not any('\\' in n for group in names for n in group)
    assert packed['files'] == _files_under(str(tmp_path / 'pack'))
    raw = json.loads(written)
    assert raw['settings']['operation_funcs_external_path'] == \
        'settings/operation_funcs_external_path/my_operations.py'
    if which == 'chain_array':
        assert raw['target'] == {'module_array': 'inputs/_target/chain_module_array.json',
                                 'parameters': 'inputs/_target/chain_parameters.json'}
    else:
        steps = {s['id']: s for s in raw['steps']}
        assert steps['screen']['obs_data'] == 'inputs/screen/screened_obs_data.json'


@pytest.mark.unit
def test_a_workflow_packed_on_windows_by_0_9_3_opens_on_every_system(tmp_path):
    """libcuflynx 0.9.3 wrote a pack's names with ``\\`` on Windows; read where the name as
    written is not a file, each is read with ``/``. A name that is a file (``\\`` is a legal
    file-name character on Linux and macOS) is read as written."""
    from libcuflynx.calibration_workflow import pack_workflow
    library = build_workflow_library(str(tmp_path / 'library'))
    packed = pack_workflow(library['chain_array'], str(tmp_path / 'pack'))
    raw = _read_json(packed['workflow'])
    raw['target'] = {k: v.replace('/', '\\') for k, v in raw['target'].items()}
    raw['module_library_dirs'] = ['.\\modules']
    for step in raw['steps']:
        for key in ('obs_data', 'params_for_id'):
            if key in step:
                step[key] = step[key].replace('/', '\\')
    _write_json(packed['workflow'], raw)
    pack = str(tmp_path / 'pack')
    workflow = load_workflow(packed['workflow'])
    assert workflow.target.parameters == os.path.join(pack, 'inputs', '_target',
                                                      'chain_parameters.json')
    assert workflow.module_library_dirs[0] == os.path.join(pack, 'modules')
    assert all(os.path.isfile(s.obs_data) for s in workflow.steps if s.obs_data)
    result = run_calibration_workflow(packed['workflow'], output_dir=str(tmp_path / 'run'))
    assert result['complete']

    if os.sep == '/':
        literal = os.path.join(pack, 'inputs\\_target\\chain_parameters.json')
        shutil.copyfile(workflow.target.parameters, literal)
        assert load_workflow(packed['workflow']).target.parameters == literal


@pytest.mark.unit
def test_a_module_version_s_test_output_is_not_packed(tmp_path):
    """A module library's tests write results/, plots/ and an HTML report into each version
    directory: local output, not part of the module, and most of an archive's size."""
    from libcuflynx.calibration_workflow import pack_workflow
    root = tmp_path / 'library'
    library = build_workflow_library(str(root))
    (version,) = [os.path.join(found, 'v1') for found, dirs, _ in os.walk(str(root))
                  if os.path.basename(found) == 'versions'
                  and os.path.basename(os.path.dirname(found)) == 'lin_a' and 'v1' in dirs]
    output = [os.path.join('results', 'run_test.json'),
              os.path.join('results', 'instances', 'default.json'),
              os.path.join('plots', 'bc_sweep.png'), 'lin_a_v1.html']
    kept = os.path.join('parameterisations', 'results', 'notes.txt')
    for relative in output + [kept]:
        path = os.path.join(version, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write('x')

    packed = pack_workflow(library['chain_analysed'], str(tmp_path / 'pack'))
    in_pack = 'modules/lin_a/versions/v1'
    assert f'{in_pack}/{kept}'.replace(os.sep, '/') in packed['files'], \
        'only the version\'s own output goes'
    for relative in output:
        assert f'{in_pack}/{relative}'.replace(os.sep, '/') not in packed['files'], relative
    assert packed['files'] == _files_under(str(tmp_path / 'pack'))


@pytest.mark.unit
def test_settings_paths_are_relative_to_the_workflow_and_are_packed(library, tmp_path):
    from libcuflynx.calibration_workflow import pack_workflow
    from libcuflynx.scripts.calibration_workflow_run_script import build_parser, run
    raw = _raw(library)
    funcs = os.path.join(library['chain/rest'], 'funcs', 'my_operations.py')
    os.makedirs(os.path.dirname(funcs))
    with open(funcs, 'w') as f:
        f.write('# user operation funcs\n')
    raw['settings']['operation_funcs_external_path'] = 'funcs/my_operations.py'
    raw['steps'][1]['settings'] = {'cost_funcs_external_path': 'funcs/my_operations.py'}
    path = os.path.join(library['chain/rest'], 'with_funcs.json')
    _write_json(path, raw)
    workflow = load_workflow(path)
    assert workflow.settings['operation_funcs_external_path'] == funcs
    assert workflow.step_settings(workflow.step('rest'))['cost_funcs_external_path'] == funcs

    pack = str(tmp_path / 'pack')
    packed = run(build_parser().parse_args([path, '--pack', pack]))   # the command's own path
    raw = _read_json(packed['workflow'])
    in_pack = 'settings/operation_funcs_external_path/my_operations.py'
    assert raw['settings']['operation_funcs_external_path'] == in_pack
    # one file named twice is packed once
    assert raw['steps'][1]['settings']['cost_funcs_external_path'] == in_pack
    with open(os.path.join(pack, in_pack)) as f:
        assert f.read() == '# user operation funcs\n'
    with pytest.raises(ValueError, match='not empty'):
        pack_workflow(path, pack)


def _stale_steps(workflow_path, out):
    from libcuflynx.calibration_workflow import workflow_status
    return {s: v['stale'] for s, v in workflow_status(workflow_path, out)['steps'].items()}


@pytest.mark.unit
def test_a_packed_run_with_its_funcs_stays_current_wherever_it_is_unzipped(library, tmp_path):
    from libcuflynx.calibration_workflow import pack_workflow
    raw = _raw(library, 'chain_array')
    funcs = os.path.join(library['arrays'], 'funcs', 'operation_funcs_chain.py')
    os.makedirs(os.path.dirname(funcs))
    with open(funcs, 'w') as f:
        f.write('# the study\'s operation funcs\n')
    raw['settings']['operation_funcs_external_path'] = 'funcs/operation_funcs_chain.py'
    path = os.path.join(library['arrays'], 'with_funcs.json')
    _write_json(path, raw)
    packed = pack_workflow(path, str(tmp_path / 'pack'))
    assert 'settings/operation_funcs_external_path/operation_funcs_chain.py' in packed['files']
    run_calibration_workflow(packed['workflow'], output_dir=str(tmp_path / 'pack' / 'run'))
    assert _stale_steps(packed['workflow'], str(tmp_path / 'pack' / 'run')) == {
        'a-alone': False, 'chain': False}

    # unzipped somewhere else: the funcs file's path changed, its content did not
    os.rename(str(tmp_path / 'pack'), str(tmp_path / 'unzipped'))
    moved = str(tmp_path / 'unzipped' / 'calibration_workflow.json')
    out = str(tmp_path / 'unzipped' / 'run')
    assert _stale_steps(moved, out) == {'a-alone': False, 'chain': False}
    # its content still counts
    with open(str(tmp_path / 'unzipped' / 'settings' / 'operation_funcs_external_path' /
                  'operation_funcs_chain.py'), 'a') as f:
        f.write('# edited\n')
    assert _stale_steps(moved, out) == {'a-alone': True, 'chain': True}


@pytest.mark.unit
def test_a_note_or_origin_edit_leaves_steps_current_and_reaches_the_outputs(library, tmp_path):
    out = str(tmp_path / 'run')
    first = run_calibration_workflow(library['chain_array'], output_dir=out,
                                     write_calibrated=True)
    assert _stale_steps(library['chain_array'], out) == {'a-alone': False, 'chain': False}

    # the target's parameters file (the chain step's own) and a library parameterisation
    target_path = os.path.join(library['arrays'], 'chain_parameters.json')
    target = _read_json(target_path)
    target['C']['k'].update(data_reference='smith2024; Fig. 2', origin='measured')
    _write_json(target_path, target)
    library_path = os.path.join(library['modules'], 'lin_c', 'versions', 'v1',
                                'parameterisations', 'default', 'default_parameters.json')
    module = _read_json(library_path)
    for leaf in module.values():
        if isinstance(leaf, dict) and 'value' in leaf:
            leaf['data_reference'] = 'a note on the library value'
    _write_json(library_path, module)
    assert _stale_steps(library['chain_array'], out) == {'a-alone': False, 'chain': False}

    # nothing reruns, and the calibrated parameters show the edited note and origin
    events = []
    result = run_calibration_workflow(library['chain_array'], output_dir=out, stale_only=True,
                                      write_calibrated=True, progress=events.append)
    assert [e['step'] for e in events if e['event'] == 'step_started'] == []
    assert _merged(result) == _merged(first)
    k = _read_json(result['calibrated_parameters_file'])['C']['k']
    assert (k['data_reference'], k['origin']) == ('smith2024; Fig. 2', 'measured')

    # a value is what a step runs with: editing one makes the step that reads it stale
    target['C']['k']['value'] = 2.0
    _write_json(target_path, target)
    assert _stale_steps(library['chain_array'], out) == {'a-alone': False, 'chain': True}


@pytest.mark.unit
def test_a_module_directorys_digest_counts_its_parameterisations_values_only(library):
    # the module library's digest, and an external_modules_dir's (which is digested the same way)
    from libcuflynx.calibration_workflow.runner import module_library_digest, parameters_digest
    path = os.path.join(library['modules'], 'lin_c', 'versions', 'v1', 'parameterisations',
                        'default', 'default_parameters.json')
    before = (module_library_digest([library['modules']]), parameters_digest(path))
    module = _read_json(path)
    module['k'].update(origin='measured', data_reference='smith2024', reason='a note')
    _write_json(path, module)
    assert (module_library_digest([library['modules']]), parameters_digest(path)) == before
    for key, value in (('value', 2.0), ('units', 'second')):
        edited = copy.deepcopy(module)
        edited['k'][key] = value
        _write_json(path, edited)
        assert module_library_digest([library['modules']]) != before[0]
        assert parameters_digest(path) != before[1]


@pytest.mark.unit
def test_the_command_reports_steps_that_are_not_calibrations(capsys):
    from libcuflynx.scripts.calibration_workflow_run_script import _print_progress
    _print_progress({'event': 'step_started', 'step': 'reduce', 'index': 2, 'total': 5,
                     'kind': 'reduction', 'model': None})
    _print_progress({'event': 'step_finished', 'step': 'reduce', 'best_cost': None,
                     'duration_s': 0.25})
    _print_progress({'event': 'step_finished', 'step': 'fit', 'best_cost': 1.5e-3,
                     'duration_s': 2.0})
    assert capsys.readouterr().out.splitlines() == [
        '[workflow] step 3/5: reduce (reduction, no model)',
        '[workflow] step reduce done: in 0.2 s',
        '[workflow] step fit done: best cost 0.0015 in 2.0 s']


@pytest.mark.unit
def test_the_command_reports_a_selection_step(capsys):
    from libcuflynx.scripts.calibration_workflow_run_script import _print_progress
    _print_progress({'event': 'step_started', 'step': 'lv', 'index': 0, 'total': 2,
                     'kind': 'calibration', 'model': {'select': ['heart/lv', 'aorta']}})
    assert capsys.readouterr().out.splitlines() == [
        '[workflow] step 1/2: lv (calibration, select heart/lv, aorta)']


@pytest.mark.integration
def test_a_whole_study_runs_from_submodule_calibration_to_mcmc_on_an_emulator(library,
                                                                             tmp_path):
    """Submodule calibration -> Sobol screen -> reduction -> emulator of what was kept ->
    MCMC on the emulator, in one workflow of the algebraic chain (about 10 s)."""
    pytest.importorskip('autoemulate')
    out = str(tmp_path / 'run')
    result = run_calibration_workflow(library['chain_pipeline'], output_dir=out)
    assert result['complete']
    assert result['order'] == ['fit_a', 'screen', 'reduce', 'emulate', 'posterior']
    step = lambda sid: _read_json(os.path.join(out, sid, 'step_result.json'))  # noqa: E731

    # the submodule's value is fixed in the chain for the screen and the emulator
    assert step('screen')['fixed'][0]['model_name'] == 'p_mod__A'
    assert step('screen')['fixed'][0]['value'] == pytest.approx(np.sqrt(Y_A / 2), rel=1e-5)

    # q drives z over its range and the gain k barely does: the reduction keeps q
    reduce = step('reduce')
    assert [s['parameter'] for s in reduce['selected']] == ['mod/C/q']
    assert [e['targets'] for e in params_for_id_entries(reduce['params_for_id'])] == [
        ['mod/C/q']]

    # the emulator is trained over the kept parameter alone, and the posterior is sampled on it
    emulate, posterior = step('emulate'), step('posterior')
    assert emulate['params_for_id_used'] == reduce['params_for_id']
    assert posterior['params_for_id_used'] == reduce['params_for_id']
    from libcuflynx.utilities.cuflynx_study import read_study
    study = read_study(os.path.join(out, 'posterior', 'param_id',
                                    'posterior_cuflynx_study.json'))
    assert study['emulator'] == emulate['emulator_dir']
    # newest first: the MCMC run, then the calibration it followed, a directory each
    assert [run['analyses'] for run in study['runs'][:2]] == [['mcmc'], ['CMA-ES']]

    # dz/dq = 2 q at q = 3, so sd(q) = STD_C / 6; the emulator is good to about 1 %
    distribution = StoredDistribution.load(posterior['distribution_dir'])
    assert distribution.names == ['q_mod__C']
    q = np.sqrt(Z_C - Y_A)
    assert np.median(distribution.samples) == pytest.approx(q, rel=0.03)
    assert np.std(distribution.samples) == pytest.approx(STD_C / (2 * q), rel=0.5)
    assert _merged(result) == pytest.approx({'A/p': np.sqrt(Y_A / 2), 'C/q': q}, rel=0.03)
    assert {r['parameterisation_name']: r['from_step'] for r in result['merged_parameters']} \
        == {'A/p': 'fit_a', 'C/q': 'posterior'}


@pytest.mark.unit
def test_an_empty_reduction_options_is_pca_with_every_default(library):
    from libcuflynx.sensitivity_analysis.parameter_reduction import ParamReduction
    raw = _raw(library, 'chain_analysed')
    _steps(raw)['reduce']['settings'] = {'param_reduction_options': {}}
    workflow = parse_workflow(raw, path=library['chain_analysed'])
    step = workflow.step('reduce')
    assert step.reduction == ParamReduction.from_options({}).as_dict()
    assert step.reduction['method'] == 'pca'


@pytest.mark.unit
def test_new_style_reduction_set_and_sweep_steps_validate_together(library):
    """A reduction step with settings.param_reduction_options, a set step and a sweep step in
    one workflow all validate (the set/sweep checks do not refuse the reduction step)."""
    raw = _raw(library, 'chain_analysed')
    assert 'param_reduction_options' in _steps(raw)['reduce']['settings']
    raw['steps'].append({'id': 'hand', 'kind': 'set', 'set': [
        {'parameter': 'lin/a', 'value': 1.0, 'reason': 'test'}]})
    raw['steps'].append({'id': 'dose', 'kind': 'sweep', 'on_target': True,
                         'settings': {'dt': 1.0, 'sim_time': 2.0}, 'sweep': {'outputs': ['lin/z'], 'parameters': {}}})
    workflow = parse_workflow(raw, path=library['chain_analysed'])
    assert [workflow.step(i).kind for i in ('reduce', 'hand', 'dose')] == [
        'reduction', 'set', 'sweep']


def _hand_then_rest(library, fixed_from):
    """chain/rest with a point set step giving A's p and C's gain k, and ``rest`` fixing
    ``fixed_from`` of it: with k = 1.44 fixed q fits (Z_C - Y_A) / 1.44, without it Z_C - Y_A."""
    raw = _raw(library)
    rest = raw['steps'][1]
    rest['fixed_from'] = fixed_from
    raw['steps'] = [{'id': 'hand', 'kind': 'set', 'point': True, 'set': [
        {'parameter': 'mod__A/p', 'value': float(np.sqrt(Y_A / 2)), 'reason': 'the fit of A'},
        {'parameter': 'mod__C/k', 'value': 1.44, 'reason': 'a gain to leave out'}]}, rest]
    path = os.path.join(library['chain/rest'], 'hand.json')
    _write_json(path, raw)
    return path


@pytest.mark.unit
def test_fixed_from_with_parameters_fixes_only_those_values(library, tmp_path):
    subset = [{'step': 'hand', 'parameters': ['p_mod__A']}]
    path = _hand_then_rest(library, subset)
    workflow = load_workflow(path)
    assert workflow.step('rest').fixed_from == ['hand']
    assert workflow.step('rest').sources()['fixed_from'] == ['hand']
    assert workflow.step('rest').depends_on == ['hand']
    plan = {s['id']: s for s in plan_workflow(path)['steps']}
    assert plan['rest']['fixed_from'] == [{'from_step': 'hand', 'model_name': 'p_mod__A',
                                           'in_step': 'p_mod__A'}]

    from libcuflynx.calibration_workflow import workflow_model
    out = str(tmp_path / 'subset')
    run_calibration_workflow(path, output_dir=out)
    rest = _read_json(os.path.join(out, 'rest', 'step_result.json'))
    assert [f['model_name'] for f in rest['fixed']] == ['p_mod__A']
    assert rest['calibrated'][0]['value'] == pytest.approx(np.sqrt(Z_C - Y_A), rel=1e-3)
    view = workflow_model(path, 'rest', output_dir=out, work_dir=str(tmp_path / 'views'))
    assert [f['model_name'] for f in view['fixed']] == ['p_mod__A']

    # the string form still fixes every value: k too, so q fits another value
    out = str(tmp_path / 'all')
    run_calibration_workflow(_hand_then_rest(library, ['hand']), output_dir=out)
    rest = _read_json(os.path.join(out, 'rest', 'step_result.json'))
    assert sorted(f['model_name'] for f in rest['fixed']) == ['k_mod__C', 'p_mod__A']
    assert rest['calibrated'][0]['value'] == pytest.approx(np.sqrt((Z_C - Y_A) / 1.44), rel=1e-3)


@pytest.mark.unit
def test_fixed_from_with_parameters_gives_no_value_the_source_was_itself_given(library,
                                                                                tmp_path):
    """A subset names the source's own values: what the source was given as fixed is not
    passed on, and cannot be named."""
    raw = _raw(library)
    fit_a, rest = raw['steps']
    again = dict(rest, id='again', fixed_from=[{'step': 'rest', 'parameters': ['q_mod__C']}])
    raw['steps'] = [fit_a, rest, again]
    path = os.path.join(library['chain/rest'], 'again.json')
    _write_json(path, raw)
    out = str(tmp_path / 'run')
    run_calibration_workflow(path, output_dir=out)
    # again calibrates q itself, so the one value it asked for is not fixed, and p of fit_a
    # (which rest was given) does not come through rest
    assert _read_json(os.path.join(out, 'again', 'step_result.json'))['fixed'] == []
    assert [f['model_name'] for f in
            _read_json(os.path.join(out, 'rest', 'step_result.json'))['fixed']] == ['p_mod__A']

    again['fixed_from'] = [{'step': 'rest', 'parameters': ['p_mod__A']}]
    with pytest.raises(WorkflowError, match=r"fixes \['p_mod__A'\] from \"rest\", which \"rest\" "
                                            r"does not calibrate or set.*\['q_mod__C'\]"):
        resolve_workflow(parse_workflow(raw, path=path))


@pytest.mark.unit
@pytest.mark.parametrize('fixed_from, message', [
    ([{'step': 'hand', 'parameters': ['nope']}],
     r"fixes \['nope'\] from \"hand\", which \"hand\" does not calibrate or set. Its values, as "
     r"its model names them: \['k_mod__C', 'p_mod__A'\]"),
    (['hand', {'step': 'hand', 'parameters': ['p_mod__A']}], '"fixed_from" lists step "hand" twice'),
    ([{'step': 'hand'}], "'parameters' is a required property"),
    ([{'step': 'hand', 'parameters': []}], 'should be non-empty|is too short'),
    ([{'step': 'nope', 'parameters': ['p_mod__A']}], 'unknown step "nope"'),
])
def test_a_fixed_from_subset_is_checked(library, fixed_from, message):
    path = _hand_then_rest(library, fixed_from)
    with pytest.raises(WorkflowError, match=message):
        resolve_workflow(load_workflow(path))


@pytest.mark.unit
def test_the_schema_says_a_fixed_from_entry_may_be_an_object():
    """What a front end reads to know a parameter subset can be written."""
    items = load_schema(CALIBRATION_WORKFLOW_SCHEMA)['$defs']['step']['properties'][
        'fixed_from']['items']
    forms = {form['type']: form for form in items['oneOf']}
    assert set(forms) == {'string', 'object'}
    assert forms['object']['required'] == ['step', 'parameters']


@pytest.mark.unit
def test_debug_without_debug_uq_options_falls_back_to_uq_options():
    """DEBUG on with no ``debug_UQ_options`` uses ``UQ_options``, not a KeyError."""
    from libcuflynx.scripts.param_id_run_script import select_uq_options
    settings = {'DEBUG': True, 'UQ_options': {'num_steps': 7}}
    assert select_uq_options(settings, True) == {'num_steps': 7}
    settings['debug_UQ_options'] = {'num_steps': 2}
    assert select_uq_options(settings, True) == {'num_steps': 2}
    assert select_uq_options(settings, False) == {'num_steps': 7}


@pytest.mark.unit
def test_planning_does_not_swap_stdout_around_the_models_it_generates(library, monkeypatch):
    # a server plans in several threads, where a swap can put back another's closed stream
    from libcuflynx.calibration_workflow import runner
    seen = []
    for name in ('generate_step_model', '_generate_target'):
        real = getattr(runner, name)
        monkeypatch.setattr(runner, name,
                            lambda *a, _real=real, **k: (seen.append(sys.stdout), _real(*a, **k))[1])
    monkeypatch.setattr(runner, '_KEPT_NAMES', {})
    plan_workflow(library['chain_array'])
    assert seen and all(stream is sys.stdout for stream in seen)


@pytest.mark.integration
def test_a_calibration_can_skip_its_best_fit_npz(library, tmp_path):
    """optimiser_options save_all_outputs false writes no all-outputs npz, and a best-fit
    figure of the step says why it has none (#858)."""
    from libcuflynx.calibration_workflow import figures, workflow_model

    raw = _read_json(library['chain_rest'])
    _steps(raw)['fit_a']['settings'] = {'optimiser_options': {
        **OPTIMISER_SETTINGS['optimiser_options'], 'save_all_outputs': False}}
    _write_json(library['chain_rest'], raw)
    out = str(tmp_path / 'run')
    run_calibration_workflow(library['chain_rest'], output_dir=out, only='fit_a')
    output_dir = workflow_model(library['chain_rest'], 'fit_a', output_dir=out,
                                work_dir=str(tmp_path / 'views'))['param_id_output_dir']
    assert os.path.isfile(os.path.join(output_dir, 'best_param_vals.npy'))
    assert not glob.glob(os.path.join(output_dir, 'all_outputs_*.npz'))
    with pytest.raises(WorkflowError, match='step "fit_a" saved no best-fit outputs .*'
                                            'save_all_outputs is false'):
        figures.load_inputs(out, {'f': {'kind': 'best_fit', 'step': 'fit_a'}})


@pytest.mark.unit
def test_all_outputs_variables_names_a_variable_the_model_lacks(capsys):
    """The kept variables resolve as obs_data operands do; one the model lacks is named."""
    from types import SimpleNamespace
    from libcuflynx.param_id.paramID import ParamID
    outputs = {'environment.time': 1, 'mod.y': 2, 'mod.p': 3, 'mod.q': 4}
    pid = SimpleNamespace(obs_info={'operands': [['mod/y'], 'mod/y']})
    kept = ParamID._kept_outputs(pid, outputs, ['mod/q', 'mod/nope'])
    assert kept == {'environment.time': 1, 'mod.y': 2, 'mod.q': 4}
    assert "all_outputs_variables ['mod/nope'] are not model outputs" in capsys.readouterr().out
