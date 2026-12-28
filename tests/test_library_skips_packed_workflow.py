'''A workflow stored in its module library runs again: the copy of the library a run packs
into its output directory (``inputs/workflows/<name>/<stamp>/modules``) is that workflow's own
library and is not read as a second definition of the library's modules (#1182).'''

import json
import os
import shutil

import pytest

from libcuflynx.calibration_workflow import plan_workflow, run_calibration_workflow
from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.calibration_workflow.pack import pack_workflow
from libcuflynx.calibration_workflow.spec import WorkflowError
from libcuflynx.utilities import run_folders
from libcuflynx.utilities.module_library import ModuleSources, hidden_module_note


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _packed_workflows(output_dir):
    found = []
    for root, _, files in os.walk(output_dir):
        if 'calibration_workflow.json' in files and os.sep + 'workflows' + os.sep in root:
            found.append(os.path.join(root, 'calibration_workflow.json'))
    return found


def _files(folder):
    return sorted(os.path.relpath(os.path.join(r, f), folder)
                  for r, _, names in os.walk(folder) for f in names)


def _run_twice(library, output_dir=None):
    '''Run twin_split, plan it, run it again; the packs hold no run's output (#1182: each run
    packed the earlier runs, its own packs too, and the output grew eightfold a run).'''
    first = run_calibration_workflow(library['twin_split'], output_dir=output_dir)
    assert first['complete']
    out = output_dir or os.path.join(os.path.dirname(library['twin_split']), 'workflow_output',
                                     'twin_split')
    packed = _packed_workflows(out)
    assert packed and all(p.startswith(os.path.dirname(library['modules'])) for p in packed)
    after_first = _files(out)
    assert plan_workflow(library['twin_split'])
    second = run_calibration_workflow(library['twin_split'], output_dir=output_dir)
    assert second['complete'] and second['order'] == first['order']
    for pack in _packed_workflows(out):
        inside = _files(os.path.dirname(pack))
        assert not any('workflow_output' in f or f.startswith('inputs' + os.sep + 'workflows')
                       or os.sep + 'inputs' + os.sep + 'system' + os.sep in f for f in inside), pack
    # the second run of the unchanged workflow reuses the first's pack and system copy
    assert len(_files(out)) - len(after_first) < 50
    return packed


@pytest.mark.integration
def test_a_workflow_in_its_library_runs_again_with_the_default_output_dir(library):
    packed = _run_twice(library)
    assert all(p.startswith(library['modules'] + os.sep) for p in packed)


@pytest.mark.integration
def test_a_workflow_runs_again_with_its_output_dir_at_the_library_root(library):
    _run_twice(library, output_dir=library['modules'])


@pytest.mark.unit
def test_a_packed_workflows_own_libraries_are_left_out_of_the_library_scan(library, tmp_path):
    before = ModuleSources({'module_library_dirs': [library['modules']]}).config_files
    pack = os.path.join(library['modules'], 'twin', 'out', 'inputs', 'workflows', 'w', '1')
    shutil.copytree(library['modules'], str(tmp_path / 'copy'))
    shutil.copytree(str(tmp_path / 'copy'), os.path.join(pack, 'modules'))
    os.makedirs(os.path.join(pack, 'lib', 'lin_a'))
    with open(os.path.join(pack, 'calibration_workflow.json'), 'w') as f:
        json.dump({'module_library_dirs': ['modules', 'lib/lin_a',
                                           {'url': 'https://x', 'sha256': '0' * 64}]}, f)
    after = ModuleSources({'module_library_dirs': [library['modules']]})
    assert after.config_files == before
    # scanning the pack itself reads its modules
    inside = ModuleSources({'module_library_dirs': [os.path.join(pack, 'modules')]})
    assert len(inside.config_files) == len(before)


@pytest.mark.unit
@pytest.mark.parametrize('entries', [['.'], ['../modules'], ['missing'], 'modules'])
def test_a_workflow_whose_libraries_are_not_inside_its_folder_hides_nothing(library, entries):
    '''Only libraries strictly inside the workflow's folder are its own: ``.``, one outside it
    and a malformed list leave the scan as it is, so the copy is still found twice.'''
    folder = os.path.join(library['modules'], 'copy')
    shutil.copytree(os.path.join(library['modules'], 'lin_a'),
                    os.path.join(folder, 'modules', 'lin_a'))
    with open(os.path.join(folder, 'calibration_workflow.json'), 'w') as f:
        json.dump({'module_library_dirs': entries}, f)
    with pytest.raises(ValueError, match=r'defined 2 times in module_library_dirs\[0\]'):
        ModuleSources({'module_library_dirs': [library['modules']]}).component_registry()


@pytest.mark.unit
def test_a_scanned_library_that_is_a_workflows_own_is_still_read(library):
    '''A workflow file at the scan root does not prune the root's own folders.'''
    with open(os.path.join(library['modules'], 'calibration_workflow.json'), 'w') as f:
        json.dump({'module_library_dirs': ['lin_a']}, f)
    sources = ModuleSources({'module_library_dirs': [library['modules']]})
    assert any(os.sep + 'lin_a' + os.sep in c for c in sources.config_files)


@pytest.mark.unit
@pytest.mark.parametrize('where', ['root', 'below'])
def test_the_copies_a_working_dirs_index_lists_are_left_out(library, tmp_path, where):
    '''The folders a run's ``inputs/index.json`` lists hold its copies of the library: left out
    of the scan, at the scan root (an output dir that is the library) and below it.'''
    from libcuflynx.utilities.cuflynx_study import INDEX_FILE, INPUTS_DIR
    before = ModuleSources({'module_library_dirs': [library['modules']]}).config_files
    work = library['modules'] if where == 'root' else os.path.join(library['modules'], 'run')
    copy = os.path.join(work, INPUTS_DIR, 'system', '1', 'modules', '0')
    shutil.copytree(library['modules'], str(tmp_path / 'copy'))
    shutil.copytree(str(tmp_path / 'copy'), copy)
    with open(os.path.join(work, INPUTS_DIR, INDEX_FILE), 'w') as f:
        json.dump({'schema': 1, 'versions': [{'kind': 'system', 'folder': 'inputs/system/1'},
                                             {'kind': 'x', 'folder': '../elsewhere'}]}, f)
    assert ModuleSources({'module_library_dirs': [library['modules']]}).config_files == before


UNITS = ('<?xml version="1.0"?>\n<model name="u" xmlns="http://www.cellml.org/cellml/1.1#">\n'
         '<units name="foo"><unit units="second" prefix="%s"/></units>\n</model>\n')


def _use_foo(library, module):
    """Give ``module`` a variable in the units foo, which the library defines elsewhere."""
    path = os.path.join(library['modules'], module, 'versions', 'v1', f'{module}_v1_modules.cellml')
    with open(path) as f:
        text = f.read()
    text = text.replace('<math ', '<variable name="q" units="foo"/>\n        <math ', 1).replace(
        '</math>', '<apply><eq/><ci>q</ci><cn xmlns:cellml="http://www.cellml.org/cellml/1.1#" '
                   'cellml:units="foo">1.0</cn></apply></math>', 1)
    with open(path, 'w') as f:
        f.write(text)


@pytest.mark.integration
def test_a_unit_edited_in_the_library_after_a_run_in_it_does_not_stop_the_next(library, tmp_path):
    """The steps' generated models hold units files; a run's step folders are its own, so a
    unit changed in the library afterwards is not 'defined differently' there (#1182)."""
    units = os.path.join(library['modules'], 'shared', 'shared_units.cellml')
    os.makedirs(os.path.dirname(units))
    with open(units, 'w') as f:
        f.write(UNITS % 'milli')
    _use_foo(library, 'lin_a')
    assert run_calibration_workflow(library['twin_split'])['complete']
    with open(units, 'w') as f:
        f.write(UNITS % 'micro')
    assert plan_workflow(library['twin_split'])
    assert run_calibration_workflow(library['twin_split'])['complete']
    assert run_calibration_workflow(library['chain_rest'],
                                    output_dir=str(tmp_path / 'other'))['complete']


@pytest.mark.integration
def test_a_pack_made_with_the_output_dir_on_a_modules_folder_runs_without_the_library(library,
                                                                                    tmp_path):
    """A units file in the folder a run writes to is still the library's: the pack holds it,
    and the packed workflow runs where the library is not (#1182)."""
    with open(os.path.join(library['modules'], 'lin_a', 'my_units.cellml'), 'w') as f:
        f.write(UNITS % 'milli')
    _use_foo(library, 'lin_b')
    output_dir = os.path.join(library['modules'], 'lin_a')
    for _ in range(2):
        assert run_calibration_workflow(library['twin_split'], output_dir=output_dir)['complete']
    pack = str(tmp_path / 'pack')
    pack_workflow(library['twin_split'], pack)
    assert os.path.isfile(os.path.join(pack, 'modules', 'lin_a', 'my_units.cellml'))
    os.rename(os.path.dirname(library['modules']), str(tmp_path / 'gone'))
    assert run_calibration_workflow(os.path.join(pack, 'calibration_workflow.json'),
                                    output_dir=str(tmp_path / 'out'))['complete']


@pytest.mark.unit
def test_a_module_hidden_by_a_workflows_own_library_is_named_in_the_error(library):
    """A workflow file below the library root that names a folder of real modules as its own
    library hides them from the rest of the library; the error says where they are (#1182)."""
    modules = library['modules']
    project = os.path.join(modules, 'proj')
    shutil.move(os.path.join(modules, 'lin_a'), os.path.join(project, 'mods', 'lin_a'))
    with open(os.path.join(project, 'calibration_workflow.json'), 'w') as f:
        json.dump({'schema_version': 1, 'workflow_name': 'x', 'module_library_dirs': ['mods'],
                   'steps': []}, f)
    with open(library['twin_split']) as f:
        workflow = json.load(f)
    for step in workflow['steps']:
        for key in ('obs_data', 'params_for_id'):
            if isinstance(step.get(key), str):
                step[key] = step[key].replace('/lin_a/', '/proj/mods/lin_a/')
    with open(library['twin_split'], 'w') as f:
        json.dump(workflow, f)
    with pytest.raises(WorkflowError) as error:
        plan_workflow(library['twin_split'])
    message = str(error.value)
    assert 'no module lin_a version v1' in message
    assert os.path.join(project, 'mods') in message
    assert os.path.join(project, 'calibration_workflow.json') in message


@pytest.mark.unit
def test_a_runs_step_folders_are_left_out_but_a_real_duplicate_beside_them_is_not(library):
    """In a run's output folder (``inputs/workflows/`` beside the workflow's snapshot) only the steps'
    folders and the target's are the run's own; a module copied anywhere else is still refused
    as defined twice (#1182)."""
    before = ModuleSources({'module_library_dirs': [library['modules']]}).config_files
    out = os.path.join(library['modules'], 'out')
    os.makedirs(os.path.join(out, 'inputs', 'workflows'))
    with open(os.path.join(out, 'calibration_workflow.json'), 'w') as f:
        json.dump({'steps': [{'id': 'fit_a'}]}, f)
    lin_a = os.path.join(library['modules'], 'lin_a')
    for step in ('fit_a', '_target'):
        shutil.copytree(lin_a, os.path.join(out, step, 'generated_models', 'lin_a'))
        run_folders.mark(os.path.join(out, step))
    assert ModuleSources({'module_library_dirs': [library['modules']]}).config_files == before
    shutil.copytree(lin_a, os.path.join(out, 'mine', 'lin_a'))
    with pytest.raises(ValueError, match=r'defined 2 times in module_library_dirs\[0\]'):
        ModuleSources({'module_library_dirs': [library['modules']]}).component_registry()


def _module_in_a_run_folder(modules, made_by_run=True):
    """Move lin_a into the folder of step ``lin_a`` of a run in ``modules/out``, marked as a
    run's folder when ``made_by_run``; return the run's folder and lin_a's."""
    out = os.path.join(modules, 'out')
    os.makedirs(os.path.join(out, 'inputs', 'workflows'))
    with open(os.path.join(out, 'calibration_workflow.json'), 'w') as f:
        json.dump({'steps': [{'id': 'lin_a'}]}, f)
    held = os.path.join(out, 'lin_a')
    shutil.move(os.path.join(modules, 'lin_a'), held)
    if made_by_run:
        run_folders.mark(held)
    return out, held


@pytest.mark.unit
def test_a_module_in_a_runs_step_folder_is_named_in_the_error(library):
    """A module only a run's step folder holds is left out of the scan; the error says where
    it is and why (#1182)."""
    out, held = _module_in_a_run_folder(library['modules'])
    sources = ModuleSources({'module_library_dirs': [library['modules']]})
    assert ('lin_a', 'v1') not in sources.component_registry()
    note = hidden_module_note('lin_a', 'v1')
    assert held in note and f'calibration run in {out}' in note


@pytest.mark.unit
def test_a_module_folder_named_like_a_step_of_a_run_is_read(library):
    """Beside a run's snapshot, only the folders a run made are the run's: a real module folder
    named like one of its steps is still read (#1182)."""
    _module_in_a_run_folder(library['modules'], made_by_run=False)
    sources = ModuleSources({'module_library_dirs': [library['modules']]})
    assert ('lin_a', 'v1') in sources.component_registry()


@pytest.mark.unit
def test_each_scan_forgets_the_folders_an_earlier_scan_left_out(library, tmp_path):
    """In a long-lived process (CUFLynx's server) a scan of another library, or of the same one
    once the folder is no run's, no longer names the folder an earlier scan left out (#1182)."""
    _, held = _module_in_a_run_folder(library['modules'])
    ModuleSources({'module_library_dirs': [library['modules']]})
    assert hidden_module_note('lin_a', 'v1')
    other = build_workflow_library(str(tmp_path / 'other'))['modules']
    ModuleSources({'module_library_dirs': [other]})
    assert hidden_module_note('lin_a', 'v1') == ''
    ModuleSources({'module_library_dirs': [library['modules']]})
    os.remove(os.path.join(held, run_folders.MARKER))
    ModuleSources({'module_library_dirs': [library['modules']]})
    assert hidden_module_note('lin_a', 'v1') == ''



@pytest.mark.integration
def test_an_earlier_releases_output_dir_moved_into_the_library_is_left_out(library, tmp_path):
    """An output dir from before the marker, moved into the library, is still a run's: its
    target folder is recognised by the model's path from _target/ on, not the absolute path
    workflow_result.json stored, so a unit changed in the library afterwards is not 'defined
    differently' in its generated models."""
    units = os.path.join(library['modules'], 'shared', 'shared_units.cellml')
    os.makedirs(os.path.dirname(units))
    with open(units, 'w') as f:
        f.write(UNITS % 'milli')
    _use_foo(library, 'lin_a')
    first = str(tmp_path / 'first')
    assert run_calibration_workflow(library['twin_split'], output_dir=first)['complete']
    for root, _, names in os.walk(first):
        if run_folders.MARKER in names:
            os.remove(os.path.join(root, run_folders.MARKER))
    shutil.move(first, os.path.join(library['modules'], 'moved'))
    with open(units, 'w') as f:
        f.write(UNITS % 'micro')
    assert run_calibration_workflow(library['chain_rest'],
                                    output_dir=str(tmp_path / 'other'))['complete']
