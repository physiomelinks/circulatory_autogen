'''A workflow stored in its module library runs again: the copy of the library a run packs
into its output directory (``inputs/workflows/<name>/<stamp>/modules``) is that workflow's own
library and is not read as a second definition of the library's modules (#1182).'''

import json
import os
import shutil

import pytest

from libcuflynx.calibration_workflow import plan_workflow, run_calibration_workflow
from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.utilities.module_library import ModuleSources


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
    if output_dir is None:
        # the second run of the unchanged workflow reuses the first's pack and system copy
        assert len(_files(out)) - len(after_first) < 50
    else:
        # with the output dir at the library root, the steps' generated units files are read
        # as the library's from the second run on: one more copy, then none
        after_second = _files(out)
        assert run_calibration_workflow(library['twin_split'], output_dir=output_dir)['complete']
        assert len(_files(out)) - len(after_second) < 50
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
