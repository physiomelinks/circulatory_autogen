"""A calibration run deletes only the folders a run made: a step's folder, the target model's
and a view's are cleared on a rerun, and anything else at those paths stops the run before it
writes anything."""
import json
import os
import shutil

import pytest

from libcuflynx.calibration_workflow import plan_workflow, run_calibration_workflow
from libcuflynx.calibration_workflow.runner import (default_output_dir, load_workflow,
                                                    workflow_model)
from libcuflynx.calibration_workflow.spec import WorkflowError
from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.utilities import run_folders

pytestmark = pytest.mark.integration


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _files(folder):
    return sorted(os.path.relpath(os.path.join(r, f), folder)
                  for r, _, names in os.walk(folder) for f in names)


def _rename_step(workflow_path, old, new):
    with open(workflow_path) as f:
        workflow = json.load(f)
    for step in workflow['steps']:
        if step['id'] == old:
            step['id'] = new
    with open(workflow_path, 'w') as f:
        json.dump(workflow, f)


def _refused(library, output_dir, folder, before):
    """Planning names ``folder``; the run stops on it, before writing anything, and every file
    in ``folder`` is still there."""
    with pytest.warns(UserWarning, match='no calibration run made|symbolic link'):
        plan = plan_workflow(library['twin_split'], output_dir=output_dir)
    assert [f['folder'] for f in plan['folders_in_the_way']] == [folder]
    with pytest.raises(WorkflowError, match='a run deletes only the folders a run made') as err:
        run_calibration_workflow(library['twin_split'], output_dir=output_dir)
    assert folder in str(err.value)
    assert not os.path.exists(os.path.join(output_dir, 'calibration_workflow.json'))
    assert _files(folder) == before


def test_a_module_folder_named_like_a_step_is_never_deleted(library):
    """With the output dir the library root, step "lin_a" would clear the module lin_a."""
    _rename_step(library['twin_split'], 'fit_a', 'lin_a')
    module = os.path.join(library['modules'], 'lin_a')
    _refused(library, library['modules'], module, _files(module))


def test_a_users_own_folder_named_like_a_step_is_never_deleted(library, tmp_path):
    out = str(tmp_path / 'out')
    mine = os.path.join(out, 'fit_a')
    os.makedirs(mine)
    with open(os.path.join(mine, 'notes.txt'), 'w') as f:
        f.write('mine')
    _refused(library, out, mine, ['notes.txt'])


def test_a_users_own_target_folder_is_never_deleted(library, tmp_path):
    out = str(tmp_path / 'out')
    mine = os.path.join(out, '_target')
    os.makedirs(mine)
    open(os.path.join(mine, 'notes.txt'), 'w').close()
    _refused(library, out, mine, ['notes.txt'])


def test_a_symlinked_step_folder_is_never_deleted(library, tmp_path):
    """A link is refused even to a folder a run made: clearing it would reach outside."""
    out, elsewhere = str(tmp_path / 'out'), str(tmp_path / 'elsewhere')
    os.makedirs(elsewhere)
    run_folders.mark(elsewhere)
    os.makedirs(out)
    os.symlink(elsewhere, os.path.join(out, 'fit_a'))
    before = _files(elsewhere)
    _refused(library, out, os.path.join(out, 'fit_a'), before)
    assert os.path.islink(os.path.join(out, 'fit_a'))


def test_a_rerun_clears_its_own_folders(library, tmp_path):
    out = str(tmp_path / 'out')
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']
    for name in ('fit_a', 'fit_b', '_target'):
        assert os.path.isfile(os.path.join(out, name, run_folders.MARKER))
    stale = os.path.join(out, 'fit_a', 'stale.txt')
    open(stale, 'w').close()
    assert plan_workflow(library['twin_split'], output_dir=out)['folders_in_the_way'] == []
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']
    assert not os.path.exists(stale)


def test_an_output_dir_an_earlier_release_wrote_still_reruns(library, tmp_path):
    """Folders from before the marker are recognised by what such a run left: a step's
    step_result.json, the target model workflow_result.json names."""
    out = str(tmp_path / 'out')
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']
    for root, _, names in os.walk(out):
        if run_folders.MARKER in names:
            os.remove(os.path.join(root, run_folders.MARKER))
    assert plan_workflow(library['twin_split'], output_dir=out)['folders_in_the_way'] == []
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']


def test_an_earlier_releases_step_folder_with_no_result_stops_the_run(library, tmp_path):
    """An interrupted step from before the marker cannot be told from a user's folder: the
    run stops rather than delete it."""
    out = str(tmp_path / 'out')
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']
    os.remove(os.path.join(out, 'fit_a', run_folders.MARKER))
    os.remove(os.path.join(out, 'fit_a', run_folders.STEP_RESULT))
    with pytest.raises(WorkflowError, match='fit_a is a folder no calibration run made'):
        run_calibration_workflow(library['twin_split'], output_dir=out)
    assert os.path.isdir(os.path.join(out, 'fit_a'))


def test_a_view_never_deletes_a_folder_no_run_made(library, tmp_path):
    out, work = str(tmp_path / 'out'), str(tmp_path / 'work')
    mine = os.path.join(work, 'fit_a')
    os.makedirs(mine)
    open(os.path.join(mine, 'notes.txt'), 'w').close()
    with pytest.raises(WorkflowError, match='a run deletes only the folders a run made'):
        workflow_model(library['twin_split'], 'fit_a', output_dir=out, work_dir=work,
                       validate=False)
    assert _files(mine) == ['notes.txt']
    shutil.rmtree(mine)
    for _ in range(2):  # its own view folder is made again
        view = workflow_model(library['twin_split'], 'fit_a', output_dir=out, work_dir=work,
                              validate=False)
        assert os.path.isfile(view['model_path'])


def test_a_run_of_one_step_is_not_stopped_by_another_steps_folder(library, tmp_path):
    """Only the folders a run clears stop it: ``only`` runs past another step's folder that no
    run made (an earlier release's cancelled step), which the plan still lists."""
    out = str(tmp_path / 'out')
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']
    for name in (run_folders.MARKER, run_folders.STEP_RESULT):
        os.remove(os.path.join(out, 'fit_b', name))
    with pytest.warns(UserWarning, match='fit_b is a folder no calibration run made'):
        plan = plan_workflow(library['twin_split'], output_dir=out)
    assert [f['step'] for f in plan['folders_in_the_way']] == ['fit_b']
    run_calibration_workflow(library['twin_split'], output_dir=out, only='fit_a')
    assert os.path.isdir(os.path.join(out, 'fit_b'))
    with pytest.raises(WorkflowError, match='fit_b is a folder no calibration run made'):
        run_calibration_workflow(library['twin_split'], output_dir=out, only='fit_b')


def test_a_view_never_deletes_a_module_in_the_output_dirs_models_folder(library):
    """The view folder's place (<output_dir>/models/<view>) is no sign a run made it: with the
    output dir the library root, a module at models/fit_a keeps every file."""
    out = library['modules']
    module = os.path.join(out, 'models', 'fit_a')
    shutil.copytree(os.path.join(out, 'lin_a'), module)
    config = os.path.join(module, 'versions', 'v1', 'lin_a_v1_modules_config.json')
    with open(config) as f:
        entries = json.load(f)
    entries[0]['module_type'] = 'fit_a'  # a module of its own, not a second lin_a
    with open(config, 'w') as f:
        json.dump(entries, f)
    before = _files(module)
    with pytest.raises(WorkflowError, match='Generate the view into another work_dir'):
        workflow_model(library['twin_split'], 'fit_a', output_dir=out,
                       work_dir=os.path.join(out, 'models'), validate=False)
    assert _files(module) == before


def _old_release_run(library, out):
    """An output dir as a release from before the marker left it."""
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']
    for root, _, names in os.walk(out):
        if run_folders.MARKER in names:
            os.remove(os.path.join(root, run_folders.MARKER))


def test_an_earlier_releases_output_dir_moved_or_copied_still_reruns(library, tmp_path):
    """The target folder is recognised by the model's path from _target/ on, not the absolute
    path workflow_result.json stored; a copy reruns and leaves the original as it was."""
    first = str(tmp_path / 'first')
    _old_release_run(library, first)
    copied, moved = str(tmp_path / 'copied'), str(tmp_path / 'moved')
    shutil.copytree(first, copied)
    original = {f: open(os.path.join(first, f), 'rb').read() for f in _files(first)}
    assert plan_workflow(library['twin_split'], output_dir=copied)['folders_in_the_way'] == []
    assert run_calibration_workflow(library['twin_split'], output_dir=copied)['complete']
    assert {f: open(os.path.join(first, f), 'rb').read() for f in _files(first)} == original
    shutil.move(first, moved)
    assert run_calibration_workflow(library['twin_split'], output_dir=moved)['complete']


@pytest.mark.parametrize('sep', ['/', '\\'])
def test_an_earlier_releases_target_is_recognised_by_its_model_file(tmp_path, sep):
    """The stored model path may use either separator; the file must be in this _target."""
    target = tmp_path / '_target'
    (target / 'model').mkdir(parents=True)

    def stored(path):
        with open(tmp_path / run_folders.WORKFLOW_RESULT, 'w') as f:
            json.dump({'target_model': {'model_path': path}}, f)
        return run_folders.target_made_by_old_run(str(target))

    old = sep.join(['C:', 'elsewhere', 'out', '_target', 'model', 'm.cellml'])
    assert not stored(old)  # the file it names is not here
    (target / 'model' / 'm.cellml').write_text('')
    assert stored(old)
    assert not stored(sep.join(['C:', 'out', 'other', 'm.cellml']))
    assert not stored(sep.join(['C:', 'out', '_target', 'model', '..', 'model', 'm.cellml']))


def test_an_empty_folder_in_the_way_is_used(library, tmp_path):
    out = str(tmp_path / 'out')
    for name in ('fit_a', '_target'):
        os.makedirs(os.path.join(out, name))
    assert plan_workflow(library['twin_split'], output_dir=out)['folders_in_the_way'] == []
    assert run_calibration_workflow(library['twin_split'], output_dir=out)['complete']


def test_a_plan_without_an_output_dir_checks_no_folders(library, tmp_path, recwarn):
    """The run may go anywhere, so nothing is checked; a dry run checks the folder the run
    would go to, the default one when it is given none."""
    mine = os.path.join(default_output_dir(load_workflow(library['twin_split'])), 'fit_a')
    os.makedirs(mine)
    open(os.path.join(mine, 'notes.txt'), 'w').close()
    assert plan_workflow(library['twin_split'])['folders_in_the_way'] == []
    assert not [w for w in recwarn if 'no calibration run made' in str(w.message)]
    with pytest.warns(UserWarning, match='no calibration run made'):
        plan = run_calibration_workflow(library['twin_split'], dry_run=True)
    assert [f['folder'] for f in plan['folders_in_the_way']] == [mine]
