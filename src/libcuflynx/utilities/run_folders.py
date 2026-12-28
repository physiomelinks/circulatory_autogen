"""The folders a calibration workflow run makes in its output directory, which a later run of
that directory clears and makes again. A run deletes a folder only when it can tell that a run
made it: the folder holds :data:`MARKER`, which a run writes into each folder it makes, or it
was made by a release from before the marker and holds what such a run left there (the
``old_sign`` callers pass: a step's ``step_result.json``, the target model ``workflow_result.json``
names). Anything else at that path (a module folder named like a step, a user's own folder, a
symbolic link) is refused, and the run stops before it deletes or writes anything.

This module imports nothing from libcuflynx, so the module library scan can use it too."""
import json
import os
import shutil

#: The file a run writes into each folder of its output directory that it makes.
MARKER = '.made_by_calibration_run'
#: A finished step's result file (``calibration_workflow.runner.STEP_RESULT``).
STEP_RESULT = 'step_result.json'
#: A run's summary in its output directory (``calibration_workflow.runner.WORKFLOW_RESULT``).
WORKFLOW_RESULT = 'workflow_result.json'


def step_made_by_old_run(path):
    """Whether ``path`` is a step folder a release from before :data:`MARKER` made: it holds
    the step's result, or a part of a shared fit step does."""
    if os.path.isfile(os.path.join(path, STEP_RESULT)):
        return True
    parts = os.path.join(path, 'parts')
    return os.path.isdir(parts) and any(
        os.path.isfile(os.path.join(parts, p, STEP_RESULT)) for p in os.listdir(parts))


def target_made_by_old_run(path):
    """Whether ``path`` is the target model's folder a release from before :data:`MARKER`
    made: the ``workflow_result.json`` beside it names a target model inside it."""
    try:
        with open(os.path.join(os.path.dirname(path), WORKFLOW_RESULT)) as f:
            model = (json.load(f).get('target_model') or {}).get('model_path')
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(model, str) and os.path.realpath(model).startswith(
        os.path.realpath(path) + os.sep)


def made_by_run(path, old_sign=step_made_by_old_run):
    """Whether ``path`` is a folder (not a link to one) that a run made."""
    return (os.path.isdir(path) and not os.path.islink(path)
            and (os.path.isfile(os.path.join(path, MARKER)) or old_sign(path)))


def why_not_cleared(path, old_sign=step_made_by_old_run):
    """Why a run may not clear ``path``, or None when it may: nothing is there, or a run made
    the folder there."""
    if not os.path.lexists(path) or made_by_run(path, old_sign):
        return None
    if os.path.islink(path):
        return 'is a symbolic link'
    if not os.path.isdir(path):
        return 'is a file'
    return 'is a folder no calibration run made'


def refusal(path, what, reason):
    """The message of a run that stops rather than clear ``path``, the folder of ``what``."""
    return (f'{path} {reason}, so the run does not clear it to write {what} there: a run '
            f'deletes only the folders a run made. Run into another output directory, or give '
            f'the step another id. If the folder is an earlier run\'s, delete it yourself.')


def mark(path):
    """Record that a run made the folder ``path``."""
    marker = os.path.join(path, MARKER)
    if not os.path.isfile(marker):
        with open(marker, 'w') as f:
            json.dump({'made_by': 'a libcuflynx calibration workflow run'}, f)


def fresh(path, old_sign=step_made_by_old_run):
    """Make ``path`` an empty folder a run made, deleting the run's earlier one there. Returns
    None, or :func:`why_not_cleared`'s reason, having changed nothing."""
    reason = why_not_cleared(path, old_sign)
    if reason:
        return reason
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)
    mark(path)
    return None
