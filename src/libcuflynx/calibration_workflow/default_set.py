"""A calibration workflow's run written as a model's parameter set, with a record of its inputs.

A model whose values come from a calibration workflow keeps the workflow beside its parameter set
(``parameterisations/<p>/``)::

    <p>_parameters.json      the workflow's result: write_default_set writes it, nothing else does
    <p>_calibration.json     its calibration record: the date, the libcuflynx version and the
                             sha256 of every workflow input (calibration_record.schema.json)

The inputs are every file in the workflow's folder and in the input folders beside it
(``../uncalibrated/`` by default, the values the workflow starts from), except the two files
above, chart layouts (``*.layout.json``, which CUFLynx writes beside each workflow when a box
is moved: a folder may hold several workflows), notes (``*.md``), dotfiles, dot-folders (``.ipynb_checkpoints``) and the folders in
NOT_INPUT_DIRS. default_set_stale says which of them changed since the set was written.
"""
import datetime
import errno
import json
import os
import stat

from libcuflynx.calibration_workflow.runner import _libcuflynx_version, sha256, \
    write_calibrated_parameters_to
from libcuflynx.schemas import CALIBRATION_RECORD_SCHEMA
from libcuflynx.schemas.validation import validate

DEFAULT = 'default'
UNCALIBRATED = 'uncalibrated'
#: folders that hold no input: Python caches, and where a workflow run writes its results
#: (CUFLynx runs a workflow in <workflow folder>/output/ or workflow_output/<name>/)
NOT_INPUT_DIRS = ('__pycache__', 'output', 'workflow_output')
PARAMETERS_SUFFIX = '_parameters.json'
RECORD_SUFFIX = '_calibration.json'
LAYOUT_SUFFIX = '.layout.json'


def default_set_paths(workflow_path, parameterisation=DEFAULT):
    """``(<p>_parameters.json, <p>_calibration.json)`` beside the workflow."""
    root = os.path.dirname(os.path.abspath(workflow_path))
    return (os.path.join(root, parameterisation + PARAMETERS_SUFFIX),
            os.path.join(root, parameterisation + RECORD_SUFFIX))


def _input_dirs(workflow_path, extra_input_dirs):
    root = os.path.dirname(os.path.abspath(workflow_path))
    if extra_input_dirs is None:
        extra_input_dirs = (os.path.join(os.path.dirname(root), UNCALIBRATED),)
    return root, [root] + [os.path.join(root, d) for d in extra_input_dirs]


def workflow_inputs(workflow_path, parameterisation=DEFAULT, extra_input_dirs=None):
    """``{path: sha256}`` of every input of the workflow, paths relative to its folder with '/'
    separators. ``extra_input_dirs`` (relative to the workflow's folder, or absolute) default to
    ``../uncalibrated``; one that does not exist adds nothing."""
    root, tops = _input_dirs(workflow_path, extra_input_dirs)
    outputs = set(default_set_paths(workflow_path, parameterisation))
    out = {}
    for top in tops:
        for d, dirs, files in os.walk(top):
            dirs[:] = sorted(x for x in dirs if x not in NOT_INPUT_DIRS and not x.startswith('.'))
            for f in sorted(files):
                path = os.path.join(d, f)
                if not f.endswith(('.md', LAYOUT_SUFFIX)) and not f.startswith('.') \
                        and path not in outputs:
                    out[os.path.relpath(path, root).replace(os.sep, '/')] = sha256(path)
    return out


def read_calibration_record(path):
    """The calibration record at ``path``, checked against its schema."""
    with open(path) as f:
        record = json.load(f)
    validate(CALIBRATION_RECORD_SCHEMA, record, source=path, what='calibration record')
    return record


def write_default_set(workflow_path, run_dir, parameterisation=DEFAULT, module_library_dirs=None,
                      extra_input_dirs=None):
    """Write the workflow run in ``run_dir`` (every step done and current) as the parameter set
    ``<p>_parameters.json`` beside the workflow, and its record ``<p>_calibration.json``; return
    the parameters path. The record replaces any earlier one: its inputs are those the set was
    calibrated from.

    Both files are replaced, or neither is. WorkflowError when the run is not complete and
    current; an OSError naming the file when an input cannot be read or a file of the set (or
    its folder) cannot be written, all found before either file changes. A file of the set that
    is a symbolic link is written through: its target gets the new values, in the target's
    folder. An existing file keeps its permissions."""
    params_path, record_path = default_set_paths(workflow_path, parameterisation)
    targets = [os.path.realpath(p) for p in (params_path, record_path)]
    record = {'date': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d'),
              'libcuflynx_version': _libcuflynx_version(),
              'inputs': workflow_inputs(workflow_path, parameterisation, extra_input_dirs)}
    validate(CALIBRATION_RECORD_SCHEMA, record, source=record_path, what='calibration record')
    for path in targets + [os.path.dirname(t) for t in targets]:
        if os.path.exists(path) and not os.access(path, os.W_OK):
            raise PermissionError(errno.EACCES, 'cannot be written, so the parameter set was '
                                  'not saved (neither file changed)', path)
    tmp = []
    try:
        for path in targets:
            # a dotfile beside its target, so not an input and moved onto it in one step
            t = os.path.join(os.path.dirname(path),
                             f'.saving-{os.getpid()}-{os.path.basename(path)}')
            open(t, 'w').close()
            tmp.append(t)
        write_calibrated_parameters_to(workflow_path, run_dir, tmp[0],
                                       module_library_dirs=module_library_dirs)
        with open(tmp[1], 'w') as f:
            json.dump(record, f, indent=1)
            f.write('\n')
        for t, path in zip(tmp, targets):     # made as open() makes files, or as the old one was
            if os.path.exists(path):
                os.chmod(t, stat.S_IMODE(os.stat(path).st_mode))
        _replace_both(tmp, targets)
        tmp = []
    finally:
        for t in tmp:
            if os.path.exists(t):
                os.remove(t)
    return params_path


def _replace_both(sources, targets):
    """Move each of ``sources`` onto its target; if the second move fails, put the first target
    back as it was."""
    first = targets[0]
    old = None
    if os.path.exists(first):
        with open(first, 'rb') as f:
            old = f.read()
    os.replace(sources[0], first)
    try:
        os.replace(sources[1], targets[1])
    except OSError:
        if old is None:
            os.remove(first)
        else:
            with open(first, 'wb') as f:
                f.write(old)
        raise


def default_set_stale(workflow_path, parameterisation=DEFAULT, extra_input_dirs=None):
    """Why ``<p>_parameters.json`` is not the workflow's result for its inputs as they are now:
    ``[]`` when it is; else no record, a record with no inputs (a calibration summary only), or
    each input changed, added or removed since the set was written."""
    record_path = default_set_paths(workflow_path, parameterisation)[1]
    name = os.path.basename(record_path)
    if not os.path.isfile(record_path):
        return [f'the parameter set {parameterisation} has no {name}: it was not written by '
                'the workflow']
    then = read_calibration_record(record_path).get('inputs')
    if then is None:
        return [f'{name} records no inputs: it was not written by the workflow']
    now = workflow_inputs(workflow_path, parameterisation, extra_input_dirs)
    return ([f'{p} changed' for p in sorted(now) if p in then and then[p] != now[p]]
            + [f'{p} added' for p in sorted(set(now) - set(then))]
            + [f'{p} removed' for p in sorted(set(then) - set(now))])
