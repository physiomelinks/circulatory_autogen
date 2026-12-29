'''
Running a calibration workflow: every step through the normal path of its kind (param_id,
sensitivity analysis, emulator training, identifiability analysis, a parameter sweep or one
simulation), in
dependency order, then merging the calibrations' results and the values set by hand into the
workflow's target.

Output layout (``output_dir``)::

    calibration_workflow.json      the workflow as run
    workflow_result.json           order, per-step provenance, the merged parameter set, the
                                   commits and libCellML version it ran with
    provenance_graph.json          how every value was set (reporting/provenance.py)
    provenance.svg                 that graph as a diagram
    <step_id>/
        step_result.json           calibrated values, fixed values and priors used, input hashes
                                   and the libcuflynx version that ran the step
        model/                     the generated step model (resources/, generated_models/)
        param_id/                  the normal param_id outputs (best_param_vals.npy, ...)
        <step_id>_params_for_id.json  a reduction's choice, or a step's own with the
                                   parameters priors_from adds
        distribution/              only with store_distribution (see distributions.py)
        sensitivity/               a sensitivity step's outputs (sa_options.output_dir)
        emulator/                  an emulation step's emulator
        <step_id>_laplace_*.npy    an identifiability step's Laplace mean and covariance
        param_id/profile_likelihood/  an identifiability step's profiles (method
                                   profile_likelihood)
        <step_id>_calibrated.cellml  a calibration's model with its best fit (a CellML model)
        uq/                        a uq step's run (its chain, or its Laplace mean and
                                   covariance); its distribution is in distribution/
        sweep/                     a sweep or simulate step's runs (sweep.py)
        figure/                    a figure step's files (figures.py)
    _target/model/                 the target generated with every merged value
    models/<view>/                 models generated for viewing (workflow_model with this
                                   work_dir)
    inputs/                        the study's copies of its inputs (cuflynx_study)

No step may be named ``models``, ``target`` (the target's view), ``_target`` or ``inputs``.

A step's model is generated from a library module or from a copy of its module array; the
files the workflow names are only read.

Under MPI every rank runs every step (calibration is parallel); generation and every file
write happen on rank 0, and what rank 0 reads is broadcast.
'''

import copy
import csv
import datetime
import glob
import hashlib
import json
import os
from libcuflynx.utilities import atomic_files
import shutil
import tempfile
import time
import warnings

import numpy as np

from libcuflynx.errors import CAInputError
from libcuflynx.calibration_workflow import figures, naming, overwrites, sweep as sweep_runs
from libcuflynx.parsers.PrimitiveParsers import DEFAULT_DO_AD, DEFAULT_MODEL_TYPE
from libcuflynx.utilities import cuflynx_study
from libcuflynx.utilities import run_folders
from libcuflynx.calibration_workflow.distributions import (DISTRIBUTION_DIR,
                                                           StoredDistribution,
                                                           parameters_from_info)
from libcuflynx.calibration_workflow.generate import (UnsetModelParameters, generate_model,
                                                      read_parameter_rows)
from libcuflynx.calibration_workflow.protocol_factors import has_factors, resolve_factors
from libcuflynx.calibration_workflow.resolve import (CalibratedParameter, shared_fit_names,
                                                     read_calibrated_parameters,
                                                     resolve_workflow, reads_module_library,
                                                     check_merged_once)
from libcuflynx.calibration_workflow.select import (UnsetParametersError, protocol_values,
                                                    step_input_paths, write_step_inputs)
from libcuflynx.sensitivity_analysis.parameter_reduction import ParamReduction
from libcuflynx.sensitivity_analysis.parameter_reduction import REPORT_FILE as REDUCTION_REPORT_FILE
from libcuflynx.calibration_workflow.spec import (INHERITED_BASE, PART_SEP, PATH_SETTINGS,
                                                  SWEEP_KINDS,
                                                  TARGET_SOURCE_KINDS,
                                                  WORKFLOW_FILE_NAME, WorkflowError,
                                                  load_workflow, refuse_older_step_keys,
                                                  uq_method, uq_options as _uq_options,
                                                  uses_log_posterior)
from libcuflynx.utilities.parameters_file import DERIVED as DERIVED_ORIGIN, ORIGINS, is_leaf
from libcuflynx.utilities.parameter_names import output_model_name
from libcuflynx.utilities.mpi_utils import run_on_root
from libcuflynx.utilities.paths import git_state, repo_root

STEP_RESULT = 'step_result.json'
# the inputs of a step that are not one file: their digests are in its recorded inputs
SETTINGS_INPUT = 'settings'
#: the inputs that are a step's user function files, and the settings naming them
FUNCS_INPUTS = {'operation_funcs': 'operation_funcs_external_path',
                'cost_funcs': 'cost_funcs_external_path',
                'modifier_funcs': 'modifier_funcs_external_path'}
LIBRARY_INPUT = 'module_library'
#: the input that is the files defining the library modules a step's model uses (``files``)
MODULES_INPUT = 'library_modules'
#: what ``changed_inputs`` calls a step whose model, or its place in the target, is another
MODEL_INPUT = 'model'
#: the files of a module library a model is generated from
LIBRARY_FILE_SUFFIXES = ('.cellml', '_modules_config.json', '_parameters.json')
#: the inputs that may be a parameters file (utilities/parameters_file.py): their digest covers
#: each value and its units only (:func:`parameters_digest`)
PARAMETERS_INPUTS = ('parameters', 'target_parameters', 'target_parameters_file')
#: the leaf keys a step's run depends on: editing any other (a note, an origin, a reason)
#: leaves the steps that read the file current
RUN_LEAF_KEYS = ('value', 'units')
# where a step's calibrated values come from
POINT_BEST_FIT = 'best_fit'
POINT_POSTERIOR_MEDIAN = 'posterior_median'
WORKFLOW_RESULT = 'workflow_result.json'
TARGET_DIR = '_target'
#: the folder of a run's output directory that workflow_model may generate into; the schema
#: refuses it as a step id
MODELS_DIR = 'models'
# the file prefix the target's model is generated with
TARGET_PREFIX = 'target'
SENSITIVITY_DIR = 'sensitivity'
EMULATOR_DIR = 'emulator'
UQ_DIR = 'uq'
#: the input of a step on an emulator trained outside the workflow (emulator_dir)
EMULATOR_INPUT = 'emulator'
#: the input that is a CellML model's file with the files it imports
CELLML_INPUT = 'cellml_model'
#: the inputs that are the model itself: a result from another model gives the target nothing
MODEL_INPUTS = (MODEL_INPUT, MODULES_INPUT, 'module_array', 'external_model', CELLML_INPUT)
#: the samples a uq step's Laplace approximation stores, unless UQ_options.num_samples says
LAPLACE_SAMPLES = 2000
#: where a uq step's posterior predictive check is written, in its step directory
POSTERIOR_PREDICTIVE_DIR = 'posterior_predictive'
#: the draws it simulates, unless UQ_options.posterior_predictive_samples says
POSTERIOR_PREDICTIVE_SAMPLES = 100
#: the error vectors a calibration step writes (param_id/plot_outputs.py), in its run directory
ERROR_VECTOR_FILES = ('percent_error_vec.npy', 'error_vec_names.npy')
#: what a calibration step's result keeps of each held-out item's validation (the series are in
#: its ``validation_results`` file)
VALIDATION_SUMMARY_KEYS = ('data_item_name', 'data_reference', 'operand', 'operation', 'unit',
                           'data_type', 'n_points', 'rmse', 'nrmse', 'mean_abs_z', 'within_2std')
#: where an identifiability step's profile likelihood is written, in its run directory
PROFILE_DIR = 'profile_likelihood'
SOBOL_INDICES_GLOB = 'all_outputs_n*_Sobol_indices.csv'
#: the result keys the study manifest lists as each kind's outputs
STEP_OUTPUTS = {'calibration': ('param_id_output_dir', 'distribution_dir', 'calibrated_model',
                                'percent_error_vec', 'error_vec_names', 'validation_results'),
                'sensitivity': ('sensitivity_dir', 'sobol_indices', 'local_sensitivity_signed'),
                'reduction': ('params_for_id',),
                'emulation': ('emulator_dir',),
                'identifiability': ('laplace', 'profile_likelihood_dir'),
                'set': (),
                'combine': (),
                'shared_fit': ('param_id_output_dir',),
                'sweep': ('sweep_dir', 'sweep_results'),
                'uq': ('uq_output_dir', 'distribution_dir', 'posterior_predictive_dir',
                       'posterior_predictive_draws', 'posterior_predictive_coverage',
                       'posterior_predictive_series'),
                'simulate': ('sweep_dir', 'sweep_results'),
                'figure': ('figure_dir', 'figures')}
#: what a value set by a set step is marked with
SET_BY_HAND = 'set_by_hand'
assert SET_BY_HAND in ORIGINS

# what a step's user_inputs get unless the workflow's settings say otherwise
STEP_DEFAULTS = {'model_type': DEFAULT_MODEL_TYPE, 'DEBUG': False, 'do_ad': DEFAULT_DO_AD, 'do_ia': False,
                 'UQ_options': {}}


class WorkflowStepError(RuntimeError):
    '''A step that failed while running.'''

    def __init__(self, step_id, message):
        super().__init__(f'step "{step_id}": {message}')
        self.step_id = step_id
        self.message = message

    def __reduce__(self):
        # pickled to reach the other ranks (run_on_root)
        return (type(self), (self.step_id, self.message))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


#: the keys of a model's ``as_dict`` that are paths
MODEL_PATH_KEYS = ('module_array', 'parameters', 'external_model_path', 'cellml_model_path')


def workflow_digest(path):
    '''The sha256 of a workflow file's content without its figure steps, whatever the key
    order: adding or changing a figure step after a run leaves the run's values current.'''
    with open(path, encoding='utf-8-sig') as f:
        raw = json.load(f)
    if isinstance(raw.get('steps'), list):
        raw['steps'] = [step for step in raw['steps']
                        if not (isinstance(step, dict) and step.get('kind') == 'figure')]
    return settings_digest(raw)


def settings_digest(settings):
    '''The sha256 of a step's settings, whatever their key order.'''
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def step_settings_digest(workflow, step):
    '''The digest a step's ``settings`` input records: a set step's entries, a combine step's
    inputs and options, a reduction's options, a figure step's declaration, or the workflow's
    settings with the step's on top, and a sweep's or simulate step's ``sweep`` block with them.
    Formatting and key order of the file do not change it, nor does where the files its path
    settings name are (:func:`digest_settings`).'''
    if step.kind == 'figure':
        return settings_digest(figures.declaration(step))
    if step.kind == 'set':
        return settings_digest(step.set_values + step.set_thetas)
    if step.kind == 'combine':
        return settings_digest({'combine_from': step.combine_from, 'combine': step.combine})
    if step.kind == 'shared_fit':
        # each part's files and settings are inputs of their own (Runner.inputs)
        return settings_digest({'parts': [part.part_id for part in step.parts], 'tie': step.tie,
                                'settings': digest_settings(workflow.step_settings(step))})
    if step.kind == 'reduction':
        return settings_digest(step.reduction)
    settings = digest_settings(workflow.step_settings(step))
    if step.kind in SWEEP_KINDS:
        return settings_digest({'settings': settings, 'sweep': step.sweep})
    return settings_digest(settings)


def digest_settings(settings):
    '''``settings`` with each path setting replaced by what it names (``path_digest``). The user
    function files (``FUNCS_INPUTS``) are left out: each is an input of its own, by its content.'''
    for setting in FUNCS_INPUTS.values():
        settings.pop(setting, None)
    for key in PATH_SETTINGS:
        if settings.get(key):
            settings[key] = path_digest(settings[key])
    return settings


def path_digest(path):
    '''What a path-valued setting contributes to a step's settings digest: the file's contents
    or a directory's module files, so that a run copied elsewhere is not stale, and the path
    itself when there is nothing there.'''
    if os.path.isfile(path):
        return sha256(path)
    if os.path.isdir(path):
        return module_library_digest([path])
    return path


def parameters_digest(path):
    '''The sha256 of a parameters file's values: each parameter's path, ``value`` and
    ``units`` (``RUN_LEAF_KEYS``), whatever their order. A note, origin or reason can change
    without a rerun; the outputs that show them read the file when they are written. A file
    that is not a parameters file's JSON gets its plain sha256.'''
    try:
        with open(path, encoding='utf-8-sig') as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return sha256(path)
    if not isinstance(doc, dict):
        return sha256(path)
    values = []

    def walk(node, place):
        for key, child in node.items():
            if is_leaf(child):
                values.append([place + [key]] + [child.get(k) for k in RUN_LEAF_KEYS])
            elif isinstance(child, dict):
                walk(child, place + [key])
    walk(doc, [])
    return settings_digest(sorted(values, key=lambda v: v[0]))


def directory_digest(directory):
    '''The sha256 of the files under ``directory``: their relative paths and contents.'''
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, directory).encode('utf-8'))
            digest.update(sha256(path).encode('ascii'))
    return digest.hexdigest()


def cellml_digest(path):
    '''The sha256 of a CellML file, of every file it imports and of its python derivations'
    files.'''
    from libcuflynx.calibration_workflow.cellml_files import cellml_imports
    from libcuflynx.derivations.runtime import python_derivation_files
    digest = hashlib.sha256(sha256(path).encode('ascii'))
    for imported in cellml_imports(path) + python_derivation_files(path):
        digest.update(sha256(imported).encode('ascii'))
    return digest.hexdigest()


def input_digest(key, path):
    '''The digest a step's input ``key`` records for ``path``: the CellML model's covers its
    imports, an emulator's its directory, the module library's every library directory, a
    parameters file's its values (:func:`parameters_digest`), and any other input's is the
    file's sha256, ``key`` read without a shared fit part's ``<part>/``. Both the runner and the
    provenance graph use it.'''
    key = key.rpartition(PART_SEP)[2]
    if key == CELLML_INPUT:
        return cellml_digest(path)
    if key == EMULATOR_INPUT:
        return directory_digest(path)
    if key == LIBRARY_INPUT:
        return module_library_digest(path.split(os.pathsep))
    if key in PARAMETERS_INPUTS:
        return parameters_digest(path)
    return sha256(path)


def module_library_digest(library_dirs):
    '''The sha256 of the module files under ``library_dirs``: their paths within each directory
    and their contents, a parameterisation's values only (:func:`parameters_digest`).'''
    digest = hashlib.sha256()
    for directory in library_dirs:
        for root, dirs, files in os.walk(directory):
            dirs.sort()
            for name in sorted(files):
                if name.endswith(LIBRARY_FILE_SUFFIXES):
                    path = os.path.join(root, name)
                    content = (parameters_digest(path) if name.endswith('_parameters.json')
                               else sha256(path))
                    digest.update(os.path.relpath(path, directory).encode('utf-8'))
                    digest.update(content.encode('ascii'))
    return digest.hexdigest()


def files_digest(files):
    '''The sha256 of ``files`` by name and content, wherever they are and in any order.'''
    return settings_digest(sorted(
        [os.path.basename(path), sha256(path) if os.path.isfile(path) else '']
        for path in files))


def model_identity(model):
    '''``model`` (a spec model's ``as_dict``) without the paths of its files, whose contents are
    inputs of their own: what says a step runs another model.'''
    return {key: None if key in MODEL_PATH_KEYS else value
            for key, value in (model or {}).items()}


def _now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def _get_comm(comm):
    if comm is not None:
        return comm
    from libcuflynx.utilities.mpi_utils import get_MPI
    return get_MPI().COMM_WORLD


def _libcuflynx_version():
    try:
        from importlib.metadata import version
        return version('libcuflynx')
    except Exception:
        return None


def _libcellml_version():
    try:
        from libcellml import versionString
        return versionString()
    except ImportError:
        return None


def default_output_dir(workflow):
    '''Where a run goes when it is given no output directory:
    ``workflow_output/<workflow_name>`` beside the workflow file (the working directory for a
    workflow given as a dict), which is ``WorkflowBuilder.output_dir``.'''
    base = os.path.dirname(workflow.path) if workflow.path else os.getcwd()
    return os.path.join(base, 'workflow_output', workflow.name)


def _profile_record(summary_path, names):
    '''What an identifiability step's result keeps of a profile likelihood
    (``ProfileLikelihood._save_results``): its directory, summary and options, and per parameter
    (named by ``names``, one per params_for_id entry, as the file's index picks) the profile's
    file, the value profiled about, its cost and the 95% interval. The sweeps (``param_values``,
    ``costs``, ``optima``) are in each file.'''
    with open(summary_path, encoding='utf-8') as f:
        summary = json.load(f)
    directory = os.path.dirname(summary_path)
    profiles = []
    for index, path in sorted((int(os.path.basename(p).split('_')[1]), p)
                              for p in glob.glob(os.path.join(directory, 'param_*.json'))):
        with open(path, encoding='utf-8') as f:
            profile = json.load(f)
        profiles.append({'parameter': names[index], 'file': path, 'best_val': profile['best_val'],
                         'best_cost': profile['best_cost'], 'ci_95': profile['ci_95']})
    return {'dir': directory, 'summary': summary_path, 'num_points': summary['num_points'],
            'range_factor': summary['range_factor'],
            'nll_threshold_95': summary['nll_threshold_95'], 'profiles': profiles}


def _member_values(step, param_id, info, values):
    '''``(member_values, modifiers)`` of a calibration's ``values`` (one per params_for_id
    entry): per entry, the value of each parameter it names, and a record of each modifier
    entry. A ``targets`` entry gives its value to every parameter. A ``modifies`` entry's value
    is theta, so its parameters get ``modifier(theta, baseline_i)`` by the engine's own
    expansion, at the baselines ``param_id`` (the run's CVS0DParamID) resolved; the record is
    ``{name, modifier, targets, theta, baselines, values}``.'''
    from libcuflynx.parsers.PrimitiveParsers import expand_modifier_param_vals
    names = [list(q) if isinstance(q, (list, tuple)) else [q] for q in info['param_names']]
    if not info.get('modifiers'):
        return [[float(value)] * len(q) for q, value in zip(names, values)], []
    resolved = getattr(getattr(param_id, 'param_id', None), 'param_id_info', None)
    if not resolved or len(resolved.get('param_names', ())) != len(names):
        raise WorkflowStepError(step.id, 'its params_for_id has modifier entries, and the '
                                         'calibration kept no baselines to give their '
                                         'parameters values from.')
    expanded = expand_modifier_param_vals(resolved, [float(v) for v in values])
    by_index = {mod['index']: mod for mod in resolved['modifiers']}
    member_values, modifiers = [], []
    for index, (q, value) in enumerate(zip(names, expanded)):
        if index not in by_index:
            member_values.append([float(value)] * len(q))
            continue
        mod = by_index[index]
        member_values.append([float(v) for v in value])
        modifiers.append({'name': mod['name'], 'modifier': mod.get('modifier'),
                          'targets': list(mod['targets']), 'theta': float(values[index]),
                          'baselines': [float(b) for b in mod['baselines']],
                          'values': member_values[-1]})
    return member_values, modifiers


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    atomic_files.replace(tmp, path)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def read_step_result(path):
    '''The step_result.json at ``path``, with every path it records into its step directory
    moved onto where that directory is now (:func:`rebase_step_paths`), so a run directory
    that was moved, unzipped or cloned reads its own outputs. One whose records name their
    module ``vessel`` is refused, naming the upgrade that renames it.'''
    from libcuflynx.upgrade import hint, is_older_step_result
    result = _read_json(path)
    if is_older_step_result(result):
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
        raise WorkflowError(f'{path} names the module of each value "vessel" (now "module"). '
                            + hint('workflow', run_dir))
    return rebase_step_paths(result, os.path.dirname(os.path.abspath(path)))


def rebase_step_paths(result, step_dir):
    '''``result`` with each path under the step directory it was written in moved onto
    ``step_dir``. That directory is ``result['step_dir']``; a result written without it uses
    the first recorded path that has a directory named the step's id. Paths outside it (the
    step's inputs) are kept.'''
    return _move_paths(result, _step_written_in(result), step_dir)


def _step_written_in(result):
    '''The step directory a step_result was written in: its ``step_dir``, or for one written
    without it, the first recorded path that has a directory named the step's id.'''
    if result.get('step_dir') is not None:
        return result['step_dir']
    step = str(result.get('step') or '')
    for value in _strings(result):
        parts = value.replace('\\', '/').split('/')
        if step and os.path.isabs(value) and step in parts:
            return '/'.join(parts[:parts.index(step) + 1])
    return None


def read_workflow_result(path):
    '''The workflow_result.json at ``path``, with every path it records under the run
    directory it was written in (``output_dir``) moved onto where that directory is now, as
    :func:`read_step_result` does for a step.'''
    result = _read_json(path)
    return _move_paths(result, result.get('output_dir'), os.path.dirname(os.path.abspath(path)))


def _move_paths(result, written_in, now_dir, only_existing=False):
    '''``result`` with each string that is ``written_in`` or a path under it moved onto
    ``now_dir``; unchanged when ``written_in`` is empty or already ``now_dir``. With
    ``only_existing``, a path is moved only when its new place exists.'''
    if not written_in or os.path.normpath(written_in) == os.path.normpath(now_dir):
        return result
    written_in = written_in.replace('\\', '/').rstrip('/')

    def move(value):
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, str) and value.replace('\\', '/').startswith(written_in + '/'):
            rest = value.replace('\\', '/')[len(written_in) + 1:]
            moved = os.path.join(now_dir, *rest.split('/'))
            return value if only_existing and not os.path.exists(moved) else moved
        if isinstance(value, str) and value == written_in:
            return now_dir
        return value

    return move(result)


def _study_move(recorded_dir, now_dir):
    '''``(was, now)``: the folder that held a run directory when it was written in
    ``recorded_dir``, and where that folder is now, found by leaving off the trailing path
    components ``recorded_dir`` and ``now_dir`` share. A study moved or copied whole keeps its
    inputs at the same place under it. ``(None, None)`` when the run has not moved.'''
    was = (recorded_dir or '').replace('\\', '/').rstrip('/').split('/')
    now = os.path.abspath(now_dir)
    if not recorded_dir or os.path.normpath(recorded_dir) == os.path.normpath(now):
        return None, None
    while len(was) > 1 and was[-1] and was[-1] == os.path.basename(now) and \
            os.path.dirname(now) != now:
        was.pop()
        now = os.path.dirname(now)
    return '/'.join(was), now


def _strings(value):
    '''Every string in a JSON value, depth first.'''
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def given_values(result):
    '''The records of what a step's result passes on: what it calibrated, combined or set by
    hand.'''
    return result['calibrated'] + result.get('set', [])


def passed_values(result, own_only=False):
    '''The records of what a step's result gives a later step: the values its derivations gave at
    its fit (origin ``derived``), :func:`given_values` and, unless ``own_only``, those it was
    itself given as fixed.'''
    return ([dict(r, origin=DERIVED_ORIGIN) for r in result.get('derived', [])]
            + given_values(result) + ([] if own_only else result['fixed']))


def is_derived(record):
    '''Whether the record or row holds a value a derivation gave.'''
    return record.get('origin') == DERIVED_ORIGIN


def yields_to(new, old):
    '''Whether ``new`` leaves ``old`` (a row of the same parameter, or None) in place: a derived
    value never replaces one a step calibrated or set.'''
    return old is not None and is_derived(new) and not is_derived(old)


def in_effect(rows, generated, model_rows):
    '''``rows`` (``{model name: row}``) without the derived ones that the model ``generated``
    (``model_rows``: its parameters, by name) has no parameter for or derives again itself.'''
    from libcuflynx.derivations.runtime import PythonDerivations, python_derivation_files
    if not any(is_derived(row) for row in rows.values()):
        return rows
    files = python_derivation_files(generated['model_path'])
    own = PythonDerivations(files[0]).outputs if files else ()
    return {name: row for name, row in rows.items() if not is_derived(row)
            or (name in model_rows and name not in own
                and float(model_rows[name]['value']) == row['value'])}


def _from_step_hint(step_id):
    '''How to run from a step, for a Python caller and for the command line.'''
    return f'wf.run(from_step={step_id!r}) in Python, --from-step {step_id} on the command line'


def target_values(step, result):
    '''The records of what a step's result gives the target: none for a point step, whose values
    are only for ``start_from``, ``result_from`` or ``fixed_from``.'''
    return [] if step.point else given_values(result)


def _fill_missing_leaves(doc, other):
    '''Add to the parameters document ``doc`` each leaf of ``other`` it lacks.'''
    from libcuflynx.utilities.parameters_file import is_leaf
    for key, value in other.items():
        if key not in doc:
            doc[key] = value
        elif isinstance(value, dict) and not is_leaf(value) \
                and isinstance(doc[key], dict) and not is_leaf(doc[key]):
            _fill_missing_leaves(doc[key], value)


def _fill_from_model(doc, derivations, model_path, resolved):
    '''Give each parameter input of ``derivations`` that ``doc`` (a parameters document) lacks
    its value in the CellML model at ``model_path``, where the model holds it as a constant or a
    computed constant (``cellml_method.model_values``). A module's parameter is looked for only
    in ``parameters`` and its own component, so a global of the same name is never taken.'''
    from libcuflynx.derivations.cellml_method import model_values
    from libcuflynx.derivations.core import parameter_path
    from libcuflynx.utilities.parameters_file import get_leaf, set_leaf
    missing = {name for d in derivations for kind, name in d.inputs.values()
               if kind == 'parameter' and get_leaf(doc, list(parameter_path(doc, name))) is None}
    wanted = {}
    for name in sorted(missing):
        vessel, _, param = name.rpartition('/')
        model_name = resolved.in_model(CalibratedParameter(vessel=vessel or 'global',
                                                           param=param)).model_name
        wanted[name] = [('parameters', model_name)] + (
                [(vessel, param)] if vessel not in ('', 'global')
                else [('parameters_global', param), ('global', param)])
    for name, (value, units) in (model_values(model_path, wanted) if wanted else {}).items():
        set_leaf(doc, list(parameter_path(doc, name)), {'value': value, 'units': units})


def _value_row(resolved, qname, value):
    '''The row of a step's result giving parameter ``qname`` (``vessel/param``) ``value``: the
    parameter as the step's model names it (a CellML's constant) and as the target does.'''
    vessel, _, param = str(qname).partition('/')
    parameter = resolved.in_model(CalibratedParameter(vessel=vessel, param=param))
    return {'module': parameter.vessel, 'param': parameter.param,
            'model_name': parameter.model_name,
            'target_model_name': resolved.target_model_name(parameter),
            'target_host_name': naming.host_row_name(resolved.to_target(parameter.vessel),
                                                     parameter.param),
            'target_parameterisation_name': resolved.target_parameterisation_name(parameter),
            'value': float(value)}


def _how_set(record):
    '''The ``origin`` and ``reason`` of a value set by hand; empty for a calibrated one.'''
    return {key: record[key] for key in ('origin', 'reason') if record.get(key)}


class _Run:
    '''One run of a resolved workflow.'''

    def __init__(self, resolved, output_dir, comm, progress):
        self.resolved = resolved
        self.workflow = resolved.workflow
        self.output_dir = os.path.abspath(output_dir)
        self.comm = comm
        self.rank = comm.Get_rank()
        self.progress = progress
        self._library_digest = None
        #: rank 0: ``{step id: {model name: row}}`` of the values a step's own parameters start
        #: at (start_from), set by _prepare
        self.start_points = {}
        #: per step, the thetas its modifier entries start at or are analysed at
        self.point_thetas = {}
        #: per step on an emulator_dir, {model name: value} of the point it analyses
        self.emulator_points = {}
        #: 'error' or 'warn': what the merge does when unrelated steps give the target one
        #: parameter (resolve.check_merged_once)
        self.target_overlap = 'warn'
        #: rank 0: {step id: what its protocol factors multiplied}, for its step_result
        self._factors = {}

    # -- helpers -------------------------------------------------------------------------

    def emit(self, event, **fields):
        if self.progress is not None and self.rank == 0:
            self.progress(dict(event=event, workflow=self.workflow.name, **fields))

    def on_root(self, fn):
        '''``fn()`` on rank 0, its result (or the exception it raised) on every rank.'''
        return run_on_root(self.comm, fn)

    def step_dir(self, step_id):
        '''A step's directory; a shared fit's part ``"<step>/<part>"`` is ``<step>/parts/<part>``.'''
        step, _, part = step_id.partition(PART_SEP)
        return os.path.join(self.output_dir, step, *(('parts', part) if part else ()))

    def fresh_step_dir(self, step_id, *sub):
        '''Make the directory of step ``step_id`` empty, deleting this output directory's
        earlier one, and return it; with ``sub``, make that folder below it too. Stops with
        nothing changed when something no run made is in the way (:mod:`run_folders`).'''
        top = os.path.join(self.output_dir, step_id.partition(PART_SEP)[0])
        path = self.step_dir(step_id)
        for folder, old_sign in ((top, run_folders.step_made_by_old_run),
                                 (path, lambda _: True)):
            # below a folder a run made, only a link or a file is in the way
            reason = run_folders.why_not_cleared(folder, old_sign)
            if reason:
                raise WorkflowError(run_folders.refusal(folder, f'step "{step_id}"', reason))
        if path != top and not os.path.isdir(top):
            os.makedirs(top)
            run_folders.mark(top)
        run_folders.fresh(path, lambda _: True)
        if sub:
            os.makedirs(os.path.join(path, *sub))
        return path

    def obs_data_read(self, step):
        '''The obs_data a step reads: its own, or the copy written into its directory.'''
        resolved = self.resolved.steps[step.id]
        if resolved.reads_step_inputs:
            return step_input_paths(self.step_dir(step.id), step)[0]
        return resolved.obs_data_path

    def step_result(self, step_id):
        path = os.path.join(self.step_dir(step_id), STEP_RESULT)
        if not os.path.isfile(path):
            return None
        return read_step_result(path)

    def library_input(self):
        '''The ``module_library`` entry of a step's inputs, read once a run: the libraries the
        workflow names, else the pinned physiome-modules release its modules come from. A
        workflow of CellML or external files reads no library, so needs no download.'''
        dirs = self.workflow.module_library_dirs
        if not dirs:
            if not reads_module_library(self.workflow):
                return {}
            from libcuflynx.utilities.library_download import pinned_library_dir
            # beside external modules, as in ModuleSources, an unreachable release is a warning
            pinned = pinned_library_dir(
                optional=bool(self.workflow.settings.get('external_modules_dir')))
            if pinned is None:
                return {}
            dirs = [pinned]
        if self._library_digest is None:
            self._library_digest = module_library_digest(dirs)
        return {LIBRARY_INPUT: {'path': os.pathsep.join(dirs), 'sha256': self._library_digest}}

    def inputs(self, step_id):
        rs = self.resolved.steps[step_id]
        if rs.model is None:
            return self._model_free_inputs(rs.step)
        settings = {'path': self.workflow.path,
                    'sha256': step_settings_digest(self.workflow, rs.step)}
        files = {'obs_data': rs.obs_data_path,
                 'params_for_id': self.params_for_id_of(rs.step)}
        if not files['obs_data']:
            del files['obs_data']         # a sweep without one
        if not files['params_for_id'] or not os.path.isfile(files['params_for_id']):
            del files['params_for_id']    # a sweep's, or a reduction's not yet written
        if rs.model.parameters_path and os.path.isfile(rs.model.parameters_path):
            files['parameters'] = rs.model.parameters_path
        if rs.model.kind == 'external':
            files['external_model'] = rs.model.model.path
        if rs.model.kind == 'array':
            files['module_array'] = rs.model.model.module_array
        if rs.selection is not None:
            # a selection starts from the target's values
            files['target_parameters'] = self.workflow.target.parameters
            files['target_module_array'] = self.workflow.target.module_array
        # the user function files the step runs with (a result recorded without them is not
        # stale for that: changed_inputs compares only the keys a result has)
        merged = self.workflow.step_settings(rs.step)
        for key, setting in FUNCS_INPUTS.items():
            if merged.get(setting) and os.path.isfile(merged[setting]):
                files[key] = merged[setting]
        inputs = {key: {'path': path, 'sha256': input_digest(key, path)}
                  for key, path in files.items()}
        if rs.model.kind == 'cellml':
            inputs[CELLML_INPUT] = {'path': rs.model.model.path,
                                    'sha256': input_digest(CELLML_INPUT, rs.model.model.path)}
        if rs.step.emulator_dir and os.path.isdir(rs.step.emulator_dir):
            inputs[EMULATOR_INPUT] = {'path': rs.step.emulator_dir,
                                      'sha256': input_digest(EMULATOR_INPUT,
                                                             rs.step.emulator_dir)}
        modules = self.resolved.library_files(rs.model)
        if modules:
            inputs[MODULES_INPUT] = {'path': os.pathsep.join(self.workflow.module_library_dirs),
                                     'files': modules, 'sha256': files_digest(modules)}
        return {**inputs, SETTINGS_INPUT: settings, **self.library_input()}

    def _model_free_inputs(self, step):
        '''The inputs of a reduction (its options; the rest are its sensitivity step's, or
        the params_for_id a choice made by hand keeps entries of), a combine or shared fit step (its
        inputs and options), a set step (its entries, and the target's values when it scales them) or
        a figure step (its declaration, its script and the files it lists); a shared fit step's
        also each part's, as a calibration step's, under ``<part>/``.'''
        inputs = {SETTINGS_INPUT: {'path': self.workflow.path,
                                   'sha256': step_settings_digest(self.workflow, step)}}
        if step.chosen_by_hand and os.path.isfile(step.params_for_id):
            inputs['params_for_id'] = {'path': step.params_for_id,
                                       'sha256': sha256(step.params_for_id)}
        if step.kind == 'figure':
            inputs.update({key: {'path': path, 'sha256': sha256(path)}
                           for key, path in figures.input_files(step).items()})
        for part in step.parts:
            # a shared fit's part: its inputs as a calibration step's, under "<part>/"
            inputs.update({f'{part.part_id}{PART_SEP}{key}': value
                           for key, value in self.inputs(part.id).items()})
        if any(entry.get('of') == INHERITED_BASE for entry in step.set_values):
            # an external target's values are its model file's defaults, a CellML target's its
            # file's with its parameters file's over them
            target = self.resolved.target
            path = target.model.path if target.kind in ('external', 'cellml') else \
                target.parameters_path
            if target.kind == 'cellml' and target.parameters_path:
                inputs['target_parameters_file'] = {'path': target.parameters_path,
                                                    'sha256': parameters_digest(
                                                        target.parameters_path)}
            if os.path.isfile(path):
                inputs['target_parameters'] = {'path': path,
                                               'sha256': input_digest('target_parameters', path)}
            inputs.update(self.library_input())
        return inputs

    def changed_inputs(self, step_id, result):
        '''The keys of the inputs in ``result`` that differ from the step's inputs now, after
        ``MODEL_INPUT`` when the step (or a shared fit's part) runs another model, or sits
        elsewhere in the target.'''
        current = self.inputs(step_id)
        now = self.model_record(self.workflow.step(step_id))
        moved = any(
            key in was and (model_identity(was[key]) != model_identity(value) if key == 'model'
                            else was[key] != value)
            for was, record in [(result, now)] + [
                (result.get('part_models', {}).get(part, {}), record)
                for part, record in now.get('part_models', {}).items()]
            for key, value in record.items() if key != 'part_models')
        return [MODEL_INPUT] * moved + [
            key for key, info in result.get('inputs', {}).items()
            if key in current and current[key]['sha256'] != info.get('sha256')]

    def model_record(self, step):
        '''What a result records of the model its step ran: ``model``, ``place`` (where it sits
        in the target) and, for a shared fit, ``part_models``, the same of each part.'''
        record = {'model': step.model.as_dict() if step.model is not None else None,
                  'place': self.resolved.steps[step.id].place if step.model else ''}
        if step.parts:
            record['part_models'] = {part.part_id: self.model_record(part)
                                     for part in step.parts}
        return record

    def require_current(self, step_id, needed_by):
        '''The result of ``step_id``, which ``needed_by`` takes something from. A WorkflowError
        when it has not run, when its inputs changed since it ran, or when any of that holds
        for a step it took something from, or such a step ran again after it. A change in the
        module library is a warning: a library holds far more than the model uses.'''
        result = self.step_result(step_id)
        if result is None or result.get('status') != 'done':
            raise WorkflowError(
                f'step "{needed_by}" needs the result of "{step_id}", which has not been run '
                f'into {self.output_dir}. Run the workflow from "{step_id}": '
                f'{_from_step_hint(step_id)}, or run every step.')
        current = self.inputs(step_id)
        for key in self.changed_inputs(step_id, result):
            if key == LIBRARY_INPUT:
                warnings.warn(f'the module library has changed since "{step_id}" ran; its result '
                              f'may no longer match it.', UserWarning, stacklevel=2)
                continue
            changed = {SETTINGS_INPUT: 'its settings', MODEL_INPUT: 'its model',
                       MODULES_INPUT: 'a library module its model uses'}.get(key) or \
                current[key]['path']
            raise WorkflowError(
                f'step "{needed_by}" needs the result of "{step_id}", but {changed} has changed '
                f'since "{step_id}" ran. Run the workflow from "{step_id}": '
                f'{_from_step_hint(step_id)}.')
        for source in self.workflow.step(step_id).depends_on:
            upstream = self.require_current(source, needed_by)
            if (upstream.get('finished') or '') > (result.get('started') or ''):
                raise WorkflowError(
                    f'step "{needed_by}" needs the result of "{step_id}", but "{source}", which '
                    f'it took something from, ran again after it. Run the workflow from '
                    f'"{step_id}": {_from_step_hint(step_id)}.')
        return self._with_current_params_for_id(result, step_id)

    def _with_current_params_for_id(self, result, step_id):
        '''``result`` with each ``params_for_id_used`` outside the step's directory (the step's
        input file, or the one its reduction wrote) read from where the workflow has that file
        now, so it is found after the study was moved. Its content is the one the step ran
        with: ``changed_inputs`` compared it.'''
        step = self.workflow.step(step_id)
        records = [(step, result)]
        if step.kind == 'shared_fit':
            records = [(part, result['parts'][part.part_id]) for part in step.parts]
        inside = os.path.join(self.step_dir(step_id), '')
        for owner, record in records:
            used = record.get('params_for_id_used')
            if used and not used.startswith(inside):
                record['params_for_id_used'] = self.params_for_id_of(owner)
        return result

    # -- what a step gets from earlier steps ---------------------------------------------

    def fixed_values(self, step, sources, own_only=False, subsets=None):
        '''``{model name in this step: row}`` from every step in ``sources``: its calibrated
        values, those it set by hand, those its derivations gave at its fit and, unless
        ``own_only``, the values it was itself given as fixed. A source in ``subsets``
        (``{step id: its model names}``) gives only those of its calibrated and set values. A
        value given by two steps is the later one's (:meth:`later_value`).'''
        subsets = subsets or {}
        values = {}
        for source in sources:
            result = self.require_current(source, step.id)
            vessel_of = self.resolved.map_between(source, step.id)
            left_out = []
            records = passed_values(result, own_only)
            if source in subsets:
                records = [r for r in given_values(result)
                           if r['model_name'] in subsets[source]]
            for record in records:
                vessel = vessel_of(record['module'])
                if vessel is None:
                    if not is_derived(record):
                        left_out.append(record['model_name'])
                    continue
                name = naming.model_name(vessel, record['param'])
                origin = record.get('from_step', source)
                row = {'module': vessel,
                       'param': record['param'], 'model_name': name,
                       'host_name': naming.host_row_name(vessel, record['param']),
                       'value': record['value'], 'units': record.get('units', ''),
                       'from_step': origin, **_how_set(record)}
                values[name] = self.later_value(step, values.get(name), row)
            if left_out:
                model = step.model.label() if step.model else self.workflow.target.label()
                warnings.warn(f'step "{step.id}": {len(left_out)} value(s) of "{source}" are '
                              f'not fixed, because {model} has no such vessel: '
                              f'{sorted(left_out)}.', UserWarning, stacklevel=2)
        return values

    def later_value(self, step, old, new):
        '''Which of two rows giving ``step`` one parameter is used (``old`` may be None): a
        calibrated or set value over a derived one; that
        of the step that takes from the other's step, directly or through other steps; else,
        when one is a set step's or both are derived, that of the later step in run order. Two
        different values from other unrelated steps are a WorkflowError (resolve.given_twice).'''
        if yields_to(new, old):
            return old
        if old is not None and yields_to(old, new):
            return new
        if old is None or old['from_step'] == new['from_step']:
            return new
        first, second = old['from_step'], new['from_step']
        if not hasattr(self, '_ancestors'):
            self._ancestors = self.workflow.ancestors()
            self._run_order = [s.id for s in self.workflow.topological_order()]
        if first in self._ancestors[second]:
            return new
        if second in self._ancestors[first]:
            return old
        if not is_derived(new) and \
                'set' not in (self.workflow.step(first).kind, self.workflow.step(second).kind) and \
                not np.isclose(old['value'], new['value'], rtol=1e-12, atol=0.0):
            raise WorkflowError(
                f'step "{step.id}" is given two different values for "{new["model_name"]}": '
                f'{old["value"]} (from "{first}") and {new["value"]} (from "{second}"), and '
                f'neither step takes from the other. Add a combine step that gives one value '
                f'from them ("kind": "combine", "combine_from": {json.dumps([first, second])}) '
                f'and take from that.')
        return new if self._run_order.index(second) > self._run_order.index(first) else old

    def priors(self, step):
        '''``[(PriorSource, StoredDistribution named in this step)]``.'''
        out = []
        for prior in step.priors_from:
            self.require_current(prior.step, step.id)
            distribution = StoredDistribution.load(
                os.path.join(self.step_dir(prior.step), DISTRIBUTION_DIR))
            if prior.parameters is not None:
                distribution = distribution.subset(list(prior.parameters))
            try:
                distribution = distribution.mapped_with(
                    self.resolved.map_between(prior.step, step.id), step.model.label())
            except ValueError as exc:
                raise WorkflowError(f'step "{step.id}" takes priors from "{prior.step}": '
                                    f'{exc}') from exc
            out.append((prior, distribution))
        return out

    # -- one step --------------------------------------------------------------------------

    def run_step(self, step, index, total):
        started, t0 = _now(), time.time()
        self.emit('step_started', step=step.id, index=index, total=total, kind=step.kind,
                  model=step.model.as_dict() if step.model is not None else None)
        run = {'calibration': self._run_calibration, 'sensitivity': self._run_sensitivity,
               'reduction': self._run_reduction, 'emulation': self._run_emulation,
               'identifiability': self._run_identifiability, 'set': self._run_set,
               'combine': self._run_combine, 'shared_fit': self._run_shared_fit,
               'sweep': self._run_sweep, 'uq': self._run_uq, 'simulate': self._run_sweep,
               'figure': self._run_figure}[step.kind]
        record = run(step, self.workflow.step_settings(step))

        def finish():
            result = dict({'step': step.id, 'step_dir': self.step_dir(step.id),
                           'kind': step.kind, 'status': 'done',
                           **self.model_record(step), 'started': started, 'finished': _now(),
                           'duration_s': round(time.time() - t0, 3),
                           'libcuflynx_version': _libcuflynx_version(),
                           'calibrated': [], 'fixed': [], 'inputs': self.inputs(step.id)},
                          **record)
            factors = self._factors.pop(step.id, None)
            if factors:
                result['protocol_factors'] = factors
            _write_json(os.path.join(self.step_dir(step.id), STEP_RESULT), result)
            return result

        result = self.on_root(finish)
        self.emit('step_finished', step=step.id, index=index, total=total, kind=step.kind,
                  best_cost=result.get('best_cost'), duration_s=result['duration_s'])
        return result

    def params_for_id_of(self, step):
        '''The params_for_id a step runs with: its own, or the one its reduction wrote. A sweep
        has none.'''
        if step.params_for_id_from:
            return reduced_params_for_id_path(self.output_dir, step.params_for_id_from)
        return step.params_for_id

    def own_parameters(self, step, params_for_id):
        '''The model names, in the step's model, of what ``params_for_id`` (the step's)
        calibrates or analyses.'''
        resolved = self.resolved.steps[step.id]
        own = read_calibrated_parameters(params_for_id, step.id) if params_for_id else []
        own = [resolved.in_model(p) for p in own]
        if resolved.renames_inputs:
            own = [CalibratedParameter(resolved.vessel_map.from_target(p.vessel) or p.vessel,
                                       p.param) for p in own]
        return {p.model_name for p in own}

    def own_modifiers(self, step, params_for_id):
        '''``{entry name: the model names, in the step's model, of what it modifies}`` of the
        modifier entries of ``params_for_id`` (the step's).'''
        if not params_for_id:
            return {}
        from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
        resolved = self.resolved.steps[step.id]
        info = ObsAndParamDataParser(
            modifier_funcs_external_path=self.workflow.step_settings(step).get(
                'modifier_funcs_external_path')).get_param_id_info(params_for_id)
        modifiers = {}
        for mod in info.get('modifiers') or []:
            names = set()
            for qname in mod['targets']:
                vessel, _, param = str(qname).partition('/')
                if resolved.renames_inputs:
                    vessel = resolved.vessel_map.from_target(vessel) or vessel
                names.add(resolved.in_model(
                    CalibratedParameter(vessel=vessel, param=param)).model_name)
            modifiers[mod['name']] = names
        return modifiers

    def thetas_of(self, step, source, modifiers):
        '''``{entry name: theta}`` that ``source``'s result gives the modifier entries
        ``modifiers`` of ``step``: a set step's theta entries, or the thetas a calibration
        found. A set step's theta for an entry the step does not have is an error.'''
        result = self.require_current(source, step.id)
        declared = {entry['entry']: entry['theta'] for entry in result.get('thetas') or []}
        unknown = sorted(set(declared) - set(modifiers))
        if unknown:
            raise WorkflowError(f'step "{step.id}" is given the theta of {unknown} by '
                                f'"{source}", and its params_for_id has no modifier entry of '
                                f'that name (it has {sorted(modifiers)}).')
        found = {mod['name']: mod['theta'] for mod in result.get('modifiers') or []}
        found.update(declared)
        return {name: float(theta) for name, theta in found.items() if name in modifiers}

    def _prepare(self, step, settings):
        '''Rank 0: a clean step directory and the step's model, generated with the values it is
        given (``fixed_from``, and ``result_from`` including the parameters it analyses), or
        copied from its ``emulator_from`` step. Returns ``(generated, params_for_id, units,
        fixed, priors)``; ``fixed`` leaves out the parameters the step analyses.'''
        resolved = self.resolved.steps[step.id]
        step_dir = self.step_dir(step.id)
        params_for_id = self.params_for_id_of(step)
        if step.params_for_id_from:
            self.require_current(step.params_for_id_from, step.id)
        own = self.own_parameters(step, params_for_id)
        if step.on_target:
            # the values merge() gives the target: each source's own values, in run order, a
            # later step winning
            fixed = {}
            for source in self.workflow.topological_order():
                if source.id in step.fixed_from:
                    given = self.fixed_values(step, [source.id], own_only=True)
                    fixed.update({n: row for n, row in given.items()
                                  if not yields_to(row, fixed.get(n))})
        else:
            # a parameter the step calibrates itself is not fixed: the later calibration wins
            fixed = {n: row for n, row in
                     self.fixed_values(step, step.fixed_from,
                                       subsets=step.fixed_parameters).items() if n not in own}
        point = {}
        if step.result_from:
            # result_from's values of the step's own parameters are the point it analyses (its
            # result records them as ``at`` or ``nominal``); the rest are fixed
            for name, row in self.fixed_values(step, [step.result_from]).items():
                if name in own:
                    point[name] = row
                else:
                    fixed[name] = self.later_value(step, fixed.get(name), row)
        start = {}
        if step.start_from:
            # its own parameters start at the values of start_from; they are not fixed
            start = {n: row for n, row in self.fixed_values(step, [step.start_from],
                                                             own_only=True).items()
                     if n in own and not is_derived(row)}
        # A modifier entry's point is its theta, about the values its parameters have in the
        # step's model: where the source gives that theta, the parameters keep those values.
        thetas = {}
        modifiers = self.own_modifiers(step, params_for_id)
        for source, values in ((step.result_from, point), (step.start_from, start)):
            if not source:
                continue
            for name, theta in self.thetas_of(step, source, modifiers).items():
                thetas[name] = theta
                for model_name in modifiers[name]:
                    values.pop(model_name, None)
        self.point_thetas[step.id] = thetas
        if step.start_from:
            if not start and not thetas:
                raise WorkflowError(f'step "{step.id}" starts from "{step.start_from}", which '
                                    f'has no value of any parameter it calibrates.')
        self.start_points[step.id] = start
        priors = self.priors(step)
        prior_names = {n for _, dist in priors for par in dist.parameters
                       for n in par.model_names()}
        clash = sorted(set(fixed) & prior_names)
        if clash:
            raise WorkflowError(f'step "{step.id}" is given priors for {clash}, which it is '
                                f'also given as fixed values.')
        self.fresh_step_dir(step.id)
        obs_data = resolved.obs_data_path
        if resolved.renames_inputs:
            obs_data, params_for_id = write_step_inputs(
                step_dir, step, params_for_id, resolved.vessel_map, self.resolved.target.vessels)
        if step.emulator_from:
            source = self.require_current(step.emulator_from, step.id)
            source_dir = self.step_dir(step.emulator_from)
            shutil.copytree(os.path.join(source_dir, 'model'), os.path.join(step_dir, 'model'))
            generated = {k: (v.replace(source_dir, step_dir, 1) if isinstance(v, str) else v)
                         for k, v in source['generated'].items()}
        else:
            overrides = [{'variable_name': row['host_name'], 'units': row['units'],
                          'value': repr(float(row['value'])),
                          'data_reference': f'fixed by calibration workflow '
                                            f'{self.workflow.name}, step {row["from_step"]}',
                          **_how_set(row)}
                         for name, row in sorted(fixed.items())]
            overrides += [{'variable_name': row['host_name'], 'units': row['units'],
                           'value': repr(float(row['value'])),
                           'data_reference': f'the point analysed: calibration workflow '
                                             f'{self.workflow.name}, step {row["from_step"]}',
                           **_how_set(row)}
                          # An emulator answers for the model it was trained on: the point of a
                          # step on one is only where it is evaluated, and stays out of the model.
                          for name, row in sorted(point.items()) if not step.emulator_dir]
            overrides += [{'variable_name': row['host_name'], 'units': row['units'],
                           'value': repr(float(row['value'])),
                           'data_reference': f'start of the fit: calibration workflow '
                                             f'{self.workflow.name}, step {row["from_step"]}'}
                          for name, row in sorted(start.items())]
            generated = generate_step_model(
                resolved, os.path.join(step_dir, 'model'), step.file_name,
                under(resolved.base_rows, overrides), obs_data, self.resolved.library_inputs,
                settings)
        model_rows = {r['variable_name']: r
                      for r in read_parameter_rows(generated['parameters_path'])}
        fixed, point = in_effect(fixed, generated, model_rows), in_effect(point, generated, model_rows)
        self.emulator_points[step.id] = ({name: float(row['value'])
                                          for name, row in point.items()}
                                         if step.emulator_dir else {})
        for name, row in {**fixed, **point}.items():
            if name not in model_rows:
                raise WorkflowError(
                    f'step "{step.id}": the value fixed from "{row["from_step"]}" for '
                    f'"{name}" has no parameter of that name in the step model '
                    f'({generated["parameters_path"]}).')
        if has_factors(obs_data):
            # against the values the step's model was generated with
            refused = {n: 'calibrates' for n in own}
            if step.kind == 'sweep':
                refused.update({p.model_name: 'sweeps' for p in resolved.parameters})
            resolved_obs = self.obs_data_read(step)
            os.makedirs(os.path.dirname(resolved_obs), exist_ok=True)
            self._factors[step.id] = resolve_factors(
                obs_data, resolved_obs, model_rows, fixed, refused, f'step "{step.id}"')
        if priors:
            source_path = params_for_id
            params_for_id = os.path.join(step_dir, f'{step.file_name}_params_for_id.json')
            _write_params_for_id_with_priors(
                source_path, params_for_id, priors, step.id,
                lambda target: resolved.in_model(
                    CalibratedParameter(*output_model_name(target).split('/', 1))).model_name)
        if thetas:
            source_path = params_for_id
            params_for_id = os.path.join(step_dir, f'{step.file_name}_params_for_id.json')
            _write_params_for_id_with_thetas(source_path, params_for_id, thetas, step.id)
        units = {k: v.get('units', '') for k, v in model_rows.items()}
        return generated, params_for_id, units, fixed, priors

    def _inp(self, step, settings, generated, params_for_id):
        '''The user_inputs of one step's run. A step on an emulator runs the emulation step's
        model (its files carry that step's prefix) with its emulator.'''
        step_dir = self.step_dir(step.id)
        prefix = step.emulator_from or step.file_name
        resolved = self.resolved.steps[step.id]
        obs_data = self.obs_data_read(step)
        inp = copy.deepcopy(STEP_DEFAULTS)
        inp.update(copy.deepcopy(settings))
        inp.update({
            'file_prefix': prefix,
            'study_name': step.file_name,
            'resources_dir': generated['resources_dir'],
            'generated_models_dir': generated['generated_models_dir'],
            'input_param_file': f'{prefix}_parameters.json',
            'param_id_obs_path': obs_data,
            'params_for_id_file': params_for_id,
            'param_id_output_dir': os.path.join(step_dir, 'param_id'),
            # the step's manifest copies its inputs into the workflow's working dir
            'cuflynx_working_dir': self.output_dir,
            'do_uq': step.store_distribution,
        })
        inp.update({k: v for k, v in self.resolved.library_inputs.items()})
        if resolved.model.kind == 'external':
            inp.update(external_inputs(settings, generated))
        if step.emulator_from:
            emulation = self.workflow.step(step.emulator_from)
            inp['use_emulator'] = True
            inp['emulator_settings'] = dict(
                self.workflow.step_settings(emulation).get('emulator_settings') or {},
                emulator_dir=emulator_dir(self.output_dir, emulation.id))
        if step.emulator_dir:
            inp['use_emulator'] = True
            inp['emulator_settings'] = dict(settings.get('emulator_settings') or {},
                                            emulator_dir=step.emulator_dir)
        return inp

    def _run_stage(self, step, what, fn, *args):
        try:
            return fn(*args)
        except CAInputError as exc:
            raise WorkflowStepError(step.id, f'the {what} configuration was refused: '
                                             f'{exc}') from exc
        except SystemExit as exc:
            # a run script's serial comm.Abort() (mpi_utils), after printing why
            raise WorkflowStepError(step.id, f'the {what} configuration was refused (exit '
                                             f'{exc.code}); the messages above say why.')

    def _run_calibration(self, step, settings):
        from libcuflynx.scripts.param_id_run_script import run_param_id

        resolved = self.resolved.steps[step.id]
        generated, params_for_id, units, fixed, priors = self.on_root(
            lambda: self._prepare(step, settings))
        # A reduction's parameters on the emulator of all of them: the run is on the
        # emulator's params_for_id, calibrating the step's entries and holding the others.
        run_params_for_id, kept = params_for_id, None
        if self.workflow.holds_entries(step):
            run_params_for_id, kept = self.on_root(
                lambda: self._emulator_entries(step, params_for_id))
        inp = self._inp(step, settings, generated, run_params_for_id)
        if kept is not None:
            inp['calibrated_entries'] = kept
        if priors:
            inp['joint_priors'] = [([n for n in dist.names],
                                    dist.as_prior(prior.kind, prior.inflate))
                                   for prior, dist in priors]
        outcome = self._run_stage(step, 'param_id', run_param_id, inp)
        outputs = self.on_root(lambda: self._calibration_outputs(step, outcome, generated))

        def finish():
            case_dir = outcome['output_dir']
            from libcuflynx.parsers.PrimitiveParsers import (ObsAndParamDataParser,
                                                             param_entry_labels)
            info = ObsAndParamDataParser().get_param_id_info(run_params_for_id)
            labels = param_entry_labels(info)
            best = np.atleast_1d(np.load(os.path.join(case_dir, 'best_param_vals.npy')))
            best_cost = float(np.load(os.path.join(case_dir, 'best_cost.npy')))
            distribution_dir = None
            if step.store_distribution:
                distribution_dir = self._store_distribution(
                    step, outcome['uq_output_dir'], info, settings)
            values, point_estimate = best, POINT_BEST_FIT
            if priors and not uses_log_posterior(settings):
                # The optimiser minimised the cost, which knows nothing of the priors; only the
                # MCMC sampled the posterior they shape. Report that posterior's medians.
                samples = StoredDistribution.load(distribution_dir).samples
                values, point_estimate = np.median(samples, axis=0), POINT_POSTERIOR_MEDIAN
            calibrated, held = [], []
            # an entry's value is each of its parameters' value, except a modifier's, whose
            # value is theta: its parameters have its function of theta at their baselines
            member_values, modifiers = _member_values(step, outcome.get('param_id'), info,
                                                      values)
            for label, qnames, entry_values in zip(labels, info['param_names'], member_values):
                # an entry the step does not calibrate was held at this value
                rows = calibrated if kept is None or label in kept else held
                names = qnames if isinstance(qnames, (list, tuple)) else [qnames]
                for qname, value in zip(names, entry_values):
                    row = _value_row(resolved, qname, value)
                    rows.append(dict(row, units=units.get(row['model_name'], '')))
            try:
                outputs['derived'] = outputs['derived'] + self._cellml_derived(
                    step, generated, info['param_names'], member_values, outputs['derived'],
                    outputs['calibrated_model'])
            except Exception as exc:
                # the target would hold the stored values, not the fitted model's
                fit_at = ', '.join(p for p in (case_dir, outputs['calibrated_model']) if p)
                raise WorkflowStepError(
                    step.id, f'the values its CellML derivations give at the best fit could not '
                             f'be found, so the target cannot be the fitted model: {exc} The fit '
                             f'is kept in {fit_at}.') from exc
            return {
                'method': settings.get('param_id_method'), 'best_cost': best_cost,
                'point_estimate': point_estimate,
                # the calibrated entries' values, in the order of params_for_id_used
                'best_fit': [float(v) for label, v in zip(labels, best)
                             if kept is None or label in kept],
                'calibrated': calibrated,
                'modifiers': modifiers,
                # (a step on an emulator of more parameters than it calibrates) the emulator's
                # other parameters, held at their values in the emulation step's model
                **({'held': held, 'held_at': f'the model of "{step.emulator_from}"',
                    'emulator_params_for_id': run_params_for_id} if kept is not None else {}),
                'fixed': [dict(row) for _, row in sorted(fixed.items())],
                'priors': [dict(prior.as_dict(), parameters=dist.names)
                           for prior, dist in priors],
                'params_for_id_used': params_for_id,
                'settings': settings,
                # what the run used: the settings' solver_info with the parser's defaults
                'solver_info': outcome['solver_info'],
                'generated': generated,
                'model_path': generated['model_path'],
                'param_id_output_dir': case_dir,
                'distribution_dir': distribution_dir,
                **outputs,
                **self._start_record(step),
            }

        return self.on_root(finish)

    def _emulator_entries(self, step, params_for_id):
        '''Rank 0, for a step that calibrates some of its emulator's parameters: the
        params_for_id the emulator was trained on, and the labels of the entries of
        ``params_for_id`` (the step's), which must all be entries of it.'''
        from libcuflynx.parsers.PrimitiveParsers import (ObsAndParamDataParser,
                                                         param_entry_labels)
        trained_on = self.require_current(step.emulator_from, step.id)['params_for_id_used']
        parser = ObsAndParamDataParser(
            modifier_funcs_external_path=self.workflow.step_settings(step).get(
                'modifier_funcs_external_path'))
        kept = param_entry_labels(parser.get_param_id_info(params_for_id))
        known = param_entry_labels(parser.get_param_id_info(trained_on))
        unknown = [label for label in kept if label not in known]
        if unknown:
            raise WorkflowStepError(
                step.id, f'it calibrates {unknown}, which the emulator of '
                         f'"{step.emulator_from}" was not trained on (its parameters are '
                         f'{known}).')
        return trained_on, kept

    def _derived(self, step, param_id):
        '''Rank 0: the rows (as a calibrated one's) of the values the step model's python
        derivations give at the best fit, of the parameters the step does not calibrate
        (``CVS0DParamID.derived_values``).'''
        resolved = self.resolved.steps[step.id]
        return [dict(_value_row(resolved, name, value), units=units)
                for name, (value, units) in sorted(param_id.derived_values().items())]

    def _cellml_derived(self, step, generated, qnames, values, python_rows=(),
                        calibrated_model=None):
        '''Rank 0: the rows (as a calibrated one's) of the values the step model's own CellML
        derivations give at the best fit (each parameter of ``qnames`` at its ``values``, each
        Python derivation's output at its row of ``python_rows``, what the parameters file
        leaves to the modules at the generated model's value, and an input the generated
        parameters file does not hold, such as one a library derivation gives, at its value in
        ``calibrated_model``, the step's model at the best fit), of the parameters the step does
        not calibrate and the parameters file does not keep (``derivations.core.is_kept``):
        the target, generated without them, takes these.'''
        from libcuflynx.derivations.core import (derivations_file_for, evaluate_derivations,
                                                 is_kept, load_derivations, parameter_path,
                                                 read_parameters)
        from libcuflynx.utilities.parameters_file import get_leaf, set_leaf
        inp = generated['inp_data_dict']
        parameters_path = inp.get('parameters_csv_abs_path')
        if not parameters_path:
            # a model with no parameters file (a CellML file, an external Python model)
            return []
        path = derivations_file_for(parameters_path)
        derivations = [d for d in load_derivations(path) if d.method == 'cellml'] \
            if os.path.isfile(path) else []
        if not derivations:
            return []
        doc = read_parameters(parameters_path)
        _fill_missing_leaves(doc, read_parameters(generated['parameters_path']))
        for row in python_rows:
            name = row['param'] if row['module'] in ('', 'global') else \
                f"{row['module']}/{row['param']}"
            leaf = get_leaf(doc, list(parameter_path(doc, name)))
            if leaf is not None:
                leaf['value'] = row['value']
        # not rows of the target: the calibrated parameters, and each output only another
        # derivation reads (no row, no module parameter), evaluated for that derivation
        not_rows = set()
        for d in derivations:
            for name in d.outputs.values():
                if get_leaf(doc, list(parameter_path(doc, name))) is None:
                    set_leaf(doc, list(parameter_path(doc, name)), {'value': None, 'units': ''})
                    not_rows.add(parameter_path(doc, name))
        for names, entry_values in zip(qnames, values):
            names = names if isinstance(names, (list, tuple)) else [names]
            for name, value in zip(names, np.atleast_1d(entry_values)):
                where = parameter_path(doc, name)
                not_rows.add(where)
                leaf = get_leaf(doc, list(where))
                if leaf is not None:
                    leaf['value'] = float(value)
        resolved = self.resolved.steps[step.id]
        if calibrated_model:
            _fill_from_model(doc, derivations, calibrated_model, resolved)
        return [dict(_value_row(resolved, out['parameter'], out['value']),
                     units=out['units'] or '')
                for result in evaluate_derivations(derivations, doc, inp.get('param_id_obs_path'))
                for out in result.outputs.values()
                if out['path'] not in not_rows and not is_kept(get_leaf(doc, list(out['path'])))]

    def _calibration_outputs(self, step, outcome, generated):
        '''Rank 0: what a calibration step leaves after its fit, with CA's own writers -- the
        error vectors of its best fit (written by the calibration as it ends, in the run
        directory; no figure: ``WorkflowBuilder.plot_step`` draws them), the best fit against
        the obs_data's held-out prediction items (``save_prediction_data``:
        ``validation_results.json`` in the run directory, and each item's statistics under
        ``validation``), and, when its model has a CellML, that model with the best fit
        (``<step>_calibrated.cellml`` in the step directory). A failure is a warning: the fit
        stands without them.'''
        param_id = outcome.get('param_id')
        out = {'percent_error_vec': None, 'error_vec_names': None, 'calibrated_model': None,
               'validation_results': None, 'validation': [], 'derived': []}
        if param_id is None:
            return out
        try:
            out['derived'] = self._derived(step, param_id)
        except Exception as exc:
            warnings.warn(f'step "{step.id}": the values its python derivations give at the '
                          f'best fit were not taken: {exc}', UserWarning, stacklevel=2)
        case_dir = outcome['output_dir']
        for name in ERROR_VECTOR_FILES:
            path = os.path.join(case_dir, name)
            if os.path.isfile(path):
                out[name[:-len('.npy')]] = path
            else:
                warnings.warn(f'step "{step.id}": the errors of its best fit were not written '
                              f'({name}); its log says why.', UserWarning, stacklevel=2)
        try:
            from libcuflynx.param_id.validation import VALIDATION_RESULTS_FILE
            param_id.save_prediction_data()
            path = os.path.join(case_dir, VALIDATION_RESULTS_FILE)
            if os.path.isfile(path):
                with open(path, encoding='utf-8') as f:
                    items = json.load(f)['items']
                out['validation_results'] = path
                out['validation'] = [{key: item.get(key) for key in VALIDATION_SUMMARY_KEYS}
                                     for item in items]
        except (Exception, SystemExit) as exc:
            warnings.warn(f'step "{step.id}": its best fit was not validated against the '
                          f'held-out data: {exc}', UserWarning, stacklevel=2)
        cellml = generated.get('flat_model_path') or (
            generated['model_path'] if str(generated['model_path']).endswith('.cellml')
            else None)
        if cellml:
            try:
                out['calibrated_model'] = param_id.write_calibrated_model(
                    cellml_path=cellml, output_dir=self.step_dir(step.id))
            except Exception as exc:
                warnings.warn(f'step "{step.id}": its calibrated model was not written: {exc}',
                              UserWarning, stacklevel=2)
        return out

    def _start_record(self, step):
        '''The ``start_from`` record of a step's result: the step and the values its own
        parameters started at.'''
        if not step.start_from:
            return {}
        thetas = self.point_thetas.get(step.id)
        return {'start_from': {'step': step.start_from,
                               'values': [dict(row) for _, row in
                                          sorted(self.start_points.get(step.id, {}).items())],
                               # the modifier entries that start at a theta of start_from
                               **({'thetas': dict(thetas)} if thetas else {})}}

    def _run_sensitivity(self, step, settings):
        from libcuflynx.scripts.sensitivity_analysis_run_script import run_SA

        generated, params_for_id, _, fixed, _ = self.on_root(
            lambda: self._prepare(step, settings))
        out_dir = os.path.join(self.step_dir(step.id), SENSITIVITY_DIR)
        sa_options = dict(settings['sa_options'], output_dir=out_dir)
        inp = self._inp(step, settings, generated, params_for_id)
        inp['sa_options'] = sa_options
        outcome = self._run_stage(step, 'sensitivity analysis', run_SA, inp)

        def finish():
            method = sa_options.get('method', 'sobol')
            found = sorted(glob.glob(os.path.join(out_dir, SOBOL_INDICES_GLOB)))
            if method == 'sobol' and not found:
                raise WorkflowStepError(step.id, f'the Sobol analysis wrote no indices into '
                                                 f'{out_dir}.')
            nominal, signed = {}, None
            if method == 'local':
                from libcuflynx.sensitivity_analysis.sensitivityAnalysis import LOCAL_SIGNED_FILE
                # the analysis is about the model's values: result_from's, or its own
                names, values = self._model_point(step, generated, params_for_id)
                nominal = {'nominal': {'source': step.result_from or step.emulator_from or
                                       'model', 'parameters': names, 'values': values}}
                signed = os.path.join(out_dir, LOCAL_SIGNED_FILE)
                if not os.path.isfile(signed):
                    raise WorkflowStepError(step.id, f'the local analysis wrote no {signed}.')
            return {'method': method, 'sensitivity_dir': out_dir, **nominal,
                    'sobol_indices': found[0] if found else None,
                    'local_sensitivity_signed': signed,
                    'fixed': [dict(row) for _, row in sorted(fixed.items())],
                    'params_for_id_used': params_for_id, 'settings': settings,
                    'solver_info': outcome['solver_info'],
                    'generated': generated, 'model_path': generated['model_path']}

        return self.on_root(finish)

    def _run_reduction(self, step, settings):
        def reduce():
            reduction = ParamReduction.from_options(step.reduction)
            if step.chosen_by_hand:
                source = {'sensitivity_dir': None, 'params_for_id_used': step.params_for_id}
                what = f'keeping entries of {step.params_for_id}'
            else:
                source = self.require_current(step.sensitivity_from, step.id)
                what = f'reducing "{step.sensitivity_from}"'
            step_dir = self.step_dir(step.id)
            self.fresh_step_dir(step.id)
            out = reduced_params_for_id_path(self.output_dir, step.id)
            try:
                selected = reduction.reduce(source['sensitivity_dir'],
                                            source['params_for_id_used'], out)
            except ValueError as exc:
                raise WorkflowStepError(step.id, f'{what}: {exc}') from exc
            return {'sensitivity_step': step.sensitivity_from,
                    'reduction': reduction.as_dict(), 'selected': selected,
                    'kept_rows': len(selected), 'params_for_id': out,
                    'report': os.path.join(step_dir, REDUCTION_REPORT_FILE)}

        return self.on_root(reduce)

    def _run_emulation(self, step, settings):
        from libcuflynx.scripts.train_emulator_run_script import train_emulator

        generated, params_for_id, _, fixed, _ = self.on_root(
            lambda: self._prepare(step, settings))
        inp = self._inp(step, settings, generated, params_for_id)
        directory = emulator_dir(self.output_dir, step.id)
        inp['emulator_settings'] = dict(settings.get('emulator_settings') or {},
                                        emulator_dir=directory)
        self._run_stage(step, 'emulator training', train_emulator, inp)

        def finish():
            return {'emulator_dir': directory,
                    'fixed': [dict(row) for _, row in sorted(fixed.items())],
                    'params_for_id_used': params_for_id, 'settings': settings,
                    # the user_inputs parser fills in the dict it is given
                    'solver_info': inp['solver_info'],
                    'generated': generated, 'model_path': generated['model_path']}

        return self.on_root(finish)

    def _run_identifiability(self, step, settings):
        from libcuflynx.scripts.identifiability_run_script import run_identifiability_analysis

        generated, params_for_id, units, fixed, _ = self.on_root(
            lambda: self._prepare(step, settings))
        # the analysis is at the result_from step's values, which the model was generated with,
        # or at the model's own
        names, best = self.on_root(lambda: self._model_point(step, generated, params_for_id))
        inp = self._inp(step, settings, generated, params_for_id)
        inp['ia_options'] = settings['ia_options']
        self._run_stage(step, 'identifiability analysis', run_identifiability_analysis, inp,
                        best)

        def finish():
            record = {'method': settings['ia_options'].get('method'),
                      'parameters': names,
                      'at': [float(v) for v in best], 'at_source': step.result_from or 'model',
                      'fixed': [dict(row) for _, row in sorted(fixed.items())],
                      'params_for_id_used': params_for_id, 'settings': settings,
                      # the user_inputs parser fills in the dict it is given
                      'solver_info': inp['solver_info'],
                      'generated': generated, 'model_path': generated['model_path']}
            prefix = os.path.join(self.step_dir(step.id), step.emulator_from or step.id)
            mean, covariance = prefix + '_laplace_mean.npy', prefix + '_laplace_covariance.npy'
            if os.path.isfile(covariance):
                cov = np.atleast_2d(np.load(covariance))
                record['laplace'] = {'mean': np.atleast_1d(np.load(mean)).tolist(),
                                     'covariance': cov.tolist(),
                                     'std': np.sqrt(np.diag(cov)).tolist(),
                                     'mean_path': mean, 'covariance_path': covariance}
            summaries = glob.glob(os.path.join(inp['param_id_output_dir'], PROFILE_DIR,
                                               'summary.json'))
            if summaries:
                record['profile_likelihood'] = _profile_record(summaries[0], names)
                record['profile_likelihood_dir'] = record['profile_likelihood']['dir']
            return record

        return self.on_root(finish)

    def _model_point(self, step, generated, params_for_id):
        '''Rank 0: ``(names, values)``: each params_for_id entry, named as written
        (``written_entry_labels``: ``heart/lv/E``, a grouped entry's members joined by ``+``, a
        modifier by its name), and its value in the step's generated model, or, for a step on an
        ``emulator_dir``, at its ``result_from`` point (which its model is not given). A
        modifier entry's value is its theta: the entry's ``theta`` (written from the step's
        ``result_from``), else the one that leaves its parameters at the model's values.'''
        from libcuflynx.parsers.PrimitiveParsers import (PARAM_MODIFIERS, ObsAndParamDataParser,
                                                         written_entry_labels)
        info = ObsAndParamDataParser().get_param_id_info(params_for_id)
        names = list(written_entry_labels(info).values())
        rows = {r['variable_name']: float(r['value'])
                for r in read_parameter_rows(generated['parameters_path'])}
        rows.update(self.emulator_points.get(step.id, {}))
        modifiers = {mod['index']: mod for mod in info.get('modifiers') or []}
        values = []
        for index, qnames in enumerate(info['param_names']):
            first = str(qnames[0] if isinstance(qnames, (list, tuple)) else qnames)
            vessel, _, param = first.partition('/')
            if index not in modifiers:
                values.append(rows[self.resolved.steps[step.id].in_model(
                    CalibratedParameter(vessel=vessel, param=param)).model_name])
                continue
            mod = modifiers[index]
            theta = mod.get('theta')
            if theta is None:
                theta = (PARAM_MODIFIERS.get(mod.get('modifier')) or {}).get('identity')
            if theta is None:
                raise WorkflowError(
                    f'{params_for_id}: the modifier entry "{mod["name"]}" '
                    f'({mod.get("modifier")}) has no theta to be analysed at. Give one: '
                    f'"result_from" a calibration that fitted it, or a point set step with '
                    f'{{"entry": "{mod["name"]}", "theta": ...}}.')
            values.append(float(theta))
        return names, values

    def _run_uq(self, step, settings):
        from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
        from libcuflynx.scripts.param_id_run_script import run_uq

        if step.model is None:
            return self._run_shared_fit_uq(step, settings)
        generated, params_for_id, _, fixed, _ = self.on_root(
            lambda: self._prepare(step, settings))
        info = ObsAndParamDataParser().get_param_id_info(params_for_id)
        # the point is the result_from step's values, which the model was generated with, or
        # the model's own
        names, at = self.on_root(lambda: self._model_point(step, generated, params_for_id))
        method = uq_method(settings)
        out_dir = os.path.join(self.step_dir(step.id), UQ_DIR)
        inp = self._inp(step, settings, generated, params_for_id)
        inp['param_id_output_dir'] = out_dir
        outcome = self._run_stage(step, f'{method} uncertainty quantification', run_uq, inp,
                                  at, method)
        drawn = {}  # rank 0: the Laplace approximation's stored samples

        def finish():
            parameters = parameters_from_info(info['param_names'], info['param_mins'],
                                              info['param_maxs'])
            source = {'workflow': self.workflow.name, 'step': step.id, 'method': method,
                      'model': step.model.as_dict(), 'at': [float(v) for v in at],
                      'obs_data_sha256': sha256(step.obs_data), 'created': _now()}
            record = {'method': method, 'parameters': names, 'at': [float(v) for v in at],
                      'at_source': step.result_from or 'model', 'uq_output_dir': out_dir,
                      'fixed': [dict(row) for _, row in sorted(fixed.items())],
                      'params_for_id_used': params_for_id, 'settings': settings,
                      'generated': generated, 'model_path': generated['model_path']}
            if method == 'mcmc':
                record['distribution_dir'] = self._store_distribution(
                    step, outcome['uq_output_dir'], info, settings)
                return record
            from libcuflynx.identifiabilty_analysis.identifiabilityAnalysis import (
                negative_curvature)
            unconstrained = [names[i] for i in negative_curvature(outcome['covariance'])]
            if unconstrained:
                raise WorkflowStepError(step.id, f'the Laplace approximation at {list(at)} has a '
                                                 f'covariance that is not positive definite: the '
                                                 f'best fit is not a minimum along '
                                                 f'{", ".join(unconstrained)}, so it cannot be '
                                                 f'stored. Calibrate again (more calls) or fix '
                                                 f'those parameters.')
            samples, dropped = laplace_samples(outcome['mean'], outcome['covariance'],
                                               parameters, _num_samples(settings))
            if samples.shape[0] < 2:
                raise WorkflowStepError(step.id, f'the Laplace approximation at {list(at)} has '
                                                 f'almost no mass inside the params_for_id '
                                                 f'bounds; it cannot be stored.')
            cov = np.atleast_2d(outcome['covariance'])
            record['laplace'] = {'mean': np.atleast_1d(outcome['mean']).tolist(),
                                 'covariance': cov.tolist(),
                                 'std': np.sqrt(np.diag(cov)).tolist(),
                                 'samples_outside_bounds': dropped}
            distribution = StoredDistribution(parameters, samples, source=dict(
                source, laplace_samples_outside_bounds=dropped))
            record['distribution_dir'] = distribution.save(
                os.path.join(self.step_dir(step.id), DISTRIBUTION_DIR))
            drawn['samples'] = samples
            return record

        record = self.on_root(finish)
        options = _uq_options(settings)
        if not options.get('posterior_predictive', True):
            return record
        checked = self._posterior_predictive(step, options, outcome, drawn.get('samples'))
        return self.on_root(lambda: dict(record, **checked))

    def _run_shared_fit_uq(self, step, settings):
        '''A uq step with no model: MCMC over the joint posterior of the shared fit step
        ``result_from`` (``shared_fit_cost.shared_fit_mcmc``: the sum of its parts' log likelihoods, one
        prior per slot), started at the shared fit, each part on the model, obs_data and
        params_for_id the shared fit ran (in ``uq/parts/<part>``). The chain is stored as the step's
        distribution under the shared fit step's slots, each named by the target values it sets.'''
        from libcuflynx.param_id import paramID
        from libcuflynx.param_id.shared_fit_cost import shared_fit_mcmc
        shared_fit = self.workflow.step(step.result_from)
        step_dir = self.step_dir(step.id)
        out_dir = os.path.join(step_dir, UQ_DIR)

        def read():
            self.fresh_step_dir(step.id, UQ_DIR)
            return self.require_current(shared_fit.id, step.id)

        fit = self.on_root(read)
        engines, _, vector, shared_fit_info, inps = self._shared_fit_parts(
            step, shared_fit, [fit['parts'][part.part_id] for part in shared_fit.parts],
            dict(self.workflow.step_settings(shared_fit), **settings),
            os.path.join(out_dir, 'parts'))
        for engine, inp in zip(engines, inps):
            paramID.ensure_mle_cost_type_for_bayesian_inner(engine.param_id, inp)
        at = [float(v) for v in fit['best_fit']]
        options = {k: v for k, v in _uq_options(settings).items()
                   if k not in ('method', 'posterior_predictive', 'posterior_predictive_samples')}
        paramID.mcmc_object = shared_fit_mcmc([e.param_id for e in engines], vector.slots, at,
                                         shared_fit_info, options, out_dir,
                                         calibration_output_dir=fit['param_id_output_dir'])
        self._run_stage(step, 'mcmc uncertainty quantification', paramID.mcmc_object.run)

        def finish():
            return {'method': 'mcmc', 'parameters': [n[0] for n in shared_fit_info['param_names']],
                    'at': at, 'at_source': shared_fit.id, 'uq_output_dir': out_dir,
                    'parts': [part.part_id for part in shared_fit.parts],
                    'settings': settings,
                    'distribution_dir': self._store_distribution(step, out_dir, shared_fit_info,
                                                                 settings)}

        return self.on_root(finish)

    def _posterior_predictive(self, step, options, outcome, samples):
        '''The posterior predictive check of a uq step (``param_id.posterior_predictive``), on
        every rank: draws from the MCMC chain (after ``burn_in``) or from the Laplace
        approximation's ``samples`` (rank 0), simulated by the step's engine. Rank 0 saves it in
        ``<step dir>/posterior_predictive`` and returns the result keys. A check that fails is
        a warning and a ``posterior_predictive_summary.error``: the posterior is the step's
        result.'''
        from libcuflynx.param_id import posterior_predictive as pp
        directory = os.path.join(self.step_dir(step.id), POSTERIOR_PREDICTIVE_DIR)
        try:
            result = pp.posterior_predictive(
                client=outcome['engine'],
                num_samples=int(options.get('posterior_predictive_samples',
                                            POSTERIOR_PREDICTIVE_SAMPLES)),
                burn_in=float(options.get('burn_in', 0.5)),
                output_dir=outcome['uq_output_dir'] if samples is None else None,
                samples=samples, save=False)
        except Exception as exc:
            def failed():
                warnings.warn(f'step "{step.id}": the posterior predictive check failed: {exc}',
                              UserWarning, stacklevel=2)
                return {'posterior_predictive_summary': {'error': str(exc)}}
            return self.on_root(failed)

        def save():
            samples_path, coverage_path = result.save(directory)
            series = os.path.join(directory, pp.SERIES_FILE)
            levels = {level: {key: row[key] for key in ('predictive_coverage',
                                                         'sample_interval_coverage')}
                      for level, row in result.coverage['levels'].items()}
            return {'posterior_predictive_dir': directory,
                    'posterior_predictive_draws': samples_path,
                    'posterior_predictive_coverage': coverage_path,
                    'posterior_predictive_series': series if os.path.isfile(series) else None,
                    'posterior_predictive_summary': {
                        'num_samples': int(result.predictions.shape[0]),
                        'samples_that_failed_to_simulate': int(result.failures),
                        'drawn_from': result.chain_info.get('source', 'chain'),
                        'levels': levels}}

        return self.on_root(save)

    def _run_set(self, step, settings):
        return self.on_root(lambda: {'set': self._declared_values(step),
                                     'thetas': [dict(entry) for entry in step.set_thetas]})

    def _target_values(self, step):
        '''``{model name: row}`` of the target as it stands, generated under the step's
        directory.'''
        try:
            generated = generate_model(
                self.workflow.target, os.path.join(self.step_dir(step.id), 'model'), step.id,
                library_inputs=self.resolved.library_inputs,
                model_type=self.workflow.settings.get('model_type', STEP_DEFAULTS['model_type']),
                solver=self.workflow.settings.get('solver'))
        except UnsetModelParameters as exc:
            raise WorkflowStepError(step.id, f'the target leaves {exc.model_names} without a '
                                             f'value, so it has no value to read here. Scale a '
                                             f'step\'s value, and give "units".') from exc
        return {r['variable_name']: r for r in read_parameter_rows(generated['parameters_path'])}

    def _declared_values(self, step):
        '''The records of a set step's entries, in the shape of a calibrated value.'''
        resolved = self.resolved.steps[step.id]
        step_dir = self.step_dir(step.id)
        self.fresh_step_dir(step.id)
        from_steps, target = {}, None
        records = []
        for entry, parameter in zip(step.set_values, resolved.parameters):
            name = resolved.target_model_name(parameter)
            source, base, units = entry.get('of'), None, entry.get('units')
            if source not in (None, INHERITED_BASE):
                if source not in from_steps:
                    from_steps[source] = self.fixed_values(step, [source])
                row = from_steps[source].get(name)
                if row is None:
                    raise WorkflowStepError(step.id, f'step "{source}" has no value of '
                                                     f'"{entry["parameter"]}" to scale.')
                base, units = row['value'], units or row.get('units', '')
            elif source == INHERITED_BASE or units is None:
                if target is None:
                    target = self._target_values(step)
                if name not in target:
                    raise WorkflowStepError(step.id, f'the target has no parameter '
                                                     f'"{entry["parameter"]}".')
                units = units or target[name].get('units', '')
                if source == INHERITED_BASE:
                    base = float(target[name]['value'])
            value = entry['value'] if source is None else entry['scale'] * base
            records.append({
                'module': parameter.vessel, 'param': parameter.param, 'model_name': name,
                'target_model_name': name,
                'target_host_name': naming.host_row_name(parameter.vessel, parameter.param),
                'target_parameterisation_name': resolved.target_parameterisation_name(parameter),
                'value': float(value), 'units': units, 'origin': SET_BY_HAND,
                'reason': entry['reason'],
                **({'scale': entry['scale'], 'of': source, 'base': float(base)}
                   if source is not None else {})})
        return records

    def _run_combine(self, step, settings):
        return self.on_root(lambda: self._combined_values(step))

    def _combined_values(self, step):
        '''The result of a combine step: one record per parameter its inputs give, in the shape
        of a calibrated value named as the target names it, with ``combined_from`` (the inputs
        that gave the parameter) and, for ``best_fit``, ``chosen_from``.'''
        step_dir = self.step_dir(step.id)
        self.fresh_step_dir(step.id)
        method = step.combine['method']
        given = {}      # {target model name: [(input id, record)]}
        results = {}
        for source in step.combine_from:
            results[source] = self.require_current(source, step.id)
            for record in given_values(results[source]):
                given.setdefault(record['target_model_name'], []).append((source, record))
        out = {'method': method, 'combine_from': list(step.combine_from)}
        if method == 'best_fit':
            partly = {name: [s for s, _ in rows] for name, rows in sorted(given.items())
                      if len(rows) != len(step.combine_from)}
            if partly:
                raise WorkflowStepError(
                    step.id, f'it takes the best fit of {step.combine_from}, which must '
                             f'calibrate the same parameters, but only some of them calibrated '
                             f'{partly}.')
            costs = {source: results[source].get('best_cost') for source in step.combine_from}
            missing = sorted(source for source, cost in costs.items() if cost is None)
            if missing:
                raise WorkflowStepError(step.id, f'{missing} recorded no cost to compare.')
            chosen = min(step.combine_from, key=lambda source: costs[source])
            out.update(chosen_from=chosen, best_cost=costs[chosen], costs=costs)
        records = []
        for name, rows in sorted(given.items()):
            source, record = next((row for row in rows if row[0] == out.get('chosen_from')),
                                  rows[0])
            units = sorted({r.get('units', '') for _, r in rows})
            if len(units) > 1:
                raise WorkflowStepError(step.id, f'its inputs give "{name}" in different '
                                                 f'units: {units}.')
            value = record['value'] if method == 'best_fit' else \
                float(np.mean([r['value'] for _, r in rows]))
            vessel = self.resolved.steps[source].to_target(record['module'])
            combined = {
                'module': vessel, 'param': record['param'], 'model_name': name,
                'target_model_name': name, 'target_host_name': record['target_host_name'],
                'target_parameterisation_name': record['target_parameterisation_name'],
                'value': float(value), 'units': units[0],
                'combined_from': [s for s, _ in rows]}
            if method == 'best_fit':
                combined['chosen_from'] = source
            elif all(r.get('origin') == SET_BY_HAND for _, r in rows):
                combined.update(origin=SET_BY_HAND, reason='the mean of the values set by hand '
                                f'in steps {", ".join(s for s, _ in rows)}')
            records.append(combined)
        return dict(out, calibrated=records)

    #: the settings of a shared fit step that are its fit's, not its parts'
    SHARED_FIT_SETTINGS = ('param_id_method', 'optimiser_options', 'DEBUG')

    def _prepare_parts(self, step):
        '''Rank 0: a clean directory for shared fit step ``step`` and each part's model, generated
        in ``<step>/parts/<part>`` as a calibration step's is (``_prepare``). Returns one record per
        part: ``{generated, params_for_id_used, fixed, protocol_factors}``.'''
        step_dir = self.step_dir(step.id)
        self.fresh_step_dir(step.id, 'param_id')
        records = []
        for part in step.parts:
            generated, params_for_id, _, fixed, _ = self._prepare(
                part, self.workflow.step_settings(part))
            records.append({'generated': generated, 'params_for_id_used': params_for_id,
                            'fixed': [dict(row) for _, row in sorted(fixed.items())],
                            'protocol_factors': self._factors.pop(part.id, None)})
        return records

    def _shared_fit_parts(self, step, shared_fit, records, settings, parts_dir=None):
        '''The parts of the shared fit step ``shared_fit`` (``records``: each part's generated
        model and params_for_id, as ``_prepare_parts`` gives them), each built as an engine with
        output in ``parts_dir/<part>`` (default its own directory's ``param_id``), for ``step``
        (the shared fit step, or a uq step on it): ``(engines, infos, vector, shared_fit_info,
        inps)``, ``vector`` the shared fit vector (``shared_fit.shared_fit_vector``), each entry
        starting at its part model's value, and ``shared_fit_info`` its slots as a params_for_id
        info, each slot named by the target values it sets.'''
        from libcuflynx.calibration_workflow.shared_fit import Entry, shared_fit_vector
        from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser, param_entry_labels
        from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
        from libcuflynx.scripts.param_id_run_script import _engine
        engines, infos, parts, inps = [], [], [], []
        own = {k: settings[k] for k in self.SHARED_FIT_SETTINGS if k in settings}
        for part, record in zip(shared_fit.parts, records):
            params_for_id = record['params_for_id_used']
            info = ObsAndParamDataParser(
                modifier_funcs_external_path=self.workflow.step_settings(part).get(
                    'modifier_funcs_external_path')).get_param_id_info(params_for_id)
            if info.get('modifiers'):
                raise WorkflowStepError(step.id, f'part "{part.part_id}" has modifier entries, '
                                                 f'which a shared fit step does not fit yet.')
            inp = self._inp(part, dict(self.workflow.step_settings(part), **own),
                            record['generated'], params_for_id)
            if parts_dir is not None:
                inp['param_id_output_dir'] = os.path.join(parts_dir, part.part_id)
            inp.update(do_uq=False, do_ia=False)
            inp = YamlFileParser().parse_user_inputs_file(
                inp, obs_path_needed=True, do_generation_with_fit_parameters=False)
            inps.append(inp)
            engine = self._run_stage(step, 'param_id', _engine, inp, False)
            engines.append(engine)
            infos.append(info)
            rs = self.resolved.steps[part.id]
            start = engine.param_id.initial_param_vals()
            entries = []
            for j, (label, qnames) in enumerate(zip(param_entry_labels(info),
                                                    info['param_names'])):
                names = []
                for qname in qnames:
                    vessel, _, param = str(qname).partition('/')
                    names.append(shared_fit_names(
                        rs, rs.in_model(CalibratedParameter(vessel, param))))
                entries.append(Entry(part=part.part_id, label=label, names=names,
                                     min=float(info['param_mins'][j]),
                                     max=float(info['param_maxs'][j]), start=float(start[j])))
            parts.append(entries)
        vector = shared_fit_vector(parts, shared_fit.tie, f'shared fit step "{shared_fit.id}"')
        shared_fit_info = {'param_names': [[sorted(q)[0] for e in slot for q in e.names]
                                           for slot in vector.entries],
                           'param_mins': vector.mins, 'param_maxs': vector.maxs}
        return engines, infos, vector, shared_fit_info, inps

    def _run_shared_fit(self, step, settings):
        '''Fit the ``parts`` together, in one fit (``shared_fit.py``): each part's model is
        generated in ``<step>/parts/<part>`` with the values it is given and runs its obs_data
        and params_for_id there, and one optimiser calibrates the shared fit vector over the mean
        cost of them all (``SharedFitCost``), starting from the parts' model values.'''
        from libcuflynx.param_id.shared_fit_cost import SharedFitCost
        from libcuflynx.param_id.optimisers import save_npy_atomic
        from libcuflynx.param_id.run_history import save_param_bounds
        from libcuflynx.utilities.utility_funcs import Normalise_class
        where = f'shared fit step "{step.id}"'
        run_dir = os.path.join(self.step_dir(step.id), 'param_id')
        records = self.on_root(lambda: self._prepare_parts(step))
        engines, infos, vector, shared_fit_info, _ = self._shared_fit_parts(
            step, step, records, settings)
        cost = SharedFitCost([e.param_id for e in engines], vector.slots, vector.starts)
        self.on_root(lambda: save_param_bounds(shared_fit_info, run_dir))
        optimiser = engines[0].param_id.make_optimiser(
            cost, shared_fit_info, Normalise_class(vector.mins, vector.maxs), run_dir)
        self._run_stage(step, 'shared fit', optimiser.run)
        best = np.asarray(optimiser.best_param_vals, dtype=float)

        def finish():
            save_npy_atomic(os.path.join(run_dir, 'best_param_vals'), best)
            save_npy_atomic(os.path.join(run_dir, 'best_cost'), float(optimiser.best_cost))
            part_costs = cost.part_costs(best)
            start_costs = cost.part_costs(np.asarray(vector.starts, dtype=float))
            calibrated, parts = {}, {}
            history = os.path.join(run_dir, 'best_cost_history.csv')
            for i, (part, record, engine) in enumerate(zip(step.parts, records, engines)):
                values = cost.part_vals(best, i)
                pid = engine.param_id
                pid.best_param_vals = values
                case_dir = engine.output_dir
                save_npy_atomic(os.path.join(case_dir, 'best_param_vals'), values)
                save_npy_atomic(os.path.join(case_dir, 'best_cost'), float(part_costs[i]))
                # the cost the part was fitted under: the shared fit one
                if os.path.isfile(history):
                    shutil.copyfile(history, os.path.join(case_dir, 'best_cost_history.csv'))
                try:
                    pid.save_all_outputs_per_experiment(values, suffix='')
                    engine._write_best_fit_errors()
                except Exception as exc:
                    warnings.warn(f'{where}: the outputs of part "{part.part_id}" at the shared '
                                  f'fit were not written: {exc}', UserWarning, stacklevel=2)
                rs = self.resolved.steps[part.id]
                units = {r['variable_name']: r.get('units', '') for r in
                         read_parameter_rows(record['generated']['parameters_path'])}
                for qnames, value in zip(infos[i]['param_names'], values):
                    for qname in qnames:
                        row = _value_row(rs, qname, value)
                        name = row['target_model_name']
                        if name in calibrated:
                            continue
                        calibrated[name] = dict(row, module=rs.to_target(row['module']),
                                                model_name=name,
                                                units=units.get(row['model_name'], ''),
                                                joined_from=part.part_id)
                parts[part.part_id] = dict(record, best_cost=float(part_costs[i]),
                                           start_cost=float(start_costs[i]),
                                           param_id_output_dir=case_dir)
            return {
                'method': self.workflow.step_settings(step).get('param_id_method'),
                'best_cost': float(optimiser.best_cost), 'point_estimate': POINT_BEST_FIT,
                'best_fit': [float(v) for v in best],
                'calibrated': list(calibrated.values()),
                'tie': [list(g) for g in step.tie],
                'tied': [[f'{e.part}: {e.label}' for e in vector.entries[slot]]
                         for slot in vector.tied],
                'parts': parts,
                'settings': settings,
                'param_id_output_dir': run_dir,
            }

        return self.on_root(finish)

    def _run_sweep(self, step, settings):
        resolved = self.resolved.steps[step.id]
        where = f'{step.kind} step "{step.id}"'
        settings = dict({'model_type': STEP_DEFAULTS['model_type']}, **settings)
        generated, _, units, fixed, _ = self.on_root(lambda: self._prepare(step, settings))
        if resolved.model.kind == 'external':
            # the sweep builds its helper from solver_info, without the user_inputs parser
            external = external_inputs(settings, generated)
            settings = dict(settings, model_type=external['model_type'], solver=external['solver'],
                            solver_info=dict(external['solver_info'], external_parameters_file=
                                             external['external_parameters_file']))

        def at_the_model():
            rows = {r['variable_name']: r for r in read_parameter_rows(
                generated['parameters_path'])}
            nominal, swept_units = {}, {}
            for name, parameter in zip(step.sweep['parameters'], resolved.parameters):
                if parameter.model_name not in rows:
                    raise WorkflowError(f'{where}: its model has no parameter "{name}" '
                                        f'({generated["parameters_path"]}).')
                nominal[name] = float(rows[parameter.model_name]['value'])
                swept_units[name] = units.get(parameter.model_name, '')
            return nominal, swept_units

        nominal, swept_units = self.on_root(at_the_model)
        names, points, by_point, solver_info = self._run_stage(
            step, 'sweep', sweep_runs.run_points, step.sweep, generated, settings,
            self.obs_data_read(step), nominal, self.comm, where)

        def finish():
            record = sweep_runs.write_results(
                step.sweep, names, points, by_point, nominal, swept_units,
                os.path.join(self.step_dir(step.id), sweep_runs.SWEEP_DIR), where)
            return dict(record, fixed=[dict(row) for _, row in sorted(fixed.items())],
                        settings=settings, solver_info=solver_info, generated=generated,
                        model_path=generated['model_path'])

        return self.on_root(finish)

    def figure_due(self, step):
        '''Rank 0: whether a figure step is to be drawn: every step it reads has a current
        result, and it has none itself, or its script, files or declaration changed, or a step
        it reads ran again after it.'''
        try:
            sources = [self.require_current(source, step.id) for source in step.depends_on]
        except WorkflowError:
            return False
        result = self.step_result(step.id)
        if result is None or result.get('status') != 'done' or \
                self.changed_inputs(step.id, result):
            return True
        return any((source.get('finished') or '') > (result.get('started') or '')
                   for source in sources)

    def _run_figure(self, step, settings):
        def draw():
            for source in step.depends_on:
                self.require_current(source, step.id)
            step_dir = self.step_dir(step.id)
            self.fresh_step_dir(step.id)
            out_dir = os.path.join(step_dir, figures.FIGURE_DIR)
            try:
                paths = figures.run_figure(self.output_dir, step, out_dir)
            except WorkflowError:
                raise
            except Exception as exc:
                raise WorkflowStepError(
                    step.id, f'its function raised {type(exc).__name__}: {exc}') from exc
            declared = figures.declaration(step)
            return {'function': declared['function'], 'figure_inputs': declared['inputs'],
                    'figure_dir': out_dir, 'figures': paths}

        return self.on_root(draw)

    def _store_distribution(self, step, uq_dir, info, settings):
        chain_path = os.path.join(uq_dir, 'mcmc_chain.npy')
        if not os.path.isfile(chain_path):
            raise WorkflowStepError(step.id, f'store_distribution is set but MCMC wrote no '
                                             f'chain ({chain_path}).')
        chain = np.load(chain_path)
        start = burn_in_index(settings, chain.shape[0])
        parameters = parameters_from_info(info['param_names'], info['param_mins'],
                                          info['param_maxs'])
        distribution = StoredDistribution.from_chain(
            chain, parameters, burn_in_index=start,
            source={'workflow': self.workflow.name, 'step': step.id,
                    'model': step.model.as_dict() if step.model else None,
                    'obs_data_sha256': sha256(step.obs_data) if step.obs_data else None,
                    'chain': chain_path, 'created': _now()})
        return distribution.save(os.path.join(self.step_dir(step.id), DISTRIBUTION_DIR),
                                 chain=chain)

    # -- the merged result -----------------------------------------------------------------

    # -- the study manifest ------------------------------------------------------------------

    def _writes_study(self):
        return self.workflow.settings.get('write_cuflynx_study', True) is not False

    def _study_inp(self, directory, name):
        return {'param_id_output_dir': directory, 'study_name': name,
                'write_cuflynx_study': self._writes_study(),
                'cuflynx_study_copy_inputs':
                    self.workflow.settings.get('cuflynx_study_copy_inputs', True),
                'cuflynx_working_dir': self.output_dir}

    def packed_inputs(self):
        '''Rank 0: ``{real path of an input: its copy}`` -- the workflow packed (pack_workflow)
        into ``<output_dir>/inputs/workflows/<name>/<first used>/`` (``cuflynx_study._place``:
        one dated folder per content, so a run of an unchanged workflow reuses its folder), so
        the working dir holds every input it was run from. Empty when the study does not copy
        its inputs, the workflow has no file to pack, or the workflow is inside a working dir
        keeping one copy per input (``cuflynx_study.keep_one_copy``), which holds it already
        (a failure to pack is a warning).'''
        if getattr(self, '_packed', None) is not None:
            return self._packed
        self._packed = {}
        if not cuflynx_study.copies_inputs(self._study_inp(self.output_dir, self.workflow.name)) \
                or not self.workflow.path:
            return self._packed
        one_copy = cuflynx_study.one_copy_root(self.output_dir)
        if one_copy and cuflynx_study._inside(os.path.abspath(self.workflow.path), one_copy):
            return self._packed
        from libcuflynx.calibration_workflow.pack import pack_workflow
        inputs = os.path.join(self.output_dir, cuflynx_study.INPUTS_DIR)
        os.makedirs(inputs, exist_ok=True)
        staging = tempfile.mkdtemp(prefix='.packing_', dir=inputs)
        try:
            packed = pack_workflow(self.workflow.path, staging, self.workflow.module_library_dirs,
                                   leave_out=[self.output_dir])
            files = {os.path.relpath(os.path.join(root, name), staging): os.path.join(root, name)
                     for root, _, names in os.walk(staging) for name in names}
            dest = cuflynx_study._place(self.output_dir,
                                        os.path.join('workflows', self.workflow.name), files,
                                        WORKFLOW_FILE_NAME, origin=self.workflow.path)
        except Exception as error:
            print(f'[cuflynx_study] WARNING: could not pack the workflow into {inputs}: {error}')
            return self._packed
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        self._packed = {real: os.path.join(dest, relative)
                        for real, relative in packed['sources'].items()}
        self._packed[os.path.realpath(self.workflow.path)] = os.path.join(dest, WORKFLOW_FILE_NAME)
        return self._packed

    def _as_packed(self, value):
        '''A path, or each path in a model's dict, as its packed copy when it has one.'''
        if isinstance(value, dict):
            return {k: self._as_packed(v)
                    if k in ('module_array', 'parameters', 'external_model_path',
                             'cellml_model_path') else v
                    for k, v in value.items()}
        if isinstance(value, str) and value:
            return self.packed_inputs().get(os.path.realpath(value), value)
        return value

    def study_manifest(self):
        '''The workflow's own manifest: ``<output_dir>/<workflow_name>_cuflynx_study.json``.'''
        return cuflynx_study.manifest_path(self._study_inp(self.output_dir, self.workflow.name))

    def step_manifest(self, step_id):
        '''The manifest a step's calibration writes, in its param_id output directory.'''
        return cuflynx_study.manifest_path(
            self._study_inp(os.path.join(self.step_dir(step_id), 'param_id'), step_id))

    def record_study(self, order, failed=None, workflow_result=None):
        '''Write the workflow's manifest, with every step's state so far, and link each step
        that has run back to it. Rank 0; a failure is a warning, as for any manifest.'''
        if self.rank != 0 or not self._writes_study():
            return
        result_path = os.path.join(self.output_dir, WORKFLOW_RESULT)
        steps = []
        for step in order:
            rs = self.resolved.steps[step.id]
            result = self.step_result(step.id)
            done = bool(result) and result.get('status') == 'done'
            entry = {
                'id': step.id, 'kind': step.kind,
                'model': self._as_packed(_model_files(step.model)),
                'obs_data': self._as_packed(rs.obs_data_path),
                'params_for_id': self._as_packed(step.params_for_id),
                'place': rs.place if step.model is not None else '',
                'status': 'failed' if step.id == failed else ('done' if done else 'not_run'),
                'run': (result or {}).get('param_id_output_dir') if done else None,
                'outputs': {k: (result or {}).get(k) for k in STEP_OUTPUTS[step.kind]}
                if done else None,
                # only a calibration writes one; a set step, say, has none to name
                'manifest': self.step_manifest(step.id)
                if done and os.path.isfile(self.step_manifest(step.id)) else None}
            entry.update({key: ids for key, ids in step.sources().items() if ids or
                          key in ('fixed_from', 'priors_from')})
            if step.kind == 'reduction':
                entry['reduction'] = dict(step.reduction)
            steps.append(entry)
        target = (workflow_result or {}).get('target_model') or {}
        block = {'name': self.workflow.name,
                 'file': os.path.join(self.output_dir, WORKFLOW_FILE_NAME),
                 'source': self._as_packed(self.workflow.path),
                 'result': result_path if os.path.isfile(result_path) else None,
                 'complete': all(s['status'] == 'done' for s in steps),
                 'target': {'model': self._as_packed(_model_files(self.workflow.target)),
                            'calibrated_parameters':
                                (workflow_result or {}).get('calibrated_parameters_file')},
                 'steps': steps}
        if self.resolved.target.kind == 'external':
            # an external model is not generated: the target is its .py run with the merged
            # values in this parameters file
            block['target']['generated_parameters'] = target.get('parameters_path')
        else:
            block['target']['generated_model'] = target.get('model_path')
        inp = self._study_inp(self.output_dir, self.workflow.name)
        if target.get('model_path'):
            inp['model_path'] = target['model_path']
        manifest = cuflynx_study.update_study(inp, workflow=block)
        for entry in steps:
            if manifest and entry['manifest'] and os.path.isfile(entry['manifest']):
                cuflynx_study.update_study(
                    self._study_inp(os.path.dirname(entry['manifest']), entry['id']),
                    workflow={'manifest': manifest, 'step': entry['id']})

    def write_provenance(self):
        '''Write the run's provenance graph and diagram. A failure is a warning, as for any
        manifest.'''
        from libcuflynx.reporting.provenance import write_provenance
        try:
            write_provenance(self.output_dir)
        except Exception as exc:
            warnings.warn(f'the provenance of {self.output_dir} was not written: {exc}',
                          UserWarning, stacklevel=2)

    def merge(self, order, generate_target=True, write_calibrated=False):
        '''The merged parameter set and the target generated with it. A result from a model its
        step no longer runs (``model_changed`` in :func:`workflow_status`) gives it nothing: a
        warning names those steps, and they are the result's ``left_out``.'''
        results = {s.id: self.step_result(s.id) for s in self.workflow.steps}
        status = _steps_status(self)
        left_out = [s.id for s in order if status[s.id]['model_changed']]
        if left_out:
            warnings.warn(
                f'the target takes nothing from {left_out}: the model of each, or of a step it '
                f'took something from, has changed since it ran. Run the workflow from '
                f'"{left_out[0]}": {_from_step_hint(left_out[0])}.', UserWarning, stacklevel=2)
        current = {sid: None if sid in left_out else r for sid, r in results.items()}
        merged = {}
        claimed = {}
        for step in order:
            result = current.get(step.id)
            if not result or result.get('status') != 'done':
                continue
            for record in target_values(step, result):
                claimed.setdefault(record['target_model_name'], []).append(step.id)
                merged[record['target_model_name']] = {
                    'model_name': record['target_model_name'],
                    'host_name': record['target_host_name'],
                    'parameterisation_name': record['target_parameterisation_name'],
                    'value': record['value'], 'units': record.get('units', ''),
                    'from_step': step.id, **_how_set(record)}
        check_merged_once(self.workflow, claimed, on_clash=self.target_overlap)
        # what a calibration's python derivations gave at its fit, under every value a step
        # calibrated or set: the target, generated without obs_data, has the fitted model's
        for step in order:
            result = current.get(step.id)
            if step.point or not result or result.get('status') != 'done':
                continue
            for record in result.get('derived', []):
                name = record['target_model_name']
                if name not in claimed:
                    merged[name] = {
                        'model_name': name, 'host_name': record['target_host_name'],
                        'parameterisation_name': record['target_parameterisation_name'],
                        'value': record['value'], 'units': record.get('units', ''),
                        'from_step': step.id, 'origin': DERIVED_ORIGIN}
        complete = all(r and r.get('status') == 'done' for r in current.values())
        # a figure passes no value on, so the calibrated parameters do not wait for one
        values_complete = all(r and r.get('status') == 'done' for sid, r in current.items()
                              if self.workflow.step(sid).kind != 'figure')
        target = self.resolved.target
        workflow_result = {
            'workflow_name': self.workflow.name,
            'output_dir': os.path.abspath(self.output_dir),
            'workflow_file': self.workflow.path,
            'workflow_sha256': workflow_digest(self.workflow.path) if self.workflow.path else None,
            'target': self.workflow.target.as_dict(),
            'order': [s.id for s in order],
            'complete': complete,
            'left_out': left_out,
            'finished': _now(),
            'libcuflynx_version': _libcuflynx_version(),
            'libcuflynx_git': git_state(repo_root()),
            'project_git': git_state(os.path.dirname(self.workflow.path or '')),
            'libcellml_version': _libcellml_version(),
            'module_library_dirs': self.workflow.module_library_dirs,
            'steps': {sid: (None if r is None else {
                'status': r.get('status'), 'model': r.get('model'),
                'place': r.get('place'), 'started': r.get('started'),
                'finished': r.get('finished'), 'best_cost': r.get('best_cost'),
                'inputs': r.get('inputs'), 'result': os.path.join(sid, STEP_RESULT)})
                for sid, r in results.items()},
            'merged_parameters': sorted(merged.values(), key=lambda r: r['model_name']),
            'target_model': None,
            'calibrated_parameters_file': None,
        }
        if generate_target and merged:
            overrides = [{'variable_name': r['host_name'], 'units': r['units'],
                          'value': repr(float(r['value'])),
                          'data_reference': f'calibration workflow {self.workflow.name}, '
                                            f'step {r["from_step"]}', **_how_set(r)}
                         for r in workflow_result['merged_parameters']]
            target_dir = os.path.join(self.output_dir, TARGET_DIR)
            reason = run_folders.fresh(target_dir, run_folders.target_made_by_old_run)
            if reason:
                raise WorkflowError(run_folders.refusal(target_dir, 'the target model', reason,
                                                        TARGET_INSTEAD))
            generated = generate_model(
                self.workflow.target, os.path.join(target_dir, 'model'), TARGET_PREFIX, overrides,
                library_inputs=self.resolved.library_inputs,
                model_type=self.workflow.settings.get('model_type', STEP_DEFAULTS['model_type']),
                solver=self.workflow.settings.get('solver'))
            names = {r['variable_name']: r['value']
                     for r in read_parameter_rows(generated['parameters_path'])}
            # a step model's derived value of a parameter the target does not have is not its,
            # and one it has follows every step's values, not that step's alone
            workflow_result['merged_parameters'] = [
                r if r.get('origin') != DERIVED_ORIGIN
                else dict(r, value=float(names[r['model_name']]))
                for r in workflow_result['merged_parameters']
                if r['model_name'] in names or r.get('origin') != DERIVED_ORIGIN]
            missing = sorted(r['model_name'] for r in workflow_result['merged_parameters']
                             if r['model_name'] not in names)
            if missing:
                raise WorkflowError(
                    f'the target {self.workflow.target.label()} has no parameter {missing}, '
                    f'which the steps calibrated. Name where each step\'s model sits in the '
                    f'target: "submodule" or "module" for a library module, "module_map" for a '
                    f'module array.')
            workflow_result['target_model'] = {
                'model_path': generated['model_path'],
                'parameters_path': generated['parameters_path']}
        if write_calibrated and merged:
            if not values_complete:
                raise WorkflowError('the calibrated parameters file is written only for a '
                                    'complete workflow run; some steps have no result, or '
                                    'one from a model they no longer run.')
            generated_path = (workflow_result['target_model'] or {}).get('parameters_path')
            workflow_result['calibrated_parameters_file'] = write_calibrated_parameters(
                target, workflow_result['merged_parameters'], self.workflow.name,
                library_inputs=self.resolved.library_inputs, generated_path=generated_path)
            if target.kind == 'cellml':
                workflow_result['calibrated_model_file'] = write_calibrated_cellml(
                    target, workflow_result['calibrated_parameters_file'])
        _write_json(os.path.join(self.output_dir, WORKFLOW_RESULT), workflow_result)
        return workflow_result


#: the model type and solver an external model runs with, whatever the settings say
EXTERNAL_MODEL_TYPE, EXTERNAL_SOLVER = 'external_python', 'external'


def external_inputs(settings, generated):
    '''The user_inputs that run an external model: its model type, solver, file and the values
    file generate_external wrote. ``solver_info`` keeps the settings' ``user_config``.'''
    solver_info = dict(settings.get('solver_info') or {},
                       solver=EXTERNAL_SOLVER, method=EXTERNAL_SOLVER)
    return {'model_type': EXTERNAL_MODEL_TYPE, 'solver': EXTERNAL_SOLVER,
            'solver_info': solver_info, 'external_model_path': generated['model_path'],
            'external_parameters_file': generated['parameters_path']}


def write_calibrated_cellml(target, calibrated_parameters, path=None):
    '''``path`` (default ``<stem>_calibrated.cellml`` beside the CellML target): the target's
    CellML (flattened when it has imports) with every value of ``calibrated_parameters`` (a
    calibrated parameters file of it) that differs from its own written in. Returns ``path``.'''
    from libcuflynx.calibration_workflow.cellml_files import (read_cellml_constants,
                                                              write_cellml_with_values)
    from libcuflynx.derivations.core import is_kept
    from libcuflynx.param_id.calibrated_model import calibrated_model_name
    from libcuflynx.utilities import parameters_file as pf
    own = read_cellml_constants(target.model.path, target.model.label())
    values, keep = {}, set()
    for place, leaf in pf.leaves(pf.read_parameters_file(calibrated_parameters, kind=pf.MODEL)):
        name = '/'.join(place)
        if is_kept(leaf):
            keep.add(name)
        if name in own and float(leaf['value']) != own[name]['value']:
            values[name] = float(leaf['value'])
    path = path or os.path.join(os.path.dirname(target.model.path),
                                calibrated_model_name(target.model.prefix))
    return write_cellml_with_values(target.model.path, values, path, target.model.label(), keep)


def laplace_samples(mean, covariance, parameters, n, seed=0):
    '''``(samples, dropped)``: ``n`` draws of the Laplace approximation N(``mean``,
    ``covariance``), those outside the parameters' bounds dropped (``dropped`` of them), as a
    stored distribution's samples.'''
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.atleast_1d(mean), np.atleast_2d(covariance), size=n)
    lo = np.array([p.min for p in parameters])
    hi = np.array([p.max for p in parameters])
    inside = np.all((draws > lo) & (draws < hi), axis=1)
    return draws[inside], int(n - inside.sum())


def _num_samples(settings):
    return int(_uq_options(settings).get('num_samples', LAPLACE_SAMPLES))


def under(base_rows, overrides):
    '''``base_rows`` without those ``overrides`` set again, then ``overrides``: the rows a step
    model is generated with.'''
    replaced = {naming.host_model_name(r['variable_name']) for r in overrides}
    return [r for r in base_rows
            if naming.host_model_name(r['variable_name']) not in replaced] + list(overrides)


def generate_step_model(resolved_step, work_dir, prefix, rows, obs_data, library_inputs,
                        settings):
    '''Generate the model of ``resolved_step`` with parameter ``rows``; the step's protocol
    (``obs_data``, if it has one) gives the parameters nothing else does. Parameters still
    without a value are an UnsetParametersError naming them as the target's parameters file
    does.'''
    try:
        return generate_model(
            resolved_step.model.model, work_dir, prefix, rows, library_inputs=library_inputs,
            model_type=settings.get('model_type', STEP_DEFAULTS['model_type']),
            solver=settings.get('solver'),
            protocol=protocol_values(obs_data) if obs_data else None, obs_data_path=obs_data,
            instance_values=(resolved_step.selection.instance_values
                             if resolved_step.selection else None))
    except UnsetModelParameters as exc:
        vessels = sorted(resolved_step.model.vessels, key=len, reverse=True)
        names = []
        for name in exc.model_names:
            vessel = next((v for v in vessels if name.endswith('_' + v)), None)
            if vessel is None:
                names.append(name)      # a global
                continue
            names.append(naming.host_row_name(resolved_step.to_target(vessel),
                                              name[:-len(vessel) - 1]))
        raise UnsetParametersError(resolved_step.step.id, names) from exc


def _model_files(model):
    '''A step's or target's model as the manifest records it: a module array's files, or a
    library module's ``{module_type, version, parameterisation}``; None for a reduction.'''
    return model.as_dict() if model is not None else None


def burn_in_index(settings, num_steps):
    '''The first step of a chain of ``num_steps`` after the burn-in the step's UQ options give
    (``burn_in``: a fraction below 1, else a step count; 0.5 by default).'''
    burn_in = float(_uq_options(settings).get('burn_in', 0.5))
    return int(num_steps * burn_in) if burn_in < 1 else int(burn_in)


def reduced_params_for_id_path(output_dir, step_id):
    '''The params_for_id a reduction step writes.'''
    return os.path.join(output_dir, step_id, f'{step_id}_params_for_id.json')


def emulator_dir(output_dir, step_id):
    '''Where an emulation step's emulator is trained.'''
    return os.path.join(output_dir, step_id, EMULATOR_DIR)


def write_calibrated_parameters_to(source, output_dir, path, module_library_dirs=None):
    '''Write the target's parameters with the merged values of the workflow run in
    ``output_dir`` to ``path``, as :func:`write_calibrated_parameters` does; returns ``path``.
    Only ``path`` is written: the target's own files are not changed.

    Reads the run's ``workflow_result.json``, so a run made one step at a time (``only``,
    ``from_step``) can be written once every step has a result. WorkflowError when there is no
    result, or a step has not run or is stale (its inputs changed since it ran).

    The values the target's parameters file does not set are those the run used: the
    generated ``<prefix>_parameters.json`` of the target model it generated in ``output_dir``
    (``_target/``), whatever the module library holds now. Only when the run has none is the
    target generated again, against the library as it is now.'''
    workflow = source if hasattr(source, 'steps') else load_workflow(source, module_library_dirs)
    result_path = os.path.join(output_dir, WORKFLOW_RESULT)
    if not os.path.isfile(result_path):
        raise WorkflowError(f'{output_dir} holds no run of workflow "{workflow.name}" '
                            f'({WORKFLOW_RESULT} is missing).')
    status = workflow_status(workflow, output_dir)
    waiting = [s for s, v in status['steps'].items()
               if (v['status'] != 'done' or v['stale']) and workflow.step(s).kind != 'figure']
    if waiting:
        raise WorkflowError(f'workflow "{workflow.name}": steps {waiting} have no current result '
                            f'in {output_dir} (not run, or their inputs changed since); run '
                            f'them before writing the calibrated parameters.')
    result = read_workflow_result(result_path)
    resolved = resolve_workflow(workflow, target_overlap='error')
    return write_calibrated_parameters(resolved.target, result['merged_parameters'],
                                       workflow.name, path=path,
                                       library_inputs=resolved.library_inputs,
                                       generated_path=run_target_parameters(output_dir, result))


def run_target_parameters(output_dir, workflow_result=None):
    '''The generated ``<prefix>_parameters.json`` of the target model the run in ``output_dir``
    generated (``workflow_result['target_model']['parameters_path']``, else its place under
    ``_target/``); None when the run has none. WorkflowError when the run recorded a parameters
    CSV, which libcuflynx no longer reads.'''
    from libcuflynx.utilities.parameters_file import EXTENSION, parameters_file_name
    target_dir = os.path.join(output_dir, TARGET_DIR)
    recorded = ((workflow_result or {}).get('target_model') or {}).get('parameters_path')
    if recorded and os.path.splitext(recorded)[1].lower() != EXTENSION:
        raise WorkflowError(
            f'the run in {output_dir} records its target model\'s parameters as {recorded}, '
            f'which libcuflynx no longer reads (a generated model\'s parameters are '
            f'{parameters_file_name("<prefix>")}). Run the workflow again, or remove '
            f'{target_dir} to have the target generated again against the module library as it '
            f'is now.')
    candidates = [recorded, os.path.join(target_dir, 'model', 'generated_models', TARGET_PREFIX,
                                         parameters_file_name(TARGET_PREFIX))]
    return next((p for p in candidates if p and os.path.isfile(p)), None)


def target_generated_parameters(target, library_inputs=None, generated_path=None):
    '''Every value the target's model uses, as a parameters document: the generated parameters
    file (``<prefix>_parameters.json`` beside a generated model) at ``generated_path``, or,
    without one, that of the target generated as it stands in a temporary directory. A module
    array's is a model's document; a library module's is rooted at the module, as its
    parameterisations are (its instance's values and the model's globals). WorkflowError when,
    generated again, the target alone leaves a parameter without a value.'''
    from libcuflynx.utilities import parameters_file as pf
    if generated_path is None:
        with tempfile.TemporaryDirectory() as work_dir:
            try:
                generated = generate_model(target.model, os.path.join(work_dir, 'model'),
                                           TARGET_PREFIX, library_inputs=library_inputs)
            except UnsetModelParameters as exc:
                raise WorkflowError(f'the target leaves {exc.model_names} without a value, so '
                                    f'its calibrated parameters cannot hold every value its '
                                    f'model uses; set them in its parameters file.') from exc
            doc = pf.read_parameters_file(generated['parameters_path'])
    else:
        doc = pf.read_parameters_file(generated_path)
    if target.kind in ('array', 'external', 'cellml'):
        return doc
    module = pf.new_document()
    if pf.GLOBAL in doc:
        module[pf.GLOBAL] = doc[pf.GLOBAL]
    module.update(doc.get(naming.STEP_VESSEL) or {})
    return module


def write_calibrated_parameters(target, merged_parameters, workflow_name, path=None,
                                library_inputs=None, generated_path=None):
    '''``path`` (default ``<name>_calibrated_parameters.json`` beside the target's parameters
    file, ``<name>`` its parameterisation, or its module array's prefix): the target's parameters
    file (nested JSON, utilities/parameters_file.py), completed with every other value its model
    uses (:func:`target_generated_parameters`; each one's data_reference names the
    parameterisation it came from, ``from <parameterisation>: <reference>``), with each merged
    value set at the path the target names it by -- ``<vessel>/<variable>`` in a
    module array's file (a vessel inside a super instance, ``sys__C/q``, at ``sys/C/q``), the
    module's own path in a parameterisation. So the result reproduces the run without the
    module library. Only ``path`` is written; the target's files are not changed.

    A merged value's leaf loses ``derivation`` and ``reason`` and gets origin ``calibrated``
    (``parameters_file.calibrated_leaf``), or ``set_by_hand`` with the set step's reason, so
    ``cuflynx-derive --write`` never overwrites it; a value a step's python derivations gave
    at its fit keeps its leaf's ``derivation``, with origin ``derived``. The derived value is not lost: the target's
    parameters file still holds it, its derivations file still calculates it
    (``cuflynx-derive``), and the step's generated parameters file (``generated.parameters_path``
    in its result) holds it as the value the step started from.'''
    from libcuflynx.utilities import parameters_file as pf
    as_model = target.kind in ('array', 'external', 'cellml')
    kind = pf.MODEL if as_model else pf.MODULE
    doc = target_generated_parameters(target, library_inputs, generated_path)
    # the target's own leaves as it writes them (a library's "sourced" kept); an external
    # model's are its class defaults, already in doc
    if target.parameters_path:
        for place, leaf in pf.leaves(pf.read_parameters_file(target.parameters_path, kind=kind)):
            pf.set_leaf(doc, place, leaf)
    today = datetime.date.today().isoformat()
    for record in merged_parameters:
        name = record['host_name'] if as_model else record['parameterisation_name']
        place = pf.name_path(name, kind)
        leaf = pf.get_leaf(doc, place) or {'units': record.get('units', '')}
        if record.get('origin') == DERIVED_ORIGIN:
            # what the step's python derivations gave at its fit: still its derivation's value
            leaf = dict(leaf, value=repr(float(record['value'])), origin=DERIVED_ORIGIN,
                        data_reference=f'derived at the fit of workflow {workflow_name}, step '
                                       f'{record["from_step"]} ({today})')
        else:
            how = 'set by hand in' if record.get('origin') else 'calibrated by'
            leaf = pf.calibrated_leaf(leaf, repr(float(record['value'])),
                                      f'{how} workflow {workflow_name}, step '
                                      f'{record["from_step"]} ({today})')
            # a set step's value: origin set_by_hand, with its reason
            leaf.update(_how_set(record))
        if 'sourced' in leaf:
            leaf['sourced'] = 'no'
        pf.set_leaf(doc, place, leaf)
    return pf.write_parameters_file(path or target.file('calibrated_parameters.json'), doc)


def _write_params_for_id_with_thetas(source_path, out_path, thetas, step_id):
    '''The step's own params_for_id with ``theta`` on each modifier entry named in ``thetas``
    (``{entry name: theta}``): where the entry starts and what it is analysed about.'''
    from libcuflynx.utilities import params_for_id_file as pfi
    doc = pfi.read_params_for_id(source_path, f'step "{step_id}": ', keep_text=True)
    entries = [dict(entry, theta=thetas[entry['name']])
               if entry.get('modifies') and entry.get('name') in thetas else entry
               for entry in doc.get('params') or []]
    pfi.write_params_for_id(out_path, dict(doc, params=entries))


def _write_params_for_id_with_priors(source_path, out_path, priors, step_id, model_name):
    '''The step's own params_for_id with a ``uniform`` entry (for the bounds) for each parameter
    a prior is given for; the prior's density itself is added as a joint prior. A parameter the
    step calibrates itself keeps its entry and bounds, its own prior replaced; any other gets
    an entry with the prior's bounds. ``model_name(target)`` names a params_for_id target as
    the step's model does.'''
    from libcuflynx.utilities import params_for_id_file as pfi
    doc = pfi.read_params_for_id(source_path, f'step "{step_id}": ', keep_text=True)
    entries = list(doc.get('params') or [])
    own = [{model_name(t) for t in entry.get('targets') or []} for entry in entries]
    for prior, distribution in priors:
        for par in distribution.parameters:
            names = set(par.model_names())
            overlapping = [j for j, entry_names in enumerate(own) if entry_names & names]
            if overlapping:
                if len(overlapping) > 1 or own[overlapping[0]] != names:
                    raise WorkflowError(
                        f'step "{step_id}": the prior from "{prior.step}" is over '
                        f'{sorted(names)} together, which the step\'s params_for_id calibrates '
                        f'as {[sorted(own[j]) for j in overlapping]}. Group them in one entry '
                        f'as the prior does, or leave them out of the params_for_id.')
                j = overlapping[0]
                entries[j] = {k: v for k, v in entries[j].items() if k != 'prior_params'}
                entries[j]['prior'] = 'uniform'
                continue
            if not (np.isfinite(par.min) and np.isfinite(par.max)):
                raise WorkflowError(f'step "{step_id}": the prior from "{prior.step}" over '
                                    f'{par.model_names()} has no finite bounds.')
            entries.append({'targets': [pfi.target_name(v, p) for v, p in par.targets],
                            'min': par.min, 'max': par.max,
                            'name_for_plotting': par.model_names()[0], 'prior': 'uniform'})
    pfi.write_params_for_id(out_path, dict(doc, params=entries))


# --------------------------------------------------------------------------------------------
# the public entry points
# --------------------------------------------------------------------------------------------

#: What a run refused the target model's folder can do instead.
TARGET_INSTEAD = 'Run into another output directory.'


def _folders_in_the_way(workflow, output_dir, steps=None):
    """The folders of ``output_dir`` a run of ``workflow`` would clear but may not, because no
    run made them (:mod:`run_folders`): the folders of ``steps`` (default every step) and the
    target model's, which every run makes again, as ``{folder, step, message}`` (``step`` None
    for the target), ``message`` what the run stops with."""
    found, seen = [], set()
    folders = [(s.id.partition(PART_SEP)[0], run_folders.step_made_by_old_run)
               for s in (workflow.topological_order() if steps is None else steps)]
    for name, old_sign in folders + [(TARGET_DIR, run_folders.target_made_by_old_run)]:
        path = os.path.join(output_dir, name)
        reason = None if name in seen else run_folders.why_not_cleared(path, old_sign)
        seen.add(name)
        if reason:
            target = name == TARGET_DIR
            found.append({'folder': path, 'step': None if target else name,
                          'message': run_folders.refusal(path, 'the target model', reason,
                                                         TARGET_INSTEAD) if target
                          else run_folders.refusal(path, f'step "{name}"', reason)})
    return found


def plan_workflow(source, module_library_dirs=None, output_dir=None):
    '''What running the workflow would do, without running anything: the order, each step's
    files, where its values land in the target, and what it is given by earlier steps.
    ``target_overlap`` is the message a run of every step would refuse the workflow with when
    steps that do not take from each other give the target one parameter (also a UserWarning
    here), else None. A step's ``overwritten_by`` lists the parameters it gives that a later
    step replaces (``overwrites.overwrites``); ``value_differences`` the parameters two steps
    on one serial path use with different values (``overwrites.value_differences``, also a
    UserWarning here). ``folders_in_the_way`` lists the folders of ``output_dir`` a run would
    have to clear but may not, as :func:`_folders_in_the_way` (each also a UserWarning here);
    a run stops on them before it writes anything. Without ``output_dir`` nothing is checked
    and the list is empty, as the run may go anywhere.'''
    workflow = source if hasattr(source, 'steps') else load_workflow(source, module_library_dirs)
    resolved = resolve_workflow(workflow)
    in_the_way = _folders_in_the_way(workflow, os.path.abspath(output_dir)) \
        if output_dir else []
    for folder in in_the_way:
        warnings.warn(folder['message'], UserWarning, stacklevel=2)
    replaced = overwrites.overwrites(resolved)
    differences = overwrites.value_differences(resolved, resolved.library_inputs)
    problem = overwrites.value_differences_problem(workflow.name, differences)
    if problem:
        warnings.warn(problem, UserWarning, stacklevel=2)
    steps = []
    for step in workflow.topological_order():
        rs = resolved.steps[step.id]
        fixed = []
        for source_id in step.fixed_from:
            vessel_of = resolved.map_between(source_id, step.id)
            subset = step.fixed_parameters.get(source_id)
            for p in resolved.steps[source_id].parameters:
                if subset is not None and p.model_name not in subset:
                    continue
                vessel = vessel_of(p.vessel)
                fixed.append({'from_step': source_id, 'model_name': p.model_name,
                              'in_step': naming.model_name(vessel, p.param) if vessel else None})
        gives = [{'model_name': p.model_name,
                  'target_model_name': rs.target_model_name(p),
                  'target_parameterisation_name': rs.target_parameterisation_name(p)}
                 for p in rs.parameters]
        entry = {
            'id': step.id, 'kind': step.kind,
            'model': step.model.as_dict() if step.model is not None else None,
            'place': rs.place if step.model is not None else '',
            'depends_on': list(step.depends_on),
            'obs_data': rs.obs_data_path,
            'params_for_id': step.params_for_id,
            'calibrates': gives if step.kind in ('calibration', 'shared_fit') else [],
            'estimates': gives if step.kind == 'uq' else [],
            'sets': gives if step.kind == 'set' else [],
            'fixed_from': fixed,
            'priors_from': [p.as_dict() for p in step.priors_from],
            'store_distribution': step.store_distribution,
            'settings': (workflow.step_settings(step)
                         if step.model is not None or step.kind == 'shared_fit' else {}),
            'overwritten_by': replaced.get(step.id, []),
        }
        if step.kind == 'combine':
            entry['combine_from'] = list(step.combine_from)
            entry['combine'] = dict(step.combine, gives=[
                {'target_model_name': rs.target_model_name(p),
                 'target_parameterisation_name': rs.target_parameterisation_name(p)}
                for p in rs.parameters])
        if step.kind == 'shared_fit':
            entry['parts'] = [{'id': part.part_id, 'model': part.model.as_dict(),
                               'place': resolved.steps[part.id].place,
                               'obs_data': resolved.steps[part.id].obs_data_path,
                               'params_for_id': part.params_for_id} for part in step.parts]
            entry['tie'] = [list(group) for group in step.tie]
        for key in ('emulator_from', 'emulator_dir', 'result_from', 'start_from',
                    'sensitivity_from', 'params_for_id_from'):
            if getattr(step, key):
                entry[key] = getattr(step, key)
        if rs.selection is not None:
            # what the selection runs as: its library module at one instance, or the cut array
            entry['selection'] = (
                {'runs_as': 'library_module', 'module': rs.selection.model.as_dict(),
                 'place': rs.selection.vessel} if rs.selection.vessel else
                {'runs_as': 'module_array',
                 'records': [r['name'] for r in rs.selection.model.records]})
        if step.kind == 'reduction':
            entry['reduction'] = dict(step.reduction)
        if step.kind == 'set':
            entry['set'] = [dict(e, target_model_name=rs.target_model_name(p))
                            for e, p in zip(step.set_values, rs.parameters)]
            entry['set'] += [dict(e) for e in step.set_thetas]
        if step.kind in SWEEP_KINDS:
            entry['sweep'] = copy.deepcopy(step.sweep)
        if step.kind == 'figure':
            entry['figure'] = copy.deepcopy(step.figure)
        steps.append(entry)
    return {'workflow_name': workflow.name, 'target': workflow.target.as_dict(),
            'target_parameters': resolved.target.parameters_path,
            'target_values': _target_values(resolved.target, steps,
                                            resolved.library_inputs, resolved),
            'module_library_dirs': workflow.module_library_dirs, 'steps': steps,
            'target_overlap': resolved.target_overlap, 'value_differences': differences,
            'folders_in_the_way': in_the_way}


def _target_values(target, steps, library_inputs=None, resolved=None):
    '''Every parameter of the target (a resolve.Resolved* target) before any step runs, as
    ``plan_workflow`` gives it: ``{name, value, units, origin, data_reference, reason, source,
    used_by, in_target, calibrated_by, estimated_by, set_by, derivation, constant_of}`` in its
    parameters file's order, then the values a module array takes from its module library
    (:func:`_library_rows`; with ``resolved``, the ResolvedWorkflow, only those some model of the
    workflow uses, :func:`_users`), or a CellML or external model's constants, that file does
    not set.
    ``name`` is as the parameters file writes it (``aortic_root/C``, ``heart/lv/E``; a library module's ``C``, ``lv/E``, ``global/R``; a CellML model's
    ``component/variable``). ``origin`` is the one the file that sets the value records
    (``parameters_file.ORIGINS``), None where it records none; ``source`` names the library
    parameterisation a value comes from, '' for the target's own. ``calibrated_by`` lists the
    calibration steps (``steps``, the plan's entries) whose values land on it, ``estimated_by``
    the uq steps that estimate its distribution, ``set_by`` the set steps that give it a value
    by hand. ``used_by`` lists, in the run's order, the steps whose model uses the value (a set
    or combine step runs no model), and ``in_target`` says whether the target's model keeps it
    (False: only a step's model uses it, the target's has it from elsewhere, as a port supplies
    a boundary value); both are None where that is not known (no ``resolved``, or a model that
    cannot be generated). ``derivation``
    names the derivation whose output the value is in the generated model (the target's own,
    or a library one as its instance's, ``heart/la_E_A``; :func:`derived_outputs`), None where
    no derivation sets it or the value is kept (calibrated or set by hand). A derivation's own
    parameters (``derivation_<name>/<symbol>``: an obs_data input or a fixed constant of an
    embedded derivation) are listed too, after the rest when the file does not hold them;
    ``constant_of`` names their derivation, None for every other row. One the file does not
    hold has its derivation model's value (origin from its ``fixed_constants`` entry) or, read
    from obs_data, the value None (each step's obs_data gives its own) and origin measured.'''
    from libcuflynx.derivations.embed import derived_outputs, plan_embedding
    from libcuflynx.utilities import parameters_file as pf
    from libcuflynx.utilities.parameter_names import model_name
    from libcuflynx.utilities.parameterisations import SOURCE_ROW_KEY

    by = {'calibrates': {}, 'estimates': {}, 'sets': {}}
    for step in steps:
        for key, names in by.items():
            for p in step.get(key, []):
                names.setdefault(model_name(p['target_parameterisation_name']), []) \
                    .append(step['id'])
    path = target.parameters_path
    rows = (pf.read_parameter_rows(path, kind=pf.MODULE if target.kind == 'library' else pf.MODEL)
            if path and os.path.isfile(path) else [])
    constants = getattr(target, 'constants', None) or {
        name: {'value': value} for name, value in (getattr(target, 'parameters', None) or {}).items()}
    named = {row['variable_name'] for row in rows}
    rows += [{'variable_name': name, 'value': c.get('value'), 'units': c.get('units', '')}
             for name, c in constants.items() if name not in named]
    users, kept = _users(resolved) if resolved is not None else (None, None)
    library = []
    if target.kind == 'array':
        named = {model_name(row['variable_name']) for row in rows}
        library_rows, library = _library_rows(target, library_inputs)
        rows += [row for row in library_rows
                 if model_name(row['variable_name']) not in named
                 and (users is None or model_name(row['variable_name']) in users
                      or model_name(row['variable_name']) in kept)]
    derived, own = {}, {}
    if path and os.path.isfile(path):
        try:
            derived = derived_outputs(path, library)
            plan = plan_embedding(path, library=library, require_obs=False)
        except (OSError, ValueError) as exc:
            warnings.warn(f'the derivations of {path} are not listed: {exc}', UserWarning,
                          stacklevel=2)
            plan = None
        if plan is not None:
            own = plan.own
            named = {model_name(row['variable_name']) for row in rows}
            rows += [dict(row, variable_name=plan.file_names[row['variable_name']])
                     for row in plan.rows if row['variable_name'] not in named]
    values = []
    for row in rows:
        name = model_name(row['variable_name'])
        try:
            value = float(row.get('value'))
        except (TypeError, ValueError):
            value = row.get('value')
        origin = row.get('origin')
        values.append({'name': row['variable_name'], 'value': value,
                       'units': row.get('units') or '',
                       'origin': origin if origin in pf.ORIGINS else None,
                       'data_reference': row.get('data_reference') or '',
                       'reason': row.get('reason') or '',
                       'source': row.get(SOURCE_ROW_KEY) or '',
                       'used_by': None if users is None else users.get(name, []),
                       'in_target': None if kept is None else name in kept,
                       'calibrated_by': by['calibrates'].get(name, []),
                       'estimated_by': by['estimates'].get(name, []),
                       'set_by': by['sets'].get(name, []),
                       'derivation': derived.get(name),
                       'constant_of': own.get(name)})
    return values


def _library_rows(target, library_inputs):
    '''The rows a module-array target takes from its module library (its supermodules' and
    records' parameterisations, as generation merges them in), each as its leaf, with
    ``variable_name`` as the target's parameters file would write it: ``<vessel>/<variable>``,
    a supermodule instance's ``<instance>/<sub>/<variable>``, a global by its name. A module
    name ends with its vessel (``{var}_{vessel}``); the longest vessel of the array that the
    name ends with is taken. Returns ``(rows, sources)``, ``sources`` the library's derivations
    (:func:`~libcuflynx.derivations.embed.library_sources`). A library that cannot be read gives
    none, with a warning.'''
    from libcuflynx.derivations.embed import library_sources
    from libcuflynx.utilities.config_schemas import (load_expanded_vessel_records,
                                                     read_module_array_records)
    from libcuflynx.utilities.module_library import ModuleSources
    from libcuflynx.utilities.parameter_names import LEVEL_SEPARATOR, SEPARATOR
    sources = ModuleSources(dict(library_inputs or {}))
    try:
        array = target.model.module_array
        records, rows = load_expanded_vessel_records(
            array, sources.supermodule_registry(), sources.component_registry(),
            target.parameters_path)
        library = library_sources(read_module_array_records(array), records,
                                  sources.supermodule_registry(), sources.component_registry(),
                                  array)
    except (OSError, ValueError) as exc:
        warnings.warn(f'the values {target.model.module_array} takes from its module library '
                      f'are not listed: {exc}', UserWarning, stacklevel=2)
        return [], []
    vessels = sorted((r['name'] for r in records), key=len, reverse=True)
    out = []
    for row in rows:
        name = row['variable_name']
        vessel = next((v for v in vessels
                       if name.endswith('_' + v) and len(name) > len(v) + 1), None)
        if vessel is not None:
            name = (vessel.replace(LEVEL_SEPARATOR, SEPARATOR) + SEPARATOR
                    + name[:-len(vessel) - 1])
        out.append(dict(row, variable_name=name))
    return out, library


#: :func:`_kept_names` by the files that decide them (``_kept_key``)
_KEPT_NAMES = {}


def _users(resolved):
    '''``(users, kept)`` for ``resolved`` (a ResolvedWorkflow), each name as a target row's
    model name (``q_C``, a global by its name; ``parameter_names.model_name``): ``users`` maps
    the name of each value some step's model uses to those steps, in the run's order; ``kept``
    is the set of names the target's model uses. A module array's or library model's names are
    read from it as generated, so a boundary value a port connection supplies is used only where
    a model leaves the port unconnected; a CellML or external model uses each of its constants.
    A set or combine step runs no model; a shared fit step runs its parts'. ``(None, None)``, with a warning, when a model cannot
    be generated.'''
    try:
        users = {}
        for step in resolved.workflow.topological_order():
            # a shared fit step uses its parts' models
            for model_step in step.parts or [step]:
                rs = resolved.steps[model_step.id]
                if rs.model is None or step.kind in ('set', 'combine'):
                    continue
                for name in _model_names(resolved, rs.model, rs.to_target,
                                         _kept_names(resolved, rs)
                                         if rs.model.kind in ('array', 'library') else None):
                    users.setdefault(name, []).append(step.id)
        target = resolved.target
        kept = _model_names(resolved, target, lambda vessel: vessel,
                            _kept_names(resolved, None)
                            if target.kind in ('array', 'library') else None)
        return users, kept
    except Exception as exc:
        warnings.warn(f'which values the workflow\'s models use is not known, so every value '
                      f'the target takes from its module library is listed: {exc}', UserWarning,
                      stacklevel=3)
        return None, None


def _model_names(resolved, model, to_target, generated):
    '''The values ``model`` (a resolved model) uses, as target row model names: ``generated``,
    the names it has generated (``{param}_{vessel}``), or for a CellML or external model (None)
    its constants. ``to_target`` maps its vessels to the target's.'''
    from libcuflynx.utilities.parameter_names import model_name
    target = resolved.target

    def row(vessel, param):
        if target.kind == 'library':
            return model_name(naming.parameterisation_name(vessel, param, target.paths))
        return model_name(naming.host_row_name(vessel, param))

    names = set()
    if generated is None:
        for name in model.parameters:
            component, _, variable = name.partition('/')
            if to_target(component) is not None:
                names.add(row(to_target(component), variable))
        return frozenset(names)
    vessels = sorted(model.vessels, key=len, reverse=True)
    for name in generated:
        vessel = next((v for v in vessels
                       if name.endswith('_' + v) and len(name) > len(v) + 1), None)
        if vessel is None:
            names.add(name)      # a global
        elif to_target(vessel) is not None:
            names.add(row(to_target(vessel), name[:-len(vessel) - 1]))
    return frozenset(names)


def _kept_key(resolved, rs):
    model = resolved.target.model if rs is None else rs.model.model
    # not the step's protocol: it gives values, never another parameter, so a step running the
    # target's model shares the target's names
    files = [getattr(model, key, None) for key in ('module_array', 'parameters')]
    files += resolved.module_configs()
    return (json.dumps(model.as_dict(), sort_keys=True, default=str),
            json.dumps(getattr(model, 'records', None), sort_keys=True, default=str),
            json.dumps(rs.selection.instance_values if rs is not None and rs.selection else None,
                       sort_keys=True, default=str),
            tuple((f, os.path.getmtime(f)) for f in files if f and os.path.isfile(f)))


def _kept_names(resolved, rs):
    '''The model names of the parameters the target's model (``rs`` None) or step ``rs``'s
    keeps, as its model names them: generated as CellML from its base rows and protocol, not
    validated, once per state of the files that decide them (the target's, once a step on the
    same model has given them).'''
    from libcuflynx.utilities.parameter_names import model_name
    key = _kept_key(resolved, rs)
    if key not in _KEPT_NAMES:
        inputs = dict(resolved.library_inputs, validate_generated_model=False)
        # not silenced by swapping sys.stdout: servers plan in several threads at once, and a
        # swap restores another thread's stream after it has closed (#867)
        with tempfile.TemporaryDirectory() as work_dir:
            generated = (_generate_target(resolved, work_dir, inputs) if rs is None else
                         generate_step_model(rs, work_dir, rs.step.file_name, rs.base_rows,
                                             rs.obs_data_path, inputs, {'model_type': 'cellml'}))
            _KEPT_NAMES[key] = frozenset(
                model_name(r['variable_name'])
                for r in read_parameter_rows(generated['parameters_path']))
    return _KEPT_NAMES[key]


def _generate_target(resolved, work_dir, inputs):
    '''The target's model generated in ``work_dir``; where a derivation reads an input from
    obs_data, with the first step's obs_data that gives it (an input gives a value, never a
    name).'''
    paths = [None] + list(dict.fromkeys(rs.obs_data_path for rs in resolved.steps.values()
                                        if rs.obs_data_path))
    for i, path in enumerate(paths):
        try:
            return generate_model(resolved.target.model, os.path.join(work_dir, str(i)),
                                  TARGET_PREFIX, library_inputs=inputs, obs_data_path=path)
        except CAInputError:
            if path == paths[-1]:
                raise


def _write_trace_plots(output_dir, steps):
    '''Draw the trace plots of each calibration step in ``steps`` that finished
    (``figures.write_trace_plots``); a plot that cannot be drawn is a warning, not a failed run.
    A calibration on an emulator simulates no traces, so it has none.'''
    for step in steps:
        if step.kind != 'calibration' or step.emulator_from or step.emulator_dir:
            continue
        try:
            figures.write_trace_plots(output_dir, step.id)
        except Exception as exc:
            warnings.warn(f'step "{step.id}": its trace plots were not drawn: {exc}')


def run_calibration_workflow(source, *, output_dir=None, module_library_dirs=None,
                             from_step=None, only=None, stale_only=False, dry_run=False,
                             write_calibrated=False, trace_plots=True, progress=None,
                             comm=None):
    '''Run the calibration workflow ``source`` (a calibration_workflow.json path or its dict).

    Args:
        output_dir: where the run goes (default ``workflow_output/<workflow_name>`` beside
            the workflow file; under the working directory for a workflow given as a dict).
        module_library_dirs: module libraries, added to the file's own.
        from_step: run this step and every step after it in the order; earlier steps' results
            are reused from ``output_dir`` (an error if missing, or if their obs_data,
            params_for_id or parameters changed since).
        only: run just this step, reusing the results it depends on.
        stale_only: without ``from_step`` and ``only``, run just the steps that have not run
            or are stale (:func:`workflow_status`), keeping the results that are current.
        dry_run: resolve and check everything, run nothing; returns :func:`plan_workflow`.
        write_calibrated: write the merged set as the target parameterisation's
            ``<parameterisation>_calibrated_parameters.json`` (complete runs only).
        trace_plots: draw the trace plots of each calibration step it ran. False leaves the
            calibration steps with their data and no figure, for a caller that draws its own;
            ``figures.write_trace_plots`` draws them later from the finished run.
        progress: ``callable(event_dict)``, called on rank 0 with ``event`` in
            ``workflow_started``, ``step_started``, ``step_finished``, ``step_failed``,
            ``step_skipped`` (with ``has_result``, and ``current`` True for a step
            ``stale_only`` left alone or a figure step that is up to date),
            ``workflow_finished``.
        comm: an MPI communicator (default COMM_WORLD, or a one-rank stand-in).

    Returns the workflow_result dict (also written as ``workflow_result.json``).
    '''
    workflow = load_workflow(source, module_library_dirs)
    if from_step and only:
        raise WorkflowError('give from_step or only, not both.')
    for name in (from_step, only):
        if name:
            workflow.step(name)  # raises for an unknown id
    if dry_run:
        return plan_workflow(workflow, output_dir=output_dir or default_output_dir(workflow))

    comm = _get_comm(comm)
    # Steps that do not take from each other giving the target one parameter are refused where
    # the target is merged for use: a run of more than one step, an on_target sweep, the
    # calibrated parameters. A run of one other step goes through with a warning, so a second
    # calibration can be run before the combine step that settles it is added.
    target_overlap = 'warn' if only and not workflow.step(only).on_target \
        and not write_calibrated else 'error'
    resolved = resolve_workflow(workflow, target_overlap=target_overlap)
    output_dir = os.path.abspath(output_dir or default_output_dir(workflow))
    run = _Run(resolved, output_dir, comm, progress)
    run.target_overlap = target_overlap
    order = workflow.topological_order()
    if only:
        to_run = [workflow.step(only)]
    elif from_step:
        ids = [s.id for s in order]
        to_run = order[ids.index(from_step):]
    elif stale_only:
        status = run.on_root(lambda: _steps_status(run))
        to_run = [s for s in order
                  if status[s.id]['status'] != 'done' or status[s.id]['stale']]
    else:
        to_run = order
    figure_steps = [s for s in order if s.kind == 'figure']
    forced = [s for s in figure_steps if s.id == only]
    to_run = [s for s in to_run if s.kind != 'figure']

    # only the folders this run clears: its steps', its figure steps' and the target's
    in_the_way = run.on_root(
        lambda: _folders_in_the_way(workflow, output_dir, to_run + figure_steps))
    if in_the_way:
        raise WorkflowError(' '.join(folder['message'] for folder in in_the_way))

    def start():
        os.makedirs(output_dir, exist_ok=True)
        snapshot = os.path.join(output_dir, WORKFLOW_FILE_NAME)
        if workflow.path:
            shutil.copyfile(workflow.path, snapshot)
        else:
            _write_json(snapshot, workflow.raw)
    run.on_root(start)
    run.record_study(order)
    run.emit('workflow_started', order=[s.id for s in order],
             running=[s.id for s in to_run + forced], output_dir=output_dir)
    for step in order:
        if step not in to_run and step not in figure_steps:
            has_result = run.on_root(
                lambda: (run.step_result(step.id) or {}).get('status') == 'done')
            run.emit('step_skipped', step=step.id, has_result=has_result,
                     current=bool(stale_only and not from_step and not only))
    for index, step in enumerate(to_run):
        try:
            run.run_step(step, index, len(to_run))
        except Exception as exc:
            run.emit('step_failed', step=step.id, index=index, total=len(to_run),
                     error=str(exc))
            run.record_study(order, failed=step.id)
            raise
        run.record_study(order)
    figure_error = None
    for index, step in enumerate(figure_steps):
        if step not in forced and not run.on_root(lambda step=step: run.figure_due(step)):
            run.emit('step_skipped', step=step.id)
            continue
        try:
            run.run_step(step, index, len(figure_steps))
        except Exception as exc:
            run.emit('step_failed', step=step.id, index=index, total=len(figure_steps),
                     error=str(exc))
            run.record_study(order, failed=step.id)
            figure_error = figure_error or exc
            continue
        run.record_study(order)
    if trace_plots:
        run.on_root(lambda: _write_trace_plots(output_dir, to_run))
    result = run.on_root(lambda: run.merge(order, write_calibrated=write_calibrated))
    run.record_study(order, workflow_result=result)
    run.on_root(run.write_provenance)
    run.emit('workflow_finished', complete=result['complete'], output_dir=output_dir)
    if figure_error is not None:
        raise figure_error
    return result


def workflow_status(source, output_dir, module_library_dirs=None):
    """Where each step of a workflow stands in ``output_dir``, cheaply (no generation).

    Returns ``{'workflow_name', 'order', 'complete', 'steps': {id: {'status', 'stale',
    'model_changed', 'library_changed', 'best_cost', 'finished', 'point_estimate'}}}`` with
    ``status`` ``'done'`` or ``'not_run'``; ``stale`` is True when the step's model, obs_data,
    params_for_id, parameters or settings changed since it ran, or a step it takes values from
    is stale or was rerun after it. ``model_changed`` says it is stale for its model, or for
    that of a step it takes values from: another model, another place in the target, or a
    change to its file or to a library module it uses (not to a value a library module sets). Such a result gives the
    target nothing. ``library_changed`` says the module library changed; a library holds far
    more than a model uses, so that alone does not make a step stale.
    """
    workflow = source if hasattr(source, 'steps') else load_workflow(source, module_library_dirs)
    resolved = resolve_workflow(workflow)
    steps = _steps_status(_Run(resolved, output_dir, _get_comm(None), None))
    return {'workflow_name': workflow.name, 'order': [s.id for s in workflow.topological_order()],
            'complete': all(v['status'] == 'done' and not v['stale'] for v in steps.values()),
            'steps': steps}


def _steps_status(run):
    '''The ``steps`` of :func:`workflow_status` for the run ``run``.'''
    workflow = run.workflow
    steps = {}
    for step in workflow.topological_order():
        result = run.step_result(step.id)
        done = bool(result) and result.get('status') == 'done'
        stale = library_changed = model_changed = False
        if done:
            changed = run.changed_inputs(step.id, result)
            library_changed = LIBRARY_INPUT in changed
            stale = bool(set(changed) - {LIBRARY_INPUT})
            model_changed = any(key.rpartition(PART_SEP)[2] in MODEL_INPUTS for key in changed)
            for source_id in step.depends_on:
                upstream = steps.get(source_id, {})
                model_changed = model_changed or upstream.get('model_changed', False)
                if upstream.get('stale') or upstream.get('status') != 'done' or \
                        (upstream.get('finished') or '') > (result.get('started') or ''):
                    stale = True
        steps[step.id] = {'status': 'done' if done else 'not_run', 'stale': stale,
                          'model_changed': model_changed, 'library_changed': library_changed,
                          'best_cost': (result or {}).get('best_cost') if done else None,
                          'finished': (result or {}).get('finished') if done else None,
                          'point_estimate': (result or {}).get('point_estimate') if done else None}
    return steps


TARGET_VIEW = 'target'
#: Between a shared fit step's id and one of its parts in a view's name (``step/part``): step ids
#: hold no ``/``.
SHARED_FIT_PART = PART_SEP


def shared_fit_part_view(shared_fit_id, part_id):
    '''The view of part ``part_id`` of shared fit step ``shared_fit_id``: its own model, with the values
    the shared fit gave it.'''
    return f'{shared_fit_id}{SHARED_FIT_PART}{part_id}'


def _shared_fit_part_result(result, shared_fit, rs):
    '''The shared fit step's ``result`` as its part ``rs`` (a resolved calibration step) sees it:
    the part's values, named in its own model, its best cost and output directory, and the
    shared fit's under ``shared_fit``. A result not done is returned as it is.'''
    if not result or result.get('status') != 'done':
        return result
    part = rs.step.part_id
    info = (result.get('parts') or {}).get(part) or {}
    by_target = {r['target_model_name']: r for r in result.get('calibrated') or []}
    calibrated = []
    for parameter in rs.parameters:
        in_target = CalibratedParameter(rs.to_target(parameter.vessel), parameter.param)
        record = by_target.get(in_target.model_name)
        if record is not None:
            calibrated.append(dict(record, module=parameter.vessel, param=parameter.param,
                                   model_name=parameter.model_name))
    return dict(result, calibrated=calibrated, best_cost=info.get('best_cost'),
                param_id_output_dir=info.get('param_id_output_dir'),
                shared_fit={'step': shared_fit.id, 'part': part, 'best_cost': result.get('best_cost'),
                       'start_cost': info.get('start_cost'),
                       'param_id_output_dir': result.get('param_id_output_dir')})


def workflow_model(source, view, *, output_dir, work_dir, module_library_dirs=None,
                   with_own_results=True, validate=True):
    """Generate the model one tab of a workflow shows, from whatever results exist so far.

    ``view`` is a step id, ``'target'`` for the workflow's target, or ``shared fit/part``
    (:func:`shared_fit_part_view`) for a part of a shared fit step: the part's model, fixed as its own
    view is, with the values the shared fit gave it, its result the shared fit step's as the part
    sees it (``shared_fit`` names the shared fit's). A step's model gets
    the values its ``fixed_from`` and ``result_from`` steps calibrated (those that have run
    into ``output_dir``) and, with ``with_own_results``, its own calibrated values once it has
    run. The target
    gets every calibrated value there is, mapped into its naming. Nothing is calibrated, and
    nothing in ``output_dir`` is written but the model, under ``work_dir`` (which may be
    ``<output_dir>/models``, :data:`MODELS_DIR`, a folder no step's output can have).

    ``validate=False`` skips the trial run generation ends with (a Myokit compile, about half
    the time of a view), for a caller that compiles or runs the model itself straight after.
    A model with parameters left unset is still refused.

    Returns ``{view, kind ('step' or 'target'), target, submodule_path, model_path,
    flat_model_path (one self-contained CellML file), parameters_path, obs_data_path, params_for_id_path, fixed, calibrated, waiting_for,
    stale, result, param_id_output_dir}``. ``fixed`` lists the values given by earlier
    steps, but not ``result_from``'s values of the parameters the step analyses; ``calibrated``
    the view's own (for the target, the merged set: each value from the last step that set it,
    with ``origin`` and ``reason`` when it was set by hand); ``waiting_for``
    the steps whose results it should have but that have not run (for the target, those that
    give it values); ``stale`` those whose
    inputs changed since they ran. obs_data / params_for_id are None when the parameterisation has
    none (a target with no step of its own). For the target, ``step_id``, its obs_data,
    params_for_id, ``result`` and ``param_id_output_dir`` are those of the last calibration on the
    target that has run, or of the last one when none has.
    """
    workflow = source if hasattr(source, 'steps') else load_workflow(source, module_library_dirs)
    resolved = resolve_workflow(workflow)
    run = _Run(resolved, output_dir, _get_comm(None), None)
    waiting, stale = [], []
    library_inputs = dict(resolved.library_inputs)
    if not validate:
        library_inputs['validate_generated_model'] = False

    def available(step_id):
        result = run.step_result(step_id)
        if result is None or result.get('status') != 'done':
            waiting.append(step_id)
            return None
        if set(run.changed_inputs(step_id, result)) - {LIBRARY_INPUT}:
            stale.append(step_id)
        return result

    # overrides: {host parameters file name: (record, step id)}
    overrides, fixed, calibrated, base_rows = {}, [], [], []
    if view == TARGET_VIEW:
        kind, model = 'target', workflow.target
        latest, derived = {}, {}
        status = _steps_status(run)
        # only steps that give the target values: a sweep or a point step not run is not awaited
        for step in workflow.topological_order():
            if step.kind not in TARGET_SOURCE_KINDS or step.point:
                continue
            result = available(step.id)
            if status[step.id]['model_changed']:
                continue
            for record in target_values(step, result) if result else []:
                latest[record['target_model_name']] = (record, step.id)
            for record in (result or {}).get('derived', []):
                derived[record['target_model_name']] = (dict(record, origin=DERIVED_ORIGIN), step.id)
        # as merge(): what the derivations gave, under every calibrated or set value
        latest = {**derived, **latest}
        overrides = {rec['target_host_name']: (rec, sid) for rec, sid in latest.values()}
        calibrated = [{'model_name': name, 'value': rec['value'], 'units': rec.get('units', ''),
                       'from_step': sid, **_how_set(rec)}
                      for name, (rec, sid) in sorted(latest.items())]
        # the inputs and results shown beside the merged values are those of the last
        # calibration on the target that has run (else the last one), as a later step wins
        # every value the steps share
        on_target = [s for s in workflow.topological_order()
                     if s.model == workflow.target and s.kind == 'calibration']
        ran = [s for s in on_target if (run.step_result(s.id) or {}).get('status') == 'done']
        own_step = (ran or on_target or [None])[-1]
        place = ''
        own_result = run.step_result(own_step.id) if own_step else None
    else:
        step_id, _, part_id = view.partition(SHARED_FIT_PART)
        step = workflow.step(step_id)
        shared_fit = None
        if step.kind == 'shared_fit':
            if part_id not in [part.part_id for part in step.parts]:
                raise WorkflowError(
                    f'step "{step.id}" is a shared fit step: view one of its parts, '
                    f'{[shared_fit_part_view(step.id, p.part_id) for p in step.parts]}.')
            shared_fit, step = step, workflow.step(view)
        elif part_id:
            raise WorkflowError(f'step "{step.id}" is not a shared fit step, so it has no parts.')
        if step.model is None:
            raise WorkflowError(f'step "{step.id}" is a {step.kind} step, which has no model.')
        kind, model = 'step', step.model
        rs = resolved.steps[step.id]
        place = rs.place
        base_rows = rs.base_rows
        # as the run gives them (_Run._prepare): result_from's values of the step's own
        # parameters are the point it analyses, in its model but not listed as fixed
        own = set()
        if step.result_from and step.params_for_id:
            own = run.own_parameters(step, step.params_for_id)
        for source_id in step.fixed_from + ([step.result_from] if step.result_from else []):
            result = available(source_id)
            if result is None:
                continue
            vessel_of = resolved.map_between(source_id, step.id)
            records = passed_values(result)
            if source_id in step.fixed_parameters:
                records = [r for r in given_values(result)
                           if r['model_name'] in step.fixed_parameters[source_id]]
            for record in records:
                vessel = vessel_of(record['module'])
                if vessel is None:
                    continue
                name = naming.model_name(vessel, record['param'])
                origin = record.get('from_step', source_id)
                derived = {'origin': DERIVED_ORIGIN} if is_derived(record) else {}
                host_name = naming.host_row_name(vessel, record['param'])
                if yields_to(record, overrides.get(host_name, (None,))[0]):
                    continue
                overrides[host_name] = ({'value': record['value'],
                                         'units': record.get('units', ''), **derived}, origin)
                if source_id == step.result_from and name in own:
                    continue
                fixed = [f for f in fixed if f['model_name'] != name]
                fixed.append({'model_name': name, 'value': record['value'],
                              'units': record.get('units', ''), 'from_step': origin, **derived})
        own_step = step
        if shared_fit is None:
            own_result = run.step_result(step.id)
        else:
            available(shared_fit.id)
            own_result = _shared_fit_part_result(run.step_result(shared_fit.id), shared_fit, rs)
        valued_by = step.id if shared_fit is None else shared_fit.id
        if own_result and own_result.get('status') == 'done':
            calibrated = [{'model_name': r['model_name'], 'value': r['value'],
                           'units': r.get('units', ''), 'from_step': valued_by}
                          for r in own_result['calibrated']]
            if with_own_results:
                for r, record in zip(own_result['calibrated'], calibrated):
                    overrides.setdefault(naming.host_row_name(r['module'], r['param']),
                                         (record, valued_by))
    rows = [{'variable_name': name, 'units': rec.get('units', ''),
             'value': repr(float(rec['value'])),
             'data_reference': f'calibration workflow {workflow.name}, step {sid}',
             **({'origin': DERIVED_ORIGIN} if is_derived(rec) else {})}
            for name, (rec, sid) in sorted(overrides.items())]
    # a shared fit part's view is a folder and a file name of its own, not one in its shared fit step's
    view_name = view.replace(SHARED_FIT_PART, '__')
    view_dir = os.path.join(os.path.abspath(work_dir), view_name)
    # a view folder is a run's only by its marker: its place proves nothing
    reason = run_folders.fresh(view_dir, run_folders.no_old_sign)
    if reason:
        raise WorkflowError(run_folders.refusal(
            view_dir, f'the model of view "{view}"', reason,
            'Generate the view into another work_dir.'))
    settings = workflow.step_settings(own_step) if kind == 'step' else workflow.settings
    has_own = own_step is not None
    obs_data = own_step.obs_data if has_own else None
    params_for_id = run.params_for_id_of(own_step) if has_own else None
    if kind == 'step':
        if rs.renames_inputs and os.path.isfile(params_for_id):
            obs_data, params_for_id = write_step_inputs(view_dir, own_step, params_for_id,
                                                        rs.vessel_map, resolved.target.vessels)
        generated = generate_step_model(rs, view_dir, view_name, under(base_rows, rows), obs_data,
                                        library_inputs, settings)
    else:
        generated = generate_model(
            model, view_dir, view_name, rows, library_inputs=library_inputs,
            model_type=settings.get('model_type', STEP_DEFAULTS['model_type']),
            solver=settings.get('solver'))
    model_rows = {r['variable_name']: r for r in read_parameter_rows(generated['parameters_path'])}
    fixed = list(in_effect({r['model_name']: r for r in fixed}, generated, model_rows).values())
    calibrated = [dict(r, value=float(model_rows[r['model_name']]['value'])) if is_derived(r) else r
                  for r in calibrated if not is_derived(r) or r['model_name'] in model_rows]
    if has_factors(obs_data):
        # resolved against the view's model, as a run resolves them against the step's
        resolved_obs = step_input_paths(view_dir, own_step)[0]
        os.makedirs(os.path.dirname(resolved_obs), exist_ok=True)
        resolve_factors(obs_data, resolved_obs, model_rows,
                        {v['model_name']: v for v in fixed + calibrated}, {}, f'view "{view}"')
        obs_data = resolved_obs

    def existing(path):
        return path if path and os.path.isfile(path) else None

    return {
        'view': view, 'kind': kind, 'model': model.as_dict(),
        'step_id': own_step.id if has_own else None,
        'place': place,
        'model_path': generated['model_path'],
        'flat_model_path': generated['flat_model_path'],
        'parameters_path': generated['parameters_path'],
        'obs_data_path': existing(obs_data),
        'params_for_id_path': existing(params_for_id),
        'fixed': fixed, 'calibrated': calibrated,
        'waiting_for': sorted(set(waiting)), 'stale': sorted(set(stale)),
        'result': own_result,
        'param_id_output_dir': (own_result or {}).get('param_id_output_dir'),
        'shared_fit': (own_result or {}).get('shared_fit') if kind == 'step' and shared_fit else None,
    }


def load_workflow_run(output_dir):
    '''A workflow run read back from ``output_dir``: ``{'workflow': dict, 'result': dict or
    None, 'steps': {step id: step_result or None}}`` -- a partial run has some steps None.'''
    output_dir = os.path.abspath(output_dir)
    snapshot = os.path.join(output_dir, WORKFLOW_FILE_NAME)
    if not os.path.isfile(snapshot):
        raise WorkflowError(f'{output_dir} is not a calibration workflow run (no '
                            f'{WORKFLOW_FILE_NAME}).')
    raw = _read_json(snapshot)
    refuse_older_step_keys(raw, snapshot)
    result_path = os.path.join(output_dir, WORKFLOW_RESULT)
    has_result = os.path.isfile(result_path)
    # inputs outside the run directory (the workflow file, obs_data, params_for_id) are read
    # where a study moved or copied whole has them now, when they are there. Each step's move
    # comes from the folder its own step_result was written in: a step run after the move
    # rewrites workflow_result.json, but leaves the earlier steps' records as they were.
    moves = [_study_move(_read_json(result_path).get('output_dir'), output_dir)] \
        if has_result else []
    steps = {}
    for step in raw.get('steps', []):
        step_dir = os.path.join(output_dir, step.get('id', ''))
        path = os.path.join(step_dir, STEP_RESULT)
        if not os.path.isfile(path):
            steps[step.get('id')] = None
            continue
        was, now = _study_move(_step_written_in(_read_json(path)), step_dir)
        moves.append((was, now))
        steps[step.get('id')] = _move_paths(read_step_result(path), was, now, True)
    result = read_workflow_result(result_path) if has_result else None
    if result is not None:
        for was, now in dict.fromkeys(moves):
            result = _move_paths(result, was, now, True)
    return {'output_dir': output_dir, 'workflow': raw, 'result': result, 'steps': steps}
