'''
Packing a calibration workflow: every file it needs to run, and none of its results, in one
directory, so the workflow can be run again anywhere (CUFLynx zips it into an OMEX archive).

Layout of the packed directory::

    calibration_workflow.json     the workflow, its paths rewritten to the files below (with
                                  ``/`` on every system, so a pack opens anywhere)
    inputs/<step_id>/             each step's obs_data, params_for_id, and module array with
                                  its parameters file (a file several steps share is packed
                                  once, under the first), and the parameters file's
                                  <name>_derivations.json with the CellML and Python files it
                                  reads, at their paths relative to it; and the emulator
                                  directory it names (emulator_dir)
    inputs/_target/               the target's module array and parameters file, with its
                                  variable_mapping.csv if it has one; or, for an external
                                  model, the .py and every file beside it; or, for a CellML
                                  model, the CellML, the files it imports at their paths
                                  relative to it, and its parameters file
    modules/                      each module version the workflow uses, laid out as in its
                                  library, and every units file of that library
                                  (modules/<n>/ for the n-th of several libraries). A
                                  version's test output is left out: its results/ and plots/
                                  directories and its HTML report
    settings/                     the files and directories its settings name
                                  (external_modules_dir, *_funcs_external_path)
    figures/<step_id>/            a figure step's script and the files it lists, laid out as
                                  they are beside each other

Built-in modules are not packed: they come with libcuflynx.
'''

import copy
import json
import os
import posixpath
import shutil

from libcuflynx.calibration_workflow.resolve import resolve_workflow
from libcuflynx.utilities.paths import forward_slashes
from libcuflynx.utilities.module_library import _is_units_cellml, _list_recursive, walk_library
from libcuflynx.calibration_workflow.spec import (PATH_SETTINGS, WORKFLOW_FILE_NAME,
                                                  load_workflow)

INPUTS_DIR = 'inputs'
MODULES_DIR = 'modules'
SETTINGS_DIR = 'settings'
FIGURES_DIR = 'figures'
TARGET_OWNER = '_target'
#: what a pack writes at the top of its directory
PACKED_NAMES = (WORKFLOW_FILE_NAME, INPUTS_DIR, MODULES_DIR, SETTINGS_DIR)
#: What a module library's tests write into a version directory: directories of this name and
#: files of this suffix, directly in the version directory, are not part of the module.
VERSION_OUTPUT_DIRS = ('results', 'plots')
VERSION_OUTPUT_SUFFIXES = ('.html',)


def _ignore_hidden(directory, names):
    return [n for n in names if n.startswith('.')]


def _slashes(relative):
    '''A name in the pack: with ``/`` on every system.'''
    return forward_slashes(relative, os.sep)


class _Packer:
    def __init__(self, dest_dir):
        self.dest_dir = os.path.abspath(dest_dir)
        self.packed = {}           # realpath of a source -> its path in the pack
        self.files = set()         # paths written, relative to dest_dir
        self.origins = {}          # path written -> realpath of its source

    def file(self, source, owner):
        '''Copy ``source`` into ``inputs/<owner>/`` (once); its path in the pack.'''
        real = os.path.realpath(source)
        if real in self.packed:
            return self.packed[real]
        stem, ext = os.path.splitext(os.path.basename(source))
        relative, n = posixpath.join(INPUTS_DIR, owner, stem + ext), 1
        while relative in self.files:
            n += 1
            relative = posixpath.join(INPUTS_DIR, owner, f'{stem}_{n}{ext}')
        self._copy(source, relative)
        self.packed[real] = relative
        return relative

    def setting(self, source, key):
        '''Copy a settings file or directory into ``settings/<key>/``; its path in the pack.'''
        real = os.path.realpath(source)
        if real in self.packed:
            return self.packed[real]
        relative = posixpath.join(SETTINGS_DIR, key, os.path.basename(os.path.normpath(source)))
        if os.path.isdir(source):
            shutil.copytree(source, os.path.join(self.dest_dir, relative),
                            ignore=_ignore_hidden, dirs_exist_ok=True)
            self.files |= {_slashes(os.path.relpath(os.path.join(root, f), self.dest_dir))
                           for root, _, names in os.walk(os.path.join(self.dest_dir, relative))
                           for f in names}
        else:
            self._copy(source, relative)
        self.packed[real] = relative
        return relative

    def external(self, source):
        '''Copy an external model -- the ``.py`` and every file beside it (not its
        subdirectories, where runs may write), as a model may read data there -- into
        ``inputs/_target/<directory>/``; the ``.py``'s path in the pack. Each file copied is the
        pack's copy of it, so obs_data or a params_for_id beside the model is packed once.'''
        real = os.path.realpath(source)
        if real in self.packed:
            return self.packed[real]
        directory = os.path.dirname(real)
        home = posixpath.join(INPUTS_DIR, TARGET_OWNER, os.path.basename(directory))
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if name.startswith('.') or not os.path.isfile(path):
                continue
            relative = posixpath.join(home, name)
            self._copy(path, relative)
            self.packed.setdefault(os.path.realpath(path), relative)
        return self.packed[real]

    def cellml(self, source):
        '''Copy a CellML model, and the files it imports and its python derivations' files at
        their paths relative to it, into
        ``inputs/_target/`` (a CellML target is every step's model, so it is the pack's one
        CellML model); the CellML's path in the pack.'''
        from libcuflynx.calibration_workflow.cellml_files import cellml_imports
        from libcuflynx.derivations.runtime import python_derivation_files
        real = os.path.realpath(source)
        if real in self.packed:
            return self.packed[real]
        directory = os.path.dirname(real)
        home = posixpath.join(INPUTS_DIR, TARGET_OWNER)
        for path in [real] + cellml_imports(real) + python_derivation_files(real):
            relative = os.path.relpath(path, directory)
            if relative.startswith(os.pardir):
                raise ValueError(f'{source} imports {path}, outside its directory; keep the '
                                 f'files a CellML model imports in its directory or below.')
            relative = posixpath.join(home, _slashes(relative))
            self._copy(path, relative)
            self.packed.setdefault(path, relative)
        return self.packed[real]

    def directory(self, source, owner):
        '''Copy a directory into ``inputs/<owner>/<its name>/`` (once); its path in the
        pack.'''
        real = os.path.realpath(source)
        if real in self.packed:
            return self.packed[real]
        relative = posixpath.join(INPUTS_DIR, owner, os.path.basename(os.path.normpath(source)))
        for path in _visible_files(source):
            self._copy(path, posixpath.join(relative, _slashes(os.path.relpath(path, source))))
        self.packed[real] = relative
        return relative
    def figure(self, step):
        '''Copy a figure step's script and ``files`` into ``figures/<step id>/``, laid out as
        they are beside each other; their paths in the pack, the script first.'''
        sources = [step.figure['script']] + list(step.figure['files'])
        base = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in sources])
        packed = []
        for source in sources:
            relative = posixpath.join(FIGURES_DIR, step.id, _slashes(
                os.path.relpath(os.path.abspath(source), base)))
            self._copy(source, relative)
            self.packed.setdefault(os.path.realpath(source), relative)
            packed.append(relative)
        return packed

    def derivations(self, parameters_source, packed_parameters):
        '''Copy the derivations file beside ``parameters_source``, if there is one, beside its
        packed copy ``packed_parameters`` (derivations.core.copy_derivations).'''
        from libcuflynx.derivations.core import copy_derivations
        copy_derivations(parameters_source, packed_parameters, self._copy)

    def _copy(self, source, relative):
        relative = _slashes(relative)
        real = os.path.realpath(source)
        if self.origins.get(relative, real) != real:
            raise ValueError(f'{source} and {self.origins[relative]} would both be packed as '
                             f'{relative}.')
        self.origins[relative] = real
        destination = os.path.join(self.dest_dir, relative)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copyfile(source, destination)
        self.files.add(relative)


def _library_of(path, library_dirs):
    '''The index of the library directory ``path`` is in, or None.'''
    real = os.path.realpath(path)
    for i, library in enumerate(library_dirs):
        root = os.path.realpath(library)
        if os.path.commonpath([real, root]) == root:
            return i
    return None


def _visible_files(directory, leave_out=()):
    """The visible files of the library folder ``directory``, without the runs' working dirs
    and copies of libraries in it, or the folders ``leave_out`` (``walk_library``): a workflow
    stored in its library would otherwise pack its runs, packs included (#1182)."""
    return [os.path.join(root, n) for root, _, names
            in walk_library(directory, skip_runs=True, leave_out=leave_out)
            for n in sorted(names) if not n.startswith('.')]


def _version_files(version_dir, leave_out=()):
    '''The files of a module version: its visible files without its test output
    (``VERSION_OUTPUT_DIRS``, ``VERSION_OUTPUT_SUFFIXES``).'''
    found = []
    for path in _visible_files(version_dir, leave_out):
        relative = os.path.relpath(path, version_dir)
        top = relative.split(os.sep)[0]
        if top in VERSION_OUTPUT_DIRS and top != relative:
            continue
        if top == relative and relative.endswith(VERSION_OUTPUT_SUFFIXES):
            continue
        found.append(path)
    return found


def module_version_files(config_paths, library_dirs, leave_out=()):
    '''The files that hold the module versions whose config files are ``config_paths``, laid
    out as their libraries ``library_dirs`` lay them out.

    Returns ``(homes, versions, files)``: ``homes`` is where each library goes (``modules``,
    or ``modules/<n>`` for the n-th of several), ``versions`` the version directories, and
    ``files`` ``{path relative to the copy: source file}`` -- every file of each version
    directory but its test output (``_version_files``), and every units file of each library,
    since units are looked up across the whole library. A config outside ``library_dirs`` (a built-in or external_modules_dir
    module) is left out, and so are the folders ``leave_out``. ``pack_workflow`` and the study manifest's ``inputs/system/``
    (``utilities/cuflynx_study.py``) both copy these files.
    '''
    libraries = list(library_dirs or [])
    homes = ([MODULES_DIR] if len(libraries) == 1 else
             [posixpath.join(MODULES_DIR, str(i)) for i in range(len(libraries))])
    versions = set()
    for config in config_paths:
        i = _library_of(config, libraries)
        if i is not None:
            versions.add((i, os.path.dirname(os.path.realpath(config))))
    files, packed_versions = {}, []
    for i, version_dir in sorted(versions):
        relative = posixpath.join(homes[i], _slashes(os.path.relpath(
            version_dir, os.path.realpath(libraries[i]))))
        packed_versions.append(relative)
        for path in _version_files(version_dir, leave_out):
            files[posixpath.join(relative, _slashes(os.path.relpath(path, version_dir)))] = path
    for i, library in enumerate(libraries):
        # every units file the library's scan reads, also in a run's working dir
        for path in _list_recursive(library, _is_units_cellml):
            files[posixpath.join(homes[i], _slashes(os.path.relpath(path, library)))] = path
    return homes, packed_versions, files


def pack_workflow(source, dest_dir, module_library_dirs=None, overwrite=False, leave_out=()):
    '''Copy what the calibration workflow ``source`` (a calibration_workflow.json path) needs to
    run into ``dest_dir`` (see the module docstring), checking it first as a run would.

    ``dest_dir`` is a new or empty directory. With ``overwrite=True`` it may also hold an
    earlier pack, which is replaced: a directory holding anything a pack does not write
    (PACKED_NAMES) is still refused, so nothing else is ever removed.

    Returns ``{'workflow': the packed workflow file, 'files': [every file written, relative to
    dest_dir], 'modules': [the module version directories packed, relative to dest_dir],
    'sources': {the real path of each input file or settings directory: its path relative to
    dest_dir}}``. Running the packed workflow gives what running ``source`` does.

    A calibration workflow run packs its workflow into
    ``<output_dir>/inputs/workflows/<name>/<first used>/`` (``runner.packed_inputs``), so its
    working dir holds every input it was run from; it passes that dir as ``leave_out``, the
    folders no module library file is copied from, as it may be inside the library.
    '''
    workflow = load_workflow(source, module_library_dirs)
    resolved = resolve_workflow(workflow)
    if workflow.raw is None or workflow.path is None:
        raise ValueError('pack_workflow packs a workflow file; save the workflow first.')
    os.makedirs(dest_dir, exist_ok=True)
    held = sorted(os.listdir(dest_dir))
    if held and not overwrite:
        raise ValueError(f'{dest_dir} is not empty; pack into a new directory, or replace an '
                         f'earlier pack with overwrite=True.')
    other = [name for name in held if name not in PACKED_NAMES]
    if other:
        raise ValueError(f'{dest_dir} holds {other}, which a pack does not write, so it is not '
                         f'replaced; pack into a new directory.')
    for name in held:
        path = os.path.join(dest_dir, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    packer = _Packer(dest_dir)
    raw = copy.deepcopy(workflow.raw)

    def model(spec_model, owner):
        if spec_model.kind in ('library', 'selection'):
            return spec_model.as_dict()    # a selection's files are the target's
        if spec_model.kind == 'external':
            return {'external_model_path': packer.external(spec_model.path)}
        if spec_model.kind == 'cellml':
            packed = {'cellml_model_path': packer.cellml(spec_model.path)}
            if spec_model.parameters:
                packed['parameters'] = packer.file(spec_model.parameters, TARGET_OWNER)
            return packed
        array = packer.file(spec_model.module_array, owner)
        packed = {'module_array': array,
                  'parameters': packer.file(spec_model.parameters, owner)}
        packer.derivations(spec_model.parameters, packed['parameters'])
        return packed

    def settings(raw_settings, spec_settings):
        for key in PATH_SETTINGS:
            if spec_settings.get(key):
                raw_settings[key] = packer.setting(spec_settings[key], key)

    raw['target'] = model(workflow.target, TARGET_OWNER)
    if workflow.target.kind == 'array':
        mapping = resolved.target.file('variable_mapping.csv')
        if os.path.isfile(mapping):
            packer.file(mapping, TARGET_OWNER)
    settings(raw.setdefault('settings', {}), workflow.settings)
    if not raw['settings']:
        del raw['settings']
    for raw_step, step in zip(raw['steps'], workflow.steps):
        if step.kind == 'figure':
            packed = packer.figure(step)
            raw_step['function'] = f'{packed[0]}:{step.figure["function"]}'
            if packed[1:]:
                raw_step['files'] = packed[1:]
            continue
        if step.model is None:
            # a reduction, set or combine step names no files, but a reduction chosen by
            # hand: the params_for_id it keeps entries of, and an estimate_distribution step
            if step.params_for_id:
                raw_step['params_for_id'] = packer.file(step.params_for_id, step.id)
            if step.kind == 'estimate_distribution':
                raw_step['obs_data'] = packer.file(step.obs_data, step.id)
                raw_step['template'] = packer.file(step.template, step.id)
            continue
        if not raw_step.get('on_target'):
            # a sweep on the target runs on the packed target, so it names no model of its own
            raw_step['model'] = model(step.model, step.id)
        if step.obs_data:
            raw_step['obs_data'] = packer.file(step.obs_data, step.id)
        if step.params_for_id:
            raw_step['params_for_id'] = packer.file(step.params_for_id, step.id)
        if step.emulator_dir:
            raw_step['emulator_dir'] = packer.directory(step.emulator_dir, step.id)
        if raw_step.get('settings'):
            settings(raw_step['settings'], step.settings)

    libraries = list(workflow.module_library_dirs)
    configs = set(resolved.module_configs())
    for step in workflow.steps:
        if step.model is not None:
            configs |= set(resolved.steps[step.id].model.config_paths(
                resolved.components, resolved.supermodules))
    homes, packed_versions, module_files = module_version_files(configs, libraries, leave_out)
    for relative, path in module_files.items():
        packer._copy(path, relative)
    if libraries:
        raw['module_library_dirs'] = homes

    workflow_path = os.path.join(packer.dest_dir, WORKFLOW_FILE_NAME)
    with open(workflow_path, 'w') as f:
        json.dump(raw, f, indent=1)
        f.write('\n')
    packer.files.add(WORKFLOW_FILE_NAME)
    load_workflow(workflow_path)       # the packed file still parses
    return {'workflow': workflow_path, 'files': sorted(packer.files),
            'modules': packed_versions, 'sources': dict(packer.packed)}
