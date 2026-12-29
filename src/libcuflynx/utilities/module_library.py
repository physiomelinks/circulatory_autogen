'''
Locates the CellML module files, module config JSON files and units files that a model is
generated from.

Modules come from up to four places:

1. the physiome-modules release libcuflynx pins (``library_download.pinned_release``),
   downloaded on first use;
2. ``module_config_user/`` in the user's folder (``paths.default_module_config_user_dir``);
   ``cuflynx-generate-modules-files`` writes there;
3. ``external_modules_dir``: one flat directory (or a list of them) of ``*modules.cellml``,
   ``*.json`` and ``*units.cellml`` files (a ``*_module_array.json`` or ``*_parameters.json``
   there is a supermodule's instances or their values, not a config);
4. ``module_library_dirs``: one or more directories searched recursively, laid out one module
   per subdirectory, e.g. ``modules/<name>/<name>_modules.cellml``,
   ``<name>_modules_config.json`` and ``<name>_units.cellml``. Only JSON files named
   ``*_modules_config.json`` / ``*_module_config.json`` are read as configs, so parameter,
   obs_data or other JSON files can live next to a module.

libcuflynx ships no modules of its own: ``generators/resources`` holds only
``base_script.cellml``, the skeleton every generated model starts from, and ``units.cellml``.

A (module_type, module_subtype) defined in more than one source is taken from the most specific:

    external_modules_dir > module_library_dirs (in the order listed) > the pinned release
                         > module_config_user

The others' config entries for it are left out (``ModuleSources.excluded_entries``; the
generator writes a component only from the CellML file of a config entry a module uses), and one
``ModuleShadowWarning`` counts the types that more than one source defines differently, and
which sources won (the debug log lists every copy; an identical copy is not warned about).
Defining a type twice within one source is an error: that is a broken source, not a
choice between two. One file reached through several sources (a directory listed twice, or
one inside another) is one definition, read from the most specific of them.
'''

import json
import logging
import os
import re
import warnings
import xml.etree.ElementTree as ET

from libcuflynx.errors import CAInputError
from libcuflynx.utilities.package_resources import generator_resource_path
from libcuflynx.utilities.paths import default_module_config_user_dir
from libcuflynx.utilities import run_folders

logger = logging.getLogger(__name__)

CELLML_1_1_NS = 'http://www.cellml.org/cellml/1.1#'

_UNITS_BLOCK_RE = re.compile(r'<units\b[^>]*?\bname="([^"]+)"[^>]*?(?:/>|>.*?</units>)', re.S)


def _is_hidden(filename):
    # `._` covers macOS AppleDouble sidecar files, which share the real file's suffix but
    # are binary and break the parsers (issue #83).
    return filename.startswith('.')


def _list_flat(directory, predicate):
    if not directory or not os.path.isdir(directory):
        return []
    return [os.path.join(directory, f) for f in sorted(os.listdir(directory))
            if not _is_hidden(f) and predicate(f)]


def _inside(folder, paths):
    """The realpaths of ``paths`` (relative to ``folder``) strictly inside ``folder``."""
    folder = os.path.realpath(folder)
    found = {os.path.realpath(os.path.join(folder, p)) for p in paths if isinstance(p, str)}
    return {p for p in found if p.startswith(folder + os.sep)}


def _copies_held(folder, files, dirs, is_scan_root):
    """The folders under ``folder`` holding what a run made, which belong to that run and are
    not the library being scanned (#1182): the folders a run's ``inputs/index.json`` lists (the
    system inputs and packed workflows it copied); in a run's output folder (``inputs/`` beside
    the workflow's snapshot) each step's folder and the target model's that a run made
    (:func:`run_folders.made_by_run`), whose generated models hold units files; and the module libraries a calibration workflow file (not one at the scan
    root) names inside its folder, as a packed workflow names its copy. The run folders and the
    named libraries are recorded in ``_HELD_FOLDERS``. ``.``, a folder outside and a release
    ``{"url", "sha256"}`` name none."""
    held = set()
    # calibration_workflow.spec.WORKFLOW_FILE_NAME, not imported: that package imports this one
    workflow = None
    if 'calibration_workflow.json' in files:
        try:
            with open(os.path.join(folder, 'calibration_workflow.json')) as f:
                workflow = json.load(f)
        except (OSError, ValueError):
            pass
    workflow = workflow if isinstance(workflow, dict) else {}
    if 'inputs' in dirs:
        from libcuflynx.utilities.cuflynx_study import read_index
        held |= _inside(folder, [v.get('folder') for v in read_index(folder)
                                 if isinstance(v, dict)])
        steps = workflow.get('steps')
        if isinstance(steps, list):
            # a run's output folder: the step folders and runner.TARGET_DIR a run made
            run = {p for p in _inside(folder, [s.get('id') for s in steps if isinstance(s, dict)])
                   if run_folders.made_by_run(p)}
            target = os.path.join(folder, '_target')
            if run_folders.made_by_run(target, run_folders.target_made_by_old_run):
                run.add(os.path.realpath(target))
            for path in run:
                _HELD_FOLDERS[path] = (
                    f'it is a folder of the calibration run in {folder}, whose models are that '
                    f'run\'s outputs. Move the module out of that folder.')
            held |= run
    if not is_scan_root and workflow:
        entries = workflow.get('module_library_dirs')
        named = _inside(folder, entries if isinstance(entries, list) else [])
        workflow_file = os.path.join(folder, 'calibration_workflow.json')
        for path in named:
            _HELD_FOLDERS[path] = (
                f'{workflow_file} names it as its own module library, as a packed workflow '
                f'names its copy. Move the module out of that folder, or take the folder out '
                f'of that file\'s module_library_dirs.')
        held |= named
    return held


#: The folders the current library scan leaves out as a run's folders or a calibration
#: workflow's own module library, each with the reason, for :func:`hidden_module_note`.
#: ``ModuleSources`` empties it before it scans.
_HELD_FOLDERS = {}


def hidden_module_note(module_type, module_subtype):
    """For an error saying no module ``module_type`` version ``module_subtype`` was found: a
    sentence naming the folder holding it that library scans leave out because a workflow
    file names that folder as its own module library or it is a run's folder, or '' when no
    such folder holds it."""
    for folder, reason in sorted(_HELD_FOLDERS.items()):
        for root, _, files in os.walk(folder):
            for name in files:
                if not _is_any_json(name):
                    continue
                try:
                    entries = _config_entries(os.path.join(root, name))
                except (OSError, ValueError, CAInputError):
                    continue
                if any((e.get('module_type'), e.get('module_subtype')) ==
                       (module_type, module_subtype) for e in entries):
                    return f' {folder} defines it, but the scan leaves that folder out: {reason}'
    return ''


def walk_library(directory, skip_runs=False, leave_out=()):
    """``os.walk`` of the module library ``directory``, top down, leaving out hidden folders and
    the copies of module libraries made for runs (:func:`_copies_held`); with ``skip_runs`` also
    every run's working dir below ``directory`` (a folder holding ``inputs/index.json``), whose
    outputs are no part of a module version, and the folders ``leave_out``."""
    skip = {os.path.realpath(d) for d in leave_out}
    for root, dirs, files in os.walk(directory):
        skip |= _copies_held(root, files, dirs, root == directory)
        dirs[:] = sorted(d for d in dirs if not _is_hidden(d)
                         and not (skip and os.path.realpath(os.path.join(root, d)) in skip)
                         and not (skip_runs and os.path.isfile(
                             os.path.join(root, d, 'inputs', 'index.json'))))
        yield root, dirs, files


def _list_recursive(directory, predicate):
    """The files under ``directory`` that ``predicate`` takes, as :func:`walk_library` finds
    them, leaving out hidden ones."""
    return [os.path.join(root, f) for root, _, files in walk_library(directory)
            for f in sorted(files) if not _is_hidden(f) and predicate(f)]


#: What has been read from downloaded releases, which never change (#854): listings by
#: ``(directory, predicate)`` and config entries by path.
_RELEASE_READS = {}
#: The realpaths of downloaded releases' folders and files, by the path they were reached by,
#: and of the download cache folder, by ``cache_dir()`` (#1112).
_RELEASE_REALPATHS = {}
_CACHE_ROOTS = {}


def _realpath(path):
    '''``os.path.realpath``, resolved once per process for a path in a downloaded release.'''
    real = _RELEASE_REALPATHS.get(path)
    return real if real is not None else os.path.realpath(path)


def _release_realpath(path):
    '''The realpath of ``path`` when it is in the folder downloaded releases are unpacked into,
    each in a folder named by its archive's sha256, so never changed once unpacked; else None.'''
    real = _RELEASE_REALPATHS.get(path)
    if real is not None:
        return real
    from libcuflynx.utilities.library_download import cache_dir
    folder = cache_dir()
    if folder not in _CACHE_ROOTS:
        _CACHE_ROOTS[folder] = os.path.realpath(folder)
    root, real = _CACHE_ROOTS[folder], os.path.realpath(path)
    try:
        if os.path.commonpath([real, root]) != root:
            return None
    except ValueError:  # on another drive
        return None
    # a path reached through a link is resolved again each time: the link can be moved
    if str(path).startswith(folder + os.sep):
        _RELEASE_REALPATHS[path] = real
    return real


def _in_download_cache(path):
    '''Whether ``path`` is in a downloaded release (``_release_realpath``).'''
    return _release_realpath(path) is not None


def _list_library(directory, predicate):
    '''``_list_recursive`` of a module library, read once per process for a downloaded
    release, keyed by the release it resolves to (a link can be moved to another).'''
    real = _release_realpath(directory)
    if real is None:
        return _list_recursive(directory, predicate)
    key = (directory, real, predicate)
    if key not in _RELEASE_READS:
        _RELEASE_READS[key] = tuple(_list_recursive(directory, predicate))
        if directory in _RELEASE_REALPATHS:
            _RELEASE_REALPATHS.update((p, os.path.realpath(p)) for p in _RELEASE_READS[key])
    return list(_RELEASE_READS[key])


def _is_module_cellml(filename):
    return filename.endswith('modules.cellml')


def _is_any_json(filename):
    # a supermodule version's module array and parameters file (config_schemas.
    # supermodule_array_path, supermodule_parameters_path) sit beside its config and are not configs
    return filename.endswith('.json') and not filename.endswith(('_module_array.json',
                                                                 '_parameters.json'))


def _is_library_config_json(filename):
    return filename.endswith('_modules_config.json') or filename.endswith('_module_config.json')


def _is_units_cellml(filename):
    return filename.endswith('units.cellml')


class ModuleShadowWarning(UserWarning):
    '''More than one module source defines a (module_type, module_subtype); the most specific one is
    used. ``shadowed`` is ``{key: (winning config file, [the config files it shadows])}``.'''

    def __init__(self, message, shadowed=None):
        super().__init__(message)
        self.shadowed = dict(shadowed or {})


def _config_entries(path):
    '''The normalised entries of a module config file (components and supermodules); none for
    a JSON file that is not a list of entries. Read once per process for a downloaded
    release's file: the entries are shared, so they are read, never changed.'''
    if _in_download_cache(path):
        key = ('entries', _realpath(path))
        if key not in _RELEASE_READS:
            _RELEASE_READS[key] = tuple(_read_config_entries(path))
        return _RELEASE_READS[key]
    return _read_config_entries(path)


def _read_config_entries(path):
    '''``_config_entries`` read from disk.'''
    from libcuflynx.utilities.config_schemas import normalise_module_config
    with open(path, encoding='utf-8-sig') as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        return []
    return normalise_module_config(raw, source=str(path))


def resolve_duplicate_types(config_files, source_of, precedence):
    '''
    Which config entries a type defined in several sources leaves out.

    ``source_of`` maps each of ``config_files`` to its source's label and ``precedence`` lists
    the labels, most specific first. Returns ``{(config file, (module_type, module_subtype))}``
    of the shadowed definitions. Warns once (``ModuleShadowWarning``) when any type is shadowed; raises
    ValueError for a type defined twice within one source.
    '''
    definitions = {}
    for path in config_files:
        for entry in _config_entries(path):
            key = (entry['module_type'], entry['module_subtype'])
            definitions.setdefault(key, []).append((str(path), entry))

    excluded, shadowed = set(), {}
    for key, found in definitions.items():
        by_source = {}
        for path, entry in found:
            by_source.setdefault(source_of[path], []).append(path)
        for label, paths in by_source.items():
            if len(paths) > 1:
                raise ValueError(f'{key} is defined {len(paths)} times in {label} ({paths}); a '
                                 f'module source defines each (module_type, module_subtype) '
                                 f'once.')
        if len(found) < 2:
            continue
        ranked = sorted(found, key=lambda pe: precedence.index(source_of[pe[0]]))
        losers = [path for path, _ in ranked[1:]]
        excluded |= {(path, key) for path in losers}
        shadowed[key] = (ranked[0][0], losers)

    if shadowed:
        _warn_shadowed(shadowed, source_of, {key: dict(definitions[key]) for key in shadowed})
    return excluded


_SHADOW_TYPES_NAMED = 5


def _same_definition(winner, loser, entry_of):
    '''Whether two config files define a type the same way: equal entries and the same bytes
    in the component file each names.'''
    if entry_of[winner] != entry_of[loser]:
        return False
    name = entry_of[winner].get('component_file')
    if not name:
        return True
    files = [os.path.join(os.path.dirname(path), name) for path in (winner, loser)]
    try:
        with open(files[0], 'rb') as a, open(files[1], 'rb') as b:
            return a.read() == b.read()
    except OSError:
        return False


def _warn_shadowed(shadowed, source_of, entry_of):
    '''One-line ``ModuleShadowWarning`` for the shadowed types whose copies differ: their count
    and the sources they are taken from (the types themselves when few). The full list goes to
    the debug log and the warning's ``shadowed``.'''
    differing = {key: (winner, losers) for key, (winner, losers) in shadowed.items()
                 if not all(_same_definition(winner, p, entry_of[key]) for p in losers)}
    for key, (winner, losers) in sorted(shadowed.items()):
        logger.debug('module %s/%s: %s (%s) over %s', key[0], key[1], source_of[winner], winner,
                     ', '.join(f'{source_of[p]} ({p})' for p in losers))
    if not differing:
        return
    by_winner = {}
    for key, (winner, _) in sorted(differing.items()):
        by_winner.setdefault(source_of[winner], []).append(f'{key[0]}/{key[1]}')
    if len(differing) <= _SHADOW_TYPES_NAMED:
        taken = '; '.join(f'{", ".join(keys)} from {label}' for label, keys in by_winner.items())
    else:
        taken = '; '.join(f'{len(keys)} from {label}' for label, keys in by_winner.items())
    warnings.warn(ModuleShadowWarning(
        f'{len(differing)} module type(s) are defined differently in more than one module '
        f'source; each is taken from the most specific (external_modules_dir, then '
        f'module_library_dirs in order, then the pinned release, then module_config_user): '
        f'{taken}. The debug log lists every copy.', differing), stacklevel=4)


def refuse_use_builtin_modules(inputs, where='user_inputs'):
    '''Raises CAInputError for ``use_builtin_modules``, a key that is no longer needed: the
    modules it switched between are always available.'''
    if 'use_builtin_modules' in (inputs or {}):
        raise CAInputError(
            f'{where}: use_builtin_modules is no longer needed: delete the line. Every model is '
            f'generated from the physiome-modules release libcuflynx pins (downloaded '
            f'automatically on first use), plus any module_library_dirs, external_modules_dir '
            f'and module_config_user modules, so there is nothing left for the flag to switch.')


def as_dir_list(dirs):
    '''None, one path, or a list of paths -> list of paths.'''
    if dirs is None:
        return []
    if isinstance(dirs, (str, os.PathLike)):
        return [dirs]
    return list(dirs)


VERSION_RENAMES_FILE = 'version_renames.json'


def version_renames(directories):
    '''{(module_type, version): entry} from the version_renames.json of each module library
    directory (or of its modules/ folder): a list of {"from": [type, version], "to": [type,
    version], "reason": ...}, in order, so a later entry may rename an earlier one's target again.
    Of two entries for one version, the first directory's is kept.'''
    renames = {}
    for directory in directories:
        for path in (os.path.join(directory, VERSION_RENAMES_FILE),
                     os.path.join(directory, 'modules', VERSION_RENAMES_FILE)):
            if os.path.isfile(path):
                with open(path, encoding='utf-8') as f:
                    found = {tuple(entry['from']): entry for entry in json.load(f)}
                for key, entry in found.items():
                    renames.setdefault(key, entry)
                break
    return renames


def renamed_version_error(renames, module_type, module_subtype):
    '''The CAInputError for a module array entry naming ``module_type`` ``module_subtype``, a
    version ``renames`` (``version_renames``) says was renamed, or None if it says nothing.'''
    pair, reasons, seen = (module_type, module_subtype), [], set()
    while pair in renames and pair not in seen:
        seen.add(pair)
        entry = renames[pair]
        pair = tuple(entry['to'])
        if entry.get('reason'):
            reasons.append(entry['reason'])
    if not seen:
        return None
    because = f' ({"; then ".join(reasons)})' if reasons else ''
    return CAInputError(
        f'module_type = {module_type} and module_subtype = {module_subtype} was renamed{because}: '
        f'it is now module_type = {pair[0]} and module_subtype = {pair[1]}. Change the module '
        f'array\'s entry to those.')


class ModuleSources(object):
    '''The module, config and units files a model is generated from.'''

    def __init__(self, inp_data_dict):
        refuse_use_builtin_modules(inp_data_dict)
        _HELD_FOLDERS.clear()
        from libcuflynx.utilities.library_download import pinned_library_dir
        external_dir = inp_data_dict.get('external_modules_dir')
        library_dirs = as_dir_list(inp_data_dict.get('module_library_dirs'))
        pinned_dir = pinned_library_dir(optional=bool(library_dirs or external_dir))
        if pinned_dir is None and not library_dirs and not external_dir:
            raise CAInputError('No module library: libcuflynx pins no physiome-modules release, '
                               'so give module_library_dirs (a physiome-modules checkout or '
                               'release) or external_modules_dir.')

        # base_script.cellml is the skeleton every generated model starts from, not a module.
        self.base_script = generator_resource_path('base_script.cellml')

        # (label, CellML files, config files, units files) per source, in the order they are read.
        # module_config_user/ is absent unless the user made one, so a missing one is "no user
        # modules", not an error.
        user_dir = default_module_config_user_dir()
        sources = [('module_config_user', _list_flat(user_dir, _is_module_cellml),
                    _list_flat(user_dir, _is_any_json), _list_flat(user_dir, _is_units_cellml))]

        external_dirs = as_dir_list(external_dir)
        externals = []
        for i, ext_dir in enumerate(external_dirs):
            # one directory keeps the plain label; several rank in the order listed, like
            # module_library_dirs, so a type in two of them is a choice, not a broken source
            label = ('external_modules_dir' if len(external_dirs) == 1
                     else f'external_modules_dir[{i}] ({ext_dir})')
            externals.append(label)
            sources.append((label, _list_flat(ext_dir, _is_module_cellml),
                            _list_flat(ext_dir, _is_any_json),
                            _list_flat(ext_dir, _is_units_cellml)))

        libraries = []
        for i, library_dir in enumerate(library_dirs):
            if not os.path.isdir(library_dir):
                raise FileNotFoundError(f'module_library_dirs entry {library_dir} is not a directory')
            label = f'module_library_dirs[{i}] ({library_dir})'
            libraries.append(label)
            sources.append((label, _list_library(library_dir, _is_module_cellml),
                            _list_library(library_dir, _is_library_config_json),
                            _list_library(library_dir, _is_units_cellml)))

        pinned = []
        if pinned_dir:
            pinned.append(f'the pinned physiome-modules release ({pinned_dir})')
            sources.append((pinned[0], _list_library(pinned_dir, _is_module_cellml),
                            _list_library(pinned_dir, _is_library_config_json),
                            _list_library(pinned_dir, _is_units_cellml)))

        # the most specific source first
        precedence = externals + libraries + pinned + ['module_config_user']
        # A file reached through several sources (a directory listed twice, or one inside
        # another) is one definition: it is read from the most specific of them only.
        seen = set()

        def first_time(path):
            real = _realpath(path)
            new = real not in seen
            seen.add(real)
            return new

        for _, *files in sorted(sources, key=lambda source: precedence.index(source[0])):
            for paths in files:
                paths[:] = [p for p in paths if first_time(p)]

        # the directories whose version_renames.json say where a renamed version went
        self.library_dirs = external_dirs + library_dirs + ([pinned_dir] if pinned_dir else [])
        self.cellml_files = [p for _, cellml, _, _ in sources for p in cellml]
        self.config_files = [p for _, _, configs, _ in sources for p in configs]
        self.units_files = [p for _, _, _, units in sources for p in units]
        source_of = {str(p): label for label, _, configs, _ in sources for p in configs}
        self.excluded_entries = resolve_duplicate_types(
            self.config_files, source_of, precedence)

    def component_registry(self):
        '''``config_schemas.load_component_registry`` of these sources, shadowed types left out.'''
        from libcuflynx.utilities.config_schemas import load_component_registry
        return load_component_registry(self.config_files, exclude=self.excluded_entries)

    def version_renames(self):
        '''``version_renames`` of these sources' library directories.'''
        return version_renames(self.library_dirs)

    def supermodule_registry(self):
        '''``config_schemas.load_supermodule_registry`` of these sources, shadowed types left
        out.'''
        from libcuflynx.utilities.config_schemas import load_supermodule_registry
        return load_supermodule_registry(self.config_files, exclude=self.excluded_entries)


_UNIT_DEFAULTS = {'exponent': 1.0, 'multiplier': 1.0}
# CellML 1.1's built-in units with two spellings
_UNIT_SPELLINGS = {'meter': 'metre', 'liter': 'litre'}


def _canonical_unit_attrib(attrib):
    '''A <unit>'s attributes with numbers compared by value (``-1`` is ``-1.0``) and the
    defaults (exponent and multiplier 1) the same whether written or left out; ``meter`` is
    ``metre`` and ``liter`` is ``litre``.'''
    out = {}
    for key, value in attrib.items():
        if key == 'units':
            value = _UNIT_SPELLINGS.get(value, value)
        elif key in _UNIT_DEFAULTS or key == 'prefix':
            try:
                value = float(value)
            except ValueError:
                pass
        if _UNIT_DEFAULTS.get(key) != value:
            out[key] = value
    return tuple(sorted(out.items(), key=lambda kv: kv[0]))


def _canonical_units(block):
    '''A comparable form of one <units> definition, independent of formatting.'''
    wrapped = f'<model xmlns="{CELLML_1_1_NS}">{block}</model>'
    units = ET.fromstring(wrapped)[0]
    children = tuple(sorted((_canonical_unit_attrib(child.attrib) for child in units), key=repr))
    return tuple(sorted(units.attrib.items())), children


# CellML's prefixes, by name, as powers of ten
_PREFIXES = {'yotta': 24, 'zetta': 21, 'exa': 18, 'peta': 15, 'tera': 12, 'giga': 9, 'mega': 6,
             'kilo': 3, 'hecto': 2, 'deka': 1, 'deca': 1, 'deci': -1, 'centi': -2, 'milli': -3,
             'micro': -6, 'nano': -9, 'pico': -12, 'femto': -15, 'atto': -18, 'zepto': -21,
             'yocto': -24}
# the SI base units
_BASE = ('ampere', 'candela', 'kelvin', 'kilogram', 'metre', 'mole', 'second')


def _si(scale=1.0, **exponents):
    return scale, tuple(exponents.get(name, 0) for name in _BASE)


# CellML's built-in units: each one's scale and exponents of the units in _BASE
_BUILT_IN_UNITS = {
    'ampere': _si(ampere=1), 'candela': _si(candela=1), 'kelvin': _si(kelvin=1),
    'kilogram': _si(kilogram=1), 'metre': _si(metre=1), 'mole': _si(mole=1),
    'second': _si(second=1), 'dimensionless': _si(), 'radian': _si(), 'steradian': _si(),
    'becquerel': _si(second=-1), 'hertz': _si(second=-1),
    'coulomb': _si(ampere=1, second=1),
    'farad': _si(metre=-2, kilogram=-1, second=4, ampere=2),
    'gram': _si(1e-3, kilogram=1), 'gray': _si(metre=2, second=-2),
    'henry': _si(metre=2, kilogram=1, second=-2, ampere=-2),
    'joule': _si(metre=2, kilogram=1, second=-2), 'katal': _si(mole=1, second=-1),
    'litre': _si(1e-3, metre=3), 'lumen': _si(candela=1), 'lux': _si(candela=1, metre=-2),
    'newton': _si(metre=1, kilogram=1, second=-2),
    'ohm': _si(metre=2, kilogram=1, second=-3, ampere=-2),
    'pascal': _si(metre=-1, kilogram=1, second=-2),
    'siemens': _si(metre=-2, kilogram=-1, second=3, ampere=2),
    'sievert': _si(metre=2, second=-2), 'tesla': _si(kilogram=1, second=-2, ampere=-1),
    'volt': _si(metre=2, kilogram=1, second=-3, ampere=-1),
    'watt': _si(metre=2, kilogram=1, second=-3),
    'weber': _si(metre=2, kilogram=1, second=-2, ampere=-1),
}


def _resolve_units(name, definitions, resolving=()):
    '''A units name as (scale, exponents of the units in _BASE), from CellML's built-in units
    and ``definitions`` (name -> <units> element); None when it can't be resolved.'''
    name = _UNIT_SPELLINGS.get(name, name)
    if name in _BUILT_IN_UNITS:
        return _BUILT_IN_UNITS[name]
    element = definitions.get(name)
    if element is None or name in resolving or element.get('base_units') == 'yes':
        return None
    scale, exponents = 1.0, [0.0] * len(_BASE)
    for unit in element:
        part = _resolve_units(unit.get('units', ''), definitions, resolving + (name,))
        if part is None:
            return None
        try:
            prefix = unit.get('prefix', '0')
            power = float(_PREFIXES[prefix]) if prefix in _PREFIXES else float(prefix)
            exponent = float(unit.get('exponent', 1))
            multiplier = float(unit.get('multiplier', 1))
        except ValueError:
            return None
        scale *= multiplier * (10 ** power * part[0]) ** exponent
        exponents = [total + exponent * own for total, own in zip(exponents, part[1])]
    return scale, tuple(exponents)


def _units_elements(text):
    '''Each <units> element of a units file's text, by name, the first of a name kept.'''
    elements = {}
    for match in _UNITS_BLOCK_RE.finditer(text):
        wrapped = f'<model xmlns="{CELLML_1_1_NS}">{match.group(0)}</model>'
        elements.setdefault(match.group(1), ET.fromstring(wrapped)[0])
    return elements


def _same_unit(a, b):
    '''Whether two resolved units are one: the same exponents and scale.'''
    return (a is not None and b is not None
            and all(abs(x - y) < 1e-9 for x, y in zip(a[1], b[1]))
            and abs(a[0] - b[0]) <= 1e-12 * max(abs(a[0]), abs(b[0])))


def celsius_error(where):
    '''The CAInputError for ``where`` using ``celsius``, which generated models can't hold.'''
    return CAInputError(
        f'{where} uses celsius, which CellML 2.0 does not have. Use kelvin, and convert the values: '
        f'a temperature in celsius is 273.15 more in kelvin, so it is not converted for you.')


def collect_units(units_files):
    '''
    Reads every <units> definition from ``units_files``, in order.

    Returns a list of (name, raw_text_block). A unit defined in more than one file is kept
    once, as first defined, when the definitions are alike or resolve to the same unit (the
    same scale of the same SI base units, e.g. ``pico`` ``litre`` and a ``pL``); one defined
    as different units raises ValueError, since silently picking one would change the model's
    numbers. Each definition's units are looked up first in its own file. Units made from
    ``celsius`` raise CAInputError, unless a file defines units of that name.
    '''
    seen = {}
    ordered = []
    files = []
    for path in units_files:
        with open(path, 'r') as f:
            text = f.read()
        files.append((path, text, _units_elements(text)))
    merged = {}
    for _, _, elements in files:
        for name, element in elements.items():
            merged.setdefault(name, element)
    for path, text, elements in files:
        for match in _UNITS_BLOCK_RE.finditer(text):
            name, block = match.group(1), match.group(0)
            canonical = _canonical_units(block)
            if 'celsius' not in merged and any(('units', 'celsius') in unit for unit in canonical[1]):
                raise celsius_error(f'units "{name}" in {path}')
            if name in seen:
                first_path, first_canonical, first_elements = seen[name]
                if canonical != first_canonical and not _same_unit(
                        _resolve_units(name, {**merged, **first_elements}),
                        _resolve_units(name, {**merged, **elements})):
                    raise ValueError(f'units "{name}" is defined differently in {first_path} and {path}')
                continue
            seen[name] = (path, canonical, elements)
            ordered.append((name, block))
    return ordered
