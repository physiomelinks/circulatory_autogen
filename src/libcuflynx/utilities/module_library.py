'''
Locates the CellML module files, module config JSON files and units files that a model is
generated from.

Modules come from up to four places, in this order:

1. the shipped (built-in) module library, which is package data;
2. the checkout's ``module_config_user/`` directory;
3. ``external_modules_dir``: one flat directory (or a list of them) of ``*modules.cellml``,
   ``*.json`` and ``*units.cellml`` files (a ``*_module_array.json`` or ``*_parameters.json``
   there is a supermodule's instances or their values, not a config);
4. ``module_library_dirs``: one or more directories searched recursively, laid out one module
   per subdirectory, e.g. ``modules/<name>/<name>_modules.cellml``,
   ``<name>_modules_config.json`` and ``<name>_units.cellml``. Only JSON files named
   ``*_modules_config.json`` / ``*_module_config.json`` are read as configs, so parameter,
   obs_data or other JSON files can live next to a module.

``use_builtin_modules: false`` switches off (1) and (2) so a module library such as
physiome-modules can be the only source of modules. Left unset, it means the built-in modules
while libcuflynx pins no physiome-modules release (``library_download.pinned_release``); once
it pins one, that release (downloaded on first use) takes the place of (1), after any
``module_library_dirs`` and before ``module_config_user``.

A (module_type, module_subtype) defined in more than one source is taken from the most specific:

    external_modules_dir > module_library_dirs (in the order listed) > the pinned release
                         > module_config_user > built-in

The others' config entries and CellML components for it are left out
(``ModuleSources.excluded_entries`` / ``excluded_components``), and one
``ModuleShadowWarning`` lists every type that more than one source defines, and which source
won. Defining a type twice within one source is an error: that is a broken source, not a
choice between two. One file reached through several sources (a directory listed twice, or
one inside another) is one definition, read from the most specific of them.
'''

import json
import os
import re
import warnings
import xml.etree.ElementTree as ET

from libcuflynx.utilities.package_resources import builtin_modules_dir
from libcuflynx.utilities.paths import default_module_config_user_dir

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


def _list_recursive(directory, predicate):
    found = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not _is_hidden(d))
        found += [os.path.join(root, f) for f in sorted(files) if not _is_hidden(f) and predicate(f)]
    return found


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
    a JSON file that is not a list of entries.'''
    from libcuflynx.utilities.config_schemas import normalise_module_config
    with open(path, encoding='utf-8-sig') as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        return []
    return normalise_module_config(raw, source=str(path))


def resolve_duplicate_types(config_files, source_of, precedence):
    '''
    Which config entries and CellML components a type defined in several sources leaves out.

    ``source_of`` maps each of ``config_files`` to its source's label and ``precedence`` lists
    the labels, most specific first. Returns ``(excluded_entries, excluded_components)``:
    ``{(config file, (module_type, module_subtype))}`` of the shadowed definitions, and
    ``{(realpath of a CellML file, component name)}`` of their components that no definition
    still in use needs. Warns once (``ModuleShadowWarning``) when any type is shadowed; raises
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

    def component(path, entry):
        if not entry.get('component_file') or not entry.get('component_type'):
            return None
        cellml = os.path.join(os.path.dirname(os.path.abspath(path)), entry['component_file'])
        return os.path.realpath(cellml), entry['component_type']

    kept = {component(path, entry) for found in definitions.values() for path, entry in found
            if (path, (entry['module_type'], entry['module_subtype'])) not in excluded}
    excluded_components = {component(path, entry) for found in definitions.values()
                           for path, entry in found
                           if (path, (entry['module_type'], entry['module_subtype'])) in excluded}
    excluded_components = {c for c in excluded_components if c is not None and c not in kept}

    if shadowed:
        listed = '; '.join(f'{key[0]}/{key[1]}: {source_of[winner]} ({winner}) over '
                           + ', '.join(f'{source_of[p]} ({p})' for p in losers)
                           for key, (winner, losers) in sorted(shadowed.items()))
        warnings.warn(ModuleShadowWarning(
            f'{len(shadowed)} module type(s) are defined in more than one module source; each '
            f'is taken from the most specific (external_modules_dir, then module_library_dirs '
            f'in order, then module_config_user, then the built-in modules): {listed}. Remove '
            f'the copies you do not mean to use, or set use_builtin_modules: false if a library '
            f'replaces the built-in modules.', shadowed), stacklevel=3)
    return excluded, excluded_components


def as_dir_list(dirs):
    '''None, one path, or a list of paths -> list of paths.'''
    if dirs is None:
        return []
    if isinstance(dirs, (str, os.PathLike)):
        return [dirs]
    return list(dirs)


class ModuleSources(object):
    '''The module, config and units files a model is generated from.'''

    def __init__(self, inp_data_dict):
        use_builtin = inp_data_dict.get('use_builtin_modules')
        # Unset: the pinned physiome-modules release when libcuflynx pins one (downloaded on
        # first use), else the built-in modules.
        pinned_dir = None
        if use_builtin is None:
            from libcuflynx.utilities.library_download import pinned_library_dir
            pinned_dir = pinned_library_dir()
            use_builtin = pinned_dir is None
        external_dir = inp_data_dict.get('external_modules_dir')
        library_dirs = as_dir_list(inp_data_dict.get('module_library_dirs'))

        builtin = builtin_modules_dir()
        # base_script.cellml is the skeleton every generated model starts from, not a module,
        # so it is used whether or not the built-in modules are.
        self.base_script = os.path.join(builtin, 'base_script.cellml')

        # (label, CellML files, config files, units files) per source, in the order they are read
        sources = []
        if use_builtin:
            sources.append(('the built-in modules', _list_flat(builtin, _is_module_cellml),
                            _list_flat(builtin, _is_any_json),
                            [os.path.join(builtin, 'units.cellml')]))
        if use_builtin or pinned_dir:
            # module_config_user/ is a checkout directory, absent in a pip install
            # (#431/#432), so a missing one is "no user modules", not an error.
            user_dir = default_module_config_user_dir()
            sources.append(('module_config_user', _list_flat(user_dir, _is_module_cellml),
                            _list_flat(user_dir, _is_any_json),
                            _list_flat(user_dir, _is_units_cellml)))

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
            sources.append((label, _list_recursive(library_dir, _is_module_cellml),
                            _list_recursive(library_dir, _is_library_config_json),
                            _list_recursive(library_dir, _is_units_cellml)))

        pinned = []
        if pinned_dir:
            pinned.append(f'the pinned physiome-modules release ({pinned_dir})')
            sources.append((pinned[0], _list_recursive(pinned_dir, _is_module_cellml),
                            _list_recursive(pinned_dir, _is_library_config_json),
                            _list_recursive(pinned_dir, _is_units_cellml)))

        # the most specific source first
        precedence = (externals + libraries + pinned
                      + ['module_config_user', 'the built-in modules'])
        # A file reached through several sources (a directory listed twice, or one inside
        # another) is one definition: it is read from the most specific of them only.
        seen = set()

        def first_time(path):
            real = os.path.realpath(path)
            new = real not in seen
            seen.add(real)
            return new

        for _, *files in sorted(sources, key=lambda source: precedence.index(source[0])):
            for paths in files:
                paths[:] = [p for p in paths if first_time(p)]

        self.cellml_files = [p for _, cellml, _, _ in sources for p in cellml]
        self.config_files = [p for _, _, configs, _ in sources for p in configs]
        self.units_files = [p for _, _, _, units in sources for p in units]
        source_of = {str(p): label for label, _, configs, _ in sources for p in configs}
        self.excluded_entries, self.excluded_components = resolve_duplicate_types(
            self.config_files, source_of, precedence)

    def component_registry(self):
        '''``config_schemas.load_component_registry`` of these sources, shadowed types left out.'''
        from libcuflynx.utilities.config_schemas import load_component_registry
        return load_component_registry(self.config_files, exclude=self.excluded_entries)

    def supermodule_registry(self):
        '''``config_schemas.load_supermodule_registry`` of these sources, shadowed types left
        out.'''
        from libcuflynx.utilities.config_schemas import load_supermodule_registry
        return load_supermodule_registry(self.config_files, exclude=self.excluded_entries)

    def uses_component(self, cellml_file, component):
        '''Whether ``component`` of the module file ``cellml_file`` belongs in the model, i.e.
        is not the CellML of a type a more specific source defines.'''
        return (os.path.realpath(cellml_file), component) not in self.excluded_components


def _canonical_units(block):
    '''A comparable form of one <units> definition, independent of formatting.'''
    wrapped = f'<model xmlns="{CELLML_1_1_NS}">{block}</model>'
    units = ET.fromstring(wrapped)[0]
    children = tuple(sorted(tuple(sorted(child.attrib.items())) for child in units))
    return tuple(sorted(units.attrib.items())), children


def collect_units(units_files):
    '''
    Reads every <units> definition from ``units_files``, in order.

    Returns a list of (name, raw_text_block). A unit defined identically in more than one
    file is kept once; a unit defined differently in two files raises ValueError, since
    silently picking one would change the model's numbers.
    '''
    seen = {}
    ordered = []
    for path in units_files:
        with open(path, 'r') as f:
            text = f.read()
        for match in _UNITS_BLOCK_RE.finditer(text):
            name, block = match.group(1), match.group(0)
            canonical = _canonical_units(block)
            if name in seen:
                first_path, first_canonical = seen[name]
                if canonical != first_canonical:
                    raise ValueError(f'units "{name}" is defined differently in {first_path} and {path}')
                continue
            seen[name] = (path, canonical)
            ordered.append((name, block))
    return ordered
