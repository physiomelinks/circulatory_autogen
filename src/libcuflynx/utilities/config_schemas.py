'''
Reads module configs and module arrays. Their keys are PhLynx's (issue #163); files in the keys
libcuflynx used before are refused, with the ``cuflynx-upgrade`` command that converts them.

Module config entries (``*_modules_config.json``)
=================================================

A module config file is a JSON list. Each entry is either a *component* entry (a module
that lives in a CellML/C++ file) or a *supermodule* entry (a named group of modules, below).

Component entries:

==================  ============================================
key                 meaning
==================  ============================================
``module_type``     the kind of module named in a module array
``module_subtype``  its variant (boundary conditions, or a version)
``component_file``  the CellML file the module lives in
``component_type``  the CellML component name
==================  ============================================

Supermodule entries are recognised by ``"module_format": "supermodule"`` (or by having a
``submodules`` list):

============================  ===============================================
key                           meaning
============================  ===============================================
``module_type``               the type an instance names in a module array
``module_subtype``            its variant (conventionally ``supermodule``)
``module_format``             ``"supermodule"``
``submodule_versions``        the module versions it is built from: a list of
                              ``{"module_type", "module_subtype"}``
``default_parameterisation``  optional: the parameterisation used when a record
                              names none (``utilities/parameterisations.py``)
``description``               optional free text
============================  ===============================================

A supermodule version's instances and their coupling are a module array of their own,
``<module_type>_<module_subtype>_module_array.json`` beside the config (``supermodule_array_path``):
records as below, whose names are local to the supermodule, inp/out lists naming sibling
submodules only, each of one of the ``submodule_versions`` (every one of which is used). A record
names no ``parameterisation``. A submodule may itself be a supermodule instance, with its own
``per_submodule_inputs``/``per_submodule_outputs`` naming siblings.

A supermodule version's default parameterisation (``parameterisations/<default>/``, nested JSON
rooted at the supermodule: ``{"lv": {"E_A": {...}}, "global": {...}}``) is the template of a new
instance's values.

A model's parameter values are its parameters file, ``<prefix>_parameters.json`` beside its module
array (``model_parameters_path``; ``utilities/parameters_file.py``). A supermodule instance's
values are there under its name (``heart/lv/E_A``), copied once from its version's template when
the instance is made (``supermodules.write_instance_parameters``, ``cuflynx-upgrade
supermodule-instances``). Generation refuses a supermodule instance the file has no entry for. A
submodule's parameter comes from the model's parameters file, then the supermodule's
parameterisation (its globals only), then the submodule version's ``default_parameterisation``.

Supermodule entries never reach the module dataframe or
the (module_type, module_subtype) join: they are collected by ``load_supermodule_registry``, which
reads their arrays, and expanded out of the module array
(``utilities/supermodules.py``) before anything else reads it.

Module arrays
=============

``<prefix>_module_array.json`` (preferred) or ``<prefix>_module_array.csv``, looked for in
that order (``module_array_path``).

The JSON form is a list of instance records:

====================  ==================================================
key                   meaning
====================  ==================================================
``name``              the instance name (required)
``module_type``       the module type (required)
``module_subtype``    its variant (required)
``inp_instances``     list of upstream instance names (optional)
``out_instances``     list of downstream instance names (optional)
``parameterisation``  the parameterisation whose parameters it uses
                      (optional; default: the entry's
                      default_parameterisation)
====================  ==================================================

A list may also be given as one space-separated string. A list entry may be a connection
object, ``{"name": ..., "port_types": [...]}``, that couples only those port types: the record
keeps the name in its list and the types in ``inp_port_types``/``out_port_types``
(``{neighbour: [types]}``), which ``share_connection_port_types`` copies to the other side.
Other keys are allowed. A supermodule
instance adds

* ``per_submodule_inputs`` -- ``{submodule: [host, ...]}``: the hosts feeding that
  submodule. Each host must list the instance in its out list.
* ``per_submodule_outputs`` -- ``{submodule: [host, ...]}``: the hosts that submodule
  feeds. Each host must list the instance in its inp list.

The CSV form has the columns ``name, module_type, module_subtype, inp_instances,
out_instances``, with space-separated lists; every other cell keeps its first token. A CSV is
read by converting each row to the JSON record above (``read_module_array_records``), so both
forms are processed identically. ``python -m libcuflynx.utilities.config_schemas to-json
<csv>...`` converts CSV arrays to JSON.

Each file is checked against its JSON Schema in ``libcuflynx/schemas/`` after the checks here,
which come first for their more specific messages.
'''

import argparse
import json
import warnings
import os
import sys

import pandas as pd

from libcuflynx.errors import CAInputError
from libcuflynx.generators.multi_port import normalise_port_multi_port
from libcuflynx.utilities.parameter_names import check_instance_name
from libcuflynx.upgrade import hint
from libcuflynx.utilities.parameterisations import (
    PARAMETER_COLUMNS, check_parameterisation_name, reject_instance_key,
    PARAMETERISATION_KEY, DEFAULT_PARAMETERISATION_KEY)

# the keys of a component entry
COMPONENT_KEYS = ('module_type', 'module_subtype', 'component_file', 'component_type')
# keys only an entry in the keys libcuflynx used before #163 has
OLD_MODULE_CONFIG_KEYS = ('vessel_type', 'BC_type', 'module_file', 'default_instance',
                          'default_parameters')

_PORT_KEYS = ('entrance_ports', 'exit_ports', 'general_ports')

SUPERMODULE_FORMAT = 'supermodule'
#: variables_and_units rows are [name, units, access, kind]: whether the variable is exposed
#: (public) in the generated model, and which parameters the parameters file must set for it
VARIABLE_ACCESS = ('access', 'no_access')
VARIABLE_KINDS = ('constant', 'global_constant', 'boundary_condition', 'variable')

# the names module arrays had before #163, which cuflynx-upgrade module-array renames
OLD_ARRAY_SUFFIXES = ('_vessel_array.json', '_vessel_array.csv')
# keys or columns only a module array written before #163 has
OLD_MODULE_ARRAY_KEYS = ('vessel_type', 'BC_type', 'inp_vessels', 'out_vessels')
MODULE_ARRAY_COLUMN_ORDER = ('name', 'module_type', 'module_subtype', 'inp_instances',
                             'out_instances')
# a record's keys whose values are lists of instance names
_LIST_COLUMNS = ('inp_instances', 'out_instances')
# a normalised record's {neighbour: [port types]} for the connections of each list that name
# port_types (a connection object, {"name", "port_types"}); a connection not in it couples every
# port type the two instances share
PORT_TYPES_KEYS = {'inp_instances': 'inp_port_types', 'out_instances': 'out_port_types'}
PER_SUBMODULE_KEYS = ('per_submodule_inputs', 'per_submodule_outputs')
# keys PhLynx writes for itself (layout, interface metadata): read and dropped
PHLYNX_ONLY_KEY_PREFIX = 'phlynx_'


def _without_phlynx_keys(obj):
    return {k: v for k, v in obj.items() if not str(k).startswith(PHLYNX_ONLY_KEY_PREFIX)}

# PARAMETER_COLUMNS (imported above) are the keys every parameter row has


# --------------------------------------------------------------------------------------------
# module config entries
# --------------------------------------------------------------------------------------------

def _describe(entry, source):
    where = f' in {source}' if source else ''
    return (f'module config entry ({entry.get("module_type", "?")}, '
            f'{entry.get("module_subtype", "?")}){where}')


def _refuse_old_keys(obj, description, source, kind, old_keys):
    old = [k for k in old_keys if k in obj]
    if old:
        raise ValueError(f'{description} has {old}, keys libcuflynx no longer reads. '
                         + hint(kind, source or '<file>'))


def is_supermodule_entry(entry):
    '''Whether a module config entry is a supermodule entry.'''
    return isinstance(entry, dict) and (entry.get('module_format') == SUPERMODULE_FORMAT
                                        or 'submodule_versions' in entry or 'submodules' in entry)


def supermodule_array_path(config_path, entry):
    '''``<config dir>/<module_type>_<module_subtype>_module_array.json``: the module array of a
    supermodule version's instances.'''
    return os.path.join(os.path.dirname(os.path.abspath(config_path)),
                        f'{entry["module_type"]}_{entry["module_subtype"]}_module_array.json')


def supermodule_parameters_path(config_path, entry):
    '''``<config dir>/<module_type>_<module_subtype>_parameters.json``: where a supermodule
    version's instances' values were kept before they moved into its default parameterisation;
    such a file is refused (``load_supermodule_registry``).'''
    return os.path.join(os.path.dirname(os.path.abspath(config_path)),
                        f'{entry["module_type"]}_{entry["module_subtype"]}_parameters.json')


def _version(item, where):
    if not isinstance(item, dict) or set(item) != {'module_type', 'module_subtype'} or \
            not all(isinstance(item[k], str) and item[k].strip() for k in item):
        raise ValueError(f'{where}: a submodule version is {{"module_type": ..., '
                         f'"module_subtype": ...}}, not {item!r}.')
    return item['module_type'].strip(), item['module_subtype'].strip()


def normalise_supermodule_entry(entry, source=None):
    '''
    A supermodule config entry with ``module_type``/``module_subtype`` keys first and its
    ``submodule_versions`` as ``[{"module_type", "module_subtype"}]``. Its instances are read
    from its own module array (``load_supermodule_array``). ``entry`` itself is not modified.

    Raises ValueError for a key libcuflynx no longer reads (an inline ``submodules`` list among
    them, naming the command that converts it), a component key (a supermodule has none), a
    missing type/subtype, or an empty, malformed or repeating ``submodule_versions``.
    '''
    entry = _without_phlynx_keys(entry)
    description = 'supermodule ' + _describe(entry, source)[len('module config '):]
    _refuse_old_keys(entry, description, source, 'module-config',
                     OLD_MODULE_CONFIG_KEYS + ('submodules',))
    for component_key in ('component_file', 'component_type'):
        if component_key in entry:
            raise ValueError(f'{description} has "{component_key}": a supermodule has no '
                             f'component of its own, only "submodule_versions".')
    type_key, subtype_key = 'module_type', 'module_subtype'
    for key in (type_key, subtype_key):
        if not isinstance(entry.get(key), str) or not entry.get(key):
            raise ValueError(f'{description} needs a non-empty string "{key}".')
    if entry.get('module_format', SUPERMODULE_FORMAT) != SUPERMODULE_FORMAT:
        raise ValueError(f'{description} has submodule_versions but module_format '
                         f'"{entry.get("module_format")}"; a supermodule entry has '
                         f'module_format "{SUPERMODULE_FORMAT}".')
    versions = entry.get('submodule_versions')
    if not isinstance(versions, list) or not versions:
        raise ValueError(f'{description} needs "submodule_versions", a non-empty list of '
                         f'{{"module_type", "module_subtype"}}.')
    keys = [_version(v, f'{description}, submodule_versions[{i}]') for i, v in enumerate(versions)]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise ValueError(f'{description}: submodule_versions lists {repeated} more than once.')
    if DEFAULT_PARAMETERISATION_KEY in entry:
        check_parameterisation_name(entry[DEFAULT_PARAMETERISATION_KEY], description,
                                    DEFAULT_PARAMETERISATION_KEY)

    normalised = {'module_type': entry[type_key], 'module_subtype': entry[subtype_key]}
    for key, value in entry.items():
        if key not in (type_key, subtype_key):
            normalised[key] = value
    normalised['module_format'] = SUPERMODULE_FORMAT
    normalised['submodule_versions'] = [{'module_type': t, 'module_subtype': s} for t, s in keys]
    if DEFAULT_PARAMETERISATION_KEY in normalised:
        normalised[DEFAULT_PARAMETERISATION_KEY] = normalised[DEFAULT_PARAMETERISATION_KEY].strip()
    return normalised


def load_supermodule_array(entry, config_path):
    '''
    The instance records of the supermodule version ``entry`` (normalised, from the config at
    ``config_path``), read from its module array (``supermodule_array_path``).

    Raises ValueError naming the file for a missing array, a record that names a
    ``parameterisation``, repeated names, a connection to something that is not a sibling, a
    record of a version not in ``submodule_versions``, or a listed version no record uses.
    '''
    path = supermodule_array_path(config_path, entry)
    description = f'supermodule ({entry["module_type"]}, {entry["module_subtype"]})'
    if not os.path.isfile(path):
        raise ValueError(f'{description} of {config_path}: its module array {path}, which lists '
                         f'its submodule instances and their connections, does not exist.')
    records = read_module_array_records(path)
    named = [r['name'] for r in records if PARAMETERISATION_KEY in r]
    if named:
        raise ValueError(f'{path}: {named} name a parameterisation. A submodule\'s values are '
                         f'in the supermodule\'s default parameterisation, under its name.')
    names = [r['name'] for r in records]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ValueError(f'{path}: submodule names {duplicated} are repeated.')
    for i, record in enumerate(records):
        for key in _LIST_COLUMNS:
            unknown = [n for n in record[key] if n not in names]
            if unknown:
                raise ValueError(
                    f'{path}, record {i} ("{record["name"]}"): "{key}" names {unknown}, which '
                    f'are not submodules of this supermodule. Submodules connect only to each '
                    f'other; connections to the host model are made by the instance\'s '
                    f'per_submodule_inputs/per_submodule_outputs.')
        for key in PER_SUBMODULE_KEYS:
            for sub, hosts in record.get(key, {}).items():
                unknown = [h for h in hosts if h not in names]
                if unknown:
                    raise ValueError(f'{path}, record {i} ("{record["name"]}"): "{key}" names '
                                     f'{unknown} for "{sub}", which are not submodules of this '
                                     f'supermodule.')
    versions = [(v['module_type'], v['module_subtype']) for v in entry['submodule_versions']]
    used = [(r['module_type'], r['module_subtype']) for r in records]
    unlisted = sorted(set(used) - set(versions))
    if unlisted:
        raise ValueError(f'{path}: instances of {unlisted}, which {description}\'s '
                         f'submodule_versions in {config_path} does not list.')
    unused = sorted(set(versions) - set(used))
    if unused:
        raise ValueError(f'{config_path}: {description} lists submodule_versions {unused}, '
                         f'which no instance in {path} uses.')
    return records


def refuse_supermodule_parameters_file(entry, config_path):
    """ValueError for a supermodule version with the older parameters file beside its array,
    naming the converter that folds it into the version's default parameterisation."""
    path = supermodule_parameters_path(config_path, entry)
    if os.path.isfile(path):
        from libcuflynx.utilities.parameters_file import CONVERT_COMMAND
        raise ValueError(f'supermodule ({entry["module_type"]}, {entry["module_subtype"]}) of '
                         f'{config_path}: {path} holds its instances\' values in the older form; '
                         f'they belong in its default parameterisation, nested by instance. '
                         f'Convert it once with: {CONVERT_COMMAND} {config_path}')


#: the directory of a model's per-instance supermodule parameters files, an older form
INSTANCE_PARAMETERS_DIR_SUFFIX = '_supermodule_parameters'
_MODULE_ARRAY_SUFFIXES = ('_module_array', '_vessel_array')


def module_array_prefix(array_path):
    '''``aorta`` for ``aorta_module_array.json`` (or ``.csv``): the array's name without its
    extension and ``_module_array`` suffix (the whole name without its extension when it has no
    such suffix).'''
    stem = os.path.splitext(os.path.basename(str(array_path)))[0]
    for suffix in _MODULE_ARRAY_SUFFIXES:
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[:-len(suffix)]
    return stem


def model_parameters_path(array_path):
    '''``<prefix>_parameters.json`` beside the module array ``array_path``: the model's parameter
    values.'''
    from libcuflynx.utilities.parameters_file import parameters_file_name
    return os.path.join(os.path.dirname(os.path.abspath(str(array_path))),
                        parameters_file_name(module_array_prefix(array_path)))


def supermodule_instances_dir(array_path):
    '''``<array dir>/<prefix>_supermodule_parameters``: where a model kept its supermodule
    instances' values, one file each, before they moved into its parameters file.'''
    return os.path.join(os.path.dirname(os.path.abspath(str(array_path))),
                        module_array_prefix(array_path) + INSTANCE_PARAMETERS_DIR_SUFFIX)


def refuse_supermodule_instances_dir(array_path):
    """ValueError for a model with the older per-instance directory beside its module array,
    naming the converter that moves it into the model's parameters file."""
    directory = supermodule_instances_dir(array_path)
    if os.path.isdir(directory):
        from libcuflynx.utilities.parameters_file import CONVERT_COMMAND
        raise ValueError(f'{array_path}: {directory} holds its supermodule instances\' values '
                         f'in the older form, one file each; they belong in the model\'s '
                         f'parameters file {model_parameters_path(array_path)}, under each '
                         f'instance. Convert it once with: {CONVERT_COMMAND} '
                         f'{os.path.splitext(model_parameters_path(array_path))[0]}.csv (or the '
                         f'.json file, when the parameters are already JSON)')


def normalise_module_config_entry(entry, source=None):
    '''
    One module config entry, with ``module_type`` and ``module_subtype`` first and the rest
    in their original order, and its ``multi_port`` values in canonical form (see
    ``generators/multi_port.normalise_port_multi_port``). ``entry`` itself is not modified.
    A supermodule entry is normalised by ``normalise_supermodule_entry``.

    Raises ValueError for a key libcuflynx no longer reads (naming the command that converts
    the file) or an entry missing one of its four keys.
    '''
    if not isinstance(entry, dict):
        raise ValueError(f'module config entry{" in " + source if source else ""} is a '
                         f'{type(entry).__name__}, not a JSON object: {entry!r}')
    entry = _without_phlynx_keys(entry)
    if is_supermodule_entry(entry):
        return normalise_supermodule_entry(entry, source)
    _refuse_old_keys(entry, _describe(entry, source), source, 'module-config',
                     OLD_MODULE_CONFIG_KEYS)
    missing = [k for k in COMPONENT_KEYS if k not in entry]
    if missing:
        raise ValueError(
            f'{_describe(entry, source)} is missing {missing}. A component entry needs '
            f'module_type, module_subtype, component_file and component_type.')
    renamed = dict(entry)
    normalised = {'module_type': renamed.pop('module_type'),
                  'module_subtype': renamed.pop('module_subtype')}
    normalised.update(renamed)

    description = _describe(normalised, source)
    if DEFAULT_PARAMETERISATION_KEY in normalised:
        normalised[DEFAULT_PARAMETERISATION_KEY] = check_parameterisation_name(
            normalised[DEFAULT_PARAMETERISATION_KEY], description, DEFAULT_PARAMETERISATION_KEY)
    for port_key in _PORT_KEYS:
        ports = normalised.get(port_key)
        if isinstance(ports, list):
            normalised[port_key] = [normalise_port_multi_port(port, description) for port in ports]
    return normalised


def normalise_module_config(entries, source=None):
    '''A list of module config entries (one JSON file), each normalised on its own. The file is
    then checked against ``module_config.schema.json``, which refuses what the checks here
    do not look for (they come first for their more specific messages).'''
    from libcuflynx.schemas import MODULE_CONFIG_SCHEMA
    from libcuflynx.schemas.validation import validate
    if not isinstance(entries, list):
        raise ValueError(f'module config {source or ""} must be a JSON list of entries, '
                         f'not a {type(entries).__name__}')
    normalised = [normalise_module_config_entry(entry, source) for entry in entries]
    validate(MODULE_CONFIG_SCHEMA, entries, source=str(source or ''), what='module config')
    return normalised


def load_module_config(path, include_supermodules=False):
    '''
    The normalised entries of the module config JSON file at ``path``. Supermodule entries
    are left out unless ``include_supermodules`` (they are read by
    ``load_supermodule_registry``, never joined to a module array as components).
    '''
    with open(path, encoding='utf-8-sig') as f:
        entries = normalise_module_config(json.load(f), source=str(path))
    if include_supermodules:
        return entries
    return [e for e in entries if not is_supermodule_entry(e)]


def load_component_registry(config_files, exclude=()):
    '''
    ``{(module_type, module_subtype): component entry}`` for every component entry in
    ``config_files``, each a normalised copy with ``config_path`` (the file it came from), in
    whose directory its ``parameterisations/`` are looked for (``utilities/parameterisations.py``).
    ``exclude`` holds ``(config file, key)`` pairs to leave out: the definitions a more specific
    module source shadows (``ModuleSources.excluded_entries``; ``ModuleSources.
    component_registry()`` passes them). Otherwise a type defined twice keeps its first entry.
    '''
    registry = {}
    for path in config_files:
        for entry in load_module_config(path):
            key = (entry['module_type'], entry['module_subtype'])
            if (str(path), key) in exclude:
                continue
            if key not in registry:
                registry[key] = dict(entry, config_path=str(path))
    return registry


def load_supermodule_registry(config_files, exclude=()):
    '''
    ``{(module_type, module_subtype): supermodule entry}`` for every supermodule entry in
    ``config_files``. Each entry also gets ``config_path`` (the file it came from), against
    whose directory its module array and ``parameterisations/`` are resolved, and
    ``submodules``, its instance records (``load_supermodule_array``). Raises ValueError if the
    same (module_type, module_subtype) supermodule is defined twice, or for a version with the
    older parameters file beside its array. ``exclude`` is as in ``load_component_registry``.
    '''
    registry = {}
    for path in config_files:
        with open(path, encoding='utf-8-sig') as f:
            raw = json.load(f)
        if not isinstance(raw, list) or not any(is_supermodule_entry(e) for e in raw):
            continue
        for entry in normalise_module_config(raw, source=str(path)):
            if not is_supermodule_entry(entry):
                continue
            key = (entry['module_type'], entry['module_subtype'])
            if (str(path), key) in exclude:
                continue
            if key in registry:
                raise ValueError(f'supermodule {key} is defined twice: in '
                                 f'{registry[key]["config_path"]} and in {path}.')
            entry['config_path'] = str(path)
            entry['submodules'] = load_supermodule_array(entry, path)
            refuse_supermodule_parameters_file(entry, path)
            registry[key] = entry
    return registry


# --------------------------------------------------------------------------------------------
# module arrays
# --------------------------------------------------------------------------------------------

def normalise_module_array_columns(df, source=None):
    '''``df``, a module-array dataframe; ValueError, naming the command that converts the file,
    when it has the columns libcuflynx used before #163. Column names are expected to be
    stripped already.'''
    old = [c for c in OLD_MODULE_ARRAY_KEYS if c in [str(c) for c in df.columns]]
    if old:
        raise ValueError(f'module array {source or ""} has the columns {old}, which libcuflynx '
                         f'no longer reads. ' + hint('module-array', source or '<file>'))
    return df


def read_module_array_csv(path, **read_csv_kwargs):
    '''``pd.read_csv`` of a module array, with its columns normalised to the current names.'''
    df = pd.read_csv(path, **read_csv_kwargs)
    df = df.rename(columns=lambda c: str(c).strip())
    return normalise_module_array_columns(df, source=str(path))


def module_array_path(resources_dir, file_prefix):
    '''
    The module array of ``file_prefix`` in ``resources_dir``: the first that exists of
    ``<prefix>_module_array.json`` and ``<prefix>_module_array.csv``. When neither exists the
    ``_module_array.csv`` path is returned, so the error names the usual file; when only an
    array under its older name ``<prefix>_vessel_array.*`` exists, ValueError naming the
    command that renames (and converts) it.
    '''
    candidates = [os.path.join(resources_dir, file_prefix + suffix)
                  for suffix in ('_module_array.json', '_module_array.csv')]
    existing = [c for c in candidates if os.path.exists(c)]
    if len(existing) > 1:
        # e.g. after `config_schemas to-json`, which writes the JSON next to the CSV: edits to
        # the CSV would otherwise be ignored without a word
        warnings.warn(f'{len(existing)} module arrays for "{file_prefix}" in {resources_dir}: '
                      f'{[os.path.basename(c) for c in existing]}. Using '
                      f'{os.path.basename(existing[0])}; the others are ignored. Remove or rename '
                      f'the ones you do not mean.', UserWarning, stacklevel=2)
    if existing:
        return existing[0]
    old = [os.path.join(resources_dir, file_prefix + s) for s in OLD_ARRAY_SUFFIXES]
    old = [p for p in old if os.path.exists(p)]
    if old:
        raise ValueError(f'{old[0]} has the older name "vessel array"; libcuflynx reads '
                         f'{file_prefix}_module_array.json or .csv. ' + hint('module-array', old[0]))
    return candidates[1]


def _record_where(source, index, record=None, what='module array'):
    where = f'{what} {source}' if what and source else (source or what)
    if index is not None:
        where += f', record {index}'
    if isinstance(record, dict) and isinstance(record.get('name'), str):
        where += f' ("{record["name"]}")'
    return where


def _name_list(value, where, key):
    '''A list of names from a JSON list of strings or one space-separated string.'''
    if value is None:
        return []
    if isinstance(value, str):
        return value.split()
    if isinstance(value, list):
        names = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f'{where}: "{key}" must be a list of names (strings), but '
                                 f'contains {item!r}.')
            names += item.split()
        return names
    raise ValueError(f'{where}: "{key}" must be a list of names or a space-separated string, '
                     f'not {value!r}.')


def _connection_list(value, where, key):
    '''``(names, {name: [port types]})`` from an inp/out list: names, connection objects
    ``{"name", "port_types"}`` (the dict holds those that name port_types), or one
    space-separated string of names.'''
    if not isinstance(value, list):
        return _name_list(value, where, key), {}
    names, port_types = [], {}
    for item in value:
        if not isinstance(item, dict):
            names += _name_list([item], where, key)
            continue
        name = item.get('name')
        if not isinstance(name, str) or len(name.split()) != 1:
            raise ValueError(f'{where}: a connection in "{key}" needs a "name" (one instance '
                             f'name), not {item!r}.')
        name = name.strip()
        names.append(name)
        if 'port_types' in item:
            types = item['port_types']
            if not isinstance(types, list) or not types or \
                    not all(isinstance(t, str) and t.strip() for t in types):
                raise ValueError(f'{where}: "{key}" connection "{name}" has port_types '
                                 f'{types!r}; give a non-empty list of port types, or leave '
                                 f'port_types out to couple every port type the two share.')
            port_types[name] = [t.strip() for t in types]
    return names, port_types


def _connection_entries(record, key):
    '''A normalised record's ``key`` list in its JSON form: names, and a connection object
    for each neighbour it couples only some port types with.'''
    port_types = record.get(PORT_TYPES_KEYS[key]) or {}
    return [{'name': n, 'port_types': list(port_types[n])} if n in port_types else n
            for n in record.get(key, [])]


def normalise_per_submodule(value, where, key):
    '''
    ``per_submodule_inputs``/``per_submodule_outputs`` as an ordered ``{submodule: [hosts]}``
    dict, from a dict or a list of one-key dicts.
    '''
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, list):
        items = []
        for i, item in enumerate(value):
            if not isinstance(item, dict) or len(item) != 1:
                raise ValueError(f'{where}: "{key}"[{i}] must be an object with exactly one '
                                 f'key (a submodule name), not {item!r}.')
            items += list(item.items())
    else:
        raise ValueError(f'{where}: "{key}" must be an object {{submodule: [hosts]}} or a list '
                         f'of one-key objects, not {value!r}.')
    out = {}
    for sub, hosts in items:
        if sub in out:
            raise ValueError(f'{where}: "{key}" lists submodule "{sub}" twice.')
        out[sub] = _name_list(hosts, where, f'{key}.{sub}')
    return out


def normalise_vessel_record(record, source=None, index=None, what='module array'):
    '''
    One module-array record: ``name, module_type, module_subtype, inp_instances,
    out_instances`` (the last two lists of names), then any other keys in their original
    order, with ``per_submodule_*`` as ordered dicts and ``parameterisation`` stripped.
    ``record`` itself is not modified.

    Raises ValueError naming ``source``, ``index`` and the key for a record that is not an
    object, has a key libcuflynx no longer reads, lacks name/type/subtype, has a name that
    cannot be a level of a nested name (``parameter_names.check_instance_name``), or has a
    malformed list. Keys starting ``phlynx_`` are PhLynx's own and are dropped.
    '''
    where = _record_where(source, index, record, what=what)
    if not isinstance(record, dict):
        raise ValueError(f'{where} is a {type(record).__name__}, not a JSON object: {record!r}')
    record = _without_phlynx_keys(record)
    _refuse_old_keys(record, where, source, 'module-config' if what is None else 'module-array',
                     OLD_MODULE_ARRAY_KEYS)
    type_key, subtype_key = 'module_type', 'module_subtype'
    for key in ('name', type_key, subtype_key):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{where}: "{key}" is required and must be a non-empty string '
                             f'(got {value!r}).')
        if len(value.split()) > 1:
            # names become CellML component and variable names, and the generator's frame
            # keeps a cell's first word only: "a b" was silently truncated to "a"
            raise ValueError(f'{where}: "{key}" {value!r} contains whitespace. Names, module '
                             f'types and versions cannot contain spaces; use underscores.')
    out = {'name': check_instance_name(record['name'].strip(), where),
           'module_type': record[type_key].strip(),
           'module_subtype': record[subtype_key].strip()}
    reject_instance_key(record, where)
    record = {k: (check_parameterisation_name(v, where, k) if k == PARAMETERISATION_KEY else v)
              for k, v in record.items()}
    for key, value in record.items():
        if key in ('name', 'module_type', 'module_subtype'):
            continue
        if key in _LIST_COLUMNS:
            out[key], port_types = _connection_list(value, where, key)
            if port_types:
                out[PORT_TYPES_KEYS[key]] = port_types
        elif key in PORT_TYPES_KEYS.values():
            raise ValueError(f'{where}: "{key}" is not a module-array key; name a connection\'s '
                             f'port types in its {key.split("_")[0]}_instances entry, '
                             f'{{"name": ..., "port_types": [...]}}.')
        elif key in PER_SUBMODULE_KEYS:
            out[key] = normalise_per_submodule(value, where, key)
        else:
            out[key] = value
    for key in _LIST_COLUMNS:
        out.setdefault(key, [])
    ordered = {k: out[k] for k in MODULE_ARRAY_COLUMN_ORDER}
    ordered.update({k: v for k, v in out.items() if k not in ordered})
    return ordered


def normalise_vessel_records(records, source=None):
    '''A list of vessel records (one JSON file, or a CSV's rows), each normalised on its own.
    The list is then checked against ``module_array.schema.json``, which refuses what the
    checks here do not look for (they come first for their more specific messages).'''
    from libcuflynx.schemas import MODULE_ARRAY_SCHEMA
    from libcuflynx.schemas.validation import validate
    if not isinstance(records, list):
        raise ValueError(f'module array {source or ""} must be a JSON list of records, not a '
                         f'{type(records).__name__}.')
    normalised = [normalise_vessel_record(r, source=source, index=i)
                  for i, r in enumerate(records)]
    validate(MODULE_ARRAY_SCHEMA, records, source=str(source or ''), what='module array')
    return normalised


def _first_token(cell):
    tokens = cell.split() if isinstance(cell, str) else []
    return tokens[0].strip() if tokens else ''


def module_array_csv_to_records(path):
    '''
    The rows of a CSV module array as raw records: list
    columns split on whitespace, every other cell reduced to its first token ('' if empty),
    exactly as the CSV reader has always treated them. An empty cell in an optional column
    (anything but name, module_type, module_subtype and the inp/out lists, e.g.
    "parameterisation") means the key isn't set for that row, so it is left out of the record.
    '''
    df = pd.read_csv(path, dtype=str, na_filter=False)
    df = df.rename(columns=lambda c: str(c).strip())
    return string_frame_records(normalise_module_array_columns(df, source=str(path)))


def string_frame_records(df):
    '''
    The rows of a string module-array frame (current column names; the form
    ``vessel_records_to_string_frame`` writes) as raw records, as ``module_array_csv_to_records``
    reads a CSV's.
    '''
    records = []
    for row in df.itertuples(index=False, name=None):
        record = {}
        for column, cell in zip(df.columns, row):
            if column in _LIST_COLUMNS:
                record[column] = cell.split() if isinstance(cell, str) else []
            elif column in MODULE_ARRAY_COLUMN_ORDER or _first_token(cell) != '':
                record[column] = _first_token(cell)
        records.append(record)
    return records


def read_module_array_records(path):
    '''
    The records of the module array at ``path`` -- a ``.json`` list of records, or a CSV
    converted row by row -- normalised to the current keys (``normalise_vessel_record``).
    Supermodule instances are not expanded here (see ``load_module_array``).
    '''
    path = str(path)
    if path.lower().endswith('.json'):
        with open(path, encoding='utf-8-sig') as f:
            try:
                raw = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f'module array {path} is not valid JSON: {e}') from e
        return normalise_vessel_records(raw, source=path)
    return normalise_vessel_records(module_array_csv_to_records(path), source=path)


def _frame_cell(value, is_list):
    if is_list:
        return list(value)
    if value is None:
        return []
    if not isinstance(value, str):
        value = str(value)
    tokens = value.split()
    return tokens[0].strip() if tokens else []


def vessel_records_to_frame(records):
    '''
    Normalised vessel records as the list-form dataframe the generator uses: the module-array
    columns first, then every other scalar key (in the order first seen); inp/out cells are
    lists, every other cell its first token, or ``[]`` if empty -- the frame
    ``CSVFileParser.get_data_as_dataframe_multistrings(..., vessel_array=True)`` returns for
    a CSV. Keys holding objects or lists (``per_submodule_*``, positions...) are not columns,
    except ``inp_port_types``/``out_port_types``: a ``{neighbour: [port types]}`` dict in every
    row (``port_order.couples`` reads them), and ``pde``, a record's own PDE options (None
    where it has none), which replace its module's key by key.
    '''
    columns = list(MODULE_ARRAY_COLUMN_ORDER) + list(PORT_TYPES_KEYS.values())
    if any(isinstance(record.get('pde'), dict) for record in records):
        columns.append('pde')
    for record in records:
        for key, value in record.items():
            if key not in columns and not isinstance(value, (dict, list)):
                columns.append(key)
    df = pd.DataFrame(index=range(len(records)), columns=columns, dtype=object)
    for i, record in enumerate(records):
        for j, column in enumerate(columns):
            if column in PORT_TYPES_KEYS.values():
                df.iat[i, j] = {n: list(t) for n, t in (record.get(column) or {}).items()}
            elif column == 'pde':
                df.iat[i, j] = record.get('pde')
            else:
                df.iat[i, j] = _frame_cell(record.get(column), column in _LIST_COLUMNS)
    return df


def vessel_records_to_string_frame(records):
    '''
    Normalised vessel records as a dataframe of strings (lists joined by spaces, empty cells
    ''), the form a CSV module array is written from. A CSV cannot name a connection's port
    types or hold a record's ``pde`` options: they are left out.
    '''
    frame = vessel_records_to_frame(records).drop(columns=list(PORT_TYPES_KEYS.values()) + ['pde'],
                                                   errors='ignore')
    for column in frame.columns:
        frame[column] = [' '.join(v) if column in _LIST_COLUMNS else (v if isinstance(v, str) else '')
                         for v in frame[column]]
    return frame


def share_connection_port_types(records, source=None):
    '''
    ``records`` (normalised, supermodules expanded) with each connection's port types on both
    of its instances: when ``a`` lists ``b`` with port_types, ``b``'s entry for ``a`` gets
    them too. Raises CAInputError when the two entries of one connection name different port
    types. ``records`` is not modified.
    '''
    records = [dict(r) for r in records]
    by_name = {r['name']: r for r in records}
    for record in records:
        for key, other_key in (('out_instances', 'inp_instances'),
                               ('inp_instances', 'out_instances')):
            for neighbour, types in (record.get(PORT_TYPES_KEYS[key]) or {}).items():
                other = by_name.get(neighbour)
                if other is None or record['name'] not in other[other_key]:
                    continue  # the generator reports a connection only one side lists
                other_types = dict(other.get(PORT_TYPES_KEYS[other_key]) or {})
                given = other_types.get(record['name'])
                if given is not None and set(given) != set(types):
                    raise CAInputError(
                        f'{source or "module array"}: the connection from '
                        f'"{record["name"] if key == "out_instances" else neighbour}" to '
                        f'"{neighbour if key == "out_instances" else record["name"]}" names '
                        f'port_types {types} in "{record["name"]}"\'s {key} but {given} in '
                        f'"{neighbour}"\'s {other_key}. Name the same port types on both sides, '
                        f'or on one only.')
                other_types[record['name']] = list(types)
                other[PORT_TYPES_KEYS[other_key]] = other_types
    return records


def load_expanded_vessel_records(path, supermodule_registry=None, component_registry=None,
                                 parameters=None):
    '''
    The records of the module array at ``path`` with every supermodule instance expanded,
    and the default parameter rows: ``(records, extra_param_rows)``. The rows are the
    supermodules' globals (their parameterisations') and, when ``component_registry``
    (``load_component_registry``) is given, every expanded record's parameterisation's, in that
    order of precedence, each name once.

    ``parameters`` is the model's parameters file (default: ``model_parameters_path``), whose
    entries for the supermodule instances are their values: an instance it has no entry for is a
    ValueError naming the command that writes one. It is read only when the array has a
    supermodule instance.
    '''
    from libcuflynx.utilities.parameterisations import (component_parameterisation_rows, first_rows_win,
                                                       warn_conflicting_globals)
    from libcuflynx.utilities.supermodules import expand_supermodules, check_model_instances
    refuse_supermodule_instances_dir(path)
    records = read_module_array_records(path)
    check_model_instances(records, supermodule_registry or {}, path,
                          parameters if parameters is not None else model_parameters_path(path))
    # the globals every parameterisation sets, in precedence order, checked together: a supermodule's
    # value used for a module outside it is as much a conflict as two siblings disagreeing
    settings = []
    records, extra_param_rows = expand_supermodules(records, supermodule_registry or {},
                                                    source=str(path), settings=settings,
                                                    components=component_registry)
    if component_registry is not None:
        extra_param_rows = first_rows_win(extra_param_rows + component_parameterisation_rows(
            records, component_registry, str(path), settings=settings))
    warn_conflicting_globals(settings, str(path))
    return share_connection_port_types(records, str(path)), extra_param_rows


def load_module_array(path, supermodule_registry=None, component_registry=None, parameters=None):
    '''
    The module array at ``path`` (JSON or CSV), with every supermodule instance expanded
    (``utilities/supermodules.py``), as ``(frame, extra_param_rows)``:

    * ``frame`` -- the list-form dataframe of ``vessel_records_to_frame``;
    * ``extra_param_rows`` -- default parameters under the expanded names (supermodule
      parameterisations' globals, then module parameterisations when ``component_registry``
      is given; see ``load_expanded_vessel_records``, which also says what ``parameters`` is), a
      list of ``{variable_name, units, value, data_reference}`` dicts, to be used wherever the
      model's parameters file does not set that name.
    '''
    records, extra_param_rows = load_expanded_vessel_records(path, supermodule_registry,
                                                             component_registry, parameters)
    return vessel_records_to_frame(records), extra_param_rows


def dump_vessel_records(records):
    '''JSON text of a module array: a list with one record per line, indent 1. A connection
    that names port types is written as its object.'''
    def json_form(record):
        out = {k: v for k, v in record.items() if k not in PORT_TYPES_KEYS.values()}
        for key in _LIST_COLUMNS:
            if key in out:
                out[key] = _connection_entries(record, key)
        return out
    lines = [' ' + json.dumps(json_form(r)) for r in records]
    return '[\n' + ',\n'.join(lines) + '\n]\n' if lines else '[]\n'


def module_array_to_json(csv_path, json_path=None):
    '''
    Convert the CSV module array at ``csv_path`` to JSON records at ``json_path`` (default:
    the same name with ``.json``). Returns the JSON path.
    '''
    csv_path = str(csv_path)
    if json_path is None:
        json_path = os.path.splitext(csv_path)[0] + '.json'
    records = read_module_array_records(csv_path)
    with open(json_path, 'w', encoding='utf-8') as f:
        f.write(dump_vessel_records(records))
    return str(json_path)


def main(argv=None):
    '''``python -m libcuflynx.utilities.config_schemas to-json <csv>...``'''
    parser = argparse.ArgumentParser(
        prog='python -m libcuflynx.utilities.config_schemas',
        description='Tools for libcuflynx module arrays and module configs.')
    commands = parser.add_subparsers(dest='command', required=True)
    to_json = commands.add_parser(
        'to-json', help='convert CSV module arrays to JSON records, written next to each CSV')
    to_json.add_argument('csv', nargs='+', help='CSV module array(s) to convert')
    args = parser.parse_args(argv)
    if args.command == 'to-json':
        for csv_path in args.csv:
            print(module_array_to_json(csv_path))
    return 0


if __name__ == '__main__':
    sys.exit(main())
