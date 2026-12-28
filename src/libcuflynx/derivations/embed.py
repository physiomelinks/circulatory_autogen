'''
CellML derivations embedded in a generated model.

Generation reads ``<prefix>_derivations.json`` beside the model's parameters file and puts each
``cellml`` derivation into the model as a component ``derivation_<name>``: its equations run in
the simulation, so a derived parameter follows its inputs when they change (in a calibration
too). Each output parameter the derivation sets is connected from that component and is no
longer a parameter of the model; an output calibrated or set by hand (origin ``calibrated`` or
``set_by_hand``) stays a parameter.

Every constant of the derivation model gets a source:

* a ``parameter`` input reads the model's parameter, or the component of the derivation whose
  output it is, so derivations chain;
* an ``input_item`` or ``data_item`` input, and each fixed constant, becomes a parameter of the
  model, ``derivation_<name>/<symbol>`` in the parameters file, which can be edited and
  calibrated. Its value is the parameters file's when it has one, otherwise the obs_data item's
  (converted to the variable's units) or the fixed constant's initial value.

A ``python`` derivation is not a component: its outputs stay parameters of the model, and
the model's simulation helper calls its function before a simulation whenever a parameter it
reads has been set (:mod:`.runtime`), so a calibration may vary its inputs. Its obs_data inputs
and fixed constants (``{name, value, units}``) are parameters of the model as a CellML
derivation's are, ``derivation_<name>/<symbol>``, valued by the parameters file, else the
obs_data item (in its own units) or the constant's ``value``. It may not read the output of an
embedded CellML derivation, which is not a parameter. The model holds the values the derivations give its
parameters, and a component that names them (:data:`RUNTIME_MARK`). Generation writes the generated model's
python derivations, with the names its parameters file gives their parameters, to
``<prefix>_python_derivations.json``
(:data:`RUNTIME_SUFFIX`) with a copy of each function's file.

The parameterisations a module array's instances use may have derivations too
(:func:`library_sources`). Each instance gets its own copy, the component
``<instance>__derivation_<name>``, with its parameters named as the instance's
(:meth:`DerivationsSource.host_ref`) and its own parameters ``<instance>/derivation_<name>/<symbol>``,
whose value is the model file's, else the parameterisation's ``derivation_<name>/<symbol>``. An
output the model file gives a ``calibrated`` or ``set_by_hand`` value stays a parameter.
'''

import json
import os
import re
import shutil
from dataclasses import dataclass, field

import libcellml as lc
import numpy as np

from libcuflynx.derivations.cellml_method import (DerivationModelError, load_derivation_model,
                                                  units_factor)
from libcuflynx.derivations.core import (DERIVATIONS_SUFFIX, OWN_PREFIX, Derivation,
                                         derivations_file_for, is_kept, is_series,
                                         load_derivations, load_obs_items, order_derivations,
                                         parameter_path, read_parameters, resolve_inputs)
from libcuflynx.derivations.python_method import (derivation_function, evaluate_python,
                                                  python_files, split_python_spec)
from libcuflynx.errors import CAInputError
from libcuflynx.generators.naming import make_identifier
from libcuflynx.utilities import parameters_file as pf
from libcuflynx.utilities.parameter_names import (LEVEL_SEPARATOR, check_instance_name,
                                                  flat_name, model_name)
from libcuflynx.utilities.parameterisations import GLOBAL_PREFIX

COMPONENT_PREFIX = OWN_PREFIX
#: where a generated model keeps the files of its derivations
GENERATED_DIR = 'derivations'
#: a generated model's python derivations (:mod:`.runtime` reads it)
RUNTIME_SUFFIX = '_python_derivations.json'
#: the component of a generated model that names its python derivations, one constant each, so a
#: copy of the model without the RUNTIME_SUFFIX file is refused (:mod:`.runtime`)
RUNTIME_MARK = 'cuflynx_python_derivations'
_CELLML_2_NS = 'http://www.cellml.org/cellml/2.0#'
_CELLML_1_1_NS = 'http://www.cellml.org/cellml/1.1#'
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*$')


def read_only(values):
    '''``values`` as a float array a derivation function cannot change: every call gets it.'''
    array = np.asarray(values, dtype=np.float64)
    array.setflags(write=False)
    return array


@dataclass
class EmbeddedDerivation:
    '''One derivation as a component of the generated model.'''
    derivation: Derivation
    entry: dict             # its entry in the host's derivations file; None: a library's
    component: str          # derivation_<name>
    model: object           # the flattened libCellML model
    units: dict             # symbol -> units name, every variable of the component
    sources: dict           # constant symbol -> (component, variable) it is connected from
    outputs: dict           # output symbol -> model name of the parameter it sets

    def component_xml(self):
        '''The component in CellML 1.1, as the generated model writes it: constants
        ``public_interface="in"`` with no initial value, outputs ``public_interface="out"``.'''
        lines = [f'<component name="{self.component}">\n']
        for symbol, units in self.units.items():
            interface = (' public_interface="in"' if symbol in self.sources else
                         ' public_interface="out"' if symbol in self.outputs else '')
            lines.append(f'   <variable name="{symbol}" units="{units}"{interface}/>\n')
        math = self.model.component(0).math().replace(_CELLML_2_NS, _CELLML_1_1_NS)
        lines += [math.strip(), '\n</component>\n']
        return ''.join(lines)


@dataclass
class PythonDerivation:
    '''One python derivation of a generated model, its parameters named as the parameters
    file names them (``systemic_T/C_T``, ``derivation_C_T/k``).'''
    derivation: Derivation
    entry: dict             # its entry in the host's derivations file; None: a library's
    folder: str             # where the generated model keeps a copy of its file
    inputs: dict            # input or fixed constant symbol -> its parameter (file name)
    outputs: dict           # output symbol -> the parameter it sets (file name)
    units: dict             # symbol -> units, of inputs, series, fixed constants and outputs
    series: dict = field(default_factory=dict)  # series input symbol -> {'t', 'value'} arrays
    kept: tuple = ()        # output symbols whose parameter is kept (calibrated, set by hand)

    def runtime_entry(self):
        '''Its entry in ``<prefix>_python_derivations.json``.'''
        file, function = split_python_spec(self.derivation.spec, self.derivation.base_dir)
        python = function if file is None else \
            f'{GENERATED_DIR}/{self.folder}/{os.path.basename(file)}:{function}'
        entry = {'name': self.derivation.name, 'python': python, 'inputs': self.inputs,
                 'outputs': self.outputs, 'units': self.units}
        if self.kept:
            entry['kept_outputs'] = list(self.kept)
        if self.series:
            entry['series'] = {s: {k: v.tolist() for k, v in data.items()}
                               for s, data in self.series.items()}
        return entry


def _copy_files(files, target_dir, written=None):
    '''Copy ``files`` (absolute) into ``target_dir`` at their paths relative to their common
    folder, adding each copy to the set ``written`` if given; the first one's relative path,
    with ``/``.'''
    root = os.path.commonpath([os.path.dirname(f) for f in files])
    for file in files:
        target = os.path.join(target_dir, os.path.relpath(file, root))
        if written is not None:
            written.add(os.path.realpath(target))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not (os.path.exists(target) and os.path.samefile(file, target)):
            shutil.copyfile(file, target)
    return os.path.relpath(files[0], root).replace(os.sep, '/')


@dataclass
class EmbeddingPlan:
    '''The derivations a generated model embeds (``plan_embedding``).'''
    embedded: list                                  # EmbeddedDerivation, in evaluation order
    derived: dict = field(default_factory=dict)     # model name -> (component, symbol)
    rows: list = field(default_factory=list)        # rows of the derivations' own parameters
    required: dict = field(default_factory=dict)    # model name -> const_type, parameters read
    file_names: dict = field(default_factory=dict)  # model name -> name in the parameters file
    accepted: dict = field(default_factory=dict)    # vessel -> {variable: kind}, extra names
    own: dict = field(default_factory=dict)         # model name -> derivation of its own parameter
    python: list = field(default_factory=list)      # PythonDerivation, in evaluation order

    def units(self):
        '''``{name: libCellML Units}`` the derivation models define. DerivationModelError when
        two define one name differently.'''
        found = {}
        for e in self.embedded:
            for i in range(e.model.unitsCount()):
                units = e.model.units(i)
                other = found.get(units.name())
                if other is not None and not lc.Units.equivalent(other, units):
                    raise CAInputError(f"derivation '{e.derivation.name}' defines units "
                                       f"'{units.name()}' unlike another derivation does.")
                found.setdefault(units.name(), units)
        return found

    def mark_xml(self):
        '''The CellML 1.1 component :data:`RUNTIME_MARK`, with a constant named for each python
        derivation; '' without any.'''
        if not self.python:
            return ''
        names = sorted({make_identifier(p.folder) for p in self.python})
        return (f'<component name="{RUNTIME_MARK}">\n'
                + ''.join(f'<variable initial_value="1" name="{name}" units="dimensionless"/>\n'
                          for name in names) + '</component>\n')

    def python_values(self, values):
        '''``{model name: value}`` of every parameter a python derivation sets, evaluated from
        ``values`` (``{model name: value}`` of the model's parameters). A derivation that reads
        a parameter with no number is left out, and so is one that reads its outputs.'''
        known = {}
        for name, value in values.items():
            try:
                known[name] = float(value)
            except (TypeError, ValueError):
                continue
        found = {}
        for p in self.python:
            inputs = {s: known.get(model_name(ref)) for s, ref in p.inputs.items()}
            outputs = {s: model_name(ref) for s, ref in p.outputs.items()}
            if None in inputs.values():
                for name in outputs.values():
                    known.pop(name, None)
                continue
            inputs.update((s, {k: read_only(v) for k, v in data.items()})
                          for s, data in p.series.items())
            result = evaluate_python(p.derivation.spec, p.derivation.base_dir, inputs, p.units,
                                     [*p.outputs, *p.kept])
            for symbol, name in outputs.items():
                found[name] = known[name] = result[symbol]
        return found

    def write_generated(self, output_dir, prefix):
        '''Write into ``output_dir`` ``<prefix>_derivations.json`` with the embedded and python
        derivations of the host's file, each reading a copy of its files (a CellML model with
        the files it imports, at the same relative paths; a Python file) from
        ``derivations/<name>/`` there, so the generated parameters file regenerates the same
        model; and ``<prefix>_python_derivations.json`` with every python derivation, a
        library's too, for the simulation helper (:mod:`.runtime`). A file with nothing to list
        is not written (and an old one removed).'''
        copies = os.path.join(output_dir, GENERATED_DIR)
        entries, previous, written = [], _previous_python_copies(output_dir, prefix), set()
        # a library's derivations are read from the library again
        for e in (e for e in self.embedded if e.entry is not None):
            relative = _copy_files(e.derivation.files(), os.path.join(copies, e.derivation.name))
            entries.append(dict(e.entry, cellml=f'{GENERATED_DIR}/{e.derivation.name}/{relative}'))
        for p in self.python:
            files = p.derivation.files()
            if files:
                _copy_files(files, os.path.join(copies, p.folder), written)
            if p.entry is not None:
                entries.append(dict(p.entry, python=p.runtime_entry()['python']))
        _remove_copies(previous - written, copies)
        remove_generated(output_dir, prefix)
        for suffix, listed in ((DERIVATIONS_SUFFIX, entries),
                               (RUNTIME_SUFFIX, [p.runtime_entry() for p in self.python])):
            if listed:
                with open(os.path.join(output_dir, prefix + suffix), 'w', encoding='utf-8') as f:
                    json.dump({'derivations': listed}, f, indent=2)
                    f.write('\n')


def _global_or_path(name):
    '''The parameters-file name ``name`` with ``global/X`` written ``X``: a global.'''
    name = str(name)
    return name[len(GLOBAL_PREFIX):] if name.startswith(GLOBAL_PREFIX) else name


def _kind(name):
    return 'constant' if '/' in _global_or_path(name) else 'global_constant'


def _accept(accepted, name, component):
    '''Add the parameters-file name ``name`` to ``accepted`` (``host_model_names``' vessels).'''
    from libcuflynx.utilities.parameter_names import flat_name, split_path_name
    name = _global_or_path(name)
    path, variable = split_path_name(name) if '/' in name else ([], name)
    vessel = flat_name(path) if path else component
    accepted.setdefault(vessel, {}).setdefault(variable, _kind(name))


def _accept_derivation(accepted, derivation, component):
    '''Add to ``accepted`` every parameter ``derivation`` reads or sets: names the parameters
    file may hold.'''
    for kind, ref in derivation.inputs.values():
        if kind == 'parameter':
            _accept(accepted, ref, component)
    for ref in derivation.outputs.values():
        _accept(accepted, ref, component)


def unembedded_accepted(derivations_path):
    '''``host_model_names``' vessels naming the parameters the derivations of
    ``derivations_path`` read or set, for a model generated without them (a calibration
    workflow's target): its parameters file may still hold them, and those no module has are
    left out of the model.'''
    accepted = {}
    for d in load_derivations(derivations_path):
        _accept_derivation(accepted, d, flat_name((COMPONENT_PREFIX + d.name,)))
    return accepted


def _previous_python_copies(output_dir, prefix):
    '''The Python files, as real paths, that the generated model's last generation copied into
    ``output_dir`` for its python derivations (as its ``<prefix>_python_derivations.json``
    lists them): each function's copy and the helpers it imports.'''
    path = os.path.join(output_dir, prefix + RUNTIME_SUFFIX)
    if not os.path.isfile(path):
        return set()
    with open(path, encoding='utf-8') as f:
        entries = json.load(f).get('derivations', [])
    files = set()
    for entry in entries:
        file, _ = split_python_spec(entry['python'], output_dir)
        if file is not None and os.path.isfile(file):
            files.update(os.path.realpath(f) for f in python_files(file))
    return files


def _remove_copies(files, copies):
    '''Remove ``files`` that are in the folder ``copies``, and the folders they leave empty;
    never a file outside it.'''
    copies = os.path.realpath(copies)
    for file in files:
        if not (file.startswith(copies + os.sep) and os.path.isfile(file)):
            continue
        os.remove(file)
        folder = os.path.dirname(file)
        while folder != copies and not os.listdir(folder):
            os.rmdir(folder)
            folder = os.path.dirname(folder)


def remove_generated(output_dir, prefix):
    '''Remove a generated model's derivations files (a model with no derivations has none).'''
    for suffix in (DERIVATIONS_SUFFIX, RUNTIME_SUFFIX):
        path = os.path.join(output_dir, prefix + suffix)
        if os.path.isfile(path):
            os.remove(path)


@dataclass
class DerivationsSource:
    '''A derivations file a generated model embeds: the host's, beside the model's parameters
    file, or that of the parameterisation a module-array instance uses.'''
    path: str                       # the derivations file
    instance: tuple = ()            # the instance's path in the model; () for the host's
    parameterisation: dict = None   # the parameterisation's parameters document
    supermodule: bool = False
    module_globals: frozenset = frozenset()  # a component module's global constants

    def host_ref(self, ref, what):
        '''The parameter written ``ref`` in this file, as the model's parameters file names it:
        a supermodule's ``lv/E_A`` is ``<instance>/lv/E_A``, a component module's own ``C`` is
        ``<instance>/C``; a global (``global/X``, a plain name in a supermodule's file, a
        component's global constant) keeps its name.'''
        if not self.instance or ref.startswith(GLOBAL_PREFIX):
            return ref
        parts = tuple(ref.split('/'))
        if self.supermodule:
            return GLOBAL_PREFIX + ref if len(parts) == 1 else '/'.join(self.instance + parts)
        if len(parts) > 1:
            raise CAInputError(f"{what}: parameter '{ref}': a module's parameterisation names "
                               f"its own variables ('C') and globals ('global/X').")
        return GLOBAL_PREFIX + ref if ref in self.module_globals else \
            '/'.join(self.instance + parts)

    def host_form(self, d):
        '''The derivation ``d`` of this file with every parameter named as the model's
        parameters file names it, and its name qualified by the instance (``heart/la_E_A``).'''
        if not self.instance:
            return d
        what = f"{self.path}: derivation '{d.name}'"
        inputs = {s: (k, self.host_ref(r, what) if k == 'parameter' else r)
                  for s, (k, r) in d.inputs.items()}
        outputs = {s: self.host_ref(r, what) for s, r in d.outputs.items()}
        return Derivation('/'.join(self.instance + (d.name,)), inputs, outputs, d.method, d.spec,
                          d.base_dir, d.comment, d.fixed_constants, d.fixed_info)


def library_sources(records, vessels, supermodule_registry, component_registry, where):
    '''The :class:`DerivationsSource` of every parameterisation with a derivations file that the
    model uses: those of the supermodule instances among ``records`` (the module array as
    written) and of the component modules among ``vessels`` (its expanded records, dicts).'''
    from libcuflynx.utilities.parameterisations import (global_constants,
                                                       used_parameterisation_path)
    found = []
    pairs = [(r, supermodule_registry or {}, True) for r in records] + \
        [(v, component_registry or {}, False) for v in vessels]
    for record, registry, supermodule in pairs:
        entry = registry.get((record['module_type'], record['module_subtype']))
        if entry is None or not entry.get('config_path'):
            continue
        named = record.get('parameterisation')
        used = {'parameterisation': named} if isinstance(named, str) and named else {}
        path = used_parameterisation_path(entry, used, f'{where}: "{record["name"]}"')
        if path is None or not os.path.isfile(derivations_file_for(path)):
            continue
        found.append(DerivationsSource(
            derivations_file_for(path), tuple(str(record['name']).split(LEVEL_SEPARATOR)),
            read_parameters(path), supermodule,
            frozenset() if supermodule else frozenset(global_constants(entry))))
    return found


def derived_outputs(parameters_path, library=()):
    '''``{model name: derivation name}`` of every parameter a derivation sets in the model
    generated from ``parameters_path``: those of the derivations file beside it and of the
    ``library`` derivations (:func:`library_sources`), ``cellml`` and ``python`` alike, a library
    one named as its instance's (``heart/la_E_A``). An output the parameters file gives a kept
    value (``is_kept``) is not derived. CAInputError for a derivations file that cannot be read.'''
    host = derivations_file_for(parameters_path)
    sources = ([DerivationsSource(host)] if os.path.isfile(host) else []) + list(library)
    if not sources:
        return {}
    doc = read_parameters(parameters_path)
    found = {}
    for source in sources:
        try:
            loaded = load_derivations(source.path)
        except ValueError as e:
            raise CAInputError(f'{source.path}: {e}') from None
        for d in map(source.host_form, loaded):
            for name in d.outputs.values():
                if not is_kept(pf.get_leaf(doc, list(parameter_path(doc, name)))):
                    found[model_name(name)] = d.name
    return found


def plan_embedding(parameters_path, obs_data_path=None, library=(), require_obs=True):
    '''The :class:`EmbeddingPlan` of the derivations file beside ``parameters_path`` and of the
    ``library`` derivations (:func:`library_sources`), or None when there are none (a plan may
    embed nothing and only name parameters the file holds for its python derivations).
    ``obs_data_path`` gives the values of obs_data inputs whose parameter the parameters file
    does not hold yet; with ``require_obs`` False and no ``obs_data_path``, such a row has the
    value None (a listing, not a model). CAInputError for a derivation that cannot be embedded.

    A library derivation ``n`` of the instance ``heart`` is the component
    ``heart__derivation_n``, with its own parameters ``heart/derivation_n/<symbol>``: the model's
    file's value, else its parameterisation's (``derivation_n/<symbol>`` there). Its output is
    not derived when the model's file gives it a calibrated or a set_by_hand value.'''
    host = derivations_file_for(parameters_path)
    sources = ([DerivationsSource(host)] if os.path.isfile(host) else []) + list(library)
    if not sources:
        return None
    doc = read_parameters(parameters_path)
    derivations, info, local_form = [], {}, {}
    for source in sources:
        try:
            loaded = load_derivations(source.path)
            with open(source.path, encoding='utf-8-sig') as f:
                entries = {e['name']: e for e in json.load(f)['derivations']}
        except ValueError as e:
            raise CAInputError(f'{source.path}: {e}') from None
        for d in loaded:
            qualified = source.host_form(d)
            derivations.append(qualified)
            local_form[qualified.name] = d
            info[qualified.name] = (source, d.name, None if source.instance else entries[d.name])
    try:
        ordered = order_derivations(derivations, doc)
    except ValueError as e:
        raise CAInputError(f'{", ".join(s.path for s in sources)}: {e}') from None

    def component_of(d):
        source, local, _ = info[d.name]
        return flat_name(source.instance + (COMPONENT_PREFIX + local,))

    plan = EmbeddingPlan([])
    obs_items = None
    for d in derivations:
        _accept_derivation(plan.accepted, d, component_of(d))

    def own_parameter(d, source, symbol, kind, ref, what, units, fixed_value):
        """The model name of the derivation's own parameter ``symbol`` (an obs_data input or a
        fixed constant), adding it to the plan and, unless the parameters file has it, its row:
        the parameterisation's value, else ``fixed_value()`` for a fixed constant, else the
        obs_data item's, converted by ``units`` (``(units, factor of the item's units)``) or,
        None, in its own units."""
        nonlocal obs_items
        local = info[d.name][1]
        level = COMPONENT_PREFIX + local
        own_path = list(source.instance) + [level, symbol]
        file_name = '/'.join(own_path)
        name = model_name(file_name)
        plan.required[name] = 'constant'
        plan.file_names[name] = file_name
        plan.accepted.setdefault(component_of(d), {})[symbol] = 'constant'
        plan.own[name] = d.name
        if pf.get_leaf(doc, own_path) is not None:
            return name  # the parameters file's value
        row = {'variable_name': name}
        given = pf.get_leaf(source.parameterisation, [level, symbol]) \
            if source.parameterisation else None
        if given is not None:
            # the parameterisation's value
            row.update(value=str(given['value']),
                       units=given.get('units') or (units[0] if units else ''),
                       origin=given.get('origin', ''), reason=given.get('reason', ''),
                       data_reference=given.get('data_reference')
                       or f'{source.path}: {level}/{symbol}')
        elif kind == 'fixed':
            value, row['units'] = fixed_value()
            info_ = d.fixed_info.get(symbol, {})
            row.update(value=repr(value), origin=info_.get('origin', ''),
                       reason=info_.get('reason', ''),
                       data_reference=info_.get('data_reference')
                       or f'{local} derivation: fixed constant')
        elif obs_data_path is None and not require_obs:
            row.update(value=None, units=units[0] if units else '', origin=pf.MEASURED,
                       data_reference=f'obs_data {kind} {ref}')
        else:
            if obs_data_path is None:
                raise CAInputError(
                    f"{what}: input '{symbol}' reads {kind} '{ref}', and the parameters "
                    f"file has no {file_name} yet. Give param_id_obs_path in the user "
                    f"inputs (its obs_data has the item), or add {file_name} to "
                    f"{parameters_path}.")
            if obs_items is None:
                obs_items = load_obs_items(obs_data_path)
            one = Derivation(d.name, {symbol: (kind, ref)}, {}, d.method, d.spec, d.base_dir)
            try:
                item = resolve_inputs(one, doc, obs_items)[symbol]
                factor = units[1](item['units']) if units else 1.0
            except ValueError as e:
                raise CAInputError(f'{what}: input {symbol!r}: {e}') from None
            row.update(value=repr(item['value'] * factor),
                       units=units[0] if units else item['units'], origin=pf.MEASURED,
                       data_reference=item['data_reference'] or f'obs_data {kind} {ref}')
        if not row['units'] and row['value'] is not None:
            raise CAInputError(f"{what}: {file_name} needs units; give them in the parameters "
                               f"file.")
        plan.rows.append(row)
        return name

    def series_input(d, symbol, kind, ref, what):
        """The ``{'t', 'value'}`` of the obs_data input ``symbol`` of ``d`` when its item is a
        series, else None (and None without ``obs_data_path``: the input is then taken for a
        number)."""
        nonlocal obs_items
        if obs_data_path is None:
            return None
        if obs_items is None:
            obs_items = load_obs_items(obs_data_path)
        item = obs_items[kind].get(ref)
        if item is None or not is_series(item):
            return None
        one = Derivation(d.name, {symbol: (kind, ref)}, {}, d.method, d.spec, d.base_dir)
        try:
            return resolve_inputs(one, doc, obs_items)[symbol]
        except ValueError as e:
            raise CAInputError(f'{what}: input {symbol!r}: {e}') from None

    for d in ordered:
        source, local, entry = info[d.name]
        level = COMPONENT_PREFIX + local
        component = component_of(d)
        what = f"{source.path}: derivation '{local}'" + (
            f" of {'/'.join(source.instance)}" if source.instance else '')
        try:
            check_instance_name(level, what)
        except ValueError as e:
            raise CAInputError(str(e)) from None
        outputs = {s: model_name(name) for s, name in d.outputs.items()
                   if not is_kept(pf.get_leaf(doc, list(parameter_path(doc, name))))}
        if not outputs:
            continue
        if d.method == 'python':
            plan.python.append(_plan_python(plan, d, local_form[d.name], source, entry,
                                            component, outputs, what, doc, own_parameter,
                                            series_input))
            continue
        if not _IDENTIFIER.match(component):
            raise CAInputError(f'{what}: an embedded derivation is a component of the model, '
                               f'{component}, so its name is letters, digits and "_".')
        try:
            model, analysed = load_derivation_model(d.files()[0])
        except DerivationModelError as e:
            raise CAInputError(f'{what}: {e}') from None
        if model.componentCount() != 1 or model.component(0).componentCount():
            raise CAInputError(f'{what}: an embedded derivation model is one component (its '
                               f'equations all in it, no child components); this one has '
                               f'{model.componentCount()} at the top.')
        units = {}
        cellml = model.component(0)
        for i in range(cellml.variableCount()):
            variable = cellml.variable(i)
            units[variable.name()] = variable.units().name()
        constants = {v.variable().name() for v in analysed.constants()}
        computed = {v.variable().name() for v in analysed.computedConstants()}
        for symbol in d.outputs:
            if symbol not in computed:
                raise CAInputError(f"{what}: output '{symbol}' is not computed by the model; an "
                                   f"output is computed from the inputs.")
        unknown = sorted(s for s in list(d.inputs) + list(d.fixed_constants)
                         if s not in constants)
        if unknown:
            raise CAInputError(f'{what}: {", ".join(repr(s) for s in unknown)} is not a constant '
                               f'of the model; an input or fixed constant is a constant.')
        missing = sorted(constants - set(d.inputs) - set(d.fixed_constants))
        if missing:
            raise CAInputError(f'{what}: constant(s) {", ".join(repr(m) for m in missing)} of '
                               f'the model are not given; name each in inputs or '
                               f'fixed_constants.')

        sources = {}
        for symbol in sorted(constants):
            kind, ref = d.inputs.get(symbol, ('fixed', symbol))
            if kind == 'parameter':
                name = model_name(ref)
                if name in plan.derived:
                    sources[symbol] = plan.derived[name]
                    continue
                const_type = _kind(ref)
                plan.required[name] = const_type
                plan.file_names[name] = ref
                sources[symbol] = ('parameters' if const_type == 'constant'
                                   else 'parameters_global', name)
                continue

            def initial_value(symbol=symbol):
                try:
                    return float(cellml.variable(symbol).initialValue()), units[symbol]
                except ValueError:
                    raise CAInputError(f"{what}: fixed constant '{symbol}' has no number as its "
                                       f"initial value.") from None

            # an obs_data input or a fixed constant: a parameter of the derivation's own
            name = own_parameter(
                d, source, symbol, kind, ref, what,
                (units[symbol], lambda item_units, symbol=symbol:
                 units_factor(model, units[symbol], item_units)), initial_value)
            sources[symbol] = ('parameters', name)
        embedded = EmbeddedDerivation(d, entry, component, model, units, sources, outputs)
        plan.embedded.append(embedded)
        for symbol, name in outputs.items():
            plan.derived[name] = (component, symbol)
    return plan


def _plan_python(plan, d, local, source, entry, component, outputs, what, doc, own_parameter,
                 series_input):
    """The :class:`PythonDerivation` of the python derivation ``d`` (host form; ``local`` as
    its file writes it), adding the parameters it reads and its own to ``plan``. A series
    input is not a parameter: its data goes in the derivation's runtime entry."""
    try:
        derivation_function(d.spec, d.base_dir)
    except ValueError as e:
        raise CAInputError(f'{what}: {e}') from None
    inputs, units, series = {}, {}, {}

    def leaf_units(ref, local_ref):
        leaf = pf.get_leaf(doc, list(parameter_path(doc, ref)))
        if leaf is None and source.parameterisation is not None:
            # a library derivation's parameter the model's file leaves to the parameterisation
            leaf = pf.get_leaf(source.parameterisation,
                               list(parameter_path(source.parameterisation, local_ref)))
        return str((leaf or {}).get('units') or '').strip()

    for symbol, (kind, ref) in d.inputs.items():
        if kind == 'parameter':
            name = model_name(ref)
            if name in plan.derived:
                raise CAInputError(
                    f"{what}: input '{symbol}' reads {ref}, which the embedded cellml "
                    f"derivation {plan.derived[name][0]} sets in the simulation, so it is not a "
                    f"parameter; a python derivation reads parameters. Make that derivation "
                    f"python too, or read its inputs.")
            plan.required[name] = _kind(ref)
            plan.file_names[name] = ref
            inputs[symbol], units[symbol] = name, leaf_units(ref, local.inputs[symbol][1])
        elif (found := series_input(d, symbol, kind, ref, what)) is not None:
            series[symbol], units[symbol] = found['value'], found['units']
        else:
            inputs[symbol] = own_parameter(d, source, symbol, kind, ref, what, None, None)
            units[symbol] = ''
    for symbol, info in d.fixed_info.items():
        inputs[symbol] = own_parameter(d, source, symbol, 'fixed', symbol, what,
                                       (info['units'], None),
                                       lambda info=info: (float(info['value']), info['units']))
        units[symbol] = info['units']
    for symbol, ref in d.outputs.items():
        units[symbol] = leaf_units(ref, local.outputs[symbol])
    # an obs_data input's units are its row's (the parameters file's, else the item's)
    rows = {row['variable_name']: row for row in plan.rows}
    for symbol, name in inputs.items():
        if not units[symbol]:
            leaf = pf.get_leaf(doc, plan.file_names[name].split('/'))
            units[symbol] = str((leaf or rows.get(name) or {}).get('units') or '')
    # the helpers set parameters by the names the parameters file gives them
    return PythonDerivation(d, entry, d.name if entry is not None else component,
                            {s: plan.file_names[name] for s, name in inputs.items()},
                            {s: d.outputs[s] for s in outputs}, units, series,
                            tuple(sorted(set(d.outputs) - set(outputs))))


def units_blocks(plan, existing):
    '''The CellML 1.1 ``<units>`` blocks to add to a generated units file, which defines
    ``existing`` (``[(name, block)]``): each units the derivation models define that the file
    does not, as ``[(name, block)]``. CAInputError for a name the file defines differently.'''
    known = lc.Parser(False).parseModel(
        f'<model xmlns="{_CELLML_1_1_NS}" name="units">'
        + ''.join(block for _, block in existing) + '</model>')
    added = []
    for name, units in plan.units().items():
        there = known.units(name)
        if there is not None:
            if not lc.Units.equivalent(there, units):
                raise CAInputError(f"a derivation defines units '{name}' unlike the model's "
                                   f"units files do; give the derivation's units another name.")
            continue
        added.append((name, _units_xml(units)))
    return added


def _number(x):
    return repr(float(x)).removesuffix('.0') if float(x) == int(float(x)) else repr(float(x))


def _units_xml(units):
    if units.isBaseUnit():
        return f'<units base_units="yes" name="{units.name()}"/>'
    parts = []
    for i in range(units.unitCount()):
        reference, prefix, exponent, multiplier, _ = units.unitAttributes(i)
        attrs = f'units="{reference}"'
        if prefix:
            attrs += f' prefix="{prefix}"'
        if exponent != 1.0:
            attrs += f' exponent="{_number(exponent)}"'
        if multiplier != 1.0:
            attrs += f' multiplier="{_number(multiplier)}"'
        parts.append(f'<unit {attrs}/>')
    return f'<units name="{units.name()}">{"".join(parts)}</units>'
