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

``python`` derivations are not embedded: their outputs keep their cached values.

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

from libcuflynx.derivations.cellml_method import (DerivationModelError, load_derivation_model,
                                                  units_factor)
from libcuflynx.derivations.core import (DERIVATIONS_SUFFIX, Derivation, derivations_file_for,
                                         is_kept, load_derivations, load_obs_items,
                                         order_derivations, parameter_path, read_parameters,
                                         resolve_inputs)
from libcuflynx.errors import CAInputError
from libcuflynx.utilities import parameters_file as pf
from libcuflynx.utilities.parameter_names import (LEVEL_SEPARATOR, check_instance_name,
                                                  flat_name, model_name)
from libcuflynx.utilities.parameterisations import GLOBAL_PREFIX

COMPONENT_PREFIX = 'derivation_'
#: where a generated model keeps the flattened CellML of its embedded derivations
GENERATED_DIR = 'derivations'
_CELLML_2_NS = 'http://www.cellml.org/cellml/2.0#'
_CELLML_1_1_NS = 'http://www.cellml.org/cellml/1.1#'
_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*$')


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
class EmbeddingPlan:
    '''The derivations a generated model embeds (``plan_embedding``).'''
    embedded: list                                  # EmbeddedDerivation, in evaluation order
    derived: dict = field(default_factory=dict)     # model name -> (component, symbol)
    rows: list = field(default_factory=list)        # rows of the derivations' own parameters
    required: dict = field(default_factory=dict)    # model name -> const_type, parameters read
    file_names: dict = field(default_factory=dict)  # model name -> name in the parameters file
    accepted: dict = field(default_factory=dict)    # vessel -> {variable: kind}, extra names
    own: dict = field(default_factory=dict)         # model name -> derivation of its own parameter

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

    def write_generated(self, output_dir, prefix):
        '''Write ``<prefix>_derivations.json`` into ``output_dir`` with the embedded derivations
        of the host's file (none: no file),
        each reading a copy of its CellML files (with the files they import, at the same relative
        paths) from ``derivations/<name>/`` there, so the generated parameters file regenerates
        the same model.'''
        copies = os.path.join(output_dir, GENERATED_DIR)
        entries = []
        # a library's derivations are read from the library again
        for e in (e for e in self.embedded if e.entry is not None):
            files = e.derivation.files()
            root = os.path.commonpath([os.path.dirname(f) for f in files])
            for file in files:
                target = os.path.join(copies, e.derivation.name, os.path.relpath(file, root))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if not (os.path.exists(target) and os.path.samefile(file, target)):
                    shutil.copyfile(file, target)
            relative = os.path.relpath(files[0], root).replace(os.sep, '/')
            entries.append(dict(e.entry, cellml=f'{GENERATED_DIR}/{e.derivation.name}/{relative}'))
        if not entries:
            remove_generated(output_dir, prefix)
            return
        path = os.path.join(output_dir, f'{prefix}{DERIVATIONS_SUFFIX}')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'derivations': entries}, f, indent=2)
            f.write('\n')


def _kind(name):
    return 'constant' if '/' in str(name) else 'global_constant'


def _accept(accepted, name, component):
    '''Add the parameters-file name ``name`` to ``accepted`` (``host_model_names``' vessels).'''
    from libcuflynx.utilities.parameter_names import flat_name, split_path_name
    path, variable = split_path_name(name) if '/' in name else ([], name)
    vessel = flat_name(path) if path else component
    accepted.setdefault(vessel, {}).setdefault(variable, _kind(name))


def remove_generated(output_dir, prefix):
    '''Remove a generated model's derivations file (a model with nothing to embed has none).'''
    path = os.path.join(output_dir, f'{prefix}{DERIVATIONS_SUFFIX}')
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
    derivations, info = [], {}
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
        # every parameter a derivation reads or sets is a name the parameters file may hold
        for kind, ref in d.inputs.values():
            if kind == 'parameter':
                _accept(plan.accepted, ref, component_of(d))
        for ref in d.outputs.values():
            _accept(plan.accepted, ref, component_of(d))

    for d in ordered:
        if d.method != 'cellml':
            continue
        source, local, entry = info[d.name]
        level = COMPONENT_PREFIX + local
        component = component_of(d)
        what = f"{source.path}: derivation '{local}'" + (
            f" of {'/'.join(source.instance)}" if source.instance else '')
        if not _IDENTIFIER.match(component):
            raise CAInputError(f'{what}: an embedded derivation is a component of the model, '
                               f'{component}, so its name is letters, digits and "_".')
        try:
            check_instance_name(level, what)
        except ValueError as e:
            raise CAInputError(str(e)) from None
        outputs = {s: model_name(name) for s, name in d.outputs.items()
                   if not is_kept(pf.get_leaf(doc, list(parameter_path(doc, name))))}
        if not outputs:
            continue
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
            # an obs_data input or a fixed constant: a parameter of the derivation's own
            own_path = list(source.instance) + [level, symbol]
            file_name = '/'.join(own_path)
            name = model_name(file_name)
            plan.required[name] = 'constant'
            plan.file_names[name] = file_name
            plan.accepted.setdefault(component, {})[symbol] = 'constant'
            plan.own[name] = d.name
            sources[symbol] = ('parameters', name)
            if pf.get_leaf(doc, own_path) is not None:
                continue  # the parameters file's value
            row = {'variable_name': name, 'units': units[symbol]}
            given = pf.get_leaf(source.parameterisation, [level, symbol]) \
                if source.parameterisation else None
            if given is not None:
                # the parameterisation's value
                row.update(value=str(given['value']), units=given.get('units') or units[symbol],
                           origin=given.get('origin', ''), reason=given.get('reason', ''),
                           data_reference=given.get('data_reference')
                           or f'{source.path}: {level}/{symbol}')
            elif kind == 'fixed':
                info_ = d.fixed_info.get(symbol, {})
                try:
                    value = float(cellml.variable(symbol).initialValue())
                except ValueError:
                    raise CAInputError(f"{what}: fixed constant '{symbol}' has no number as its "
                                       f"initial value.") from None
                row.update(value=repr(value), origin=info_.get('origin', ''),
                           reason=info_.get('reason', ''),
                           data_reference=info_.get('data_reference')
                           or f'{local} derivation model: fixed constant')
            elif obs_data_path is None and not require_obs:
                row.update(value=None, origin=pf.MEASURED, data_reference=f'obs_data {kind} {ref}')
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
                    factor = units_factor(model, units[symbol], item['units'])
                except ValueError as e:
                    raise CAInputError(f'{what}: input {symbol!r}: {e}') from None
                row.update(value=repr(item['value'] * factor), origin=pf.MEASURED,
                           data_reference=item['data_reference'] or f'obs_data {kind} {ref}')
            plan.rows.append(row)
        embedded = EmbeddedDerivation(d, entry, component, model, units, sources, outputs)
        plan.embedded.append(embedded)
        for symbol, name in outputs.items():
            plan.derived[name] = (component, symbol)
    return plan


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
