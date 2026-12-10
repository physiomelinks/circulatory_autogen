'''
CellML derivations embedded in a generated model.

Generation reads ``<prefix>_derivations.json`` beside the model's parameters file and puts each
``cellml`` derivation into the model as a component ``derivation_<name>``: its equations run in
the simulation, so a derived parameter follows its inputs when they change (in a calibration
too). Each output parameter the derivation sets is connected from that component and is no
longer a parameter of the model; a calibrated output (origin ``calibrated``) stays a parameter.

Every constant of the derivation model gets a source:

* a ``parameter`` input reads the model's parameter, or the component of the derivation whose
  output it is, so derivations chain;
* an ``input_item`` or ``data_item`` input, and each fixed constant, becomes a parameter of the
  model, ``derivation_<name>/<symbol>`` in the parameters file, which can be edited and
  calibrated. Its value is the parameters file's when it has one, otherwise the obs_data item's
  (converted to the variable's units) or the fixed constant's initial value.

``python`` derivations are not embedded: their outputs keep their cached values.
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
                                         is_calibrated, load_derivations, load_obs_items,
                                         order_derivations, parameter_path, read_parameters,
                                         resolve_inputs)
from libcuflynx.errors import CAInputError
from libcuflynx.utilities import parameters_file as pf
from libcuflynx.utilities.parameter_names import check_instance_name, model_name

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
    entry: dict             # its entry in the derivations file, as written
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
        '''Write ``<prefix>_derivations.json`` into ``output_dir`` with the embedded derivations,
        each reading a copy of its CellML files (with the files they import, at the same relative
        paths) from ``derivations/<name>/`` there, so the generated parameters file regenerates
        the same model.'''
        copies = os.path.join(output_dir, GENERATED_DIR)
        entries = []
        for e in self.embedded:
            files = e.derivation.files()
            root = os.path.commonpath([os.path.dirname(f) for f in files])
            for file in files:
                target = os.path.join(copies, e.derivation.name, os.path.relpath(file, root))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if not (os.path.exists(target) and os.path.samefile(file, target)):
                    shutil.copyfile(file, target)
            relative = os.path.relpath(files[0], root).replace(os.sep, '/')
            entries.append(dict(e.entry, cellml=f'{GENERATED_DIR}/{e.derivation.name}/{relative}'))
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


def plan_embedding(parameters_path, obs_data_path=None):
    '''The :class:`EmbeddingPlan` of the derivations file beside ``parameters_path``, or None
    when there is none (a plan may embed nothing and only name parameters the file holds for
    its python derivations). ``obs_data_path`` gives the values of obs_data inputs whose parameter
    the parameters file does not hold yet. CAInputError for a derivation that cannot be
    embedded.'''
    derivations_path = derivations_file_for(parameters_path)
    if not os.path.isfile(derivations_path):
        return None
    where = derivations_path
    try:
        derivations = load_derivations(derivations_path)
        with open(derivations_path, encoding='utf-8-sig') as f:
            entries = {e['name']: e for e in json.load(f)['derivations']}
        doc = read_parameters(parameters_path)
        ordered = order_derivations(derivations, doc)
    except ValueError as e:
        raise CAInputError(f'{where}: {e}') from None

    plan = EmbeddingPlan([])
    obs_items = None
    for d in derivations:
        # every parameter a derivation reads or sets is a name the parameters file may hold
        for kind, ref in d.inputs.values():
            if kind == 'parameter':
                _accept(plan.accepted, ref, COMPONENT_PREFIX + d.name)
        for ref in d.outputs.values():
            _accept(plan.accepted, ref, COMPONENT_PREFIX + d.name)

    for d in ordered:
        if d.method != 'cellml':
            continue
        what = f"{where}: derivation '{d.name}'"
        component = COMPONENT_PREFIX + d.name
        if not _IDENTIFIER.match(component):
            raise CAInputError(f'{what}: an embedded derivation is a component of the model, '
                               f'{component}, so its name is letters, digits and "_".')
        try:
            check_instance_name(component, what)
        except ValueError as e:
            raise CAInputError(str(e)) from None
        outputs = {s: model_name(name) for s, name in d.outputs.items()
                   if not is_calibrated(pf.get_leaf(doc, list(parameter_path(doc, name))))}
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
            file_name = f'{component}/{symbol}'
            name = model_name(file_name)
            plan.required[name] = 'constant'
            plan.file_names[name] = file_name
            plan.accepted.setdefault(component, {})[symbol] = 'constant'
            sources[symbol] = ('parameters', name)
            if pf.get_leaf(doc, [component, symbol]) is not None:
                continue  # the parameters file's value
            row = {'variable_name': name, 'units': units[symbol]}
            if kind == 'fixed':
                info = d.fixed_info.get(symbol, {})
                try:
                    value = float(cellml.variable(symbol).initialValue())
                except ValueError:
                    raise CAInputError(f"{what}: fixed constant '{symbol}' has no number as its "
                                       f"initial value.") from None
                row.update(value=repr(value), origin=info.get('origin', ''),
                           reason=info.get('reason', ''),
                           data_reference=info.get('data_reference')
                           or f'{d.name} derivation model: fixed constant')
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
        embedded = EmbeddedDerivation(d, entries[d.name], component, model, units, sources,
                                      outputs)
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
