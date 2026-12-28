'''
Loading, ordering, evaluating and checking parameter derivations. See the package docstring.
'''

import json
import math
import os
from dataclasses import dataclass, field

from libcuflynx.schemas import DERIVATIONS_SCHEMA, OBS_DATA_SCHEMA
from libcuflynx.schemas.validation import validate
from libcuflynx.utilities import parameters_file as pf
from libcuflynx.utilities.obs_data_helpers import parse_input_items

DERIVATIONS_SUFFIX = '_derivations.json'
PARAMETERS_SUFFIX = '_parameters.json'
#: the relative tolerance within which a parameter's cached value matches its derivation
CACHE_RTOL = 1e-9
#: where an input's value comes from: one of these keys
INPUT_KINDS = ('parameter', 'input_item', 'data_item')
METHODS = ('cellml', 'python')
#: a derivation ``n``'s own parameters (its obs_data inputs and fixed constants) are
#: ``derivation_n/<symbol>`` in a parameters file
OWN_PREFIX = 'derivation_'


class DerivationError(ValueError):
    '''A derivations file, or a derivation's inputs or outputs, that cannot be used.'''


def derivations_file_for(parameters_path):
    '''``<name>_derivations.json`` beside ``<name>_parameters.json``.'''
    directory, base = os.path.split(str(parameters_path))
    stem = base[:-len(PARAMETERS_SUFFIX)] if base.endswith(PARAMETERS_SUFFIX) \
        else os.path.splitext(base)[0]
    return os.path.join(directory, stem + DERIVATIONS_SUFFIX)


def parameters_file_for(derivations_path):
    '''``<name>_parameters.json`` beside ``<name>_derivations.json``.'''
    directory, base = os.path.split(str(derivations_path))
    stem = base[:-len(DERIVATIONS_SUFFIX)] if base.endswith(DERIVATIONS_SUFFIX) \
        else os.path.splitext(base)[0]
    return os.path.join(directory, stem + PARAMETERS_SUFFIX)


@dataclass
class Derivation:
    '''One derivation of a derivations file.'''
    name: str
    inputs: dict            # symbol -> (kind, reference): kind in INPUT_KINDS
    outputs: dict           # symbol -> parameter path as written
    method: str             # 'cellml' or 'python'
    spec: str               # the cellml path or python 'file.py:function', as written
    base_dir: str           # the derivations file's directory
    comment: str = ''
    fixed_constants: tuple = ()  # constants that are not inputs (cellml: the file's value)
    # name -> {origin, data_reference, reason}, and for python {value, units}
    fixed_info: dict = field(default_factory=dict)

    def files(self):
        '''The files the method reads, absolute: the CellML model with the local CellML files it
        imports (recursively), or the Python file with the modules beside it that it imports
        (none for a shipped function).'''
        if self.method == 'cellml':
            from libcuflynx.utilities.cuflynx_study import _cellml_imports
            files = [os.path.normpath(os.path.join(self.base_dir, self.spec))]
            _cellml_imports(files[0], files)
            return files
        from libcuflynx.derivations.python_method import python_files, split_python_spec
        file, _ = split_python_spec(self.spec, self.base_dir)
        return python_files(file) if file else []


def load_derivations(source, base_dir=None):
    '''The derivations of ``source`` (a derivations file path, or its JSON object with
    ``base_dir`` the directory its paths are relative to), as a list of :class:`Derivation`.
    Checked against the schema; a name given twice, or a fixed constant that is also an input, is
    a DerivationError.'''
    if isinstance(source, dict):
        doc, where = source, 'derivations'
        base_dir = os.path.abspath(base_dir or os.getcwd())
    else:
        where = str(source)
        with open(source, encoding='utf-8-sig') as f:
            doc = json.load(f)
        base_dir = os.path.dirname(os.path.abspath(source))
    validate(DERIVATIONS_SCHEMA, doc, source=where, what='derivations file')
    derivations, names = [], set()
    for entry in doc['derivations']:
        if entry['name'] in names:
            raise DerivationError(f"{where}: derivation '{entry['name']}' is given twice.")
        names.add(entry['name'])
        method = next(m for m in METHODS if m in entry)
        inputs = {symbol: next(iter(ref.items())) for symbol, ref in entry['inputs'].items()}
        declared = [{'name': f} if isinstance(f, str) else f
                    for f in entry.get('fixed_constants') or ()]
        fixed = tuple(f['name'] for f in declared)
        if len(set(fixed)) != len(fixed):
            raise DerivationError(f"{where}: derivation '{entry['name']}' names a fixed constant "
                                  f"twice.")
        fixed_info = {f['name']: {k: v for k, v in f.items() if k != 'name'} for f in declared}
        both = [name for name in fixed if name in inputs]
        if both:
            raise DerivationError(f"{where}: derivation '{entry['name']}' names "
                                  f"{', '.join(repr(n) for n in both)} both as an input and in "
                                  f"fixed_constants; name each in one.")
        derivations.append(Derivation(entry['name'], inputs, dict(entry['outputs']), method,
                                      entry[method], base_dir, entry.get('comment', ''), fixed,
                                      fixed_info))
    return derivations


def read_parameters(path):
    '''A parameters file as its JSON object, numbers kept as text (``read_parameters_file``,
    accepting a model's file or a parameterisation).'''
    return pf.read_parameters_file(path, kind=pf.MODULE)


def parameter_path(doc, name):
    '''The path in ``doc`` of the parameter written ``name``: as ``name_path`` reads it, and a
    bare name not at the top of ``doc`` is a global.'''
    path = pf.name_path(name, pf.MODULE)
    if len(path) == 1 and pf.get_leaf(doc, path) is None:
        path = [pf.GLOBAL, path[0]]
    return tuple(path)


def _parameter_leaf(doc, name, what):
    leaf = pf.get_leaf(doc, list(parameter_path(doc, name)))
    if leaf is None:
        raise DerivationError(f"{what}: the parameters file has no parameter '{name}'; add it, "
                              f"with its units.")
    return leaf


def _number(value, what):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise DerivationError(f'{what} is {value!r}, not a number.') from None
    if not math.isfinite(number):
        raise DerivationError(f'{what} is {number}.')
    return number


def series_value(item, what):
    '''``{'t': ndarray, 'value': ndarray}`` of the series obs_data item ``item``: its samples
    (``value``, or the .npy file ``value_path``) and their times in seconds from the start of
    its sub-experiment, ``k * obs_dt`` as a calibration places them (``obs_dt`` defaults to the
    mean spacing of the .npy file ``t_path``).'''
    import numpy as np
    if item.get('value_path'):
        values = np.load(item['value_path'])
    elif item.get('value') is not None:
        values = item['value']
    else:
        raise DerivationError(f'{what}: the series has no value.')
    values = np.asarray(values, dtype=np.float64).ravel()
    obs_dt = item.get('obs_dt')
    if obs_dt is None and item.get('t_path'):
        t = np.load(item['t_path'])
        obs_dt = float(np.mean(np.diff(t))) if len(t) > 1 else 1.0
    obs_dt = _number(obs_dt, f'{what}: obs_dt')
    if not values.size or not np.all(np.isfinite(values)):
        raise DerivationError(f'{what}: a series input needs finite samples.')
    return {'t': np.arange(values.size) * obs_dt, 'value': values}


def is_series(item):
    '''Whether the obs_data item ``item`` is a series.'''
    return item.get('data_type') == 'series'


def order_derivations(derivations, doc):
    '''``derivations`` in an order that evaluates each after those whose outputs it reads as
    parameter inputs. DerivationError for a parameter two derivations set, or a loop.'''
    setter = {}
    for d in derivations:
        for symbol, name in d.outputs.items():
            path = parameter_path(doc, name)
            if path in setter:
                raise DerivationError(f"parameter '{name}' is set by derivations "
                                      f"'{setter[path].name}' and '{d.name}'; set it in one.")
            setter[path] = d
    needs = {d.name: [setter[parameter_path(doc, ref)] for kind, ref in d.inputs.values()
                      if kind == 'parameter' and parameter_path(doc, ref) in setter]
             for d in derivations}
    ordered, state = [], {}

    def visit(d, chain):
        if state.get(d.name) == 'done':
            return
        if state.get(d.name) == 'visiting':
            loop = chain[chain.index(d.name):] + [d.name]
            raise DerivationError(f"derivations loop: {' -> '.join(loop)} (each reads a "
                                  f"parameter the next sets).")
        state[d.name] = 'visiting'
        for before in needs[d.name]:
            visit(before, chain + [d.name])
        state[d.name] = 'done'
        ordered.append(d)

    for d in derivations:
        visit(d, [])
    return ordered


def load_obs_items(obs_data):
    '''``{'input_item': {name: item}, 'data_item': {name: item}}`` of one obs_data or several
    (paths or JSON objects), each checked against the obs_data schema. A name in two files is a
    DerivationError.'''
    from libcuflynx.parsers.PrimitiveParsers import read_source_as_data_reference
    if obs_data is None:
        obs_data = []
    if isinstance(obs_data, (str, os.PathLike, dict)):
        obs_data = [obs_data]
    items = {'input_item': {}, 'data_item': {}}
    for source in obs_data:
        if isinstance(source, dict):
            doc, where = source, 'obs_data'
        else:
            where = str(source)
            with open(source, encoding='utf-8-sig') as f:
                doc = json.load(f)
        validate(OBS_DATA_SCHEMA, doc, source=where, what='obs_data file')
        # a data item's source is read as its data_reference, as parse_obs_data_json reads it
        doc = read_source_as_data_reference(doc, where)
        found = {'input_item': parse_input_items(doc),
                 'data_item': {str(i['data_item_name']): i for i in doc.get('data_items') or []}}
        for kind, named in found.items():
            for name, item in named.items():
                if name in items[kind]:
                    raise DerivationError(f"{kind} '{name}' is in two obs_data files.")
                items[kind][name] = dict(item, obs_data=where)
    return items


def resolve_inputs(derivation, doc, obs_items, derived=None, derived_units=None):
    '''``{symbol: {'kind', 'reference', 'value', 'units', 'std', 'data_reference'}}``
    of ``derivation``'s inputs. A parameter's value is ``derived[path]`` when an earlier
    derivation set it, otherwise its value in ``doc``; its units are the leaf's, or else
    ``derived_units[path]`` (an output with no units in ``doc``, in its variable's units).
    An obs_data item's is the parameters file's ``derivation_<name>/<symbol>`` when ``doc`` has
    it (:func:`own_fixed_value`), as the generated model takes it, otherwise the item's. A series item's value is
    ``series_value``'s ``{'t', 'value'}``; only a python derivation reads one.'''
    derived, derived_units = derived or {}, derived_units or {}
    resolved = {}
    for symbol, (kind, ref) in derivation.inputs.items():
        what = f"derivation '{derivation.name}' input '{symbol}' ({kind} '{ref}')"
        if kind == 'parameter':
            leaf = _parameter_leaf(doc, ref, what)
            path = parameter_path(doc, ref)
            value = derived[path] if path in derived else _number(leaf.get('value'), what)
            units = str(leaf.get('units') or '').strip() or \
                (derived_units.get(path) or '' if path in derived else '')
            record = {'value': value, 'units': units, 'std': None,
                      'data_reference': leaf.get('data_reference') or None}
        elif (own := own_fixed_value(derivation, doc, symbol)) is not None:
            # the parameters file's derivation_<name>/<symbol>, as the generated model takes it
            units = str(own.get('units') or '').strip()
            record = {'value': _number(own.get('value'), what), 'units': units, 'std': None,
                      'data_reference': own.get('data_reference') or None}
        else:
            item = obs_items[kind].get(ref)
            if item is None:
                raise DerivationError(f'{what}: no obs_data has a {kind} named {ref!r}.')
            if is_series(item):
                if derivation.method != 'python':
                    raise DerivationError(f"{what} is a series, which a "
                                          f"{derivation.method} derivation cannot read; a "
                                          f"python derivation reads series.")
                value = series_value(item, what)
            elif item.get('data_type') not in (None, 'constant'):
                raise DerivationError(f"{what}: a {item.get('data_type')} {kind} is not one "
                                      f"number; an input is a constant or series item.")
            else:
                value = _number(item.get('value'), what)
            units = str(item.get('unit') or '').strip()
            std = item.get('std')
            record = {'value': value, 'units': units,
                      'std': None if std is None or is_series(item) else float(std),
                      'data_reference': item.get('data_reference')}
        if not units:
            raise DerivationError(f'{what} has no units.')
        resolved[symbol] = dict(record, kind=kind, reference=ref)
    return resolved


def unresolved_inputs(derivations, doc, obs_data=None):
    '''Every input of ``derivations`` that does not resolve, as ``[(derivation name, symbol,
    reason)]`` in file order; empty when all do. Unlike ``resolve_inputs`` it does not stop at
    the first: each input is resolved on its own. A parameter input another derivation sets
    resolves, whatever its cached value.'''
    obs_items = load_obs_items(obs_data)
    set_by_derivation = {parameter_path(doc, name): 0.0
                         for d in derivations for name in d.outputs.values()}
    found = []
    for d in derivations:
        for symbol, source in d.inputs.items():
            one = Derivation(d.name, {symbol: source}, d.outputs, d.method, d.spec, d.base_dir,
                             d.comment, d.fixed_constants, d.fixed_info)
            try:
                resolve_inputs(one, doc, obs_items, set_by_derivation)
            except ValueError as e:
                found.append((d.name, symbol, str(e)))
    return found


@dataclass
class DerivationResult:
    '''One evaluated derivation: its inputs (``resolve_inputs``), outputs
    (``{symbol: {'parameter', 'path', 'value', 'units', 'cached'}}``, ``cached`` the value text in
    the parameters file) and fixed constants (``{name: {'value', 'units'}}``: the parameters
    file's ``derivation_<name>/<symbol>``, else a CellML model's initial value or a python
    derivation's ``value``, as the generated model takes them), with the ``origin``, ``data_reference``
    and ``reason`` the derivation declares for it).'''
    derivation: Derivation
    inputs: dict
    outputs: dict = field(default_factory=dict)
    fixed_constants: dict = field(default_factory=dict)


def own_fixed_value(derivation, doc, name):
    '''The parameters file's leaf ``derivation_<derivation name>/<name>`` in ``doc``, or None:
    the value the generated model gives that fixed constant in place of the derivation's.'''
    return pf.get_leaf(doc, [OWN_PREFIX + derivation.name, name])


def own_fixed_values(derivation, doc, fixed, with_units):
    '''``fixed`` (``{name: {'value', 'units', ...}}``, the derivation's own values) with each
    constant that ``doc`` gives (:func:`own_fixed_value`) taking the file's value, and its units
    too when ``with_units`` and the leaf has some.'''
    for name, record in fixed.items():
        leaf = own_fixed_value(derivation, doc, name)
        if leaf is not None:
            record['value'] = _number(leaf.get('value'), f"{OWN_PREFIX}{derivation.name}/{name}")
            if with_units and str(leaf.get('units') or '').strip():
                record['units'] = str(leaf['units']).strip()
    return fixed


def evaluate_derivations(derivations, doc, obs_data=None):
    '''Evaluate ``derivations`` (``load_derivations``) against the parameters document ``doc``
    (``read_parameters``) and ``obs_data`` (paths or JSON objects; ``load_obs_items``), in
    ``order_derivations`` order. Returns a list of :class:`DerivationResult`.'''
    from libcuflynx.derivations.cellml_method import (DerivationModelError, evaluate_cellml,
                                                      fixed_constant_values)
    from libcuflynx.derivations.python_method import evaluate_python
    obs_items = load_obs_items(obs_data)
    derived, derived_units, results = {}, {}, []
    for d in order_derivations(derivations, doc):
        inputs = resolve_inputs(d, doc, obs_items, derived, derived_units)
        leaves = {symbol: _parameter_leaf(doc, name, f"derivation '{d.name}' output '{symbol}'")
                  for symbol, name in d.outputs.items()}
        output_units = {s: (str(leaf.get('units') or '').strip() or None)
                        for s, leaf in leaves.items()}
        if d.method == 'cellml':
            try:
                fixed = own_fixed_values(d, doc, {
                    name: {'value': value, 'units': units, **d.fixed_info.get(name, {})}
                    for name, (value, units)
                    in fixed_constant_values(d.files()[0], d.fixed_constants).items()}, True)
                # each fixed constant goes in as an input, so a value in other units converts
                values = evaluate_cellml(d.files()[0],
                                         {s: (i['value'], i['units'])
                                          for s, i in {**inputs, **fixed}.items()},
                                         output_units)
            except DerivationModelError as e:
                raise DerivationModelError(f"derivation '{d.name}': {e}") from None
        else:
            fixed = own_fixed_values(d, doc, {name: dict(info)
                                              for name, info in d.fixed_info.items()}, False)
            units = {s: i['units'] for s, i in inputs.items()}
            units.update({name: f['units'] for name, f in fixed.items()})
            units.update(output_units)
            values = evaluate_python(d.spec, d.base_dir,
                                     {**{s: i['value'] for s, i in inputs.items()},
                                      **{name: f['value'] for name, f in fixed.items()}},
                                     units, list(d.outputs))
        result = DerivationResult(d, inputs, fixed_constants=fixed)
        for symbol, name in d.outputs.items():
            path = parameter_path(doc, name)
            if not is_kept(leaves[symbol]):
                # a kept value is what the model uses, so what later derivations read
                derived[path] = values[symbol]
                derived_units[path] = output_units[symbol]
            result.outputs[symbol] = {'parameter': name, 'path': path, 'value': values[symbol],
                                      'units': output_units[symbol],
                                      'cached': leaves[symbol].get('value')}
        results.append(result)
    return results


#: origins of a parameter that a derivation leaves as it is: its derived value was only a start
KEPT_ORIGINS = (pf.CALIBRATED, pf.SET_BY_HAND)


def is_kept(leaf):
    '''Whether a parameter leaf holds a value a derivation's result never overwrites, one whose
    origin is in ``KEPT_ORIGINS`` (calibrated or set by hand).'''
    return (leaf or {}).get('origin') in KEPT_ORIGINS


def kept_outputs(results, doc):
    '''The outputs of ``results`` whose parameter in ``doc`` is kept (``is_kept``), as
    ``[(derivation name, output)]``: ``cuflynx-derive`` neither checks nor writes them.'''
    return [(result.derivation.name, out) for result in results
            for out in result.outputs.values()
            if is_kept(pf.get_leaf(doc, list(out['path'])))]


def check_derivations(results, doc, rtol=CACHE_RTOL):
    '''The problems with the cached values in ``doc`` of the parameters ``results`` set, as
    messages (none when the file is up to date): a cached value that is not the derived one
    within ``rtol``, a parameter naming another derivation, and a parameter naming a derivation
    no result has. A kept parameter (``is_kept``) is not a cache and is skipped.'''
    problems, by_path = [], {}
    for result in results:
        name = result.derivation.name
        for symbol, out in result.outputs.items():
            by_path[out['path']] = name
            leaf = pf.get_leaf(doc, list(out['path']))
            if is_kept(leaf):
                continue
            try:
                cached = float(out['cached'])
            except (TypeError, ValueError):
                cached = None
            if cached is None or not math.isclose(cached, out['value'], rel_tol=rtol,
                                                  abs_tol=0.0):
                problems.append(f"{out['parameter']}: cached {out['cached']}, derivation "
                                f"'{name}' gives {out['value']!r}.")
            if leaf.get('derivation') not in (None, name):
                problems.append(f"{out['parameter']}: names derivation '{leaf['derivation']}', "
                                f"but '{name}' sets it.")
    for path, leaf in pf.leaves(doc):
        if leaf.get('derivation') and tuple(path) not in by_path:
            problems.append(f"{'/'.join(path)}: names derivation '{leaf['derivation']}', which "
                            f"does not set it.")
    return problems


def fixed_constants_text(result):
    '''The fixed constants of a derivation result as the JSON text a derived leaf carries in its
    ``fixed_constants`` key: a list of ``{derivation, name, value, units}`` with the declared
    ``origin``, ``data_reference`` and ``reason``.'''
    return json.dumps([dict(derivation=result.derivation.name, name=name, **info)
                       for name, info in result.fixed_constants.items()])


def write_derived_values(parameters_path, results):
    '''Write each derived value into the parameters file ``parameters_path`` as its cached value,
    with ``derivation`` naming the derivation and origin ``derived``; every other key and
    parameter is kept. A kept parameter (``is_kept``) is left as it is. Returns the
    number of values that changed.'''
    doc = read_parameters(parameters_path)
    changed = 0
    for result in results:
        for out in result.outputs.values():
            leaf = dict(pf.get_leaf(doc, list(out['path'])))
            if is_kept(leaf):
                continue
            try:
                same = float(leaf.get('value')) == out['value']
            except (TypeError, ValueError):
                same = False
            if not same:
                leaf['value'] = out['value']
                changed += 1
            leaf[pf.DERIVATION] = result.derivation.name
            if result.fixed_constants:
                leaf[pf.FIXED_CONSTANTS] = fixed_constants_text(result)
            else:
                leaf.pop(pf.FIXED_CONSTANTS, None)
            leaf['origin'] = pf.DERIVED
            pf.set_leaf(doc, list(out['path']), leaf)
    pf.write_parameters_file(parameters_path, doc)
    return changed


def derivation_files(derivations_path):
    '''Every file a derivations file reads, absolute: the CellML models and Python files of its
    derivations (shipped functions have none).'''
    files = []
    for d in load_derivations(derivations_path):
        files += [f for f in d.files() if f not in files]
    return files


def copy_derivations(parameters_source, parameters_dest, copy):
    '''Copy the derivations file beside ``parameters_source``, if there is one, beside
    ``parameters_dest`` and named to match it, with the files it reads at their paths relative
    to it, by calling ``copy(source, destination)``; ``destination`` is relative where
    ``parameters_dest`` is. ValueError for a file it reads outside its own directory.'''
    source = derivations_file_for(parameters_source)
    if not os.path.isfile(source):
        return
    copy(source, derivations_file_for(parameters_dest))
    here, there = os.path.dirname(os.path.abspath(source)), os.path.dirname(parameters_dest)
    for path in derivation_files(source):
        relative = os.path.relpath(path, here)
        if relative.startswith(os.pardir):
            raise ValueError(f'{source} reads {path}, outside its directory; keep the files '
                             f'a derivation reads in its directory or below.')
        copy(path, os.path.join(there, relative))
