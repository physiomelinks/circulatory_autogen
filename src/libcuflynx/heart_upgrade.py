'''
``cuflynx-upgrade heart``: move a model's flat heart onto the heart supermodule.

The module library split its flat heart versions (one component holding four chambers, four
valves and the cardiac clock) into a supermodule of ``cardiac_clock``, ``chamber`` and ``valve``
submodules. The ``heart_parameters`` object of the library's ``renames.json`` (``version`` 1)
says how:

* ``heart_versions``: ``{"from": [type, version], "to": [type, version]}``, the supermodule
  version that replaces each flat version, with ``add_instances`` (an ASD shunt: ``{name,
  module_type, module_subtype, from_submodule, to_submodule}``) where the flat version held a
  module of its own, and ``parameterisation`` where the flat version's values are one of the
  supermodule version's parameterisations (``vp_LVprop``: ``LVprop``, whose derivations set
  ra, rv and la's elastances from lv's in the model);
* ``parameters``: ``{"old": <flat name>, "new": [{"submodule" | "instance", "param",
  "factor"}]}``: each flat parameter becomes one or more parameters, times ``factor``, of a
  submodule (under the heart's instance, ``heart/lv/E_A``) or of an added instance
  (``asd_shunt/R``);
* ``derived``: parameters the listed flat versions computed from another (``vp_LVprop``'s
  ``E_la_A = 0.02 E_lv_A``), set from it in the parameters file when the flat version's
  entry names no parameterisation;
* ``outputs``: ``{"old", "new": {"submodule" | "instance", "variable"}}``, or ``"new": null``
  with a ``reason`` for a flat output with no single counterpart (``q_heart``).

The global constants ``rho``, ``T``, ``T_min`` and ``l_eff`` are not in it: they stay global.
A heart record names its flat version as the library does (``heart vp_wCont_ASD``) or by the
older name the library's ``renames`` entries map to it (``heart_ASD vp_wCont``).

For each module array given, it rewrites in place:

* the array: the heart record becomes an instance of its supermodule version (with the
  entry's ``parameterisation``, if any), its neighbours
  given per submodule (``per_submodule_inputs`` / ``per_submodule_outputs``): each neighbour
  goes to the submodules behind the flat port it took (the flat port's variables name the
  submodule, ``u_ra`` -> ``ra``; a port type ending in a submodule's name goes to that
  submodule, ``Elastance_delta_port_rv`` -> ``rv``; otherwise every submodule with a port of
  the type, so the volume_sum takes the four chambers). Each neighbour must have a port its
  submodule takes: one that has not, under a version the library's ``renames`` give a new name
  whose ports it has (``efferent_heart_elastance_effector nn_lv`` -> ``lv``), takes that name;
  any other is refused. Added instances follow the heart. A CSV
  array becomes the ``.json`` beside it, which replaces it: a CSV cannot hold
  ``per_submodule_*``;
* ``<prefix>_parameters.json``: the heart's entry becomes its version's template (that
  parameterisation's values, if the entry names one), with the
  flat values (from ``global`` or the heart's entry) over it; the flat names leave ``global``
  unless another module of the model reads them;
* ``<prefix>_obs_data*.json``: ``heart/<output>`` operands, and flat parameter names in
  ``params_to_change`` (one key per new parameter);
* ``<prefix>_params_for_id*.json``: flat parameter names in ``targets``, ``modifies`` and
  ``inputs``; one name may become several targets, set to one calibrated value, and a factor
  other than 1 scales ``min`` and ``max``.

A heart of a flat version with no supermodule version (``vp_new_valve``), a flat output with no
counterpart in obs_data, and a params_for_id entry whose parameters would take different
factors (``E_lv_A`` of ``vp_LVprop`` under an entry with no parameterisation) are refused, naming what to do instead. The model's
equations do not change.
'''
import copy
import json
import os
import warnings

from libcuflynx.errors import CAInputError
from libcuflynx.generators.multi_port import is_multi_port
from libcuflynx.generators.port_order import neighbour_port_index
from libcuflynx.junction_upgrade import RENAMES_FILE, _model_files, renames_files
from libcuflynx.module_name_upgrade import plain_renames
from libcuflynx.utilities.parameter_names import GLOBAL, SEPARATOR

KEY = 'heart_parameters'
VERSION = 1
SIDES = {'inp_instances': ('entrance', ('exit', 'general'), 'per_submodule_inputs'),
         'out_instances': ('exit', ('entrance', 'general'), 'per_submodule_outputs')}


# ------------------------------------------------------------------------------------- library

def library_spec(module_library_dirs):
    '''(heart_parameters, {(type, version): (type, version)}) from the libraries' renames.json:
    the first library with a heart_parameters object, and every plain rename.'''
    renames, spec = plain_renames(module_library_dirs), None
    for path, doc in renames_files(module_library_dirs):
        if spec is None and KEY in doc:
            spec = doc[KEY]
            if spec.get('version') != VERSION:
                raise CAInputError(f'{path}: "{KEY}" has version {spec.get("version")!r}; this '
                                 f'libcuflynx reads version {VERSION}. Use the libcuflynx that '
                                 f'matches the module library.')
    if spec is None:
        raise CAInputError(f'No "{KEY}" in {RENAMES_FILE} of '
                         f'{", ".join(module_library_dirs) or "any module library"}. Give the '
                         'module library with --module-library-dir (its modules/ directory).')
    return spec, renames


def _name(instance, target, key):
    '''``heart/lv/E_A`` or ``asd_shunt/R`` for a ``{"submodule"|"instance", key}`` target.'''
    if 'instance' in target:
        return SEPARATOR.join((target['instance'], target[key]))
    return SEPARATOR.join((instance, target['submodule'], target[key]))


class HeartMap:
    '''What one heart instance's flat names become.'''

    def __init__(self, spec, instance, flat_version, parameterisation=None):
        self.instance = instance
        #: the supermodule parameterisation the heart takes, or None for its default
        self.parameterisation = parameterisation
        #: flat parameter -> [(new name, factor)]
        self.params = {p['old']: [(_name(instance, n, 'param'), float(n.get('factor', 1.0)))
                                  for n in p['new']] for p in spec['parameters']}
        self.derived = {}
        # a parameterisation's derivations set these in the model
        for d in [] if parameterisation else spec.get('derived', []):
            if flat_version in [tuple(v) for v in d.get('heart_versions', [])]:
                self.derived.setdefault(d['old'], []).extend(
                    (_name(instance, n, 'param'), float(n.get('factor', 1.0))) for n in d['new'])
        #: flat output -> new name, or None with its reason in ``reasons``
        self.outputs, self.reasons = {}, {}
        for o in spec['outputs']:
            self.outputs[o['old']] = _name(instance, o['new'], 'variable') if o['new'] else None
            if not o['new']:
                self.reasons[o['old']] = o.get('reason', 'no counterpart')
        #: flat output -> the submodule it is now in (routes the flat ports)
        self.output_submodule = {o['old']: o['new']['submodule'] for o in spec['outputs']
                                 if o['new'] and 'submodule' in o['new']}

    def all_targets(self, old):
        '''Every parameter the flat parameter ``old`` sets now, with its factor.'''
        return self.params.get(old, []) + self.derived.get(old, [])


# ------------------------------------------------------------------------------------- arrays

def _ports(config, sides):
    return [p for side in sides for p in (config or {}).get(f'{side}_ports') or []
            if isinstance(p, dict)]


def _port_submodules(port, side, supermodule, components, hmap, where):
    '''The submodules of ``supermodule`` behind the flat heart's ``port`` on ``side``.'''
    subs = supermodule['submodules']

    def types(sub):
        return {p.get('port_type') for p in _ports(components.get(
            (sub['module_type'], sub['module_subtype'])), (side, 'general'))}

    port_type = port.get('port_type')
    named = [s['name'] for s in subs if any(f'{t}_{s["name"]}' == port_type for t in types(s))]
    if named:
        return named
    candidates = [s['name'] for s in subs if port_type in types(s)]
    by_variable = {hmap.output_submodule.get(v) for v in port.get('variables', [])}
    narrowed = [s for s in candidates if s in by_variable]
    if narrowed or candidates:
        return narrowed or candidates
    raise CAInputError(f'{where}: no submodule of {supermodule["module_type"]} '
                     f'{supermodule["module_subtype"]} has a {side} port of type "{port_type}" '
                     f'(the flat heart\'s port {port.get("variables")}); connect it by hand.')


def route_hosts(record, flat_config, supermodule, components, host_key, renames, renamed, hmap,
                where):
    '''``{per_submodule_inputs: {sub: [hosts]}, per_submodule_outputs: ...}`` for the flat heart
    ``record``: each neighbour goes to the submodules behind the flat port it takes, and must
    couple to them (``_couple``; a neighbour renamed for that is added to ``renamed``).'''
    order = [s['name'] for s in supermodule['submodules']]
    out = {}
    for list_key, (side, facing, per_key) in SIDES.items():
        ports = _ports(flat_config, (side,))
        neighbours = record.get(list_key, [])
        per = {}

        def facing_types(name):
            host = components.get(host_key.get(name))
            return {p.get('port_type') for p in _ports(host, facing)}

        for host in neighbours:
            if host_key.get(host) not in components:
                raise CAInputError(f'{where}: "{host}" ({" ".join(host_key.get(host) or ("?",))}) '
                                 f'is not a module of the module sources given, so the port it '
                                 f'takes on the heart is not known.')
            shared = [t for t in dict.fromkeys(p.get('port_type') for p in ports)
                      if t in facing_types(host)]
            if not shared:
                raise CAInputError(f'{where}: "{host}" has no port that couples to a {side} port '
                                 f'of the flat heart.')
            for port_type in shared:
                of_type = [i for i, p in enumerate(ports) if p.get('port_type') == port_type]
                index = neighbour_port_index(ports, neighbours, host, port_type, facing_types)
                if index is None:
                    singles = [i for i in of_type if not is_multi_port(ports[i])]
                    index = of_type[0] if len(of_type) == 1 or not singles else None
                if index is None:
                    raise CAInputError(f'{where}: "{host}" is one {port_type} neighbour more than the '
                                     f'flat heart has {side} ports of that type.')
                for sub in _port_submodules(ports[index], side, supermodule, components, hmap,
                                            where):
                    if host not in per.setdefault(sub, []):
                        per[sub].append(host)
        for sub, hosts in per.items():
            for host in hosts:
                _couple(host, sub, side, facing, supermodule, components, host_key, renames,
                        renamed, where)
        out[per_key] = {sub: per[sub] for sub in order if sub in per}
    return out


def _couple(host, sub, side, facing, supermodule, components, host_key, renames, renamed, where):
    '''Check that ``host`` has a port the submodule ``sub`` takes on ``side``. When it has none
    and the library renames its version to one that has, rename it (in ``host_key`` and
    ``renamed``); otherwise refuse.'''
    record = next(s for s in supermodule['submodules'] if s['name'] == sub)
    takes = {p.get('port_type') for p in _ports(components.get(
        (record['module_type'], record['module_subtype'])), (side, 'general'))}

    def couples(key):
        return bool(takes & {p.get('port_type') for p in _ports(components.get(key), facing)})

    key = host_key[host]
    if couples(key):
        return
    new = renames.get(key)
    if new in components and couples(new):
        host_key[host] = renamed[host] = new
        return
    raise CAInputError(f'{where}: "{host}" ({" ".join(key)}) has no port that "{sub}" '
                     f'({record["module_type"]} {record["module_subtype"]}) takes (its {side} '
                     f'ports: {", ".join(sorted(t for t in takes if t))}); use a version of it '
                     f'that has one.')



def _read_records(path):
    from libcuflynx.utilities.config_schemas import read_module_array_records
    return read_module_array_records(path)


def _write_array(path, records, dry_run):
    '''Write ``records`` as JSON: ``path`` or, for a CSV, the .json beside it (the CSV removed).
    Returns the path written.'''
    target = os.path.splitext(path)[0] + '.json'
    if target != path and os.path.exists(target):
        raise CAInputError(f'{path}: {target} exists already; remove one of them.')
    if not dry_run:
        with open(target, 'w', encoding='utf-8') as f:
            f.write('[\n' + ',\n'.join(' ' + json.dumps(r) for r in records) + '\n]\n')
        if target != path:
            os.remove(path)
    return target


def convert_records(records, spec, renames, components, supermodules, where):
    '''Convert the flat hearts of ``records``; returns (records, {heart instance: HeartMap},
    notes).'''
    host_key = {r['name']: (r.get('module_type'), r.get('module_subtype')) for r in records}
    versions = {tuple(v['from']): v for v in spec['heart_versions']}
    names = set(host_key)
    out, maps, notes, renamed = [], {}, [], {}
    for record in records:
        key = host_key[record['name']]
        flat = renames.get(key, key)
        if flat[0] != 'heart' or flat in supermodules:
            out.append(dict(record))
            continue
        if flat not in versions:
            raise CAInputError(f'{where}: "{record["name"]}" is a {key[0]} {key[1]}, a flat heart '
                             f'with no supermodule version in the module library '
                             f'({RENAMES_FILE} "{KEY}" covers '
                             f'{", ".join(v[1] for v in versions)}). Keep it, or move the model '
                             f'onto one of those first.')
        entry = versions[flat]
        to = tuple(entry['to'])
        if to not in supermodules:
            raise CAInputError(f'{where}: supermodule {to[0]} {to[1]} is not in the module sources '
                             f'given; give the module library with --module-library-dir.')
        flat_config = components.get(flat) or components.get(key)
        hmap = HeartMap(spec, record['name'], flat, entry.get('parameterisation'))
        per = route_hosts(record, flat_config, supermodules[to], components, host_key, renames,
                          renamed, hmap, f'{where}: "{record["name"]}"')
        new = {'name': record['name'], 'module_type': to[0], 'module_subtype': to[1]}
        new.update((k, v) for k, v in record.items()
                   if k not in new and k not in SIDES and k != 'parameterisation')
        new.update(per)
        if hmap.parameterisation:
            new['parameterisation'] = hmap.parameterisation
        added = []
        for inst in entry.get('add_instances', []):
            if inst['name'] in names:
                raise CAInputError(f'{where}: the heart upgrade adds "{inst["name"]}" ({inst["module_type"]} '
                                 f'{inst["module_subtype"]}), and the array has one already.')
            added.append({'name': inst['name'], 'module_type': inst['module_type'],
                          'module_subtype': inst['module_subtype'],
                          'inp_instances': [record['name']], 'out_instances': [record['name']]})
            new['per_submodule_outputs'].setdefault(inst['from_submodule'], []).append(inst['name'])
            new['per_submodule_inputs'].setdefault(inst['to_submodule'], []).append(inst['name'])
        order = [s['name'] for s in supermodules[to]['submodules']]
        for per_key in SIDES.values():
            new[per_key[2]] = {s: new[per_key[2]][s] for s in order if s in new[per_key[2]]}
        out += [new] + added
        maps[record['name']] = hmap
        notes.append(f'{record["name"]}: {key[0]} {key[1]} -> {to[0]} {to[1]}'
                     + (f', with {", ".join(a["name"] for a in added)}' if added else ''))
    for record in out:
        if record['name'] in renamed:
            old = (record['module_type'], record['module_subtype'])
            record['module_type'], record['module_subtype'] = renamed[record['name']]
            notes.append(f'{record["name"]}: {" ".join(old)} -> {" ".join(renamed[record["name"]])} '
                         f'(the module library\'s name for it, whose ports the heart\'s submodules take)')
    return out, maps, notes


# ------------------------------------------------------------------------------- other files

def _scaled(leaf, factor):
    leaf = dict(leaf)
    if factor != 1.0:
        leaf['value'] = repr(float(leaf['value']) * factor)
    return leaf


def _used_by_others(records, components, hearts):
    '''The variable names the model's other modules declare, or None when one is not known.'''
    used = set()
    for record in records:
        if record['name'] in hearts:
            continue
        config = components.get((record.get('module_type'), record.get('module_subtype')))
        if config is None:
            return None
        used.update(v[0] for v in config.get('variables_and_units', []))
    return used


def convert_parameters(doc, maps, old_records, records, supermodules, renames, spec, components):
    '''The model's parameters ``doc`` with its flat hearts' values moved; returns (doc, notes).
    ``old_records`` are the module array's records as read, ``records`` as converted.'''
    from libcuflynx.utilities import parameters_file as pf
    from libcuflynx.utilities.supermodules import instance_values_from_version
    versions = {tuple(v['from']): tuple(v['to']) for v in spec['heart_versions']}
    by_name = {r['name']: r for r in old_records}
    notes, moved = [], set()
    for name, hmap in maps.items():
        record = by_name[name]
        key = (record['module_type'], record['module_subtype'])
        to = versions[renames.get(key, key)]
        own = doc.get(name) if isinstance(doc.get(name), dict) else {}
        values = {name: instance_values_from_version(
            supermodules[to], supermodules, parameterisation=hmap.parameterisation)}
        count = 0
        for old in set(hmap.params) | set(hmap.derived):
            leaf = own.get(old) if pf.is_leaf(own.get(old)) else pf.get_leaf(doc, [GLOBAL, old])
            if leaf is None:
                continue
            moved.add(old)
            for new, factor in hmap.all_targets(old):
                pf.set_leaf(values, new.split(SEPARATOR), _scaled(leaf, factor))
                count += 1
        dropped = [k for k in own if k not in hmap.params and k not in hmap.derived]
        for extra, leaves in values.items():
            if extra != name:
                doc.setdefault(extra, {}).update(leaves)
        doc[name] = values[name]
        notes.append(f'{name}: {count} values moved into its submodules')
        if dropped:
            notes.append(f'{name}: {", ".join(dropped)} dropped (not a parameter of the '
                         f'supermodule)')
    used = _used_by_others(records, components, set(maps))
    if used is None:
        notes.append(f'{GLOBAL}: the flat heart values kept (a module of the model is not in the '
                     f'module sources given, so whether it reads them is not known)')
    else:
        gone = sorted(n for n in moved if n in doc.get(GLOBAL, {}) and n not in used)
        for n in gone:
            doc[GLOBAL].pop(n)
        if gone:
            notes.append(f'{GLOBAL}: {", ".join(gone)} removed (now values of the submodules)')
    return doc, notes


def _new_names(name, maps):
    '''[(new name, factor)] for the flat parameter ``name``, or None when it is not one.
    Several hearts reading one global take it in each.'''
    found = []
    parts = name.split(SEPARATOR)
    for hmap in maps.values():
        if len(parts) == 1 or parts[0] in (GLOBAL, hmap.instance):
            old = parts[-1]
            if len(parts) <= 2 and (old in hmap.params or old in hmap.derived):
                found += hmap.all_targets(old)
    return found or None


def convert_params_for_id(doc, maps, where):
    '''A params_for_id document with flat heart parameter names moved; returns notes.

    A ``scale`` modifier entry takes new parameters of any factors: its value multiplies each
    one's baseline, which already holds its factor.'''
    notes = []
    for i, entry in enumerate(doc.get('params', [])):
        label = f'{where}: entry {i} ({entry.get("name") or entry.get("targets")})'
        scales = entry.get('modifier') == 'scale'
        factors = set()
        for list_key in ('targets', 'modifies'):
            names = entry.get(list_key)
            if not isinstance(names, list):
                continue
            new = []
            for name in names:
                targets = _new_names(name, maps)
                if targets is None:
                    new.append(name)
                    continue
                if not scales:
                    factors.update(f for _, f in targets)
                new += [n for n, _ in targets if n not in new]
                notes.append(f'{name} -> {", ".join(n for n, _ in targets)}')
            entry[list_key] = new
        for key, value in (entry.get('inputs') or {}).items():
            for name in value if isinstance(value, list) else [value]:
                targets = _new_names(name, maps)
                if targets and (len(targets) > 1 or targets[0][1] != 1.0):
                    raise CAInputError(f'{label}: input "{key}" names {name}, which is now '
                                     f'{len(targets)} parameters; name the one you mean.')
            if isinstance(value, list):
                entry['inputs'][key] = [(_new_names(n, maps) or [(n, 1)])[0][0]
                                        for n in value]
            else:
                entry['inputs'][key] = (_new_names(value, maps) or [(value, 1)])[0][0]
        if len(factors) > 1:
            raise CAInputError(f'{label}: its parameters now take different factors of one value '
                             f'({", ".join(entry.get("targets") or entry.get("modifies"))}). '
                             f'Calibrate them through a "modifies" entry with the "scale" '
                             f'modifier, whose value multiplies each one\'s baseline.')
        factor = factors.pop() if factors else 1.0
        if factor != 1.0:
            if entry.get('prior_params'):
                raise CAInputError(f'{label}: its parameters are now {factor} times the flat one; '
                                 f'scale its prior_params by hand.')
            for bound in ('min', 'max'):
                if isinstance(entry.get(bound), (int, float)):
                    entry[bound] = entry[bound] * factor
    return notes


def convert_obs_data(doc, maps, where):
    '''An obs_data document with flat heart names moved; returns notes.'''
    notes = []
    outputs = {}
    for hmap in maps.values():
        for old, new in hmap.outputs.items():
            outputs[SEPARATOR.join((hmap.instance, old))] = (new, hmap.reasons.get(old))

    def rename(node):
        if isinstance(node, dict):
            return {k: rename(v) for k, v in node.items()}
        if isinstance(node, list):
            return [rename(v) for v in node]
        if isinstance(node, str) and node in outputs:
            new, reason = outputs[node]
            if new is None:
                raise CAInputError(f'{where}: {node} has no counterpart in the heart supermodule '
                                 f'({reason}); replace it by hand.')
            notes.append(f'{node} -> {new}')
            return new
        return node

    for key in ('data_items', 'prediction_items'):
        if key in doc:
            doc[key] = rename(doc[key])
    changes = (doc.get('protocol_info') or {}).get('params_to_change') or {}
    for name in list(changes):
        targets = _new_names(name, maps)
        if targets is None:
            continue
        values = changes.pop(name)
        for new, factor in targets:
            changes[new] = (copy.deepcopy(values) if factor == 1.0 else
                            _scale_changes(values, factor, f'{where}: params_to_change {name}'))
        notes.append(f'params_to_change {name} -> {", ".join(n for n, _ in targets)}')
    return notes


def _scale_changes(values, factor, where):
    if isinstance(values, list):
        return [_scale_changes(v, factor, where) for v in values]
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return values * factor
    raise CAInputError(f'{where}: a trace ({values!r}) cannot be scaled by {factor}; scale the '
                     f'trace by hand.')


# ---------------------------------------------------------------------------------- command

def upgrade_heart(path, module_library_dirs, external_modules_dir=None, dry_run=False):
    '''Convert the flat hearts of the module array at ``path`` and the model files beside it;
    returns the changes.'''
    from libcuflynx.utilities.module_library import ModuleShadowWarning, ModuleSources
    from libcuflynx.utilities.parameters_file import read_parameters_file, write_parameters_file
    spec, renames = library_spec(module_library_dirs)
    with warnings.catch_warnings():
        # the built-ins stand in for modules a library lacks; the library's copies win
        warnings.simplefilter('ignore', ModuleShadowWarning)
        sources = ModuleSources({'module_library_dirs': list(module_library_dirs),
                                 'external_modules_dir': external_modules_dir,
                                 'use_builtin_modules': True})
    components, supermodules = sources.component_registry(), sources.supermodule_registry()
    old_records = _read_records(path)
    records, maps, notes = convert_records(old_records, spec, renames, components, supermodules,
                                           path)
    if not maps:
        return []
    changes = list(notes)
    params, _ = _model_files(path, '_parameters.json')
    others = _model_files(path, '_obs_data*.json')[0]
    pfis = _model_files(path, '_params_for_id*.json')[0]
    # read and convert everything before writing anything, so a refusal leaves the model as it was
    written = []
    for p in params:
        doc, param_notes = convert_parameters(read_parameters_file(p), maps, old_records, records,
                                              supermodules, renames, spec, components)
        written.append((p, lambda p=p, doc=doc: write_parameters_file(p, doc), param_notes))
    for p, convert in [(p, convert_obs_data) for p in others] + \
                      [(p, convert_params_for_id) for p in pfis]:
        with open(p, encoding='utf-8') as f:
            doc = json.load(f)
        file_notes = convert(doc, maps, p)
        if file_notes:
            written.append((p, lambda p=p, doc=doc: _dump(p, doc), sorted(set(file_notes))))
    target = _write_array(path, records, dry_run)
    print(f'{target}:\n  ' + '\n  '.join(notes))
    for p, write, file_notes in written:
        print(f'{p}:\n  ' + '\n  '.join(file_notes))
        changes += file_notes
        if not dry_run:
            write()
    return changes


def _dump(path, doc):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
