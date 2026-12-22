"""Sub-experiment types and the ranges an emulator is trained over.

``protocol_info.subexperiment_types`` labels each sub-experiment (same shape as
``sim_times``), e.g.::

    "sim_times":           [[1.0, 2.0, 1.0]],
    "subexperiment_types": [["baseline", "step", "baseline"]],

and ``protocol_info.emulator_ranges`` gives, per type, what emulator training varies::

    "emulator_ranges": {
        "step": {"sim_times": {"min": 0.5, "max": 3.5},
                 "params_to_change": {"benchmark/q": {"min": 0.0, "max": 6.0}}},
        "pulse": {"sim_times": {"min": 1.0, "max": 4.0},
                  "inputs": {"pulse_length": {"min": 0.1, "max": 1.0}},
                  "params_to_change": {
                      "benchmark/q": {"shape": {"level": {"min": 0, "max": 6},
                                                "length": "pulse_length"}}}}
    }

A ``params_to_change`` range is either ``{min, max}``, for a parameter that holds a number in
each sub-experiment of the type, or ``{"shape": {field: range or input name}}``, for one that
follows a ``protocol_shapes`` entry: each named field of the shape (``level``, ``start``,
``length``, ``period``, ``baseline``, or a ramp's ``from`` and ``to``) is drawn from its range,
or takes the value of an entry of ``inputs``, which is drawn once per sub-experiment and can
be shared by several fields. Every ranged value is an input of the type's emulator.

``pre_times`` (a range like ``sim_times``) is allowed on a type that starts experiments:
training then draws pre_time over it, so that type's emulator sees the start states a range
of pre_times give.

``protocol_info.emulator_types`` sets, per type, how its emulator uses the states::

    "emulator_types": {"fasting": {"start_states": false, "end_states": "start"}}

``start_states: false`` leaves the start states out of the emulator's inputs (for a type that
only starts experiments, whose start states follow from theta and its settings), and
``end_states: "start"`` passes the start states on unchanged (for a type that stays at steady
state), so no end states are emulated.

A calibration with the model ignores all three: it runs the exact protocol. A chained
emulator trains one emulator per type over these ranges and uses it for every sub-experiment
with that label, so an emulator trained on one protocol can be used on another with the same
types.

The schema checks the shapes of the values; this module checks what depends on the rest of
protocol_info, and reads a sub-experiment's emulator inputs (:func:`subexperiment_inputs`).
"""

import math

from libcuflynx.errors import CAInputError
from libcuflynx.utilities.protocol_shapes import RAMP, ProtocolShapeError, normalise_shape

RANGE_KEYS = ("sim_times", "pre_times", "inputs", "params_to_change")
#: The shape fields that can be ranged: a single event's, and a ramp's.
EVENT_FIELDS = ("level", "start", "length", "period", "baseline")
RAMP_FIELDS = ("from", "to")
SHAPE_FIELDS = EVENT_FIELDS + RAMP_FIELDS
EMULATOR_TYPE_KEYS = ("start_states", "end_states")
END_STATES = ("emulated", "start")


def subexperiment_type_list(protocol_info):
    """[(exp_idx, sub_idx, type)] for every sub-experiment, type None when untyped
    (or when the protocol has no subexperiment_types)."""
    sim_times = protocol_info.get("sim_times") or []
    types = protocol_info.get("subexperiment_types")
    return [(exp_idx, sub_idx, types[exp_idx][sub_idx] if types else None)
            for exp_idx, row in enumerate(sim_times) for sub_idx in range(len(row))]


def subexperiments_of_type(protocol_info, sub_type):
    """[(exp_idx, sub_idx)] of the sub-experiments labelled sub_type."""
    return [(e, s) for e, s, t in subexperiment_type_list(protocol_info) if t == sub_type]


def validate_subexperiment_types(protocol_info):
    """subexperiment_types has one label per sub-experiment of sim_times."""
    types = protocol_info.get("subexperiment_types")
    if types is None:
        return
    sim_times = protocol_info.get("sim_times") or []
    if len(types) != len(sim_times):
        raise CAInputError(
            f"protocol_info.subexperiment_types has {len(types)} experiment row(s), "
            f"sim_times has {len(sim_times)}.")
    errors = []
    for exp_idx, (labels, row) in enumerate(zip(types, sim_times)):
        if len(labels) != len(row):
            errors.append(f"  experiment {exp_idx}: {len(labels)} label(s), "
                          f"{len(row)} sub-experiment(s)")
        errors += [f"  [{exp_idx}][{sub_idx}]: an empty label (use null for none)"
                   for sub_idx, label in enumerate(labels) if label == ""]
    if errors:
        raise CAInputError("protocol_info.subexperiment_types does not match sim_times:\n"
                           + "\n".join(errors))


# ---------------------------------------------------------------------------- ranges

def is_shape_range(rng):
    return isinstance(rng, dict) and "shape" in rng


def shape_fields(rng):
    """{field: range or input name} of a shape range, in SHAPE_FIELDS order."""
    fields = rng.get("shape") or {}
    return {f: fields[f] for f in SHAPE_FIELDS if f in fields}


def type_input_names(type_ranges):
    """The emulator inputs of a type besides theta and the states, in order: each ranged
    params_to_change number, each ranged shape field (``<param>.<field>``), each entry of
    ``inputs``, then ``sim_times`` when it is ranged."""
    type_ranges = type_ranges or {}
    names = []
    for param, rng in (type_ranges.get("params_to_change") or {}).items():
        if is_shape_range(rng):
            names += [f"{param}.{f}" for f, v in shape_fields(rng).items()
                      if not isinstance(v, str)]
        else:
            names.append(param)
    names += list(type_ranges.get("inputs") or {})
    if type_ranges.get("sim_times") is not None:
        names.append("sim_times")
    return names


def type_input_range(type_ranges, name):
    """The {min, max} range of one of type_input_names."""
    if name == "sim_times":
        return type_ranges["sim_times"]
    if name in (type_ranges.get("inputs") or {}):
        return type_ranges["inputs"][name]
    ptc = type_ranges.get("params_to_change") or {}
    if name in ptc:
        return ptc[name]
    param, field = name.rsplit(".", 1)
    return ptc[param]["shape"][field]


def shape_template(shape, fields):
    """A normalised shape with the given fields blanked, for comparing what is not ranged."""
    out = dict(shape)
    if shape.get("type") == RAMP:
        for f in fields:
            out.pop(f, None)
        return out
    out["events"] = [dict(shape["events"][0])]
    for f in fields:
        if f == "baseline":
            out.pop(f, None)
        else:
            out["events"][0].pop(f, None)
    return out


def realise_shape(template, values):
    """A normalised shape from a template and {field: value}."""
    out = dict(template)
    if template.get("type") == RAMP:
        out.update(values)
        return out
    event = dict(template["events"][0])
    for f, v in values.items():
        if f == "baseline":
            out["baseline"] = v
        else:
            event[f] = v
    out["events"] = [event]
    return out


def shape_field_values(shape, fields):
    """{field: value} of a normalised shape."""
    if shape.get("type") == RAMP:
        return {f: shape[f] for f in fields}
    event = shape["events"][0]
    return {f: shape["baseline"] if f == "baseline" else event[f] for f in fields}


def _shape_problem(shape, fields):
    """Why a normalised shape cannot have these fields ranged, or None."""
    if shape.get("type") == RAMP:
        bad = [f for f in fields if f not in RAMP_FIELDS]
        return f"a ramp has no field(s) {bad}" if bad else None
    if len(shape["events"]) != 1:
        return f"it has {len(shape['events'])} events; a ranged shape has one"
    bad = [f for f in fields if f not in EVENT_FIELDS]
    return f"an event shape has no field(s) {bad}" if bad else None


def _named_shape(protocol_info, value):
    """The normalised protocol_shapes entry a params_to_change value names, or None."""
    shapes = protocol_info.get("protocol_shapes") or {}
    if not isinstance(value, str) or value not in shapes:
        return None
    return normalise_shape(shapes[value], name=value)


def subexperiment_inputs(type_ranges, protocol_info, e, s):
    """({input name: value}, [problems]) for sub-experiment (e, s) of a type with these
    ranges: every value its emulator takes, read from the protocol. A ranged number that is a
    trace, a ranged shape that is a number or has another form, and fields sharing an input
    that disagree are problems."""
    type_ranges = type_ranges or {}
    ptc = protocol_info.get("params_to_change") or {}
    values, problems = {}, []
    if type_ranges.get("sim_times") is not None:
        values["sim_times"] = float(protocol_info["sim_times"][e][s])
    shared = {}
    for param, rng in (type_ranges.get("params_to_change") or {}).items():
        value = ptc[param][e][s] if param in ptc else None
        if not is_shape_range(rng):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[param] = float(value)
            else:
                problems.append(f"{param} is {value!r}; a number is ranged")
            continue
        fields = shape_fields(rng)
        try:
            shape = _named_shape(protocol_info, value)
        except ProtocolShapeError as error:
            problems.append(f"{param}: {error}")
            continue
        if shape is None:
            problems.append(f"{param} is {value!r}; a protocol_shapes name is ranged")
            continue
        why = _shape_problem(shape, fields)
        if why:
            problems.append(f"{param} ('{value}'): {why}")
            continue
        for f, v in shape_field_values(shape, fields).items():
            if isinstance(fields[f], str):
                shared.setdefault(fields[f], []).append((f"{param}.{f}", float(v)))
            else:
                values[f"{param}.{f}"] = float(v)
    for name in type_ranges.get("inputs") or {}:
        found = shared.get(name, [])
        if not found:
            problems.append(f"input '{name}' is set by no shape field here")
            continue
        distinct = sorted({v for _, v in found})
        if len(distinct) > 1:
            problems.append(f"input '{name}' differs between {[w for w, _ in found]}: "
                            f"{distinct}")
        values[name] = distinct[0]
    return values, problems


def fixed_value(protocol_info, value):
    """A params_to_change value as it is compared between sub-experiments: a number, or the
    content of the shape or trace it names (not the name, which differs between files)."""
    if not isinstance(value, str):
        return value
    shape = _named_shape(protocol_info, value)
    if shape is not None:
        return {"shape": shape}
    trace = (protocol_info.get("protocol_traces") or {}).get(value)
    return {"trace": trace} if trace is not None else value


def same_fixed_value(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def emulator_type_settings(protocol_info, sub_type):
    """(start_states, end_states) of a type: whether its emulator takes the start states, and
    'emulated' or 'start' for its end states."""
    settings = (protocol_info.get("emulator_types") or {}).get(sub_type) or {}
    return bool(settings.get("start_states", True)), settings.get("end_states", "emulated")


def draw_shape(template, fields, shared_values, rng):
    """(normalised shape, {input name: value}) with each ranged field drawn and each shared
    one set from shared_values."""
    drawn, values = {}, {}
    for f, r in fields.items():
        if isinstance(r, str):
            values[f] = shared_values[r]
        else:
            values[f] = float(rng.uniform(r["min"], r["max"]))
    shape = realise_shape(template, values)
    return shape, values


# ---------------------------------------------------------------------------- validation

def _check_range(where, rng, errors):
    if not isinstance(rng, dict):
        errors.append(f"  {where}: a range is {{min, max}}, got {rng!r}")
        return
    lo, hi = rng.get("min"), rng.get("max")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lo, hi)):
        errors.append(f"  {where}: min and max must be finite numbers, got {rng}")
    elif not lo < hi:
        errors.append(f"  {where}: min ({lo}) must be less than max ({hi})")


def validate_emulator_ranges(protocol_info):
    """emulator_ranges names types that label sub-experiments; a {min, max} range is on a
    params_to_change key holding numbers in every sub-experiment of the type, a shape range on
    one naming a protocol_shapes entry of the right form, and every input is used."""
    ranges = protocol_info.get("emulator_ranges")
    if not ranges:
        return
    if not protocol_info.get("subexperiment_types"):
        raise CAInputError(
            "protocol_info.emulator_ranges needs subexperiment_types: the ranges are "
            "given per sub-experiment type.")
    labels = {t for _, _, t in subexperiment_type_list(protocol_info) if t is not None}
    first_types = {row[0] for row in protocol_info["subexperiment_types"] if row}
    ptc = protocol_info.get("params_to_change") or {}
    errors = []
    for sub_type, type_ranges in ranges.items():
        if sub_type not in labels:
            errors.append(f"  '{sub_type}' labels no sub-experiment "
                          f"(subexperiment_types has {sorted(labels)})")
            continue
        unknown = set(type_ranges) - set(RANGE_KEYS)
        if unknown:
            errors.append(f"  '{sub_type}': unknown key(s) {sorted(unknown)}; "
                          f"expected {list(RANGE_KEYS)}")
        if type_ranges.get("sim_times") is not None:
            _check_range(f"'{sub_type}'.sim_times", type_ranges["sim_times"], errors)
        if type_ranges.get("pre_times") is not None:
            _check_range(f"'{sub_type}'.pre_times", type_ranges["pre_times"], errors)
            if (type_ranges["pre_times"].get("min") or 0) < 0:
                errors.append(f"  '{sub_type}'.pre_times: min must not be negative")
            if sub_type not in first_types:
                errors.append(f"  '{sub_type}'.pre_times: '{sub_type}' starts no experiment "
                              f"(they start with {sorted(first_types)}); a pre_times range "
                              f"goes on a type that does")
        inputs = type_ranges.get("inputs") or {}
        for name, rng in inputs.items():
            _check_range(f"'{sub_type}'.inputs['{name}']", rng, errors)
        used = set()
        subs = subexperiments_of_type(protocol_info, sub_type)
        for name, rng in (type_ranges.get("params_to_change") or {}).items():
            where = f"'{sub_type}'.params_to_change['{name}']"
            if name not in ptc:
                errors.append(f"  {where}: not a params_to_change key, so it is not "
                              f"an input of the protocol")
                continue
            if not is_shape_range(rng):
                _check_range(where, rng, errors)
                strings = [(e, s) for e, s in subs if isinstance(ptc[name][e][s], str)]
                if strings:
                    errors.append(f"  {where}: a trace or shape name, not a number, at "
                                  f"sub-experiment(s) {strings}; range a shape's fields with "
                                  f"{{\"shape\": {{...}}}}")
                continue
            fields = rng["shape"] if isinstance(rng["shape"], dict) else {}
            if not fields:
                errors.append(f"  {where}: a shape range names at least one field")
            for field, frng in fields.items():
                if field not in SHAPE_FIELDS:
                    errors.append(f"  {where}.shape: unknown field '{field}'; expected one "
                                  f"of {list(SHAPE_FIELDS)}")
                elif isinstance(frng, str):
                    used.add(frng)
                    if frng not in inputs:
                        errors.append(f"  {where}.shape['{field}']: '{frng}' is not an "
                                      f"entry of '{sub_type}'.inputs")
                else:
                    _check_range(f"{where}.shape['{field}']", frng, errors)
            for e, s in subs:
                value = ptc[name][e][s]
                try:
                    shape = _named_shape(protocol_info, value)
                except ProtocolShapeError as error:
                    errors.append(f"  {where}: {error}")
                    break
                if shape is None:
                    errors.append(f"  {where}: [{e}][{s}] is {value!r}, not a "
                                  f"protocol_shapes name")
                    break
                why = _shape_problem(shape, [f for f in fields if f in SHAPE_FIELDS])
                if why:
                    errors.append(f"  {where}: '{value}' at [{e}][{s}]: {why}")
                    break
        unused = sorted(set(inputs) - used)
        if unused:
            errors.append(f"  '{sub_type}'.inputs {unused}: set by no shape field")
    if errors:
        raise CAInputError("protocol_info.emulator_ranges:\n" + "\n".join(errors))


def validate_emulator_types(protocol_info):
    """emulator_types names types that label sub-experiments, with known settings; a type
    without start states starts experiments only."""
    settings = protocol_info.get("emulator_types")
    if not settings:
        return
    if not protocol_info.get("subexperiment_types"):
        raise CAInputError("protocol_info.emulator_types needs subexperiment_types: the "
                           "settings are given per sub-experiment type.")
    slots = subexperiment_type_list(protocol_info)
    labels = {t for _, _, t in slots if t is not None}
    errors = []
    for sub_type, opts in settings.items():
        if sub_type not in labels:
            errors.append(f"  '{sub_type}' labels no sub-experiment "
                          f"(subexperiment_types has {sorted(labels)})")
            continue
        unknown = set(opts) - set(EMULATOR_TYPE_KEYS)
        if unknown:
            errors.append(f"  '{sub_type}': unknown key(s) {sorted(unknown)}; "
                          f"expected {list(EMULATOR_TYPE_KEYS)}")
        if not isinstance(opts.get("start_states", True), bool):
            errors.append(f"  '{sub_type}'.start_states: true or false")
        if opts.get("end_states", "emulated") not in END_STATES:
            errors.append(f"  '{sub_type}'.end_states: one of {list(END_STATES)}")
        if opts.get("start_states", True) is False:
            later = [(e, s) for e, s, t in slots if t == sub_type and s > 0]
            if later:
                errors.append(f"  '{sub_type}'.start_states false: it is at "
                              f"sub-experiment(s) {later}, where its start states come from "
                              f"earlier sub-experiments; a type without start states only "
                              f"starts experiments")
    if errors:
        raise CAInputError("protocol_info.emulator_types:\n" + "\n".join(errors))
