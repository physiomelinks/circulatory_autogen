"""Sub-experiment types and the ranges an emulator is trained over.

``protocol_info.subexperiment_types`` labels each sub-experiment (same shape as
``sim_times``), e.g.::

    "sim_times":           [[1.0, 2.0, 1.0]],
    "subexperiment_types": [["baseline", "step", "baseline"]],

and ``protocol_info.emulator_ranges`` gives, per type, what emulator training varies::

    "emulator_ranges": {
        "step": {"sim_times": {"min": 0.5, "max": 3.5},
                 "params_to_change": {"benchmark/q": {"min": 0.0, "max": 6.0}}}
    }

``pre_times`` (a range like ``sim_times``) is allowed only on the type that starts the
experiments: the warm-up before them is then trained over that range, so experiments can
have different pre_times. Without it they all need the same one.

A calibration with the model ignores both: it runs the exact ``sim_times`` and
``params_to_change``. A chained emulator trains one emulator per type over these
ranges and uses it for every sub-experiment with that label, so an emulator trained
on one protocol can be used on another with the same types.

The schema checks the shapes of the values; this module checks what depends on the
rest of protocol_info.
"""

import math

from libcuflynx.errors import CAInputError

RANGE_KEYS = ("sim_times", "pre_times", "params_to_change")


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


def _check_range(where, rng, errors):
    lo, hi = rng.get("min"), rng.get("max")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lo, hi)):
        errors.append(f"  {where}: min and max must be finite numbers, got {rng}")
    elif not lo < hi:
        errors.append(f"  {where}: min ({lo}) must be less than max ({hi})")


def validate_emulator_ranges(protocol_info):
    """emulator_ranges names types that label sub-experiments, and ranges
    params_to_change keys that hold numbers in every sub-experiment of the type."""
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
                              f"goes on the type that does")
        subs = subexperiments_of_type(protocol_info, sub_type)
        for name, rng in (type_ranges.get("params_to_change") or {}).items():
            where = f"'{sub_type}'.params_to_change['{name}']"
            if name not in ptc:
                errors.append(f"  {where}: not a params_to_change key, so it is not "
                              f"an input of the protocol")
                continue
            _check_range(where, rng, errors)
            traces = [(e, s) for e, s in subs if isinstance(ptc[name][e][s], str)]
            if traces:
                errors.append(f"  {where}: a trace name, not a number, at "
                              f"sub-experiment(s) {traces}; a trace can't be ranged")
    if errors:
        raise CAInputError("protocol_info.emulator_ranges:\n" + "\n".join(errors))
