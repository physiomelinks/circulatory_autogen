"""Check, before a chained emulator is trained, that its ``emulator_ranges`` cover the values
in the obs_data files of a study.

For every sub-experiment whose type has ranges, its sim_times and each ranged
params_to_change value must lie inside them, and an experiment's pre_time inside the
pre_times range of its first type, if that has one. Types without ranges are not looked at.
:func:`check_obs_data_coverage` reads every obs_data under a directory (``resources_dir``
by default) and refuses training when a value is outside, so the ranges can be widened
before the training simulations are run.
"""

import json
import os

from libcuflynx.errors import CAInputError

#: Problems listed per file before the rest are counted.
MAX_LINES_PER_FILE = 5


def obs_data_files(directory, exclude=()):
    """[(path, obs_data dict)] for every JSON file below directory holding a protocol_info.

    Other JSON files (parameters, module arrays) and unreadable ones are left out."""
    skip = {os.path.realpath(p) for p in exclude if p}
    out = []
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            if not name.endswith('.json') or os.path.realpath(path) in skip:
                continue
            try:
                with open(path, encoding='utf-8-sig') as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and isinstance(doc.get('protocol_info'), dict):
                out.append((path, doc))
    return out


def _outside(value, rng):
    return isinstance(value, str) or not rng['min'] <= float(value) <= rng['max']


def range_problems(ranges, protocol_info):
    """The values of protocol_info outside ranges (an emulator_ranges dict), as strings."""
    types = protocol_info.get('subexperiment_types') or []
    sim_times = protocol_info['sim_times']
    pre_times = protocol_info.get('pre_times') or []
    ptc = protocol_info.get('params_to_change') or {}
    out = []
    for e, row in enumerate(types):
        pre_range = (ranges.get(row[0]) or {}).get('pre_times') if row else None
        if pre_range and e < len(pre_times) and _outside(pre_times[e], pre_range):
            out.append(f"experiment {e}: pre_time {pre_times[e]} outside "
                       f"{pre_range['min']}-{pre_range['max']}")
        for s, sub_type in enumerate(row):
            rng = ranges.get(sub_type) or {}
            where = f'[{e}][{s}] {sub_type}'
            if rng.get('sim_times') and _outside(sim_times[e][s], rng['sim_times']):
                out.append(f"{where}: sim_times {sim_times[e][s]} outside "
                           f"{rng['sim_times']['min']}-{rng['sim_times']['max']}")
            for name, prange in (rng.get('params_to_change') or {}).items():
                if name in ptc and _outside(ptc[name][e][s], prange):
                    out.append(f"{where}: {name} {ptc[name][e][s]} outside "
                               f"{prange['min']}-{prange['max']}")
    return out


def coverage_report(ranges, directory, exclude=()):
    """(checked paths, {path: problems}, skipped paths) for the obs_data under directory.

    An obs_data with none of the ranged types is skipped."""
    checked, failed, skipped = [], {}, []
    for path, doc in obs_data_files(directory, exclude):
        pi = doc['protocol_info']
        if not any(t in ranges for row in pi.get('subexperiment_types') or [] for t in row):
            skipped.append(path)
            continue
        checked.append(path)
        try:
            problems = range_problems(ranges, pi)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            problems = [f'cannot be read as an obs_data ({type(error).__name__}: {error})']
        if problems:
            failed[path] = problems
    return checked, failed, skipped


def format_failures(failed, directory):
    lines = []
    for path, problems in failed.items():
        lines.append(f'  {os.path.relpath(path, directory)}:')
        lines += [f'    {p}' for p in problems[:MAX_LINES_PER_FILE]]
        if len(problems) > MAX_LINES_PER_FILE:
            lines.append(f'    ... and {len(problems) - MAX_LINES_PER_FILE} more')
    return '\n'.join(lines)


def check_obs_data_coverage(ranges, directory, exclude=(), comm=None):
    """Raise CAInputError when an obs_data under directory has a value outside ranges.

    Rank 0 reads the files and the others get its verdict, so every rank raises together."""
    rank = comm.Get_rank() if comm is not None else 0
    message = None
    if rank == 0 and ranges:
        if directory and os.path.isdir(directory):
            checked, failed, skipped = coverage_report(ranges, directory, exclude)
            print(f'[emulator] checked {len(checked)} obs_data file(s) in {directory} against '
                  f'emulator_ranges; {len(skipped)} with none of the ranged types skipped')
            if failed:
                message = (f'{len(failed)} of the {len(checked)} obs_data file(s) in {directory} '
                           f'have values outside emulator_ranges, so a chained emulator trained '
                           f'over them could not be used to calibrate them. Widen '
                           f'emulator_ranges and train again, or set '
                           f'emulator_settings.check_obs_data_coverage: false to skip this '
                           f'check:\n' + format_failures(failed, directory))
        else:
            print(f'[emulator] no obs_data coverage check: {directory} is not a directory')
    if comm is not None and getattr(comm, 'Get_size', lambda: 1)() > 1:
        message = comm.bcast(message, root=0)
    if message:
        raise CAInputError(message)
