"""
Trace-plot rules, shared with CUFLynx's trace view so both draw one picture: a calibration's
best fit drawn per trace and experiment, with the experiment's controlled inputs above it,
its sub-experiments as labelled phases, and each target's band and legend entry.

``calibration_workflow/standard_figures.py`` (``best_fit``) draws with them; a workflow run
draws every calibration step's trace plots when it finishes.
"""

import numpy as np

#: a std at or above this is a placeholder (sigma 1e15, say): the item is not fitted, and
#: neither its band nor its value is drawn
NOT_FITTED_STD = 1e10
#: a phase label is drawn only on a phase at least this fraction of the axis wide
PHASE_LABEL_MIN_FRACTION = 0.08
#: controlled-input summaries list the values when an input takes at most this many in turn
SUMMARY_MAX_VALUES = 3


def phase_windows(durations, t0=0.0):
    """``[(start, end)]`` of an experiment's sub-experiments: sub-experiment k spans
    ``t0 + sum(durations[:k])`` to that plus ``durations[k]``."""
    edges = t0 + np.concatenate([[0.0], np.cumsum(np.asarray(durations, dtype=float))])
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]


def _variable(name):
    return str(name).split('/')[-1]


def format_number(value):
    """``value`` to 3 significant figures: in exponent form from 1e4 up or below 1e-3, with
    no '+' or zero padding (15000 is "1.5e4"), otherwise plain (0.038, 1230)."""
    value = float(value)
    if value == 0 or not np.isfinite(value):
        return f'{value:g}'
    exponent = int(np.floor(np.log10(abs(value))))
    value = round(value, 2 - exponent)
    exponent = int(np.floor(np.log10(abs(value))))
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        mantissa = round(value / 10 ** exponent, 2)
        if abs(mantissa) >= 10:
            mantissa, exponent = mantissa / 10, exponent + 1
        return f'{mantissa:g}e{exponent}'
    text = f'{round(value, 2 - exponent):.{max(0, 2 - exponent)}f}'
    return text.rstrip('0').rstrip('.') if '.' in text else text


def phase_labels(protocol_info, e, units=None):
    """One label per sub-experiment of experiment ``e``.

    ``protocol_info['subexperiment_labels'][e]`` when given. Otherwise each sub-experiment
    names the controlled inputs (``params_to_change``) that change across the experiment and
    are set in it: ``"<var> <value> <unit>"`` (value to 3 significant figures, var the part
    after '/'), or ``"<var>: <name>"`` for a protocol trace or shape, joined ", "; "rest" when
    there is none. ``units`` maps an input's name to its unit."""
    protocol_info = protocol_info or {}
    explicit = protocol_info.get('subexperiment_labels') or []
    if e < len(explicit) and explicit[e]:
        return [str(label) for label in explicit[e]]
    count = len((protocol_info.get('sim_times') or [[]])[e])
    labels = [[] for _ in range(count)]
    for name, rows in (protocol_info.get('params_to_change') or {}).items():
        values = list(rows[e]) if e < len(rows) else []
        if len(values) != count or len({str(v) for v in values}) < 2:
            continue
        unit = (units or {}).get(name) or ''
        unit = '' if unit == 'dimensionless' else unit
        for k, value in enumerate(values):
            if isinstance(value, str):
                labels[k].append(f'{_variable(name)}: {value}')
            elif value is not None and float(value) != 0.0:
                labels[k].append(' '.join(filter(None, (_variable(name), format_number(value),
                                                        unit))))
    return [', '.join(parts) or 'rest' for parts in labels]


def merged_phases(windows, labels):
    """``[(start, end, label)]``: adjacent phases with the same label joined into one."""
    phases = []
    for (start, end), label in zip(windows, labels):
        if phases and phases[-1][2] == label:
            phases[-1] = (phases[-1][0], end, label)
        else:
            phases.append((start, end, label))
    return phases


def is_fitted(weight, std):
    """Whether a data item counts in the cost: not with weight 0 (every weight 0, for a list)
    nor with a std of NOT_FITTED_STD or more (a placeholder)."""
    weights = np.atleast_1d(np.asarray(1.0 if weight is None else weight, dtype=float))
    if weights.size and np.all(weights == 0):
        return False
    stds = np.atleast_1d(np.asarray(0.0 if std is None else std, dtype=float))
    return not (stds.size and np.all(np.abs(stds) >= NOT_FITTED_STD))


def data_source(data_reference):
    """The source a legend names: a data item's data_reference before any ';', or None."""
    source = str(data_reference or '').split(';')[0].strip()
    return source or None


def legend_label(name, source, fitted):
    """``"<name> (<source>, fitted)"``, or ``"<name> (not fitted)"`` without a source."""
    state = 'fitted' if fitted else 'not fitted'
    return f'{name} ({source}, {state})' if source else f'{name} ({state})'


def trace_title(experiment_label, sources):
    """``"<experiment label> against <sources joined '; '>"``; the label alone without one.
    ``sources`` are the fitted targets' (a target not fitted does not name the data)."""
    distinct = list(dict.fromkeys(s for s in sources if s))
    return f'{experiment_label} against {"; ".join(distinct)}' if distinct else \
        str(experiment_label)


def controlled_summary(name, values, durations, unit='', t0=0.0):
    """One line about a controlled input over an experiment: ``"<var> v <unit>"`` when held,
    ``"<var> a → b <unit> at t = x"`` when it takes at most SUMMARY_MAX_VALUES values in turn
    (runs of equal values; the times it changes), else ``"<var> N steps, min–max <unit>"``
    with N the changes. A protocol trace or shape is ``"<var>: <name>"``, its distinct names
    joined by arrows. A unit of "dimensionless" is not written."""
    var = _variable(name)
    unit = f' {unit}' if unit and unit != 'dimensionless' else ''
    values = list(values)
    if any(isinstance(v, str) for v in values):
        return f'{var}: ' + ' → '.join(dict.fromkeys(str(v) for v in values))
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return var
    if len(set(numbers)) == 1:
        return f'{var} {format_number(numbers[0])}{unit}'
    windows = phase_windows(durations, t0)
    changes = [k for k in range(1, len(values)) if values[k] != values[k - 1]]
    if len(changes) + 1 <= SUMMARY_MAX_VALUES:
        steps = ' → '.join(format_number(v) for v in [values[0]] + [values[k] for k in changes])
        times = ', '.join(format_number(windows[k][0]) for k in changes)
        return f'{var} {steps}{unit} at t = {times}'
    low, high = format_number(min(numbers)), format_number(max(numbers))
    return f'{var} {len(changes)} steps, {low}–{high}{unit}'
