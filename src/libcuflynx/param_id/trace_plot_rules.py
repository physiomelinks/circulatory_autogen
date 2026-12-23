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


def legend_label(name, source, fitted, weight=None, interval=True):
    """``"<name> (<source>, fitted)"``; ``"weight=0"`` in place of ``fitted`` for an item whose
    weight is 0 (every weight, for a list), ``"not fitted"`` for another item not fitted; no
    source without one. ``interval`` False adds ``", no interval"`` (its cost has no
    likelihood interval)."""
    weights = np.atleast_1d(np.asarray(1.0 if weight is None else weight, dtype=float))
    state = ('fitted' if fitted else
             'weight=0' if weights.size and np.all(weights == 0) else 'not fitted')
    state += '' if interval else ', no interval'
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


#: the probability of the interval drawn around a data value
INTERVAL_LEVEL = 0.8
#: the costs whose interval has a closed form: the distribution exp(-cost) is, with scale
#: std, a normal (gaussian_MLE; MSE, by its MLE form) or a Laplace (AE)
GAUSSIAN_COSTS = ('gaussian_MLE', 'MSE')
LAPLACE_COSTS = ('AE',)
#: points of the grid an MLE cost's likelihood is evaluated on (the second, finer pass)
INTERVAL_GRID = 801


def likelihood_interval(item, level=INTERVAL_LEVEL, cost_funcs=None):
    """``(low, high)``, the central ``level`` interval of the model output under a data
    item's likelihood, or None when its cost has none.

    ``item`` holds ``value``, ``std``, ``cost_type`` (default gaussian_MLE) and, when its cost
    takes them, ``cost_kwargs`` and ``prob_dist_params``. gaussian_MLE and MSE give
    value +- z std (z = 1.2816 at 0.8), AE (a Laplace of scale std) value +- ln(1/(1 - level))
    std. distribution_MLE gives the interval of its distribution. Any other cost marked ``@is_MLE`` is -log p(data | output) up to a constant: it is
    evaluated with weight 1 on a grid of outputs, exp(-(cost - min)) normalised, and its
    (1 - level)/2 and (1 + level)/2 quantiles taken. ``cost_funcs`` maps cost names to
    functions (default: the built-in ones)."""
    from scipy.stats import norm
    value, std = item.get('value'), item.get('std')
    cost = item.get('cost_type') or 'gaussian_MLE'
    scale = None
    if std is not None and np.size(std) == 1 and np.isfinite(float(np.ravel(std)[0])):
        scale = abs(float(np.ravel(std)[0])) or None
    if cost in GAUSSIAN_COSTS + LAPLACE_COSTS:
        if value is None or scale is None:
            return None
        half = (norm.ppf(0.5 + level / 2) if cost in GAUSSIAN_COSTS
                else np.log(1.0 / (1.0 - level))) * scale
        return float(value) - half, float(value) + half
    if cost == 'distribution_MLE':
        # scored as absent or as a count of 0, an output has a cost that is not a density
        from libcuflynx.funcs.distribution_families import central_interval
        params = item.get('prob_dist_params')
        return central_interval(params, level) if params else None
    if cost_funcs is None:
        from libcuflynx.funcs.cost_funcs_user import get_cost_funcs_dict_for_mode
        cost_funcs = get_cost_funcs_dict_for_mode('numpy')
    func = cost_funcs.get(cost)
    if func is None or not getattr(func, 'is_MLE', False):
        return None
    return _grid_interval(item, func, value, scale, level)


def _grid_interval(item, func, value, scale, level):
    """likelihood_interval of an @is_MLE cost, from its likelihood on a grid of outputs: a
    wide pass finds where it is not negligible, a finer pass there gives the quantiles."""
    from libcuflynx.param_id.cost_kwargs import framework_kwargs_for, ground_truth_param_name
    from libcuflynx.param_id.plot_outputs import distribution_reference_lines
    truth = item.get(ground_truth_param_name(func))
    if truth is None and ground_truth_param_name(func) == 'desired_mean':
        truth = value
    centres = [float(value)] if value is not None else [
        x for x, _ in distribution_reference_lines(item.get('prob_dist_params'))]
    if truth is None or not centres:
        return None
    width = scale or max(1.0, *(abs(x) for x in centres))
    kwargs = {**framework_kwargs_for(func, std=scale, weight=1.0),
              **(item.get('cost_kwargs') or {})}

    def density(xs):
        costs = []
        for x in xs:
            try:
                costs.append(float(func(np.array([x]), truth, **kwargs)))
            except (ValueError, FloatingPointError, ZeroDivisionError):
                costs.append(np.inf)
        costs = np.nan_to_num(np.array(costs), nan=np.inf)
        return np.exp(-(costs - costs.min())) if np.isfinite(costs.min()) else None

    xs = np.linspace(min(centres) - 20 * width, max(centres) + 20 * width, 401)
    p = density(xs)
    if p is None:
        return None
    kept = xs[p > 1e-12]
    xs = np.linspace(kept[0] - (xs[1] - xs[0]), kept[-1] + (xs[1] - xs[0]), INTERVAL_GRID)
    p = density(xs)
    if p is None:
        return None
    cumulative = np.concatenate([[0.0], np.cumsum(p[1:] + p[:-1])])
    cumulative /= cumulative[-1]
    low, high = np.interp([(1 - level) / 2, (1 + level) / 2], cumulative, xs)
    return float(low), float(high)
