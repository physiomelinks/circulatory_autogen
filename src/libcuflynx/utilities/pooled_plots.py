"""Pooled figures of constants: every constant of one label (item_name_for_plotting), in any
experiment or subexperiment, on one figure, its data with a bar beside the model's
value. ``pooled`` draws them against the params_to_change value that varies across them,
``pooled_vs_exp_name`` against each item's experiment label.

A point is a dict with ``exp``, ``sub`` (its experiment and subexperiment), ``value``, ``std``
and ``model`` (its data and the model's value; any may be None), and optionally ``bars``
(``(below, above)``, the data's bar; None for none), else the bar is +-1 std.
``pooled_groups`` groups a calibration's items, ``pooled_layout`` places a group's points and
``draw_pooled`` draws them;
``param_id.plot_outputs`` and ``calibration_workflow.standard_figures`` both use them.
"""

import warnings

import numpy as np

from libcuflynx.utilities.obs_data_helpers import POOLED, POOLED_VS_EXP_NAME, pooled_plot_types

#: a params_to_change value that is a trace or shape name: the key cannot be an x axis
_TRACE = object()


def pooled_groups(labels, plot_types):
    """``{(label, kind): [index, ...]}``: per pooled kind an item's plot types hold, the items
    with that label and kind, in order of first appearance."""
    groups = {}
    for index, (label, types) in enumerate(zip(labels, plot_types)):
        for kind in pooled_plot_types(types):
            groups.setdefault((label, kind), []).append(index)
    return groups


def _is_number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)))


def _raw(params_to_change, key, exp, sub):
    """params_to_change[key] at (exp, sub): a float, None (null or absent: the model's value)
    or ``_TRACE`` (a trace or shape name)."""
    rows = params_to_change.get(key)
    row = rows[exp] if isinstance(rows, (list, tuple)) and exp < len(rows) else None
    if isinstance(row, (list, tuple, np.ndarray)):
        row = row[sub] if sub < len(row) else None
    if row is None or (_is_number(row) and not np.isfinite(row)):
        return None
    return float(row) if _is_number(row) else _TRACE


def _step(xs):
    distinct = np.unique([x for x in xs if x is not None])
    return float(np.min(np.diff(distinct))) if len(distinct) > 1 else 1.0


def _exp_name_layout(points, experiment_labels):
    """One tick per experiment, or per (experiment, subexperiment) in an experiment with
    several points, labelled by the experiment's label (``experiment e`` without one)."""
    per_exp = {}
    for p in points:
        per_exp[p['exp']] = per_exp.get(p['exp'], 0) + 1
    labels = list(experiment_labels or [])

    def name(e):
        return labels[e] if e < len(labels) and labels[e] else f'experiment {e}'

    ticks = sorted({(p['exp'], p['sub'] if per_exp[p['exp']] > 1 else None) for p in points},
                   key=lambda t: (t[0], -1 if t[1] is None else t[1]))
    position = {tick: float(n) for n, tick in enumerate(ticks)}
    xs = [position[(p['exp'], p['sub'] if per_exp[p['exp']] > 1 else None)] for p in points]
    tick_labels = [name(e) if s is None else f'{name(e)} / sub {s}' for e, s in ticks]
    return {'xs': xs, 'xlabel': 'experiment', 'ticks': (list(position.values()), tick_labels),
            'series': None, 'series_order': None, 'from_model': [False] * len(points),
            'step': 1.0}


def pooled_layout(kind, points, params_to_change, model_value, experiment_labels=None,
                  plot_vs=None, where=''):
    """Where each of ``points`` goes: ``{'xs', 'xlabel', 'ticks', 'series', 'from_model',
    'step'}``. ``xs`` holds each point's x (None: left out), ``ticks`` (positions, labels)
    for a categorical axis or None, ``series`` each point's series label or None,
    ``series_order`` the series labels in order of their values (None without series),
    ``from_model`` whether its x is the model's value, ``step`` the spacing of the xs.

    ``pooled_vs_exp_name``: x is the experiment (``_exp_name_layout``). ``pooled``: the
    candidate keys are the params_to_change keys that are a number or null (the model's value,
    ``model_value(key, exp, sub)``) at every point; x is ``plot_vs``, else the first candidate whose
    values differ across the points, else the layout falls back to the experiment's. The other
    candidates that vary and are not fixed by x make the series, labelled ``"k = v, ..."``.
    A point whose x has no value (the model's could not be read) is left out with a warning
    naming ``where``."""
    if kind == POOLED_VS_EXP_NAME:
        return _exp_name_layout(points, experiment_labels)
    if kind != POOLED:
        raise ValueError(f'{kind!r} is not a pooled plot type.')
    params_to_change = params_to_change or {}
    model_cache = {}

    def resolved(key):
        raw = [_raw(params_to_change, key, p['exp'], p['sub']) for p in points]
        if any(v is _TRACE for v in raw):
            return None
        values = []
        for v, p in zip(raw, points):
            if v is None:
                at = (key, p['exp'], p['sub'])
                if at not in model_cache:
                    model_cache[at] = model_value(*at)
                v = model_cache[at]
            values.append(None if v is None else float(v))
        return values, [v is None for v in raw]

    candidates = {}
    for key in params_to_change:
        found = resolved(key)
        if found is not None:
            candidates[key] = found

    def varies(key):
        return len({v for v in candidates[key][0] if v is not None}) > 1

    x_key = plot_vs if plot_vs in candidates else None
    if plot_vs is not None and x_key is None:
        warnings.warn(f'{where}: plot_vs {plot_vs!r} is a trace in some of its items; drawn '
                      'against the experiment instead.')
    if x_key is None:
        x_key = next((key for key in candidates if varies(key)), None)
    if x_key is None:
        return _exp_name_layout(points, experiment_labels)
    xs, from_model = candidates[x_key]
    if any(x is None for x in xs):
        warnings.warn(f'{where}: the model value of {x_key!r} could not be read, so '
                      f'{sum(x is None for x in xs)} point(s) are left out.')

    def fixed_by_x(key):
        seen = {}
        return all(seen.setdefault(x, v) == v for x, v in zip(xs, candidates[key][0]))

    series_keys = [key for key in candidates
                   if key != x_key and varies(key) and not fixed_by_x(key)]
    series = series_order = None
    if series_keys:
        values = [tuple(candidates[key][0][n] for key in series_keys)
                  for n in range(len(points))]
        labels = {v: ', '.join(f'{key} = ' + ('?' if x is None else f'{x:g}')
                               for key, x in zip(series_keys, v)) for v in values}
        series = [labels[v] for v in values]
        # in order of value, an unknown value last
        series_order = [labels[v] for v in sorted(
            labels, key=lambda v: tuple((x is None, x or 0.0) for x in v))]
    return {'xs': xs, 'xlabel': x_key, 'ticks': None, 'series': series,
            'series_order': series_order, 'from_model': list(from_model), 'step': _step(xs)}


def _slots(xs, series, names):
    """Each point's offset from its x, as a fraction of the step: the points sharing an x
    side by side, ordered by series then by point, within 0.6 of the step."""
    rank = {name: n for n, name in enumerate(names)}
    at = {}
    for i, x in enumerate(xs):
        if x is not None:
            at.setdefault(x, []).append(i)
    offsets, widths = [0.0] * len(xs), [0.4] * len(xs)
    for idxs in at.values():
        idxs.sort(key=lambda i: (rank[series[i]] if series else 0, i))
        width = min(0.4, 0.6 / len(idxs))
        for k, i in enumerate(idxs):
            offsets[i] = (k + 0.5 - len(idxs) / 2) * width
            widths[i] = width
    return offsets, widths


def _bars(point):
    """``(below, above)`` of a point's data bar: its ``bars``, else +-1 std; None for none."""
    if 'bars' in point:
        return None if point['bars'] is None else tuple(float(b) for b in point['bars'])
    std = point.get('std')
    return None if std is None or not np.isfinite(std) else (abs(std), abs(std))


def draw_pooled(ax, points, layout, colour, fontsize=8, bar_label=None):
    """Draw ``points`` placed by ``layout`` on ``ax``: data as filled squares with their
    bars (``bars``, else +-1 std), offset left, the model as hollow circles offset right; no
    lines. Points that share an x (other series, or repeated experiments) are drawn side by
    side. With series, both in the series' colour, and a legend of the series in order of
    value and grey data / model markers; without, data black and the model in ``colour``. The
    legend names the bars ``bar_label`` when given and any is drawn. A point whose x is the
    model's value is marked "model value". Returns whether anything was drawn."""
    from matplotlib.lines import Line2D
    xs, step, series = layout['xs'], layout['step'], layout['series']
    names = layout['series_order'] if series else [None]
    offsets, widths = _slots(xs, series, names)
    drawn = barred = False
    for n, name in enumerate(names):
        c_data, c_model = (f'C{n}', f'C{n}') if series else ('k', colour)
        for i, (p, x) in enumerate(zip(points, xs)):
            if x is None or (series and series[i] != name):
                continue
            value, model = p.get('value'), p.get('model')
            bars = _bars(p)
            x = x + offsets[i] * step
            if value is not None and np.isfinite(value):
                ax.errorbar(x - widths[i] / 4 * step, value, fmt='s', color=c_data,
                            markersize=5, capsize=3,
                            yerr=None if bars is None else [[bars[0]], [bars[1]]])
                drawn = True
                barred = barred or bars is not None
            if model is not None and np.isfinite(model):
                ax.plot(x + widths[i] / 4 * step, model, 'o', color=c_model,
                        markerfacecolor='none')
                drawn = True
            if layout['from_model'][i]:
                y = model  # above the data's bar, else at the model
                if value is not None and np.isfinite(value):
                    y = value + (0.0 if bars is None else bars[1])
                if y is not None and np.isfinite(y):
                    ax.annotate('model value', (x, y), textcoords='offset points',
                                xytext=(0, 8), ha='center', fontsize=0.8 * fontsize,
                                color='0.35')
    if not drawn:
        return False
    if any(x is not None and m for x, m in zip(xs, layout['from_model'])):
        ax.margins(y=0.15)  # room for the "model value" labels
    handles = [Line2D([], [], color=f'C{n}', marker='s', linestyle='', label=name)
               for n, name in enumerate(names)] if series else []
    grey = '0.5' if series else None
    data_label = f'data ({bar_label})' if bar_label and barred else 'data'
    handles += [Line2D([], [], color=grey or 'k', marker='s', linestyle='', label=data_label),
                Line2D([], [], color=grey or colour, marker='o', markerfacecolor='none',
                       linestyle='', label='model')]
    ax.legend(handles=handles, fontsize=0.8 * fontsize)
    if layout['ticks'] is not None:
        positions, tick_labels = layout['ticks']
        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels, rotation=30 if len(positions) > 3 else 0,
                           ha='right' if len(positions) > 3 else 'center')
    else:
        ax.set_xticks(sorted({x for x in xs if x is not None}))
    shown = [x for x in xs if x is not None]
    ax.set_xlim(min(shown) - 0.5 * step, max(shown) + 0.5 * step)
    ax.set_xlabel(layout['xlabel'], fontsize=fontsize)
    return True
