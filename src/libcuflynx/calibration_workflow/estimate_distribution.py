'''
The ``estimate_distribution`` step: distributions over many cells, estimated from a feature
measured in each, written as the obs_data later steps score a model against.

It reads two obs_data files and runs no model:

* ``obs_data``, the cells: one constant item per feature of each recording, each recording an
  experiment with an ``experiment_ids`` entry ``<cell>_sw<sweep>`` (a cell's sweeps share
  ``<cell>``; an id without ``_sw<number>`` is a cell of its own);
* ``template``, what the model is run through and scored on: the declared protocol, and the
  items, those to estimate with ``"cost_type": "distribution_MLE"`` and
  ``"prob_dist_params": null``.

``estimate_distribution.features`` says, for each such item, which of the cells' items it is
estimated from and which family. Everything else of the template is written as it is, so steps
of several cell lines that share a template share its protocol and operations, and one emulator.
'''

import copy
import fnmatch
import json
import os
import re

import numpy as np

from libcuflynx.funcs import distribution_families as families

COST_TYPE = 'distribution_MLE'
#: the ``family`` that is the default count family for the number of cells
COUNT = 'count'
#: every ``family`` a feature may name
FEATURE_FAMILIES = (COUNT, 'gaussian') + families.COUNT_FAMILIES + ('rate_histogram',)
#: the feature options only some families take
_FAMILY_OPTIONS = {'within_sd': ('gaussian',), 'min_sd': ('gaussian',),
                   'edges_hz': ('rate_histogram',), 'pseudocount': ('rate_histogram',)}
REPORT_FILE = 'distributions.json'
#: the units a cell's rate may be in for a rate_histogram, whose edges are in Hz
RATE_UNITS = ('hertz', 'Hz', 'per_s', '1/s')
_SWEEP_SUFFIX = re.compile(r'_sw\d+$')


def obs_data_path(output_dir, step_id):
    '''The obs_data an estimate_distribution step writes.'''
    return os.path.join(output_dir, step_id, f'{step_id}_obs_data.json')


def read_obs_data(path):
    with open(path, encoding='utf-8-sig') as f:
        return json.load(f)


def check_features(template, options):
    '''Raise ValueError unless ``options`` (the step's ``estimate_distribution``) says how every
    item of ``template`` that has no distribution yet is estimated, and names no other.'''
    features = options['features']
    items = {item['data_item_name']: item for item in template.get('data_items') or []}
    open_items = {name for name, item in items.items()
                  if item.get('cost_type') == COST_TYPE and item.get('prob_dist_params') is None
                  and item.get('weight') != 0}
    unknown = sorted(set(features) - open_items)
    if unknown:
        raise ValueError(f'features {unknown} are not items to estimate: name a template item '
                         f'with "cost_type": "{COST_TYPE}", "prob_dist_params": null and a '
                         f'weight that is not 0 ({sorted(open_items)}).')
    missing = sorted(open_items - set(features))
    if missing:
        raise ValueError(f'template items {missing} have no distribution and no entry in '
                         f'"features". Say how each is estimated, or give '
                         f'{{"no_data": "<why>"}}.')
    for name, feature in features.items():
        if items[name].get('data_type') != 'constant':
            raise ValueError(f'"{name}": a distribution is over one number per cell, so its '
                             f'item is a constant, not a {items[name].get("data_type")}.')
        if 'no_data' in feature:
            continue
        family = feature['family']
        for option, users in _FAMILY_OPTIONS.items():
            if option in feature and family not in users:
                raise ValueError(f'"{name}": "{option}" is for a {" or ".join(users)}, not '
                                 f'{family}.')
        if family == 'rate_histogram' and 'edges_hz' not in feature:
            raise ValueError(f'"{name}": a rate_histogram needs "edges_hz", its bins\' edges.')
        if feature.get('experiments') == 'matching' and 'match' not in options:
            raise ValueError(f'"{name}": "experiments": "matching" needs the step\'s "match", '
                             f'the input the experiments are matched on.')


def _input_value(obs, parameter, item):
    '''The value ``parameter`` has in ``item``'s sub-experiment: the one its protocol sets, or
    the median of the trace it names.'''
    info = obs['protocol_info']
    experiment = item.get('experiment_idx') or 0
    rows = (info.get('params_to_change') or {}).get(parameter)
    if rows is None:
        raise ValueError(f'its protocol does not change "{parameter}"')
    value = rows[experiment][item.get('subexperiment_idx') or 0]
    if isinstance(value, str):
        trace = (info.get('protocol_traces') or {}).get(value)
        if trace is None:
            try:
                return float(value)
            except ValueError:
                raise ValueError(f'"{parameter}" follows "{value}" in experiment {experiment}, '
                                 f'which is not one of its protocol_traces') from None
        value = np.median(trace['values'])
    if value is None:
        raise ValueError(f'"{parameter}" has no value in experiment {experiment}')
    return float(value)


def _cell_values(name, item, feature, cells, template, match):
    '''The feature's values: ``(rows, absent, target)``. ``rows`` are ``{cell, value, items}``
    (a list of values where a cell has several), ``absent`` the cells that do not have the
    feature (their value is at or above the item's ``absent_at``), ``target`` the input the model gets.'''
    ids = cells['protocol_info'].get('experiment_ids')
    if not ids:
        raise ValueError('the cells\' obs_data has no protocol_info.experiment_ids, so which '
                         'cell each experiment is of is not known.')
    n_experiments = len(cells['protocol_info']['sim_times'])
    if len(ids) != n_experiments:
        raise ValueError(f'the cells\' obs_data has {n_experiments} experiments (sim_times) and '
                         f'{len(ids)} protocol_info.experiment_ids: give one id per experiment.')
    operation = feature.get('operation', item.get('operation'))
    wanted = feature.get('experiments', 'matching' if match else 'all')
    absent_at = (item.get('cost_kwargs') or {}).get('absent_at')
    target = _input_value(template, match['parameter'], item) if wanted == 'matching' else None
    found, seen = {}, set()
    for cell_item in cells.get('data_items') or []:
        experiment = cell_item.get('experiment_idx') or 0
        if cell_item.get('operation') != operation or cell_item.get('value') is None or \
                not fnmatch.fnmatchcase(cell_item['data_item_name'], feature.get('items', '*')):
            continue
        experiment_id = str(ids[experiment])
        given = None
        if wanted == 'matching':
            given = _input_value(cells, match['parameter'], cell_item)
            seen.add(given)
            if abs(given - target) > match['tolerance']:
                continue
        elif wanted != 'all' and not any(fnmatch.fnmatchcase(experiment_id, pattern)
                                         for pattern in wanted):
            continue
        value = cell_item['value']
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f'the cells\' "{cell_item["data_item_name"]}" has the value '
                             f'{value!r}, which is not one finite number. Leave the item out, or '
                             f'its value null, if it was not measured.')
        if feature['family'] == 'rate_histogram':
            if cell_item['unit'] not in RATE_UNITS:
                raise ValueError(f'the cells\' "{cell_item["data_item_name"]}" is in '
                                 f'{cell_item["unit"]}, and a rate_histogram is estimated from '
                                 f'rates ({", ".join(RATE_UNITS)}).')
        elif cell_item['unit'] != item['unit']:
            raise ValueError(f'the cells\' "{cell_item["data_item_name"]}" is in '
                             f'{cell_item["unit"]} and the template item in {item["unit"]}.')
        found.setdefault(_SWEEP_SUFFIX.sub('', experiment_id), []).append(
            {'item': cell_item['data_item_name'], 'experiment': experiment_id,
             'value': float(value), 'input': given})
    if not found:
        at = '' if target is None else (
            f' with {match["parameter"]} within {match["tolerance"]:g} of {target:g} (the cells '
            f'have {", ".join(f"{v:.4g}" for v in sorted(seen)) or "no such item"})')
        raise ValueError(f'no cell has an item of operation "{operation}"{at}. Change what the '
                         f'feature selects, or give {{"no_data": "<why>"}}.')
    rows, absent = [], []
    for cell, measured in sorted(found.items()):
        experiments = [m['experiment'] for m in measured]
        if len(set(experiments)) < len(experiments):
            raise ValueError(f'cell "{cell}" has several items of operation "{operation}" in one '
                             f'experiment ({[m["item"] for m in measured]}): choose with "items".')
        # as distribution_MLE reads absent_at
        present = [m for m in measured if absent_at is None or m['value'] < absent_at]
        if not present:
            absent.append(cell)
            continue
        if len(present) > 1 and feature['family'] not in ('gaussian', 'rate_histogram'):
            raise ValueError(f'cell "{cell}" has {len(present)} counts '
                             f'({[m["experiment"] for m in present]}), and a count '
                             f'distribution takes one per cell: choose with "experiments" or '
                             f'"items".')
        rows.append({'cell': cell, 'value': float(np.mean([m['value'] for m in present])),
                     'items': present})
    if not rows:
        raise ValueError(f'none of the {len(absent)} cells has the feature (every value is '
                         f'at or above absent_at, {absent_at:g}): give {{"no_data": "<why>"}}.')
    return rows, absent, target


def _estimate(item, feature, values, template):
    '''The distribution of ``values`` and what it was chosen on: ``(distribution, scores)``.'''
    family = feature['family']
    if family == 'gaussian':
        return families.estimate(family, values, within_sd=feature.get('within_sd', 0.0),
                                 min_sd=feature.get('min_sd', 0.0)), None
    if family == 'rate_histogram':
        edges = np.asarray(feature['edges_hz'], dtype=float)
        rates = np.asarray(values)
        firing = rates[rates > 0]
        if np.any(rates < 0) or np.any((firing < edges[0]) | (firing > edges[-1])):
            raise ValueError(f'rates {sorted(values)} are not all 0 or between the edges '
                             f'{edges.tolist()} Hz.')
        window = template['protocol_info']['sim_times'][item.get('experiment_idx') or 0][
            item.get('subexperiment_idx') or 0]
        return families.estimate_rate_histogram(
            np.histogram(firing, edges)[0], int(np.sum(rates == 0)), edges, window,
            pseudocount=feature.get('pseudocount', 0.5)), None
    scores = {name: families.leave_one_out(name, values) for name in families.COUNT_FAMILIES}
    if family == COUNT:
        family = families.default_count_family(len(values))
    return families.estimate(family, values), scores


def estimate_distributions(cells, template, options):
    '''``(obs_data, report)``: ``template`` with each feature's distribution filled in, and what
    each was estimated from. ``cells`` and ``template`` are obs_data documents, ``options`` the
    step's ``estimate_distribution``. ValueError names the feature that cannot be estimated.

    A feature with ``no_data`` keeps its item at weight 0, so the items, and an emulator of
    them, are the same as another line's. ``report`` is ``{feature: {...}}`` in the template's
    order: ``family`` and ``distribution``; ``cells`` (each cell's value and the items it is
    from), ``absent`` cells; ``leave_one_out``, each count family's score (higher predicts an
    unseen cell better, None below 3 cells); ``input``, the matched input as the model gets it
    and its range over the cells.'''
    check_features(template, options)
    out, report = copy.deepcopy(template), {}
    match = options.get('match')
    for item in out['data_items']:
        name = item['data_item_name']
        feature = options['features'].get(name)
        if feature is None:
            continue
        if 'no_data' in feature:
            item.update(weight=0, value=None)
            item.pop('std', None)
            report[name] = {'no_data': feature['no_data']}
            continue
        try:
            rows, absent, target = _cell_values(name, item, feature, cells, template, match)
            distribution, scores = _estimate(item, feature, [r['value'] for r in rows], template)
        except ValueError as exc:
            raise ValueError(f'"{name}": {exc}') from exc
        item['prob_dist_params'] = distribution
        entry = {'family': distribution['family'], 'asked_for': feature['family'],
                 'distribution': distribution, 'unit': item['unit'], 'n_cells': len(rows),
                 'cells': rows, 'absent': absent, 'leave_one_out': scores}
        if target is not None:
            given = [m['input'] for r in rows for m in r['items']]
            entry['input'] = {'parameter': match['parameter'], 'model': target,
                              'cells_min': min(given), 'cells_max': max(given)}
        report[name] = entry
    return out, report


def draw(report, path):
    '''Draw each estimated distribution over its cells' values, one panel a feature, to
    ``path``.'''
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    drawn = {name: entry for name, entry in report.items() if 'distribution' in entry}
    if not drawn:
        return None
    columns = min(3, len(drawn))
    rows = -(-len(drawn) // columns)
    figure = Figure(figsize=(4.2 * columns, 3.2 * rows), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    for axis, (name, entry) in zip(axes, drawn.items()):
        distribution = entry['distribution']
        x = np.array([row['value'] for row in entry['cells']])
        label = f'{entry["n_cells"]} cell{"s" if entry["n_cells"] > 1 else ""}'
        if entry['family'] == 'gaussian':
            mean, sd = distribution['mean'], distribution['sd']
            grid = np.linspace(min(x.min(), mean - 3.5 * sd), max(x.max(), mean + 3.5 * sd), 300)
            density = np.exp(families.log_probability(distribution, grid)) / (
                sd * np.sqrt(2 * np.pi))
            axis.plot(grid, density, color='C1', label='gaussian')
            axis.plot(x, np.zeros_like(x), '|', ms=16, mew=2, color='C0', label=label,
                      clip_on=False)
            axis.set_ylabel(f'density (1/{entry["unit"]})')
            axis.set_xlabel(entry['unit'])
        elif entry['family'] == 'rate_histogram':
            bins = distribution['bins']
            axis.bar([a for a, _, _ in bins], [p for _, _, p in bins],
                     width=[b - a for a, b, _ in bins], align='edge', color='C1', alpha=0.6,
                     edgecolor='C1', label='rate_histogram')
            axis.plot(0, distribution['p_silent'], 'o', color='C1', label='silent')
            axis.plot(x, np.zeros_like(x), '|', ms=16, mew=2, color='C0', label=label,
                      clip_on=False)
            axis.set_ylabel('probability of the bin')
            axis.set_xlabel('rate (Hz)')
        else:
            counts = np.arange(int(x.max() * 1.5) + 4)
            axis.bar(counts, [np.mean(x == k) for k in counts], color='C0', alpha=0.45,
                     label=label)
            axis.plot(counts, np.exp(families.log_probability(distribution, counts)), 'o-',
                      ms=3, color='C1', label=entry['family'])
            axis.set_ylabel('fraction of cells')
            axis.set_xlabel('count')
            axis.xaxis.get_major_locator().set_params(integer=True)
        # names are LaTeX in some files and not in others, so they are drawn as written
        axis.set_title(name, fontsize=9, parse_math=False)
        axis.legend(fontsize=7, frameon=False, markerscale=0.5)
    for axis in axes[len(drawn):]:
        axis.set_visible(False)
    figure.savefig(path, dpi=150)
    return path
