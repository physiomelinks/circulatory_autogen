'''
Standard figures of a calibration workflow run, one function per figure.

Copy this script beside a workflow with
``libcuflynx.calibration_workflow.figures.write_standard_figures(<dir>)`` and name a function in a
figure step. Each function's parameters are the input names its step must give, plus
``out_dir``::

    {"id": "z_traces", "kind": "figure",
     "function": "figures/standard_figures.py:sweep_traces",
     "inputs": {"sweep": {"sweep": "scan"}}}

==================  =======================================================  ===================
function            draws                                                    inputs (name: kind)
==================  =======================================================  ===================
sweep_traces        every output over time, a line per point, per experiment sweep: sweep
sweep_features      each feature against the swept parameters                sweep: sweep
prediction_plots    the obs_data's prediction_plots, from one simulation     simulation: sweep,
                                                                             obs_data: obs_data
validation          held-out prediction items against the model: scores,     validation:
                    a parity plot of the scalars and a plot per series        validation
protocol_inputs    each params_to_change entry over time, per experiment    obs_data: obs_data
sobol_indices       S1 and ST per output, and a heatmap of ST                sensitivity:
                                                                             sensitivity
local_sensitivity   a heatmap of a local analysis's relative sensitivities   sensitivity:
                                                                             sensitivity
pca_modes           per PCA mode its feature loadings and the ST of each     reduction:
                    parameter, and a heatmap of ST per mode                  reduction
calibration_        the best cost and each normalised parameter per          progress: progress
progress            generation (per iteration of each start)
best_fit            each data_item against the calibrated model, over its    fit: best_fit
                    trace: a page per trace and experiment
fit_errors          the best fit's error per data_item, in percent and in    errors: fit_errors
                    noise stds
mcmc_diagnostics   each walker's trace, running mean and autocorrelation    chain: mcmc_chain
emulator_           the emulator against the simulator at its held-out       emulator:
validation          points, and the residuals against each parameter        emulator_validation
posterior           a histogram per parameter, its mean and 5-95% band       distribution:
                                                                             distribution
laplace             the normal density of each parameter over +-4 std        laplace: laplace
posterior_          a uq step's posterior predictive check: each scalar      predictive:
predictive          observable's model intervals against its data, and the  posterior_predictive
                    kept traces against the recorded ones
==================  =======================================================  ===================

Run on its own, on a finished run (``--step`` picks among several figure steps)::

    python standard_figures.py <run directory> [--step <id>] [--out-dir DIR]
    python standard_figures.py <run directory> --function sweep_traces --input sweep=sweep:scan
'''
import os
import re

import numpy as np

from libcuflynx.param_id import trace_plot_rules

#: line and bar colours, in order
PALETTE = ('#5b9bd5', '#ed7d31', '#70ad47', '#ffc000', '#a142f4', '#e84a5f')
#: the most points of a sweep named in a legend
LEGEND_POINTS = 8
DPI = 120


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _stem(name):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(name)).strip('_') or 'figure'


def _save(figure, out_dir, name):
    path = os.path.join(out_dir, name)
    figure.savefig(path, dpi=DPI)
    _pyplot().close(figure)
    return path


def _point_label(names, values):
    return ', '.join(f'{name} = {value:.4g}' for name, value in zip(names, values))


def _grid(count, width=3.2, height=2.6, columns=3):
    plt = _pyplot()
    columns = min(columns, count)
    rows = -(-count // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows),
                                squeeze=False)
    for ax in axes.ravel()[count:]:
        ax.set_visible(False)
    return figure, axes.ravel()[:count]


# --------------------------------------------------------------------------------------------
# sweeps and simulations
# --------------------------------------------------------------------------------------------

def sweep_traces(sweep, out_dir):
    '''``traces_exp_<e>.png``: per experiment, a panel per output with a line per point that
    did not fail, coloured by point (named in the legend up to LEGEND_POINTS points).'''
    outputs = [str(name) for name in sweep['outputs']]
    if not outputs:
        raise ValueError('the sweep recorded no outputs over time; give its "outputs".')
    names = [str(name) for name in sweep['parameters']]
    points, failed = sweep['points'], sweep['failed']
    good = [i for i in range(len(points)) if not failed[i]]
    plt = _pyplot()
    cmap = plt.get_cmap('viridis')
    experiments = sorted(int(key.split('_')[1]) for key in sweep if key.startswith('trace_'))
    paths = []
    for e in experiments:
        time, traces = sweep[f'time_{e}'], sweep[f'trace_{e}']
        figure, axes = _grid(len(outputs))
        for o, (ax, output) in enumerate(zip(axes, outputs)):
            for n, i in enumerate(good):
                colour = (PALETTE[n % len(PALETTE)] if len(good) <= len(PALETTE)
                          else cmap(n / max(len(good) - 1, 1)))
                ax.plot(time, traces[i, o], color=colour, linewidth=1.2,
                        label=_point_label(names, points[i]) if names else None)
            ax.set_title(output, fontsize=9)
            ax.set_xlabel('time [s]', fontsize=8)
            ax.tick_params(labelsize=7)
        if names and len(good) <= LEGEND_POINTS:
            axes[0].legend(fontsize=6)
        figure.suptitle(f'experiment {e}', fontsize=10)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, f'traces_exp_{e}.png'))
    return paths


def sweep_features(sweep, out_dir):
    '''Each feature (an obs_data prediction item) against the swept parameters, as the sweep
    step draws them: ``<feature> vs <parameter>.png`` per feature and plot group.'''
    from libcuflynx.calibration_workflow.sweep import plot_features
    if not len(sweep['features']):
        raise ValueError('the sweep has no features: its obs_data has no prediction items.')
    groups = sweep['manifest'].get('plot_groups')
    if groups is None:
        raise ValueError('the sweep manifest has no plot_groups; run the sweep step again.')
    if not groups:
        raise ValueError('the sweep\'s design gives no feature plots (a grid of more than two '
                         'parameters).')
    return plot_features(groups, sweep['parameters'], sweep['points'], sweep, out_dir)


def prediction_plots(simulation, obs_data, out_dir):
    '''The obs_data's ``prediction_plots``, drawn from a simulate step (or a sweep of one point)
    that ran on that obs_data: its features give the feature kinds' model points, its traces
    the time-course kinds' outputs, which must be among the step's ``outputs``. A data_item that
    reads a model variable directly is drawn in its own unit, with the model's output converted
    to it.'''
    from libcuflynx.param_id import prediction_plots as pp
    from libcuflynx.param_id.operation_funcs import get_operation_funcs_dict_for_mode
    from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
    from libcuflynx.utilities.obs_units import to_model_units

    if len(simulation['points']) != 1:
        raise ValueError(f'prediction_plots reads one simulation (a simulate step); this step '
                         f'has {len(simulation["points"])} points.')
    if simulation['failed'][0]:
        raise ValueError('prediction_plots reads one simulation, and it failed.')
    parsed = ObsAndParamDataParser().parse_obs_data_json(obs_data_dict=obs_data)
    plots, protocol = parsed.get('prediction_plots'), parsed['protocol_info']
    if not plots:
        raise ValueError('the obs_data has no prediction_plots.')
    features = {str(name): float(value)
                for name, value in zip(simulation['features'], simulation['feature_values'][0])}
    outputs = [str(name) for name in simulation['outputs']]
    courses = {}
    for index, plot in enumerate(plots):
        if plot['kind'] not in pp.TIME_COURSE_KINDS:
            continue
        _, output, experiments = pp.resolve_time_course(plot, index, protocol)
        if output not in outputs:
            raise ValueError(f'prediction plot {plot["name"]!r} draws {output!r}, which the '
                             f'step did not record; add it to its outputs ({outputs}).')
        courses[output] = {e: (simulation[f'time_{e}'], simulation[f'trace_{e}'][0,
                                                                              outputs.index(output)])
                           for e in experiments}
    prediction_info = parsed['prediction_info']
    # the step recorded exactly the scalar features, so an operation of one is series-to-constant
    funcs = dict(get_operation_funcs_dict_for_mode('numpy'))
    for name, operation in zip(prediction_info.get('data_item_names') or [],
                               prediction_info.get('operations') or []):
        if name in features and operation is not None:
            funcs[operation] = _Scalar
    gt_df = to_model_units(parsed['gt_df'], simulation.get('model_path'))
    return pp.plot_prediction_plots(plots, gt_df, prediction_info, protocol, features,
                                    out_dir, funcs=funcs,
                                    units=pp.group_units(gt_df, prediction_info),
                                    time_courses=courses)


class _Scalar:
    series_to_constant = True


#: the scores of validation_scores.csv, in order
VALIDATION_SCORES = ('rmse', 'nrmse', 'mean_abs_z', 'within_2std')


def validation(validation, out_dir):
    '''The prediction items that carry a value against the model, from a simulate step's
    validation: ``validation_scores.csv``, per item its n_points and VALIDATION_SCORES (empty
    where an item has no std); ``validation_parity.png``, the scalar items' held-out data
    (+- std) against the model with the y = x line; and ``validation_<item>.png`` per series
    item, the data (+- std) and the model at the observation times, from the start of the
    item's sub-experiment.'''
    import csv
    items = validation['items']
    if not items:
        raise ValueError('the validation holds no item: no prediction item carries a value.')
    paths = [os.path.join(out_dir, 'validation_scores.csv')]
    with open(paths[0], 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('item', 'operation', 'unit', 'n_points') + VALIDATION_SCORES)
        for item in items:
            writer.writerow([item['data_item_name'], item.get('operation') or '',
                             item.get('unit') or '', item['n_points']] +
                            ['' if item.get(score) is None else f'{item[score]:.6g}'
                             for score in VALIDATION_SCORES])
    plt = _pyplot()
    scalars = [item for item in items if item['data_type'] != 'series']
    if scalars:
        model = np.array([item['model'][0] for item in scalars], dtype=float)
        data = np.array([item['data'][0] for item in scalars], dtype=float)
        std = np.array([(item['std'] or [0.0])[0] for item in scalars], dtype=float)
        low = min(model.min(), (data - std).min())
        high = max(model.max(), (data + std).max())
        pad = 0.05 * (high - low or abs(high) or 1.0)
        figure, ax = plt.subplots(figsize=(4.2, 4.0))
        ax.plot([low - pad, high + pad], [low - pad, high + pad], color='0.6', linestyle='--',
                linewidth=1)
        ax.errorbar(model, data, yerr=std, fmt='o', color=PALETTE[0], markersize=4, capsize=3)
        for item, x, y in zip(scalars, model, data):
            ax.annotate(item['data_item_name'], (x, y), xytext=(4, 4),
                        textcoords='offset points', fontsize=6)
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel('model', fontsize=8)
        ax.set_ylabel('held-out data', fontsize=8)
        ax.tick_params(labelsize=7)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, 'validation_parity.png'))
    for item in (item for item in items if item['data_type'] == 'series'):
        t = np.asarray(item['t'], dtype=float)
        figure, ax = plt.subplots(figsize=(5.0, 3.2))
        ax.errorbar(t, item['data'], yerr=item['std'], fmt='o', color=PALETTE[0],
                    markersize=3, capsize=2, label='held-out data')
        ax.plot(t, item['model'], color=PALETTE[1], linewidth=1.5, label='model')
        unit = f' [{item["unit"]}]' if item.get('unit') else ''
        ax.set_title(item['data_item_name'], fontsize=9)
        ax.set_xlabel('time from the sub-experiment start [s]', fontsize=8)
        ax.set_ylabel((item.get('operand') or item['data_item_name']) + unit, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, f'validation_{_stem(item["data_item_name"])}.png'))
    return paths


def protocol_inputs(obs_data, out_dir):
    '''``inputs_exp_<e>.png``: per experiment, a panel per ``params_to_change`` entry over the
    logged time (the sub-experiments end to end, the pre-pass left out). A number is held over
    its sub-experiment; a trace name is drawn from ``protocol_traces`` (``protocol_shapes``
    expanded), from the sub-experiment's start, held at its ends as Myokit holds it.'''
    from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
    protocol = ObsAndParamDataParser().parse_obs_data_json(obs_data_dict=obs_data)[
        'protocol_info']
    changes = protocol.get('params_to_change') or {}
    if not changes:
        raise ValueError('the obs_data changes no parameter: its protocol_info has no '
                         'params_to_change.')
    traces = protocol.get('protocol_traces') or {}
    labels = protocol.get('experiment_labels') or []
    paths = []
    for e, durations in enumerate(protocol['sim_times']):
        starts = np.concatenate([[0.0], np.cumsum(durations)])
        figure, axes = _grid(len(changes))
        for ax, (name, per_experiment) in zip(axes, changes.items()):
            for k, value in enumerate(per_experiment[e]):
                start, end = starts[k], starts[k + 1]
                if isinstance(value, str):
                    trace = traces[value]
                    order = np.argsort(trace['t'], kind='stable')
                    t, v = _trace_points(np.asarray(trace['t'], dtype=float)[order],
                                         np.asarray(trace['values'], dtype=float)[order],
                                         end - start)
                    ax.plot(start + t, v, color=PALETTE[0], linewidth=1.5)
                else:
                    ax.plot([start, end], [float(value)] * 2, color=PALETTE[0], linewidth=1.5)
            for boundary in starts[1:-1]:
                ax.axvline(boundary, color='0.75', linestyle=':', linewidth=1)
            ax.set_title(name, fontsize=9)
            ax.set_xlabel('time [s]', fontsize=8)
            ax.tick_params(labelsize=7)
        label = labels[e] if e < len(labels) and labels[e] else None
        figure.suptitle(f'experiment {e}' + (f': {label}' if label else ''), fontsize=10)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, f'inputs_exp_{e}.png'))
    return paths


def _trace_points(t, values, length):
    '''A trace's points over ``[0, length]``: those inside it, with repeated times kept as
    jumps, and its value interpolated (held at the trace's ends) at 0 and at ``length``.'''
    inside = (t > 0.0) & (t < length)
    times = np.concatenate([[0.0], t[inside], [length]])
    held = np.concatenate([[np.interp(0.0, t, values)], values[inside],
                           [np.interp(length, t, values)]])
    if np.any(t <= 0.0):
        held[0] = values[np.flatnonzero(t <= 0.0)[-1]]
    return times, held


# --------------------------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------------------------

def sobol_indices(sensitivity, out_dir):
    '''``sobol_<output>.png``: S1 and ST of each parameter for each output; and
    ``sobol_ST_heatmap.png``: ST, parameters by outputs, on a 0-1 scale.'''
    plt = _pyplot()
    outputs = list(sensitivity['ST'])
    if not outputs:
        raise ValueError('the sensitivity step wrote no indices.')
    parameters = list(sensitivity['ST'][outputs[0]])
    paths, x, width = [], np.arange(len(parameters)), 0.38
    for output in outputs:
        figure, ax = plt.subplots(figsize=(max(4.0, 0.6 * len(parameters) + 1.5), 3.2))
        for shift, index, colour in ((-width / 2, 'S1', PALETTE[0]),
                                     (width / 2, 'ST', PALETTE[1])):
            values = [sensitivity[index].get(output, {}).get(p, np.nan) for p in parameters]
            ax.bar(x + shift, values, width, color=colour, label=index)
        ax.set_xticks(x, parameters, rotation=45, ha='right', fontsize=7)
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))
        ax.set_title(output, fontsize=9)
        ax.legend(fontsize=7)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, f'sobol_{_stem(output)}.png'))
    table = np.array([[sensitivity['ST'][o].get(p, np.nan) for o in outputs] for p in parameters])
    figure, ax = plt.subplots(figsize=(max(4.0, 2.0 + 0.8 * len(outputs)),
                                       max(3.0, 1.5 + 0.4 * len(parameters))))
    image = ax.imshow(np.clip(table, 0, 1), cmap='viridis', vmin=0, vmax=1, aspect='auto')
    for (row, column), value in np.ndenumerate(table):
        ax.text(column, row, f'{value:.2f}', ha='center', va='center', fontsize=7,
                color='white' if value < 0.6 else 'black')
    ax.set_xticks(range(len(outputs)), outputs, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(parameters)), parameters, fontsize=7)
    ax.set_title('total-order Sobol indices (ST)', fontsize=9)
    figure.colorbar(image, ax=ax)
    figure.tight_layout()
    paths.append(_save(figure, out_dir, 'sobol_ST_heatmap.png'))
    return paths


#: the most chain steps and walkers an MCMC panel draws
MCMC_POINTS, MCMC_WALKERS = 400, 12
#: the autocorrelation a mixed chain stays within over the last ACF_TAIL of its lags
ACF_LIMIT, ACF_TAIL = 0.1, 0.2


def mcmc_diagnostics(chain, out_dir):
    '''A calibration's MCMC chain, a panel per parameter, up to MCMC_WALKERS walkers in
    PALETTE colours and MCMC_POINTS steps: ``mcmc_chain.png``, each walker's trace;
    ``mcmc_cumulative_mean.png``, each walker's running mean from step 0 (solid) and from the
    burn-in (dashed); ``mcmc_autocorrelation.png``, each walker's autocorrelation against lag
    (emcee's ``function_1d``) with guides at +-ACF_LIMIT, titled "within" when the walkers'
    mean stays inside them over the last ACF_TAIL of the lags, else "still correlated".'''
    from emcee.autocorr import function_1d
    samples = np.asarray(chain['chain'], dtype=float)
    steps, walkers, count = samples.shape
    if steps < 2:
        raise ValueError(f'the MCMC chain has {steps} step(s); there is nothing to draw.')
    names = list(chain['param_labels']) or [f'p{i}' for i in range(count)]
    start = min(max(int(chain['burn_in_index']), 0), steps - 1)
    shown = np.unique(np.linspace(0, steps - 1, min(steps, MCMC_POINTS)).astype(int))
    walkers = min(walkers, MCMC_WALKERS)
    colours = [PALETTE[w % len(PALETTE)] for w in range(walkers)]
    paths = []

    figure, axes = _grid(count)
    for p, ax in enumerate(axes):
        for w in range(walkers):
            ax.plot(shown, samples[shown, w, p], color=colours[w], linewidth=0.8, alpha=0.8)
        ax.axvline(start, color='0.6', linestyle=':', linewidth=1)
        _mcmc_axes(ax, names[p], 'step')
    figure.tight_layout()
    paths.append(_save(figure, out_dir, 'mcmc_chain.png'))

    figure, axes = _grid(count)
    for p, ax in enumerate(axes):
        for w in range(walkers):
            values = samples[:, w, p]
            from_zero = np.cumsum(values) / np.arange(1, steps + 1)
            after = np.cumsum(values[start:]) / np.arange(1, steps - start + 1)
            ax.plot(shown, from_zero[shown], color=colours[w], linewidth=1.0)
            later = shown[shown >= start]
            ax.plot(later, after[later - start], color=colours[w], linewidth=1.0,
                    linestyle='--')
        _mcmc_axes(ax, names[p], 'step')
    figure.tight_layout()
    paths.append(_save(figure, out_dir, 'mcmc_cumulative_mean.png'))

    figure, axes = _grid(count)
    lags = np.unique(np.linspace(0, steps - 1, min(steps, MCMC_POINTS)).astype(int))
    tail = lags[lags >= int((1 - ACF_TAIL) * (steps - 1))]
    for p, ax in enumerate(axes):
        acfs = np.array([_acf(function_1d, samples[:, w, p]) for w in range(walkers)])
        for w in range(walkers):
            ax.plot(lags, acfs[w, lags], color=colours[w], linewidth=0.8, alpha=0.8)
        for level in (-ACF_LIMIT, ACF_LIMIT):
            ax.axhline(level, color=PALETTE[5], linestyle='--', linewidth=1)
        ax.axhline(0.0, color='0.6', linewidth=0.8)
        mixed = bool(np.all(np.abs(np.mean(acfs[:, tail], axis=0)) <= ACF_LIMIT))
        _mcmc_axes(ax, f'{names[p]}: '
                       f'{"within" if mixed else "still correlated"}', 'lag')
    figure.tight_layout()
    paths.append(_save(figure, out_dir, 'mcmc_autocorrelation.png'))
    return paths


def _acf(function_1d, values):
    '''The autocorrelation of ``values`` (all zeros for a walker that never moved).'''
    if np.ptp(values) == 0:
        return np.zeros(len(values))
    return function_1d(values)


def _mcmc_axes(ax, title, xlabel):
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.tick_params(labelsize=7)


def local_sensitivity(sensitivity, out_dir):
    '''``local_sensitivity_heatmap.png``: a local analysis's relative sensitivities
    (|p| d(feature)/dp / |feature|), parameters by outputs, on a blue-white-red scale symmetric
    about zero.'''
    local = (sensitivity.get('local') or {}).get('relative')
    if not local:
        raise ValueError('the sensitivity step wrote no local sensitivities (sa_options '
                         'method "local").')
    plt = _pyplot()
    outputs = list(local)
    parameters = list(local[outputs[0]])
    table = np.array([[local[o].get(p, np.nan) for o in outputs] for p in parameters])
    limit = float(np.nanmax(np.abs(table))) if np.isfinite(table).any() else 1.0
    limit = limit or 1.0
    figure, ax = plt.subplots(figsize=(max(4.0, 2.0 + 0.8 * len(outputs)),
                                       max(3.0, 1.5 + 0.4 * len(parameters))))
    image = ax.imshow(table, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    for (row, column), value in np.ndenumerate(table):
        ax.text(column, row, f'{value:.2f}', ha='center', va='center', fontsize=7,
                color='white' if abs(value) > 0.6 * limit else 'black')
    ax.set_xticks(range(len(outputs)), outputs, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(parameters)), parameters, fontsize=7)
    ax.set_title('relative local sensitivity', fontsize=9)
    figure.colorbar(image, ax=ax)
    figure.tight_layout()
    return [_save(figure, out_dir, 'local_sensitivity_heatmap.png')]


def pca_modes(reduction, out_dir):
    '''Per PCA mode of a PCA reduction, ``pca_mode_<k>.png``: the mode's loading on each
    feature (signed, sorted by size) and the ST of each parameter for the mode (sorted); and
    ``pca_mode_ST_heatmap.png``: ST, modes by parameters, on a 0-1 scale (* marks a mode below
    the noise floor).'''
    modes = reduction.get('modes')
    if not modes:
        raise ValueError(f'the reduction has no PCA modes (method '
                         f'{reduction.get("reduction", {}).get("method")!r}); pca_modes draws '
                         f'a PCA reduction.')
    plt = _pyplot()
    ST = reduction['mode_indices']['ST']
    parameters = list(ST[f'mode_{modes[0]["mode"]}'])
    paths = []
    for mode in modes:
        k = mode['mode']
        loadings = sorted(mode['loadings'].items(), key=lambda item: -abs(item[1]))
        indices = sorted(ST[f'mode_{k}'].items(), key=lambda item: -item[1])
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(8.0, max(2.6, 0.9 + 0.3 * max(len(loadings), len(indices)))))
        left.barh(range(len(loadings)), [v for _, v in loadings],
                  color=[PALETTE[0] if v >= 0 else PALETTE[1] for _, v in loadings])
        left.axvline(0.0, color='0.4', linewidth=1)
        left.set_yticks(range(len(loadings)), [name for name, _ in loadings], fontsize=7)
        left.invert_yaxis()
        left.set_title('loading per feature', fontsize=9)
        right.barh(range(len(indices)), [v for _, v in indices], color=PALETTE[0])
        right.set_xlim(0, max(1.0, right.get_xlim()[1]))
        right.set_yticks(range(len(indices)), [name for name, _ in indices], fontsize=7)
        right.invert_yaxis()
        right.set_title('ST of each parameter', fontsize=9)
        for ax in (left, right):
            ax.tick_params(labelsize=7)
        note = '' if mode['informative'] else ', below the noise floor'
        figure.suptitle(f'mode {k} ({mode["variance_share"]:.0%} of the variance{note})',
                        fontsize=10)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, f'pca_mode_{k}.png'))
    table = np.array([[ST[f'mode_{m["mode"]}'].get(p, np.nan) for p in parameters]
                      for m in modes])
    figure, ax = plt.subplots(figsize=(1.2 + 0.9 * len(parameters), 1.2 + 0.5 * len(modes)))
    image = ax.imshow(np.clip(table, 0, 1), vmin=0, vmax=1, cmap='viridis', aspect='auto')
    ax.set_xticks(range(len(parameters)), parameters, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(modes)),
                  [f'mode {m["mode"]} ({m["variance_share"]:.0%})'
                   f'{"" if m["informative"] else " *"}' for m in modes], fontsize=7)
    ax.set_title('ST per PCA mode (* below the noise floor)', fontsize=9)
    figure.colorbar(image, ax=ax)
    figure.tight_layout()
    paths.append(_save(figure, out_dir, 'pca_mode_ST_heatmap.png'))
    return paths


def posterior(distribution, out_dir):
    '''``posterior.png``: per parameter a 40-bin histogram of the samples, the 5-95% band and
    the mean, titled "mean +- std, 90% CI [q05, q95]".'''
    samples, names = np.asarray(distribution['samples']), distribution['names']
    figure, axes = _grid(len(names))
    for ax, name, column in zip(axes, names, samples.T):
        mean, std = float(np.mean(column)), float(np.std(column))
        q05, q95 = np.quantile(column, [0.05, 0.95])
        ax.axvspan(q05, q95, color=PALETTE[2], alpha=0.18, linewidth=0)
        ax.hist(column, bins=40, histtype='stepfilled', color=PALETTE[0], alpha=0.45)
        ax.hist(column, bins=40, histtype='step', color=PALETTE[0])
        ax.axvline(mean, color=PALETTE[3], linewidth=1.5)
        ax.set_xlabel(name, fontsize=8)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        ax.set_title(f'{mean:.3g} ± {std:.2g}, 90% CI [{q05:.3g}, {q95:.3g}]', fontsize=7)
    figure.tight_layout()
    return [_save(figure, out_dir, 'posterior.png')]


def calibration_progress(progress, out_dir):
    '''``cost_history.png``: the best cost per generation (iteration) on a log axis, with the
    band up to the worst of the recorded best costs when a row holds several (a genetic
    algorithm's top 10), or one line per start of a multi-start run; and
    ``param_history.png``: each parameter's value normalised by its params_for_id bounds (0 at
    its min, 1 at its max) per generation, or per iteration of each start.'''
    plt = _pyplot()
    labels, starts = list(progress['param_labels']), progress['starts']
    costs = [np.asarray(row, dtype=float) for row in progress['cost_history'] if len(row)]
    if not costs and not starts:
        raise ValueError('the calibration recorded no cost history.')
    figure, ax = plt.subplots(figsize=(5.0, 3.4))
    if starts:
        for n, start in enumerate(starts):
            ax.plot(start['cost'], color=_shade(PALETTE[0], n, len(starts)), linewidth=1.2,
                    label=f'start {n}' if len(starts) <= LEGEND_POINTS else None)
        ax.set_xlabel('iteration', fontsize=8)
    else:
        best = np.array([row[0] for row in costs])
        ax.plot(best, color=PALETTE[0], linewidth=2, label='best')
        if any(row.size > 1 for row in costs):
            worst = np.array([row.max() for row in costs])
            ax.fill_between(np.arange(len(best)), best, worst, color=PALETTE[0], alpha=0.15,
                            linewidth=0, label='recorded best costs')
        ax.set_xlabel('generation', fontsize=8)
    if all(np.all(np.asarray(s['cost']) > 0) for s in starts) and all(np.all(r > 0) for r in costs):
        ax.set_yscale('log')
    ax.set_ylabel('cost', fontsize=8)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    figure.tight_layout()
    paths = [_save(figure, out_dir, 'cost_history.png')]

    histories = ([np.asarray(s['params'], dtype=float) for s in starts] if starts else
                 [np.asarray(progress['param_history_norm'], dtype=float)])
    histories = [h for h in histories if h.ndim == 2 and h.size]
    if not histories:
        return paths
    if starts:
        # a multi-start history holds actual values: normalise by the params_for_id bounds
        low = np.asarray(progress['param_mins'], dtype=float)
        span = np.asarray(progress['param_maxs'], dtype=float) - low
        histories = [(h - low) / np.where(span > 0, span, 1.0) for h in histories]
    figure, ax = plt.subplots(figsize=(5.0, 3.4))
    for p in range(histories[0].shape[1]):
        for n, history in enumerate(histories):
            ax.plot(history[:, p], linewidth=1.2,
                    color=_shade(PALETTE[p % len(PALETTE)], n, len(histories)),
                    label=(labels[p] if p < len(labels) else f'p{p}') if n == 0 else None)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('iteration' if starts else 'generation', fontsize=8)
    ax.set_ylabel('normalised value (0 at min, 1 at max)', fontsize=8)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6)
    figure.tight_layout()
    paths.append(_save(figure, out_dir, 'param_history.png'))
    return paths


def emulator_validation(emulator, out_dir):
    '''``emulator_parity.png``: per feature, the emulator's prediction against the simulated
    value at each held-out point, on a shared range with the y = x line, titled with the R2 and
    NRMSE; and ``emulator_residuals_<feature>.png``: per feature, the normalised residual
    (prediction - truth) / truth against each parameter (divided by the range of the truths
    when a truth is 0, and raw when that range is 0 too), symmetric about 0.'''
    theta, y_true, y_pred = emulator['theta'], emulator['y_true'], emulator['y_pred']
    features, parameters = emulator['feature_labels'], emulator['param_entry_labels']
    if not len(theta):
        raise ValueError('the emulator saved no held-out points.')
    plt = _pyplot()
    figure, axes = _grid(len(features), width=3.0, height=3.0)
    for f, (ax, feature) in enumerate(zip(axes, features)):
        true, pred = y_true[:, f], y_pred[:, f]
        low, high = min(true.min(), pred.min()), max(true.max(), pred.max())
        pad = 0.05 * (high - low or abs(high) or 1.0)
        ax.plot([low - pad, high + pad], [low - pad, high + pad], color='0.6', linestyle='--',
                linewidth=1)
        ax.scatter(true, pred, s=9, color=PALETTE[0], alpha=0.75)
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
        ax.set_aspect('equal')
        ax.set_xlabel('simulated', fontsize=8)
        ax.set_ylabel('emulator', fontsize=8)
        ax.tick_params(labelsize=7)
        scores = [f'{name} {values[f]:.3g}'
                  for name, values in (('R2', emulator.get('feature_r2')),
                                       ('NRMSE', emulator.get('feature_nrmse')))
                  if values is not None and f < len(values) and values[f] is not None]
        ax.set_title(feature + (f'\n{", ".join(scores)}' if scores else ''), fontsize=8)
    figure.tight_layout()
    paths = [_save(figure, out_dir, 'emulator_parity.png')]
    for f, feature in enumerate(features):
        true, residual = y_true[:, f], y_pred[:, f] - y_true[:, f]
        if np.all(true != 0):
            normalised, label = residual / true, '(emulator - simulated) / simulated'
        elif np.ptp(true) > 0:
            normalised, label = residual / np.ptp(true), '(emulator - simulated) / range'
        else:
            normalised, label = residual, 'emulator - simulated'
        limit = float(np.max(np.abs(normalised))) or 1.0
        figure, axes = _grid(len(parameters))
        for p, (ax, parameter) in enumerate(zip(axes, parameters)):
            ax.axhline(0.0, color='0.6', linestyle='--', linewidth=1)
            ax.scatter(theta[:, p], normalised, s=9, color=PALETTE[0], alpha=0.75)
            ax.set_ylim(-1.05 * limit, 1.05 * limit)
            ax.set_xlabel(parameter, fontsize=8)
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel(label, fontsize=7)
        figure.suptitle(feature, fontsize=10)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, f'emulator_residuals_{_stem(feature)}.png'))
    return paths


def _shade(colour, n, count):
    '''``colour`` lightened toward white by up to 60% as ``n`` goes from 0 to ``count - 1``.'''
    from matplotlib.colors import to_rgb
    fraction = 0.6 * n / max(count - 1, 1)
    return tuple(c + (1 - c) * fraction for c in to_rgb(colour))


def laplace(laplace, out_dir):
    '''``laplace.png``: per parameter the normal density of the Laplace approximation over
    +-4 std; a parameter with no finite positive std is marked not identifiable.'''
    names = list(laplace['parameters']) or [f'p{i}' for i in range(len(laplace['mean']))]
    figure, axes = _grid(len(names))
    for ax, name, mean, std in zip(axes, names, laplace['mean'], laplace['std']):
        ax.set_xlabel(name, fontsize=8)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        if not (np.isfinite(std) and std > 0):
            ax.text(0.5, 0.5, 'not identifiable', ha='center', va='center',
                    transform=ax.transAxes, fontsize=8)
            ax.set_xticks([])
            continue
        x = np.linspace(mean - 4 * std, mean + 4 * std, 201)
        density = np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        ax.fill_between(x, density, color=PALETTE[0], alpha=0.45, linewidth=0)
        ax.axvspan(mean - 1.645 * std, mean + 1.645 * std, color=PALETTE[2], alpha=0.18,
                   linewidth=0)
        ax.axvline(mean, color=PALETTE[3], linewidth=1.5)
        ax.set_title(f'{mean:.3g} ± {std:.2g}', fontsize=7)
    figure.tight_layout()
    return [_save(figure, out_dir, 'laplace.png')]


#: the model intervals the posterior predictive figure draws, widest first
PREDICTIVE_LEVELS = (0.95, 0.8)


def posterior_predictive(predictive, out_dir):
    '''A uq step's posterior predictive check, the model simulated at draws of the posterior:
    ``posterior_predictive_intervals.csv``, per scalar observable its data, std, the draws'
    median and PREDICTIVE_LEVELS intervals, and whether the data is inside the 95% one;
    ``posterior_predictive_intervals.png``, each observable's intervals in noise stds from its
    data (0), over the +-2 std band of the data, titled with the coverage; and
    ``posterior_predictive_<segment>_<variable>.png`` per kept trace, the draws over time with
    their median and the recorded trace of that variable, if the obs_data has one.'''
    import csv
    predictions = np.asarray(predictive['predictions'], dtype=float)
    data = np.asarray(predictive['ground_truth'], dtype=float)
    std = np.asarray(predictive['std'], dtype=float)
    labels = list(predictive['labels'])
    with np.errstate(all='ignore'):
        median = np.nanmedian(predictions, axis=0)
        bounds = {level: (np.nanpercentile(predictions, 50 * (1 - level), axis=0),
                          np.nanpercentile(predictions, 50 * (1 + level), axis=0))
                  for level in PREDICTIVE_LEVELS}
    scaled = np.isfinite(std) & (std > 0)
    paths = [os.path.join(out_dir, 'posterior_predictive_intervals.csv')]
    with open(paths[0], 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['observable', 'data', 'std', 'median'] +
                        [f'{side}_{round(100 * level)}' for level in PREDICTIVE_LEVELS
                         for side in ('low', 'high')] + ['inside_95'])
        low95, high95 = bounds[0.95]
        for k, label in enumerate(labels):
            writer.writerow([label] + [f'{v:.6g}' for v in (data[k], std[k], median[k])] +
                            [f'{bounds[level][side][k]:.6g}' for level in PREDICTIVE_LEVELS
                             for side in (0, 1)] +
                            [str(bool(low95[k] <= data[k] <= high95[k])).lower()])
    plt = _pyplot()
    shown = [k for k in range(len(labels)) if scaled[k]]
    if shown:
        figure, ax = plt.subplots(figsize=(7.0, max(2.4, 1.2 + 0.32 * len(shown))))
        ax.axvspan(-2, 2, color='0.9', linewidth=0, label='data ± 2 std')
        ax.axvline(0, color='0.5', linewidth=1)
        rows = np.arange(len(shown))[::-1]
        for n, level in enumerate(PREDICTIVE_LEVELS):
            low, high = ((bounds[level][side][shown] - data[shown]) / std[shown]
                         for side in (0, 1))
            ax.hlines(rows, low, high, color=_shade(PALETTE[0], len(PREDICTIVE_LEVELS) - 1 - n,
                                                    len(PREDICTIVE_LEVELS)),
                      linewidth=4 + 3 * n, label=f'model {round(100 * level)}%')
        ax.plot((median[shown] - data[shown]) / std[shown], rows, 'o', color=PALETTE[1],
                markersize=4, label='model median')
        ax.set_yticks(rows)
        ax.set_yticklabels([labels[k] for k in shown], fontsize=7)
        ax.set_ylim(-0.7, len(shown) - 0.3)
        ax.set_xlabel('(model - data) / std', fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
        coverage = (predictive.get('coverage') or {}).get('coverage', {})
        levels = sorted(coverage.get('levels', {}).items(), key=lambda kv: -float(kv[0]))
        title = 'data inside the model interval, of %d observables: %s' % (
            coverage.get('num_observables', len(labels)),
            ', '.join(f'{100 * row["predictive_coverage"]:.0f}% at {100 * float(level):.0f}%'
                      for level, row in levels))
        left_out = [labels[k] for k in range(len(labels)) if not scaled[k]]
        if left_out:
            title += '\nnot drawn (no std): ' + ', '.join(left_out)
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.01, 1.0))
        figure.tight_layout()
        paths.append(_save(figure, out_dir, 'posterior_predictive_intervals.png'))
    series = predictive.get('series')
    if series:
        meta = series.get('meta') or {}
        segment_names = meta.get('experiment_labels') or []
        for key, traces in series['traces'].items():
            segment, _, variable = key.partition('|')
            t = np.asarray(series['time'][segment], dtype=float)
            figure, ax = plt.subplots(figsize=(5.0, 3.2))
            for n, trace in enumerate(np.asarray(traces, dtype=float)):
                ax.plot(t, trace, color=PALETTE[0], alpha=0.3, linewidth=0.8,
                        label='posterior draws' if n == 0 else None)
            with np.errstate(all='ignore'):
                ax.plot(t, np.nanmedian(traces, axis=0), color=PALETTE[0], linewidth=1.8,
                        label='median')
            for observable in meta.get('observables', []):
                if observable.get('kind') == 'series' and \
                        str(observable['segment']) == segment and \
                        observable['variable'] == variable:
                    ax.plot(observable['time'], observable['values'], color=PALETTE[1],
                            linewidth=1.2, label=observable['label'])
            exp_sub = (meta.get('segments') or {}).get(segment)
            where = f'segment {segment}'
            if exp_sub:
                name = (segment_names[exp_sub[0]] if exp_sub[0] < len(segment_names)
                        else f'experiment {exp_sub[0]}')
                where = f'{name}, sub-experiment {exp_sub[1]}'
            ax.set_title(f'{variable} ({where})', fontsize=9)
            ax.set_xlabel('time from the sub-experiment start [s]', fontsize=8)
            ax.set_ylabel(variable, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)
            figure.tight_layout()
            paths.append(_save(figure, out_dir,
                               f'posterior_predictive_{_stem(segment)}_{_stem(variable)}.png'))
    return paths


#: obs_data units drawn in a unit easier to read, as the calibration's own plots draw them:
#: unit -> (factor, label)
DISPLAY_UNITS = {'m3_per_s': (1e6, 'cm^3/s'), 'm3': (1e6, 'cm^3'), 'J_per_m3': (1e-3, 'kPa')}


def _constant_span(t, kwargs):
    '''The times a constant's line spans: its subexperiment, or the part of it an
    ``*_in_range`` operation reads (``start_frac`` / ``end_frac`` of the subexperiment).'''
    lo, hi = float(t[0]), float(t[-1])
    kwargs = kwargs if isinstance(kwargs, dict) else {}
    try:
        start = float(kwargs.get('start_frac') or 0.0)
        end = float(1.0 if kwargs.get('end_frac') is None else kwargs['end_frac'])
    except (TypeError, ValueError):
        return np.array([lo, hi])
    if not (0.0 <= start < end):
        return np.array([lo, hi])
    return np.array([lo + start * (hi - lo), lo + end * (hi - lo)])


#: the model's trace and the shading of a trace plot's alternate phases
MODEL_COLOUR, PHASE_SHADE = '#2357a8', '#eef0f2'
#: the first operands of a constant measured on no trace of its own: one combining other
#: items (a subtraction, say: no operand) or a time (time_to_*): drawn on its own figure
OFF_TRACE = ('', 'time')
#: the font size of a phase label
PHASE_LABEL_SIZE = 7


def _off_trace(item):
    '''Whether ``item`` is a constant measured on no trace of its own (OFF_TRACE).'''
    return item['data_type'] == 'constant' and item['trace_name'] in OFF_TRACE


def best_fit(fit, out_dir):
    '''``best_fit_<trace>_exp_<e>.png`` per trace a data_item is measured on and experiment:
    ``draw_best_fit`` in png.'''
    return draw_best_fit(fit, out_dir)


def draw_best_fit(fit, out_dir, formats=('png',)):
    '''``best_fit_<trace>_exp_<e>.<format>`` per trace a data_item is measured on and
    experiment, by the trace-plot rules (``libcuflynx.param_id.trace_plot_rules``): the
    model's trace over the whole experiment, its sub-experiments as phases (alternate ones
    shaded, labelled when wide enough), and the experiment's controlled inputs
    (``params_to_change``) that change in it on their own axes above it, those held in one
    line under the title. Per item, the data are dashed with their 80% likelihood interval
    (``trace_plot_rules.likelihood_interval``, from the item's cost_type) shaded, and the
    calibrated model's value as a solid line: a constant (``plot_type`` horizontal) over its
    subexperiment (or the part of it the operation reads); one measured from the trace's
    minimum (horizontal_from_min) from that minimum; vertical is a time; an item draws each
    type its ``plot_type`` lists. A series is its values with interval bars. A cost with no
    interval draws the data alone and says "no interval" in the legend. An item that is not
    fitted says so in the legend ("weight=0", or "not fitted" for a placeholder std) and is
    drawn hatched; with a placeholder std (a helper item, read by a later item's
    operation_kwargs) only the model's value is drawn, solid, its legend naming the items it
    feeds. Legend keys say what the dashed, shaded and solid marks are. The legend names each
    item's source; the title the experiment and the sources. Constants whose ``plot_type``
    holds a separate_vs_* type are drawn by ``_subexp_features`` too; those with no other
    type, or measured on no trace of their own (OFF_TRACE), only there. Returns every file
    written.'''
    from libcuflynx.param_id import trace_plot_rules as rules
    from libcuflynx.utilities.obs_data_helpers import draws_only_off_trace, separate_plot_type
    items = [item for item in fit['items'] if item['data_type'] in ('constant', 'series')]
    feeds = _feeds(fit['items'])
    cost_funcs = _cost_funcs(fit.get('cost_funcs_path'))
    pages, separate = {}, {}
    for item in items:
        if separate_plot_type(item['plot_type']):
            separate.setdefault((item['item_name'], item['experiment_idx']), []).append(item)
        elif _off_trace(item):
            separate.setdefault((item['data_item_name'], item['experiment_idx']), []).append(item)
        if not draws_only_off_trace(item['plot_type']) and not _off_trace(item):
            pages.setdefault((item['trace_name'], item['experiment_idx']), []).append(item)
    labels = fit.get('experiment_labels') or []
    protocol = fit.get('protocol_info') or {'params_to_change': fit.get('params_to_change')}
    sim_times = protocol.get('sim_times') or []
    units = fit.get('input_units') or {}
    plt = _pyplot()
    paths = []
    for (trace, e), page in pages.items():
        factor, unit = DISPLAY_UNITS.get(page[0]['unit'], (1.0, page[0]['unit']))
        durations = sim_times[e] if e < len(sim_times) else [page[0]['window'][1]]
        inputs, held = {}, []
        for name, rows in (protocol.get('params_to_change') or {}).items():
            if e >= len(rows):
                continue
            if len({str(v) for v in rows[e]}) > 1:
                inputs[name] = rows[e]
            else:
                held.append(rules.controlled_summary(name, rows[e], durations,
                                                     units.get(name) or ''))
        figure, axes = plt.subplots(
            len(inputs) + 1, 1, sharex=True, squeeze=False,
            figsize=(6.4, 3.8 + 0.7 * len(inputs)),
            gridspec_kw={'height_ratios': [1] * len(inputs) + [4]})
        axes = list(axes[:, 0])
        ax = axes[-1]
        windows = rules.phase_windows(durations)
        phases = rules.merged_phases(windows, rules.phase_labels(protocol, e, units))
        for axis in axes:
            _draw_phases(axis, phases)
        for axis, (name, values) in zip(axes, inputs.items()):
            _draw_input(axis, name, values, windows, durations, units.get(name) or '')
        drawn = _draw_page(ax, page, factor, rules, feeds, cost_funcs)
        if not drawn:
            plt.close(figure)
            continue
        width = windows[-1][1] - windows[0][0] if windows else 0.0
        # points across the axis; a label is drawn where it fits its phase
        across = figure.get_figwidth() * ax.get_position().width * 72
        phase_texts = []
        for start, end, label in phases:
            share = (end - start) / width if width else 0.0
            if (share >= rules.PHASE_LABEL_MIN_FRACTION
                    and len(label) * PHASE_LABEL_SIZE * 0.6 <= share * across):
                phase_texts.append(ax.text(
                    (start + end) / 2, 0.98, label, transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=PHASE_LABEL_SIZE, color='#4a5560'))
        ax.set_xlabel('time [s]', fontsize=8)
        ax.set_ylabel(f'{trace} [{unit}]', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)
        label = labels[e] if e < len(labels) and labels[e] else f'experiment {e}'
        sources = [rules.data_source(item['data_reference']) for item in page
                   if rules.is_fitted(item.get('weight'), item['std'])]
        title = rules.trace_title(label, sources)
        if held:
            title += '\nheld: ' + ', '.join(held)
        figure.suptitle(title, fontsize=9, x=0.01, ha='left')
        figure.tight_layout()
        _raise_above(ax, phase_texts)
        paths += _save_formats(figure, out_dir, f'best_fit_{_stem(trace)}_exp_{e}', formats)
    paths += _subexp_features(separate, labels, fit.get('params_to_change') or {}, out_dir,
                              formats, cost_funcs)
    if not paths:
        raise ValueError('no data_item of the calibration has a model trace or a value to '
                         'draw.')
    return paths


def _raise_above(ax, texts, gap=0.02):
    '''Raise the top of ``ax``'s y-axis until nothing drawn in data coordinates (lines,
    bands, error bars) reaches into any of ``texts`` (labels placed in axes-fraction height,
    such as the phase labels), leaving ``gap`` (axes fraction) between them.'''
    if not texts:
        return
    renderer = ax.figure.canvas.get_renderer()
    to_axes = ax.transAxes.inverted()
    to_data = ax.transData.inverted()
    curves = [line.get_xydata() for line in ax.lines if line.get_transform() == ax.transData]
    curves += [path.vertices for collection in ax.collections
               if collection.get_transform() == ax.transData
               for path in collection.get_paths()]
    low, high = ax.get_ylim()
    top = high
    for text in texts:
        box = text.get_window_extent(renderer)
        (left, _), (right, _) = to_data.transform([[box.x0, box.y0], [box.x1, box.y0]])
        floor = to_axes.transform([[box.x0, box.y0]])[0, 1] - gap
        highest = max((_highest_between(xy, left, right) for xy in curves), default=-np.inf)
        if highest > low and floor > 0:
            top = max(top, low + (highest - low) / floor)
    if top > high:
        ax.set_ylim(low, top)


def _highest_between(xy, left, right):
    '''The highest y of the polyline ``xy`` (n x 2) between ``left`` and ``right``;
    -inf if it has no point there.'''
    xy = np.asarray(xy, dtype=float)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if not len(xy):
        return -np.inf
    x, y = xy[:, 0], xy[:, 1]
    inside = (x >= left) & (x <= right)
    best = y[inside].max() if inside.any() else -np.inf
    x0, x1, y0, y1 = x[:-1], x[1:], y[:-1], y[1:]
    crosses = (np.minimum(x0, x1) <= right) & (np.maximum(x0, x1) >= left) & (x0 != x1)
    for edge in (left, right):
        at = crosses & (np.minimum(x0, x1) <= edge) & (np.maximum(x0, x1) >= edge)
        if at.any():
            share = (edge - x0[at]) / (x1[at] - x0[at])
            best = max(best, (y0[at] + share * (y1[at] - y0[at])).max())
    return best


def _draw_phases(ax, phases):
    '''Shade alternate phases and draw a dotted line at each inner boundary.'''
    for n, (start, end, _) in enumerate(phases):
        if n % 2 == 0:
            ax.axvspan(start, end, color=PHASE_SHADE, linewidth=0, zorder=0)
        if n:
            ax.axvline(start, color='#7a8590', linestyle=':', linewidth=0.8, zorder=1)


def _draw_input(ax, name, values, windows, durations, unit=''):
    '''A controlled input over the experiment: numbers as one stepped line (so a short pulse
    still shows as an edge), a protocol trace or shape by name; its summary as the axis
    title.'''
    from libcuflynx.param_id import trace_plot_rules as rules
    t, v = [], []
    for (start, end), value in zip(windows, values):
        if isinstance(value, str):
            ax.text((start + end) / 2, 0.5, value, transform=ax.get_xaxis_transform(),
                    ha='center', va='center', fontsize=6)
            value = None
        t += [start, end]
        v += [np.nan if value is None else float(value)] * 2
    ax.plot(t, v, color='#4a5560', linewidth=1.2)
    ax.set_title(rules.controlled_summary(name, values, durations, unit), fontsize=7, loc='left',
                 pad=2)
    ax.tick_params(labelsize=6)


#: the data's interval, as its legend names it
INTERVAL_LABEL = f'{trace_plot_rules.INTERVAL_LEVEL:.0%}'
#: the model's values are drawn above its trace (zorder 3), which is often flat under them
VALUE_Z = 4


def _feeds(items):
    '''{data_item_name: the legend names of the items whose operation_kwargs read it}.'''
    names = {item['data_item_name'] for item in items}
    feeds = {}
    for item in items:
        for value in (item.get('operation_kwargs') or {}).values():
            if isinstance(value, str) and value in names:
                feeds.setdefault(value, []).append(item.get('legend_name') or
                                                   item['data_item_name'])
    return feeds


def _draw_page(ax, page, factor, rules, feeds=None, cost_funcs=None):
    '''The model's trace and each item of one trace plot; whether anything was drawn.'''
    from libcuflynx.utilities.obs_data_helpers import plot_type_list
    drawn = model_value = data = False
    whole = next((item for item in page if item.get('experiment_model') is not None), None)
    if whole is not None:
        ax.plot(whole['experiment_t'], factor * whole['experiment_model'], color=MODEL_COLOUR,
                linewidth=1.8, label='Model', zorder=3)
        drawn = True
    else:
        segments = set()
        for item in page:
            if item['model'] is not None and item['subexperiment_idx'] not in segments:
                ax.plot(item['t'], factor * item['model'], color=MODEL_COLOUR, linewidth=1.8,
                        label='Model' if not segments else '_nolegend_', zorder=3)
                segments.add(item['subexperiment_idx'])
                drawn = True
    for n, item in enumerate(page):
        colour = PALETTE[(n + 1) % len(PALETTE)]
        value, std = item['value'], item['std']
        if value is None:
            continue
        fitted = rules.is_fitted(item.get('weight'), std)
        placeholder = std is not None and np.all(
            np.abs(np.asarray(std, dtype=float)) >= rules.NOT_FITTED_STD)
        bars = None if placeholder else _interval_bars(item, cost_funcs)
        label = rules.legend_label(item.get('legend_name') or item['data_item_name'],
                                   rules.data_source(item['data_reference']), fitted,
                                   item.get('weight'), placeholder or bars is not None)
        if item['data_type'] == 'series':
            ax.errorbar(item['obs_t'], factor * np.asarray(value, dtype=float),
                        yerr=None if bars is None else factor * bars,
                        fmt='o', markersize=3, linewidth=0.8,
                        color='k' if fitted else '#9aa3ab', label=label)
            drawn = data = True
            continue
        for plot_type in plot_type_list(item['plot_type']):
            if plot_type == 'vertical':
                if bars is not None:
                    ax.axvspan(value - bars[0][0], value + bars[1][0], color=colour,
                               alpha=0.25 if fitted else 0.1, hatch=None if fitted else '//',
                               linewidth=0)
                ax.axvline(value, color=colour, linestyle='--', label=label)
                if item['fit'] is not None:
                    ax.axvline(item['fit'], color=colour, linestyle='-', zorder=VALUE_Z)
                    model_value = True
                label, drawn, data = '_nolegend_', True, True
                continue
            if plot_type == 'horizontal':
                base = 0.0
            elif plot_type == 'horizontal_from_min' and item['model'] is not None:
                base = float(np.min(item['model']))
            else:
                continue
            span = _constant_span(item['window'], item['operation_kwargs'])
            if placeholder:
                if item['fit'] is not None:
                    fed = (feeds or {}).get(item['data_item_name'])
                    name = item.get('legend_name') or item['data_item_name']
                    ax.plot(span, factor * np.full(2, base + item['fit']), color=colour,
                            linestyle='-', linewidth=1.0, zorder=VALUE_Z,
                            label=f"{name} (model{', feeds ' + ', '.join(fed) if fed else ''})")
                    drawn = model_value = True
                continue
            if bars is not None:
                ax.fill_between(span, factor * (base + value - bars[0][0]),
                                factor * (base + value + bars[1][0]),
                                color=colour, alpha=0.25 if fitted else 0.1,
                                hatch=None if fitted else '//', linewidth=0, label=label)
                label = '_nolegend_'
            ax.plot(span, factor * np.full(2, base + value), color=colour, linewidth=1.0,
                    linestyle='--', label=label)
            if item['fit'] is not None:
                ax.plot(span, factor * np.full(2, base + item['fit']), color=colour,
                        linestyle='-', linewidth=1.0, zorder=VALUE_Z)
                model_value = True
            label, drawn, data = '_nolegend_', True, True
    if data:
        ax.plot([], [], color='0.4', linestyle='--', linewidth=1.0,
                label=f'dashed: data, shaded: {INTERVAL_LABEL} interval')
    if model_value:
        ax.plot([], [], color='0.4', linestyle='-', linewidth=1.0,
                label="solid: calibrated model's value")
    return drawn


def _interval_bars(item, cost_funcs=None):
    '''``[[below], [above]]`` of a data item's value (one column per value of a series) to the
    ends of its likelihood interval (``trace_plot_rules.likelihood_interval``); None when its
    cost has none.'''
    from libcuflynx.param_id import trace_plot_rules as rules
    values = np.atleast_1d(np.asarray(item['value'], dtype=float))
    stds = np.broadcast_to(np.asarray(
        np.nan if item['std'] is None else item['std'], dtype=float), values.shape)
    bars = []
    for value, std in zip(values, stds):
        interval = rules.likelihood_interval({**item, 'value': value, 'std': std},
                                             rules.INTERVAL_LEVEL, cost_funcs)
        if interval is None:
            return None
        bars.append((value - interval[0], interval[1] - value))
    return np.array(bars, dtype=float).T


def _save_formats(figure, out_dir, stem, formats):
    '''Save ``figure`` as ``<stem>.<format>`` per format and close it; the paths.'''
    paths = [os.path.join(out_dir, f'{stem}.{extension}') for extension in formats]
    for path in paths[:-1]:
        figure.savefig(path, dpi=DPI)
    _save(figure, out_dir, os.path.basename(paths[-1]))
    return paths


def _cost_funcs(external_path=None):
    '''The cost functions a calibration scored with: the built-in ones and, given its
    cost_funcs_external_path, the user's.'''
    from libcuflynx.funcs.cost_funcs_user import get_cost_funcs_dict_for_mode
    return get_cost_funcs_dict_for_mode('numpy', external_path)


def _subexp_features(groups, labels, params_to_change, out_dir, formats=('png',),
                     cost_funcs=None):
    '''``best_fit_<item>_exp_<e>.<format>`` per (item_name, experiment) of ``best_fit``'s
    constants drawn on a figure of their own (and per data_item of a constant measured on no
    trace of its own, OFF_TRACE): per subexperiment, the data with its 80% likelihood
    interval as a bar (``_interval_bars``) and the
    calibrated model's value beside it, against the subexperiment index or, for
    separate_vs_params_to_change, the value its params_to_change entry sets.'''
    from libcuflynx.utilities.obs_data_helpers import separate_feature_axis, separate_plot_type
    plt = _pyplot()
    paths = []
    for (name, e), group in groups.items():
        xs, xlabel, step = separate_feature_axis(
            separate_plot_type(group[0]['plot_type']), params_to_change, e,
            [item['subexperiment_idx'] for item in group])
        figure, ax = plt.subplots(figsize=(6.4, 3.8))
        drawn = False
        for x, item in zip(xs, group):
            value, fit = item['value'], item['fit']
            if value is not None:
                ax.errorbar(x - 0.1 * step, value, fmt='o', color='k', markersize=4, capsize=3,
                            yerr=_interval_bars(item, cost_funcs),
                            label=f'data ({INTERVAL_LABEL} interval)' if not drawn
                            else '_nolegend_')
            if fit is not None:
                ax.plot(x + 0.1 * step, fit, 'o', color=PALETTE[0], markerfacecolor='none',
                        label='model' if not drawn else '_nolegend_')
            drawn = drawn or value is not None or fit is not None
        if not drawn:
            plt.close(figure)
            continue
        ticks = sorted(set(xs))
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0] - 0.5 * step, ticks[-1] + 0.5 * step)
        ax.set_xlabel(xlabel if xlabel != 'subexperiment' else 'sub-experiment', fontsize=8)
        unit = group[0]['unit']
        ax.set_ylabel(f'{name} [{unit}]' if unit else name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
        ax.set_title(labels[e] if e < len(labels) and labels[e] else f'experiment {e}',
                     fontsize=9)
        figure.tight_layout()
        paths += _save_formats(figure, out_dir, f'best_fit_{_stem(name)}_exp_{e}', formats)
    return paths


def fit_errors(errors, out_dir):
    '''The best fit's error per data_item, from a calibration step: ``fit_errors.csv`` (name,
    percent and std error, data_reference); ``fit_percent_error.png``, a bar per item of
    100 (model - data) / data; and ``fit_std_error.png``, a bar per item in noise stds, over
    the +-1 and +-2 std bands.'''
    import csv
    names = list(errors['names'])
    percent = np.asarray(errors['percent_error'], dtype=float)
    std = np.asarray(errors['std_error'], dtype=float)
    if not names:
        raise ValueError('the calibration scored no data_item.')
    references = list(errors.get('data_references') or [''] * len(names))
    paths = [os.path.join(out_dir, 'fit_errors.csv')]
    with open(paths[0], 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('data_item', 'percent_error', 'std_error', 'data_reference'))
        for row in zip(names, percent, std, references):
            writer.writerow([row[0], f'{row[1]:.6g}', f'{row[2]:.6g}', row[3]])
    plt = _pyplot()
    rows = np.arange(len(names))[::-1]
    height = max(2.4, 1.0 + 0.3 * len(names))
    for values, name, label, bands in (
            (percent, 'fit_percent_error.png', 'error [%]: 100 (model - data) / data', ()),
            (std, 'fit_std_error.png', 'error [noise stds]: (model - data) / std', (2, 1))):
        figure, ax = plt.subplots(figsize=(6.0, height))
        for n, band in enumerate(bands):
            ax.axvspan(-band, band, color=str(0.92 - 0.06 * n), linewidth=0)
        ax.axvline(0, color='0.5', linewidth=1)
        colours = [PALETTE[0] if not bands or abs(v) <= 2 else PALETTE[1] for v in values]
        ax.barh(rows, values, color=colours, height=0.6)
        ax.set_yticks(rows)
        ax.set_yticklabels(names, fontsize=7)
        ax.set_ylim(-0.7, len(names) - 0.3)
        ax.set_xlabel(label, fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
        figure.tight_layout()
        paths.append(_save(figure, out_dir, name))
    return paths


FIGURES = [sweep_traces, sweep_features, prediction_plots, validation, protocol_inputs,
           sobol_indices,
           local_sensitivity, pca_modes, calibration_progress, best_fit, fit_errors,
           mcmc_diagnostics, emulator_validation, posterior, laplace,
           posterior_predictive]


def main(argv=None):
    from libcuflynx.calibration_workflow.figures import figure_main
    return figure_main(FIGURES, argv)


if __name__ == '__main__':
    main()
