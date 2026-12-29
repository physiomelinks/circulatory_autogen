"""Posterior-predictive plots and the prior density (from #367).

These answer "does the calibrated model reproduce the data, and with what spread", which a
best-fit line cannot show. The tests below drive them from stub engines, so they exercise the
aggregation, the file writing and the prior maths without running a simulation.
"""
import os

import numpy as np
import pytest

from libcuflynx.param_id.paramID import CVS0DParamID, integrate_trapezoid


class _StubEngine:
    """An ParamID stand-in: returns canned observables and records resets."""

    def __init__(self, values_by_call, param_id_info=None, best_param_vals=None):
        self._values = values_by_call
        self._call = 0
        self.param_id_info = param_id_info or {}
        self.best_param_vals = best_param_vals
        self.sim_helper = self
        self.resets = 0

    def get_cost_and_obs_from_params(self, param_vals, reset=True):
        value = self._values[self._call % len(self._values)]
        self._call += 1
        return 0.0, [{'const': [value]}]

    def get_obs_output_dict(self, obs_item):
        return obs_item

    def reset_and_clear(self):
        self.resets += 1

    # exercised by get_prior_pdf
    def get_lnprior_from_params(self, param_vals):
        mins = np.asarray(self.param_id_info['param_mins'], dtype=float)
        maxs = np.asarray(self.param_id_info['param_maxs'], dtype=float)
        param_vals = np.asarray(param_vals, dtype=float)
        if np.any(param_vals < mins) or np.any(param_vals > maxs):
            return -np.inf
        prior = self.param_id_info.get('param_prior_types', ['uniform'])[0]
        if prior == 'normal':
            mean = 0.5 * (mins[0] + maxs[0])
            std = (maxs[0] - mins[0]) / 6.0
            return -0.5 * ((param_vals[0] - mean) / std) ** 2
        return 0.0


def _plotter(tmp_path, engine, names=('x',), data_types=('constant',), units=('dimensionless',),
             num_experiments=1, num_sub=(1,)):
    obj = CVS0DParamID.__new__(CVS0DParamID)
    obj.rank = 0
    obj.mcmc_instead = False
    obj.param_id = engine
    obj.plot_dir = str(tmp_path)
    obj.output_dir = str(tmp_path)
    obj.obs_info = {
        'item_names_for_plotting': list(names),
        'data_types': list(data_types),
        'units': list(units),
        'experiment_idxs': [0] * len(names),
        'subexperiment_idxs': [0] * len(names),
        # Like the parser: the const arrays hold only the constant items.
        'const_idx_to_obs_idx': [i for i, t in enumerate(data_types) if t == 'constant'],
        'series_idx_to_obs_idx': [i for i, t in enumerate(data_types) if t == 'series'],
        'freq_idx_to_obs_idx': [i for i, t in enumerate(data_types) if t == 'frequency'],
        'ground_truth_const': [1.0] * list(data_types).count('constant'),
        'std_const_vec': [0.1] * list(data_types).count('constant'),
        'ground_truth_prob_dist_params': [None] * len(names),
    }
    obj.protocol_info = {
        'num_experiments': num_experiments,
        'num_sub_per_exp': list(num_sub),
        'experiment_labels': ['baseline'],
        'experiment_colors': ['C0'],
    }
    return obj


# ---------------------------------------------------------------------------
# predictive values
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_each_posterior_draw_is_simulated_and_collected(tmp_path):
    engine = _StubEngine([1.0, 2.0, 3.0])
    plotter = _plotter(tmp_path, engine)

    values = plotter._posterior_predictive_values(np.arange(3, dtype=float).reshape(3, 1),
                                                  n_sims=3)

    assert sorted(values['x'][0]) == [1.0, 2.0, 3.0]
    assert engine.resets == 3, 'the simulation must be reset between posterior draws'


class _MixedEngine(_StubEngine):
    """Returns observables shaped as get_obs_output_dict shapes them: one array per data_type,
    indexed among the items of that type."""

    def get_cost_and_obs_from_params(self, param_vals, reset=True):
        return 0.0, [{'const': [1.25, 1.47], 'series': [np.array([0.0, 2.0]), np.array([7.0, 5.0])],
                      'amp': [np.array([0.3, 0.1])]}]


@pytest.mark.unit
def test_each_item_is_simulated_from_its_own_entry_whatever_the_order(tmp_path):
    """Series, two constants, a frequency item and a second series: each feature's simulated
    value is its own, not the entry at its position among all items, and the frequency item is
    left out (#1086)."""
    names = ('s1', 'a', 'b', 'f', 's2')
    plotter = _plotter(tmp_path, _MixedEngine([0.0]), names=names,
                       data_types=('series', 'constant', 'constant', 'frequency', 'series'),
                       units=('dimensionless',) * 5)
    values = plotter._posterior_predictive_values(np.zeros((1, 1)), n_sims=1)
    assert {n: v[0] for n, v in values.items()} == {'s1': [2.0], 'a': [1.25], 'b': [1.47],
                                                    's2': [7.0]}


@pytest.mark.unit
def test_more_requested_draws_than_samples_uses_what_there_is(tmp_path):
    """np.random.choice(replace=False) raises when asked for more than it has."""
    engine = _StubEngine([1.0])
    plotter = _plotter(tmp_path, engine)
    values = plotter._posterior_predictive_values(np.zeros((2, 1)), n_sims=500)
    assert len(values['x'][0]) == 2


@pytest.mark.unit
def test_a_constant_observation_is_expanded_into_a_comparable_spread(tmp_path):
    """A constant observation is a mean and a std, not samples. Drawing from it makes the
    comparison distribution-against-distribution rather than distribution-against-a-line."""
    plotter = _plotter(tmp_path, _StubEngine([1.0]))
    values = {'x': {}}
    plotter._add_measured_values(values)

    measured = values['x']['exp_data']
    assert len(measured) == 20
    assert np.mean(measured) == pytest.approx(1.0, abs=0.15)


@pytest.mark.unit
def test_distribution_measurements_are_used_as_given(tmp_path):
    """An observation stated as a distribution already *is* samples, so it must not be re-drawn
    from a mean and a std -- it has neither (issue #421)."""
    plotter = _plotter(tmp_path, _StubEngine([1.0]), data_types=('constant',))
    plotter.obs_info['ground_truth_prob_dist_params'] = [{'data_points': [1.0, 2.0, 3.0]}]
    values = {'x': {}}
    plotter._add_measured_values(values)
    assert list(values['x']['exp_data']) == [1.0, 2.0, 3.0]


@pytest.mark.unit
def test_each_constant_is_measured_against_its_own_value_after_a_series(tmp_path):
    """The const arrays hold only the constant items: a series before two constants must not
    shift which value and std each constant is drawn from (#1086)."""
    plotter = _plotter(tmp_path, _StubEngine([1.0]), names=('s', 'a', 'b'),
                       data_types=('series', 'constant', 'constant'), units=('dimensionless',) * 3)
    plotter.obs_info['ground_truth_const'] = [10.0, 1000.0]
    plotter.obs_info['std_const_vec'] = [1e-6, 1e-3]
    values = {'s': {}, 'a': {}, 'b': {}}
    plotter._add_measured_values(values)
    assert np.mean(values['a']['exp_data']) == pytest.approx(10.0)
    assert np.mean(values['b']['exp_data']) == pytest.approx(1000.0)
    assert np.std(values['b']['exp_data']) < 1e-2


# ---------------------------------------------------------------------------
# csv + figures
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_the_predictions_are_saved_long_format(tmp_path):
    """The csv is what someone re-plots or re-analyses from without paying for the simulations
    again, so it has to distinguish simulated rows from measured ones."""
    import pandas as pd

    plotter = _plotter(tmp_path, _StubEngine([1.0]))
    plotter.save_posterior_predictions({'x': {0: [1.0, 2.0], 'exp_data': [1.1]}})

    df = pd.read_csv(os.path.join(tmp_path, 'posterior_predictions.csv'))
    assert set(df.columns) == {'feature', 'experiment_idx', 'value', 'data_type'}
    assert sorted(df['data_type'].unique()) == ['experimental', 'simulated']
    assert len(df) == 3


@pytest.mark.unit
def test_with_only_frequency_items_the_csv_still_has_its_header(tmp_path):
    """Every item left out gives no rows, and the csv must still read back (#1086)."""
    import pandas as pd

    plotter = _plotter(tmp_path, _StubEngine([1.0]), names=('f',), data_types=('frequency',))
    plotter.save_posterior_predictions(plotter._posterior_predictive_values(np.zeros((1, 1)), 1))

    df = pd.read_csv(os.path.join(tmp_path, 'posterior_predictions.csv'))
    assert list(df.columns) == ['feature', 'experiment_idx', 'value', 'data_type']
    assert df.empty


@pytest.mark.unit
def test_the_grid_is_drawn_once_not_once_per_feature(tmp_path, monkeypatch):
    """#367 called plot_distribution_grid inside the per-feature loop, redrawing the whole grid
    once per feature and keeping only the last."""
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _StubEngine([1.0, 2.0]), names=('a', 'b'),
                       data_types=('constant', 'constant'),
                       units=('dimensionless', 'dimensionless'))

    calls = []
    monkeypatch.setattr(type(plotter), 'plot_distribution_grid',
                        lambda self, values: calls.append(values))

    plotter.plot_boxplots_for_predictions(np.zeros((4, 1)), n_sims=2)
    assert len(calls) == 1


@pytest.mark.unit
def test_the_grid_draws_one_panel_per_feature_and_none_for_a_frequency_item(tmp_path,
                                                                            monkeypatch):
    """A frequency item gets no panel, and a series and a frequency item sharing a label get one
    panel, not two (#1086)."""
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _MixedEngine([0.0]), names=('x', 'x', 'c'),
                       data_types=('series', 'frequency', 'constant'),
                       units=('dimensionless',) * 3)
    drawn = []
    monkeypatch.setattr(type(plotter), '_draw_density',
                        staticmethod(lambda ax, data, label, color: drawn.append(ax.get_title())))
    plotter.plot_distribution_grid(plotter._posterior_predictive_values(np.zeros((1, 1)), 1))
    assert len(drawn) == 4, 'two curves for each of the two features x and c'


@pytest.mark.unit
def test_a_panel_shows_the_unit_of_the_item_it_draws(tmp_path, monkeypatch):
    """A frequency item listed first with the series' label and another unit does not lend the
    series' panel its unit (#1106)."""
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _MixedEngine([0.0]), names=('x', 'x'),
                       data_types=('frequency', 'series'), units=('Hz', 'm'))
    axes = []
    monkeypatch.setattr(type(plotter), '_draw_density',
                        staticmethod(lambda ax, data, label, color: axes.append(ax)))
    plotter.plot_distribution_grid(plotter._posterior_predictive_values(np.zeros((1, 1)), 1))
    assert [ax.get_xlabel() for ax in axes] == ['Value (m)'] * 2


@pytest.mark.unit
def test_items_sharing_a_label_but_not_a_unit_get_a_panel_each(tmp_path, monkeypatch):
    """A series and a constant with one label in different units are two features, each drawn
    in its own unit, not one panel showing the first item's unit (#1110)."""
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _MixedEngine([0.0]), names=('x', 'x'),
                       data_types=('series', 'constant'), units=('m', 'mm'))
    values = plotter._posterior_predictive_values(np.zeros((1, 1)), 1)
    assert sorted(values) == ['x (m)', 'x (mm)']
    axes = []
    monkeypatch.setattr(type(plotter), '_draw_density',
                        staticmethod(lambda ax, data, label, color: axes.append(ax)))
    plotter.plot_distribution_grid(values)
    assert {(ax.get_title(), ax.get_xlabel()) for ax in axes} == {('x (m)', 'Value (m)'),
                                                                  ('x (mm)', 'Value (mm)')}


@pytest.mark.unit
def test_a_posterior_figure_shows_the_unit_of_the_item_it_draws(tmp_path, monkeypatch):
    """posterior_<label>.png, like the grid, takes its unit from the drawn item, not from a
    frequency item listed first with the same label (#1106)."""
    pytest.importorskip('seaborn')
    import matplotlib.axes
    plotter = _plotter(tmp_path, _MixedEngine([0.0]), names=('x', 'x'),
                       data_types=('frequency', 'series'), units=('Hz', 'm'))
    monkeypatch.setattr(type(plotter), 'plot_distribution_grid', lambda self, values: None)
    ylabels = []
    set_ylabel = matplotlib.axes.Axes.set_ylabel
    monkeypatch.setattr(matplotlib.axes.Axes, 'set_ylabel',
                        lambda ax, label, *a, **k: (ylabels.append(label),
                                                    set_ylabel(ax, label, *a, **k))[1])
    plotter.plot_boxplots_for_predictions(np.zeros((1, 1)), n_sims=1)
    assert [label for label in ylabels if label] == ['x (m)']


@pytest.mark.unit
def test_a_posterior_figure_shows_a_feature_s_unit_once(tmp_path, monkeypatch):
    """A feature already named ``label (unit)`` (#1110) is not given its unit again on the
    posterior figure's axis."""
    pytest.importorskip('seaborn')
    import matplotlib.axes
    plotter = _plotter(tmp_path, _MixedEngine([0.0]), names=('x', 'x'),
                       data_types=('series', 'constant'), units=('m', 'mm'))
    monkeypatch.setattr(type(plotter), 'plot_distribution_grid', lambda self, values: None)
    ylabels = []
    set_ylabel = matplotlib.axes.Axes.set_ylabel
    monkeypatch.setattr(matplotlib.axes.Axes, 'set_ylabel',
                        lambda ax, label, *a, **k: (ylabels.append(label),
                                                    set_ylabel(ax, label, *a, **k))[1])
    plotter.plot_boxplots_for_predictions(np.zeros((1, 1)), n_sims=1)
    assert sorted(label for label in ylabels if label) == ['x (m)', 'x (mm)']


@pytest.mark.unit
def test_a_latex_feature_name_still_produces_a_usable_filename(tmp_path):
    """names_for_plotting are LaTeX-ish (u_{A_{R}}); braces and slashes do not survive as a
    filename, which is the same defect #167 fixed for the sensitivity plots."""
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _StubEngine([1.0, 2.0]), names=('u_{A_{R}} - exp0',))

    written = plotter.plot_boxplots_for_predictions(np.zeros((3, 1)), n_sims=2)

    assert written, 'a figure should have been written'
    for path in written:
        stem = os.path.basename(path)
        for bad in '{}\\/ ,':
            assert bad not in stem, f'{bad!r} should not survive in {stem!r}'
        assert os.path.isfile(path)


@pytest.mark.unit
def test_the_kde_grid_is_written(tmp_path):
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _StubEngine([1.0]))
    rng = np.random.default_rng(0)
    values = {'x': {0: list(rng.normal(size=50)), 'exp_data': list(rng.normal(size=50))}}

    path = plotter.plot_distribution_grid(values)
    assert path and os.path.isfile(path)


@pytest.mark.unit
def test_a_feature_with_no_spread_falls_back_to_a_histogram(tmp_path):
    """gaussian_kde needs a non-singular covariance: identical samples raise, and a plot that
    raises loses every other panel in the figure too."""
    pytest.importorskip('seaborn')
    plotter = _plotter(tmp_path, _StubEngine([1.0]))
    values = {'x': {0: [2.0] * 30, 'exp_data': [2.0] * 30}}
    assert plotter.plot_distribution_grid(values) is not None


# ---------------------------------------------------------------------------
# prior pdf
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_uniform_prior_pdf_is_flat_inside_the_bounds_and_zero_outside(tmp_path):
    info = {'param_mins': [0.0], 'param_maxs': [2.0], 'param_prior_types': ['uniform']}
    plotter = _plotter(tmp_path, _StubEngine([1.0], param_id_info=info,
                                             best_param_vals=np.array([1.0])))

    x = np.linspace(-1.0, 3.0, 401)
    pdf = plotter.get_prior_pdf(0, x)

    inside = (x >= 0.0) & (x <= 2.0)
    assert np.allclose(pdf[inside], 0.5, atol=0.02), 'a uniform prior on [0, 2] has density 0.5'
    assert np.all(pdf[~inside] == 0.0)


@pytest.mark.unit
def test_normal_prior_pdf_peaks_at_its_mean_and_integrates_to_one(tmp_path):
    info = {'param_mins': [0.0], 'param_maxs': [6.0], 'param_prior_types': ['normal']}
    plotter = _plotter(tmp_path, _StubEngine([1.0], param_id_info=info,
                                             best_param_vals=np.array([3.0])))

    x = np.linspace(0.0, 6.0, 601)
    pdf = plotter.get_prior_pdf(0, x)

    assert x[int(np.argmax(pdf))] == pytest.approx(3.0, abs=0.05)
    # Imported from paramID rather than called as np.trapz: numpy 2.0 removed that name,
    # and a test that only runs on numpy 1.x is not testing the code CI runs.
    assert integrate_trapezoid(pdf, x) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.unit
def test_the_prior_pdf_comes_from_the_engines_own_prior(tmp_path):
    """Derived from get_lnprior_from_params rather than reimplemented, so params_for_id's
    prior_mean / prior_std / prior_origin / prior_scale and the unbounded flag are honoured --
    #367 restated the old hardcoded defaults here, which a user's hyper-parameters would have
    silently disagreed with."""
    info = {'param_mins': [0.0], 'param_maxs': [2.0], 'param_prior_types': ['uniform']}
    engine = _StubEngine([1.0], param_id_info=info, best_param_vals=np.array([1.0]))
    plotter = _plotter(tmp_path, engine)

    seen = []
    original = engine.get_lnprior_from_params
    engine.get_lnprior_from_params = lambda p: (seen.append(np.copy(p)), original(p))[1]

    plotter.get_prior_pdf(0, np.linspace(0.0, 2.0, 11))
    assert len(seen) == 11, 'the engine prior must be evaluated at every plotted point'


def _decay_engine(folder, items):
    """CVS0DParamID on the decay model of test_params_to_change_null, over 1 s, with these
    data items."""
    import json
    from test_params_to_change_null import _model
    obs = os.path.join(folder, 'obs.json')
    with open(obs, 'w') as f:
        json.dump({'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]],
                                     'params_to_change': {}}, 'data_items': items}, f)
    params = os.path.join(folder, 'params.json')
    with open(params, 'w') as f:
        json.dump({'version': 1, 'params': [{'targets': ['tank/k'], 'min': 0.1, 'max': 2.0,
                                             'name_for_plotting': 'k'}]}, f)
    return CVS0DParamID(_model(folder, 'cellml'), 'cellml', 'CMA-ES', False, 'decay',
                        params_for_id_path=params, param_id_obs_path=obs, dt=0.01,
                        solver_info={'solver': 'CVODE_myokit', 'MaximumStep': 0.01},
                        param_id_output_dir=os.path.join(folder, 'out'), resources_dir=folder)


def _item(name, op, data_type='constant', value=1.0, std=0.1, **extra):
    return {'data_item_name': name, 'data_type': data_type, 'operation': op,
            'operands': ['tank/x'], 'unit': 'dimensionless', 'weight': 1.0, 'value': value,
            'std': std, 'experiment_idx': 0, 'subexperiment_idx': 0,
            'plot_type': 'series' if data_type == 'series' else 'horizontal', **extra}


@pytest.mark.integration
def test_a_real_engine_gives_each_item_its_own_simulated_value(tmp_path):
    """The real get_obs_output_dict, with items in the order series, mean, max, min, series:
    each feature's simulated value is its own (#1086). dx/dt = u - 2 k x, x(0) = 2, u = 1,
    k = 0.5, so x = 1 + exp(-t) over 1 s: max 2, min 1 + exp(-1), mean about 1.632."""
    t = np.arange(0, 1.0001, 0.01)
    series = dict(value=list(1.5 + 0 * t), std=[0.5] * len(t), obs_dt=0.01)
    items = [_item('S1', None, 'series', **series), _item('mean', 'mean'), _item('max', 'max'),
             _item('min', 'min'), _item('S2', None, 'series', **series)]
    engine = _decay_engine(str(tmp_path), items)

    values = engine._posterior_predictive_values(np.array([[0.5]]), n_sims=1)
    # Both series are labelled tank/x, so both their maxima land under it.
    assert values['tank/x'][0] == pytest.approx([2.0, 2.0], rel=1e-6)
    assert values['tank/x (mean)'][0] == pytest.approx([np.mean(1 + np.exp(-t))], rel=1e-4)
    assert values['tank/x (max)'][0] == pytest.approx([2.0], rel=1e-6)
    assert values['tank/x (min)'][0] == pytest.approx([1 + np.exp(-1.0)], rel=1e-4)


@pytest.mark.integration
def test_a_frequency_item_is_left_out_of_the_predictive_plots_and_csv(tmp_path):
    """A frequency item's simulated amp is one value per frequency, which one box cannot show:
    the boxplots and posterior_predictions.csv leave it out, and the items around it are still
    drawn, with a number in every csv row (#1086)."""
    import pandas as pd
    pytest.importorskip('seaborn')
    freq = _item('F', None, 'frequency', value=[1.0, 0.1, 0.01], std=[0.1] * 3,
                 weight=[1.0] * 3, frequencies=[0.0, 1.0, 2.0], phase=[0.0] * 3)
    engine = _decay_engine(str(tmp_path), [_item('mean', 'mean'), freq, _item('max', 'max')])

    engine.plot_boxplots_for_predictions(np.array([[0.5], [0.6]]), n_sims=2)

    df = pd.read_csv(os.path.join(engine.output_dir, 'posterior_predictions.csv'))
    assert set(df['feature']) == {'tank/x (mean)', 'tank/x (max)'}
    assert pd.to_numeric(df['value'], errors='coerce').notna().all()
