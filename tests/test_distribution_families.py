"""Distributions over a population of cells: estimating them, and the cost that scores a model."""
import numpy as np
import pytest
from scipy import stats

from libcuflynx.errors import CAInputError
from libcuflynx.funcs import distribution_families as df
from libcuflynx.funcs.cost_funcs_user import cost_func_metadata, distribution_MLE, gaussian_MLE
from libcuflynx.param_id.trace_plot_rules import likelihood_interval

pytestmark = pytest.mark.unit

#: spikes in a 50 pA step of the 19 OX1-19 cells (sympathetic_neuron, SN_full/population)
OX1_50PA = [0] * 6 + [1] * 11 + [3, 8]
MIXTURE = {'family': 'poisson_mixture', 'w': 0.7, 'mean1': 0.5, 'mean2': 6.0}
HISTOGRAM = {'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 0.4,
             'bins': [[0.0, 1.0, 0.4], [1.0, 2.0, 0.2]]}


def test_count_families_match_scipy():
    y = np.arange(12)
    assert df.log_probability({'family': 'poisson', 'mean': 2.5}, y) == pytest.approx(
        stats.poisson.logpmf(y, 2.5))
    assert df.log_probability({'family': 'negative_binomial', 'mean': 2.5, 'shape': 0.8}, y) == \
        pytest.approx(stats.nbinom.logpmf(y, 0.8, 0.8 / 3.3))
    assert np.exp(df.log_probability(MIXTURE, y)) == pytest.approx(
        0.7 * stats.poisson.pmf(y, 0.5) + 0.3 * stats.poisson.pmf(y, 6.0))


def test_rate_histogram_probabilities():
    y = np.arange(12)
    p = np.exp(df.log_probability({**HISTOGRAM, 'floor': 1e-12}, y[:11]))
    # 0 spikes: the silent cells and rates below 0.1 Hz; 1 spike in 5 s: rates of 0.1 to 0.3 Hz
    assert p[:2] == pytest.approx([0.4 + 0.4 * 0.1, 0.4 * 0.2])
    assert p.sum() == pytest.approx(1.0)
    assert np.isfinite(df.log_probability(HISTOGRAM, 40))
    ends = df.log_probability(HISTOGRAM, [2, 3])
    assert df.log_probability(HISTOGRAM, 2.25) == pytest.approx(0.75 * ends[0] + 0.25 * ends[1])


@pytest.mark.parametrize('family, nll', [('poisson', 31.17), ('negative_binomial', 28.14),
                                         ('poisson_mixture', 25.14)])
def test_estimates_reach_the_maximum_likelihood(family, nll):
    # nll from the study's own Nelder-Mead fits of the same counts
    d = df.estimate(family, OX1_50PA)
    assert -df.log_probability(d, OX1_50PA).sum() == pytest.approx(nll, abs=0.02)


def test_leave_one_out_is_each_cell_under_the_others():
    x = [0, 1, 1, 4]
    by_hand = [float(df.log_probability(df.estimate('negative_binomial', x[:i] + x[i + 1:]), x[i]))
               for i in range(4)]
    assert df.leave_one_out('negative_binomial', x) == pytest.approx(np.mean(by_hand))
    assert df.leave_one_out('poisson', [1, 2]) is None


def test_silent_cells_do_not_rule_out_a_spike():
    for family in df.COUNT_FAMILIES:
        assert np.isfinite(df.log_probability(df.estimate(family, [0, 0, 0]), 1))


def test_default_count_family_by_number_of_cells():
    assert df.default_count_family(3) == df.default_count_family(9) == 'negative_binomial'
    assert df.default_count_family(10) == 'poisson_mixture'


def test_gaussian_sd_combines_spreads_and_has_a_floor():
    d = df.estimate('gaussian', [10.0, 14.0], within_sd=1.0)
    assert (d['mean'], d['sd']) == (12.0, pytest.approx(3.0))      # hypot(sqrt(8), 1)
    assert df.estimate('gaussian', [10.0], min_sd=5.0)['sd'] == 5.0
    with pytest.raises(ValueError, match='min_sd'):
        df.estimate('gaussian', [10.0])


def test_estimate_rate_histogram_counts_cells():
    d = df.estimate_rate_histogram([3, 0], 1, [0, 1, 2], 5.0, pseudocount=0.5)
    assert d['p_silent'] == pytest.approx(1.5 / 5.5)
    assert [b[2] for b in d['bins']] == pytest.approx([3.5 / 5.5, 0.5 / 5.5])
    with pytest.raises(ValueError, match='edges'):
        df.estimate_rate_histogram([3, 0], 1, [0, 1], 5.0)


def test_estimates_need_whole_counts():
    for bad in ([], [1.5, 2], [-1, 2], [np.nan]):
        with pytest.raises(ValueError):
            df.estimate('poisson', bad)


def test_cost_is_the_negative_log_probability():
    assert cost_func_metadata()['distribution_MLE']['is_MLE']
    assert distribution_MLE(np.array([2.0]), MIXTURE, 3.0) == pytest.approx(
        -3.0 * float(df.log_probability(MIXTURE, 2.0)))
    gaussian = {'family': 'gaussian', 'mean': -45.0, 'sd': 5.0}
    assert distribution_MLE(-40.0, gaussian, 2.0) == pytest.approx(gaussian_MLE(-40.0, -45.0, 5.0, 2.0))
    # an emulator's slightly negative count is no spikes
    assert distribution_MLE(-0.1, MIXTURE, 1.0) == distribution_MLE(0.0, MIXTURE, 1.0)


def test_cost_of_a_feature_the_model_does_not_have():
    gaussian = {'family': 'gaussian', 'mean': 30.0, 'sd': 5.0}
    assert distribution_MLE(100.0, gaussian, 1.0, absent_at=50.0) == 0.0
    assert distribution_MLE(40.0, gaussian, 1.0, absent_at=50.0) == pytest.approx(2.0)


@pytest.mark.parametrize('params, message', [
    ({'k': 3}, 'family'), ({'family': 'normal'}, 'unknown distribution family'),
    ({'family': 'gaussian', 'mean': 1.0}, 'missing: sd'),
    ({'family': 'poisson', 'mean': 1.0, 'k': 2}, 'unknown: k'),
    ({**MIXTURE, 'w': 1.0}, 'between 0 and 1'), ({**HISTOGRAM, 'floor': 0.0}, 'floor must be > 0'),
    ({'family': 'poisson', 'mean': 0.0}, 'must be > 0')])
def test_cost_refuses_a_bad_distribution(params, message):
    with pytest.raises(CAInputError, match=message):
        distribution_MLE(1.0, params, 1.0)


def test_plots_mark_a_distributions_means():
    from libcuflynx.param_id.plot_outputs import distribution_reference_lines
    assert [value for value, _ in distribution_reference_lines(MIXTURE)] == [0.5, 6.0]
    assert distribution_reference_lines(HISTOGRAM) == []


@pytest.mark.parametrize('params, message', [
    ({'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 1.2, 'bins': [[0, 1, 0.2]]}, 'add up to 1'),
    ({'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 1.2, 'bins': [[0, 1, -0.2]]}, 'add up to 1'),
    ({'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 0.8, 'bins': [[1, 1, 0.2]]}, 'higher'),
    ({'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 0.8, 'bins': [[0, 0.2]]}, 'bins is a list'),
    ({'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 0.8, 'bins': None}, 'bins is a list'),
    ({'family': 'gaussian', 'mean': float('nan'), 'sd': 1.0}, 'mean must be a finite number'),
    ({'family': 'gaussian', 'mean': 1.0, 'sd': None}, 'sd must be a finite number'),
    ({'family': 'negative_binomial', 'mean': 1.0, 'shape': '2'}, 'shape must be a finite number')])
def test_cost_refuses_parameters_that_are_not_a_distribution(params, message):
    with pytest.raises(CAInputError, match=message):
        distribution_MLE(1.0, params, 1.0)


def test_central_interval_is_the_distributions_quantiles():
    assert df.central_interval({'family': 'poisson', 'mean': 2.0}, 0.8) == (0.0, 4.0)
    assert df.central_interval({'family': 'gaussian', 'mean': 30.0, 'sd': 5.0}, 0.8) == \
        pytest.approx(stats.norm(30, 5).interval(0.8))
    # a wide one, past the first counts summed
    assert df.central_interval({'family': 'negative_binomial', 'mean': 200.0, 'shape': 0.5}, 0.8) \
        == stats.nbinom(0.5, 0.5 / 200.5).interval(0.8)
    # 5 % silent, then 0-2 Hz and 2-10 Hz over 5 s
    histogram = {'family': 'rate_histogram', 'window_s': 5.0, 'p_silent': 0.05,
                 'bins': [[0.0, 2.0, 0.9], [2.0, 10.0, 0.05]]}
    assert df.central_interval(histogram, 0.8) == (1.0, 9.0)


@pytest.mark.parametrize('params, cost_kwargs, interval', [
    ({'family': 'poisson', 'mean': 2.0}, None, (0.0, 4.0)),
    ({'family': 'gaussian', 'mean': 30.0, 'sd': 5.0}, {'absent_at': 50.0}, (23.592, 36.408))])
def test_a_plots_interval_is_the_distributions(params, cost_kwargs, interval):
    item = {'cost_type': 'distribution_MLE', 'prob_dist_params': params, 'value': 2.0,
            'cost_kwargs': cost_kwargs}
    assert likelihood_interval(item) == pytest.approx(interval, abs=1e-3)
    assert likelihood_interval({**item, 'prob_dist_params': None}) is None
