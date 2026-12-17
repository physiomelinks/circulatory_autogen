"""The trace-plot rules CA's best_fit plots share with CUFLynx's trace view
(libcuflynx.param_id.trace_plot_rules), and the obs_data's subexperiment_labels."""
import numpy as np
import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.param_id import trace_plot_rules as rules
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser


def _protocol(**extra):
    # an enterocyte-like whole-cell experiment: rest, 1 s of lumen glucose, rest
    return {'pre_times': [0.0], 'sim_times': [[10.0, 1.0, 20.0]],
            'params_to_change': {'lumen/glucose': [[0.0, 15.0, 0.0]],
                                 'cell/k_held': [[2.0, 2.0, 2.0]]}, **extra}


def test_phases_name_the_inputs_that_change_and_rest_elsewhere():
    protocol = _protocol()
    labels = rules.phase_labels(protocol, 0, units={'lumen/glucose': 'mM'})
    assert labels == ['rest', 'glucose 15 mM', 'rest']
    assert rules.phase_windows([10.0, 1.0, 20.0]) == [(0.0, 10.0), (10.0, 11.0), (11.0, 31.0)]
    assert rules.phase_labels(protocol, 0, units={'lumen/glucose': 'dimensionless'})[1] == \
        'glucose 15'


def test_explicit_subexperiment_labels_win_and_equal_neighbours_merge():
    protocol = _protocol(subexperiment_labels=[['wash', 'wash', 'pulse']])
    labels = rules.phase_labels(protocol, 0)
    assert labels == ['wash', 'wash', 'pulse']
    assert rules.merged_phases(rules.phase_windows([10.0, 1.0, 20.0]), labels) == [
        (0.0, 11.0, 'wash'), (11.0, 31.0, 'pulse')]


def test_a_named_trace_input_labels_its_phase_by_name():
    protocol = {'sim_times': [[1.0, 1.0]], 'params_to_change': {'u/i': [['ramp', 'step']]}}
    assert rules.phase_labels(protocol, 0) == ['i: ramp', 'i: step']
    assert rules.controlled_summary('u/i', ['ramp', 'step', 'ramp'], [1, 1, 1]) == \
        'i: ramp → step'


@pytest.mark.parametrize('weight, std, fitted', [
    (1.0, 0.1, True), (0.0, 0.1, False), ([0.0, 0.0], [0.1, 0.1], False),
    ([0.0, 1.0], 0.1, True), (1.0, 1e15, False), (None, None, True), (1.0, [1e15, 0.1], True)])
def test_an_item_is_not_fitted_with_weight_0_or_a_placeholder_std(weight, std, fitted):
    assert rules.is_fitted(weight, std) is fitted


def test_legend_and_title_name_the_fitted_sources():
    assert rules.data_source('Smith 2020; fig 3') == 'Smith 2020'
    assert rules.data_source(None) is None
    assert rules.legend_label('J_glc', 'Smith 2020', True) == 'J_glc (Smith 2020, fitted)'
    assert rules.legend_label('J_glc', None, False) == 'J_glc (not fitted)'
    assert rules.trace_title('whole cell', ['A', None, 'B', 'A']) == 'whole cell against A; B'
    assert rules.trace_title('whole cell', []) == 'whole cell'


@pytest.mark.parametrize('value, text', [
    (15000, '1.5e4'), (0.038, '0.038'), (1230, '1230'), (0.0001234, '1.23e-4'), (0, '0'),
    (2.0, '2'), (9999.6, '1e4'), (-0.5, '-0.5')])
def test_numbers_have_3_significant_figures(value, text):
    assert rules.format_number(value) == text


def test_a_summary_lists_a_few_values_in_turn_else_counts_the_steps():
    durations = [1.0] * 5
    assert rules.controlled_summary('c/x', [2.0] * 5, durations, 'mM') == 'x 2 mM'
    assert rules.controlled_summary('c/x', [0, 0, 15, 15, 0], durations, 'mM') == \
        'x 0 → 15 → 0 mM at t = 2, 4'
    assert rules.controlled_summary('c/x', [0, 5, 10, 15, 20], durations, 'mM') == \
        'x 4 steps, 0–20 mM'
    # a pulse train takes two distinct values but changes four times
    assert rules.controlled_summary('u', [0, 1, 0, 1, 0], durations) == 'u 4 steps, 0–1'
    assert rules.controlled_summary('u', [0, 1], [1, 1], 'dimensionless') == \
        'u 0 → 1 at t = 1'


def _obs(labels):
    return {'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0, 2.0]],
                              'subexperiment_labels': labels},
            'data_items': [{'data_item_name': 'z', 'operands': ['mod/z'], 'unit': 'm',
                            'operation': 'max', 'data_type': 'constant', 'value': 1.0,
                            'std': 0.1, 'experiment_idx': 0, 'subexperiment_idx': 0}]}


def _processed(labels):
    # the shape is checked with experiment_labels', when a calibration processes its protocol
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(obs_data_dict=_obs(labels))
    return parser.process_protocol_and_weights(parsed['gt_df'], parsed['protocol_info'], 0.01)


def test_subexperiment_labels_are_kept_when_one_per_sub_experiment():
    assert _processed([['a', 'b']])['subexperiment_labels'] == [['a', 'b']]


@pytest.mark.parametrize('labels', [[['a']], [['a', 'b'], ['c', 'd']]])
def test_subexperiment_labels_of_the_wrong_shape_are_refused(labels):
    with pytest.raises(CAInputError, match='subexperiment_labels'):
        _processed(labels)


def test_a_gaussian_or_mse_items_interval_is_its_value_plus_minus_1_28_std():
    from scipy.stats import norm
    for cost in ('gaussian_MLE', 'MSE', None):
        low, high = rules.likelihood_interval({'value': 10.0, 'std': 2.0, 'cost_type': cost})
        np.testing.assert_allclose([low, high], norm(10.0, 2.0).ppf([0.1, 0.9]))
    assert rules.likelihood_interval({'value': 10.0, 'std': 2.0}, level=0.95)[1] == \
        pytest.approx(10.0 + 1.96 * 2.0, abs=1e-3)


def test_the_grid_interval_of_an_mle_cost_matches_its_closed_form():
    """Any @is_MLE cost's interval comes from its own likelihood, on a grid: the gaussian
    cost under another name gives the closed form; poisson_MLE, whose likelihood in the rate
    for k counts is a Gamma(k + 1), its quantiles."""
    from scipy.stats import gamma, norm
    from libcuflynx.funcs.cost_funcs_user import gaussian_MLE, get_cost_funcs_dict_for_mode
    low, high = rules.likelihood_interval({'value': 10.0, 'std': 2.0, 'cost_type': 'mine'},
                                          cost_funcs={'mine': gaussian_MLE})
    np.testing.assert_allclose([low, high], norm(10.0, 2.0).ppf([0.1, 0.9]), atol=2e-3)
    low, high = rules.likelihood_interval(
        {'value': None, 'std': None, 'cost_type': 'poisson_MLE', 'prob_dist_params': {'k': 5}},
        cost_funcs=get_cost_funcs_dict_for_mode('numpy'))
    np.testing.assert_allclose([low, high], gamma(6).ppf([0.1, 0.9]), atol=5e-3)


def test_an_ae_items_interval_is_a_laplace_and_a_cost_without_likelihood_has_none():
    from scipy.stats import laplace
    low, high = rules.likelihood_interval({'value': 10.0, 'std': 2.0, 'cost_type': 'AE'})
    np.testing.assert_allclose([low, high], laplace(10.0, 2.0).ppf([0.1, 0.9]))
    assert rules.likelihood_interval({'value': 1.0, 'std': 1.0, 'cost_type': 'barrier'},
                                     cost_funcs={'barrier': lambda output, desired_mean: 0.0}) \
        is None


def test_the_legend_says_weight_0_and_no_interval():
    assert rules.legend_label('u', 'Smith 2020', False, weight=0.0) == 'u (Smith 2020, weight=0)'
    assert rules.legend_label('u', None, False, weight=[0.0, 0.0]) == 'u (weight=0)'
    assert rules.legend_label('u', None, False, weight=1.0) == 'u (not fitted)'
    assert rules.legend_label('u', None, True, interval=False) == 'u (fitted, no interval)'
