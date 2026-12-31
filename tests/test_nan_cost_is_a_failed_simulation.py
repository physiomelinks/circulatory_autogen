"""A data_item whose operation gives NaN counts as a failed simulation in every method (#1208).

The cost is ``ParamID.cost_calc``'s own, on one constant (and, where stated, one series) that the
"model" returns as NaN below ``NAN_BELOW``; the methods are the real ones, except skopt, which is
a stub of its ask and tell.
"""
import types
import warnings

import numpy as np
import pytest

from libcuflynx.param_id import optimisers
from libcuflynx.param_id.paramID import ParamID
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser, scriptFunctionParser

pytestmark = pytest.mark.unit

NAN_BELOW = 0.3
TRUE = 0.6
INFO = {'param_names': [['a/k']], 'param_mins': [0.0], 'param_maxs': [1.0]}


def _item(name, data_type, value, cost_type):
    item = {'data_item_name': f'a/{name}', 'data_type': data_type, 'unit': 'mV',
            'operands': [f'a/{name}'], 'value': value, 'std': 0.1, 'weight': 1.0,
            'cost_type': cost_type, 'trace_name_for_plotting': name}
    if data_type == 'series':
        item['obs_dt'] = 0.01
    return item


class _Study(ParamID):
    """``ParamID``'s cost and posterior on the feature ``k`` itself, NaN below ``NAN_BELOW``."""

    def __init__(self, tmp_path, cost_type='gaussian_MLE', start=0.8):
        parser = ObsAndParamDataParser()
        parsed = parser.parse_obs_data_json(obs_data_dict={
            'data_items': [_item('c', 'constant', TRUE, cost_type),
                           _item('s', 'series', [TRUE, TRUE], cost_type)],
            'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]]}})
        self.obs_info = parser.process_obs_info(gt_df=parsed['gt_df'], output_dir=str(tmp_path),
                                                dt=0.01)
        self.protocol_info = parser.process_protocol_and_weights(
            gt_df=parsed['gt_df'], protocol_info=parsed['protocol_info'], dt=0.01)
        self.cost_type = self.obs_info['cost_type']
        self._num_weighted_obs_by_exp_sub = None
        self.cost_funcs_dict = scriptFunctionParser().get_cost_funcs_dict('numpy')
        self.dt = 0.01
        self._lnlikelihood_denorm_factor = 1.0
        self.param_init = np.array([start])

    def item_costs(self, const, series=(TRUE, TRUE)):
        return self.cost_calc({'const': np.array([const]), 'series': [np.array(series)],
                               'amp': None, 'phase': None})

    def get_cost_from_params(self, param_vals, reset=True):
        (k,) = np.ravel(param_vals)
        return self.item_costs(np.nan if k < NAN_BELOW else k)

    def get_lnprior_from_params(self, param_vals):
        (k,) = np.ravel(param_vals)
        return 0.0 if 0.0 <= k <= 1.0 else -np.inf


@pytest.mark.parametrize('cost_type', ['MSE', 'gaussian_MLE'])
@pytest.mark.parametrize('nan_item', ['c', 's'])
def test_a_nan_item_costs_inf_and_is_named_once(tmp_path, cost_type, nan_item):
    study = _Study(tmp_path, cost_type)
    args = (np.nan,) if nan_item == 'c' else (TRUE, (np.nan, TRUE))
    with pytest.warns(UserWarning, match=f"data_item 'a/{nan_item}'.*is NaN"):
        assert study.item_costs(*args) == np.inf
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert study.item_costs(*args) == np.inf


def test_a_finite_cost_is_the_sum_of_its_items(tmp_path):
    study = _Study(tmp_path, 'MSE')
    cost_func = study.cost_funcs_dict['MSE']
    weights = study._cost_weight_vectors(0, 0)
    expected = (cost_func(0.8, TRUE, 0.1, weights[0][0])
                + cost_func(np.array([0.7, 0.5]), np.array([TRUE, TRUE]), np.array([0.1, 0.1]),
                            weights[1][1]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert study.item_costs(0.8, (0.7, 0.5)) == expected


@pytest.mark.filterwarnings('ignore:The cost of data_item')
@pytest.mark.parametrize('start', [0.8, 0.28], ids=['start gives a cost', 'start gives NaN'])
def test_cma_es_finds_the_minimum_past_a_nan_region(tmp_path, start):
    pytest.importorskip('nevergrad', reason='CMA-ES needs nevergrad')
    study = _Study(tmp_path, start=start)
    optimiser = optimisers.CMAESOptimiser(study, INFO, None, 1, None, optimiser_options={
        'num_calls_to_function': 80, 'max_patience': 80, 'cost_convergence': -np.inf, 'seed': 0})
    optimiser.run()
    assert np.isfinite(optimiser.best_cost)
    assert optimiser.best_param_vals[0] == pytest.approx(TRUE, abs=0.02)


@pytest.mark.filterwarnings('ignore:The cost of data_item')
def test_mcmc_rejects_a_nan_sample_and_goes_on(tmp_path):
    emcee = pytest.importorskip('emcee')
    study = _Study(tmp_path)
    evaluated = []

    def lnprob(param_vals):
        evaluated.append(float(param_vals[0]))
        return study.get_lnlikelihood_lnprior_from_params(param_vals)

    sampler = emcee.EnsembleSampler(8, 1, lnprob)
    sampler._random.seed(1)
    # every walker starts just above the NaN region, so some proposals land in it
    sampler.run_mcmc(np.linspace(0.31, 0.45, 8)[:, None], 100)
    assert min(evaluated) < NAN_BELOW
    assert sampler.get_chain().min() >= NAN_BELOW
    assert np.all(np.isfinite(sampler.get_log_prob()))


@pytest.mark.filterwarnings('ignore:The cost of data_item')
def test_bayesian_tells_skopt_a_finite_cost(tmp_path, monkeypatch):
    told = []

    class _Skopt:
        def __init__(self, dimensions, **kwargs):
            self.rng = np.random.default_rng(0)

        def ask(self, n_points=None):
            points = self.rng.random((n_points or 1, 1)).tolist()
            return points[0] if n_points is None else points

        def tell(self, points, costs):
            told.extend(np.ravel(costs))

    monkeypatch.setattr(optimisers, 'Optimizer', _Skopt, raising=False)
    monkeypatch.setattr(optimisers, 'SKOPT_AVAILABLE', True)
    optimiser = optimisers.BayesianOptimiser(
        _Study(tmp_path), INFO, types.SimpleNamespace(), 1, None, {'num_calls_to_function': 20})
    optimiser.run()
    if optimiser.rank == 0:
        assert np.all(np.isfinite(told))
        assert optimisers.Optimiser.FAILED_SIM_COST in told
        assert optimiser.best_param_vals[0] >= NAN_BELOW
