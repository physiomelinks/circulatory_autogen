"""obs_data ``derived_series``: values computed once per sub-experiment and read like outputs.

A throwaway external_python model gives a "cable" of 12 cells, V_i(t) = i + a*t, and a far-end
output. The operations come from an ``operation_funcs_external_path``-style file, as a user's
would.
"""
import copy
import json
import os
import textwrap

import numpy as np
import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.param_id.operation_funcs import get_operation_funcs_dict_for_mode
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.protocol_runners.derived_series import DerivedSeries
from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from libcuflynx.solver_wrappers.external_simulation_helper import SimulationHelper

pytestmark = pytest.mark.unit

_MODEL = '''
    import numpy as np

    class Cable:
        parameters = {"cab/a": 2.0, "cab/w": 3.0}
        output_names = ["cab/V__cable_%d" % i for i in range(12)] + ["cab/far"]

        def init_solver(self, config):
            self.vals = dict(self.parameters)
            self.update_times(config['dt'], config['start_time'], config['sim_time'],
                              config['pre_time'])

        def update_times(self, dt, start_time, sim_time, pre_time):
            self.t = start_time + np.arange(int(round(sim_time / dt)) + 1) * dt

        def set_param_vals(self, param_dict):
            self.vals.update(param_dict)

        def run(self):
            return True

        def get_results(self):
            out = {"cab/V__cable_%d" % i: i + self.vals["cab/a"] * self.t for i in range(12)}
            out["cab/far"] = self.vals["cab/a"] * self.t
            return out

    SIM_HELPER = Cable
'''

_FUNCS = '''
    import numpy as np

    CALLS = []

    def first_column(V):
        CALLS.append("first_column")
        return V[:, 0]

    def slope(x, t):
        return float(np.polyfit(t, x, 1)[0])

    def scaled(x, w):
        return w * x

    def above(x, limit):
        return float(np.max(x) > limit)
'''


@pytest.fixture
def setup(tmp_path):
    (tmp_path / 'model.py').write_text(textwrap.dedent(_MODEL))
    (tmp_path / 'funcs.py').write_text(textwrap.dedent(_FUNCS))
    sim = SimulationHelper(str(tmp_path / 'model.py'), 0.1, 1.0,
                           {'solver': 'external', 'method': 'external'})
    funcs = get_operation_funcs_dict_for_mode('numpy', str(tmp_path / 'funcs.py'))
    calls = funcs['first_column'].__globals__['CALLS']
    return sim, funcs, calls


def _protocol(derived, params_to_change=None, n_exp=1):
    return {'pre_times': [0.0] * n_exp, 'sim_times': [[1.0]] * n_exp,
            'params_to_change': params_to_change or {}, 'derived_series': derived}


_DERIVED = [
    {'name': 'v0', 'operation': 'first_column', 'operands': ['cab/V__cable_*']},
    {'name': 'speed', 'operation': 'slope', 'operands': ['cab/far', 'time']},
    {'name': 'weighted', 'operation': 'scaled', 'operands': ['cab/far'],
     'operation_kwargs': {'w': 'cab/w'}},
    {'name': 'by_speed', 'operation': 'scaled', 'operands': ['cab/far'],
     'operation_kwargs': {'w': 'speed'}},
]


def test_a_pattern_stacks_by_number_and_entries_chain(setup):
    sim, funcs, _ = setup
    ex = ProtocolExecutor(sim, funcs)
    ok, by_sub, _, _ = ex.run_protocol(_protocol(copy.deepcopy(_DERIVED)),
                                       result_variables=[['v0'], ['speed', 'cab/far'],
                                                         ['by_speed']])
    assert ok
    (v0,), (speed, far), (by_speed,) = by_sub[(0, 0)]
    # Rows ordered 0, 1, ..., 11 (as text, 10 and 11 would come before 2): the first column is
    # each cell's value at t=0, its index.
    np.testing.assert_allclose(v0, np.arange(12))
    assert speed == pytest.approx(2.0)                 # a scalar, used by a later entry
    np.testing.assert_allclose(by_speed, 2.0 * far)


def test_a_pattern_matches_model_variables_not_time(setup):
    sim, funcs, _ = setup
    derived = DerivedSeries([{'name': 'all', 'operation': 'first_column', 'operands': ['*']}],
                            sim, funcs)
    assert 'time' not in derived.model_names and 'cab/far' in derived.model_names


def test_a_kwarg_naming_a_parameter_reads_its_value_in_each_experiment(setup):
    sim, funcs, _ = setup
    ex = ProtocolExecutor(sim, funcs)
    protocol = _protocol(copy.deepcopy(_DERIVED), {'cab/w': [[5.0], [7.0]]}, n_exp=2)
    ok, by_sub, _, _ = ex.run_protocol(protocol, id_param_names=['cab/a'], id_param_vals=[4.0],
                                       result_variables=[['weighted', 'cab/far']])
    assert ok
    for exp_idx, w in enumerate((5.0, 7.0)):
        weighted, far = by_sub[(exp_idx, 0)][0]
        np.testing.assert_allclose(weighted, w * far)
        assert far[-1] == pytest.approx(4.0)            # the calibrated a reached the model
    # Without params_to_change, the parameter's own value.
    ok, by_sub, _, _ = ex.run_protocol(_protocol(copy.deepcopy(_DERIVED)),
                                       result_variables=[['weighted', 'cab/far']])
    weighted, far = by_sub[(0, 0)][0]
    np.testing.assert_allclose(weighted, 3.0 * far)


def test_computed_once_per_sub_experiment_and_saved_with_the_outputs(setup):
    sim, funcs, calls = setup
    ex = ProtocolExecutor(sim, funcs)
    protocol = _protocol(copy.deepcopy(_DERIVED))
    protocol['sim_times'] = [[1.0, 0.5]]
    calls.clear()
    ok, by_sub, extra, _ = ex.run_protocol(protocol, result_variables=[['v0'], ['v0']],
                                           extra_result_variables=[['v0']])
    assert ok and calls == ['first_column', 'first_column']   # two sub-experiments
    np.testing.assert_allclose(extra[(0, 1)][0][0], by_sub[(0, 1)][1][0])
    merged = ex.run_experiment_all_outputs(protocol, 0)
    assert merged['speed'] == pytest.approx(2.0)
    assert len(merged['weighted']) == len(merged['environment.time'])


def test_a_true_reject_entry_fails_the_run(setup):
    sim, funcs, _ = setup
    ex = ProtocolExecutor(sim, funcs)
    derived = copy.deepcopy(_DERIVED) + [
        {'name': 'too_high', 'operation': 'above', 'operands': ['cab/far'],
         'operation_kwargs': {'limit': 3.0}, 'reject_if_true': True}]
    protocol = _protocol(derived, {'cab/a': [[1.0], [5.0]]}, n_exp=2)
    ok, _, _, _ = ex.run_protocol(protocol, result_variables=[['cab/far']])
    assert not ok
    ok, by_sub, _, _ = ex.run_protocol(protocol, result_variables=[['cab/far']],
                                       continue_on_failure=True)
    assert by_sub[(0, 0)] is not None and by_sub[(1, 0)] is None
    # Below the limit in both experiments: accepted.
    protocol['params_to_change'] = {'cab/a': [[1.0], [2.0]]}
    ok, _, _, _ = ex.run_protocol(protocol, result_variables=[['cab/far']])
    assert ok


def test_without_derived_series_results_are_untouched(setup):
    sim, funcs, calls = setup
    ex = ProtocolExecutor(sim, funcs)
    calls.clear()
    ok, by_sub, _, _ = ex.run_protocol(_protocol([]), result_variables=[['cab/far']])
    assert ok and calls == [] and by_sub[(0, 0)][0][0][-1] == pytest.approx(2.0)


def test_unknown_operation_unmatched_pattern_and_variable_names_are_refused(setup):
    sim, funcs, _ = setup
    for entry, match in [({'name': 'x', 'operation': 'nope', 'operands': ['cab/far']}, 'nope'),
                         ({'name': 'x', 'operation': 'first_column', 'operands': ['cab/U_*']},
                          'no model variable'),
                         *[({'name': name, 'operation': 'slope', 'operands': ['cab/far', 'time']},
                            'is a model variable') for name in ('cab/far', 'cab.w', 'time')]]:
        with pytest.raises(CAInputError, match=match):
            ProtocolExecutor(sim, funcs).run_protocol(_protocol([entry]),
                                                      result_variables=[['cab/far']])


def _obs(derived):
    return {'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]]},
            'derived_series': derived,
            'data_items': [{'data_item_name': 'far_mean', 'operands': ['weighted'],
                            'operation': 'mean', 'unit': 'dimensionless', 'data_type': 'constant',
                            'value': 1.0, 'std': 0.1, 'experiment_idx': 0,
                            'subexperiment_idx': 0}]}


def test_the_parser_hands_the_entries_to_the_protocol():
    parsed = ObsAndParamDataParser().parse_obs_data_json(
        obs_data_dict=_obs(copy.deepcopy(_DERIVED)))
    assert [e['name'] for e in parsed['protocol_info']['derived_series']] == [
        'v0', 'speed', 'weighted', 'by_speed']
    parsed = ObsAndParamDataParser().parse_obs_data_json(obs_data_dict={
        'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]]}, 'data_items': []})
    assert 'derived_series' not in parsed['protocol_info']


@pytest.mark.parametrize('change, match', [
    (lambda d: d.reverse(), 'not an earlier derived series'),
    (lambda d: d.append({'name': 'far_mean', 'operation': 'mean', 'operands': ['cab/far']}),
     'already used'),
    (lambda d: d.append({'name': 'x', 'operation': 'mean', 'operands': []}), 'derived_series'),
    (lambda d: d.append({'name': 'x', 'operation': 'mean', 'operands': ['a'], 'typo': 1}),
     'derived_series'),
])
def test_the_parser_refuses_bad_entries(change, match):
    derived = copy.deepcopy(_DERIVED)
    change(derived)
    with pytest.raises(ValueError, match=match):
        ObsAndParamDataParser().parse_obs_data_json(obs_data_dict=_obs(derived))


# ---------------------------------------------------------------------------
# Through a calibration's cost (CellML model, Myokit)
# ---------------------------------------------------------------------------
_INPUTS = os.path.join(os.path.dirname(__file__), 'test_inputs')


def _lv_param_id(output_dir, derived, extra_items=()):
    from libcuflynx.param_id.paramID import CVS0DParamID
    with open(os.path.join(_INPUTS, 'Lotka_Volterra_forced_cross_exp_obs_data.json')) as f:
        obs = json.load(f)
    obs['derived_series'] = derived
    obs['data_items'] += list(extra_items)
    obs_path = os.path.join(str(output_dir), 'obs_data.json')
    with open(obs_path, 'w') as f:
        json.dump(obs, f)
    pid = CVS0DParamID(
        os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'), 'cellml', 'genetic_algorithm',
        False, 'Lotka_Volterra_forced',
        params_for_id_path=os.path.join(_INPUTS, 'Lotka_Volterra_forced_params_for_id.json'),
        param_id_obs_path=obs_path, sim_time=5.0, pre_time=0.0,
        solver_info={'solver': 'CVODE_myokit', 'MaximumStep': 0.05,
                     'MaximumNumberOfSteps': 50000},
        dt=0.01, optimiser_options=None, do_ad=False, DEBUG=False,
        param_id_output_dir=str(output_dir), resources_dir=_INPUTS).param_id
    mid = 0.5 * (np.asarray(pid.param_id_info['param_mins'], dtype=float)
                 + np.asarray(pid.param_id_info['param_maxs'], dtype=float))
    return pid, mid


@pytest.mark.integration
@pytest.mark.solver
def test_a_data_item_reads_a_derived_series_in_the_cost(temp_output_dir):
    derived = [{'name': 'prey_peak', 'operation': 'max',
                'operands': ['Lotka_Volterra_module/x']}]
    item = {'data_item_name': 'peak prey from derived', 'data_type': 'constant',
            'operation': 'max', 'operands': ['prey_peak'], 'unit': 'dimensionless',
            'weight': 1.0, 'value': 21.6, 'std': 0.5, 'experiment_idx': 1,
            'subexperiment_idx': 0, 'plot_type': 'horizontal'}
    pid, mid = _lv_param_id(temp_output_dir, derived, [item])
    cost, _, _ = pid.get_cost_obs_and_pred_from_params(mid)
    assert np.isfinite(cost)
    assert float(pid.temp_results['peak prey from derived']) == pytest.approx(
        float(pid.temp_results['peak prey, forced']))


@pytest.mark.integration
@pytest.mark.solver
def test_a_rejected_run_has_an_infinite_cost(temp_output_dir):
    derived = [{'name': 'prey_alive', 'operation': 'max',
                'operands': ['Lotka_Volterra_module/x'], 'reject_if_true': True}]
    pid, mid = _lv_param_id(temp_output_dir, derived)
    assert pid.get_cost_from_params(mid) == np.inf
