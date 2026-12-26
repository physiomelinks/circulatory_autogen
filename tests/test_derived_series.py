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


@pytest.mark.parametrize('calibrated, expected', [(False, 3.0), (True, 6.0)])
def test_a_null_params_to_change_kwarg_reads_the_model_or_calibrated_value(setup, calibrated,
                                                                          expected):
    # null is the model's value (cab/w = 3), or the calibrated one when cab/w is calibrated
    sim, funcs, _ = setup
    protocol = _protocol(copy.deepcopy(_DERIVED), {'cab/w': [[5.0], [None]]}, n_exp=2)
    ids = {'id_param_names': ['cab/w'], 'id_param_vals': [6.0]} if calibrated else {}
    ok, by_sub, _, _ = ProtocolExecutor(sim, funcs).run_protocol(
        protocol, result_variables=[['weighted', 'cab/far']], **ids)
    assert ok
    for exp_idx, w in enumerate((5.0, expected)):
        weighted, far = by_sub[(exp_idx, 0)][0]
        np.testing.assert_allclose(weighted, w * far)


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
    (lambda d: d.insert(0, {'name': 'x', 'operation': 'weighted_sum', 'operands': ['cab/far'],
                            'operation_kwargs': {'weights': [1.0, 'speed']}}),
     'not an earlier derived series'),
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


def _lv_param_id(output_dir, derived, extra_items=(), do_ad=False, keep_items=None):
    from libcuflynx.param_id.paramID import CVS0DParamID
    with open(os.path.join(_INPUTS, 'Lotka_Volterra_forced_cross_exp_obs_data.json')) as f:
        obs = json.load(f)
    obs['derived_series'] = derived
    if keep_items is not None:
        obs['data_items'] = [i for i in obs['data_items'] if i['data_item_name'] in keep_items]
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
        dt=0.01, optimiser_options=None, do_ad=do_ad, DEBUG=False,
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


@pytest.mark.integration
@pytest.mark.solver
def test_a_calibration_does_not_choose_a_run_with_no_spike(temp_output_dir):
    """The trace is all NaN for gamma > 5, as a derived action potential is when no spike
    arrives. The data puts the peak at the window's start, which is where the first NaN is."""
    derived = [{'name': 'arrives', 'operation': 'expression', 'operands': [],
                'operation_kwargs': {'expr': '(5 - g) ** 0.5', 'g': _LV + 'gamma'}},
               {'name': 'spike', 'operation': 'weighted_sum', 'operands': [_LV + 'x'],
                'operation_kwargs': {'weights': ['arrives']}}]
    item = {'data_item_name': 'peak time', 'data_type': 'constant',
            'operation': 't_at_max_between', 'operands': ['time', 'spike'],
            'operation_kwargs': {'t_start': 0.1}, 'unit': 'second', 'weight': 1.0,
            'value': 0.1, 'std': 0.01, 'experiment_idx': 0, 'subexperiment_idx': 0,
            'plot_type': 'horizontal'}
    pid, mid = _lv_param_id(temp_output_dir, derived, [item], keep_items=[])
    pid.optimiser_options = {'num_calls_to_function': 744, 'cost_convergence': 0.001,
                             'max_patience': 10}
    assert not np.isfinite(pid.get_cost_from_params(np.array([3.0, 0.2, 0.2, 6.0])))
    assert np.isfinite(pid.get_cost_from_params(np.array([3.0, 0.2, 0.2, 4.0])))
    pid.run()
    assert np.isfinite(pid.best_cost) and pid.best_param_vals[3] <= 5.0


# ---------------------------------------------------------------------------
# Names across solvers (Lotka-Volterra): every spelling of a model name means the same thing
# ---------------------------------------------------------------------------
_LV = 'Lotka_Volterra_module/'
_GAMMA_SPELLINGS = (_LV + 'gamma', 'Lotka_Volterra_module.gamma', 'Lotka_Volterra/gamma')
_SOLVERS = ['CVODE_myokit', 'BE_batched_c', 'casadi_integrator', 'solve_ivp',
            pytest.param('CVODE_libopencor', marks=pytest.mark.need_libopencor)]


@pytest.fixture(scope='module')
def lv_helper(request, tmp_path_factory):
    """A function giving a fresh Lotka-Volterra helper for the solver named."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    cellml = os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml')
    info = {'MaximumStep': 0.05, 'MaximumNumberOfSteps': 50000}
    generated = {}

    def make(solver):
        if solver in ('casadi_integrator', 'solve_ivp'):
            from libcuflynx.generators.PythonGenerator import PythonGenerator
            model_type = 'casadi_python' if solver == 'casadi_integrator' else 'python'
            if model_type not in generated:
                generated[model_type] = PythonGenerator(
                    cellml, output_dir=str(tmp_path_factory.mktemp(model_type)),
                    module_name='lv_' + model_type,
                    casadi_compat=model_type == 'casadi_python').generate()
            return get_simulation_helper(
                generated[model_type], solver, model_type, 0.01, 1.0,
                {'solver': solver, 'method': 'cvodes' if solver == 'casadi_integrator'
                 else 'RK45', **(info if solver == 'casadi_integrator' else {})})
        return get_simulation_helper(cellml, solver, 'cellml', 0.01, 1.0,
                                     {**info, 'solver': solver})
    return make


def _lv_funcs(seen):
    def record(x, w=None):
        seen.append(w)
        return np.asarray(x, dtype=float)

    def rows(V):
        seen.append(np.shape(V))
        return V[0]
    return {**get_operation_funcs_dict_for_mode('numpy'), 'record': record, 'rows': rows}


def _lv_run(sim, entries, seen, **kwargs):
    seen.clear()
    protocol = {'pre_times': [0.0], 'sim_times': [[1.0]],
                'params_to_change': kwargs.pop('params_to_change', {}), 'derived_series': entries}
    ok, _, _, _ = ProtocolExecutor(sim, _lv_funcs(seen)).run_protocol(
        protocol, result_variables=[[_LV + 'x']], **kwargs)
    assert ok
    return seen


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('solver', _SOLVERS)
def test_a_kwarg_reads_a_parameter_in_any_spelling_on_every_solver(lv_helper, solver):
    seen = []
    for spelling in _GAMMA_SPELLINGS:
        entry = [{'name': 'd', 'operation': 'record', 'operands': [_LV + 'x'],
                  'operation_kwargs': {'w': spelling}}]
        for kwargs, want in [({}, 3.0),
                             ({'id_param_names': [[_LV + 'gamma']], 'id_param_vals': [4.0]}, 4.0),
                             ({'params_to_change': {_LV + 'gamma': [[5.0]]}}, 5.0)]:
            value = _lv_run(lv_helper(solver), copy.deepcopy(entry), seen, **kwargs)[0]
            assert isinstance(value, float) and value == pytest.approx(want), (spelling, kwargs)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('solver', _SOLVERS)
def test_kwarg_text_and_patterns_mean_the_same_on_every_solver(lv_helper, solver):
    sim, seen = lv_helper(solver), []

    def kwarg(text):
        return _lv_run(sim, [{'name': 'd', 'operation': 'record', 'operands': [_LV + 'x'],
                              'operation_kwargs': {'w': text}}], seen)[0]
    # Text not shaped like comp/var is text, even a model variable's short name or an expression.
    for text in ('x', 'alpha', 'linear', 'a / b', 'x*1.5', 'data.csv'):
        assert kwarg(text) == text
    for text, match in (('a/b', 'names no model variable'), (_LV + 'y', 'state')):
        with pytest.raises(CAInputError, match=match):
            kwarg(text)
    # A pattern matches either spelling of the component, and never time.
    for pattern in (_LV + '?', 'Lotka_Volterra/?'):
        assert _lv_run(sim, [{'name': 'd', 'operation': 'rows', 'operands': [pattern]}],
                       seen) == [(2, 101)], pattern
    with pytest.raises(CAInputError, match='no model variable'):
        _lv_run(sim, [{'name': 'd', 'operation': 'rows', 'operands': ['*time*']}], seen)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('solver', _SOLVERS)
def test_an_entry_named_like_a_model_variable_in_any_spelling_is_refused(lv_helper, solver):
    sim = lv_helper(solver)
    for name in ('Lotka_Volterra_module/x', 'Lotka_Volterra_module.x', 'Lotka_Volterra/x',
                 'Lotka_Volterra_module/alpha', 'Lotka_Volterra_module.alpha',
                 'Lotka_Volterra/alpha', 'time'):
        with pytest.raises(CAInputError, match='is a model variable'):
            _lv_run(sim, [{'name': name, 'operation': 'max', 'operands': [_LV + 'x']}], [])


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------
def _lv_kwarg_param_id(output_dir, model, model_type, solver_info, do_ad, reject=False,
                       outer=False):
    """Lotka-Volterra calibrated on mean(2 gamma x), gamma being a calibrated parameter; with
    ``reject`` an entry ``x > 1e6`` with reject_if_true is added. ``outer`` returns the
    CVS0DParamID, else its param_id."""
    from libcuflynx.param_id.paramID import CVS0DParamID
    funcs = os.path.join(str(output_dir), 'funcs.py')
    with open(funcs, 'w') as f:
        f.write('def scaled(x, w):\n    return 2 * w * x\n\n\n'
                'def above(x, limit):\n    return max(x) > limit\n')
    obs = {'protocol_info': {'pre_times': [0.0], 'sim_times': [[2.0]], 'params_to_change': {}},
           'derived_series': [{'name': 'dx', 'operation': 'scaled', 'operands': [_LV + 'x'],
                               'operation_kwargs': {'w': 'Lotka_Volterra/gamma'}}]
           + ([{'name': 'blown_up', 'operation': 'above', 'operands': [_LV + 'x'],
                'operation_kwargs': {'limit': 1e6}, 'reject_if_true': True}]
              if reject else []),
           'data_items': [{'data_item_name': name, 'data_type': 'constant', 'operation': 'mean',
                           'operands': [operand], 'unit': 'dimensionless', 'weight': 1.0,
                           'value': 12.0, 'std': 0.5, 'experiment_idx': 0,
                           'subexperiment_idx': 0, 'plot_type': 'horizontal'}
                          for name, operand in (('a', _LV + 'x'), ('b', 'dx'))]}
    obs_path = os.path.join(str(output_dir), f'obs_{model_type}.json')
    with open(obs_path, 'w') as f:
        json.dump(obs, f)
    made = CVS0DParamID(
        model, model_type, 'genetic_algorithm', False, 'Lotka_Volterra_forced',
        params_for_id_path=os.path.join(_INPUTS, 'Lotka_Volterra_forced_params_for_id.json'),
        param_id_obs_path=obs_path, sim_time=2.0, pre_time=0.0, solver_info=solver_info,
        dt=0.01, optimiser_options=None, do_ad=do_ad, DEBUG=False,
        param_id_output_dir=str(output_dir), resources_dir=_INPUTS,
        operation_funcs_external_path=funcs)
    return made if outer else made.param_id


@pytest.mark.integration
@pytest.mark.solver
def test_casadi_ad_differentiates_a_kwarg_naming_a_calibrated_parameter(temp_output_dir):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    model = PythonGenerator(os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'),
                            output_dir=str(temp_output_dir), module_name='lv_ad',
                            casadi_compat=True).generate()
    info = {'solver': 'casadi_integrator', 'method': 'cvodes', 'max_step_size': 0.05}
    ad = _lv_kwarg_param_id(temp_output_dir, model, 'casadi_python', info, True)
    numeric = _lv_kwarg_param_id(temp_output_dir, model, 'casadi_python', info, False)
    h = 1e-4
    # The graph is built at gamma 3, then evaluated at 4: gamma is a symbol in it, not 3.
    for gamma in (3.0, 4.0):
        p = np.array([5.0, 0.2, 0.2, gamma])
        gradient = np.asarray(ad.get_gradient(p), dtype=float).ravel()
        assert float(np.asarray(ad.get_cost_ca(p)).ravel()[0]) == pytest.approx(
            numeric.get_cost_from_params(p), rel=1e-6)
        differences = [(numeric.get_cost_from_params(p + h * e)
                        - numeric.get_cost_from_params(p - h * e)) / (2 * h) for e in np.eye(4)]
        np.testing.assert_allclose(gradient, differences, rtol=1e-3)


@pytest.mark.integration
@pytest.mark.solver
def test_myokit_fsa_refuses_a_derived_series_in_the_cost(temp_output_dir):
    pid = _lv_kwarg_param_id(
        temp_output_dir, os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'), 'cellml',
        {'solver': 'CVODE_myokit', 'MaximumStep': 0.05, 'MaximumNumberOfSteps': 50000}, True)
    with pytest.raises(CAInputError, match="derived series \\['dx'\\]"):
        pid.get_gradient(np.array([5.0, 0.2, 0.2, 3.0]))


def test_the_casadi_graph_is_rebuilt_when_the_derived_series_change():
    from types import SimpleNamespace
    from libcuflynx.param_id.casadi_backend import functions_cache_key
    entry = {'name': 'd', 'operation': 'scaled', 'operands': ['a/x'],
             'operation_kwargs': {'w': 2.0}}
    pid = SimpleNamespace(protocol_info={'derived_series': [entry]}, obs_info={}, cost_type='mse',
                          dt=0.01, solver_info={}, sim_helper=None)
    before = functions_cache_key(pid, ['a/b'], False)
    entry['operation_kwargs']['w'] = 3.0
    assert functions_cache_key(pid, ['a/b'], False) != before


def _aadc_derived_obs(resources_dir, out_dir, derived, read):
    """Lotka-Volterra obs_data with ``derived`` entries; one more item reads ``read`` if given."""
    with open(os.path.join(resources_dir, 'Lotka_Volterra_obs_data.json')) as f:
        doc = json.load(f)
    doc['derived_series'] = derived
    if read:
        doc['data_items'].append(dict(doc['data_items'][0], data_item_name='from derived',
                                      operands=[read]))
    path = os.path.join(str(out_dir), 'obs_data', 'Lotka_Volterra_obs_data.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(doc, f)
    return path


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('solver_info', [
    {'method': 'bdf_newton', 'max_step': 0.01},
    {'method': 'semi_implicit_signed', 'gradient_strategy': 'tape', 'max_step': 0.01},
], ids=['bdf_newton', 'signed-tape'])
@pytest.mark.parametrize('derived, read, cause', [
    ([{'name': 'peak', 'operation': 'max', 'operands': ['Lotka_Volterra/x']}], 'peak',
     "derived series \\['peak'\\] the data items read"),
    ([{'name': 'big', 'operation': 'max', 'operands': ['Lotka_Volterra/x'],
       'reject_if_true': True}], None, "reject_if_true of the derived series \\['big'\\]"),
], ids=['operand', 'reject'])
def test_aadc_refuses_a_derived_series_it_cannot_see(
        solver_info, derived, read, cause, aadc_licensed, base_user_inputs, resources_dir,
        temp_output_dir, temp_generated_models_dir):
    from test_param_id import _aadc_lotka_volterra_config, _init_aadc_param_id
    config = _aadc_lotka_volterra_config(base_user_inputs, resources_dir, temp_output_dir,
                                         temp_generated_models_dir)
    config['solver_info'] = dict(solver_info)
    config['param_id_obs_path'] = _aadc_derived_obs(resources_dir, temp_output_dir, derived, read)
    inner = _init_aadc_param_id(config, resources_dir)
    p0 = np.asarray(inner.param_init, dtype=float)
    for call in (inner.get_cost_aadc, inner.get_gradient):
        with pytest.raises(CAInputError, match=cause) as err:
            call(p0)
        # casadi_python cannot apply reject_if_true either, so it is not suggested for it
        assert ('casadi_python' in str(err.value)) == (read is not None)


@pytest.mark.integration
@pytest.mark.solver
def test_myokit_fsa_gives_an_infinite_cost_for_a_rejected_run(temp_output_dir):
    derived = [{'name': 'prey_alive', 'operation': 'max',
                'operands': ['Lotka_Volterra_module/x'], 'reject_if_true': True}]
    pid, mid = _lv_param_id(temp_output_dir, derived, do_ad=True)
    cost, grad = pid.get_jac_cost_fsa(mid, return_cost=True)
    assert cost == np.inf
    assert np.isnan(grad).all()


@pytest.mark.integration
@pytest.mark.solver
def test_casadi_symbolic_cost_refuses_reject_if_true_and_best_fit_errors_simulate(
        temp_output_dir):
    """The entry never fires here, yet the symbolic cost refuses it by name (its graph could
    not apply it at other parameter values); the best fit's error vectors are simulated."""
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    model = PythonGenerator(os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'),
                            output_dir=str(temp_output_dir), module_name='lv_reject',
                            casadi_compat=True).generate()
    info = {'solver': 'casadi_integrator', 'method': 'cvodes', 'max_step_size': 0.05}
    made = _lv_kwarg_param_id(temp_output_dir, model, 'casadi_python', info, False,
                              reject=True, outer=True)
    p = np.array([5.0, 0.2, 0.2, 3.0])
    for call in (made.param_id.get_cost_ca, made.param_id.get_jac_cost_ca):
        with pytest.raises(CAInputError, match="reject_if_true of the derived series "
                                               "\\['blown_up'\\]"):
            call(p)
    assert np.isfinite(made.param_id.get_cost_from_params(p))
    paths = made.save_best_fit_errors(p)
    assert paths and all(os.path.isfile(path) for path in paths.values())


@pytest.mark.integration
@pytest.mark.solver
def test_casadi_symbolic_cost_names_a_numpy_only_operation(temp_output_dir):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    model = PythonGenerator(os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'),
                            output_dir=str(temp_output_dir), module_name='lv_numpy_only',
                            casadi_compat=True).generate()
    info = {'solver': 'casadi_integrator', 'method': 'cvodes', 'max_step_size': 0.05}
    pid = _lv_kwarg_param_id(temp_output_dir, model, 'casadi_python', info, False)
    p = np.array([5.0, 0.2, 0.2, 3.0])
    for operation, operands, kwargs in (
            ('arrival_slope', [_LV + '*', 'time'], {'dx': 1.0}),
            ('gaussian_delay_convolution', [_LV + 'x', 'time'],
             {'delays': [_LV + 'gamma'], 'cvs': [0.2]}),
            ('weighted_sum', [_LV + 'x'], {'weights': [2.0]})):
        pid.protocol_info['derived_series'] = [
            {'name': 'dx', 'operation': operation, 'operands': operands,
             'operation_kwargs': kwargs}]
        with pytest.raises(CAInputError, match=f"derived series 'dx'.*'{operation}'.*symbolic "
                                               f"cost.*gradient-free"):
            pid.get_cost_ca(p)
    # a mistake in an entry is not blamed on CasADi
    pid.protocol_info['derived_series'] = [
        {'name': 'dx', 'operation': 'expression', 'operands': [],
         'operation_kwargs': {'expr': 'g * q', 'g': _LV + 'gamma'}}]
    with pytest.raises(CAInputError, match="derived series 'dx'.*'q' has no value here"):
        pid.get_cost_ca(p)


@pytest.mark.unit
def test_refuse_derived_operands_needs_nothing_without_derived_series():
    """A protocol with no derived_series is not checked, so a stand-in without obs_info passes."""
    from types import SimpleNamespace
    from libcuflynx.protocol_runners.derived_series import refuse_derived_operands
    refuse_derived_operands(SimpleNamespace(protocol_info={}), 'AADC', rejects_too=True)
    refuse_derived_operands(SimpleNamespace(), 'AADC')



# ---------------------------------------------------------------------------
# Emulators: trained on the simulated features, derived items included
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.solver
def test_an_emulator_trains_on_items_that_read_a_derived_series(temp_output_dir):
    """The training targets are the cost's features, so an item reading a derived series is
    learned like any other; the trained emulator predicts it without computing the series."""
    from libcuflynx.param_id.fd_backend import observable_features
    from libcuflynx.param_id.paramID import emulated_feature_labels
    derived = [{'name': 'prey_peak', 'operation': 'max',
                'operands': ['Lotka_Volterra_module/x']}]
    item = {'data_item_name': 'peak prey from derived', 'data_type': 'constant',
            'operation': 'max', 'operands': ['prey_peak'], 'unit': 'dimensionless',
            'weight': 1.0, 'value': 21.6, 'std': 0.5, 'experiment_idx': 1,
            'subexperiment_idx': 0, 'plot_type': 'horizontal'}
    pid, mid = _lv_param_id(temp_output_dir, derived, [item], keep_items={'peak prey, forced'})
    features = dict(zip(emulated_feature_labels(pid.obs_info), observable_features(pid, mid)))
    assert features['peak prey from derived'] == pytest.approx(features['peak prey, forced'])


@pytest.mark.integration
@pytest.mark.solver
def test_emulator_training_warns_that_it_cannot_reject_and_drops_rejected_samples(
        temp_output_dir):
    from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
    from libcuflynx.param_id.fd_backend import observable_features
    derived = [{'name': 'prey_alive', 'operation': 'max',
                'operands': ['Lotka_Volterra_module/x'], 'reject_if_true': True}]
    pid, mid = _lv_param_id(temp_output_dir, derived)
    with pytest.warns(UserWarning, match="cannot reject a run itself"):
        EmulatorTrainer(pid, {})
    assert observable_features(pid, mid) is None
