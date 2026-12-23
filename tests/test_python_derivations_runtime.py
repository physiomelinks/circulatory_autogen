'''Python derivations evaluated at run time (libcuflynx.derivations.runtime): generation lists
them beside the model, the simulation helper runs them whenever a parameter they read is set,
and the gradient of a parameter they read is taken by finite differences.'''

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from test_embedded_derivations import MMHG, PREFIX, _config, _generate, _resources

Q_US = 0.00245  # systemic_T/q_us in resources/3compartment_parameters.json
MAP = 93.0      # the MAP input item of test_embedded_derivations
# systemic_T/C_T = k q_us / MAP, k a fixed constant of the derivation
DERIVATIONS = {'derivations': [
    {'name': 'C_T',
     'inputs': {'q': {'parameter': 'systemic_T/q_us'}, 'P': {'input_item': 'MAP'}},
     'fixed_constants': [{'name': 'k', 'value': 0.5, 'units': 'dimensionless',
                          'origin': 'set_by_hand', 'reason': 'for the test'}],
     'outputs': {'C': 'systemic_T/C_T'},
     'python': 'derivations/capacitance.py:capacitance'}]}


def _c_t(k=0.5, q=Q_US, p=MAP):
    return k * q / (p * MMHG)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('python_derivations')
    resources, obs_path = _resources(tmp_path, DERIVATIONS)
    return _generate(_config(resources, obs_path, tmp_path / 'generated'))


@pytest.mark.integration
def test_generation_lists_the_python_derivations_beside_the_model(generated):
    with open(os.path.join(generated, f'{PREFIX}_parameters.json')) as f:
        parameters = json.load(f)
    own = parameters['derivation_C_T']
    assert own['k']['value'] == 0.5 and own['k']['units'] == 'dimensionless'
    assert own['P']['value'] == MAP and own['P']['units'] == 'mmHg'
    with open(os.path.join(generated, f'{PREFIX}_python_derivations.json')) as f:
        (entry,) = json.load(f)['derivations']
    assert entry['inputs'] == {'q': 'systemic_T/q_us', 'P': 'derivation_C_T/P',
                               'k': 'derivation_C_T/k'}
    assert entry['outputs'] == {'C': 'systemic_T/C_T'}
    assert entry['units'] == {'q': 'm3', 'P': 'mmHg', 'k': 'dimensionless', 'C': 'm6_per_J'}
    file = entry['python'].split(':')[0]
    assert os.path.isfile(os.path.join(generated, file))
    # the host's derivations file is regenerated with the copy
    with open(os.path.join(generated, f'{PREFIX}_derivations.json')) as f:
        assert json.load(f)['derivations'][0]['python'] == entry['python']
    # the derivation's own parameters are model constants, its output a parameter
    cellml = open(os.path.join(generated, PREFIX + '_parameters.cellml')).read()
    assert 'k_derivation_C_T' in cellml and 'P_derivation_C_T' in cellml
    assert 'C_T_systemic_T' in cellml


@pytest.mark.integration
def test_the_simulation_helper_runs_the_derivation_when_an_input_is_set(generated):
    from libcuflynx.solver_wrappers import _simulation_helper, get_simulation_helper
    path = os.path.join(generated, PREFIX + '.cellml')
    helper = get_simulation_helper(path, 'CVODE_myokit', model_type='cellml_only', dt=0.01,
                                   sim_time=0.5)
    assert helper.python_derivations is not None
    # the same model without its python derivations, its C_T set by hand
    plain = _simulation_helper(path, 'CVODE_myokit', 'cellml_only', 0.01, 0.5, None, 0.0,
                               False, None, None, None)

    def pressure(h):
        h.reset_and_clear()
        h.run()
        return np.asarray(h.get_results([['systemic_T/u']]), dtype=float).ravel()

    def same(c_t):
        plain.set_param_vals(['systemic_T/C_T'], [c_t])
        expected = pressure(plain)
        assert np.allclose(pressure(helper), expected, rtol=1e-8, atol=0)
        return expected

    # the derivation runs once from the start: C_T is no longer the parameters file's 1e-7
    first = same(_c_t())
    plain.set_param_vals(['systemic_T/C_T'], [1e-7])
    assert not np.allclose(pressure(plain), first, rtol=1e-6, atol=0)
    helper.set_param_vals(['derivation_C_T/k'], [0.25])
    plain.set_param_vals(['derivation_C_T/k'], [0.25])
    same(_c_t(k=0.25))
    helper.set_param_vals([['systemic_T/q_us']], [[2 * Q_US]])
    plain.set_param_vals([['systemic_T/q_us']], [[2 * Q_US]])
    same(_c_t(k=0.25, q=2 * Q_US))
    # a parameter it does not read leaves C_T as set
    helper.set_param_vals(['systemic_T/C_T'], [3e-8])
    helper.set_param_vals(['systemic_T/R_T'], [2e8])
    plain.set_param_vals(['systemic_T/R_T'], [2e8])
    same(3e-8)


def _runtime(tmp_path, entries):
    from libcuflynx.derivations.runtime import PythonDerivations
    (tmp_path / 'f.py').write_text(
        'def double(inputs, units):\n    return {"y": 2 * inputs["x"]}\n')
    path = tmp_path / 'm_python_derivations.json'
    path.write_text(json.dumps({'derivations': entries}))
    runtime = PythonDerivations(str(path))
    runtime.values = {name: 1.0 for name in runtime.inputs | runtime.outputs}
    return runtime


@pytest.mark.unit
def test_an_update_runs_only_the_derivations_downstream_of_what_was_set(tmp_path):
    def entry(name, x, y):
        return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
                'units': {'x': 'm', 'y': 'm'}}
    # v/a -> v/b -> c (a global), and v/d -> v/e beside them
    runtime = _runtime(tmp_path, [entry('one', 'v/a', 'v/b'), entry('two', 'v/b', 'c'),
                                  entry('three', 'v/d', 'v/e')])
    assert runtime.update(['v/a'], [3.0]) == (['v/b', 'global/c'], [6.0, 12.0])
    # setting the value it has runs nothing
    assert runtime.update(['v/a'], [3.0]) == ([], [])
    # by the model's name too
    assert runtime.update(['b_v'], [1.0]) == (['global/c'], [2.0])
    assert runtime.update([['v/d', 'v/z']], [[5.0, 5.0]]) == (['v/e'], [10.0])
    assert runtime.update(['v/z'], [1.0]) == ([], [])
    # a symbol (a CasADi parameter) is not a number: nothing is run
    assert runtime.update(['v/a'], [object()]) == ([], [])


@pytest.mark.unit
def test_a_derivation_returning_other_outputs_is_refused(tmp_path):
    from libcuflynx.derivations.python_method import DerivationFunctionError
    runtime = _runtime(tmp_path, [{'name': 'one', 'python': 'f.py:double',
                                   'inputs': {'x': 'v/a'}, 'outputs': {'z': 'v/b'},
                                   'units': {'x': 'm', 'z': 'm'}}])
    with pytest.raises(DerivationFunctionError, match="its outputs are \\['z'\\]"):
        runtime.update(['v/a'], [2.0])


@pytest.mark.unit
def test_the_gradient_of_what_a_python_derivation_reads_is_taken_by_finite_differences():
    from libcuflynx.param_id.paramID import ParamID
    from libcuflynx.derivations.runtime import PythonDerivations
    runtime = SimpleNamespace(inputs={'k_derivation_C_T'}, key=PythonDerivations.key)
    stub = SimpleNamespace(
        param_id_info={'param_names': [['derivation_C_T/k'], ['systemic_T/R_T']],
                       'param_mins': [0.0, 0.0], 'param_maxs': [1.0, 1e9]},
        sim_helper=SimpleNamespace(python_derivations=runtime),
        _use_time_setting=lambda name, default: default,
        get_cost=lambda p: 3.0 * p[0] ** 2 + 7.0 * p[1])
    grad = ParamID._python_derivation_gradient(stub, np.array([0.5, 1e8]),
                                                      np.array([99.0, 7.0]))
    assert grad[0] == pytest.approx(3.0, rel=1e-4)
    assert grad[1] == 7.0  # the backend's
    stub.sim_helper.python_derivations = None
    assert list(ParamID._python_derivation_gradient(
        stub, np.array([0.5, 1e8]), np.array([99.0, 7.0]))) == [99.0, 7.0]


@pytest.mark.unit
def test_a_python_fixed_constant_takes_the_parameters_files_value(tmp_path):
    from libcuflynx.derivations import evaluate_derivations, load_derivations
    resources, obs_path = _resources(tmp_path, DERIVATIONS)
    with open(resources / f'{PREFIX}_parameters.json') as f:
        doc = json.load(f)
    derivations = load_derivations(str(resources / f'{PREFIX}_derivations.json'))
    (result,) = evaluate_derivations(derivations, doc, obs_path)
    assert result.fixed_constants['k']['value'] == 0.5
    assert result.outputs['C']['value'] == pytest.approx(_c_t(), rel=1e-12)
    doc['derivation_C_T'] = {'k': {'value': 0.25, 'units': 'dimensionless'}}
    (result,) = evaluate_derivations(derivations, doc, obs_path)
    assert result.fixed_constants['k']['value'] == 0.25
    assert result.outputs['C']['value'] == pytest.approx(_c_t(k=0.25), rel=1e-12)


# systemic_T/C_T as in DERIVATIONS, with P the mean of the series input_item P_trace
SERIES = {'derivations': [dict(
    DERIVATIONS['derivations'][0], inputs={'q': {'parameter': 'systemic_T/q_us'},
                                           'P_trace': {'input_item': 'P_trace'}},
    python='derivations/capacitance.py:capacitance_from_trace')]}
P_TRACE = {'data_item_name': 'P_trace', 'data_type': 'series', 'value': [80.0, 93.0, 106.0],
           'obs_dt': 0.1, 'unit': 'mmHg', 'data_reference': 'A'}


@pytest.mark.integration
def test_a_series_input_reaches_the_derivation_on_every_call_and_never_runs_it(tmp_path):
    from libcuflynx.solver_wrappers import get_simulation_helper
    resources, obs_path = _resources(tmp_path, SERIES)
    doc = json.loads(open(obs_path).read())
    doc['input_items'].append(P_TRACE)
    with open(obs_path, 'w') as f:
        json.dump(doc, f)
    generated = _generate(_config(resources, obs_path, tmp_path / 'generated'))

    # the series is not a parameter: its data is in the runtime file
    with open(os.path.join(generated, f'{PREFIX}_parameters.json')) as f:
        assert set(json.load(f)['derivation_C_T']) == {'k'}
    with open(os.path.join(generated, f'{PREFIX}_python_derivations.json')) as f:
        (entry,) = json.load(f)['derivations']
    assert entry['inputs'] == {'q': 'systemic_T/q_us', 'k': 'derivation_C_T/k'}
    assert entry['series'] == {'P_trace': {'t': pytest.approx([0.0, 0.1, 0.2]),
                                           'value': [80.0, 93.0, 106.0]}}
    assert entry['units']['P_trace'] == 'mmHg'

    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)
    calls = helper.python_derivations.entries[0]['function'].__globals__['CALLS']
    # it ran once, from the start: C_T is the series' mean pressure's
    assert calls == [pytest.approx([0.0, 0.1, 0.2])]
    values = helper.python_derivations.values  # what it set, by model name
    assert values['C_T_systemic_T'] == pytest.approx(_c_t(), rel=1e-12)
    # a parameter it does not read never runs it; a parameter input does
    helper.set_param_vals(['systemic_T/R_T'], [2e8])
    assert len(calls) == 1
    # nor does setting a parameter input to the value it has
    helper.set_param_vals(['systemic_T/q_us', 'derivation_C_T/k'], [Q_US, 0.5])
    assert len(calls) == 1
    helper.set_param_vals(['systemic_T/q_us'], [2 * Q_US])
    assert len(calls) == 2
    assert values['C_T_systemic_T'] == pytest.approx(_c_t(q=2 * Q_US), rel=1e-12)


@pytest.mark.integration
def test_an_output_kept_as_calibrated_is_returned_but_not_set(tmp_path):
    from libcuflynx.solver_wrappers import get_simulation_helper
    two = {'derivations': [dict(DERIVATIONS['derivations'][0],
                                outputs={'C': 'systemic_T/C_T', 'R': 'systemic_T/R_T'},
                                python='derivations/capacitance.py:capacitance_and_resistance')]}
    resources, obs_path = _resources(tmp_path, two)
    parameters = resources / f'{PREFIX}_parameters.json'
    doc = json.loads(parameters.read_text())
    doc['systemic_T']['R_T']['origin'] = 'calibrated'
    parameters.write_text(json.dumps(doc))
    generated = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    with open(os.path.join(generated, f'{PREFIX}_python_derivations.json')) as f:
        (entry,) = json.load(f)['derivations']
    assert entry['outputs'] == {'C': 'systemic_T/C_T'} and entry['kept_outputs'] == ['R']
    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)
    # the function returns R too; only C is set, and R keeps its calibrated value
    names, values = helper.python_derivations.update(['systemic_T/q_us'], [2 * Q_US])
    assert names == ['systemic_T/C_T'] and values == [pytest.approx(_c_t(q=2 * Q_US))]
    assert float(np.ravel(helper.get_init_param_vals(['systemic_T/R_T']))[0]) == 1.1e8


@pytest.mark.unit
@pytest.mark.parametrize('returned, refused', [
    ('{"y": 1.0, "z": 2.0}', False), ('{"y": 1.0}', False),
    ('{"z": 2.0}', True), ('{"y": 1.0, "w": 2.0}', True)])
def test_a_kept_output_may_be_returned_and_nothing_else(tmp_path, returned, refused):
    from libcuflynx.derivations.python_method import DerivationFunctionError
    from libcuflynx.derivations.runtime import PythonDerivations
    (tmp_path / 'f.py').write_text(f'def two(inputs, units):\n    return {returned}\n')
    path = tmp_path / 'k_python_derivations.json'
    path.write_text(json.dumps({'derivations': [
        {'name': 'one', 'python': 'f.py:two', 'inputs': {'x': 'v/a'}, 'outputs': {'y': 'v/b'},
         'kept_outputs': ['z'], 'units': {'x': 'm', 'y': 'm', 'z': 'm'}}]}))
    runtime = PythonDerivations(str(path))
    runtime.values = {name: 1.0 for name in runtime.inputs | runtime.outputs}
    if refused:
        with pytest.raises(DerivationFunctionError, match=r"its outputs are \['y', 'z'\]"):
            runtime.update(['v/a'], [2.0])
    else:
        assert runtime.update(['v/a'], [2.0]) == (['v/b'], [1.0])


@pytest.mark.unit
def test_evaluate_gives_every_output_at_a_point_and_changes_nothing(tmp_path):
    def entry(name, x, y):
        return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
                'units': {'x': 'm', 'y': 'm3'}}
    runtime = _runtime(tmp_path, [entry('one', 'v/a', 'v/b'), entry('two', 'v/b', 'c')])
    assert runtime.evaluate(['v/a'], [3.0]) == {'v/b': 6.0, 'global/c': 12.0}
    # every derivation runs, from the values last set when none is given
    assert runtime.evaluate([], []) == {'v/b': 2.0, 'global/c': 4.0}
    assert runtime.values == {'a_v': 1.0, 'b_v': 1.0, 'c': 1.0}
    assert runtime.output_units == {'b_v': 'm3', 'c': 'm3'}


@pytest.mark.integration
def test_a_calibration_of_a_derived_parameter_starts_at_the_derived_value(generated):
    '''The helper starts with the derivation's C_T, so a calibration of C_T starts there, not
    at the parameters file's 1e-7; a start outside the entry's bounds is clipped to them.'''
    from libcuflynx.param_id.paramID import ParamID
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)
    assert helper.python_derivations.start['C_T_systemic_T'] == pytest.approx(_c_t())

    def start(low, high):
        engine = SimpleNamespace(sim_helper=helper, param_id_info={
            'param_names': [['systemic_T/C_T'], 'systemic_T/R_T'],
            'param_mins': [low, 1e7], 'param_maxs': [high, 1e9]})
        return ParamID._derived_start(engine, np.array([1e-7, 1.1e8]))

    assert start(0.0, 1.0) == pytest.approx([_c_t(), 1.1e8])
    assert start(2 * _c_t(), 1.0)[0] == pytest.approx(2 * _c_t())


@pytest.mark.unit
def test_derived_values_leave_the_prediction_best_fit_alone(tmp_path):
    '''The best fit the predictions and plots read (``CVS0DParamID._best_fit``) still loads the
    run's ``best_param_vals.npy`` from ``output_dir``; ``derived_values`` reads its own.'''
    from libcuflynx.param_id.paramID import CVS0DParamID
    np.save(tmp_path / 'best_param_vals.npy', np.array([2.0, 3.0]))
    param_id = CVS0DParamID.__new__(CVS0DParamID)
    param_id.mcmc_instead = False
    param_id.param_id = SimpleNamespace(best_param_vals=None)
    param_id.output_dir = str(tmp_path)
    param_id.calibration_output_dir = str(tmp_path / 'elsewhere')
    assert param_id._best_fit() == pytest.approx([2.0, 3.0])


def _entry(name, x, y):
    return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
            'units': {'x': 'm', 'y': 'm'}}


@pytest.mark.unit
def test_an_output_given_with_its_input_keeps_the_value_given(tmp_path):
    runtime = _runtime(tmp_path, [_entry('one', 'v/a', 'v/b'), _entry('two', 'v/b', 'c')])
    # whether or not the input changes; what reads the output follows the value given
    assert runtime.update(['v/a', 'v/b'], [3.0, 7.0]) == (['global/c'], [14.0])
    assert runtime.update(['v/a', 'v/b'], [3.0, 7.0]) == ([], [])
    assert runtime.values == {'a_v': 3.0, 'b_v': 7.0, 'c': 14.0}
    # only for that call: the derivation sets it when the input changes alone
    assert runtime.update(['v/a'], [4.0]) == (['v/b', 'global/c'], [8.0, 16.0])


@pytest.mark.unit
def test_a_calibrated_output_overrides_its_derivation(tmp_path):
    from libcuflynx.derivations.runtime import set_calibrated
    runtime = _runtime(tmp_path, [_entry('one', 'v/a', 'v/b'), _entry('two', 'v/b', 'c')])
    set_by_helper = []
    helper = SimpleNamespace(python_derivations=runtime,
                             set_param_vals=lambda *args: set_by_helper.append(args))
    with pytest.warns(UserWarning, match=r"v/b \(derivation 'one'\).*overrides"):
        set_calibrated(helper, {'param_names': [['v/b', 'w/b']]})
    assert runtime.update(['v/b'], [7.0]) == (['global/c'], [14.0])
    # a protocol changing the input does not bring the derivation back
    assert runtime.update(['v/a'], [4.0]) == ([], [])
    assert runtime.evaluate(['v/b'], [5.0]) == {'v/b': 5.0, 'global/c': 10.0}
    assert set_by_helper == []
    # another params_for_id, without it, does, from the inputs' values
    set_calibrated(helper, {'param_names': ['v/a']})
    assert set_by_helper == [(['v/b', 'global/c'], [8.0, 16.0])]
    assert runtime.update(['v/a'], [5.0]) == (['v/b', 'global/c'], [10.0, 20.0])


@pytest.mark.unit
@pytest.mark.parametrize('names', [
    ['v/a', 'v/b'], [['v/a', 'v/b']], ['v/z', ['b_v'], ['a_v', 'v/y']]])
def test_calibrating_an_input_and_an_output_of_a_derivation_is_refused(tmp_path, names):
    from libcuflynx.errors import CAInputError
    runtime = _runtime(tmp_path, [_entry('one', 'v/a', 'v/b'), _entry('two', 'v/b', 'c')])
    with pytest.raises(CAInputError, match=r"both v/a and v/b, but the python derivation 'one'"):
        runtime.set_calibrated(names)
    # the two ends of a chain are not one derivation's: the second is overridden
    assert runtime.set_calibrated(['v/a', 'c']) == {'global/c': 'two'}


Q, C, K = 'systemic_T/q_us', 'systemic_T/C_T', 'derivation_C_T/k'


def _obs(params_to_change):
    subs = len(next(iter(params_to_change.values()))[0]) if params_to_change else 1
    return {'protocol_info': {'pre_times': [0.0], 'sim_times': [[0.2] * subs],
                              'params_to_change': params_to_change},
            'data_items': [{'data_item_name': f'u{i}', 'operands': ['systemic_T/u'],
                            'data_type': 'constant', 'operation': 'mean', 'unit': 'J_per_m3',
                            'weight': 1.0, 'value': 1e4, 'std': 1e3, 'experiment_idx': 0,
                            'subexperiment_idx': i} for i in range(subs)]}


def _params(names):
    bounds = {Q: (1e-4, 1e-1), C: (1e-9, 1e-5), K: (0.1, 2.0)}
    return [{'vessel_name': n.split('/')[0], 'param_name': n.split('/')[1],
             'min': bounds[n][0], 'max': bounds[n][1], 'name_for_plotting': f'x{i}'}
            for i, n in enumerate(names)]


def _param_id(generated, tmp_path, names, params_to_change=None):
    from libcuflynx.param_id.paramID import CVS0DParamID
    pid = CVS0DParamID(os.path.join(generated, PREFIX + '.cellml'), 'cellml',
                       'genetic_algorithm', False, PREFIX, params_for_id_path=None, dt=0.01,
                       solver_info={'solver': 'CVODE_myokit', 'MaximumStep': 0.01,
                                    'MaximumNumberOfSteps': 5000},
                       param_id_output_dir=str(tmp_path / 'out'),
                       resources_dir=str(tmp_path))
    pid.set_ground_truth_data(_obs(params_to_change or {}))
    pid.set_params_for_id(_params(names))
    return pid.param_id


@pytest.mark.integration
@pytest.mark.parametrize('names', [[Q, C], [K, C]])
def test_a_calibration_of_input_and_output_is_refused(generated, tmp_path, names):
    from libcuflynx.errors import CAInputError
    with pytest.raises(CAInputError, match=f"both {names[0]} and {C}"):
        _param_id(generated, tmp_path, names)


@pytest.mark.integration
def test_a_calibrated_output_is_the_value_every_sub_experiment_uses(generated, tmp_path):
    '''A protocol changes the derivation's input in the second sub-experiment: the calibrated
    C_T stays, as with the derivation's own constant k at the value giving that C_T.'''
    protocol = {K: [[0.5, 1.0]]}
    with pytest.warns(UserWarning, match='overrides the derivation'):
        fit = _param_id(generated, tmp_path, [C], protocol)
    cost = fit.get_cost_from_params(np.array([3e-7]))
    assert fit.sim_helper.python_derivations.values['C_T_systemic_T'] == 3e-7
    with pytest.warns(UserWarning):
        alone = _param_id(generated, tmp_path, [C], {K: [[0.5, 0.5]]})
    assert cost == pytest.approx(alone.get_cost_from_params(np.array([3e-7])), rel=1e-8)
    assert cost != pytest.approx(fit.get_cost_from_params(np.array([6e-7])), rel=1e-4)


@pytest.mark.integration
def test_a_protocol_setting_input_and_output_gives_a_cost_free_of_the_calibrated_input(
        generated, tmp_path):
    '''#985: params_to_change sets q_us and C_T in every sub-experiment, so the calibrated q_us
    is never simulated and cannot change the cost.'''
    fit = _param_id(generated, tmp_path, [Q], {Q: [[Q_US, Q_US]], C: [[1e-7, 1e-7]]})
    costs = [fit.get_cost_from_params(np.array([f * Q_US])) for f in (1.0, 1.3, 1.3, 1.5)]
    assert costs == pytest.approx([costs[0]] * 4, rel=1e-10)


@pytest.mark.integration
def test_a_sensitivity_analysis_of_input_and_output_is_refused(generated):
    from libcuflynx.errors import CAInputError
    from libcuflynx.sensitivity_analysis.sobolSA import sobol_SA
    from libcuflynx.solver_wrappers import get_simulation_helper
    analysis = sobol_SA.__new__(sobol_SA)
    analysis._sim_helper = None
    analysis.param_id_info = {'param_names': [[Q], [C]]}
    analysis.initialise_sim_helper = lambda: get_simulation_helper(
        os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit', model_type='cellml_only',
        dt=0.01, sim_time=0.5)
    for _ in range(2):      # a refused helper is not kept for the next access
        with pytest.raises(CAInputError, match=f'both {Q} and {C}'):
            analysis.sim_helper
