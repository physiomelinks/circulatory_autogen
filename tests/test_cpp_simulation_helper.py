'''model_type cpp run and calibrated through the generated model's C interface (solver_wrappers/cpp_helper.py):
against CVODE_myokit on the same model, warm-up and sub-experiments, what it refuses, python derivations and a
calibration cost.'''

import contextlib
import io
import json
import os
import shutil
import warnings

import numpy as np
import pytest

from test_cpp_template_generator import _generation_inputs

pytestmark = [pytest.mark.integration, pytest.mark.slow]

PREFIX = '3compartment'
STATES = ['heart/q_lv', 'aortic_root/q_C', 'aortic_root/v']
PARAMS = ['global/E_lv_A', 'aortic_root/C']
TIGHT = {'rtol': 1e-9, 'atol': 1e-10, 'MaximumStep': 1e-3, 'MaximumNumberOfSteps': 10 ** 6}


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


@pytest.fixture(scope='module')
def model_dir(user_inputs_dir, resources_dir, tmp_path_factory):
    if shutil.which('cmake') is None:
        pytest.skip('cmake not found, which model_type cpp needs')
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    tmp_path = tmp_path_factory.mktemp('cpp_helper')
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, PREFIX, 'CVODE',
                             pre_time=0.0, sim_time=2.0, dt=0.01)
    assert _quiet(generate_with_new_architecture, False, inp)
    return str(tmp_path / 'generated_models' / PREFIX)


def _cpp(model_dir, sim_time=2.0, pre_time=0.0, dt=0.01, **solver_info):
    from libcuflynx.solver_wrappers import get_simulation_helper
    return _quiet(get_simulation_helper, os.path.join(model_dir, PREFIX + '.cpp'), 'CVODE', 'cpp', dt, sim_time,
                  {**TIGHT, **solver_info}, pre_time=pre_time)


def _myokit(model_dir, sim_time=2.0, pre_time=0.0, dt=0.01):
    from libcuflynx.solver_wrappers import get_simulation_helper
    info = {k: TIGHT[k] for k in ('rtol', 'atol', 'MaximumStep')}
    return _quiet(get_simulation_helper, os.path.join(model_dir, PREFIX + '.cellml'), 'CVODE_myokit', 'cellml',
                  dt, sim_time, info, pre_time=pre_time)


def _states(helper):
    return np.array(helper.get_results(STATES, flatten=True))


def _assert_same(a, b, rtol=1e-6):
    scale = np.max(np.abs(b), axis=1, keepdims=True)
    assert np.max(np.abs(a - b) / scale) < rtol, np.max(np.abs(a - b) / scale)


def test_a_cpp_model_runs_as_cvode_myokit_does_with_a_warm_up_and_changed_parameters(model_dir):
    cpp, myokit = _cpp(model_dir, pre_time=1.0), _myokit(model_dir, pre_time=1.0)
    for h in (cpp, myokit):
        assert _quiet(h.run)
    np.testing.assert_allclose(cpp.get_time(), myokit.get_time(), rtol=0, atol=1e-12)
    _assert_same(_states(cpp), _states(myokit))
    np.testing.assert_allclose(cpp.get_init_param_vals(PARAMS), myokit.get_init_param_vals(PARAMS), rtol=1e-12)
    for h in (cpp, myokit):
        h.reset_and_clear()
        h.set_param_vals(PARAMS, [1.2 * v for v in h.get_init_param_vals(PARAMS)])
        assert _quiet(h.run)
    _assert_same(_states(cpp), _states(myokit))
    assert cpp.get_all_variable_names()[:1] == [cpp.state_names[0].replace('/', '.')]


def test_a_state_that_starts_at_a_parameter_follows_it_and_reset_returns_to_the_models_values(model_dir):
    cpp = _cpp(model_dir)
    (q0,) = cpp.get_init_param_vals(['global/q_lv_init'])
    cpp.set_param_vals(['global/q_lv_init'], [2 * q0])
    assert cpp.get_init_param_vals(['heart/q_lv']) == [pytest.approx(2 * q0)]
    assert _quiet(cpp.run)
    assert _states(cpp)[0, 0] == pytest.approx(2 * q0)
    # the states the protocol is in mid-run stay when change_states is False
    current = cpp.states.copy()
    cpp.set_param_vals(['global/q_lv_init'], [3 * q0], change_states=False)
    np.testing.assert_array_equal(cpp.states, current)
    with pytest.raises(ValueError, match='cannot set states'):
        cpp.set_param_vals(['heart/q_lv'], [q0], change_states=False)
    cpp.set_param_vals(['global/q_lv_init'], [q0])
    cpp.reset_states()
    assert cpp.states[cpp.state_index['heart/q_lv']] == pytest.approx(q0)


def test_each_evaluation_after_reset_and_clear_starts_at_the_parameters_it_is_given(model_dir):
    """reset_and_clear restores the states from construction but keeps the constants, so setting
    the same values again must still move the states they initialise (AXON, T-1453)."""
    cpp = _cpp(model_dir)
    (q0,) = cpp.get_init_param_vals(['global/q_lv_init'])
    for _ in range(3):
        cpp.set_param_vals(['global/q_lv_init'], [2 * q0])
        assert _quiet(cpp.run)
        assert _states(cpp)[0, 0] == pytest.approx(2 * q0)
        cpp.reset_and_clear()
    for _ in range(2):
        values = cpp.modify_params_and_run_and_get_results(['global/q_lv_init'], [3 * q0], ['heart/q_lv'],
                                                           absolute=True)
        assert np.ravel(values)[0] == pytest.approx(3 * q0)


def test_every_listed_variable_of_a_pde_module_reads_back(tmp_path):
    """A PDE module's membrane state has two levels (module/row/variable__<domain>_<node>); the
    component.variable names get_all_variable_names lists must resolve in get_results (AXON, T-1453)."""
    if shutil.which('cmake') is None:
        pytest.skip('cmake not found, which model_type cpp needs')
    from test_pde_cpp_module import _generate
    from libcuflynx.solver_wrappers import get_simulation_helper
    model = _quiet(_generate, tmp_path, prefix='relay', sim_time=1.0, dt=0.1)
    cpp = _quiet(get_simulation_helper, str(model / 'relay.cpp'), 'CVODE', 'cpp', 0.1, 1.0,
                 {'rtol': 1e-6, 'atol': 1e-8}, pre_time=0.0)
    assert any(n.count('/') == 2 for n in cpp.state_names)
    assert _quiet(cpp.run)
    names = cpp.get_all_variable_names()
    results = cpp.get_results(names, flatten=True)
    assert len(results) == len(names) == cpp.STATE_COUNT
    np.testing.assert_array_equal(np.asarray(results), cpp.last_states.T)


def test_a_run_records_as_many_samples_as_the_other_solvers(model_dir):
    """int(sim_time/dt) + 1 samples, as every helper and the plots count them: 0.3 / 1e-4 is just
    under 3000 in floating point, so rounding gave one sample more (AXON, T-1453)."""
    from libcuflynx.protocol_runners.predictions import segment_length
    cpp = _cpp(model_dir, sim_time=0.3, dt=1e-4)
    assert _quiet(cpp.run)
    assert len(cpp.get_time()) == len(_states(cpp)[0]) == segment_length(0.3, 1e-4)


def test_a_sub_experiment_continues_from_the_last_state_on_the_models_clock(model_dir):
    whole, parts = _cpp(model_dir, sim_time=2.0), _cpp(model_dir, sim_time=1.0)
    assert _quiet(whole.run) and _quiet(parts.run)
    parts.update_times(0.01, 1.0, 1.0, 0.0)
    assert _quiet(parts.run)
    assert parts.clock == pytest.approx(2.0)
    np.testing.assert_allclose(parts.get_time(include_pre_time=True), whole.get_time()[100:], atol=1e-12)
    _assert_same(_states(parts), _states(whole)[:, 100:], rtol=1e-5)


def test_the_warm_up_takes_its_own_maximum_step(model_dir):
    '''A 1 s warm-up at MaximumStep 1e-4 needs 10 000 steps, over the 2 000 allowed; pre_time_MaximumStep 0.01
    lets it through, and the logged window still runs at 1e-4.'''
    small = dict(MaximumStep=1e-4, MaximumNumberOfSteps=2000, rtol=1e-6, atol=1e-8)
    failing = _cpp(model_dir, sim_time=0.02, pre_time=1.0, **small)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert _quiet(failing.run) is False
    assert any('cpp simulation failed' in str(w.message) for w in caught)
    passing = _cpp(model_dir, sim_time=0.02, pre_time=1.0, pre_time_MaximumStep=0.01, **small)
    assert _quiet(passing.run)
    # a failed run leaves the helper usable: the next one, with a step that fits, runs
    failing.pre_max_step = 0.01
    failing.reset_and_clear()
    assert _quiet(failing.run)
    _assert_same(_states(failing), _states(passing), rtol=1e-12)


def test_generation_says_the_programs_own_run_does_not_take_the_maximum_steps(user_inputs_dir, resources_dir,
                                                                             tmp_path):
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    solver_info = {'solver': 'CVODE', 'dt_solver': 1e-4, 'MaximumNumberOfSteps': 5000, 'pre_time_MaximumStep': 0.01}
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, PREFIX, 'CVODE', pre_time=0.0, sim_time=2.0,
                             dt=0.01, solver_info=solver_info)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert generate_with_new_architecture(False, inp)
    assert ('pre_time_MaximumStep apply when libcuflynx runs the model; the generated program run on its own '
            'takes steps of dt_solver (0.0001)') in out.getvalue()


def test_it_reads_states_only_and_refuses_protocol_traces(model_dir):
    from libcuflynx.errors import CAInputError
    cpp = _cpp(model_dir, sim_time=0.1)
    assert _quiet(cpp.run)
    with pytest.raises(CAInputError, match='only states'):
        cpp.get_results(['aortic_root/u'])
    with pytest.raises(CAInputError, match='not a state'):
        cpp.get_results(['aortic_root/C'])
    with pytest.raises(CAInputError, match='protocol_traces'):
        cpp.set_protocol_info({'pre_times': [0.0], 'sim_times': [[0.1]],
                               'params_to_change': {'aortic_root/C': [['tr']]},
                               'protocol_traces': {'tr': {'t': [0, 1], 'values': [1, 2]}}})


def test_the_offline_warm_up_becomes_the_state_each_evaluation_starts_from(model_dir):
    cpp, myokit = _cpp(model_dir, sim_time=0.5), _myokit(model_dir, sim_time=0.5)
    for h in (cpp, myokit):
        _quiet(h.run_offline_pre_and_set_default_state, 1.0)
        h.reset_states()
        assert _quiet(h.run)
    _assert_same(_states(cpp), _states(myokit))


def _predict(model_dir, model_type, operands, derived=()):
    """Run prediction items (the max of each operand) on the cpp or CellML 3compartment model."""
    from libcuflynx.protocol_runners.predictions import run_prediction_items
    items = [{'data_item_name': f'p{k}', 'trace_name_for_plotting': f'p{k}', 'data_type': 'constant',
              'operation': 'max', 'operands': [op], 'unit': 'm3', 'experiment_idx': 0,
              'subexperiment_idx': 0} for k, op in enumerate(operands)]
    obs = {'protocol_info': {'pre_times': [0.0], 'sim_times': [[0.5]], 'params_to_change': {}},
           'data_items': [], 'prediction_items': items, 'derived_series': list(derived)}
    ext, solver = {'cpp': ('.cpp', 'CVODE'), 'cellml': ('.cellml', 'CVODE_myokit')}[model_type]
    info = {k: TIGHT[k] for k in ('rtol', 'atol', 'MaximumStep')}
    return _quiet(run_prediction_items, os.path.join(model_dir, PREFIX + ext), obs, 0.01, solver_info=info,
                  solver=solver, model_type=model_type)


@pytest.mark.parametrize('model_type', ['cpp', 'cellml'])
def test_a_prediction_item_reads_a_derived_series(model_dir, model_type):
    derived = [{'name': 'q_peak', 'operation': 'max', 'operands': ['heart/q_lv']}]
    features = _predict(model_dir, model_type, ['q_peak', 'heart/q_lv'], derived).features
    assert float(features['p0']) == pytest.approx(float(features['p1']), rel=1e-12)


def test_a_prediction_item_on_a_cpp_algebraic_variable_says_only_states_are_logged(model_dir):
    with pytest.raises(ValueError, match=r"\['aortic_root/u'\] \(model_type cpp logs only states"):
        _predict(model_dir, 'cpp', ['aortic_root/u'])


def test_a_calibrated_initial_state_is_refused_with_an_offline_warm_up_as_on_cvode_myokit(model_dir):
    from libcuflynx.param_id.paramID import params_that_set_initial_states
    cpp = _cpp(model_dir, sim_time=0.1)
    info = {'param_names': ['heart/q_lv', 'aortic_root/C']}
    assert params_that_set_initial_states(info, cpp) == ['heart/q_lv']
    assert params_that_set_initial_states(info, _myokit(model_dir, sim_time=0.1)) == ['heart/q_lv']
    assert cpp._resolve_name('aortic_root/nothing') == (None, None)


def test_a_model_rebuilt_in_the_same_process_runs_its_new_code(model_dir, tmp_path):
    '''Loading a rebuilt library from the same path would give back the library first loaded.'''
    import re
    copy = str(tmp_path / PREFIX)
    shutil.copytree(model_dir, copy, ignore=shutil.ignore_patterns('build'))
    before = _cpp(copy, sim_time=0.1).get_init_param_vals(['aortic_root/C'])[0]
    core = os.path.join(copy, 'model0d_core.c')
    with open(core) as f:
        text, n = re.subn(r'(variables\[V_parameters_c_aortic_root\] = )([^;]+);',
                          lambda m: f'{m[1]}{2 * float(m[2])!r};', f.read())
    assert n == 1
    with open(core, 'w') as f:
        f.write(text)
    assert _cpp(copy, sim_time=0.1).get_init_param_vals(['aortic_root/C'])[0] == pytest.approx(2 * before)


def test_python_derivations_run_on_a_cpp_model(tmp_path):
    '''The factory runs a cpp model's python derivations as it does any helper's (systemic_T/C_T = k q_us / MAP).'''
    if shutil.which('cmake') is None:
        pytest.skip('cmake not found, which model_type cpp needs')
    from test_embedded_derivations import _config, _generate, _resources
    from test_python_derivations_runtime import DERIVATIONS, Q_US, _c_t
    from libcuflynx.solver_wrappers import get_simulation_helper
    resources, obs = _resources(tmp_path, DERIVATIONS)
    config = _config(resources, obs, tmp_path / 'generated')
    config.pop('solver')
    config.update(model_type='cpp', couple_to_1d=False,
                  solver_info={'solver': 'CVODE', 'dt_solver': 1e-4, 'MaximumNumberOfSteps': 5000})
    generated = _quiet(_generate, config)
    helper = _quiet(get_simulation_helper, os.path.join(generated, PREFIX + '.cpp'), 'CVODE', 'cpp', 0.01, 0.1,
                    TIGHT)
    assert helper.python_derivations is not None
    assert helper.get_init_param_vals(['systemic_T/C_T']) == [pytest.approx(_c_t(), rel=1e-12)]
    helper.set_param_vals([['systemic_T/q_us']], [[2 * Q_US]])
    assert helper.get_init_param_vals(['systemic_T/C_T']) == [pytest.approx(_c_t(q=2 * Q_US), rel=1e-12)]


def test_plotting_a_calibration_without_regenerating_runs_a_cpp_model(model_dir, user_inputs_dir, tmp_path):
    """cuflynx-plot False on a cpp model writes no best-fit model file (there is no CellML file to edit) and
    simulates with the calibrated values: its cost is CVODE_myokit's at those values, not at the model's own."""
    import re
    from libcuflynx.param_id.paramID import CVS0DParamID
    from libcuflynx.scripts.plot_param_id_script import plot_param_id
    root = os.path.dirname(os.path.dirname(model_dir))
    resources = os.path.join(root, 'resources')
    with open(os.path.join(resources, f'{PREFIX}_obs_data.json')) as f:
        obs = json.load(f)
    obs['data_items'] = [d for d in obs['data_items'] if all(o in STATES for o in d['operands'])]
    obs['prediction_items'] = []
    obs['protocol_info']['pre_times'] = [1.0]
    obs_path = tmp_path / 'obs_data.json'
    obs_path.write_text(json.dumps(obs))
    params_path = os.path.join(resources, f'{PREFIX}_params_for_id.json')
    with open(params_path) as f:
        params = json.load(f)['params']
    best = np.array([(p['min'] + p['max']) / 2 for p in params])
    myokit = _quiet(CVS0DParamID, model_path=os.path.join(model_dir, PREFIX + '.cellml'), model_type='cellml',
                    param_id_method='genetic_algorithm', file_name_prefix=PREFIX, params_for_id_path=params_path,
                    param_id_obs_path=str(obs_path), sim_time=None, pre_time=None, dt=0.01,
                    solver_info={'solver': 'CVODE_myokit', 'rtol': 1e-9, 'atol': 1e-10, 'MaximumStep': 1e-3},
                    param_id_output_dir=str(tmp_path / 'myokit')).param_id
    expected = float(_quiet(myokit.get_cost_and_obs_from_params, best)[0])
    x0 = np.array([np.ravel(v)[0] for v in myokit.sim_helper.get_init_param_vals(
        myokit.param_id_info['param_names'])])
    assert float(_quiet(myokit.get_cost_and_obs_from_params, x0)[0]) != pytest.approx(expected, rel=1e-3)

    config = _generation_inputs(user_inputs_dir, resources, tmp_path / 'unused', PREFIX, 'CVODE')
    config.update(resources_dir=resources, generated_models_dir=os.path.join(root, 'generated_models'),
                  param_id_obs_path=str(obs_path), param_id_output_dir=str(tmp_path / 'out'),
                  param_id_method='genetic_algorithm', solver_info={'solver': 'CVODE', **TIGHT, 'dt_solver': 1e-4},
                  DEBUG=True, do_uq=False, plot_predictions=False, do_sensitivity=False, do_ia=False)
    out = tmp_path / 'out' / f'genetic_algorithm_{PREFIX}_obs_data'
    out.mkdir(parents=True)
    np.save(out / 'best_param_vals.npy', best)
    np.save(out / 'best_cost.npy', expected)
    (out / 'param_names.csv').write_text(''.join(p['targets'][0] + '\n' for p in params))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        plot_param_id(config, generate=False)
    cost = float(re.search(r'cost check after single simulation is (\S+)', printed.getvalue()).group(1))
    assert cost == pytest.approx(expected, rel=1e-6)
    assert not os.listdir(os.path.join(root, 'generated_models', f'{PREFIX}_obs_data'))


def test_a_calibration_cost_of_a_cpp_model_equals_cvode_myokits(model_dir, resources_dir, tmp_path):
    '''3compartment's calibration cost at its starting point, from states-only data, as CVODE_myokit gives it.'''
    from libcuflynx.param_id.paramID import CVS0DParamID
    with open(os.path.join(resources_dir, f'{PREFIX}_obs_data.json')) as f:
        obs = json.load(f)
    obs['data_items'] = [d for d in obs['data_items'] if all(o in STATES for o in d['operands'])]
    assert len(obs['data_items']) == 3
    obs['protocol_info']['pre_times'] = [1.0]
    obs_path = tmp_path / 'obs_data.json'
    obs_path.write_text(json.dumps(obs))

    def engine(model_type, path, solver_info):
        out = tmp_path / model_type
        out.mkdir()
        outer = _quiet(CVS0DParamID, model_path=path, model_type=model_type, param_id_method='sp_minimize',
                       file_name_prefix=PREFIX,
                       params_for_id_path=os.path.join(resources_dir, f'{PREFIX}_params_for_id.json'),
                       param_id_obs_path=str(obs_path), sim_time=None, pre_time=None, dt=0.01,
                       solver_info=solver_info, DEBUG=True, param_id_output_dir=str(out))
        return outer.param_id

    cpp = engine('cpp', os.path.join(model_dir, PREFIX + '.cpp'), {'solver': 'CVODE', **TIGHT})
    myokit = engine('cellml', os.path.join(model_dir, PREFIX + '.cellml'),
                    {'solver': 'CVODE_myokit', 'rtol': 1e-9, 'atol': 1e-10, 'MaximumStep': 1e-3})
    x0 = np.array([np.ravel(v)[0] for v in myokit.sim_helper.get_init_param_vals(
        myokit.param_id_info['param_names'])])
    costs = [_quiet(e.get_cost_and_obs_from_params, x0)[0] for e in (cpp, myokit)]
    assert float(costs[0]) == pytest.approx(float(costs[1]), rel=1e-6)
    shifted = [_quiet(e.get_cost_and_obs_from_params, 1.1 * x0)[0] for e in (cpp, myokit)]
    assert float(shifted[0]) == pytest.approx(float(shifted[1]), rel=1e-6)
    assert float(shifted[0]) != pytest.approx(float(costs[0]), rel=1e-3)
