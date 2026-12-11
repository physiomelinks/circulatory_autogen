"""Calibrating with a chained emulator: ChainPlan maps a calibration's protocol onto the
trained types, and the emulator helper answers every data_item from the chain."""

import copy
import os

import numpy as np
import pytest

from libcuflynx.emulators.chained_emulator import (CHAINED_FILE, ChainedEmulator, ChainPlan,
                                                   emulator_kind)
from libcuflynx.emulators.emulator_bundle import METADATA_FILE, EmulatorBundle
from libcuflynx.errors import CAInputError
from test_subexperiment_samples import _infos

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS_OBS = os.path.join(ROOT, 'tests', 'test_inputs', 'Simple_ODE_Benchmark_steps_obs_data.json')

# A chain with known answers. One state s and theta = [a] (the parameter a/a); pre_time
# leaves s = a (see _start).
#   'hold':   a/u fixed at 0, 1 s long; s unchanged
#   'up':     inputs a/u and duration d; features max = s + u*d and peak time d (from the
#             sub-experiment start); end state s + u*d


class _Rows:
    def __init__(self, func):
        self.func = func

    def predict(self, x):
        return np.asarray([self.func(row) for row in np.asarray(x, float)])


def _bundle(func, x_labels, lo, hi, y_labels):
    n_x, n_y = len(x_labels), len(y_labels)
    return EmulatorBundle(_Rows(func), {
        'param_entry_labels': x_labels, 'param_mins': lo, 'param_maxs': hi,
        'feature_labels': y_labels, 'feature_r2': [1.0] * n_y,
        'x_scale': {'shift': [0.0] * n_x, 'span': [1.0] * n_x},
        'y_scale': {'shift': [0.0] * n_y, 'span': [1.0] * n_y},
        'fingerprint': {'inputs_sha256': 'x'}})


MAX = {'operation': 'max', 'operands': ['a/s'], 'operation_kwargs': {},
       'time_behaviour': 'invariant', 'label': 'max(a/s)'}
PEAK = {'operation': 'first_peak_time', 'operands': ['time', 'a/s'], 'operation_kwargs': {},
        'time_behaviour': 'shifts', 'label': 'first_peak_time(time, a/s)'}


def _start(theta, pre_time, first_values):
    """The model's states after pre_time, as the chained helper gets them: s = a."""
    return [float(theta[0])]


def _chain(r2=0.99):
    up = _bundle(lambda x: [x[3] + x[1] * x[2], x[2], x[3] + x[1] * x[2]],
                 ['a/a', 'a/u', 'sim_times', 'start a/s'], [0.0, 0.0, 0.5, -100.0],
                 [10.0, 2.0, 10.0, 100.0], ['max(a/s)', 'first_peak_time(time, a/s)',
                                            'end a/s'])
    hold = _bundle(lambda x: [x[1]], ['a/a', 'start a/s'], [0.0, -100.0], [10.0, 100.0],
                   ['end a/s'])
    meta = {
        'param_entry_labels': ['a/a'], 'param_mins': [0.0], 'param_maxs': [10.0],
        'param_names': [['a/a']], 'param_defaults': {'a/a': 1.0}, 'has_modifiers': False,
        'state_names': ['a/s'], 'all_state_names': ['a/s'], 'version': 1,
        'types': {
            'hold': {'input_names': [], 'ranges': {}, 'fixed_params': {'a/u': 0.0},
                     'fixed_duration': 1.0, 'features': []},
            'up': {'input_names': ['a/u', 'sim_times'], 'fixed_params': {},
                   'ranges': {'sim_times': {'min': 0.5, 'max': 10.0},
                              'params_to_change': {'a/u': {'min': 0.0, 'max': 2.0}}},
                   'fixed_duration': None, 'features': [MAX, PEAK]}},
        'type_dirs': {'hold': 'types/0_hold', 'up': 'types/1_up'},
        'settings': {'out_of_bounds': 'error'},
        'fingerprint': {'inputs_sha256': 'x'},
        'chain_validation': {'features': [
            {'type': 'up', 'feature': 'max(a/s)', 'r2': r2},
            {'type': 'up', 'feature': 'first_peak_time(time, a/s)', 'r2': r2}]},
    }
    return ChainedEmulator(meta, {'hold': hold, 'up': up})


def _item(name, op, operands, sub, unit='m', exp=0, **extra):
    return dict({'data_item_name': name, 'data_type': 'constant', 'operation': op,
                 'operands': operands, 'unit': unit, 'value': 1.0, 'std': 0.1,
                 'experiment_idx': exp, 'subexperiment_idx': sub}, **extra)


def _doc(**protocol):
    p = {'pre_times': [5.0], 'sim_times': [[1.0, 2.0, 1.0, 4.0]],
         'subexperiment_types': [['hold', 'up', 'hold', 'up']],
         'params_to_change': {'a/u': [[0.0, 1.0, 0.0, 0.5]]}}
    p.update(protocol)
    return {'protocol_info': p, 'data_items': [
        _item('max 1', 'max', ['a/s'], 1), _item('peak 1', 'first_peak_time', ['time', 'a/s'], 1, 's'),
        _item('max 2', 'max', ['a/s'], 3), _item('peak 2', 'first_peak_time', ['time', 'a/s'], 3, 's')]}


def _plan(doc, tmp_path, r2=0.99, min_r2=0.9):
    obs_info, protocol_info = _infos(doc, tmp_path)
    return ChainPlan(_chain(r2), obs_info, protocol_info, min_r2=min_r2)


@pytest.mark.unit
def test_each_data_item_is_read_from_the_chain(tmp_path):
    plan = _plan(_doc(), tmp_path)
    # a = 3: up(u=1, d=2) from s=3 -> max 5, peak at 2 s into a sub-experiment starting at 1 s;
    # up(u=0.5, d=4) from s=5 -> max 7, peak at 4 s into one starting at 4 s
    np.testing.assert_allclose(plan.evaluate([3.0], _start), [5.0, 3.0, 7.0, 8.0])


@pytest.mark.unit
def test_the_start_states_come_from_pre_time_once_per_distinct_start(tmp_path):
    """Any pre_time is answered (the model runs it); experiments starting alike share one
    run."""
    doc = _doc(pre_times=[7.0, 7.0], sim_times=[[1.0, 2.0], [1.0, 2.0]],
               subexperiment_types=[['hold', 'up'], ['hold', 'up']],
               params_to_change={'a/u': [[0.0, 1.0], [0.0, 1.0]]})
    doc['data_items'] = [_item('m0', 'max', ['a/s'], 1, exp=0),
                         _item('m1', 'max', ['a/s'], 1, exp=1)]
    calls = []
    start = lambda theta, pre, first: calls.append((pre, list(first))) or [float(theta[0])]
    np.testing.assert_allclose(_plan(doc, tmp_path).evaluate([3.0], start), [5.0, 5.0])
    assert calls == [(7.0, [0.0])]


@pytest.mark.unit
def test_a_type_without_start_states_only_starts_experiments(tmp_path):
    chained = _chain()
    chained.meta['types']['hold']['start_states'] = False
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    with pytest.raises(CAInputError, match=r"sub-experiment 2: 'hold' was trained without "
                                           r"start states, so it can only start an experiment"):
        ChainPlan(chained, obs_info, protocol_info, min_r2=0.9)


@pytest.mark.unit
def test_any_protocol_of_the_trained_types_is_answered(tmp_path):
    """Two experiments and a different number of 'up' steps from the protocol above: many
    short experiments or one long one are both just orderings of the types."""
    doc = _doc(pre_times=[5.0, 5.0], sim_times=[[1.0, 3.0], [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]],
               subexperiment_types=[['hold', 'up'], ['hold', 'up', 'hold', 'up', 'hold', 'up']],
               params_to_change={'a/u': [[0.0, 2.0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]})
    doc['data_items'] = [_item('m0', 'max', ['a/s'], 1, exp=0),
                         _item('m1', 'max', ['a/s'], 5, exp=1),
                         _item('p1', 'first_peak_time', ['time', 'a/s'], 5, 's', exp=1)]
    plan = _plan(doc, tmp_path)
    # exp 0: 2 + 2*3 = 8; exp 1: 2 + 1 + 1 + 2 = 6, peak 2 s into a sub starting at 5 s
    np.testing.assert_allclose(plan.evaluate([2.0], _start), [8.0, 6.0, 7.0])


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda d: d['protocol_info'].pop('subexperiment_types'),
     r'needs protocol_info.subexperiment_types, labelled with the trained types'),
    (lambda d: d['protocol_info']['subexperiment_types'][0].__setitem__(2, 'washout'),
     r"sub-experiment 2: type 'washout' is not one of the trained types \['hold', 'up'\]"),
    (lambda d: d['protocol_info']['subexperiment_types'][0].__setitem__(1, 'hold'),
     r"sub-experiment 1: sim_times 2.0 but 'hold' was trained for 1.0 only"),
    (lambda d: d['protocol_info']['params_to_change']['a/u'][0].__setitem__(1, 'trace_1')
     or d['protocol_info'].update({'protocol_traces': {'trace_1': {'t': [0, 2],
                                                                   'values': [1, 1]}}}),
     r"sub-experiment 1 \('up'\): a/u is 'trace_1'; a number is ranged"),
    (lambda d: d['protocol_info']['sim_times'][0].__setitem__(2, 1.5),
     r"sub-experiment 2: sim_times 1.5 but 'hold' was trained for 1.0 only"),
    (lambda d: d['protocol_info']['params_to_change']['a/u'][0].__setitem__(2, 0.3),
     r"sub-experiment 2: a/u is 0.3 but 'hold' was trained with 0.0 only"),
    (lambda d: d['protocol_info']['params_to_change'].update({'a/k': [[1.0] * 4]}),
     r"params_to_change has \['a/k'\], which training never changed"),
    (lambda d: d['protocol_info'].update({'params_to_change': {}}),
     r"params_to_change has no \['a/u'\]"),
    (lambda d: d['data_items'][0].update({'operation': 'min'}),
     r"data_item 'max 1' \(up\): min\(a/s\) .* is not one of the trained 'up' features"),
])
def test_what_the_chain_cannot_answer_is_refused_before_any_evaluation(tmp_path, change,
                                                                       message):
    doc = _doc()
    change(doc)
    with pytest.raises(CAInputError, match=message):
        _plan(doc, tmp_path)


@pytest.mark.unit
def test_a_feature_below_min_r2_in_chain_validation_is_refused(tmp_path):
    with pytest.raises(CAInputError, match=r"chain-validation R2 of 'up': max\(a/s\) is 0.5, "
                                           r"below min_r2 0.9"):
        _plan(_doc(), tmp_path, r2=0.5)
    _plan(_doc(), tmp_path, r2=0.5, min_r2=0.4)


@pytest.mark.unit
def test_a_feature_constant_in_chain_validation_passes_only_if_the_chain_matches_it(tmp_path):
    chained = _chain()
    rows = chained.meta['chain_validation']['features']
    rows[0].update(r2=None, max_abs_error=1e-6, mean_abs_true=5.0)
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    ChainPlan(chained, obs_info, protocol_info, min_r2=0.9)
    rows[0].update(max_abs_error=0.5)
    with pytest.raises(CAInputError, match=r"'up': max\(a/s\) is the same in every held-out "
                                           r"sub-experiment, and the chain misses it by up to 0.5"):
        ChainPlan(chained, obs_info, protocol_info, min_r2=0.9)


@pytest.mark.unit
def test_an_unweighted_item_the_chain_cannot_answer_is_left_out(tmp_path):
    doc = _doc()
    doc['data_items'].append(_item('min 1', 'min', ['a/s'], 1, weight=0.0))
    plan = _plan(doc, tmp_path)
    np.testing.assert_allclose(plan.evaluate([3.0], _start), [5.0, 3.0, 7.0, 8.0, 0.0])


class _ModelHelper:
    """Stands in for a solver helper on the model: pre_time leaves s = a."""
    dt = 0.1

    def __init__(self, names=('a/s',)):
        self.names, self.values = list(names), {}

    def get_state_names(self):
        return self.names

    def set_param_vals(self, names, values, change_states=True):
        for name, value in zip(names, values):
            self.values[name[0] if isinstance(name, list) else name] = value

    def reset_states(self):
        pass

    def update_times(self, *args):
        pass

    def run(self):
        return True

    def get_state_values(self):
        return np.array([self.values['a/a']])

    def reset_and_clear(self):
        pass


@pytest.mark.unit
def test_the_helper_answers_each_data_item_from_the_chain(tmp_path):
    from libcuflynx.solver_wrappers.emulator_solver_helper import ChainedSimulationHelper
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    helper = ChainedSimulationHelper(None, chained=_chain())
    helper.set_protocol_info(protocol_info)
    info = {'param_names': [['a/a']], 'param_mins': [0.0], 'param_maxs': [10.0]}
    with pytest.raises(CAInputError, match='needs a solver helper on the model'):
        helper.configure(obs_info, protocol_info, info, min_r2=0.9)
    with pytest.raises(CAInputError, match=r"the model has states \['a/x'\]"):
        helper.configure(obs_info, protocol_info, info, min_r2=0.9,
                         model_helper=_ModelHelper(['a/x']))
    helper.configure(obs_info, protocol_info, info, min_r2=0.9, model_helper=_ModelHelper())
    helper.set_obs_map(obs_info['const_idx_to_obs_idx'], num_obs=obs_info['num_obs'])
    helper.set_theta([3.0])
    assert helper.run()
    np.testing.assert_allclose(helper.get_predicted_features(), [5.0, 3.0, 7.0, 8.0])
    assert helper.predict_ensemble([[3.0], [4.0]]) == 2
    helper.select_from_ensemble(1)
    np.testing.assert_allclose(helper.get_predicted_features(), [6.0, 3.0, 8.0, 8.0])
    with pytest.raises(CAInputError, match='chained emulator'):
        helper.bundle.check_matches({})


class _FailingModelHelper(_ModelHelper):
    """pre_time fails for a >= 8."""

    def run(self):
        return self.values['a/a'] < 8


@pytest.mark.unit
def test_a_model_failure_in_pre_time_is_a_failed_run_not_an_error(tmp_path):
    """run() returns False, as a solver's does, so calibration scores the point inf; an
    ensemble member that fails fails alone."""
    from libcuflynx.solver_wrappers.emulator_solver_helper import ChainedSimulationHelper
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    helper = ChainedSimulationHelper(None, chained=_chain())
    helper.set_protocol_info(protocol_info)
    info = {'param_names': [['a/a']], 'param_mins': [0.0], 'param_maxs': [10.0]}
    helper.configure(obs_info, protocol_info, info, min_r2=0.9,
                     model_helper=_FailingModelHelper())
    helper.set_obs_map(obs_info['const_idx_to_obs_idx'], num_obs=obs_info['num_obs'])
    helper.set_theta([9.0])
    assert helper.run() is False
    helper.set_theta([3.0])
    assert helper.run()
    assert helper.predict_ensemble([[3.0], [9.0]]) == 2
    helper.select_from_ensemble(1)
    assert helper.run() is False
    helper.select_from_ensemble(0)
    assert helper.run()
    np.testing.assert_allclose(helper.get_predicted_features(), [5.0, 3.0, 7.0, 8.0])


@pytest.mark.unit
def test_a_chained_emulator_trained_for_another_box_is_refused(tmp_path):
    from libcuflynx.emulators.chained_emulator import check_chained_matches
    from libcuflynx.emulators.emulator_bundle import EmulatorQualityError
    with pytest.raises(EmulatorQualityError,
                       match=r'chained emulator is stale: param_maxs has changed since it was '
                             r'trained \(\[10.0\] -> \[20.0\]\)'):
        check_chained_matches(_chain(), {'param_names': [['a/a']], 'param_mins': [0.0],
                                         'param_maxs': [20.0]})
    with pytest.raises(EmulatorQualityError,
                       match=r"trained for parameters \['a/a'\] but this run calibrates "
                             r"\['a/b'\]. Retrain the emulator."):
        check_chained_matches(_chain(), {'param_names': [['a/b']], 'param_mins': [0.0],
                                         'param_maxs': [10.0]})
    model = tmp_path / 'model.cellml'
    model.write_text('<model/>')
    chained = _chain()
    chained.meta['fingerprint'] = {'model_content_sha256': 'f' * 64}
    with pytest.raises(EmulatorQualityError, match=r'model_content_sha256 has changed'):
        check_chained_matches(chained, {'param_names': [['a/a']], 'param_mins': [0.0],
                                        'param_maxs': [10.0]}, str(model))


@pytest.mark.unit
def test_a_folder_says_which_kind_of_emulator_it_holds(tmp_path):
    assert emulator_kind(str(tmp_path)) is None
    (tmp_path / METADATA_FILE).write_text('{}')
    assert emulator_kind(str(tmp_path)) == 'whole_protocol'
    (tmp_path / CHAINED_FILE).write_text('{}')
    with pytest.raises(CAInputError, match='holds a chained emulator .* and a whole-protocol'):
        emulator_kind(str(tmp_path))
    (tmp_path / METADATA_FILE).unlink()
    assert emulator_kind(str(tmp_path)) == 'chained'


# --------------------------------------------------------------------------------------------
# a calibration on Simple_ODE_Benchmark (tests/test_inputs/Simple_ODE_Benchmark_steps_obs_data.json)
# --------------------------------------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.one_rank_task
def test_a_calibration_reads_its_features_from_the_chained_emulator(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
        monkeypatch):
    """Train with the least-squares stand-in, then calibrate against a different protocol
    of the same types: the cost path's features are the chain's."""
    import json
    from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
    from libcuflynx.param_id.fd_backend import observable_features
    from libcuflynx.param_id.paramID import CVS0DParamID
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from test_chained_emulator import _least_squares_fit
    from test_subexperiment_samples import _config

    config = _config(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, STEPS_OBS)
    emulator_dir = os.path.join(temp_output_dir, 'chained')
    # a stand-in fitted on 6 realizations: accept any R2, and clip the states it predicts
    # outside training (the default refuses them, which this test is not about)
    settings = {'emulator_dir': emulator_dir, 'num_train_samples': 8, 'random_seed': 1,
                'test_fraction': 0.25, 'min_r2': -1e9, 'out_of_bounds': 'clip'}
    config.update({'do_emulation': True, 'emulator_settings': settings})
    assert generate_with_new_architecture(False, config)
    trainer = EmulatorTrainer.init_from_dict(config)
    monkeypatch.setattr(trainer, 'fit', _least_squares_fit)
    monkeypatch.setattr('libcuflynx.emulators.emulator_trainer.require_autoemulate', lambda: None)
    chained = trainer.train()

    # a calibration protocol: one step, at other values, with a shorter pre_time
    with open(STEPS_OBS) as f:
        doc = json.load(f)
    p = doc['protocol_info']
    p.update({'pre_times': [1.5], 'sim_times': [[1.0, 2.5, 1.0]],
              'subexperiment_types': [['baseline', 'step', 'baseline']],
              'params_to_change': {'benchmark/q': [[1.0, 4.0, 1.0]]}})
    doc['data_items'] = [d for d in doc['data_items'] if d['subexperiment_idx'] in (1, 2)]
    path = os.path.join(temp_output_dir, 'calibration_obs_data.json')
    with open(path, 'w') as f:
        json.dump(doc, f)
    cal = _config(base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
                  path)
    cal.update({'use_emulator': True, 'emulator_settings': settings})
    pid = CVS0DParamID.init_from_dict(cal).param_id
    assert pid.sim_helper.is_chained

    theta = 0.5 * (np.asarray(pid.param_id_info['param_mins'])
                   + np.asarray(pid.param_id_info['param_maxs']))
    got = observable_features(pid, theta)
    state = chained.carried(pid.sim_helper._start_states(theta, 1.5, [1.0]))
    _, state = chained.step('baseline', theta, [], state, 'clip')
    f_step, state = chained.step('step', theta, [4.0, 2.5], state, 'clip')
    f_base, _ = chained.step('baseline', theta, [], state, 'clip')
    # mean x, max y, first peak of y per sub-experiment; peak times put back on the
    # protocol clock (the step starts at 1 s, the baseline after it at 3.5 s)
    expected = [f_step[0], f_step[1], f_step[2] + 1.0, f_base[0], f_base[1], f_base[2] + 3.5]
    np.testing.assert_allclose(got, expected, rtol=1e-9)
    assert np.isfinite(pid.get_cost_from_params(theta))


@pytest.mark.unit
def test_a_run_that_names_no_setting_takes_what_the_chained_emulator_was_trained_with():
    from libcuflynx.emulators.chained_emulator import ChainedBundleView
    chained = _chain()
    chained.meta['settings'] = {'min_r2': 0.5, 'check_start_states': False}
    view = ChainedBundleView(chained)
    assert view.use_time_setting('min_r2', 0.9) == 0.5
    assert view.use_time_setting('check_start_states', True) is False
    assert view.use_time_setting('min_r2', 0.9, {'min_r2': 0.7}) == 0.7
    assert view.use_time_setting('out_of_bounds', 'error') == 'error'
