"""Training samples for the chained (sub-experiment type) emulator
(emulators/subexperiment_samples.py), on Simple_ODE_Benchmark through baseline and step
sub-experiments (tests/test_inputs/Simple_ODE_Benchmark_steps_obs_data.json)."""

import copy
import json
import os
import warnings

import numpy as np
import pytest

from libcuflynx.emulators.subexperiment_samples import (INVARIANT, SHIFTS, SubexperimentSampler,
                                                        draw_realization, realization_rng,
                                                        subexperiment_types_from_protocol,
                                                        type_features)
from libcuflynx.errors import CAInputError
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS_OBS = os.path.join(ROOT, 'tests', 'test_inputs', 'Simple_ODE_Benchmark_steps_obs_data.json')
STEPS_PARAMS = os.path.join(ROOT, 'tests', 'test_inputs',
                            'Simple_ODE_Benchmark_steps_params_for_id.json')
Q = 'benchmark/q'


def _doc():
    with open(STEPS_OBS) as f:
        return json.load(f)


def _infos(doc, tmp_path):
    """obs_info and protocol_info as a calibration builds them."""
    parser = ObsAndParamDataParser()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        parsed = parser.parse_obs_data_json(obs_data_dict=copy.deepcopy(doc))
        obs_info = parser.process_obs_info(parsed['gt_df'], str(tmp_path), 0.01)
        protocol_info = parser.process_protocol_and_weights(
            parsed['gt_df'], parsed['protocol_info'], 0.01)
    return obs_info, protocol_info


# --------------------------------------------------------------------------------------------
# type features and the training protocol (no model)
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_each_type_has_one_feature_per_distinct_definition(tmp_path):
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    features, item_map = type_features(obs_info, protocol_info)
    # the two step (and two later baseline) sub-experiments share their three definitions
    assert sorted(features) == ['baseline', 'step']
    assert [f.operation for f in features['step']] == ['mean', 'max', 'first_peak_time']
    assert len(item_map) == 12
    assert {item_map[i] for i in range(0, 12, 3)} == {('step', 0), ('baseline', 0)}
    # only a feature reading the time operand still has to be checked
    assert [f.time_behaviour for f in features['step']] == [INVARIANT, INVARIANT, None]


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda d: d['protocol_info']['subexperiment_types'][0].__setitem__(1, None),
     r"'mean x step 1' .* is on an untyped sub-experiment"),
    (lambda d: d['data_items'][1].update({
        'operation': 'calculate_two_observable_difference', 'operands': [],
        'operation_kwargs': {'subtract_from': 'mean x step 1',
                             'subtract_this': 'mean x step 1'}}),
     r"'max y step 1' .* is built from data_item\(s\)"),
])
def test_items_a_type_emulator_cannot_predict_are_refused(tmp_path, change, message):
    doc = _doc()
    change(doc)
    if doc['protocol_info']['subexperiment_types'][0][1] is None:
        del doc['protocol_info']['emulator_ranges']
    obs_info, protocol_info = _infos(doc, tmp_path)
    with pytest.raises(CAInputError, match=message):
        type_features(obs_info, protocol_info)


@pytest.mark.unit
def test_an_unweighted_item_is_left_out(tmp_path):
    doc = _doc()
    doc['protocol_info']['subexperiment_types'][0][1] = None
    del doc['protocol_info']['emulator_ranges']
    for item in doc['data_items'][:3]:
        item['weight'] = 0.0
    obs_info, protocol_info = _infos(doc, tmp_path)
    _, item_map = type_features(obs_info, protocol_info)
    assert sorted(item_map) == list(range(3, 12))


@pytest.mark.unit
def test_what_training_varies_and_keeps_per_type(tmp_path):
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    types = subexperiment_types_from_protocol(protocol_info, type_features(obs_info,
                                                                           protocol_info)[0])
    assert types['step'].input_names == [Q, 'sim_times']
    assert types['baseline'].input_names == [] and types['baseline'].fixed_duration == 1.0
    assert types['baseline'].fixed_params == {Q: 1.0}
    # pre_times is drawn for the type starting the experiment, but run by the model, so it is
    # not an emulator input
    assert types['baseline'].ranged_pre_time and 'pre_times' not in types['baseline'].input_names
    assert types['baseline'].start_states and types['baseline'].end_states == 'emulated'


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda p: p['params_to_change'][Q][0].__setitem__(4, 0.9),
     r"'baseline': benchmark/q differs between its sub-experiments"),
    (lambda p: p['emulator_ranges']['step'].pop('sim_times'),
     r"'step': sim_times differ \(\[2.0, 3.0\]\) but have no range"),
    (lambda p: p['subexperiment_types'][0].__setitem__(2, None),
     r"sub-experiment\(s\) \[\(0, 2\)\] have no type"),
])
def test_a_protocol_training_cannot_use_is_refused(tmp_path, change, message):
    doc = _doc()
    change(doc['protocol_info'])
    obs_info, protocol_info = _infos(doc, tmp_path)
    with pytest.raises(CAInputError, match=message):
        subexperiment_types_from_protocol(protocol_info, {})


@pytest.mark.unit
def test_a_realization_draws_only_the_ranged_values(tmp_path):
    _, protocol_info = _infos(_doc(), tmp_path)
    real, drawn = draw_realization(protocol_info, realization_rng(0, 3))
    again, _ = draw_realization(protocol_info, realization_rng(0, 3))
    assert real == again
    sims, ptc = real['sim_times'][0], real['params_to_change']
    assert sims[0] == 1.0 and drawn[(0, 0)] == {'pre_times': real['pre_times'][0]}
    assert 1.0 <= real['pre_times'][0] <= 3.0
    for s in (1, 3):
        assert 0.5 <= sims[s] <= 3.5 and 0.0 <= ptc[Q][0][s] <= 6.0
        assert drawn[(0, s)] == {Q: ptc[Q][0][s], 'sim_times': sims[s]}
    for s in (2, 4):
        assert sims[s] == 1.0 and ptc[Q][0][s] == 1.0
    assert protocol_info['sim_times'][0][1] == 2.0      # the protocol itself is unchanged
    assert protocol_info['pre_times'] == [2.0]


@pytest.mark.unit
def test_experiments_may_start_with_different_types_and_pre_times(tmp_path):
    """pre_time is run by the model, so neither needs to be the same in every experiment."""
    doc = _doc()
    p = doc['protocol_info']
    p['emulator_ranges'].pop('baseline')
    p.update({'pre_times': [2.0, 1.0], 'sim_times': p['sim_times'] * 2,
              'subexperiment_types': [p['subexperiment_types'][0],
                                      ['step'] + p['subexperiment_types'][0][1:]],
              'params_to_change': {k: v * 2 for k, v in p['params_to_change'].items()}})
    _, protocol_info = _infos(doc, tmp_path)
    assert sorted(subexperiment_types_from_protocol(protocol_info, {})) == ['baseline', 'step']


@pytest.mark.unit
def test_experiments_may_have_different_pre_times_with_a_pre_time_range(tmp_path):
    doc = _doc()
    p = doc['protocol_info']
    p.update({'pre_times': [2.0, 1.5], 'sim_times': p['sim_times'] * 2,
              'subexperiment_types': p['subexperiment_types'] * 2,
              'params_to_change': {k: v * 2 for k, v in p['params_to_change'].items()}})
    obs_info, protocol_info = _infos(doc, tmp_path)
    types = subexperiment_types_from_protocol(protocol_info, {})
    assert types['baseline'].ranged_pre_time
    real, drawn = draw_realization(protocol_info, realization_rng(0, 0))
    assert real['pre_times'] == [drawn[(0, 0)]['pre_times'], drawn[(1, 0)]['pre_times']]
    assert real['pre_times'][0] != real['pre_times'][1]


class _StubSampler:
    """Stands in for SubexperimentSampler: the states after pre_time and two segments per realization,
    with values made from theta and the drawn inputs, so rows can be traced back."""

    def __init__(self, protocol_info, fail=()):
        self.protocol_info = protocol_info
        self.types = subexperiment_types_from_protocol(protocol_info, {})
        self.state_names = ['a/x', 'a/y']
        self.fail = set(fail)

    def run(self, theta, real, drawn):
        from libcuflynx.emulators.subexperiment_samples import SegmentSample, WarmupSample
        if theta[0] in self.fail:
            return None
        d = drawn[(0, 1)]
        state = np.array([theta[0], d['sim_times']])
        warmups = [WarmupSample(0, state)]
        segments = [SegmentSample(0, s, t, np.array([d[Q], d['sim_times']])
                                  if t == 'step' else np.zeros(0),
                                  state, state + 1, np.array([theta[0] * 10]), 0.0)
                    for s, t in ((1, 'step'), (2, 'baseline'))]
        return warmups, segments


@pytest.mark.unit
def test_realizations_become_one_table_per_type_and_failures_are_dropped(tmp_path):
    from libcuflynx.emulators.subexperiment_samples import collect_training_set
    _, protocol_info = _infos(_doc(), tmp_path)
    design = np.arange(5, dtype=float).reshape(5, 1)
    ts = collect_training_set(_StubSampler(protocol_info, fail={3.0}), design, seed=7)
    assert ts.num_failed == 1
    assert list(ts.realization['step']) == [0, 1, 2, 4]
    # x: theta, the type's inputs, start states; y: features, end states
    st = ts.x['step']
    assert st.shape == (4, 1 + 2 + 2) and ts.y['step'].shape == (4, 1 + 2)
    np.testing.assert_allclose(st[:, 0], [0, 1, 2, 4])
    np.testing.assert_allclose(ts.y['step'][:, 0], [0, 10, 20, 40])
    assert ts.x['baseline'].shape == (4, 1 + 0 + 2) and ts.warmup_y.shape == (4, 2)
    # realization i is drawn the same way however the work is split
    _, drawn = draw_realization(protocol_info, realization_rng(7, 4))
    np.testing.assert_allclose(st[3, 1:3], [drawn[(0, 1)][Q], drawn[(0, 1)]['sim_times']])


class _RefusingHelper:
    """A model helper whose run refuses its input, as _classify does a feature."""
    dt = 0.1
    protocol_info = {}

    def set_param_vals(self, *args, **kwargs):
        pass

    def reset_states(self):
        pass

    def update_times(self, *args):
        pass

    def run(self):
        raise CAInputError('feature x changes with the time its sub-experiment starts at')

    def reset_and_clear(self):
        pass


@pytest.mark.unit
def test_bad_input_while_training_is_an_error_not_a_failed_realization(tmp_path, monkeypatch):
    """A CAInputError (a ValueError) from a realization's run, or from drawing one, stops
    training: it is not a failed realization to drop."""
    from types import SimpleNamespace
    from libcuflynx.emulators import subexperiment_samples
    from libcuflynx.emulators.subexperiment_samples import collect_training_set
    _, protocol_info = _infos(_doc(), tmp_path)
    sampler = object.__new__(SubexperimentSampler)
    sampler.helper, sampler.protocol_info = _RefusingHelper(), protocol_info
    sampler.pid = SimpleNamespace(param_id_info={'param_names': [['benchmark/p']]})
    real, drawn = draw_realization(protocol_info, realization_rng(0, 0))
    with pytest.raises(CAInputError, match='changes with the time'):
        sampler.run([1.0], real, drawn)

    def refuse(*args, **kwargs):
        raise CAInputError('emulator_ranges: no such parameter')
    monkeypatch.setattr(subexperiment_samples, 'draw_realization', refuse)
    with pytest.raises(CAInputError, match='no such parameter'):
        collect_training_set(_StubSampler(protocol_info), np.ones((2, 1)), seed=7)


@pytest.mark.mpi
def test_realizations_split_over_ranks_gather_in_order(tmp_path):
    from mpi4py import MPI
    from libcuflynx.emulators.subexperiment_samples import collect_training_set
    comm = MPI.COMM_WORLD
    _, protocol_info = _infos(_doc(), tmp_path)
    design = np.arange(7, dtype=float).reshape(7, 1)
    ts = collect_training_set(_StubSampler(protocol_info), design, seed=7, comm=comm)
    if comm.Get_rank() != 0:
        assert ts is None
        return
    serial = collect_training_set(_StubSampler(protocol_info), design, seed=7)
    for name in ('step', 'baseline'):
        np.testing.assert_array_equal(ts.x[name], serial.x[name])
        np.testing.assert_array_equal(ts.y[name], serial.y[name])


# --------------------------------------------------------------------------------------------
# samples from the model
# --------------------------------------------------------------------------------------------

def _config(base_user_inputs, resources_dir, output_dir, models_dir, obs_path):
    """Simple_ODE_Benchmark calibrating p (q is the protocol's input)."""
    from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': 'Simple_ODE_Benchmark',
        'input_param_file': 'Simple_ODE_Benchmark_parameters.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'pre_time': 2.0, 'sim_time': 1.0, 'dt': 0.01,
        'solver_info': {'MaximumStep': 0.01},
        'DEBUG': True, 'do_uq': False, 'do_ia': False, 'plot_predictions': False,
        'param_id_obs_path': obs_path,
        'params_for_id_file': STEPS_PARAMS,
        'param_id_output_dir': output_dir,
        'resources_dir': resources_dir,
        'generated_models_dir': models_dir,
    })
    return YamlFileParser().parse_user_inputs_file(
        config, obs_path_needed=True, do_generation_with_fit_parameters=False)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.one_rank_task
def test_samples_match_an_ordinary_run_of_the_same_protocol(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir):
    """Each sample is the sub-experiment an ordinary calibration run would simulate: states
    chain from one sub-experiment to the next, and the features (time-valued ones put back
    on the protocol clock) match the cost's features for the same randomised protocol."""
    from libcuflynx.param_id.fd_backend import observable_features
    from libcuflynx.param_id.paramID import CVS0DParamID
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture

    config = _config(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, STEPS_OBS)
    assert generate_with_new_architecture(False, config)
    pid = CVS0DParamID.init_from_dict(dict(config)).param_id
    sampler = SubexperimentSampler(pid)
    theta = 0.5 * (np.asarray(pid.param_id_info['param_mins'])
                   + np.asarray(pid.param_id_info['param_maxs']))

    real, drawn = draw_realization(pid.protocol_info, realization_rng(0, 1))
    warmups, segments = sampler.run(theta, real, drawn)

    assert len(warmups) == 1 and [s.sub for s in segments] == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(warmups[0].end_state, segments[0].start_state)
    for before, after in zip(segments, segments[1:]):
        np.testing.assert_allclose(before.end_state, after.start_state)
    assert [s.type for s in segments] == ['baseline', 'step', 'baseline', 'step', 'baseline']
    np.testing.assert_allclose(segments[3].inputs, [drawn[(0, 3)][Q], drawn[(0, 3)]['sim_times']])
    feats = sampler.features
    assert [f.time_behaviour for f in feats['step']] == [INVARIANT, INVARIANT, SHIFTS]

    # the same realization through the ordinary cost path
    doc = _doc()
    doc['protocol_info']['pre_times'] = real['pre_times']
    doc['protocol_info']['sim_times'] = real['sim_times']
    doc['protocol_info']['params_to_change'] = real['params_to_change']
    path = os.path.join(temp_output_dir, 'realization_obs_data.json')
    with open(path, 'w') as f:
        json.dump(doc, f)
    ordinary = CVS0DParamID.init_from_dict(dict(
        _config(base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
                path))).param_id
    expected = observable_features(ordinary, theta)

    by_sub = {s.sub: s for s in segments}
    for idx, (sub_type, k) in sampler.item_map.items():
        seg = by_sub[int(pid.obs_info['subexperiment_idxs'][idx])]
        value = seg.features[k]
        if feats[sub_type][k].time_behaviour == SHIFTS:
            value += seg.start_time
        const_idx = pid.obs_info['const_idx_to_obs_idx'].index(idx)
        # the warm-up runs as its own segment here, so the solver restarts once more
        np.testing.assert_allclose(value, expected[const_idx], rtol=1e-5,
                                   err_msg=pid.obs_info['data_item_names'][idx])
