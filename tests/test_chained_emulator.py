"""The chained emulator (emulators/chained_emulator.py): one emulator per sub-experiment type,
chained through the states."""

import json
import os

import numpy as np
import pytest

from libcuflynx.emulators.chained_emulator import (CHAINED_FILE, ChainedEmulator,
                                                   _check_settings, _held_out_realizations,
                                                   chain_feature_ok, chain_validation,
                                                   is_chained_dir)
from libcuflynx.emulators.emulator_bundle import EmulatorBoundsError, EmulatorBundle
from libcuflynx.emulators.subexperiment_samples import TrainingSet
from libcuflynx.errors import CAInputError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS_OBS = os.path.join(ROOT, 'tests', 'test_inputs', 'Simple_ODE_Benchmark_steps_obs_data.json')


# --------------------------------------------------------------------------------------------
# a chain with known answers: one state s, theta = [a], started from s = a (pre_time)
#   type 'up':      input u; feature s + u; end state s + u
#   type 'hold':    no inputs or features; end state s
# --------------------------------------------------------------------------------------------

class _Exact:
    """predict(x) for a bundle whose scales are the identity."""

    def __init__(self, func):
        self.func = func

    def predict(self, x):
        return np.asarray([self.func(row) for row in np.asarray(x, float)])


def _bundle(func, x_labels, lo, hi, y_labels):
    n_x, n_y = len(x_labels), len(y_labels)
    meta = {'param_entry_labels': x_labels, 'param_mins': lo, 'param_maxs': hi,
            'feature_labels': y_labels, 'feature_r2': [1.0] * n_y,
            'x_scale': {'shift': [0.0] * n_x, 'span': [1.0] * n_x},
            'y_scale': {'shift': [0.0] * n_y, 'span': [1.0] * n_y},
            'fingerprint': {'inputs_sha256': 'x'}}
    return EmulatorBundle(_Exact(func), meta)


def _analytic_chain():
    up = _bundle(lambda x: [x[2] + x[1], x[2] + x[1]], ['a', 'u', 'start s'],
                 [0.0, 0.0, -50.0], [10.0, 5.0, 50.0], ['peak', 'end s'])
    hold = _bundle(lambda x: [x[1]], ['a', 'start s'], [0.0, -50.0], [10.0, 50.0], ['end s'])
    feature = {'operation': 'max', 'operands': ['a/s'], 'operation_kwargs': {},
               'time_behaviour': 'invariant', 'label': 'max(a/s)'}
    meta = {'param_entry_labels': ['a'], 'param_mins': [0.0], 'param_maxs': [10.0],
            'state_names': ['a/s'], 'all_state_names': ['a/s'], 'version': 1,
            'types': {'up': {'input_names': ['u'], 'features': [feature]},
                      'hold': {'input_names': [], 'features': []}},
            'type_dirs': {'up': 'types/0_up', 'hold': 'types/1_hold'},
            'fingerprint': {'inputs_sha256': 'x'}}
    return ChainedEmulator(meta, {'up': up, 'hold': hold})


@pytest.mark.unit
def test_a_chain_carries_the_states_from_one_type_to_the_next():
    chained = _analytic_chain()
    out = chained.run_experiment([2.0], [2.0], [('up', [1.0]), ('hold', []), ('up', [3.0])])
    assert [list(f) for f in out] == [[3.0], [], [6.0]]


@pytest.mark.unit
def test_an_unknown_type_or_a_state_outside_training_is_refused():
    chained = _analytic_chain()
    with pytest.raises(CAInputError, match=r"no emulator for sub-experiment type 'washout'"):
        chained.step('washout', [1.0], [], [0.0])
    with pytest.raises(EmulatorBoundsError, match=r"type 'up' emulator was given values "
                                                  r"outside .*: start s=60 outside \[-50, 50\]"):
        chained.step('up', [1.0], [1.0], [60.0])


@pytest.mark.unit
def test_a_saved_chain_reads_back_the_same(tmp_path, monkeypatch):
    # the analytic models are not picklable by every serialiser; joblib takes them
    chained = _analytic_chain()
    for bundle in chained.types.values():
        bundle.model = _ExactUp() if 'peak' in bundle.feature_labels else _ExactHold()
    chained.save(str(tmp_path))
    assert is_chained_dir(str(tmp_path))
    again = ChainedEmulator.load(str(tmp_path))
    out = again.run_experiment([2.0], [2.0], [('up', [1.0]), ('hold', []), ('up', [3.0])])
    assert [list(f) for f in out] == [[3.0], [], [6.0]]
    with open(tmp_path / CHAINED_FILE) as f:
        assert json.load(f)['type_dirs'] == {'up': 'types/0_up', 'hold': 'types/1_hold'}


class _ExactUp:
    def predict(self, x):
        x = np.asarray(x, float)
        return np.stack([x[:, 2] + x[:, 1]] * 2, axis=1)


class _ExactHold:
    def predict(self, x):
        return np.asarray(x, float)[:, 1:2]


@pytest.mark.unit
def test_chain_validation_compares_each_feature_along_held_out_realizations():
    chained = _analytic_chain()
    # realization 0: a = 2, up(1) -> 3, hold, up(3) -> 6; realization 1 is recorded wrong at
    # its second step, so only that point is off (by 1)
    chains = {0: (np.array([2.0]), [(np.array([2.0]),
                                     [('up', np.array([1.0]), np.array([3.0])),
                                      ('hold', np.zeros(0), np.zeros(0)),
                                      ('up', np.array([3.0]), np.array([6.0]))])]),
              1: (np.array([1.0]), [(np.array([1.0]),
                                     [('up', np.array([2.0]), np.array([3.0])),
                                      ('up', np.array([2.0]), np.array([6.0]))])])}
    ts = TrainingSet(['a/s'], None, None, {}, {}, {}, chains=chains)
    report, points = chain_validation(chained, ts, held={0, 1})
    (row,) = report['features']
    assert (row['type'], row['n'], row['max_abs_error']) == ('up', 4, 1.0)
    assert row['bias'] == pytest.approx(-0.25)
    assert list(points['position']) == [0, 2, 0, 1]
    assert report['num_clipped_steps'] == 0


@pytest.mark.unit
def test_a_feature_with_no_held_out_variance_is_judged_by_its_error():
    assert chain_feature_ok({'r2': 0.95}, 0.9) and not chain_feature_ok({'r2': 0.85}, 0.9)
    constant = {'r2': None, 'max_abs_error': 5e-4, 'mean_abs_true': 1.0}
    assert chain_feature_ok(constant, 0.9)
    assert not chain_feature_ok(dict(constant, max_abs_error=0.05), 0.9)
    assert not chain_feature_ok({'r2': None, 'max_abs_error': None}, 0.9)


@pytest.mark.unit
def test_a_state_that_does_not_vary_in_training_is_not_carried():
    """A state that is the same at every boundary up to rounding (a closed valve) would be
    rounding noise stretched to a full-size emulator input."""
    from libcuflynx.emulators.chained_emulator import _carry, carried_state_mask
    rng = np.random.default_rng(0)
    states = lambda n: np.column_stack([rng.uniform(1, 2, n),                 # varies
                                        1e-4 + 1e-17 * rng.standard_normal(n),  # rounding
                                        np.zeros(n)])                       # exactly 0
    x = np.hstack([rng.uniform(size=(6, 2)), states(6)])     # theta, then start states
    y = np.hstack([rng.uniform(size=(6, 1)), states(6)])     # a feature, then end states
    ts = TrainingSet(['a/s', 'a/valve', 'a/off'], states(4), None, {'up': x}, {'up': y}, {})
    mask = carried_state_mask(ts)
    assert mask.tolist() == [True, False, False]
    assert _carry(x, mask, 2).shape == (6, 3) and _carry(y, mask, 1).shape == (6, 2)
    np.testing.assert_array_equal(_carry(x, mask, 2)[:, 2], x[:, 2])


@pytest.mark.unit
def test_a_start_state_constant_over_a_type_is_padded_and_held():
    """A type that only ever starts from one value of a state (no input before the first
    sub-experiment, say) is padded by the state's spread over all of training, and a small
    error in the predicted value is replaced by that value."""
    from libcuflynx.emulators.chained_emulator import _state_bounds, held_start_states
    starts = np.column_stack([np.zeros(5), np.linspace(1.0, 3.0, 5)])
    spread = np.array([10.0, 4.0])
    lo, hi = _state_bounds(starts, spread)
    np.testing.assert_allclose(lo, [-1.0, 0.6])
    np.testing.assert_allclose(hi, [1.0, 3.4])
    assert held_start_states(starts, ['a/s', 'a/t'], spread) == {'a/s': 0.0}

    chained = _analytic_chain()
    chained.types['hold'] = _bundle(lambda x: [x[1]], ['a', 'start s'], [0.0, -1.0],
                                    [10.0, 1.0], ['end s'])
    chained.meta['held_start_states'] = {'hold': {'a/s': 0.0}}
    _, end = chained.step('hold', [1.0], [], [0.01])
    assert end.tolist() == [0.0]
    with pytest.raises(EmulatorBoundsError, match=r'start s=5 outside \[-1, 1\]'):
        chained.step('hold', [1.0], [], [5.0])


@pytest.mark.unit
def test_start_states_can_be_left_unchecked():
    """check_start_states false passes a start state outside training through, while a
    parameter or input outside its box is still refused."""
    chained = _analytic_chain()
    chained.check_start_states = False
    features, end = chained.step('up', [1.0], [1.0], [60.0])
    assert features.tolist() == [61.0] and end.tolist() == [61.0]
    with pytest.raises(EmulatorBoundsError, match=r'u=9 outside \[0, 5\]'):
        chained.step('up', [1.0], [9.0], [60.0])
    # clip moves the input back and leaves the state where it is
    features, _ = chained.step('up', [1.0], [9.0], [60.0], out_of_bounds='clip')
    assert features.tolist() == [65.0]


@pytest.mark.unit
def test_a_type_can_leave_out_its_start_states_and_pass_them_on():
    """start_states false: the type's emulator takes theta and its inputs only; end_states
    "start": its end states are its start states, not emulated; with neither features nor
    emulated end states there is no emulator at all."""
    chained = _analytic_chain()
    chained.meta['types']['fast'] = {'input_names': ['d'], 'features': [
        {'operation': 'mean', 'operands': ['a/s'], 'operation_kwargs': {},
         'time_behaviour': 'invariant', 'label': 'mean(a/s)'}],
        'start_states': False, 'end_states': 'start'}
    chained.types['fast'] = _bundle(lambda x: [x[0] * 10 + x[1]], ['a', 'd'], [0.0, 0.0],
                                    [10.0, 5.0], ['mean'])
    features, end = chained.step('fast', [2.0], [1.0], [7.0])
    assert features.tolist() == [21.0] and end.tolist() == [7.0]
    # the start state is not an input, so one far outside training is no concern of it
    features, end = chained.step('fast', [2.0], [1.0], [900.0])
    assert end.tolist() == [900.0]
    chained.meta['types']['carry'] = {'input_names': [], 'features': [],
                                      'start_states': True, 'end_states': 'start'}
    chained.types['carry'] = None
    out = chained.run_experiment([2.0], [4.0], [('fast', [1.0]), ('carry', []), ('up', [1.0])])
    assert [list(f) for f in out] == [[21.0], [], [5.0]]


@pytest.mark.unit
@pytest.mark.parametrize('settings, message', [
    ({'num_stages': 2}, r'num_stages: a chained emulator is trained in one stage'),
    ({'reuse_samples': True}, r'reuse_samples'),
    ({'include_prediction_items': True}, r'include_prediction_items'),
    ({'tuning_metric': 'cost'}, r"tuning_metric 'cost'"),
])
def test_settings_a_chained_emulator_cannot_honour_are_refused(settings, message):
    with pytest.raises(CAInputError, match=message):
        _check_settings(settings)
    _check_settings({'num_stages': 1, 'tuning_metric': 'r2', 'reuse_samples': False})


@pytest.mark.unit
def test_whole_realizations_are_held_out():
    held = _held_out_realizations(range(10), 0.2, seed=0)
    assert len(held) == 2 and held <= set(range(10))
    assert _held_out_realizations(range(10), 0.2, seed=0) == held
    assert len(_held_out_realizations(range(3), 0.9, seed=0)) == 1   # two left to fit
    with pytest.raises(CAInputError, match='at least 3'):
        _held_out_realizations(range(2), 0.2, seed=0)


# --------------------------------------------------------------------------------------------
# training on Simple_ODE_Benchmark through baseline and step sub-experiments
# (tests/test_inputs/Simple_ODE_Benchmark_steps_obs_data.json)
# --------------------------------------------------------------------------------------------

class _LeastSquares:
    def __init__(self, x, y):
        a = np.hstack([x, np.ones((len(x), 1))])
        self.coef, *_ = np.linalg.lstsq(a, y, rcond=None)

    def predict(self, x):
        x = np.asarray(x, float)
        return np.hstack([x, np.ones((len(x), 1))]) @ self.coef


def _least_squares_fit(x, y, space_filling=None, test_rows=None, cost_tuning=True):
    from libcuflynx.emulators.emulator_trainer import _validation_report
    x_scale, y_scale = EmulatorBundle.make_scale(x), EmulatorBundle.make_scale(y)
    xs = (x - np.asarray(x_scale['shift'])) / np.asarray(x_scale['span'])
    ys = (y - np.asarray(y_scale['shift'])) / np.asarray(y_scale['span'])
    test = np.asarray(test_rows, bool)
    model = _LeastSquares(xs[~test], ys[~test])
    return (model, _validation_report(model, xs[test], ys[test], x_scale, y_scale),
            'LeastSquaresStub', x_scale, y_scale)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.one_rank_task
def test_training_writes_a_chained_emulator_that_reads_back(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
        monkeypatch):
    """The whole training path with a least-squares stand-in for autoemulate: what is saved,
    and that it reads back."""
    from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from test_subexperiment_samples import _config

    config = _config(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, STEPS_OBS)
    emulator_dir = os.path.join(temp_output_dir, 'chained')
    config.update({'do_emulation': True,
                   'emulator_settings': {'emulator_dir': emulator_dir, 'num_train_samples': 8,
                                         'random_seed': 1, 'test_fraction': 0.25}})
    assert generate_with_new_architecture(False, config)
    trainer = EmulatorTrainer.init_from_dict(config)
    monkeypatch.setattr(trainer, 'fit', _least_squares_fit)
    monkeypatch.setattr('libcuflynx.emulators.emulator_trainer.require_autoemulate', lambda: None)

    chained = trainer.train()
    assert isinstance(chained, ChainedEmulator)
    meta = ChainedEmulator.load(emulator_dir).meta
    assert sorted(meta['type_dirs']) == ['baseline', 'step']
    assert 'first_type' not in meta and not os.path.isdir(os.path.join(emulator_dir, 'warmup'))
    assert meta['types']['step']['input_names'] == ['benchmark/q', 'sim_times']
    assert [f['time_behaviour'] for f in meta['types']['step']['features']] == \
        ['invariant', 'invariant', 'shifts']
    assert len(meta['design']['held_out_realizations']) == 2
    report = meta['chain_validation']
    assert report['num_realizations'] == 2
    # 2 types with 3 features each; per held-out realization 3 baselines and 2 steps
    assert len(report['features']) == 6
    assert {r['type']: r['n'] for r in report['features']} == {'baseline': 6, 'step': 4}
    points = np.load(os.path.join(emulator_dir, 'chain_validation.npz'))
    assert len(points['true']) == 2 * (3 + 2) * 3

    # the type emulators take theta, the type's inputs and the start states
    again = ChainedEmulator.load(emulator_dir)
    n_states = len(meta['state_names'])
    step = again.types['step']
    assert len(step.param_entry_labels) == 1 + 2 + n_states
    assert step.feature_labels[:3] == [f['label'] for f in meta['types']['step']['features']]
    # theta, inputs and states are bounded by the box, the ranges and what training saw
    assert step.param_mins[:3].tolist() == [0.5, 0.0, 0.5]

    # a whole-protocol emulator's folder is not overwritten by a chained one
    with open(os.path.join(temp_output_dir, 'emulator_metadata.json'), 'w') as f:
        f.write('{}')
    trainer.output_dir = temp_output_dir
    with pytest.raises(CAInputError, match='holds a whole-protocol emulator'):
        trainer.train()


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.one_rank_task
def test_a_chained_emulator_fitted_by_autoemulate(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir):
    """The real fit, end to end: the chain, run from the predicted states on held-out
    realizations, matches the model, and the saved emulator answers as the trained one did.
    The model's states are smooth and settle, which is what a chain carries well (see
    tutorial/docs/emulators.md for the states it does not)."""
    pytest.importorskip('autoemulate')
    from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from test_subexperiment_samples import _config

    config = _config(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, STEPS_OBS)
    emulator_dir = os.path.join(temp_output_dir, 'chained')
    config.update({'do_emulation': True,
                   'emulator_settings': {'emulator_dir': emulator_dir, 'num_train_samples': 60,
                                         'random_seed': 0, 'test_fraction': 0.2,
                                         'n_iter': 5, 'n_splits': 3}})
    assert generate_with_new_architecture(False, config)
    chained = EmulatorTrainer.init_from_dict(config).train()

    report = chained.meta['chain_validation']
    assert report['num_realizations'] == 12
    assert report['num_clipped_steps'] == 0
    per_realization = {'baseline': 3, 'step': 2}       # sub-experiments of each type
    for row in report['features']:
        assert row['n'] == 12 * per_realization[row['type']]
        # by R2, or by error for one that is the same throughout (y only decays in a
        # baseline, so its first peak is always the sub-experiment's end)
        assert chain_feature_ok(row, 0.9), row

    again = ChainedEmulator.load(emulator_dir)
    segments = [('baseline', []), ('step', [4.0, 2.0]), ('baseline', [])]
    start = again.carried(np.full(len(again.meta['all_state_names']), 0.5))
    for a, b in zip(chained.run_experiment([2.0], start, segments),
                    again.run_experiment([2.0], start, segments)):
        np.testing.assert_allclose(a, b, rtol=1e-6)
