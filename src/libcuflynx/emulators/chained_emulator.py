"""A chained emulator: one emulator per sub-experiment type, chained through the states.

Trained from an obs_data whose protocol labels its sub-experiments
(``protocol_info.subexperiment_types``; see ``utilities/subexperiment_types.py`` and
``emulators/subexperiment_samples.py``). It holds

per type: (theta, the type's inputs, start states) -> (its features, end states), an
ordinary :class:`EmulatorBundle` in its own folder::

    <emulator_dir>/chained_emulator.json
    <emulator_dir>/types/<n>_<type>/

A type set in ``protocol_info.emulator_types`` can leave its start states out of its inputs,
and pass its start states on as its end states instead of emulating them.

Any protocol made of the trained types is emulated by running the model through pre_time
(the start states of each experiment's first sub-experiment, exact and cheap) and then the
type emulators in order, each from the previous one's end states. Whole realizations are
held out of every fit and run through the chain afterwards (chain validation), so the
reported error includes what builds up along a chain.

Time-valued features are predicted from the start of their sub-experiment;
:func:`subexperiment_samples.protocol_clock_start` puts them back on a calibration's clock.
"""

import hashlib
import json
import os
import re

import numpy as np

from libcuflynx.emulators.emulator_bundle import (METADATA_FILE, EmulatorBoundsError,
                                                  EmulatorBundle, EmulatorQualityError,
                                                  model_content_digest)
from libcuflynx.emulators.obs_coverage import check_obs_data_coverage
from libcuflynx.emulators.subexperiment_samples import (SHIFTS, SubexperimentSampler,
                                                        collect_training_set)
from libcuflynx.errors import CAInputError
from libcuflynx.utilities.subexperiment_types import (fixed_value, same_fixed_value,
                                                      subexperiment_inputs,
                                                      type_input_range)

CHAINED_FILE = 'chained_emulator.json'
CHAIN_VALIDATION_FILE = 'chain_validation.npz'
TYPES_DIR = 'types'
CHAINED_VERSION = 1
#: States are bounded by what training saw, widened on each side by this fraction of the
#: state's spread over all of training: a chain's states are predictions, and a hair outside
#: the training range is not an extrapolation worth refusing.
STATE_MARGIN = 0.1

#: A state whose spread over training is at most this fraction of its size is not carried
#: through the chain: it is a constant (a closed valve at every boundary, say) up to rounding,
#: and as an input it would be rounding noise stretched to a full-size input.
CONSTANT_STATE_RTOL = 1e-6

#: A type with end_states "start" must end where it starts, to this fraction of each state's
#: spread over training.
END_STATE_RTOL = 1e-3

#: emulator_settings a chained emulator cannot honour, with the reason.
UNSUPPORTED_SETTINGS = {
    'num_stages': 'a chained emulator is trained in one stage',
    'reuse_samples': 'a chained emulator cannot refit saved samples yet',
    'include_prediction_items': 'a chained emulator predicts data_item features only',
}


def is_chained_protocol(protocol_info):
    """Whether an obs_data's protocol asks for a chained emulator."""
    return bool((protocol_info or {}).get('subexperiment_types'))


def is_chained_dir(directory):
    return os.path.isfile(os.path.join(directory, CHAINED_FILE))


def emulator_kind(directory):
    """'chained', 'whole_protocol' or None for what ``directory`` holds. A folder holding
    both is refused: which one a run would use is not something to guess."""
    chained = is_chained_dir(directory)
    whole = os.path.isfile(os.path.join(directory, METADATA_FILE))
    if chained and whole:
        raise CAInputError(f'{directory} holds a chained emulator ({CHAINED_FILE}) and a '
                           f'whole-protocol one ({METADATA_FILE}); keep each in its own '
                           f'emulator_dir')
    return 'chained' if chained else 'whole_protocol' if whole else None


def _check_settings(settings):
    errors = []
    for name, reason in UNSUPPORTED_SETTINGS.items():
        value = settings.get(name)
        if name == 'num_stages' and value in (None, 1):
            continue
        if value:
            errors.append(f'  {name}: {reason}')
    tuning = str(settings.get('tuning_metric') or 'r2').strip().lower()
    if tuning not in ('r2', 'default', ''):
        errors.append(f"  tuning_metric '{tuning}': the cost metric is built from the "
                      f"calibration's features, not the types' features; use r2")
    if errors:
        raise CAInputError('the obs_data labels sub-experiment types, so a chained emulator '
                           'is trained, and these emulator_settings do not apply to one:\n'
                           + '\n'.join(errors))


# ---------------------------------------------------------------------------- the emulator

class ChainedEmulator:
    """The type emulators with what is needed to chain and check them."""

    def __init__(self, meta, types):
        self.meta = meta
        self.types = types                       # {type name: EmulatorBundle or None}
        self.state_names = list(meta['state_names'])
        all_names = list(meta.get('all_state_names') or self.state_names)
        self._carried = [all_names.index(n) for n in self.state_names]
        self.param_entry_labels = list(meta['param_entry_labels'])
        self.param_mins = np.asarray(meta['param_mins'], dtype=float)
        self.param_maxs = np.asarray(meta['param_maxs'], dtype=float)
        # emulator_settings.check_start_states: false leaves the start states unchecked
        self.check_start_states = True

    def type_info(self, sub_type):
        return self.meta['types'][sub_type]

    def num_features(self, sub_type):
        return len(self.type_info(sub_type)['features'])

    def carried(self, model_states):
        """The carried states, from a vector of all the model's states."""
        return np.asarray(model_states, float)[self._carried]

    # ---------------------------------------------------------------- predict

    def step(self, sub_type, theta, inputs, state, out_of_bounds='error'):
        """(features from the sub-experiment start, end states) of one sub-experiment,
        from its carried start states."""
        if sub_type not in self.types:
            raise CAInputError(f"no emulator for sub-experiment type '{sub_type}'; this "
                               f"chained emulator has {sorted(self.types)}")
        info = self.type_info(sub_type)
        takes_states = info.get('start_states', True)
        passes_states = info.get('end_states', 'emulated') == 'start'
        state = np.asarray(state, float)
        n = self.num_features(sub_type)
        bundle = self.types[sub_type]
        if bundle is None:                       # nothing to emulate: no features, states on
            return np.zeros(0), state
        parts = [np.asarray(theta, float), np.asarray(inputs, float)]
        if takes_states:
            parts.append(state)
        x = np.concatenate(parts)
        unchecked = 0
        if takes_states:
            x = self._hold_start_states(sub_type, x)
            unchecked = 0 if self.check_start_states else len(self.state_names)
        y = _predict(bundle, x, out_of_bounds, f"type '{sub_type}'", unchecked)
        return y[:n], (state if passes_states else y[n:])

    def _hold_start_states(self, sub_type, x):
        """x with each start state that was constant over the type's training set to that
        constant, when it is within the bounds. The type emulator learned nothing from it, so
        a predicted value that differs by a small error would only add noise."""
        held = (self.meta.get('held_start_states') or {}).get(sub_type) or {}
        if not held:
            return x
        bundle = self.types[sub_type]
        first = len(x) - len(self.state_names)
        x = x.copy()
        for name, value in held.items():
            i = first + self.state_names.index(name)
            if bundle.param_mins[i] <= x[i] <= bundle.param_maxs[i]:
                x[i] = value
        return x

    def run_experiment(self, theta, start_state, segments, out_of_bounds='error'):
        """Each segment's features for one experiment: ``segments`` [(type, inputs)] in order
        from the carried states after pre_time, states carried from one to the next."""
        state = np.asarray(start_state, float)
        out = []
        for sub_type, inputs in segments:
            features, state = self.step(sub_type, theta, inputs, state, out_of_bounds)
            out.append(features)
        return out

    # ---------------------------------------------------------------- persistence

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        for sub_type, bundle in self.types.items():
            if bundle is not None:
                bundle.save(os.path.join(directory, self.meta['type_dirs'][sub_type]))
        # written last, so a folder holding it holds a complete emulator
        with open(os.path.join(directory, CHAINED_FILE), 'w') as file:
            json.dump(self.meta, file, indent=2, default=str)
        return directory

    @classmethod
    def load(cls, directory):
        path = os.path.join(directory, CHAINED_FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f'no chained emulator in {directory} ({CHAINED_FILE} is '
                                    f'missing)')
        with open(path) as file:
            meta = json.load(file)
        types = {t: EmulatorBundle.load(os.path.join(directory, d)) if d else None
                 for t, d in meta['type_dirs'].items()}
        return cls(meta, types)


def _predict(bundle, x, out_of_bounds, what, unchecked=0):
    try:
        return bundle.predict(x, out_of_bounds=out_of_bounds, unchecked=unchecked)
    except EmulatorBoundsError as error:
        detail = str(error).split(': ', 1)[-1].split('. Retrain')[0]
        raise EmulatorBoundsError(
            f'the {what} emulator was given values outside what it was trained over '
            f'(the params_for_id box, the emulator_ranges, and the states training reached '
            f'plus a margin): {detail}. Widen the params_for_id bounds or emulator_ranges and '
            f'retrain, or set emulator_settings.out_of_bounds to "warn" or "clip" (or '
            f'check_start_states to false, for the start states only).') from None


# ---------------------------------------------------------------------------- training

def _type_dir(index, name):
    return os.path.join(TYPES_DIR, f'{index}_' + re.sub(r'[^A-Za-z0-9_.-]+', '_', name))


def _range_bounds(protocol_info, sub_type, names):
    ranges = (protocol_info.get('emulator_ranges') or {}).get(sub_type) or {}
    lo, hi = [], []
    for name in names:
        rng = type_input_range(ranges, name)
        lo.append(float(rng['min']))
        hi.append(float(rng['max']))
    return lo, hi


def _state_bounds(states, spread):
    """Bounds of a type's start states: what the type saw, padded by a fraction of each
    state's spread over all of training (a type can see a state at one value only)."""
    states = np.asarray(states, dtype=float)
    lo, hi = states.min(axis=0), states.max(axis=0)
    spread = np.asarray(spread, dtype=float)
    pad = STATE_MARGIN * np.where(spread > 0, spread, np.maximum(np.abs(hi), 1e-12))
    return list(lo - pad), list(hi + pad)


def held_start_states(start_states, names, spread):
    """{state: value} of the start states that are constant over a type's training, up to
    CONSTANT_STATE_RTOL of their spread over all of training."""
    start_states = np.asarray(start_states, dtype=float)
    width = start_states.max(axis=0) - start_states.min(axis=0)
    return {name: float(start_states[:, j].mean()) for j, name in enumerate(names)
            if width[j] <= CONSTANT_STATE_RTOL * spread[j]}


def _all_state_values(ts):
    """Every state value training recorded: after pre_time, and at the start and end of
    every sub-experiment."""
    n_states = len(ts.state_names)
    blocks = [np.asarray(ts.warmup_y, float).reshape(-1, n_states)]
    for name, x in ts.x.items():
        blocks.append(np.asarray(x, float)[:, -n_states:])
        blocks.append(np.asarray(ts.y[name], float)[:, -n_states:])
    return np.vstack(blocks)


def state_spread(ts):
    """Each state's range over everything training recorded."""
    values = _all_state_values(ts)
    return values.max(axis=0) - values.min(axis=0)


def carried_state_mask(ts):
    """Which states vary in training (True) and so are carried through the chain."""
    values = _all_state_values(ts)
    return state_spread(ts) > CONSTANT_STATE_RTOL * np.abs(values).max(axis=0)


def _carry(arr, mask, n_before):
    """The first n_before columns, then the carried states among the rest."""
    arr = np.asarray(arr, float)
    return np.hstack([arr[:, :n_before], arr[:, n_before:][:, mask]])


def _worst_state_error(validation, spread, n_features):
    """The end state with the largest held-out RMSE as a fraction of the state's range over
    all of training (``spread``, carried states only).

    Not R2: a state that is the same in every held-out row (a valve closed at every boundary
    there, a state fixed during pre_time) has no held-out variance, and its R2 is then an
    arbitrarily large negative number however small the error."""
    rmse = np.asarray(validation['rmse'], float)[n_features:]
    if rmse.size == 0:
        return 'n/a'
    spread = np.asarray(spread, float)
    rel = np.where(spread > 0, rmse / np.where(spread > 0, spread, 1.0), np.nan)
    if np.all(np.isnan(rel)):
        return 'n/a'
    return f'{np.nanmax(rel):.2%} of its range'


def _held_out_realizations(indices, test_fraction, seed):
    """Whole realizations kept out of every fit: at least one, and at least two left."""
    indices = np.asarray(sorted(indices))
    n_test = int(round(test_fraction * len(indices)))
    n_test = max(1, min(n_test, len(indices) - 2))
    if len(indices) < 3:
        raise CAInputError(f'only {len(indices)} realization(s) ran; a chained emulator needs '
                           f'at least 3 (raise num_train_samples)')
    return set(np.random.default_rng(seed).permutation(indices)[:n_test].tolist())


def _component_meta(trainer, x_labels, lo, hi, y_labels, fit_out, fp, component):
    from libcuflynx.emulators.emulator_trainer import _jsonable_settings
    _model, validation, model_name, x_scale, y_scale = fit_out
    return {
        'component': component,
        'param_entry_labels': list(x_labels),
        'param_mins': [float(v) for v in lo],
        'param_maxs': [float(v) for v in hi],
        'feature_labels': list(y_labels),
        'feature_r2': [float(v) for v in validation['r2']],
        'feature_rmse': [float(v) for v in validation['rmse']],
        'feature_mae': [float(v) for v in validation['mae']],
        'feature_bias': [float(v) for v in validation['bias']],
        'feature_max_abs_error': [float(v) for v in validation['max_abs_error']],
        'feature_nrmse': [float(v) for v in validation['nrmse']],
        'x_scale': x_scale,
        'y_scale': y_scale,
        'model_name': model_name,
        'settings': _jsonable_settings(trainer.settings),
        'fingerprint': fp,
    }


def chained_fingerprint(core, model_path=None):
    """Digest of what the chained emulator means: the parameter box, the types (inputs,
    ranges, fixed values, features, state settings) and the model's content."""
    blob = json.dumps(core, sort_keys=True, default=str).encode('utf-8')
    digest = {'inputs_sha256': hashlib.sha256(blob).hexdigest()}
    if model_path and os.path.isfile(model_path):
        digest['model_content_sha256'] = model_content_digest(model_path)
    return digest


def _types_meta(sampler, protocol_info):
    out = {}
    for name, st in sampler.types.items():
        lo, hi = _range_bounds(protocol_info, name, st.input_names)
        out[name] = {
            'input_names': st.input_names,
            'input_mins': lo,
            'input_maxs': hi,
            'ranges': st.ranges,
            'start_states': st.start_states,
            'end_states': st.end_states,
            'fixed_params': st.fixed_params,
            'fixed_duration': st.fixed_duration,
            'features': [{'operation': f.operation, 'operands': list(f.operands),
                          'operation_kwargs': f.kwargs, 'time_behaviour': f.time_behaviour,
                          'label': f.label} for f in st.features],
        }
    return out


def _check_end_states(ts, types_meta, mask, spread, rtol=END_STATE_RTOL):
    """Refuse a type with end_states "start" whose end states differ from its start states."""
    errors = []
    n_states = len(ts.state_names)
    for name, info in types_meta.items():
        if info['end_states'] != 'start' or name not in ts.x:
            continue
        start = np.asarray(ts.x[name], float)[:, -n_states:][:, mask]
        end = np.asarray(ts.y[name], float)[:, -n_states:][:, mask]
        rel = np.max(np.abs(end - start), axis=0) / np.where(spread > 0, spread, 1.0)
        worst = int(np.argmax(rel))
        if rel[worst] > rtol:
            states = [s for s, keep in zip(ts.state_names, mask) if keep]
            errors.append(f"  '{name}': {states[worst]} changes by up to {rel[worst]:.2%} of its "
                          f"range over training")
    if errors:
        raise CAInputError(f'emulator_types sets end_states "start", but these types drift '
                           f'more than end_state_rtol ({rtol:.2%}) over a sub-experiment (not '
                           f'at steady state; a longer pre_time may settle them):\n'
                           + '\n'.join(errors)
                           + '\nSet end_states to "emulated" for them, or raise '
                             'emulator_settings.end_state_rtol.')


def train_chained(trainer):
    """Simulate realizations, fit the type emulators, run chain validation and save.
    Returns the ChainedEmulator on rank 0, None elsewhere."""
    from libcuflynx.emulators.emulator_trainer import (ModelProgress, _jsonable_names,
                                                       _param_labels, _provenance)
    pid = trainer.pid
    _check_settings(trainer.settings)
    out_dir = trainer.output_directory()
    if os.path.isfile(os.path.join(out_dir, METADATA_FILE)) and not is_chained_dir(out_dir):
        raise CAInputError(f'{out_dir} holds a whole-protocol emulator; give the chained one '
                           f'its own emulator_dir')
    sampler = SubexperimentSampler(pid)
    protocol_info = pid.protocol_info
    if trainer.obs_data_dir and trainer._setting('check_obs_data_coverage', True):
        # refuse now, not after training, when an obs_data has values outside the ranges
        check_obs_data_coverage(protocol_info.get('emulator_ranges') or {},
                                trainer.obs_data_dir, exclude=[trainer.training_obs_path],
                                comm=trainer.comm)
    n = trainer.num_train_samples
    seed = int(trainer._setting('random_seed', 0))
    design = trainer.design(n)
    if trainer.rank == 0:
        print(f'[emulator] chained emulator for types {sorted(sampler.types)}: '
              f'{n} realizations across {trainer.num_procs} rank(s)')
    progress = trainer.progress
    if progress is not None:
        progress.phase('sampling_1', n, name='sampling', stage=1,
                       method=str(trainer._setting('sample_type', 'sobol')))
    ts = collect_training_set(sampler, design, seed, trainer.comm)
    if trainer.rank != 0:
        return None
    if progress is not None:
        progress.advance('sampling_1', done=n, failed=ts.num_failed, force=True)

    held = _held_out_realizations(ts.chains, float(trainer._setting('test_fraction', 0.2)), seed)
    theta_labels = [str(v) for v in _param_labels(pid)]
    p_lo = [float(v) for v in pid.param_id_info['param_mins']]
    p_hi = [float(v) for v in pid.param_id_info['param_maxs']]
    mask = carried_state_mask(ts)
    spread = state_spread(ts)[mask]
    all_states = list(ts.state_names)
    states = [s for s, keep in zip(all_states, mask) if keep]
    fixed_states = {s: float(np.mean(ts.warmup_y[:, i]))
                    for i, (s, keep) in enumerate(zip(all_states, mask)) if not keep}
    if fixed_states:
        print(f'[emulator] {len(fixed_states)} of {len(all_states)} states do not vary in '
              f'training and are held constant, not carried: {sorted(fixed_states)}')
    types_meta = _types_meta(sampler, protocol_info)
    _check_end_states(ts, types_meta, mask, spread,
                      float(trainer._setting('end_state_rtol', END_STATE_RTOL)))
    core = {'param_entry_labels': theta_labels, 'param_mins': p_lo, 'param_maxs': p_hi,
            'state_names': states, 'all_state_names': all_states, 'types': types_meta}
    fp = chained_fingerprint(core, pid.model_path)

    def fit(x, y, rows, component, n_features=0):
        trainer.model_progress = ModelProgress(progress) if progress is not None else None
        out = trainer.fit(x, y, test_rows=np.isin(rows, list(held)), cost_tuning=False)
        if trainer.model_progress is not None:
            trainer.model_progress.close(out[2], np.nanmean(out[1]['r2']), 'r2')
        r2 = np.asarray(out[1]['r2'], float)[:n_features]
        worst_r2 = 'n/a' if r2.size == 0 or np.all(np.isnan(r2)) else f'{np.nanmin(r2):.4f}'
        print(f'[emulator] {component}: {out[2]}, held-out R2 worst feature {worst_r2}, '
              f'worst end state error {_worst_state_error(out[1], spread, n_features)}')
        return out

    bundles, type_dirs, held_starts = {}, {}, {}
    settings_meta = None
    for index, name in enumerate(sorted(types_meta)):
        info = types_meta[name]
        if name not in ts.x:
            raise CAInputError(f"no training samples for type '{name}'")
        n_in = len(theta_labels) + len(info['input_names'])
        n_feat = len(info['features'])
        x = _carry(ts.x[name], mask, n_in)
        y = _carry(ts.y[name], mask, n_feat)
        x_labels = theta_labels + info['input_names']
        lo, hi = p_lo + info['input_mins'], p_hi + info['input_maxs']
        if info['start_states']:
            s_lo, s_hi = _state_bounds(x[:, n_in:], spread)
            held_starts[name] = held_start_states(x[:, n_in:], states, spread)
            x_labels, lo, hi = x_labels + [f'start {s}' for s in states], lo + s_lo, hi + s_hi
        else:
            x = x[:, :n_in]
        y_labels = [f['label'] for f in info['features']]
        if info['end_states'] == 'emulated':
            y_labels += [f'end {s}' for s in states]
        else:
            y = y[:, :n_feat]
        if not y_labels:
            print(f"[emulator] type '{name}': no features and end states passed on, so "
                  f"nothing to fit")
            bundles[name], type_dirs[name] = None, None
            continue
        out = fit(x, y, ts.realization[name], f"type '{name}'", n_feat)
        bundles[name] = EmulatorBundle(out[0], _component_meta(
            trainer, x_labels, lo, hi, y_labels, out, fp, f'type:{name}'),
            x_train=x, y_train=y, validation=out[1])
        settings_meta = settings_meta or bundles[name].meta['settings']
        type_dirs[name] = _type_dir(index, name)

    meta = dict(core)
    meta.update({
        'kind': 'chained',
        'version': CHAINED_VERSION,
        'fixed_states': fixed_states,
        'held_start_states': {k: v for k, v in held_starts.items() if v},
        'type_dirs': type_dirs,
        'param_names': _jsonable_names(pid.param_id_info['param_names']),
        'has_modifiers': bool(pid.param_id_info.get('modifiers')),
        'param_defaults': trainer._baseline_snapshot(),
        'fingerprint': fp,
        'design': {'num_realizations': int(n), 'num_failed': int(ts.num_failed),
                   'held_out_realizations': sorted(int(i) for i in held),
                   'sample_type': trainer._setting('sample_type', 'sobol'),
                   'log_scale_params': bool(trainer._setting('log_scale_params', False)),
                   'random_seed': seed},
        'settings': settings_meta,
        'provenance': _provenance(pid),
    })
    chained = ChainedEmulator(meta, bundles)
    report, points = chain_validation(chained, ts, held)
    meta['chain_validation'] = report
    chained.save(out_dir)
    np.savez(os.path.join(out_dir, CHAIN_VALIDATION_FILE), **points)
    print(f'[emulator] saved to {out_dir}')
    _print_chain_report(report)
    if trainer.study_inp is not None:
        from libcuflynx.utilities import cuflynx_study
        cuflynx_study.update_study(trainer.study_inp, emulator=out_dir)
    return chained


# ---------------------------------------------------------------------------- validation

def chain_validation(chained, training_set, held):
    """The chain against the real model on held-out realizations, per type feature.

    A start state a hair outside training is clipped (and counted), so one stray state does
    not void the whole check; the count says how often that happened."""
    rows = {k: [] for k in ('realization', 'experiment', 'position', 'type', 'feature',
                            'true', 'pred')}
    clipped = 0
    for i in sorted(held):
        theta, experiments = training_set.chains[i]
        for e, (pre_state, segments) in enumerate(experiments):
            state = chained.carried(pre_state)
            for pos, (sub_type, inputs, truth) in enumerate(segments):
                bundle = chained.types[sub_type]
                parts = [theta, inputs] + ([state] if chained.type_info(sub_type).get(
                    'start_states', True) else [])
                x = np.concatenate(parts)
                if bundle is not None and (np.any(x < bundle.param_mins) or
                                           np.any(x > bundle.param_maxs)):
                    clipped += 1
                features, state = chained.step(sub_type, theta, inputs, state,
                                               out_of_bounds='clip')
                for k, (t, p) in enumerate(zip(truth, features)):
                    for key, value in (('realization', i), ('experiment', e),
                                       ('position', pos), ('type', sub_type),
                                       ('feature', k), ('true', t), ('pred', p)):
                        rows[key].append(value)
    points = {k: np.asarray(v) for k, v in rows.items()}
    stats = []
    for sub_type in sorted(chained.types):
        for k, feat in enumerate(chained.type_info(sub_type)['features']):
            mask = (points['type'] == sub_type) & (points['feature'] == k) \
                if len(points['type']) else np.zeros(0, bool)
            stats.append(dict(type=sub_type, feature=feat['label'],
                              **_error_stats(points['true'][mask], points['pred'][mask])))
    report = {'num_realizations': len(held), 'num_clipped_steps': int(clipped),
              'features': stats}
    return report, points


def _error_stats(truth, pred):
    truth, pred = np.asarray(truth, float), np.asarray(pred, float)
    if truth.size == 0:
        return {'n': 0, 'r2': None, 'rmse': None, 'mae': None, 'bias': None,
                'max_abs_error': None, 'mean_abs_true': None}
    err = pred - truth
    total = float(np.sum((truth - truth.mean()) ** 2))
    # a feature that varies only by rounding has no R2 to speak of: judged by its error
    varies = np.sqrt(total / truth.size) > 1e-9 * float(np.max(np.abs(truth)))
    return {'n': int(truth.size),
            'r2': 1.0 - float(np.sum(err ** 2)) / total if varies else None,
            'rmse': float(np.sqrt(np.mean(err ** 2))),
            'mae': float(np.mean(np.abs(err))),
            'bias': float(np.mean(err)),
            'max_abs_error': float(np.max(np.abs(err))),
            'mean_abs_true': float(np.mean(np.abs(truth)))}


#: A feature with the same value in every held-out sub-experiment has no R2; it passes when
#: the chain predicts it within this fraction of its size.
CONSTANT_FEATURE_RTOL = 1e-3


def chain_feature_ok(row, min_r2):
    """Whether a chain-validation row passes min_r2: by R2, or, for a feature that does not
    vary over the held-out data, by its largest error relative to its size."""
    r2 = row.get('r2')
    if r2 is not None:
        return bool(np.isfinite(r2) and r2 >= float(min_r2))
    err, size = row.get('max_abs_error'), row.get('mean_abs_true')
    if err is None or size is None:
        return False
    return err <= CONSTANT_FEATURE_RTOL * max(size, 1e-300)


def _print_chain_report(report):
    print(f'[emulator] chain validation on {report["num_realizations"]} held-out '
          f'realization(s) ({report["num_clipped_steps"]} step(s) started outside the '
          f'training states):')
    for row in report['features']:
        if row['r2'] is not None:
            print(f'    R2 {row["r2"]:8.4f}   {row["type"]}: {row["feature"]}')
        elif row.get('max_abs_error') is not None:
            print(f'    constant, max error {row["max_abs_error"]:.3g} '
                  f'(size {row["mean_abs_true"]:.3g})   {row["type"]}: {row["feature"]}')
        else:
            print(f'    no held-out data   {row["type"]}: {row["feature"]}')


__all__ = ['ChainedEmulator', 'train_chained', 'chain_validation', 'is_chained_protocol',
           'is_chained_dir', 'chained_fingerprint', 'CHAINED_FILE', 'ChainPlan',
           'ChainedBundleView', 'check_chained_matches', 'emulator_kind', 'chain_feature_ok']


# ---------------------------------------------------------------------------- use

def _feature_key(operation, operands, kwargs):
    return (operation, tuple(operands), json.dumps(dict(kwargs or {}), sort_keys=True))


def _close(a, b):
    return np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12)


class ChainPlan:
    """A calibration's protocol mapped onto a chained emulator's types.

    Built once per obs_data, before the first evaluation, and refuses everything the
    emulator cannot answer for: an untyped or unknown sub-experiment, a value fixed in
    training that differs here, an input that is not of the form training drew it in, a
    type without start states anywhere but first, a data_item whose definition is not one of
    its type's features, or a chain-validation R2 below min_r2 for a feature the calibration
    reads. Each experiment's start states come from running the model through its pre_time
    (``start_states(theta, pre_time, first_values)``, given to :meth:`evaluate`).
    """

    def __init__(self, chained, obs_info, protocol_info, min_r2=None):
        from libcuflynx.emulators.subexperiment_samples import protocol_clock_start
        from libcuflynx.utilities.obs_data_helpers import obs_item_names
        self.chained = chained
        meta = chained.meta
        types = protocol_info.get('subexperiment_types')
        sim_times = protocol_info['sim_times']
        pre_times = protocol_info['pre_times']
        ptc = protocol_info.get('params_to_change') or {}
        names = list(obs_item_names(obs_info))
        weights = _const_weights(obs_info)
        errors = []
        if not types:
            raise CAInputError('use_emulator is set with a chained emulator, so the obs_data '
                               'needs protocol_info.subexperiment_types, labelled with the '
                               f'trained types {sorted(meta["types"])}')

        # the experiments a weighted data_item reads
        wanted = sorted({int(obs_info['experiment_idxs'][obs_idx])
                         for k, obs_idx in enumerate(obs_info['const_idx_to_obs_idx'])
                         if weights[k] != 0})
        trained_ptc = set()
        for info in meta['types'].values():
            trained_ptc |= set((info['ranges'].get('params_to_change') or {})) | \
                set(info['fixed_params'])
        missing_ptc = sorted(trained_ptc - set(ptc))
        extra_ptc = sorted(set(ptc) - trained_ptc)
        if missing_ptc:
            errors.append(f'  params_to_change has no {missing_ptc}, which training set in '
                          f'every sub-experiment; give them their values here')
        if extra_ptc:
            errors.append(f'  params_to_change has {extra_ptc}, which training never changed')
        self.ptc_names = sorted(ptc)

        self.experiments = {}
        for e in wanted:
            row = types[e]
            first_values = [ptc[k][e][0] for k in self.ptc_names]
            if any(isinstance(v, str) for v in first_values):
                errors.append(f'  experiment {e}: sub-experiment 0 uses a trace or shape, which '
                              f'pre_time would also run; use a number there')
            segments = []
            starts = [protocol_clock_start(sim_times[e], s) for s in range(len(row))]
            for s, sub_type in enumerate(row):
                where = f'experiment {e}, sub-experiment {s}'
                if sub_type is None or sub_type not in meta['types']:
                    errors.append(f"  {where}: type {sub_type!r} is not one of the trained "
                                  f"types {sorted(meta['types'])}")
                    continue
                info = meta['types'][sub_type]
                if not info.get('start_states', True) and s > 0:
                    errors.append(f"  {where}: '{sub_type}' was trained without start states, "
                                  f"so it can only start an experiment")
                if info['fixed_duration'] is not None and not _close(sim_times[e][s],
                                                                     info['fixed_duration']):
                    errors.append(f"  {where}: sim_times {sim_times[e][s]} but '{sub_type}' "
                                  f"was trained for {info['fixed_duration']} only")
                for name, value in info['fixed_params'].items():
                    if name not in ptc:
                        continue
                    here = fixed_value(protocol_info, ptc[name][e][s])
                    if not same_fixed_value(here, value):
                        errors.append(f"  {where}: {name} is {ptc[name][e][s]!r} but "
                                      f"'{sub_type}' was trained with {value} only")
                values, problems = subexperiment_inputs(info['ranges'], protocol_info, e, s)
                errors += [f"  {where} ('{sub_type}'): {p}" for p in problems]
                inputs = [values.get(name, float('nan')) for name in info['input_names']]
                segments.append((sub_type, inputs))
            self.experiments[e] = (float(pre_times[e]), first_values, segments, starts)

        # each data_item -> (experiment, position, feature, time shift)
        self.slots = []
        self.needed = set()
        for k, obs_idx in enumerate(obs_info['const_idx_to_obs_idx']):
            e = int(obs_info['experiment_idxs'][obs_idx])
            s = int(obs_info['subexperiment_idxs'][obs_idx])
            if weights[k] == 0 or e not in self.experiments:
                self.slots.append(None)
                continue
            sub_type = types[e][s]
            info = meta['types'].get(sub_type) if sub_type else None
            if info is None:
                self.slots.append(None)
                continue
            key = _feature_key(obs_info['operations'][obs_idx], obs_info['operands'][obs_idx],
                               obs_info['operation_kwargs'][obs_idx]
                               if isinstance(obs_info['operation_kwargs'][obs_idx], dict) else {})
            keys = [_feature_key(f['operation'], f['operands'], f['operation_kwargs'])
                    for f in info['features']]
            if key not in keys:
                errors.append(f"  data_item '{names[obs_idx]}' ({sub_type}): "
                              f"{key[0]}({', '.join(key[1])}) with kwargs {key[2]} is not one "
                              f"of the trained '{sub_type}' features "
                              f"{[f['label'] for f in info['features']]}")
                self.slots.append(None)
                continue
            f_idx = keys.index(key)
            feat = info['features'][f_idx]
            start = self.experiments[e][3][s]
            shift = 0.0
            if feat['time_behaviour'] == SHIFTS:
                shift = start
            elif feat['time_behaviour'] is None and 'time' in feat['operands'] and start != 0:
                errors.append(f"  data_item '{names[obs_idx]}': training never saw "
                              f"'{feat['label']}' away from time 0, so it is not known how "
                              f"it moves with the start time")
            self.slots.append((e, s, f_idx, shift))
            self.needed.add((sub_type, feat['label']))

        if min_r2 is not None:
            rows = {(r['type'], r['feature']): r
                    for r in (meta.get('chain_validation') or {}).get('features', [])}
            for need in sorted(self.needed):
                row = rows.get(need)
                if row is None:
                    errors.append(f"  '{need[0]}': {need[1]} has no chain-validation result")
                elif not chain_feature_ok(row, min_r2):
                    if row.get('r2') is not None:
                        errors.append(f"  chain-validation R2 of '{need[0]}': {need[1]} is "
                                      f"{round(row['r2'], 4)}, below min_r2 {min_r2}")
                    else:
                        errors.append(f"  '{need[0]}': {need[1]} is the same in every held-out "
                                      f"sub-experiment, and the chain misses it by up to "
                                      f"{row.get('max_abs_error')}")
        if errors:
            raise CAInputError('the chained emulator cannot answer for this obs_data:\n'
                               + '\n'.join(errors))

    def evaluate(self, theta, start_states, out_of_bounds='error'):
        """Each const data_item's feature (const_idx_to_obs_idx order); 0 for one the
        calibration does not weight. ``start_states(theta, pre_time, first_values)`` gives the
        model's states after pre_time; experiments with the same pre_time and first values
        share one run."""
        cache = {}
        per_exp = {}
        for e, (pre_time, first_values, segments, _) in self.experiments.items():
            key = (pre_time, tuple(first_values))
            if key not in cache:
                cache[key] = self.chained.carried(start_states(theta, pre_time, first_values))
            per_exp[e] = self.chained.run_experiment(theta, cache[key], segments, out_of_bounds)
        out = np.zeros(len(self.slots))
        for k, slot in enumerate(self.slots):
            if slot is not None:
                e, s, f_idx, shift = slot
                out[k] = per_exp[e][s][f_idx] + shift
        return out


def _const_weights(obs_info):
    return [float(w) for w in np.asarray(obs_info.get('weight_const_vec', []),
                                         dtype=float).reshape(-1)]


class ChainedBundleView:
    """What the emulator helper and its callers read from ``helper.bundle``, for a chained
    emulator. Calibration configures it through :class:`ChainPlan`; a caller that would check
    it as a whole-protocol emulator (Sobol SA) is refused."""

    def __init__(self, chained):
        self.chained = chained
        self.meta = chained.meta
        self.param_entry_labels = list(chained.param_entry_labels)
        self.feature_labels = []
        self.prediction_feature_labels = []
        self.data_feature_labels = []

    def _refuse(self, *args, **kwargs):
        raise CAInputError('this is a chained emulator (one emulator per sub-experiment type). '
                           'It can be used for calibration (param id and MCMC); Sobol '
                           'sensitivity analysis and the other uses need a whole-protocol '
                           'emulator for now.')

    check_matches = check_quality = predict = _refuse

    def use_time_setting(self, name, default, run_settings=None):
        """As EmulatorBundle.use_time_setting: the run's value, else training's, else default."""
        if name in (run_settings or {}):
            return run_settings[name]
        return ((self.meta or {}).get('settings') or {}).get(name, default)


def check_chained_matches(chained, param_id_info, model_path=None):
    """Refuse a chained emulator trained for another parameter set, parameter box or model,
    as EmulatorBundle.check_matches does for a whole-protocol one."""
    from libcuflynx.parsers.PrimitiveParsers import param_entry_labels
    meta = chained.meta
    live = [str(v) for v in param_entry_labels(param_id_info)]
    if live != list(meta['param_entry_labels']):
        raise EmulatorQualityError(
            f'chained emulator was trained for parameters {meta["param_entry_labels"]} but '
            f'this run calibrates {live}. Retrain the emulator.')
    for key in ('param_mins', 'param_maxs'):
        value = [float(v) for v in param_id_info[key]]
        if not np.allclose(value, meta[key], rtol=1e-12):
            raise EmulatorQualityError(
                f'chained emulator is stale: {key} has changed since it was trained '
                f'({meta[key]} -> {value}). Retrain it with do_emulation: true, or point '
                f'emulator_dir at the right one.')
    trained = (meta.get('fingerprint') or {}).get('model_content_sha256')
    if trained and model_path and os.path.isfile(model_path):
        live_sha = model_content_digest(model_path)
        if live_sha != trained:
            raise EmulatorQualityError(
                f'chained emulator is stale: model_content_sha256 has changed since it was '
                f'trained ({trained[:12]}... -> {live_sha[:12]}...). The model {model_path} '
                f'differs. Retrain it with do_emulation: true, or point emulator_dir at the '
                f'right one.')
