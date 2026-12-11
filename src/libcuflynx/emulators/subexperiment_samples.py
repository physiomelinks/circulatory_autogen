"""Training samples for a chained emulator: one emulator per sub-experiment type.

A protocol whose sub-experiments are labelled (``protocol_info.subexperiment_types``) is
emulated as a chain: the model is run through ``pre_time`` (:func:`run_pre_time`), and each
sub-experiment's emulator, picked by its type, maps

    (theta, its ranged inputs, states at its start)
        -> (its type's features, states at its end)

so one trained set of emulators serves any protocol made of the same types, however the
sub-experiments are grouped into experiments.

Training data come from *realizations*: copies of the training protocol with every
``emulator_ranges`` value drawn at random, each run once through the real model at a random
theta. A ranged shape field is drawn like a number, and the drawn shape is given to the
solver as a trace. Every sub-experiment of a realization is one sample for its type, and its
start states are whatever the model reached, so no ranges are needed for the states.

A type's features are the distinct (operation, operands, operation_kwargs) of the weighted
constant data_items on sub-experiments of that type. A feature that uses the ``time``
operand is recorded in time from the start of its sub-experiment; each one is checked to be
either unchanged by a shift in time (``max``) or shifted with it (``first_peak_time``), so it
can be put back on the calibration's clock when used.
"""

import copy
import json
from dataclasses import dataclass, field

import numpy as np

from libcuflynx.errors import CAInputError
from libcuflynx.parsers.PrimitiveParsers import expand_modifier_param_vals
from libcuflynx.utilities.obs_data_helpers import obs_item_names
from libcuflynx.utilities.protocol_shapes import expand_shape
from libcuflynx.utilities.subexperiment_types import (draw_shape, emulator_type_settings,
                                                      fixed_value, is_shape_range,
                                                      same_fixed_value, shape_fields,
                                                      shape_template, subexperiment_type_list,
                                                      type_input_names, _named_shape)

TIME_OPERAND = 'time'
SHIFTS = 'shifts'          # feature moves with time, learned from the sub-experiment start
INVARIANT = 'invariant'    # feature doesn't depend on where time starts


@dataclass
class TypeFeature:
    """One feature of a sub-experiment type."""
    operation: str
    operands: tuple
    kwargs: dict
    time_behaviour: str = None   # SHIFTS or INVARIANT once seen; INVARIANT without time

    @property
    def key(self):
        return (self.operation, self.operands, json.dumps(self.kwargs, sort_keys=True))

    @property
    def label(self):
        args = ', '.join(self.operands)
        kw = ', '.join(f'{k}={v}' for k, v in sorted(self.kwargs.items()))
        return f"{self.operation}({args}{', ' if kw else ''}{kw})"

    @property
    def uses_time(self):
        return TIME_OPERAND in self.operands


@dataclass
class SubexperimentType:
    """A type's features and what training varies for it."""
    name: str
    features: list = field(default_factory=list)
    ranges: dict = field(default_factory=dict)              # its emulator_ranges entry
    ranged_params: list = field(default_factory=list)      # params_to_change ranged as numbers
    shape_params: dict = field(default_factory=dict)       # name -> (fields, template shape)
    ranged_duration: bool = False
    ranged_pre_time: bool = False      # only on a type that starts experiments
    fixed_params: dict = field(default_factory=dict)        # name -> value, same in every sub
    fixed_duration: float = None
    start_states: bool = True          # emulator_types: whether its emulator takes them
    end_states: str = 'emulated'       # or 'start': passed on unchanged

    @property
    def input_names(self):
        return type_input_names(self.ranges)


def _kwargs(raw):
    return dict(raw) if isinstance(raw, dict) else {}


def type_features(obs_info, protocol_info):
    """{type: [TypeFeature]} and {data_item index: (type, feature index)}.

    Only weighted data_items count; each must be a constant on a typed sub-experiment and
    must not be built from another data_item.
    """
    types = protocol_info.get('subexperiment_types')
    if not types:
        raise CAInputError('a chained emulator needs protocol_info.subexperiment_types')
    names = list(obs_item_names(obs_info))
    known = set(names)
    weights = _item_weights(obs_info)
    features, item_map, errors = {}, {}, []
    for idx, name in enumerate(names):
        if weights[idx] == 0:
            continue
        exp = int(obs_info['experiment_idxs'][idx])
        sub = int(obs_info['subexperiment_idxs'][idx])
        sub_type = types[exp][sub]
        where = f"data_item '{name}' (experiment {exp}, sub-experiment {sub})"
        if obs_info['data_types'][idx] != 'constant':
            errors.append(f"  {where} is a {obs_info['data_types'][idx]}; an emulator "
                          f"predicts constants only")
            continue
        if sub_type is None:
            errors.append(f"  {where} is on an untyped sub-experiment")
            continue
        operation = obs_info['operations'][idx]
        if operation is None:
            errors.append(f"  {where} has no operation")
            continue
        kwargs = _kwargs(obs_info['operation_kwargs'][idx])
        refs = sorted(v for v in kwargs.values() if isinstance(v, str) and v in known)
        if refs:
            errors.append(f"  {where} is built from data_item(s) {refs}; a sub-experiment "
                          f"emulator predicts each sub-experiment on its own")
            continue
        feat = TypeFeature(operation, tuple(obs_info['operands'][idx]), kwargs)
        type_feats = features.setdefault(sub_type, [])
        keys = [f.key for f in type_feats]
        if feat.key not in keys:
            if not feat.uses_time:
                feat.time_behaviour = INVARIANT
            type_feats.append(feat)
            keys.append(feat.key)
        item_map[idx] = (sub_type, keys.index(feat.key))
    if errors:
        raise CAInputError('these data_items cannot be emulated per sub-experiment type:\n'
                           + '\n'.join(errors))
    return features, item_map


def _item_weights(obs_info):
    """Each data_item's weight, by data_item index (0 when it has none)."""
    out = np.zeros(len(obs_info['data_types']))
    for vec_key, idx_key in (('weight_const_vec', 'const_idx_to_obs_idx'),
                             ('weight_series_vec', 'series_idx_to_obs_idx'),
                             ('weight_amp_vec', 'freq_idx_to_obs_idx')):
        for k, obs_idx in enumerate(obs_info.get(idx_key) or []):
            out[obs_idx] = float(np.asarray(obs_info[vec_key]).reshape(-1)[k])
    return out


def subexperiment_types_from_protocol(protocol_info, features):
    """{type: SubexperimentType} for the training protocol, checking that it can be
    trained over: every value without a range (a ranged shape's unranged fields included) is
    the same in every sub-experiment of its type."""
    ranges = protocol_info.get('emulator_ranges') or {}
    sim_times = protocol_info['sim_times']
    ptc = protocol_info.get('params_to_change') or {}
    errors = []
    out = {}
    slots = subexperiment_type_list(protocol_info)
    for name in dict.fromkeys(t for _, _, t in slots if t is not None):
        subs = [(e, s) for e, s, t in slots if t == name]
        type_ranges = ranges.get(name) or {}
        st = SubexperimentType(name, features=features.get(name, []), ranges=type_ranges)
        st.start_states, st.end_states = emulator_type_settings(protocol_info, name)
        ranged = type_ranges.get('params_to_change') or {}
        st.ranged_params = [p for p, r in ranged.items() if not is_shape_range(r)]
        st.ranged_duration = type_ranges.get('sim_times') is not None
        st.ranged_pre_time = type_ranges.get('pre_times') is not None
        if not st.ranged_duration:
            durations = sorted({float(sim_times[e][s]) for e, s in subs})
            if len(durations) > 1:
                errors.append(f"  '{name}': sim_times differ ({durations}) but have no "
                              f"range; give '{name}' a sim_times range")
            st.fixed_duration = durations[0]
        for param, rng in ranged.items():
            if not is_shape_range(rng):
                continue
            fields = shape_fields(rng)
            templates = []
            for e, s in subs:
                template = shape_template(_named_shape(protocol_info, ptc[param][e][s]), fields)
                if template not in templates:
                    templates.append(template)
            if len(templates) > 1:
                errors.append(f"  '{name}': {param}'s shapes differ in fields that are not "
                              f"ranged ({templates})")
            st.shape_params[param] = (fields, templates[0])
        for param, rows in ptc.items():
            if param in ranged:
                continue
            values = []
            for e, s in subs:
                value = fixed_value(protocol_info, rows[e][s])
                if not any(same_fixed_value(value, v) for v in values):
                    values.append(value)
            if len(values) > 1:
                errors.append(f"  '{name}': {param} differs between its sub-experiments "
                              f"({values}) but has no range")
            st.fixed_params[param] = values[0]
        out[name] = st
    untyped = [(e, s) for e, s, t in slots if t is None]
    if untyped:
        errors.append(f'  sub-experiment(s) {untyped} have no type; a chain steps through '
                      f'every sub-experiment, so each needs one (a type with no data_items '
                      f'just carries the states on)')
    for e, row in enumerate(protocol_info.get('subexperiment_types') or []):
        if any(isinstance(rows[e][0], str) for rows in ptc.values()):
            errors.append(f'  experiment {e}: sub-experiment 0 uses a trace or shape, which '
                          f'pre_time would also run; use a number there')
    if errors:
        raise CAInputError('the training protocol cannot be used for a chained emulator:\n'
                           + '\n'.join(errors))
    return out


def draw_realization(protocol_info, rng, types=None):
    """A copy of protocol_info with every emulator_ranges value drawn uniformly, and the
    drawn values by (exp, sub): {name: value} keyed by the type's input names ('sim_times'
    for a sim_times value, '<param>.<field>' for a shape field, each shared input by name)
    and, on an experiment's first sub-experiment, 'pre_times' for its pre_time. A drawn
    shape is expanded into ``protocol_traces`` under a name of its own, which its
    params_to_change entry then names."""
    if types is None:
        types = subexperiment_types_from_protocol(protocol_info, {})
    ranges = protocol_info.get('emulator_ranges') or {}
    out = copy.deepcopy({k: protocol_info[k] for k in ('pre_times', 'sim_times',
                                                        'params_to_change')})
    out['params_to_change'] = out['params_to_change'] or {}
    out['protocol_traces'] = {}
    drawn = {}
    for e, s, sub_type in subexperiment_type_list(protocol_info):
        type_ranges = ranges.get(sub_type) or {}
        values = {}
        if type_ranges.get('sim_times') is not None:
            d = type_ranges['sim_times']
            values['sim_times'] = float(rng.uniform(d['min'], d['max']))
            out['sim_times'][e][s] = values['sim_times']
        if s == 0 and type_ranges.get('pre_times') is not None:
            p = type_ranges['pre_times']
            values['pre_times'] = float(rng.uniform(p['min'], p['max']))
            out['pre_times'][e] = values['pre_times']
        for name, rng_ in (type_ranges.get('inputs') or {}).items():
            values[name] = float(rng.uniform(rng_['min'], rng_['max']))
        st = types.get(sub_type)
        for name, rng_ in (type_ranges.get('params_to_change') or {}).items():
            if not is_shape_range(rng_):
                values[name] = float(rng.uniform(rng_['min'], rng_['max']))
                out['params_to_change'][name][e][s] = values[name]
                continue
            fields, template = st.shape_params[name]
            shape, field_values = draw_shape(template, fields, values, rng)
            for f, v in field_values.items():
                if not isinstance(fields[f], str):
                    values[f'{name}.{f}'] = v
            trace = f'__emulator_{name}_{e}_{s}'
            duration = shape.get('duration', out['sim_times'][e][s])
            out['protocol_traces'][trace] = expand_shape(shape, duration, name=trace)
            out['params_to_change'][name][e][s] = trace
        drawn[(e, s)] = values
    return out, drawn


def run_pre_time(helper, param_names, param_values, ptc_names, first_values, pre_time):
    """Run the model through pre_time from its initial values, at these parameter values and
    with the params_to_change values of an experiment's first sub-experiment, as a
    calibration's first run does; returns False when the solver fails. The helper is left
    at the start of that sub-experiment."""
    helper.set_param_vals(param_names, param_values)
    helper.reset_states()
    if pre_time > 0:
        helper.update_times(helper.dt, 0.0, float(pre_time), 0.0)
        if ptc_names:
            helper.set_param_vals(list(ptc_names), list(first_values), change_states=True)
        return bool(helper.run())
    if ptc_names:
        helper.set_param_vals(list(ptc_names), list(first_values), change_states=True)
    return True


@dataclass
class SegmentSample:
    """One sub-experiment of one realization."""
    exp: int
    sub: int
    type: str
    inputs: np.ndarray          # the type's input_names, in order
    start_state: np.ndarray
    end_state: np.ndarray
    features: np.ndarray        # the type's features, time-valued ones from the sub start
    start_time: float           # its start on the calibration clock (see protocol_clock_start)


@dataclass
class WarmupSample:
    """The states after one experiment's pre_time."""
    exp: int
    end_state: np.ndarray


class SubexperimentSampler:
    """Runs realizations through the real model and cuts them into samples.

    ``pid`` is a ParamID on the real solver, built with the training obs_data.
    """

    def __init__(self, pid):
        helper = pid.sim_helper
        if getattr(helper, 'emulates_features', False):
            raise CAInputError('the sub-experiment samples must come from the real solver, '
                               'not an emulator')
        if not (hasattr(helper, 'get_state_names') and hasattr(helper, 'get_state_values')):
            raise CAInputError(
                f'a chained emulator records the model states between sub-experiments, '
                f'which the {type(helper).__name__} solver helper does not provide yet. '
                f'Train it with CVODE_myokit (cellml) or solve_ivp (python).')
        self.pid = pid
        self.helper = helper
        self.protocol_info = pid.protocol_info
        self.features, self.item_map = type_features(pid.obs_info, self.protocol_info)
        self.types = subexperiment_types_from_protocol(self.protocol_info, self.features)
        if any(st.shape_params for st in self.types.values()) and \
                getattr(helper, 'protocol_info', None) is None:
            raise CAInputError(f'a ranged shape is given to the solver as a trace, which the '
                               f'{type(helper).__name__} solver helper does not take')
        self.state_names = list(helper.get_state_names())

    # ------------------------------------------------------------------ running

    def run(self, theta, realization, drawn):
        """(samples of the states after pre_time, segment samples) of one realization at theta, or None when a
        simulation fails."""
        helper = self.helper
        names = self.pid.param_id_info['param_names']
        values = expand_modifier_param_vals(self.pid.param_id_info, np.asarray(theta, float))
        ptc = realization['params_to_change']
        types = self.protocol_info['subexperiment_types']
        drawn_traces = realization.get('protocol_traces') or {}
        known = helper.protocol_info.setdefault('protocol_traces', {}) if drawn_traces else {}
        known.update(drawn_traces)
        warmups, segments = [], []
        try:
            for e, row in enumerate(realization['sim_times']):
                sub_values = lambda s: [ptc[k][e][s] for k in ptc]
                if not run_pre_time(helper, names, values, list(ptc), sub_values(0) if ptc else [],
                                    float(realization['pre_times'][e])):
                    return None
                warmups.append(WarmupSample(e, helper.get_state_values().copy()))
                current = float(realization['pre_times'][e])
                for s, sim_time in enumerate(row):
                    helper.update_times(helper.dt, current, float(sim_time), 0.0)
                    if ptc and s > 0:
                        helper.set_param_vals(list(ptc), sub_values(s), change_states=False)
                    start = helper.get_state_values().copy()
                    if not helper.run():
                        return None
                    current += float(sim_time)
                    sub_type = types[e][s]
                    if sub_type is None:
                        continue
                    st = self.types[sub_type]
                    segments.append(SegmentSample(e, s, sub_type, self._inputs(st, drawn[(e, s)]),
                                                  start, helper.get_state_values().copy(),
                                                  self._features(st),
                                                  protocol_clock_start(row, s)))
                helper.reset_and_clear()
        except CAInputError:
            raise
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            print(f'[emulator] a realization failed: {exc}')
            try:
                helper.reset_and_clear()
            except Exception:
                pass
            return None
        finally:
            for trace in drawn_traces:
                known.pop(trace, None)
        return warmups, segments

    @staticmethod
    def _inputs(st, drawn):
        return np.asarray([drawn[name] for name in st.input_names], dtype=float)

    def _features(self, st):
        """The type's features on the segment just run, time-valued ones from its start."""
        if not st.features:
            return np.zeros(0)
        results = self.helper.get_results([list(f.operands) for f in st.features])
        out = np.empty(len(st.features))
        for k, (feat, operands) in enumerate(zip(st.features, results)):
            func = self.pid.operation_funcs_dict[feat.operation]
            arrays = [np.asarray(a, dtype=float) for a in operands]
            if not feat.uses_time:
                out[k] = float(func(*arrays, **feat.kwargs))
                continue
            t_idx = feat.operands.index(TIME_OPERAND)
            t0 = float(arrays[t_idx][0])
            local = list(arrays)
            for i, name in enumerate(feat.operands):
                if name == TIME_OPERAND:
                    local[i] = arrays[i] - t0
            f_abs = float(func(*arrays, **feat.kwargs))
            f_local = float(func(*local, **feat.kwargs))
            self._classify(feat, f_abs, f_local, t0)
            out[k] = f_local
        return out

    @staticmethod
    def _classify(feat, f_abs, f_local, t0):
        """Check the feature is unchanged by, or shifts with, the segment's start time."""
        tol = 1e-9 * max(1.0, abs(f_abs), abs(t0))
        diff = f_abs - f_local
        invariant = abs(diff) <= tol
        shifts = abs(diff - t0) <= tol
        if invariant and shifts:      # t0 == 0 tells the two apart nowhere
            return
        seen = INVARIANT if invariant else SHIFTS if shifts else None
        if seen is None or (feat.time_behaviour not in (None, seen)):
            raise CAInputError(
                f'feature {feat.label} changes with the time its sub-experiment starts at, '
                f'but neither stays the same nor moves with it (at a start of {t0}: '
                f'{f_abs} on the protocol clock, {f_local} from the sub-experiment start). '
                f'A sub-experiment emulator needs one of the two.')
        feat.time_behaviour = seen


@dataclass
class TrainingSet:
    """The samples of many realizations, as one table per type.

    Rows of a type's ``x`` are [theta, the type's inputs, start states] and of its ``y``
    [the type's features, end states]; ``warmup_y`` holds the states after each pre_time.
    ``*realization`` gives each row's realization, so held-out rows can be whole
    realizations.
    """
    state_names: list
    warmup_y: np.ndarray
    warmup_realization: np.ndarray
    x: dict
    y: dict
    realization: dict
    num_failed: int = 0
    # {realization: (theta, [(states after pre_time, [(type, inputs, features), ...]) per
    # experiment])} -- each realization in order, so a chain can be run through it again
    chains: dict = field(default_factory=dict)


def collect_training_set(sampler, design, seed, comm=None):
    """One realization per row of ``design`` (theta), split across MPI ranks in contiguous
    blocks. Every rank draws realization i from the same generator, so no broadcast is
    needed. Returns the TrainingSet on rank 0 and None elsewhere. A realization whose
    simulation fails is dropped, never filled in."""
    design = np.asarray(design, dtype=float)
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    n = len(design)
    per, extra = divmod(n, size)
    start = rank * per + min(rank, extra)
    end = start + per + (1 if rank < extra else 0)
    local = []
    for i in range(start, end):
        try:
            real, drawn = draw_realization(sampler.protocol_info, realization_rng(seed, i),
                                           sampler.types)
        except CAInputError:
            raise
        except ValueError as exc:            # a drawn shape that fires nothing, say
            print(f'[emulator] realization {i} cannot be drawn: {exc}')
            continue
        out = sampler.run(design[i], real, drawn)
        if out is None or not is_finite_sample(*out):
            print(f'[emulator] realization {i} failed; dropping it')
            continue
        local.append((i, out))
    gathered = comm.gather(local, root=0) if comm is not None else [local]
    if rank != 0:
        return None
    rows = sorted((r for chunk in gathered for r in chunk), key=lambda r: r[0])
    if not rows:
        raise RuntimeError('every training realization failed; no emulator can be fitted. '
                           'Check that the model runs at the params_for_id bounds and over '
                           'the emulator_ranges.')
    wy, wr = [], []
    x, y, r = {}, {}, {}
    chains = {}
    for i, (warmups, segments) in rows:
        theta = design[i]
        chains[i] = (theta, [(w.end_state, [(seg.type, seg.inputs, seg.features)
                                            for seg in segments if seg.exp == w.exp])
                             for w in warmups])
        for w in warmups:
            wy.append(w.end_state)
            wr.append(i)
        for seg in segments:
            x.setdefault(seg.type, []).append(
                np.concatenate([theta, seg.inputs, seg.start_state]))
            y.setdefault(seg.type, []).append(np.concatenate([seg.features, seg.end_state]))
            r.setdefault(seg.type, []).append(i)
    as_arr = lambda d: {k: np.asarray(v, dtype=float) for k, v in d.items()}
    return TrainingSet(list(sampler.state_names), np.asarray(wy, float),
                       np.asarray(wr, int), as_arr(x), as_arr(y),
                       {k: np.asarray(v, int) for k, v in r.items()}, n - len(rows), chains)


def protocol_clock_start(sim_times_row, sub):
    """Where sub-experiment ``sub`` starts on a calibration's clock, which starts after
    pre_time (#557): the sum of the earlier sub-experiments' durations. A time-valued
    feature learned from the sub-experiment start is put back on that clock by adding it."""
    return float(sum(float(t) for t in sim_times_row[:sub]))


def realization_rng(seed, index):
    """The generator for realization ``index``: the same on every MPI rank."""
    return np.random.default_rng([int(seed), int(index)])


def is_finite_sample(warmups, segments):
    arrays = [w.end_state for w in warmups]
    for seg in segments:
        arrays += [seg.start_state, seg.end_state, seg.features]
    return all(np.all(np.isfinite(a)) for a in arrays)


__all__ = ['TypeFeature', 'SubexperimentType', 'SegmentSample', 'WarmupSample',
           'TrainingSet', 'collect_training_set',
           'SubexperimentSampler', 'type_features', 'subexperiment_types_from_protocol',
           'draw_realization', 'run_pre_time', 'protocol_clock_start', 'realization_rng',
           'is_finite_sample', 'SHIFTS', 'INVARIANT']
