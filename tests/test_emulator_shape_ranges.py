"""Shape ranges, shared inputs and per-type state settings of a chained emulator's training
protocol (utilities/subexperiment_types.py, emulators/subexperiment_samples.py,
emulators/obs_coverage.py, emulators/chained_emulator.py)."""

import copy
import json
import warnings

import numpy as np
import pytest

from libcuflynx.emulators.chained_emulator import _check_end_states
from libcuflynx.emulators.obs_coverage import range_problems
from libcuflynx.emulators.subexperiment_samples import (TrainingSet, draw_realization,
                                                        realization_rng,
                                                        subexperiment_types_from_protocol)
from libcuflynx.errors import CAInputError
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.schemas import OBS_DATA_SCHEMA, load_schema
from libcuflynx.utilities.subexperiment_types import subexperiment_inputs, type_input_names

pytestmark = pytest.mark.unit

U, V = 'a/u', 'a/v'


def _pulse(level, length):
    return {'events': [{'level': level, 'start': 0, 'length': length}]}


def _protocol(**changes):
    """rest (no states in, its start states passed on), then two pulse sub-experiments: u and v pulses of one
    shared length, u's level ranged, v's fixed."""
    p = {
        'pre_times': [2.0],
        'sim_times': [[1.0, 3.0, 2.5]],
        'subexperiment_types': [['rest', 'pulse', 'pulse']],
        'params_to_change': {U: [[0.0, 'u1', 'u2']], V: [[0.0, 'v1', 'v2']]},
        'protocol_shapes': {'u1': _pulse(2.0, 0.5), 'u2': _pulse(4.0, 0.8),
                            'v1': _pulse(1.0, 0.5), 'v2': _pulse(1.0, 0.8)},
        'emulator_ranges': {'pulse': {
            'sim_times': {'min': 0.5, 'max': 4.0},
            'inputs': {'pulse_length': {'min': 0.1, 'max': 1.0}},
            'params_to_change': {
                U: {'shape': {'level': {'min': 0.0, 'max': 6.0}, 'length': 'pulse_length'}},
                V: {'shape': {'length': 'pulse_length'}}}}},
        'emulator_types': {'rest': {'start_states': False, 'end_states': 'start'}},
    }
    p.update(changes)
    return {k: v for k, v in p.items() if v is not None}


def _doc(**changes):
    return {'protocol_info': _protocol(**changes),
            'data_items': [{'data_item_name': 'max', 'data_type': 'constant',
                            'unit': 'dimensionless', 'operands': ['a/s'], 'operation': 'max',
                            'value': 1.0, 'std': 0.1, 'experiment_idx': 0,
                            'subexperiment_idx': 1}]}


def _parse(doc):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ObsAndParamDataParser().parse_obs_data_json(obs_data_dict=copy.deepcopy(doc))


def test_the_inputs_of_a_type_and_where_they_are_read_from():
    p = _protocol()
    ranges = p['emulator_ranges']['pulse']
    assert type_input_names(ranges) == [f'{U}.level', 'pulse_length', 'sim_times']
    assert subexperiment_inputs(ranges, p, 0, 2) == (
        {f'{U}.level': 4.0, 'pulse_length': 0.8, 'sim_times': 2.5}, [])


@pytest.mark.parametrize('change, problem', [
    (lambda p: p['protocol_shapes'].__setitem__('v2', _pulse(1.0, 0.7)),
     r"input 'pulse_length' differs between \['a/u.length', 'a/v.length'\]: \[0.7, 0.8\]"),
    (lambda p: p['params_to_change'][U][0].__setitem__(2, 3.0),
     r"a/u is 3.0; a protocol_shapes name is ranged"),
    (lambda p: p['protocol_shapes'].__setitem__('u2', {'events': [
        {'level': 1, 'start': 0, 'length': 0.1}, {'level': 2, 'start': 1, 'length': 0.1}]}),
     r"a/u \('u2'\): it has 2 events; a ranged shape has one"),
])
def test_what_a_sub_experiment_gives_is_checked_against_the_form_training_drew(change, problem):
    p = _protocol()
    change(p)
    _, problems = subexperiment_inputs(p['emulator_ranges']['pulse'], p, 0, 2)
    assert any(__import__('re').search(problem, x) for x in problems), problems


def test_the_schema_and_the_reader_accept_shape_ranges_and_type_settings():
    jsonschema = pytest.importorskip('jsonschema')
    doc = _doc()
    assert jsonschema.Draft202012Validator(load_schema(OBS_DATA_SCHEMA)).is_valid(doc)
    parsed = _parse(doc)['protocol_info']
    assert parsed['emulator_types'] == {'rest': {'start_states': False, 'end_states': 'start'}}


@pytest.mark.parametrize('change, message', [
    (lambda r: r[U]['shape'].__setitem__('length', 'duration'),
     r"shape\['length'\]: 'duration' is not an entry of 'pulse'.inputs"),
    (lambda r: r.pop(V),
     None),       # pulse_length still set by u: allowed
    (lambda r: (r[U]['shape'].pop('length'), r.pop(V)),
     r"'pulse'.inputs \['pulse_length'\]: set by no shape field"),
    (lambda r: r.__setitem__(U, {'min': 0.0, 'max': 6.0}),
     r"a trace or shape name, not a number, at sub-experiment\(s\) \[\(0, 1\), \(0, 2\)\]"),
])
def test_the_reader_refuses_a_shape_range_it_cannot_draw(change, message):
    doc = _doc()
    change(doc['protocol_info']['emulator_ranges']['pulse']['params_to_change'])
    if message is None:
        _parse(doc)
        return
    with pytest.raises(CAInputError, match=message):
        _parse(doc)


@pytest.mark.parametrize('settings, message', [
    ({'pulse': {'start_states': False}},
     r"'pulse'.start_states false: it is at sub-experiment\(s\) \[\(0, 1\), \(0, 2\)\]"),
    ({'rest': {'end_states': 'kept'}}, None),        # the schema refuses it first
    ({'sleep': {'start_states': False}}, r"'sleep' labels no sub-experiment"),
])
def test_the_reader_refuses_type_settings_it_cannot_honour(settings, message):
    doc = _doc(emulator_types=settings)
    with pytest.raises((CAInputError, ValueError), match=message or 'kept'):
        _parse(doc)


def test_a_drawn_shape_is_given_to_the_solver_as_a_trace():
    p = _protocol()
    real, drawn = draw_realization(p, realization_rng(0, 1))
    for s in (1, 2):
        d = drawn[(0, s)]
        assert set(d) == {f'{U}.level', 'pulse_length', 'sim_times'}
        u = real['protocol_traces'][real['params_to_change'][U][0][s]]
        v = real['protocol_traces'][real['params_to_change'][V][0][s]]
        assert u['t'][-1] == pytest.approx(d['sim_times'])
        assert max(u['values']) == pytest.approx(d[f'{U}.level'])
        assert max(v['values']) == pytest.approx(1.0)          # v's level is not ranged
        # both pulses end at the one drawn length
        for trace in (u, v):
            on = [t for t, x in zip(trace['t'], trace['values']) if x > 0]
            assert max(on) == pytest.approx(min(d['pulse_length'], d['sim_times']))
    assert p['params_to_change'][U] == [[0.0, 'u1', 'u2']]     # the protocol is unchanged


def test_unranged_shapes_are_compared_by_content_not_name():
    p = _protocol()
    p['emulator_ranges']['pulse']['params_to_change'].pop(V)
    p['protocol_shapes']['v2'] = _pulse(1.0, 0.5)         # same as v1 under another name
    types = subexperiment_types_from_protocol(p, {})
    assert types['pulse'].fixed_params[V] == {'shape': {
        'type': 'pacing', 'baseline': 0.0,
        'events': [{'level': 1.0, 'start': 0.0, 'length': 0.5, 'period': 0.0,
                    'multiplier': 0}]}}
    assert not types['rest'].start_states and types['rest'].end_states == 'start'
    p['protocol_shapes']['v2'] = _pulse(2.0, 0.5)
    with pytest.raises(CAInputError, match=r"'pulse': a/v differs between its sub-experiments"):
        subexperiment_types_from_protocol(p, {})
    # a ranged shape's unranged fields must agree too
    p = _protocol()
    p['protocol_shapes']['u2'] = {'events': [{'level': 4.0, 'start': 0.2, 'length': 0.8}]}
    with pytest.raises(CAInputError, match=r"a/u's shapes differ in fields that are not ranged"):
        subexperiment_types_from_protocol(p, {})


def test_the_coverage_check_reads_shape_fields_and_shared_inputs():
    ranges = _protocol()['emulator_ranges']
    assert range_problems(ranges, _protocol()) == []
    p = _protocol()
    p['protocol_shapes']['u2'] = _pulse(7.0, 0.8)
    p['protocol_shapes']['v1'] = _pulse(1.0, 2.0)
    p['protocol_shapes']['u1'] = _pulse(2.0, 2.0)
    problems = range_problems(ranges, p)
    assert "[0][1] pulse: pulse_length 2 outside 0.1-1.0" in problems
    assert "[0][2] pulse: a/u.level 7 outside 0.0-6.0" in problems


def test_a_type_said_to_end_where_it_starts_must_do_so():
    names = ['a/s', 'a/t']
    start = np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0]])
    x = np.hstack([np.zeros((3, 1)), start])
    meta = {'rest': {'end_states': 'start'}}
    ts = TrainingSet(names, None, None, {'rest': x}, {'rest': start.copy()}, {})
    spread = np.array([2.0, 2.0])
    _check_end_states(ts, meta, np.array([True, True]), spread)
    drifting = start.copy()
    drifting[:, 1] += 0.1
    ts.y['rest'] = drifting
    with pytest.raises(CAInputError, match=r"end_state_rtol \(0.10%\)[\s\S]*"
                                           r"'rest': a/t changes by up to 5.00% of its range"):
        _check_end_states(ts, meta, np.array([True, True]), spread)
    _check_end_states(ts, meta, np.array([True, True]), spread, rtol=0.06)   # allowed
