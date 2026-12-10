"""protocol_info.subexperiment_types and emulator_ranges: what the reader and the schema
accept and refuse (utilities/subexperiment_types.py)."""

import copy
import warnings

import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.schemas import OBS_DATA_SCHEMA, load_schema
from libcuflynx.utilities.obs_data_helpers import ObsDataCreator
from libcuflynx.utilities.subexperiment_types import (subexperiment_type_list,
                                                      subexperiments_of_type)

pytestmark = pytest.mark.unit

jsonschema = pytest.importorskip("jsonschema")

# Simple_ODE_Benchmark (dx/dt = -x + p, dy/dt = -3y + q) through baseline, step and washout:
# q is the step's input
Q = "benchmark/q"


def _protocol(**changes):
    protocol = {
        "pre_times": [2.0, 2.0],
        "sim_times": [[1.0, 2.0, 1.5], [1.0, 3.0, 1.5]],
        "subexperiment_types": [["baseline", "step", "washout"],
                                ["baseline", "step", "washout"]],
        "params_to_change": {Q: [[1.0, 3.0, 1.0], [1.0, 5.0, 1.0]]},
        "emulator_ranges": {
            "step": {"sim_times": {"min": 0.5, "max": 3.5},
                     "params_to_change": {Q: {"min": 0.0, "max": 6.0}}},
            "washout": {"sim_times": {"min": 1.0, "max": 3.0}},
        },
    }
    protocol.update(changes)
    return {k: v for k, v in protocol.items() if v is not None}


def _doc(**changes):
    return {"protocol_info": _protocol(**changes),
            "data_items": [{"data_item_name": "max y", "data_type": "constant",
                            "unit": "dimensionless", "operands": ["benchmark/y"],
                            "operation": "max", "value": 1.0, "std": 0.1, "experiment_idx": 0,
                            "subexperiment_idx": 2}]}


def _parse(doc):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ObsAndParamDataParser().parse_obs_data_json(obs_data_dict=copy.deepcopy(doc))


def _schema_ok(doc):
    return jsonschema.Draft202012Validator(load_schema(OBS_DATA_SCHEMA)).is_valid(doc)


def _protocol_info(parsed):
    return parsed["protocol_info"]


def test_types_and_ranges_are_read_and_kept():
    doc = _doc()
    assert _schema_ok(doc)
    info = _protocol_info(_parse(doc))
    assert info["subexperiment_types"] == doc["protocol_info"]["subexperiment_types"]
    assert info["emulator_ranges"] == doc["protocol_info"]["emulator_ranges"]
    # the exact values a calibration runs are unchanged
    assert info["sim_times"] == doc["protocol_info"]["sim_times"]
    assert info["params_to_change"] == doc["protocol_info"]["params_to_change"]


def test_a_protocol_without_them_reads_as_before():
    doc = _doc(subexperiment_types=None, emulator_ranges=None)
    assert _schema_ok(doc)
    info = _protocol_info(_parse(doc))
    assert info["subexperiment_types"] is None and info["emulator_ranges"] is None


def test_a_pre_time_range_on_the_type_that_starts_the_experiments():
    ranges = dict(_protocol()["emulator_ranges"], baseline={"pre_times": {"min": 1.0, "max": 4.0}})
    doc = _doc(emulator_ranges=ranges, pre_times=[2.0, 3.0])
    assert _schema_ok(doc)
    assert _protocol_info(_parse(doc))["emulator_ranges"]["baseline"]["pre_times"]["max"] == 4.0


def test_types_without_ranges_and_untyped_subexperiments_are_allowed():
    doc = _doc(emulator_ranges=None,
               subexperiment_types=[["baseline", "step", None], [None, "step", None]])
    assert _schema_ok(doc)
    _parse(doc)


def test_type_helpers():
    info = _protocol()
    assert subexperiments_of_type(info, "step") == [(0, 1), (1, 1)]
    assert subexperiment_type_list(info)[2] == (0, 2, "washout")
    untyped = _protocol(subexperiment_types=None)
    assert {t for _, _, t in subexperiment_type_list(untyped)} == {None}


# the reader's checks that need the rest of protocol_info (the schema accepts these)
@pytest.mark.parametrize("changes, message", [
    ({"subexperiment_types": [["baseline", "step", "washout"]]},
     r"subexperiment_types has 1 experiment row\(s\), sim_times has 2"),
    ({"subexperiment_types": [["baseline", "step"], ["baseline", "step", "washout"]]},
     r"experiment 0: 2 label\(s\), 3 sub-experiment\(s\)"),
    ({"subexperiment_types": [["baseline", "", "washout"], ["baseline", "step", "washout"]]},
     r"\[0\]\[1\]: an empty label"),
    ({"subexperiment_types": None}, r"emulator_ranges needs subexperiment_types"),
    ({"emulator_ranges": {"sleep": {"sim_times": {"min": 1.0, "max": 2.0}}}},
     r"'sleep' labels no sub-experiment"),
    ({"emulator_ranges": {"step": {"sim_times": {"min": 5.0, "max": 5.0}}}},
     r"'step'.sim_times: min \(5.0\) must be less than max"),
    ({"emulator_ranges": {"step": {"pre_times": {"min": 1.0, "max": 4.0}}}},
     r"'step'.pre_times: 'step' starts no experiment \(they start with \['baseline'\]\)"),
    ({"emulator_ranges": {"baseline": {"pre_times": {"min": -1.0, "max": 4.0}}}},
     r"'baseline'.pre_times: min must not be negative"),
    ({"emulator_ranges": {"step": {"params_to_change": {"benchmark/p": {"min": 0, "max": 1}}}}},
     r"\['benchmark/p'\]: not a params_to_change key"),
])
def test_the_reader_refuses(changes, message):
    doc = _doc(**changes)
    assert _schema_ok(doc)
    with pytest.raises(CAInputError, match=message):
        _parse(doc)


def test_a_trace_cannot_be_ranged():
    doc = _doc(params_to_change={Q: [[1.0, "ramp", 1.0], [1.0, 5.0, 1.0]]})
    doc["protocol_info"]["protocol_traces"] = {"ramp": {"t": [0.0, 2.0], "values": [1.0, 4.0]}}
    with pytest.raises(CAInputError, match=r"a trace or shape name, not a number, at "
                                           r"sub-experiment\(s\) \[\(0, 1\)\]"):
        _parse(doc)


# shapes the schema refuses, and the reader with it
@pytest.mark.parametrize("ranges, message", [
    ({"step": {"durations": {"min": 1.0, "max": 2.0}}}, r"'durations' was unexpected"),
    ({"step": {"sim_times": {"min": 1.0}}}, r"'max' is a required property"),
    ({"step": {"sim_times": {"min": 1.0, "max": 2.0, "step": 1}}}, r"'step' was unexpected"),
    ({"step": {"sim_times": [1.0, 2.0]}}, r"is not of type 'object'"),
])
def test_the_schema_refuses(ranges, message):
    doc = _doc(emulator_ranges=ranges)
    assert not _schema_ok(doc)
    with pytest.raises(ValueError, match=message):
        _parse(doc)


def test_obs_data_creator_writes_and_checks_them():
    p = _protocol()
    creator = ObsDataCreator()
    creator.add_protocol_info(p["pre_times"], p["sim_times"], p["params_to_change"],
                              subexperiment_types=p["subexperiment_types"],
                              emulator_ranges=p["emulator_ranges"])
    info = creator.get_obs_data_dict()["protocol_info"]
    assert info["subexperiment_types"] == p["subexperiment_types"]
    assert info["emulator_ranges"] == p["emulator_ranges"]
    with pytest.raises(CAInputError, match="needs subexperiment_types"):
        ObsDataCreator().add_protocol_info(p["pre_times"], p["sim_times"],
                                           p["params_to_change"],
                                           emulator_ranges=p["emulator_ranges"])
