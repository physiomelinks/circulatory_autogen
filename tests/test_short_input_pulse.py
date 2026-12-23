"""A pulse in a protocol trace that is shorter than the solver's step reaches the model (#995)."""
import numpy as np
import pytest

from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.utilities.protocol_shapes import trace_stop_times

K, X0, RAMP = 0.7, 2.0, 1e-6

_CELLML = f"""<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="short_pulse">
  <units name="per_s"><unit exponent="-1" units="second"/></units>
  <component name="m">
    <variable name="time" units="second"/>
    <variable name="x" units="dimensionless" initial_value="{X0}" interface="public"/>
    <variable name="u" units="dimensionless" initial_value="1" interface="public"/>
    <variable name="w" units="dimensionless" initial_value="0" interface="public"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML"
          xmlns:cellml="http://www.cellml.org/cellml/2.0#">
      <apply><eq/>
        <apply><diff/><bvar><ci>time</ci></bvar><ci>x</ci></apply>
        <apply><times/>
          <cn cellml:units="per_s">1</cn>
          <apply><minus/>
            <apply><plus/><ci>u</ci><ci>w</ci></apply>
            <apply><times/><cn cellml:units="dimensionless">{K}</cn><ci>x</ci></apply>
          </apply>
        </apply>
      </apply>
    </math>
  </component>
</model>
"""


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "short_pulse.cellml"
    path.write_text(_CELLML)
    return str(path)


def _pulse(start, width, height, end, base=1.0):
    """A pulse on *base*, with ramps of RAMP either side of its top."""
    return {"t": [0, start, start + RAMP, start + RAMP + width, start + 2 * RAMP + width, end],
            "values": [base, base, base + height, base + height, base, base]}


def _exact(end, pulses, base=1.0):
    """x(end) for a constant input *base* plus (start, width, height) pulses."""
    x = base / K + (X0 - base / K) * np.exp(-K * end)
    for start, width, height in pulses:
        # A trapezoid is a rectangle of its half-height width, to O(RAMP**2).
        a, b = start + RAMP / 2, start + width + 3 * RAMP / 2
        x += height / K * (np.exp(-K * (end - b)) - np.exp(-K * (end - a)))
    return x


def _final_x(model_path, traces, params_to_change, sim_times, pre_time=0.0, **solver_info):
    helper = get_simulation_helper(
        model_path=model_path, solver="CVODE_myokit", model_type="cellml", dt=0.01,
        sim_time=sim_times[0], pre_time=pre_time,
        solver_info={"solver": "CVODE_myokit", "rtol": 1e-10, "atol": 1e-12, **solver_info})
    info = {"sim_times": [sim_times], "pre_times": [pre_time],
            "params_to_change": params_to_change, "protocol_traces": traces}
    helper.set_protocol_info(info)
    success, results, _, _ = ProtocolExecutor(helper).run_protocol(
        info, result_variables=[["m/x"]])
    assert success
    return np.ravel(results[0, len(sim_times) - 1][0][0])[-1]


@pytest.mark.parametrize("solver_info", [{}, {"MaximumStep": 0.001}])
@pytest.mark.parametrize("width", [5e-4, 5e-3])
def test_a_pulse_shorter_than_the_step_is_simulated(model_path, width, solver_info):
    x = _final_x(model_path, {"p": _pulse(0.5, width, 0.5 / width, 1.0)}, {"m/u": [["p"]]},
                 [1.0], **solver_info)
    assert x == pytest.approx(_exact(1.0, [(0.5, width, 0.5 / width)]), abs=1e-6)


def test_a_pulse_after_a_warm_up_is_simulated(model_path):
    """The trace starts after pre_time, and its stops move with it."""
    x = _final_x(model_path, {"p": _pulse(0.5, 5e-4, 1000.0, 1.0)}, {"m/u": [["p"]]}, [1.0],
                 pre_time=3.0)
    assert x == pytest.approx(_exact(4.0, [(3.5, 5e-4, 1000.0)]), abs=1e-6)


def test_pulses_on_two_inputs_and_in_a_later_sub_experiment(model_path):
    traces = {"early": _pulse(0.3, 5e-4, 1000.0, 1.0),
              "late": _pulse(0.6, 5e-4, 1000.0, 1.0, base=0.0),
              "second": _pulse(0.5, 5e-4, 1000.0, 1.0)}
    x = _final_x(model_path, traces, {"m/u": [["early", "second"]], "m/w": [["late", 0.0]]},
                 [1.0, 1.0])
    pulses = [(0.3, 5e-4, 1000.0), (0.6, 5e-4, 1000.0), (1.5, 5e-4, 1000.0)]
    assert x == pytest.approx(_exact(2.0, pulses), abs=1e-6)


def test_stop_times():
    # A pulse: every point but the ends, also when it is written with repeated times.
    assert trace_stop_times([0, 5, 5.1, 6, 6.1, 10], [1, 1, 3, 3, 1, 1]) == [5, 5.1, 6, 6.1]
    assert trace_stop_times([0, 5, 5, 6, 6, 10], [1, 1, 3, 3, 1, 1]) == [5, 5, 6, 6]
    # The same pulse in a sampled trace: only the samples where it bends.
    values = [1.0] * 1001
    values[500:503] = [9.0] * 3
    assert trace_stop_times(range(1001), values) == [499, 500, 502, 503]
    # Nothing to miss in a constant or a straight line.
    assert trace_stop_times([0, 1, 2, 3], [4, 4, 4, 4]) == []
    assert trace_stop_times([0, 1, 2, 3], [0, 0.1, 0.2, 0.3]) == []


@pytest.mark.parametrize("even", [True, False])
def test_a_sampled_waveform_does_not_stop_the_solver_at_every_sample(even):
    t = np.linspace(0, 1, 1001)
    if not even:
        t[1:-1] = np.sort(np.random.default_rng(0).random(999))
    assert len(trace_stop_times(t, 80 + 40 * np.sin(2 * np.pi * 1.2 * t))) <= 20


def test_a_pulse_on_a_sloping_input_has_stops():
    assert trace_stop_times([0, 5, 5.1, 6, 6.1, 10], [0, 5, 20, 20, 6.1, 10]) == [5, 5.1, 6, 6.1]


def _sampled(baseline, start, height):
    """10 s of *baseline* at 1 kHz with a five-sample pulse from *start*."""
    t = np.arange(10001) / 1000.0
    v = baseline(t)
    first = int(round(start * 1000))
    v[first:first + 5] += height
    return t, v


def _exact_piecewise_linear(t, v):
    """x at the end of the trace, one straight piece at a time."""
    x = X0
    for h, a, b in zip(np.diff(t), v[:-1], v[1:]):
        if h > 0:
            slope = (b - a) / h
            particular = a / K - slope / K**2
            x = (x - particular) * np.exp(-K * h) + particular + slope * h / K
    return x


_BASELINES = {
    "sine": lambda t: 2 + np.sin(2 * np.pi * 0.1 * t),
    "decay": lambda t: 1 + 2 * np.exp(-t / 3),
    "noise": lambda t: 1 + 1e-6 * np.random.default_rng(0).normal(size=len(t)),
}


@pytest.mark.parametrize("with_step", [False, True])
@pytest.mark.parametrize("baseline", sorted(_BASELINES))
def test_a_pulse_on_a_sampled_waveform_is_simulated(model_path, baseline, with_step):
    """Also when the trace has a step, whose slope is far steeper than the pulse's."""
    t, v = _sampled(_BASELINES[baseline], 5.3, 100.0)
    if with_step:
        t, v = np.insert(t, 2000, t[2000]), np.insert(v, 2000, v[2000])
        v[2001:] += 1.0
    x = _final_x(model_path, {"p": {"t": t.tolist(), "values": v.tolist()}}, {"m/u": [["p"]]},
                 [10.0], rtol=1e-8, atol=1e-10)
    assert x == pytest.approx(_exact_piecewise_linear(t, v), abs=1e-5)
    assert len(trace_stop_times(t, v)) <= 20
