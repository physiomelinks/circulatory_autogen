"""A protocol trace steps at a time it gives twice, up or down, on every solver that reads traces.

dx/dt = u, x(0) = 0, so x is the area under the trace.
"""
import math

import numpy as np
import pytest

from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.utilities.protocol_shapes import separate_steps, sorted_trace

_DT = 0.01
_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="area">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="0"/>
    <variable name="u" units="per_s" initial_value="0"/>
    <variable name="y" units="per_s"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply><ci>u</ci></apply>
      <apply><eq/><ci>y</ci><apply><plus/><ci>u</ci><ci>u</ci></apply></apply>
    </math>
  </component>
</model>"""
_SOLVERS = [
    pytest.param("CVODE_myokit", "cellml", {"rtol": 1e-10, "atol": 1e-12, "MaximumStep": 0.01},
                 id="myokit"),
    pytest.param("casadi_integrator", "casadi_python",
                 {"method": "cvodes", "reltol": 1e-10, "abstol": 1e-12}, id="casadi"),
]
# name: (t, values, area over 1 s, value from the step's own time on)
_TRACES = {
    "down": ([0, 0.2, 0.2, 1], [2, 2, 0, 0], 0.4, 0.0),
    "up": ([0, 0.2, 0.2, 1], [0, 0, 2, 2], 1.6, 2.0),
    "down_then_ramp": ([0, 0.2, 0.2, 1], [3, 3, 1, 2], 0.6 + 1.2, 1.0),
    "three_points_at_the_step": ([0, 0.2, 0.2, 0.2, 1], [2, 2, 5, 0, 0], 0.4, 0.0),
    "down_at_the_start": ([0, 0, 1], [4, 1, 1], 1.0, None),
}


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize("pre_time", [0.0, 0.5])
@pytest.mark.parametrize("name", list(_TRACES))
@pytest.mark.parametrize("solver, model_type, info", _SOLVERS)
def test_a_trace_steps_where_it_repeats_a_time(tmp_path, solver, model_type, info, name, pre_time):
    t, values, area, after = _TRACES[name]
    (tmp_path / "area.cellml").write_text(_CELLML)
    path = str(tmp_path / "area.cellml")
    if model_type == "casadi_python":
        pytest.importorskip("casadi")
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=str(tmp_path), module_name="area",
                               casadi_compat=True).generate()
    helper = get_simulation_helper(model_path=path, solver=solver, model_type=model_type, dt=_DT,
                                   sim_time=1.0, pre_time=0.0,
                                   solver_info=dict(info, solver=solver))
    protocol = {"sim_times": [[1.0]], "pre_times": [pre_time],
                "params_to_change": {"m/u": [["step"]]},
                "protocol_traces": {"step": {"t": t, "values": values}}}
    helper.set_protocol_info(protocol)
    ok, by_sub, _, _ = ProtocolExecutor(helper).run_protocol(
        protocol, result_variables=[["m/x"], ["m/y"]])
    assert ok
    x, y = (np.ravel(by_sub[0, 0][i][0]) for i in range(2))
    # The first value holds through the warm-up, so it adds its own area before the sub-experiment.
    assert x[-1] - x[0] == pytest.approx(area, abs=1e-5)
    if after is not None:
        assert y[19] == pytest.approx(2 * values[0], abs=1e-6)
        assert y[21] / 2 == pytest.approx(np.interp(0.21, t[-2:], values[-2:]), abs=1e-6)


def test_points_at_one_time_keep_their_order():
    assert sorted_trace([1, 0, 1, 2], [5, 2, 3, 4]) == ([0, 1, 1, 2], [2, 5, 3, 4])


def test_separate_steps_puts_the_edge_just_before_the_step():
    t, v = separate_steps([0, 1, 1, 1, 2], [2, 2, 9, 0, 0])
    assert v == [2, 2, 0, 0]
    assert t == [0, 1 - math.ulp(1), 1, 2]
    assert np.all(np.diff(t) > 0)


@pytest.mark.parametrize("at", [0.0, 1.0, 1e6])
def test_separate_steps_gives_a_finite_slope(at):
    t, v = separate_steps([at, at, at + 1], [1e3, -1e3, 0])
    assert np.all(np.diff(t) > 0) and np.all(np.isfinite(np.diff(v) / np.diff(t)))


def test_separate_steps_leaves_a_trace_without_steps_alone():
    assert separate_steps([0, 1, 2], [3, 1, 2]) == ([0, 1, 2], [3, 1, 2])
