"""A run of a whole number of steps takes that many, on every solver, whatever sim_time / dt rounds to.

dx/dt = u - k x,  x(0) = 2,  u = 1 then 3 in two equal sub-experiments
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.protocol_runners.predictions import join_segments, segment_length
from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.utilities.step_count import step_count

_K, _X0, _U = 0.7, 2.0, [1.0, 3.0]


@pytest.mark.parametrize("dt", [0.1, 0.05, 0.02, 0.01, 0.005, 0.001, 1e-4, 1 / 3])
def test_every_whole_number_of_steps_is_counted(dt):
    counts = list(range(0, 3000)) + [10 ** 6 + 7, 10 ** 8 + 7]
    assert [step_count(k * dt, dt) for k in counts] == counts
    # Decimal lengths, as a file gives them.
    assert [step_count(float(f"{k * dt:.10g}"), dt) for k in counts[:3000]
            if dt != 1 / 3] == (counts[:3000] if dt != 1 / 3 else [])


def test_a_summed_length_is_counted():
    assert step_count(np.sum([0.1] * 3), 0.1) == 3
    assert step_count(sum([0.29] * 10), 0.01) == 290
    assert step_count(1000.3 - 1000, 0.1) == 3


@pytest.mark.parametrize("duration, dt, expected", [
    (1.0, 0.0073, 136), (1.0, 0.3, 3), (0.0099, 0.01, 0), (0.02999, 0.01, 2),
    (0.03 - 1e-10, 0.01, 2)])
def test_a_step_that_does_not_fit_is_not_added(duration, dt, expected):
    assert step_count(duration, dt) == expected



@pytest.mark.parametrize("sims, expected", [
    ([0.35, 0.35], [0, 0.35 / 3, 0.7 / 3, 0.35, 1.4 / 3, 1.75 / 3, 0.7]),
    ([0.15, 0.15], [0, 0.15, 0.3]), ([0.3, 0.6, 0.1], np.arange(11) / 10),
    ([0.7, 0.29], np.r_[np.arange(8) / 10, 0.845, 0.99])])
def test_an_experiments_time_axis_has_a_time_for_each_joined_sample(sims, expected):
    """Each sub-experiment is rounded down on its own, so 0.35 + 0.35 s at dt 0.1 is 3 + 3 steps."""
    protocol = {"sim_times": [sims], "pre_times": [0.0], "params_to_change": {}}
    data = pd.DataFrame([{"data_type": "constant", "weight": 1.0}])
    ObsAndParamDataParser().process_protocol_and_weights(data, protocol, 0.1)
    joined = join_segments([[1.0]] * len(sims), sims, 0.1)[0]
    axis = protocol["tSims_per_exp"][0]
    assert len(axis) == len(joined) == protocol["num_steps_total_per_exp"][0] + 1
    np.testing.assert_allclose(axis, expected, atol=1e-12)


_CELLML = f"""<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="steps">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="{_X0}"/>
    <variable name="u" units="per_s" initial_value="1"/>
    <variable name="k" units="per_s" initial_value="{_K}"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><ci>u</ci><apply><times/><ci>k</ci><ci>x</ci></apply></apply></apply>
    </math>
  </component>
</model>"""
_needs_c = pytest.mark.skipif(
    shutil.which("cmake") is None or not any(shutil.which(c) for c in ("cc", "gcc", "cl")),
    reason="needs CMake and a C compiler")
_SOLVERS = [
    pytest.param("CVODE_myokit", "cellml", {"rtol": 1e-10, "atol": 1e-12}, id="myokit"),
    pytest.param("CVODE_libopencor", "cellml", {"rtol": 1e-10, "atol": 1e-12},
                 id="libopencor", marks=pytest.mark.need_libopencor),
    pytest.param("BE_batched_c", "cellml", {"rtol": 1e-8, "atol": 1e-12, "method": "trbdf2"},
                 id="batched_c", marks=_needs_c),
    pytest.param("solve_ivp", "python", {"method": "RK45", "rtol": 1e-10, "atol": 1e-12},
                 id="solve_ivp"),
    pytest.param("casadi_integrator", "casadi_python",
                 {"method": "cvodes", "reltol": 1e-10, "abstol": 1e-12}, id="casadi"),
    pytest.param("aadc_semi_implicit", "aadc_python", {"method": "rk4"}, id="aadc_rk4"),
]


def _exact(sim, pre, dt):
    x, out = _X0, []
    relax = lambda x0, u, t: u / _K + (x0 - u / _K) * np.exp(-_K * t)  # noqa: E731
    x = relax(x, _U[0], pre)
    for u in _U:
        out.append(relax(x, u, np.linspace(0, sim, int(round(sim / dt)) + 1)))
        x = out[-1][-1]
    return out


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize("sim, pre, dt", [(0.29, 0.0, 0.01), (0.3, 0.29, 0.01), (0.7, 0.0, 0.1)])
@pytest.mark.parametrize("solver, model_type, info", _SOLVERS)
def test_a_run_has_every_sample_at_its_own_time(request, tmp_path, solver, model_type, info, sim, pre,
                                               dt):
    path = str(tmp_path / "steps.cellml")
    (tmp_path / "steps.cellml").write_text(_CELLML)
    if solver.endswith("batched_c"):
        info = dict(info, build_dir=str(tmp_path / "build"))
    if model_type != "cellml":
        if model_type == "casadi_python":
            pytest.importorskip("casadi")
        if model_type == "aadc_python":
            request.getfixturevalue("aadc_licensed")
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=str(tmp_path), module_name=f"steps_{model_type}",
                               casadi_compat=model_type == "casadi_python",
                               aadc_compat=model_type == "aadc_python").generate()
    helper = get_simulation_helper(model_path=path, solver=solver, model_type=model_type, dt=dt,
                                   sim_time=sim, pre_time=pre,
                                   solver_info=dict(info, solver=solver))
    protocol = {"sim_times": [[sim, sim]], "pre_times": [pre], "params_to_change": {"m/u": [_U]}}
    helper.set_protocol_info(protocol)
    ok, by_sub, _, _ = ProtocolExecutor(helper).run_protocol(protocol, result_variables=[["m/x"]])
    assert ok
    for sub, expected in enumerate(_exact(sim, pre, dt)):
        x = np.ravel(by_sub[0, sub][0][0])
        assert len(x) == len(expected) == segment_length(sim, dt)
        assert x == pytest.approx(expected, abs=2e-5)
