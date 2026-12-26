"""A rate that reads time sees one clock through an experiment, on every solver.

    dx/dt = u + c t - k x,  x(0) = 2,  u changed (or traced) in each sub-experiment

has an exact solution, with t = 0 at the start of the experiment's warm-up. A solver that puts the
model's clock back to 0 in each sub-experiment is wrong from the second one on.
"""
import shutil

import numpy as np
import pytest

from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from libcuflynx.solver_wrappers import get_simulation_helper

_K, _C, _X0, _DT = 0.7, 1.5, 2.0, 0.01
_SIMS, _U = [1.0, 0.8, 0.5], [1.0, 3.0, 0.5]
_CELLML = f"""<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="clock">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <units name="per_s2"><unit units="second" exponent="-2"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="{_X0}"/>
    <variable name="u" units="per_s" initial_value="1"/>
    <variable name="k" units="per_s" initial_value="{_K}"/>
    <variable name="c" units="per_s2" initial_value="{_C}"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/>
          <apply><plus/><ci>u</ci><apply><times/><ci>c</ci><ci>t</ci></apply></apply>
          <apply><times/><ci>k</ci><ci>x</ci></apply></apply></apply>
    </math>
  </component>
</model>"""
_MYOKIT = {"rtol": 1e-10, "atol": 1e-12, "MaximumStep": 0.01}
_needs_c = pytest.mark.skipif(
    shutil.which("cmake") is None or not any(shutil.which(c) for c in ("cc", "gcc", "cl")),
    reason="needs CMake and a C compiler")
_SOLVERS = [
    pytest.param("CVODE_myokit", "cellml", _MYOKIT, id="myokit"),
    pytest.param("CVODE_libopencor", "cellml", {"rtol": 1e-10, "atol": 1e-12, "MaximumStep": 0.01},
                 id="libopencor", marks=pytest.mark.need_libopencor),
    pytest.param("BE_batched_c", "cellml", {"rtol": 1e-8, "atol": 1e-12, "method": "trbdf2"},
                 id="batched_c", marks=_needs_c),
    pytest.param("CVODES_batched_c", "cellml", {"rtol": 1e-10, "atol": 1e-12},
                 id="cvodes_batched_c", marks=_needs_c),
    pytest.param("solve_ivp", "python", {"method": "RK45", "rtol": 1e-10, "atol": 1e-12},
                 id="solve_ivp"),
    pytest.param("casadi_integrator", "casadi_python",
                 {"method": "cvodes", "reltol": 1e-10, "abstol": 1e-12}, id="casadi"),
]


def _helper(tmp_path, solver, model_type, info):
    path = str(tmp_path / "clock.cellml")
    (tmp_path / "clock.cellml").write_text(_CELLML)
    if solver.endswith("batched_c"):
        info = dict(info, build_dir=str(tmp_path / "build"))
    if model_type != "cellml":
        if model_type == "casadi_python":
            pytest.importorskip("casadi")
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=str(tmp_path), module_name=f"clock_{model_type}",
                               casadi_compat=model_type == "casadi_python").generate()
    try:
        helper = get_simulation_helper(
            model_path=path, solver=solver, model_type=model_type, dt=_DT, sim_time=1.0,
            pre_time=0.0, solver_info=dict(info, solver=solver))
    except RuntimeError as exc:
        if solver == "CVODES_batched_c" and "SUNDIALS" in str(exc):
            pytest.skip(f"needs SUNDIALS 6 or later: {str(exc).splitlines()[-1]}")
        raise
    return helper


def _run(tmp_path, solver, model_type, info, protocol, results=("m/x",)):
    """One array per (sub-experiment, result)."""
    helper = _helper(tmp_path, solver, model_type, info)
    helper.set_protocol_info(protocol)
    ok, by_sub, _, _ = ProtocolExecutor(helper).run_protocol(
        protocol, result_variables=[[name] for name in results])
    assert ok
    return [[np.ravel(by_sub[0, sub][i][0]) for i in range(len(results))]
            for sub in range(len(protocol["sim_times"][0]))]


def _exact(pre_time=0.0):
    """x on each sub-experiment's output grid."""
    x, start, out = _X0, 0.0, []

    def particular(t, u):
        return u / _K + _C * (t / _K - 1 / _K ** 2)

    for sub, (sim, u) in enumerate(zip(_SIMS, _U)):
        if sub == 0 and pre_time:
            x = particular(pre_time, u) + (x - particular(0.0, u)) * np.exp(-_K * pre_time)
            start = pre_time
        t = start + np.linspace(0.0, sim, int(round(sim / _DT)) + 1)
        out.append(particular(t, u) + (x - particular(start, u)) * np.exp(-_K * (t - start)))
        x, start = out[-1][-1], start + sim
    return out


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize("pre_time", [0.0, 0.5])
@pytest.mark.parametrize("solver, model_type, info", _SOLVERS)
def test_model_time_continues_across_sub_experiments(tmp_path, solver, model_type, info, pre_time):
    protocol = {"sim_times": [_SIMS], "pre_times": [pre_time], "params_to_change": {"m/u": [_U]}}
    subs = _run(tmp_path, solver, model_type, info, protocol)
    for (x,), expected in zip(subs, _exact(pre_time)):
        assert x == pytest.approx(expected, abs=2e-5)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize("solver, model_type, info", [
    p for p in _SOLVERS if p.id in ("myokit", "batched_c", "cvodes_batched_c", "casadi")])
def test_a_trace_starts_at_its_sub_experiment(tmp_path, solver, model_type, info):
    """A trace's t = 0 is the start of its sub-experiment, after the warm-up in the first one,
    while the model's own time runs on; its end values hold outside it, so the ramp's first value
    holds through the warm-up."""
    trace = {"t": [0.0, 0.2, 0.4], "values": [1.0, 3.0, 0.5]}
    protocol = {"sim_times": [_SIMS], "pre_times": [0.5],
                "params_to_change": {"m/u": [["ramp", 2.0, "ramp"]]},
                "protocol_traces": {"ramp": trace}}
    subs = _run(tmp_path, solver, model_type, info, protocol)

    from scipy.integrate import solve_ivp
    x, start = _X0, 0.0
    ramp = lambda s: np.interp(s, trace["t"], trace["values"])  # noqa: E731
    segments = [(0.5, lambda s: 1.0), (1.0, ramp), (0.8, lambda s: 2.0), (0.5, ramp)]
    for i, (length, u) in enumerate(segments):
        grid = np.linspace(0.0, length, int(round(length / _DT)) + 1)
        x_of = solve_ivp(lambda s, y: u(s) + _C * (start + s) - _K * y, (0.0, length), [x],
                         t_eval=grid, rtol=1e-10, atol=1e-12, max_step=0.005).y[0]
        x, start = x_of[-1], start + length
        if i:
            assert subs[i - 1][0] == pytest.approx(x_of, abs=1e-4), f"sub-experiment {i - 1}"


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize("solver, model_type, info", [
    p for p in _SOLVERS if p.id in ("myokit", "batched_c", "cvodes_batched_c")])
def test_a_trace_set_before_reset_states_starts_with_the_run(tmp_path, solver, model_type, info):
    """After a run, a trace set and then reset_states() starts at the reset clock, as one set
    after reset_states() does: not at the clock the earlier run left."""
    helper = _helper(tmp_path, solver, model_type, info)
    helper.set_protocol_info({"sim_times": [[1.0]], "pre_times": [0.0],
                              "params_to_change": {"m/u": [["ramp"]]},
                              "protocol_traces": {"ramp": {"t": [0.0, 1.0],
                                                           "values": [1.0, 3.0]}}})

    def end_of_x(trace_first):
        assert helper.run()
        if trace_first:
            helper.set_param_vals(["m/u"], ["ramp"])
        helper.reset_states()
        if not trace_first:
            helper.set_param_vals(["m/u"], ["ramp"])
        assert helper.run()
        x = float(np.ravel(helper.get_results([["m/x"]])[0][0])[-1])
        helper.reset_and_clear()
        return x

    assert end_of_x(True) == pytest.approx(end_of_x(False), abs=1e-9)


@pytest.mark.integration
@pytest.mark.solver
def test_myokit_logs_every_sample_far_from_time_zero(tmp_path):
    """A model whose time unit is small runs to large times: the last sample of a later
    sub-experiment is still logged when its end is far above dt."""
    (tmp_path / "clock.cellml").write_text(_CELLML)
    helper = get_simulation_helper(
        model_path=str(tmp_path / "clock.cellml"), solver="CVODE_myokit", model_type="cellml",
        dt=_DT, sim_time=1.0, pre_time=0.0, solver_info={"solver": "CVODE_myokit"})
    for start in (1e5, 123456.7, 1e7 + 0.1):
        helper.reset_states()
        helper.update_times(_DT, start, 0.7, 0.0)
        assert helper.run()
        assert len(helper.get_results([["m/x"]])[0][0]) == helper.n_steps + 1


@pytest.mark.integration
@pytest.mark.solver
def test_myokit_sensitivities_see_the_continuing_clock(tmp_path):
    """CVODES' forward sensitivity of x to c, which multiplies t, over three sub-experiments:
    x is linear in c, so dx/dc obeys the same equation with u = 0, c = 1 and x(0) = 0."""
    (tmp_path / "clock.cellml").write_text(_CELLML)
    helper = get_simulation_helper(
        model_path=str(tmp_path / "clock.cellml"), solver="CVODE_myokit", model_type="cellml",
        dt=_DT, sim_time=1.0, pre_time=0.0, solver_info=dict(_MYOKIT, solver="CVODE_myokit"))
    helper.enable_fsa(["m/x"], ["m/c"])
    ok, _, _, _ = ProtocolExecutor(helper).run_protocol(
        {"sim_times": [_SIMS], "pre_times": [0.0], "params_to_change": {"m/u": [_U]}},
        result_variables=[["m/x"]])
    assert ok
    start = 0.0
    for sens, sim in zip(helper._fsa_sensitivities_history, _SIMS):
        t = start + np.linspace(0.0, sim, len(sens))
        exact = t / _K - (1 - np.exp(-_K * t)) / _K ** 2
        assert np.ravel(sens) == pytest.approx(exact, abs=1e-5)
        start += sim
