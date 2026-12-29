"""A constant that sets a state's initial value moves that state, whatever it is called.

The link is read from what the model's ``initialise_variables`` assigns to each state, so it does
not depend on the constant's name (#965).

    dx/dt = -k x,  x(0) = x_start   (``x_start`` deliberately does not contain ``init``)
"""
import contextlib
import io
import json
import sys

import numpy as np
import pytest

_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="initlink">
  <units name="per_second"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="x_start"/>
    <variable name="y" units="dimensionless" initial_value="y_init"/>
    <variable name="x_start" units="dimensionless" initial_value="2"/>
    <variable name="y_init" units="dimensionless" initial_value="3"/>
    <variable name="k" units="per_second" initial_value="0.5"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><apply><times/><ci>k</ci><ci>x</ci></apply></apply>
      </apply>
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>y</ci></apply>
        <apply><minus/><apply><times/><ci>k</ci><ci>y</ci></apply></apply>
      </apply>
    </math>
  </component>
</model>
"""


def _helper(tmp_path, backend, method="rk"):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.solver_wrappers import get_simulation_helper
    cellml = tmp_path / "initlink.cellml"
    cellml.write_text(_CELLML)
    if backend == "aadc_python":
        pytest.importorskip("aadc")
        path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="initlink_aadc",
                               aadc_compat=True).generate()
        return get_simulation_helper(model_path=path, solver="aadc_semi_implicit",
                                     model_type="aadc_python", dt=0.01, sim_time=0.1,
                                     pre_time=0.0, solver_info={"method": "rk4"})
    if backend == "python":
        path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="initlink").generate()
        return get_simulation_helper(model_path=path, solver="solve_ivp", model_type="python",
                                     dt=0.01, sim_time=0.1, pre_time=0.0,
                                     solver_info={"method": "RK45"})
    if backend.startswith("CVODE"):
        return get_simulation_helper(model_path=str(cellml), solver=backend, model_type="cellml",
                                     dt=0.01, sim_time=0.1, pre_time=0.0, solver_info={})
    pytest.importorskip("casadi")
    path = PythonGenerator(str(cellml), output_dir=str(tmp_path), module_name="initlink_casadi",
                           casadi_compat=True).generate()
    return get_simulation_helper(model_path=path, solver="casadi_integrator",
                                 model_type="casadi_python", dt=0.01, sim_time=0.1,
                                 pre_time=0.0, solver_info={"method": method, "jit": False})


def _state(helper, name):
    kind, idx = helper._resolve_name(name)
    assert kind == "state"
    return float(helper.states[idx])


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["aadc_python", "casadi_python", "python"])
def test_an_initial_value_constant_moves_its_state_whatever_its_name(tmp_path, backend):
    h = _helper(tmp_path, backend)
    assert _state(h, "m/x") == 2.0
    h.set_param_vals(["m/y_init"], [7.0])
    assert _state(h, "m/y") == 7.0
    h.set_param_vals(["m/x_start"], [5.0])
    assert _state(h, "m/x") == 5.0
    # a state named beside its constant keeps its own value, in either order (#966)
    h.set_param_vals(["m/x", "m/x_start"], [6.0, 5.0])
    assert _state(h, "m/x") == 6.0
    h.set_param_vals(["m/x_start", "m/x"], [5.0, 6.0])
    assert _state(h, "m/x") == 6.0
    h.set_param_vals(["m/x_start"], [5.0])
    # and a mid-protocol update leaves the evolved state alone
    h.set_param_vals(["m/x_start"], [9.0], change_states=False)
    assert _state(h, "m/x") == 5.0


@pytest.mark.integration
@pytest.mark.parametrize("state_value", [4.0, None], ids=["set", "null"])
@pytest.mark.parametrize("state,constant,loaded", [("m/x", "m/x_start", 2.0),
                                                   ("m/y", "m/y_init", 3.0)])
@pytest.mark.parametrize("backend", [
    "aadc_python", "casadi_python", "python", "CVODE_myokit",
    pytest.param("CVODE_libopencor", marks=pytest.mark.need_libopencor)])
def test_a_protocol_starts_a_state_at_its_own_entry_in_either_order(
        tmp_path, backend, state, constant, loaded, state_value):
    """An entry for a state wins over its constant's (#966); null is the value as loaded."""
    from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
    entries = {state: [[state_value]], constant: [[5.0]]}
    for keys in ([state, constant], [constant, state]):
        out = tmp_path / keys[0].replace("/", "_")
        out.mkdir()
        protocol = {"pre_times": [0.0], "sim_times": [[0.1]], "num_experiments": 1,
                    "num_sub_total": 1, "num_sub_per_exp": [1],
                    "params_to_change": {key: entries[key] for key in keys}}
        ok, results, _, _ = ProtocolExecutor(_helper(out, backend)).run_protocol(
            protocol, result_variables=[state])
        assert ok
        assert np.ravel(results[0, 0][0])[0] == pytest.approx(
            loaded if state_value is None else state_value)


@pytest.mark.integration
@pytest.mark.parametrize("entry", ["constant", "constant-null", "state-null",
                                   "group-with-a-constant", "group-member-set-by-protocol"])
@pytest.mark.parametrize("state,constant", [("m/x", "m/x_start"), ("m/y", "m/y_init")])
@pytest.mark.parametrize("backend", [
    "aadc_python", "casadi_python", "python", "CVODE_myokit",
    pytest.param("CVODE_libopencor", marks=pytest.mark.need_libopencor)])
def test_a_calibrated_state_keeps_its_start_when_params_to_change_sets_its_constant(
        tmp_path, backend, state, constant, entry):
    """A calibrated state starts at its calibrated value, whether params_to_change sets the
    constant it starts from to a number or to null (the model's value), or gives the state
    itself null (its calibrated value), also when the state is calibrated in a group with
    another constant, which params_to_change may set (#1151)."""
    from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
    changes = {"constant": {constant: [[5.0]]}, "constant-null": {constant: [[None]]},
               "state-null": {state: [[None]]}, "group-with-a-constant": {constant: [[5.0]]},
               "group-member-set-by-protocol": {constant: [[5.0]], "m/k": [[-2.0]]}}[entry]
    calibrated = [[state, "m/k"]] if entry.startswith("group") else [state]
    protocol = {"pre_times": [0.0], "sim_times": [[0.1]], "num_experiments": 1,
                "num_sub_total": 1, "num_sub_per_exp": [1], "params_to_change": changes}
    ok, results, _, _ = ProtocolExecutor(_helper(tmp_path, backend)).run_protocol(
        protocol, id_param_names=calibrated, id_param_vals=[4.0], result_variables=[state])
    assert ok
    assert np.ravel(results[0, 0][0])[0] == pytest.approx(4.0)


@pytest.mark.unit
def test_aadc_init_state_index_reads_the_model(tmp_path):
    """The AADC vbdf driver differentiates through the same link (init_state_index)."""
    h = _helper(tmp_path, "aadc_python")
    kx, ix = h._resolve_name("m/x")
    kv, iv = h._resolve_name("m/x_start")
    kk, ik = h._resolve_name("m/k")
    assert h.init_state_index(iv) == ix
    assert h.init_state_index(ik) is None


@pytest.mark.unit
@pytest.mark.parametrize("method", ["rk", "cvodes", "bdf", "semi_implicit_euler"])
def test_casadi_forward_carries_an_init_linked_state_across_sub_experiments(tmp_path, method):
    """The second sub-experiment continues from the first one's end state, including the
    states initialised from a constant. CasADi's numeric start evaluated its symbolic x0, which
    reads the initial-value constant for such a state, so the linked states restarted from
    x(0) at every sub-experiment while the others continued."""
    h = _helper(tmp_path, "casadi_python", method)
    h.set_protocol_info({"pre_times": [0.0], "sim_times": [[0.1, 0.1]], "params_to_change": {}})
    h.reset_states()
    ends, starts, cur = [], [], 0.0
    for _ in range(2):
        h.update_times(0.01, cur, 0.1, 0.0)
        assert h.run()
        traj = np.asarray(h.state_traj_dm, float)
        starts.append(traj[:, 0].copy())
        ends.append(traj[:, -1].copy())
        cur += 0.1
    np.testing.assert_allclose(starts[1], ends[0], rtol=1e-12)
    np.testing.assert_allclose(ends[1], np.array(starts[0]) * np.exp(-0.5 * 0.2), rtol=1e-2)


# x0 initialises both states, and w's rate reads it too:
#   dx/dt = -k x,  dw/dt = k (x0/2 - w),  x(0) = w(0) = x0,  y = x + w
_SHARED = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" xmlns:cellml="http://www.cellml.org/cellml/2.0#" name="shared">
  <units name="per_second"><unit units="second" exponent="-1"/></units>
  <component name="tank">
    <variable name="t" units="second"/>
    <variable name="k" units="per_second" initial_value="1"/>
    <variable name="x0" units="dimensionless" initial_value="2"/>
    <variable name="x" units="dimensionless" initial_value="x0"/>
    <variable name="w" units="dimensionless" initial_value="x0"/>
    <variable name="y" units="dimensionless"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><apply><times/><ci>k</ci><ci>x</ci></apply></apply></apply>
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>w</ci></apply>
        <apply><times/><ci>k</ci><apply><minus/>
          <apply><divide/><ci>x0</ci><cn cellml:units="dimensionless">2</cn></apply><ci>w</ci></apply></apply></apply>
      <apply><eq/><ci>y</ci><apply><plus/><ci>x</ci><ci>w</ci></apply></apply>
    </math>
  </component>
</model>
"""
_SOLVERS = {
    "CVODE_myokit": ("cellml", {"rtol": 1e-10, "atol": 1e-12, "MaximumStep": 0.01}),
    "solve_ivp": ("python", {"method": "BDF", "rtol": 1e-10, "atol": 1e-12, "max_step": 0.01}),
    "casadi_integrator": ("casadi_python", {"method": "cvodes", "reltol": 1e-10, "abstol": 1e-12,
                                            "jit": False}),
}


def _means(x0, start=None):
    """Mean of y over 0..1 s, then 1..2 s; ``start`` is x(0) = w(0) where it is not x0."""
    start = x0 if start is None else start
    decay = np.exp(-np.linspace(0.0, 2.0, 201))
    y = start * decay + x0 / 2 + (start - x0 / 2) * decay
    return [y[:101].mean(), y[100:].mean()]


def _engine(tmp_path, solver, values, params_to_change=None, do_ad=False, offline_pre_time=0.0,
            sim_times=(1.0, 1.0), target="x0"):
    """A calibration of ``target`` (0.5 to 10) to the mean of y in each sub-experiment."""
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.param_id.paramID import CVS0DParamID
    model_type, solver_info = _SOLVERS[solver]
    if model_type == "casadi_python":
        pytest.importorskip("casadi")
    out = tmp_path / f"{solver}_{do_ad}"
    out.mkdir(parents=True)
    model = out / "shared.cellml"
    model.write_text(_SHARED)
    protocol = {"pre_times": [0.0], "sim_times": [list(sim_times)],
                "params_to_change": params_to_change or {}}
    if offline_pre_time:
        protocol["offline_pre_time"] = offline_pre_time
    (out / "obs.json").write_text(json.dumps({"protocol_info": protocol, "data_items": [
        {"data_item_name": f"y{s}", "data_type": "constant", "operation": "mean",
         "operands": ["tank/y"], "unit": "dimensionless", "weight": 1.0, "value": float(v),
         "std": 0.1, "experiment_idx": 0, "subexperiment_idx": s} for s, v in enumerate(values)]}))
    (out / "params.json").write_text(json.dumps({"version": 1, "params": [
        {"targets": [f"tank/{target}"], "min": 0.5, "max": 10, "name_for_plotting": target}]}))
    with contextlib.redirect_stdout(io.StringIO()):
        if model_type != "cellml":
            model = PythonGenerator(str(model), output_dir=str(out), module_name="shared_m",
                                    casadi_compat=model_type == "casadi_python",
                                    aadc_compat=model_type == "aadc_python").generate()
        return CVS0DParamID(
            str(model), model_type, "sp_minimize", False, "shared",
            params_for_id_path=str(out / "params.json"), param_id_obs_path=str(out / "obs.json"),
            sim_time=None, pre_time=None, solver_info=dict(solver_info, solver=solver), dt=0.01,
            do_ad=do_ad, DEBUG=True, param_id_output_dir=str(out), resources_dir=str(out))


def _cost(engine, x0):
    with contextlib.redirect_stdout(io.StringIO()):
        return float(np.ravel(engine.param_id.get_cost_from_params(np.array([x0])))[0])


def _assert_gradient(tmp_path, engine, x0, **kwargs):
    """The engine's gradient at x0 is the finite difference of Myokit's cost."""
    with contextlib.redirect_stdout(io.StringIO()):
        gradient = float(np.ravel(engine.param_id.get_gradient(np.array([x0])))[0])
    reference = _engine(tmp_path, "CVODE_myokit", **kwargs)
    h = 1e-3
    fd = (_cost(reference, x0 + h) - _cost(reference, x0 - h)) / (2 * h)
    assert gradient == pytest.approx(fd, rel=1e-4)


@pytest.mark.integration
@pytest.mark.parametrize("solver", list(_SOLVERS))
def test_cost_follows_a_constant_that_starts_two_states_and_enters_a_rate(tmp_path, solver):
    engine = _engine(tmp_path, solver, _means(5.0))
    assert _cost(engine, 5.0) < 1e-8
    assert _cost(engine, 3.0) > 1.0


@pytest.mark.integration
@pytest.mark.parametrize("solver", list(_SOLVERS))
def test_params_to_change_moves_the_states_only_at_the_start_of_an_experiment(tmp_path, solver):
    """x0 = 5 from the start, then 2 in the second sub-experiment, which continues the states."""
    decay = np.exp(-np.linspace(0.0, 1.0, 101))
    x1, w1 = 5.0 * decay[-1], 2.5 + 2.5 * decay[-1]
    second = x1 * decay + 1.0 + (w1 - 1.0) * decay
    engine = _engine(tmp_path, solver, [_means(5.0)[0], second.mean()],
                     params_to_change={"tank/x0": [[5.0, 2.0]]})
    assert _cost(engine, 3.0) < 1e-8


# x and w start at 2, so x0 enters only w's rate and can be calibrated with a warm-up
_RATE_ONLY = _SHARED.replace('initial_value="x0"', 'initial_value="2"')


def _set_protocol(engine, **changes):
    with contextlib.redirect_stdout(io.StringIO()):
        engine.param_id.set_protocol_info({**engine.param_id.protocol_info, **changes})


def _evaluate(engine, what, x0):
    """``run``: get_cost_from_params; ``ad``: CasADi's graph cost; ``gradient``: its gradient."""
    pid, x = engine.param_id, np.array([x0])
    call = {"run": pid.get_cost_from_params, "ad": pid.get_cost, "gradient": pid.get_gradient}
    with contextlib.redirect_stdout(io.StringIO()):
        return float(np.ravel(call[what](x))[0])


def _assert_same_costs(used, new, x0=3.0):
    """AD cost, gradient and run cost of an engine used before are a new engine's."""
    for what in ("ad", "gradient", "run"):
        assert _evaluate(used, what, x0) == pytest.approx(_evaluate(new, what, x0), rel=1e-8), what


@pytest.mark.integration
@pytest.mark.parametrize("before", ["run", "ad", "gradient"])
def test_a_warm_up_set_on_a_used_engine_gives_a_new_engines_costs(tmp_path, monkeypatch, before):
    """A warm-up added with set_protocol_info after an evaluation at another x0, with k set by
    params_to_change, then taken away again, gives the costs of an engine built that way."""
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", _RATE_ONLY)
    case = dict(values=_means(5.0), params_to_change={"tank/k": [[1.5, 0.5]]}, do_ad=True)
    used = _engine(tmp_path / "used", "casadi_integrator", **case)
    _evaluate(used, before, 7.0)
    _set_protocol(used, offline_pre_time=1.0)
    warm = _engine(tmp_path / "warm", "casadi_integrator", offline_pre_time=1.0, **case)
    assert _evaluate(warm, "run", 3.0) != pytest.approx(_evaluate(used, "run", 7.0), rel=1e-3)
    _assert_same_costs(used, warm)
    _set_protocol(used, offline_pre_time=None)
    _assert_same_costs(used, _engine(tmp_path / "cold", "casadi_integrator", **case))


@pytest.mark.integration
@pytest.mark.parametrize("offline_pre_time", [None, 1.0])
def test_the_ad_graph_follows_new_values_of_a_protocol_trace(
        tmp_path, monkeypatch, offline_pre_time):
    """set_protocol_info with other values under the same trace name gives a new engine's costs."""
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", _RATE_ONLY)

    def traced(path, values):
        engine = _engine(path, "casadi_integrator", _means(5.0), do_ad=True)
        _set_protocol(engine, offline_pre_time=offline_pre_time,
                      params_to_change={"tank/k": [["k_trace", "k_trace"]]},
                      protocol_traces={"k_trace": {"t": [0.0, 2.0], "values": values}})
        return engine
    used = traced(tmp_path / "used", [1.0, 3.0])
    _evaluate(used, "gradient", 3.0)
    _set_protocol(used, protocol_traces={"k_trace": {"t": [0.0, 2.0], "values": [2.0, 9.0]}})
    _assert_same_costs(used, traced(tmp_path / "new", [2.0, 9.0]))


@pytest.mark.integration
@pytest.mark.parametrize("offline_pre_time", [0.0, 1.0])
@pytest.mark.parametrize("keys", [
    ["tank/x", "tank/x0"], ["tank/x0", "tank/x"]], ids=["state_first", "constant_first"])
@pytest.mark.parametrize("x_value", [7.0, None], ids=["set", "null"])
@pytest.mark.parametrize("solver,do_ad", [("solve_ivp", False), ("casadi_integrator", False),
                                          ("casadi_integrator", True)])
def test_a_state_set_beside_its_constant_keeps_its_own_value(
        tmp_path, solver, do_ad, keys, x_value, offline_pre_time):
    """x starts at 7, or at the model's 2 for null, whatever the order (#966), and w at its
    constant's 5, warmed up or not."""
    entries = {"tank/x": [[x_value]], "tank/x0": [[5.0]]}
    decay = np.exp(-np.linspace(0.0, 1.0, 101))
    y = (x_value or 2.0) * decay + 2.5 + 2.5 * decay
    engine = _engine(tmp_path, solver, [y.mean()], do_ad=do_ad, sim_times=[1.0],
                     params_to_change={key: entries[key] for key in keys},
                     offline_pre_time=offline_pre_time, target="k" if offline_pre_time else "x0")
    # x0 is not calibrated with a warm-up (refused); k = 1 is the model's
    points = (1.0,) if offline_pre_time else (3.0, 4.0)
    assert _cost(engine, points[0]) < 1e-6
    if do_ad:
        for point in points:
            assert float(engine.param_id.get_cost_ca(np.array([point]))) < 1e-6


@pytest.mark.integration
@pytest.mark.parametrize("solver,do_ad", [("CVODE_myokit", False), ("solve_ivp", False),
                                          ("casadi_integrator", False), ("casadi_integrator", True)])
def test_a_calibration_recovers_the_constant(tmp_path, solver, do_ad):
    engine = _engine(tmp_path, solver, _means(5.0), do_ad=do_ad)
    if do_ad:
        _assert_gradient(tmp_path, engine, 3.0, values=_means(5.0))
    with contextlib.redirect_stdout(io.StringIO()):
        engine.run()
    assert float(np.ravel(engine.param_id.best_param_vals)[0]) == pytest.approx(5.0, rel=1e-3)


# x0 = 2 b instead of a constant: the model computes both starts
_COMPUTED = _SHARED.replace(
    '<variable name="x0" units="dimensionless" initial_value="2"/>',
    '<variable name="b" units="dimensionless" initial_value="1"/>'
    '<variable name="x0" units="dimensionless"/>').replace(
    "<apply><eq/><ci>y</ci>",
    '<apply><eq/><ci>x0</ci><apply><times/><cn cellml:units="dimensionless">2</cn><ci>b</ci>'
    "</apply></apply><apply><eq/><ci>y</ci>")


def _warm_means(k, x0=2.0, warm_x0=2.0):
    """Mean of y over 0..1 s, then 1..2 s, after 1 s of warm-up at k = 1 from ``warm_x0``."""
    decay = np.exp(-k * np.linspace(0.0, 2.0, 201))
    x, w = warm_x0 * np.exp(-1.0), warm_x0 / 2 * (1.0 + np.exp(-1.0))
    y = x * decay + x0 / 2 + (w - x0 / 2) * decay
    return [y[:101].mean(), y[100:].mean()]


@pytest.mark.integration
@pytest.mark.parametrize("solver,do_ad", [("CVODE_myokit", False), ("solve_ivp", False),
                                          ("casadi_integrator", False), ("casadi_integrator", True)])
def test_a_warm_up_is_kept_for_states_computed_from_constants(tmp_path, monkeypatch, solver, do_ad):
    """Calibrating k, which no start depends on, keeps the warm-up's end. Before, every
    evaluation started cold (#968)."""
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", _COMPUTED)
    values = _warm_means(2.0)
    engine = _engine(tmp_path / "k", solver, values, do_ad=do_ad, offline_pre_time=1.0, target="k")
    for _ in range(2):
        assert _cost(engine, 2.0) < 1e-6
    if do_ad:
        _assert_gradient(tmp_path / "k", engine, 1.5, values=values, offline_pre_time=1.0,
                         target="k")
    with contextlib.redirect_stdout(io.StringIO()):
        engine.run()
    assert float(np.ravel(engine.param_id.best_param_vals)[0]) == pytest.approx(2.0, rel=1e-2)


@pytest.mark.integration
@pytest.mark.parametrize("solver", list(_SOLVERS))
@pytest.mark.parametrize("computed", [False, True])
@pytest.mark.parametrize("given", [3.0, None])
def test_a_constant_the_protocol_sets_restarts_its_states_cold_after_a_warm_up(
        tmp_path, monkeypatch, solver, computed, given):
    """The constant is not calibrated: a number, or null for the model's own value, starts both
    states from it, in this evaluation and the next (Q-0801)."""
    if computed:
        monkeypatch.setattr(sys.modules[__name__], "_SHARED", _COMPUTED)
    x0 = (2.0 if given is None else given) if not computed else (2.0 if given is None else 2 * given)
    engine = _engine(tmp_path, solver, _means(x0), offline_pre_time=1.0, target="k",
                     params_to_change={f"tank/{'b' if computed else 'x0'}": [[given, given]]})
    for _ in range(2):
        assert _cost(engine, 1.0) < 1e-6


@pytest.mark.integration
@pytest.mark.parametrize("params_to_change", ["none", "null", "null after a number"])
@pytest.mark.parametrize("enters_a_rate", [False, True])
@pytest.mark.parametrize("name", ["x0", "x_init", "b"])
@pytest.mark.parametrize("solver", list(_SOLVERS))
def test_a_warm_up_refuses_a_calibrated_constant_that_starts_a_state(
        tmp_path, monkeypatch, solver, name, enters_a_rate, params_to_change):
    """Whatever its name, whether or not a rate reads it too, and also when params_to_change
    lists it as null (Q-0803)."""
    model = _COMPUTED if name == "b" else _SHARED
    if not enters_a_rate:
        model = model.replace("<divide/><ci>x0</ci>",
                              '<divide/><cn cellml:units="dimensionless">1</cn>')
    start = "x_init" if name == "x_init" else "x0"
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", model.replace("x0", start))
    changes = {"none": {}, "null": {f"tank/{name}": [[None, None]]},
               "null after a number": {f"tank/{name}": [[2.0, None]]}}[params_to_change]
    refusal = (rf"(?s)offline_pre_time can't be used.*tank/{name} starts tank/x: "
               rf"tank/x\(0\) = tank/{start}")
    with pytest.raises(ValueError, match=refusal):
        _engine(tmp_path, solver, _means(5.0), offline_pre_time=1.0, target=name,
                params_to_change=changes)


@pytest.mark.integration
@pytest.mark.parametrize("entry", [
    {"targets": ["tank/k", "tank/b"], "name_for_plotting": "k_b"},
    {"name": "both", "modifies": ["tank/k", "tank/b"], "modifier": "scale",
     "name_for_plotting": "both"}])
@pytest.mark.parametrize("solver", list(_SOLVERS))
def test_a_warm_up_refuses_a_group_with_a_constant_that_starts_a_state(
        tmp_path, monkeypatch, solver, entry):
    """Only the member that starts a state is named: k, in the same entry, starts none."""
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", _COMPUTED)
    engine = _engine(tmp_path, solver, _means(5.0), offline_pre_time=1.0, target="k")
    with pytest.raises(ValueError, match="offline_pre_time can't be used") as refused:
        engine.set_params_for_id([dict(entry, min=0.5, max=10)])
    assert "- tank/b starts tank/x" in str(refused.value)
    assert "- tank/k" not in str(refused.value)


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["CVODE_myokit", "python", "casadi_python", "aadc_python"])
def test_the_refusal_names_each_start_and_its_equation(tmp_path, monkeypatch, backend):
    """b starts x and w through x0 = 2 b; x0 starts both directly; k starts nothing."""
    from libcuflynx.protocol_runners.offline_warm_up import params_that_set_initial_states
    monkeypatch.setattr(sys.modules[__name__], "_CELLML", _COMPUTED)
    h = _helper(tmp_path, backend)

    def equations(name):
        return {state: [(left, right.replace(" ", "").replace(".0", "")) for left, right in eqs]
                for state, eqs in h.state_start_equations(name).items()}

    via_x0 = [("tank/x0", "2*tank/b")]
    assert equations("tank/b") == {"tank/x": [("tank/x(0)", "tank/x0")] + via_x0,
                                   "tank/w": [("tank/w(0)", "tank/x0")] + via_x0}
    assert equations("tank/x0") == {"tank/x": [("tank/x(0)", "tank/x0")],
                                    "tank/w": [("tank/w(0)", "tank/x0")]}
    assert equations("tank/k") == {}
    found = params_that_set_initial_states({"param_names": [["tank/b", "tank/k"], ["tank/x"]]}, h)
    assert {name: [line.replace(" ", "").replace(".0", "") for line in lines]
            for name, lines in found.items()} == {
        "tank/b": ["tank/bstartstank/x:tank/x(0)=tank/x0,tank/x0=2*tank/b;"
                   "tank/w:tank/w(0)=tank/x0,tank/x0=2*tank/b"],
        "tank/x": ["tank/xisastate:itsetsthatstate'sstart"]}


@pytest.mark.unit
@pytest.mark.parametrize("computed", [False, True])
def test_aadc_keeps_the_warm_up(tmp_path, monkeypatch, computed):
    """Setting the constant of a start moves it now, and a reset returns to the warm-up's end;
    another constant moves nothing."""
    if computed:
        monkeypatch.setattr(sys.modules[__name__], "_CELLML", _CELLML.replace(
            '<variable name="x_start" units="dimensionless" initial_value="2"/>',
            '<variable name="b" units="dimensionless" initial_value="1"/>'
            '<variable name="x_start" units="dimensionless"/>').replace(
            '<math xmlns="http://www.w3.org/1998/Math/MathML">',
            '<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><ci>x_start</ci>'
            '<apply><plus/><ci>b</ci><ci>b</ci></apply></apply>'))
    h = _helper(tmp_path, "aadc_python")
    h.run_offline_pre_and_set_default_state(1.0)
    warm = _state(h, "m/x")
    assert warm == pytest.approx(2.0 * np.exp(-0.5), rel=1e-3)
    h.set_param_vals(["m/k"], [0.5])
    assert _state(h, "m/x") == warm
    h.set_param_vals(["m/b" if computed else "m/x_start"], [2.0 if computed else 4.0])
    assert _state(h, "m/x") == 4.0
    h.reset_states()
    assert _state(h, "m/x") == warm
    _, idx = h._resolve_name("m/x_start")
    assert h.init_state_index(idx) is None   # no gradient seed: the start is the warm-up's end


@pytest.mark.integration
def test_aadc_cost_and_gradient_after_a_warm_up(tmp_path, monkeypatch):
    """Both start from the warm-up's end, as Myokit's do."""
    pytest.importorskip("aadc")
    monkeypatch.setitem(_SOLVERS, "aadc_semi_implicit", ("aadc_python", {"method": "rk4"}))
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", _COMPUTED)
    kwargs = dict(values=[3.0], sim_times=[1.0], offline_pre_time=1.0, target="k")
    engine = _engine(tmp_path, "aadc_semi_implicit", do_ad=True, **kwargs)
    myokit = _engine(tmp_path / "cost", "CVODE_myokit", **kwargs)
    assert _cost(engine, 2.5) == pytest.approx(_cost(myokit, 2.5), rel=1e-5)
    _assert_gradient(tmp_path / "gradient", engine, 2.5, **kwargs)


@pytest.mark.integration
@pytest.mark.parametrize("target", ["x0", "b"])
def test_aadc_refuses_a_calibrated_start_with_a_warm_up(tmp_path, monkeypatch, target):
    pytest.importorskip("aadc")
    monkeypatch.setitem(_SOLVERS, "aadc_semi_implicit", ("aadc_python", {"method": "rk4"}))
    if target == "b":
        monkeypatch.setattr(sys.modules[__name__], "_SHARED", _COMPUTED)
    with pytest.raises(ValueError, match=f"(?s)can't be used.*tank/{target} starts tank/x"):
        _engine(tmp_path, "aadc_semi_implicit", [3.0], do_ad=True, sim_times=[1.0],
                offline_pre_time=1.0, target=target)


@pytest.mark.unit
@pytest.mark.parametrize("module", ["emulator_solver_helper", "external_simulation_helper"])
def test_helpers_without_a_model_refuse_by_name_only(module):
    """An emulator or external model has no equations to read, so only the name is checked."""
    from importlib import import_module
    from libcuflynx.param_id.paramID import params_that_set_initial_states
    helper_cls = import_module(f"libcuflynx.solver_wrappers.{module}").SimulationHelper
    info = {"param_names": [["tank/k"], ["tank/x_init"]]}
    assert params_that_set_initial_states(info, object.__new__(helper_cls)) == {"tank/x_init": [
        "tank/x_init is taken as a start from its name (it ends in _init); no state it starts "
        "could be read from this model"]}
@pytest.mark.unit
@pytest.mark.parametrize("backend", ["casadi_python", "python", "CVODE_myokit", "aadc_python"])
def test_an_offline_warm_up_runs_at_a_value_set_on_the_helper(tmp_path, backend):
    """k = 2 set with set_param_vals, then a 0.5 s warm-up and a 0.1 s run: x = 2 exp(-2 * 0.6),
    not the model file's k = 0.5."""
    helper = _helper(tmp_path, backend)
    with contextlib.redirect_stdout(io.StringIO()):
        helper.set_param_vals(["m/k"], [2.0])
        helper.run_offline_pre_and_set_default_state(0.5)
        helper.update_times(0.01, 0.0, 0.1, 0.0)
        assert helper.run()
    x = np.ravel(helper.get_results(["m/x"])[0][0])
    assert x[-1] == pytest.approx(2.0 * np.exp(-1.2), rel=1e-3)   # RK45 at its default tolerances


@pytest.mark.integration
@pytest.mark.parametrize("do_ad", [False, True])
def test_a_warm_up_set_by_set_protocol_info_runs_at_a_value_set_on_the_helper(
        tmp_path, monkeypatch, do_ad):
    """k = 2 set on the solver helper, then a warm-up added with set_protocol_info: CasADi's cost
    is solve_ivp's, after an AD cost and gradient too."""
    monkeypatch.setattr(sys.modules[__name__], "_SHARED", _RATE_ONLY)

    def costs(solver):
        engine = _engine(tmp_path / solver, solver, _means(5.0), do_ad=do_ad and solver != "solve_ivp")
        if do_ad and solver != "solve_ivp":
            _evaluate(engine, "ad", 7.0)
            _evaluate(engine, "gradient", 7.0)
        engine.param_id.sim_helper.set_param_vals(["tank/k"], [2.0])
        _set_protocol(engine, offline_pre_time=1.0)
        return _evaluate(engine, "run", 3.0)
    assert costs("casadi_integrator") == pytest.approx(costs("solve_ivp"), rel=1e-6)
