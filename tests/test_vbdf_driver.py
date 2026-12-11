"""Tests for the aadc-ode >= 0.15 `vbdf` gradient strategy (aadc_backend).

Two layers:
  * `test_resolve_vbdf_controller_*` — pure unit, always run: the default controller
    ('cvode', stepping through switches), the 'auto' rule and the overrides.
  * `test_vbdf_*_3compartment` — integration, gated on a licensed `aadc` AND an
    aadc-ode >= 0.15 (`_vbdf_available()`). Builds the 3compartment aadc_python
    model through the pipeline and checks the driver's cost and gradient. Skipped
    where the aadc-ode build or the model toolchain is absent.
"""
import os
import numpy as np
import pytest

from libcuflynx.param_id import aadc_backend as AB


# --------------------------------------------------------------------------- #
# Pure unit: controller selection. No aadc / aadc-ode needed.
# --------------------------------------------------------------------------- #

def test_resolve_vbdf_controller_auto_switching():
    # a switching rhs (>=1 Jacobian branch) -> CVODES controller, stepping THROUGH the switches:
    # located switch stops freeze the crossing times in the adjoint (no switch-time term), and
    # measured against converged references that costs gradient accuracy at no speed gain
    # (docs/aadc-ode-0.15-vbdf-driver.md); stops stay available as an explicit opt-in.
    ctrl, ss = AB._resolve_vbdf_controller({}, branch_count=34)
    assert ctrl == 'cvode' and ss == 'off'
    ctrl, ss = AB._resolve_vbdf_controller({'vbdf_switch_stops': 'auto'}, branch_count=34)
    assert ctrl == 'cvode' and ss == 'auto'


def test_resolve_vbdf_controller_smooth():
    # the default is 'cvode' for a smooth rhs (no branches) too; 'auto' keeps the
    # branch-count rule (smooth -> classic), stops off either way
    ctrl, ss = AB._resolve_vbdf_controller({}, branch_count=0)
    assert ctrl == 'cvode' and ss == 'off'
    ctrl, ss = AB._resolve_vbdf_controller({'vbdf_controller': 'auto'}, branch_count=0)
    assert ctrl == 'classic' and ss == 'off'
    ctrl, ss = AB._resolve_vbdf_controller({'vbdf_controller': 'auto'}, branch_count=34)
    assert ctrl == 'cvode' and ss == 'off'


def test_resolve_vbdf_controller_explicit_overrides():
    ctrl, ss = AB._resolve_vbdf_controller({'vbdf_controller': 'classic'}, branch_count=34)
    assert ctrl == 'classic' and ss == 'off'
    ctrl, ss = AB._resolve_vbdf_controller(
        {'vbdf_controller': 'cvode', 'vbdf_switch_stops': 'off'}, branch_count=0)
    assert ctrl == 'cvode' and ss == 'off'


def test_resolve_vbdf_controller_rejects_bad_value():
    with pytest.raises(ValueError):
        AB._resolve_vbdf_controller({'vbdf_controller': 'nope'}, branch_count=0)


def test_vbdf_is_a_registered_gradient_strategy():
    assert 'vbdf' in AB.GRADIENT_STRATEGIES
    # legacy strategies still resolve
    assert AB.resolve_gradient_strategy(
        'semi_implicit_signed', {'gradient_strategy': 'vbdf'}) == ('semi_implicit_signed', 'vbdf')


# --------------------------------------------------------------------------- #
# Self-contained consistency: the vbdf cost IS the pipeline's cost, and its
# gradient IS the derivative of that cost.
#
# A small smooth model written inline (no files outside the repo), built through
# the pipeline's own ParamID. The pipeline's forward integrator is swapped for a
# converged one (scipy DOP853, rtol 1e-12) so the only thing left between the
# two numbers is the vbdf discretisation (rtol 1e-10). Everything else -- the
# time window and pre_time, which samples are scored, operations, weights and
# their indexing, the weighted-observable denominator, the series alignment and
# its interpolation weights, grouped targets, *_init parameters and computed
# constants -- is the pipeline's code on one side and the driver's on the other.
#
#   dx/dt = alpha x - P,  dy/dt = delta x y - gamma y,  P = beta x y (algebraic),
#   gamma = k / C (computed constant),  x(0) = x_init.
# --------------------------------------------------------------------------- #

_PROBE_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="vbdfprobe">
  <units name="per_second"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="x" units="dimensionless" initial_value="x_init"/>
    <variable name="y" units="dimensionless" initial_value="10"/>
    <variable name="x_init" units="dimensionless" initial_value="20"/>
    <variable name="alpha" units="per_second" initial_value="5"/>
    <variable name="beta" units="per_second" initial_value="0.2"/>
    <variable name="delta" units="per_second" initial_value="0.2"/>
    <variable name="k" units="dimensionless" initial_value="0.03"/>
    <variable name="C" units="second" initial_value="0.01"/>
    <variable name="gamma" units="per_second"/>
    <variable name="P" units="per_second"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>gamma</ci><apply><divide/><ci>k</ci><ci>C</ci></apply></apply>
      <apply><eq/><ci>P</ci><apply><times/><ci>beta</ci><ci>x</ci><ci>y</ci></apply></apply>
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
        <apply><minus/><apply><times/><ci>alpha</ci><ci>x</ci></apply><ci>P</ci></apply>
      </apply>
      <apply><eq/>
        <apply><diff/><bvar><ci>t</ci></bvar><ci>y</ci></apply>
        <apply><minus/><apply><times/><ci>delta</ci><ci>x</ci><ci>y</ci></apply>
                        <apply><times/><ci>gamma</ci><ci>y</ci></apply></apply>
      </apply>
    </math>
  </component>
</model>
"""

# Calibrated: a plain constant, a GROUPED row (one value drives beta AND delta), an
# *_init parameter (its gradient flows through the initial state) and a constant that
# acts only through a computed constant (gamma = k / C).
_PROBE_PARAMS = [
    {"targets": ["m/alpha"], "min": 0.1, "max": 10.0},
    {"targets": ["m/beta", "m/delta"], "min": 0.01, "max": 2.0},
    {"targets": ["m/x_init"], "min": 1.0, "max": 40.0},
    {"targets": ["m/C"], "min": 1e-3, "max": 1.0},
]
_PROBE_P0 = np.array([5.0, 0.2, 20.0, 0.01])
# pre_time 0.5 s (5 steps) before a 2 s scored window, dt 0.1; the series is observed
# every 0.15 s, so every other observation sits half-way between two samples.
_PROBE_TIMES = dict(pre_time=0.5, sim_time=2.0, dt=0.1)


def _item(name, operation, operand, value, std, weight=1.0, data_type="constant", **kw):
    d = dict(data_item_name=name, data_type=data_type, operation=operation,
             operands=[operand], unit="dimensionless", weight=weight, value=value, std=std,
             cost_type="gaussian_MLE", experiment_idx=0, subexperiment_idx=0)
    d.update(kw)
    return d


_SERIES = _item("x series", None, "m/x", list(np.linspace(18.0, 8.0, 10)), 2.0,
                data_type="series", obs_dt=0.15)
_PROBE_OBS = {
    "mean": [_item("mean x", "mean", "m/x", 15.0, 3.0, weight=2.0)],
    "max": [_item("max y", "max", "m/y", 30.0, 2.0)],
    "min": [_item("min P", "min", "m/P", 4.0, 1.0)],              # algebraic operand
    "max_minus_min": [_item("range y", "max_minus_min", "m/y", 20.0, 4.0, weight=0.5)],
    "series": [_SERIES],
    # several observables at once, the series FIRST (weights are indexed by data_item row,
    # not by the per-type counter) and a zero-weight item (excluded from the denominator)
    "mixed": [_SERIES,
              _item("mean x", "mean", "m/x", 15.0, 3.0, weight=2.0),
              _item("unweighted", "mean", "m/y", 1.0, 1.0, weight=0.0),
              _item("max y", "max", "m/y", 30.0, 2.0),
              _item("min P", "min", "m/P", 4.0, 1.0),
              _item("range y", "max_minus_min", "m/y", 20.0, 4.0, weight=0.5)],
}


def _probe_pid(tmp_path, obs_items, vbdf_rtol=1e-10, params=None, solver_info=None):
    """A ParamID on the inline probe model, built by the pipeline. ``params`` /
    ``solver_info`` default to the vbdf set-up (also used for the other AADC paths)."""
    import json
    pytest.importorskip("aadc")
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.param_id.paramID import CVS0DParamID
    cellml = tmp_path / "vbdfprobe.cellml"
    cellml.write_text(_PROBE_CELLML)
    model_path = PythonGenerator(str(cellml), output_dir=str(tmp_path),
                                 module_name="vbdfprobe_aadc", aadc_compat=True).generate()
    obs_path = tmp_path / "obs.json"
    obs_path.write_text(json.dumps({
        "protocol_info": {"pre_times": [_PROBE_TIMES["pre_time"]],
                          "sim_times": [[_PROBE_TIMES["sim_time"]]], "params_to_change": {}},
        "data_items": obs_items}))
    pfi_path = tmp_path / "params_for_id.json"
    pfi_path.write_text(json.dumps({"version": 1, "params": params or _PROBE_PARAMS}))
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    pid = CVS0DParamID.init_from_dict(dict(
        model_path=model_path, model_type="aadc_python", param_id_method="sp_minimize",
        file_name_prefix="vbdfprobe", params_for_id_path=str(pfi_path),
        param_id_obs_path=str(obs_path), solver_info=solver_info or {
            "solver": "aadc_semi_implicit", "method": "semi_implicit_signed",
            "gradient_strategy": "vbdf", "vbdf_rtol": vbdf_rtol},
        do_ad=True, DEBUG=False, param_id_output_dir=str(out), resources_dir=str(tmp_path),
        write_cuflynx_study=False, **_PROBE_TIMES)).param_id
    return pid


def _converged_pipeline_cost(pid, p, rtol=1e-12):
    """The pipeline's own cost (get_cost_from_params: its time grid, operations, weights,
    denominator and series alignment), with its forward integrator replaced by a converged
    one. Nothing of the vbdf driver is involved."""
    from scipy.integrate import solve_ivp
    sh = pid.sim_helper

    def integrate(states, variables_all, total_steps, dt):
        n = sh.STATE_COUNT
        v = list(variables_all)

        def f(t, y):
            r = [0.0] * n
            sh.model.compute_rates(t, list(y), r, v)
            return r
        t_eval = np.arange(total_steps + 1) * dt
        sol = solve_ivp(f, (0.0, t_eval[-1]), np.asarray(states[:n], float), method="DOP853",
                        rtol=rtol, atol=rtol * 1e-3, t_eval=t_eval)
        assert sol.success, sol.message
        return [list(c) for c in sol.y.T][sh.pre_steps:]

    sh._integrate_semi_implicit_signed = integrate   # instance attribute shadows the method
    try:
        return float(pid.get_cost_from_params(np.asarray(p, float)))
    finally:
        del sh._integrate_semi_implicit_signed


def _vbdf_cost_and_grad(pid, p):
    cost, grad = AB.cost_and_grad(pid, np.asarray(p, float))
    # the vbdf driver ran (not a silent fall-back to another strategy)
    assert getattr(pid, "_aadc_vbdf", None) is not None
    return cost, grad


@pytest.mark.integration
@pytest.mark.parametrize("case", sorted(_PROBE_OBS))
def test_vbdf_cost_and_grad_match_the_pipeline_cost(aadc_licensed, tmp_path, case):
    """(a) the vbdf cost equals the pipeline's own cost of the same setup, and (b) every
    gradient component equals a central finite difference of that pipeline cost.

    The comparison is parameter-scaled: p_i * dJ/dp_i is the change in J for a relative change
    in p_i, so components of wildly different magnitude are judged on one scale (an absolute
    filter would drop a small-|dJ/dp| parameter that matters)."""
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    pid = _probe_pid(tmp_path, _PROBE_OBS[case])
    p0 = _PROBE_P0
    cost, grad = _vbdf_cost_and_grad(pid, p0)
    ref = _converged_pipeline_cost(pid, p0)
    assert ref > 1e-3, "a cost near zero would make the comparison vacuous"
    assert abs(cost - ref) <= 1e-7 * abs(ref), (case, cost, ref)

    fd = np.zeros_like(p0)
    for i in range(len(p0)):
        h = 1e-5 * abs(p0[i])
        a = p0.copy(); a[i] += h
        b = p0.copy(); b[i] -= h
        fd[i] = (_converged_pipeline_cost(pid, a) - _converged_pipeline_cost(pid, b)) / (2 * h)
    scaled_fd, scaled_ad = p0 * fd, p0 * grad
    # every parameter matters in every case (no component may be checked against ~0)
    assert np.all(np.abs(scaled_fd) > 1e-3 * np.max(np.abs(scaled_fd))), (case, scaled_fd)
    err = np.abs(scaled_ad - scaled_fd)
    assert np.all(err <= 1e-5 * np.abs(scaled_fd) + 1e-7 * np.max(np.abs(scaled_fd))), \
        (case, grad, fd, err / np.abs(scaled_fd))


@pytest.mark.integration
def test_vbdf_passes_library_warnings_through(aadc_licensed, tmp_path, monkeypatch):
    """A VbdfWarning raised by the integrator's forward solve reaches the caller; the driver
    used to record and drop every one of them."""
    aadc_ode = pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    VbdfWarning = aadc_ode.VbdfWarning
    Real = aadc_ode._aadcode.VbdfIntegrator

    class Warning_(Real):
        def forward(self, *a, **k):
            import warnings
            warnings.warn("probe: forward diagnostic", VbdfWarning)
            return super().forward(*a, **k)

    monkeypatch.setattr(aadc_ode._aadcode, "VbdfIntegrator", Warning_)
    pid = _probe_pid(tmp_path, _PROBE_OBS["mean"], vbdf_rtol=1e-6)
    with pytest.warns(VbdfWarning, match="probe: forward diagnostic"):
        AB.cost_and_grad(pid, _PROBE_P0)


# --------------------------------------------------------------------------- #
# Integration: the driver on the 3compartment aadc_python model.
# --------------------------------------------------------------------------- #

def _p_vector(pid):
    """One float per calibrated row (a grouped row's shared value)."""
    return np.array([float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
                     for v in pid.param_init], float)


def _build_3compartment_pid(tmp_path, resources_dir, pre_time=0.1, sim_time=0.3, dt=0.01,
                            model_type="aadc_python", solver="aadc_semi_implicit",
                            solver_info=None):
    """A ParamID for the 3compartment aadc_python model.

    Skips only when the generation toolchain is genuinely absent (libCellML / aadc not
    importable). Any other failure -- generation returning False, an exception inside the
    generator or the ParamID -- is a real failure and is reported as one, not hidden as a
    skip."""
    pytest.importorskip("libcellml")
    pytest.importorskip("aadc" if model_type == "aadc_python" else "casadi")
    from libcuflynx.utilities.utility_funcs import get_default_inp_data_dict
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from libcuflynx.param_id.paramID import CVS0DParamID

    gen = str(tmp_path / "gen"); out = str(tmp_path / "out")
    os.makedirs(gen, exist_ok=True); os.makedirs(out, exist_ok=True)
    # Current libcuflynx reads parameters and params_for_id as nested JSON (a CSV
    # is refused); the JSON forms ship in resources/ on devel.
    inp = get_default_inp_data_dict("3compartment", "3compartment_parameters.json",
                                    str(resources_dir))
    inp.update({
        "model_type": model_type, "solver": solver,
        "solver_info": solver_info or {"method": "semi_implicit_signed",
                                       "gradient_strategy": "vbdf",
                                       "max_step": 1e-3, "jac_lag": 10, "vbdf_rtol": 1e-6},
        "params_for_id_path": os.path.join(str(resources_dir),
                                            "3compartment_params_for_id.json"),
        "param_id_method": "sp_minimize", "do_ad": True,
        "pre_time": pre_time, "sim_time": sim_time, "dt": dt, "DEBUG": False,
        "cost_type": "gaussian_MLE",
        "param_id_obs_path": os.path.join(str(resources_dir), "3compartment_obs_data.json"),
        "param_id_output_dir": out, "generated_models_dir": gen,
        "resources_dir": str(resources_dir),
    })
    assert generate_with_new_architecture(False, inp), \
        f"3compartment {model_type} generation failed"
    pid = CVS0DParamID.init_from_dict(inp).param_id
    pid.param_init = pid.sim_helper.get_init_param_vals(pid.param_id_info["param_names"])
    return pid


@pytest.mark.integration
@pytest.mark.slow
def test_vbdf_cost_and_grad_3compartment(aadc_licensed, resources_dir, tmp_path):
    """The vbdf driver produces a finite cost and gradient, and auto-selects the
    CVODES controller on the switching 3compartment model."""
    pytest.importorskip("aadc")
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 (vbdf with controller/switch_stops) not installed")

    pid = _build_3compartment_pid(tmp_path, resources_dir)
    p0 = np.array([float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
                   for v in pid.param_init], float)

    cost, grad = AB.cost_and_grad(pid, p0)
    assert np.isfinite(cost)
    assert grad.shape == (len(p0),)
    assert np.all(np.isfinite(grad))
    # switching model -> cvode controller chosen automatically
    cache = pid._aadc_vbdf
    assert int(cache['f'].jacobian_branch_count) > 0
    assert cache['controller'] == 'cvode'
    assert cache['switch_stops'] == 'off'


_REF_3C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "references",
                       "vbdf_3compartment_reference.json")


@pytest.mark.integration
@pytest.mark.slow
def test_vbdf_grad_matches_converged_reference_3compartment(aadc_licensed, resources_dir,
                                                            tmp_path):
    """On the switching 3compartment model the vbdf cost and EVERY gradient component match a
    converged reference of the same setup.

    The reference (tests/data/references/vbdf_3compartment_reference.json, generated by
    scripts/make_vbdf_3compartment_reference.py) is the pipeline's own cost with the forward
    integrated by scipy BDF at rtol 1e-10/1e-11, differentiated by central FD at two steps; its
    spread over those is stored per component. It is independent of aadc-ode. The setup
    (window, parameters) is read from the fixture and the test refuses a fixture whose p0
    differs from the model it builds."""
    import json
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    ref = json.load(open(_REF_3C))
    pid = _build_3compartment_pid(tmp_path, resources_dir, **ref["setup"])
    p0 = _p_vector(pid)
    np.testing.assert_allclose(p0, ref["p0"], rtol=1e-12,
                               err_msg="fixture is for a different setup; regenerate it")
    pid.sim_helper.solver_info["vbdf_rtol"] = 1e-8
    cost, grad = AB.cost_and_grad(pid, p0)
    gref = np.asarray(ref["grad"], float)
    spread = np.asarray(ref["grad_rel_spread"], float)

    assert abs(cost - ref["cost"]) <= 1e-6 * abs(ref["cost"]), (cost, ref["cost"])
    # Parameter-scaled: p_i dJ/dp_i is the cost change per relative change of p_i, so a
    # parameter with a tiny |dJ/dp| in SI units (E_lv_A ~ 1e-8 per Pa/m3) is still judged.
    scaled = np.abs(p0 * gref)
    assert np.all(scaled > 1e-3 * scaled.max()), "every component is meaningful here"
    rel = np.abs(grad - gref) / np.abs(gref)
    tol = np.maximum(1e-3, 5 * spread)
    assert np.all(rel <= tol), dict(rel=rel.tolist(), tol=tol.tolist(), grad=grad.tolist())


# --------------------------------------------------------------------------- #
# Series observables: Teusink runs through the driver and its series adjoint is
# exact. Built via the fair harness (problems.py), which ships the Teusink
# parameters/obs the devel resources do not; skipped when FAIR_DIR is unset.
# --------------------------------------------------------------------------- #

@pytest.mark.integration
@pytest.mark.slow
def test_vbdf_series_observables_teusink(aadc_licensed):
    """Teusink uses four *series* observables (G6P/F16P/PYR/NADH). The vbdf driver
    (1) accepts them instead of raising NotImplementedError, and (2) its exact
    discrete adjoint of the series cost matches central finite differences of the
    same cost. The obs_data is synthetic, so the cost is ~0 at p0 (sim==obs); the
    adjoint is checked at a perturbed point where the cost is non-zero."""
    pytest.importorskip("aadc")
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    fair = os.environ.get("FAIR_DIR")
    if not fair or not os.path.exists(os.path.join(fair, "problems.py")):
        pytest.skip("no fair harness (set FAIR_DIR to benchmarks/fair for the Teusink model)")
    import sys
    sys.path.insert(0, fair)
    import problems as P
    P.pin_threads()
    work = os.environ.get("WP_WORK", "/tmp/wp_fair_test")
    pa = P.aadc_pid("Teusink", work)
    p0 = np.array([float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
                   for v in pa.param_init], float)
    pa.sim_helper.solver_info["gradient_strategy"] = "vbdf"
    pa.sim_helper.solver_info["vbdf_rtol"] = 1e-8

    # (1) runs (series accepted) and is ~0 at the synthetic-obs minimum
    c0, g0 = AB.cost_and_grad(pa, p0)
    assert np.isfinite(c0) and g0.shape == (len(p0),)
    assert abs(c0) < 1e-6  # synthetic obs: sim == obs at p0

    # (2) exact series adjoint at a perturbed, non-zero-cost point
    rng = np.random.default_rng(1)
    pp = p0 * (1.0 + 0.15 * rng.standard_normal(len(p0)))
    c, g = AB.cost_and_grad(pa, pp)
    assert c > 1e-6
    fd = np.zeros_like(pp)
    for i in range(len(pp)):
        h = 1e-6 * max(abs(pp[i]), 1e-8)
        a = pp.copy(); a[i] += h
        b = pp.copy(); b[i] -= h
        cp, _ = AB.cost_and_grad(pa, a)
        cm, _ = AB.cost_and_grad(pa, b)
        fd[i] = (cp - cm) / (2 * h)
    scale = max(np.max(np.abs(fd)), 1e-30)
    for i in range(len(pp)):
        if abs(fd[i]) > 1e-6 * scale:
            assert abs(g[i] - fd[i]) / (abs(fd[i]) + 1e-30) < 1e-3


def test_vbdf_default_rtol_is_the_validated_one():
    """The default tolerance is the one the validation backs (every gradient component of the
    four benchmark models within 1e-4 of converged CVODES), and the schema advertises the same
    number the driver uses."""
    from libcuflynx.parsers.PrimitiveParsers import SOLVER_INFO_FIELDS
    assert AB._resolve_vbdf_rtol({}) == 1e-8
    assert AB._resolve_vbdf_rtol({'vbdf_rtol': 1e-6}) == 1e-6
    fields = [f for group in SOLVER_INFO_FIELDS.values() for f in group
              if f.get('name') == 'vbdf_rtol']
    assert fields and all(f['default'] == AB._resolve_vbdf_rtol({}) for f in fields)


def test_vbdf_default_scale_floor_is_the_validated_one():
    """The per-state error-scale floor the driver hands aadc-ode's nominal_scale. aadc-ode's
    own default (1e-12) made control_parasymp take ~460k steps / ~260 s per cost+gradient
    (Newton failing on ~1e-7 states held to ~1e-18 absolute); 1e-9 takes 11.5k steps / 2.4 s
    and is the most accurate floor measured on all four benchmark models. The schema
    advertises the same number."""
    from libcuflynx.parsers.PrimitiveParsers import SOLVER_INFO_FIELDS
    assert AB._resolve_vbdf_scale_floor({}) == 1e-9
    assert AB._resolve_vbdf_scale_floor({'vbdf_scale_floor': 1e-6}) == 1e-6
    fields = [f for group in SOLVER_INFO_FIELDS.values() for f in group
              if f.get('name') == 'vbdf_scale_floor']
    assert fields and all(f['default'] == AB._resolve_vbdf_scale_floor({}) for f in fields)


@pytest.mark.integration
def test_vbdf_passes_the_scale_floor_to_nominal_scale(aadc_licensed, tmp_path, monkeypatch):
    aadc_ode = pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    seen = []
    real = aadc_ode.vbdf.nominal_scale

    def spy(*a, **k):
        seen.append(k.get('floor_rel'))
        return real(*a, **k)
    monkeypatch.setattr(aadc_ode.vbdf, "nominal_scale", spy)
    pid = _probe_pid(tmp_path, _PROBE_OBS["mean"], vbdf_rtol=1e-6)
    AB.cost_and_grad(pid, _PROBE_P0)
    assert seen == [1e-9]
    pid.sim_helper.solver_info['vbdf_scale_floor'] = 1e-6   # a changed floor re-scales
    AB.cost_and_grad(pid, _PROBE_P0)
    assert seen == [1e-9, 1e-6]


def test_resolve_vbdf_gradient():
    assert AB._resolve_vbdf_gradient({}) == AB.DEFAULT_VBDF_GRADIENT
    assert AB._resolve_vbdf_gradient({'vbdf_gradient': 'tangent'}) == 'tangent'
    assert AB._resolve_vbdf_gradient({'vbdf_gradient': 'adjoint'}) == 'adjoint'
    with pytest.raises(ValueError):
        AB._resolve_vbdf_gradient({'vbdf_gradient': 'fd'})


@pytest.mark.integration
def test_vbdf_tangent_and_adjoint_give_the_same_gradient(aadc_licensed, tmp_path):
    """vbdf_gradient 'tangent' (forward sensitivities) and 'adjoint' differentiate the same
    discrete solution: on the mixed observables, with a grouped row, an *_init parameter and a
    computed-constant parameter, the two gradients agree to round-off and the costs are equal."""
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    out = {}
    for mode in ("adjoint", "tangent"):
        si = {"solver": "aadc_semi_implicit", "method": "semi_implicit_signed",
              "gradient_strategy": "vbdf", "vbdf_rtol": 1e-8, "vbdf_gradient": mode}
        (tmp_path / mode).mkdir()
        pid = _probe_pid(tmp_path / mode, _PROBE_OBS["mixed"], solver_info=si)
        out[mode] = _vbdf_cost_and_grad(pid, _PROBE_P0)
    (c_a, g_a), (c_t, g_t) = out["adjoint"], out["tangent"]
    assert c_t == pytest.approx(c_a, rel=1e-12)
    scale = np.abs(np.asarray(g_a) * _PROBE_P0).max()
    np.testing.assert_allclose(np.asarray(g_t) * _PROBE_P0, np.asarray(g_a) * _PROBE_P0,
                               rtol=0, atol=1e-9 * scale)


@pytest.mark.integration
def test_vbdf_follows_a_change_of_a_constant_it_does_not_calibrate(aadc_licensed, tmp_path):
    """The vbdf kernels bake every non-calibrated variable in as a float. Kept across a change
    of one (here k, which feeds the computed constant gamma = k / C) they integrated the old
    model and returned the old cost (#265). The driver re-records when such a value changes:
    the cost after the change equals a fresh driver's at the new value."""
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    obs = _PROBE_OBS["mixed"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    pid = _probe_pid(tmp_path / "a", obs)
    c_before, _ = _vbdf_cost_and_grad(pid, _PROBE_P0)
    pid.sim_helper.set_param_vals(["m/k"], [0.09])
    c_after, g_after = _vbdf_cost_and_grad(pid, _PROBE_P0)

    fresh = _probe_pid(tmp_path / "b", obs)
    fresh.sim_helper.set_param_vals(["m/k"], [0.09])
    c_fresh, g_fresh = _vbdf_cost_and_grad(fresh, _PROBE_P0)
    assert abs(c_after - c_before) > 1e-3 * abs(c_before), "k does not move the cost"
    assert c_after == pytest.approx(c_fresh, rel=1e-10)
    np.testing.assert_allclose(g_after, g_fresh, rtol=1e-8)


@pytest.mark.integration
def test_vbdf_refuses_rates_that_depend_on_time(aadc_licensed, tmp_path, monkeypatch):
    """The vbdf kernels are recorded at t = 0 and have no time input, so on a model whose
    rates read the time they would integrate the system frozen at t = 0 (#359). Refused,
    naming the strategy, until aadc-ode's Kernel takes the time."""
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    import sys
    rate_x = '<apply><minus/><apply><times/><ci>alpha</ci><ci>x</ci></apply><ci>P</ci></apply>'
    forced = ('<apply><minus/><apply><times/><ci>alpha</ci><ci>x</ci>'
              '<apply><cos/><ci>t</ci></apply></apply><ci>P</ci></apply>')
    assert rate_x in _PROBE_CELLML
    monkeypatch.setattr(sys.modules[__name__], "_PROBE_CELLML",
                        _PROBE_CELLML.replace(rate_x, forced))
    pid = _probe_pid(tmp_path, _PROBE_OBS["mean"])
    with pytest.raises(NotImplementedError, match="gradient_strategy 'vbdf'.*depend on the variable"):
        AB.cost_and_grad(pid, _PROBE_P0)
