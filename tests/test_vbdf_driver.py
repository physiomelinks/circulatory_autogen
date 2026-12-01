"""Tests for the aadc-ode >= 0.15 `vbdf` gradient strategy (aadc_backend).

Two layers:
  * `test_resolve_vbdf_controller_*` — pure unit, always run: the auto controller
    choice (switching -> cvode+switch_stops, smooth -> classic) and the overrides.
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
    # a switching rhs (>=1 Jacobian branch) -> CVODES controller + switch stops
    ctrl, ss = AB._resolve_vbdf_controller({}, branch_count=34)
    assert ctrl == 'cvode' and ss == 'auto'


def test_resolve_vbdf_controller_auto_smooth():
    # a smooth stiff rhs (no branches) -> plain classic controller, stops off
    ctrl, ss = AB._resolve_vbdf_controller({}, branch_count=0)
    assert ctrl == 'classic' and ss == 'off'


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
# Integration: the driver on the 3compartment aadc_python model.
# --------------------------------------------------------------------------- #

def _build_3compartment_pid(tmp_path, resources_dir):
    """A ParamID for the 3compartment aadc_python model, or skip if the pipeline
    cannot generate/run it in this environment."""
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
        "model_type": "aadc_python", "solver": "aadc_semi_implicit",
        "solver_info": {"method": "semi_implicit_signed", "gradient_strategy": "vbdf",
                        "max_step": 1e-3, "jac_lag": 10, "vbdf_rtol": 1e-6},
        "params_for_id_path": os.path.join(str(resources_dir),
                                            "3compartment_params_for_id.json"),
        "param_id_method": "sp_minimize", "do_ad": True,
        "pre_time": 0.1, "sim_time": 0.3, "dt": 0.01, "DEBUG": False,
        "cost_type": "gaussian_MLE",
        "param_id_obs_path": os.path.join(str(resources_dir), "3compartment_obs_data.json"),
        "param_id_output_dir": out, "generated_models_dir": gen,
        "resources_dir": str(resources_dir),
    })
    try:
        if not generate_with_new_architecture(False, inp):
            pytest.skip("3compartment aadc_python generation failed in this environment")
    except Exception as e:  # libCellML / myokit toolchain not fully present
        pytest.skip(f"3compartment generation unavailable: {e}")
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
    assert cache['switch_stops'] == 'auto'


@pytest.mark.integration
@pytest.mark.slow
def test_vbdf_grad_matches_converged_reference_3compartment(aadc_licensed, resources_dir,
                                                            tmp_path):
    """If a converged CVODES reference is available (fair harness results_v4), the
    vbdf cost and gradient match it at matched accuracy (rel < 1e-2). This is the
    right yardstick for an adaptive adjoint; a naive FD is not (it differentiates a
    re-gridded map). Skipped when the reference is not present."""
    import json
    pytest.importorskip("aadc")
    pytest.importorskip("aadc_ode")
    if not AB._vbdf_available():
        pytest.skip("aadc-ode >= 0.15 not installed")
    ref_path = os.environ.get("VBDF_REF_3C")  # path to results_v4/3compartment/reference.json
    if not ref_path or not os.path.exists(ref_path):
        pytest.skip("no converged reference.json (set VBDF_REF_3C to the fair-harness one)")

    ref = json.load(open(ref_path))
    gref = np.asarray(ref["grad"], float)
    gspread = np.asarray(ref.get("grad_rel_spread", np.zeros_like(gref)), float)
    meaningful = np.abs(gref) > np.maximum(10 * gspread, 1e-6 * np.max(np.abs(gref)))

    pid = _build_3compartment_pid(tmp_path, resources_dir)
    p0 = np.array([float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
                   for v in pid.param_init], float)
    cost, grad = AB.cost_and_grad(pid, p0)
    assert abs(cost - ref["cost"]) / abs(ref["cost"]) < 1e-2
    for i in np.where(meaningful)[0]:
        assert abs(grad[i] - gref[i]) / (abs(gref[i]) + 1e-30) < 1e-2


# --------------------------------------------------------------------------- #
# Series observables: Teusink runs through the driver and its series adjoint is
# exact. Built via the fair harness (problems.py), which ships the Teusink
# parameters/obs the devel resources do not; skipped when FAIR_DIR is unset.
# --------------------------------------------------------------------------- #

@pytest.mark.integration
@pytest.mark.slow
def test_vbdf_series_observables_teusink():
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
