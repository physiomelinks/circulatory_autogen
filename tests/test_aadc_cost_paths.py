"""The AADC 'tape', 'kernel' and bdf_newton cost paths score the observables the pipeline scores.

Same self-contained set-up as tests/test_vbdf_driver.py (an inline model built through the
pipeline's own ParamID, pre_time > 0). Each path's forward integration is the pipeline's own
for that method, so its cost is compared with get_cost_from_params of the SAME discretisation
and its gradient with a central FD of that cost.

The bug these lock down: the weight vectors are full length over all data_items (zeros on the
other type's rows), but these paths read them -- and cost_type -- by a per-type counter. With a
series listed before the constants every weight shifted by one row; the paths that cannot
score a series also dropped it silently while the pipeline's cost and denominator kept it.
"""
import numpy as np
import pytest

from libcuflynx.param_id import aadc_backend as AB
from test_vbdf_driver import _PROBE_OBS, _probe_pid

# no grouped row (these paths refuse one); alpha and beta act through the rates only
_PARAMS = [{"targets": ["m/alpha"], "min": 0.1, "max": 10.0},
           {"targets": ["m/beta"], "min": 0.01, "max": 2.0}]
_P0 = np.array([5.0, 0.2])
_MIXED = _PROBE_OBS["mixed"]             # series FIRST, a zero-weight item, max/min/range
_CONST = _PROBE_OBS["mixed"][1:]         # the same constants without the series


def _fd(pid, p, rel=1e-6):
    g = np.zeros(len(p))
    for i in range(len(p)):
        h = rel * abs(p[i])
        a = p.copy(); a[i] += h
        b = p.copy(); b[i] -= h
        g[i] = (float(pid.get_cost_from_params(a)) - float(pid.get_cost_from_params(b))) / (2 * h)
    return g


@pytest.mark.integration
@pytest.mark.parametrize("obs", ["mixed", "const"])
def test_tape_rk4_cost_and_grad_match_the_pipeline(aadc_licensed, tmp_path, obs):
    """The generic tape (method rk4): forward and tape are the same discrete scheme, so the
    tape cost IS the pipeline's cost and its gradient IS the FD of that cost."""
    pid = _probe_pid(tmp_path, _MIXED if obs == "mixed" else _CONST, params=_PARAMS,
                     solver_info={"solver": "aadc_semi_implicit", "method": "rk4"})
    cost, grad = AB.cost_and_grad(pid, _P0)
    ref = float(pid.get_cost_from_params(_P0))
    assert abs(cost - ref) <= 1e-10 * abs(ref), (cost, ref)
    fd = _fd(pid, _P0)
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize("method,strategy", [("semi_implicit_signed", "tape"),
                                             ("semi_implicit_signed", "kernel"),
                                             ("bdf_newton", None)])
def test_constant_only_paths_refuse_a_series_instead_of_dropping_it(aadc_licensed, tmp_path,
                                                                    method, strategy):
    si = {"solver": "aadc_semi_implicit", "method": method, "max_step": 0.01}
    if strategy:
        si["gradient_strategy"] = strategy
    if strategy == "kernel":
        pytest.importorskip("aadc_ode")
    pid = _probe_pid(tmp_path, _MIXED, params=_PARAMS, solver_info=si)
    with pytest.raises(NotImplementedError, match="series"):
        AB.cost_and_grad(pid, _P0)


@pytest.mark.integration
@pytest.mark.parametrize("method,strategy,tol", [("semi_implicit_signed", "tape", 1e-3),
                                                 ("bdf_newton", None, 1e-3)])
def test_constant_only_paths_match_the_pipeline_on_constants(aadc_licensed, tmp_path, method,
                                                             strategy, tol):
    """On constants (with a zero-weight item and per-row weights) the cost and gradient track the
    pipeline's own forward of the same method. These paths are not bit-identical to their
    forward (sub-stepping / Newton details), hence the looser bar; a weight or denominator
    error is O(1)."""
    si = {"solver": "aadc_semi_implicit", "method": method, "max_step": 0.01}
    if strategy:
        si["gradient_strategy"] = strategy
    pid = _probe_pid(tmp_path, _CONST, params=_PARAMS, solver_info=si)
    cost, grad = AB.cost_and_grad(pid, _P0)
    ref = float(pid.get_cost_from_params(_P0))
    assert abs(cost - ref) <= tol * abs(ref), (cost, ref)
    np.testing.assert_allclose(grad, _fd(pid, _P0), rtol=10 * tol)


# An *_init parameter (its gradient flows only through the initial state) and a constant that
# acts only through a computed constant (gamma = k / C). Each of these paths used to return an
# exact ZERO for both -- the initial state was seeded from numbers and the computed constants
# were read as recorded numbers -- while the pipeline's cost depends on both.
_INIT_CC_PARAMS = [{"targets": ["m/alpha"], "min": 0.1, "max": 10.0},
                   {"targets": ["m/x_init"], "min": 1.0, "max": 40.0},
                   {"targets": ["m/C"], "min": 1e-3, "max": 1.0}]
_INIT_CC_P0 = np.array([5.0, 20.0, 0.01])


@pytest.mark.integration
@pytest.mark.parametrize("method,strategy,tol", [("rk4", None, 1e-6),
                                                 ("semi_implicit_signed", "tape", 1e-2),
                                                 ("semi_implicit_signed", "kernel", 1e-1),
                                                 ("bdf_newton", None, 1e-2)])
def test_init_and_computed_constant_parameters_get_their_gradient(aadc_licensed, tmp_path,
                                                                  method, strategy, tol):
    """Every component against a central FD of the pipeline's own cost (same method).

    'kernel' is the exception: its cost is its own frozen-diagonal discretisation, ~6 % from
    the pipeline's forward of the same method (its documented fixed offset), so its gradient is
    checked against a central FD of ITS cost, to its known few-% frozen-Jacobian bias -- a zero
    gradient is still 100 % off."""
    si = {"solver": "aadc_semi_implicit", "method": method}
    if method != "rk4":
        si["max_step"] = 0.01
    if strategy:
        si["gradient_strategy"] = strategy
    if strategy == "kernel":
        pytest.importorskip("aadc_ode")
    pid = _probe_pid(tmp_path, _CONST, params=_INIT_CC_PARAMS, solver_info=si)
    _, grad = AB.cost_and_grad(pid, _INIT_CC_P0)
    if strategy == "kernel":
        fd = np.zeros(3)
        for i in range(3):
            h = 1e-6 * abs(_INIT_CC_P0[i])
            a = _INIT_CC_P0.copy(); a[i] += h
            b = _INIT_CC_P0.copy(); b[i] -= h
            fd[i] = (AB.cost_and_grad(pid, a)[0] - AB.cost_and_grad(pid, b)[0]) / (2 * h)
    else:
        fd = _fd(pid, _INIT_CC_P0)
    assert np.all(np.abs(fd) > 0), fd
    np.testing.assert_allclose(grad, fd, rtol=tol)
