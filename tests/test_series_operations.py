"""The series-to-series operations (#545): series_minus_initial, series_over_initial and
series_over_max, registered as user operations and differentiable through the CasADi backend."""
import numpy as np
import pytest

from libcuflynx.param_id import operation_funcs

X = np.array([2.0, 3.0, 5.0, 4.0])
EXPECTED = {
    'series_minus_initial': X - X[0],
    'series_over_initial': X / X[0],
    'series_over_max': X / X.max(),
}


@pytest.mark.unit
@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_series_operation_values(name):
    funcs = operation_funcs.get_operation_funcs_dict_for_mode('numpy')
    out = np.asarray(funcs[name](X), dtype=float)
    assert out.shape == X.shape
    np.testing.assert_allclose(out, EXPECTED[name])


@pytest.mark.unit
@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_series_operation_jacobian_through_casadi(name):
    ca = pytest.importorskip('casadi')
    op = operation_funcs.get_operation_funcs_dict_for_mode('casadi')[name]
    x = ca.SX.sym('x', len(X))
    y = op(x)
    value, jac = ca.Function('f', [x], [y, ca.jacobian(y, x)])(X)
    np.testing.assert_allclose(np.asarray(value).ravel(), EXPECTED[name], rtol=1e-12)
    # the CasADi jacobian matches central differences of the numpy version
    num = operation_funcs.get_operation_funcs_dict_for_mode('numpy')[name]
    h = 1e-6
    fd = np.column_stack([(np.asarray(num(X + h * e)) - np.asarray(num(X - h * e))) / (2 * h)
                          for e in np.eye(len(X))])
    np.testing.assert_allclose(np.asarray(jac), fd, rtol=1e-5, atol=1e-8)
