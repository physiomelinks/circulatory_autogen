"""The optimisers' finite-difference gradient stays inside the normalised box (CUFLynx#356)."""
import numpy as np
import pytest

from libcuflynx.param_id.optimisers import fd_gradient_in_box

pytestmark = pytest.mark.unit


def _recording(f):
    seen = []

    def cost(q):
        seen.append(np.array(q, dtype=float))
        return f(q)
    return cost, seen


def test_at_the_upper_bound_the_step_is_taken_backward():
    cost, seen = _recording(lambda q: float(3 * q[0] + 5 * q[1] ** 2))
    q = np.array([1.0, 0.5])
    grad = fd_gradient_in_box(q, cost, epsilon=1e-6)
    assert all(np.all(p <= 1.0) and np.all(p >= 0.0) for p in seen)
    np.testing.assert_allclose(grad, [3.0, 5.0], rtol=1e-4)


def test_inside_the_box_it_is_a_forward_difference():
    cost, seen = _recording(lambda q: float(np.sum(q ** 2)))
    q = np.array([0.2, 0.0])
    grad = fd_gradient_in_box(q, cost, epsilon=1e-6)
    np.testing.assert_allclose(grad, [0.4, 0.0], atol=1e-5)
    # one base evaluation and one forward step per parameter, as approx_fprime
    assert len(seen) == 3 and all(np.all(p >= q) for p in seen)
