"""max_first_half is the maximum of the first half of the trace (#779)."""
import numpy as np
import pytest
from libcuflynx.funcs.operation_funcs_user import max_first_half, max_in_range

pytestmark = pytest.mark.unit


def test_max_first_half_is_the_max_of_the_first_half(capsys):
    x = np.array([1.0, 5.0, 2.0, 0.0, 9.0, 3.0])
    assert max_first_half(x) == max_in_range(x, 0.0, 0.5) == 5.0
    assert capsys.readouterr().out == ""
