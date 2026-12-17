"""The AADC gradient refuses grouped rows and modifiers rather than answering for the first
member only (#391). Needs no AADC licence: the refusal comes before anything is taped."""
import types

import pytest

from libcuflynx.param_id import aadc_backend


class _UntouchedHelper:
    """A sim helper that fails the test if the gradient gets as far as setting values. Its
    solver_info (a non-vbdf method) is the one thing it may be asked: gradient_strategy 'vbdf'
    differentiates grouped rows, so a group is refused only for the other paths."""

    solver_info = {"method": "rk4"}

    def __getattr__(self, name):
        raise AssertionError(f"the AADC gradient reached sim_helper.{name} before refusing")


def _pid(param_id_info):
    return types.SimpleNamespace(sim_helper=_UntouchedHelper(), param_id_info=param_id_info)


@pytest.mark.unit
@pytest.mark.parametrize("param_id_info, named", [
    ({"param_names": [["R_a", "R_b"], ["C_c"]]}, "grouped rows [['R_a', 'R_b']]"),
    ({"param_names": [["R_a", "R_b"]],
      "modifiers": [{"name": "R_scale", "index": 0, "modifier": "scale"}]},
     "modifier entries ['R_scale']"),
])
def test_grouped_rows_and_modifiers_are_refused(param_id_info, named):
    with pytest.raises(NotImplementedError) as excinfo:
        aadc_backend.cost_and_grad(_pid(param_id_info), [1.0] * len(param_id_info["param_names"]))
    message = str(excinfo.value)
    assert named in message
    assert "casadi_python" in message and "do_ad: false" in message


@pytest.mark.unit
def test_single_member_entries_pass():
    aadc_backend.refuse_grouped_entries({"param_names": ["R_a", ["C_c"]], "modifiers": []})
