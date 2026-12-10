"""The x axis of a constant drawn on a figure of its own (obs_data_helpers)."""
import pytest

from libcuflynx.utilities.obs_data_helpers import (
    SEPARATE_VS_PARAMS_TO_CHANGE, SEPARATE_VS_SUBEXP, VALID_PLOT_TYPES,
    separate_feature_axis, subexp_input)

pytestmark = pytest.mark.unit


def test_subexp_input_is_the_first_entry_numeric_in_each_subexp_and_varying():
    ptc = {"a/trace": [["tr", "tr"]],            # a trace name
           "a/same": [[1.0, 1.0]],               # the same in every subexperiment
           "a/gap": [[1.0, None]],               # not set in one
           "a/k": [[0.5, 2.0], [3.0, 3.0]],
           "a/m": [[7, 8]]}
    assert subexp_input(ptc, 0) == ("a/k", [0.5, 2.0])
    assert subexp_input(ptc, 1) is None
    assert subexp_input(ptc, 2) is None
    assert subexp_input({}, 0) is None
    assert subexp_input(None, 0) is None


def test_the_axis_is_the_input_for_separate_vs_params_to_change_only():
    ptc = {"a/k": [[0.5, 2.0, 4.0]]}
    assert separate_feature_axis(SEPARATE_VS_PARAMS_TO_CHANGE, ptc, 0, [0, 2]) == (
        [0.5, 4.0], "a/k", 3.5)
    assert separate_feature_axis(SEPARATE_VS_SUBEXP, ptc, 0, [0, 2]) == (
        [0.0, 2.0], "subexperiment", 1.0)


def test_without_an_input_the_axis_is_the_subexperiment_index():
    assert separate_feature_axis(SEPARATE_VS_PARAMS_TO_CHANGE, {"a/k": [[1.0, 1.0]]}, 0,
                                 [0, 1]) == ([0.0, 1.0], "subexperiment", 1.0)


def test_it_is_a_valid_plot_type():
    assert SEPARATE_VS_PARAMS_TO_CHANGE in VALID_PLOT_TYPES
