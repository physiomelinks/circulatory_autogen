"""
CVODE_myokit on a state whose initial value depends on constants through computed variables:
``x(0) = x_init``, ``x_init = a * b_init``, ``b_init = 10^log10_b`` and ``dx/dt = -k x``
(``test_inputs/resources/initial_value_chain.cellml``), so ``x = a 10^log10_b exp(-k t)``.
"""
import os

import numpy as np
import pytest

from libcuflynx.solver_wrappers import get_simulation_helper

K = 0.5


@pytest.fixture
def helper(resources_dir):
    return get_simulation_helper(
        model_path=os.path.join(resources_dir, 'initial_value_chain.cellml'),
        solver='CVODE_myokit', model_type='cellml_only', dt=0.1, sim_time=1.0,
        solver_info={'solver': 'CVODE_myokit', 'rtol': 1e-9, 'atol': 1e-12})


def _x(helper):
    t = np.asarray(helper.get_time()).ravel()
    return t, np.asarray(helper.get_results([['main/x']], flatten=True)).ravel()


@pytest.mark.unit
def test_a_constant_moves_a_state_initialised_through_computed_variables(helper):
    helper.reset_and_clear()
    helper.set_param_vals(['main/a', 'main/log10_b'], [2.0, 1.0])
    assert helper.run()
    t, x = _x(helper)
    np.testing.assert_allclose(x, 20.0 * np.exp(-K * t), rtol=1e-6)


@pytest.mark.unit
def test_fsa_with_only_initial_value_constants_leaves_them_to_finite_differences(helper):
    """Constants that reach the dynamics only through an initial value cannot be CVODES
    independents; with none left, the run still gives the trace and no sensitivities."""
    helper.enable_fsa(['main/x'], ['main/a', 'main/log10_b'])
    assert helper.get_fsa_ineligible_params() == ['main/a', 'main/log10_b']
    helper.reset_and_clear()
    helper.set_param_vals(['main/a', 'main/log10_b'], [2.0, 1.0])
    assert helper.run()
    t, x = _x(helper)
    np.testing.assert_allclose(x, 20.0 * np.exp(-K * t), rtol=1e-6)
    assert helper.get_sensitivities(['main/x'], ['main/a', 'main/log10_b']) == {'main/x': {}}
