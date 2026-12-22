'''Forward sensitivities through the C interface (cf_set_sensitivity_parameters, cf_run_sensitivities) of a
generated cpp model without PDE modules: the 3compartment model, whose states start at constants.
tests/test_pde_capi.py checks a model with PDE modules.'''

import numpy as np
import pytest

from test_cpp_template_generator import _cmake_build, _generation_inputs
from test_pde_capi import Capi, assert_sensitivities_match_differences

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_sensitivities_of_a_0d_model_match_differences_initial_states_included(user_inputs_dir, resources_dir,
                                                                              tmp_path):
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, '3compartment', 'CVODE',
                             pre_time=0.0, sim_time=2.0, dt=0.01)
    assert generate_with_new_architecture(False, inp)
    model = tmp_path / 'generated_models' / '3compartment'
    _cmake_build(model, model / 'build')
    capi = Capi(model)
    assert capi.lib.cf_set_tolerances(capi.h, 1e-10, 1e-12, 1e-3, 500000) == 0
    names = ['heart/q_lv', 'aortic_root/q_C', 'systemic_T/v']
    parameters = ['E_lv_A', 'systemic_T/R_T', 'aortic_root/C', 'q_lv_init']
    S = assert_sensitivities_match_differences(capi, np.linspace(0.0, 2.0, 201), parameters, names, 1e-4)
    # heart/q_lv starts at q_lv_init
    assert np.allclose(S[0, :, 0], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-8)
