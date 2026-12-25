'''Forward sensitivities through the C interface (cf_set_sensitivity_parameters, cf_run_sensitivities) of a
generated cpp model without PDE modules: the 3compartment model, whose states start at constants.
tests/test_pde_capi.py checks a model with PDE modules.'''

import ctypes

import numpy as np
import pytest

from test_cpp_template_generator import _cmake_build, _generation_inputs
from test_pde_capi import Capi, assert_sensitivities_match_differences

pytestmark = [pytest.mark.integration, pytest.mark.slow]

NAMES = ['heart/q_lv', 'aortic_root/q_C', 'systemic_T/v']


@pytest.fixture(scope='module')
def capi(user_inputs_dir, resources_dir, tmp_path_factory):
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    tmp_path = tmp_path_factory.mktemp('capi_sensitivities')
    inp = _generation_inputs(user_inputs_dir, resources_dir, tmp_path, '3compartment', 'CVODE',
                             pre_time=0.0, sim_time=2.0, dt=0.01)
    assert generate_with_new_architecture(False, inp)
    model = tmp_path / 'generated_models' / '3compartment'
    _cmake_build(model, model / 'build')
    capi = Capi(model)
    assert capi.lib.cf_set_tolerances(capi.h, 1e-10, 1e-12, 1e-3, 500000) == 0
    return capi


def test_sensitivities_of_a_0d_model_match_differences_initial_states_included(capi):
    parameters = ['E_lv_A', 'systemic_T/R_T', 'aortic_root/C', 'q_lv_init']
    S = assert_sensitivities_match_differences(capi, np.linspace(0.0, 2.0, 201), parameters, NAMES, 1e-4)
    # heart/q_lv starts at q_lv_init
    assert np.allclose(S[0, :, 0], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-8)


def test_a_failed_sensitivity_run_names_the_parameters_whose_value_is_0(capi):
    '''aortic_root/q_C_init is 0, so its sensitivity is scaled as if it were 1, far above the volumes'
    1e-4, and held to the plain atol: the steps run out, also at a looser rtol. As the error says, it
    runs at a small non-zero value, or at 0 with a looser atol.'''
    times = np.linspace(0.0, 2.0, 21)
    parameters = ['E_lv_A', 'aortic_root/q_C_init']
    flag, _, _ = capi.sensitivities(times, parameters, NAMES, check=False)
    message = capi.error()
    assert flag < 0 and 'CV_TOO_MUCH_WORK' in message
    assert 'aortic_root/q_C_init' in message and 'value is 0' in message and 'E_lv_A' not in message
    capi.set(**{'aortic_root/q_C_init': 1e-6})
    try:
        capi.sensitivities(times, parameters, NAMES)
    finally:
        capi.set(**{'aortic_root/q_C_init': 0.0})
    try:
        assert capi.lib.cf_set_tolerances(capi.h, 1e-6, 1e-12, 1e-3, 500000) == 0
        assert capi.sensitivities(times, parameters, NAMES, check=False)[0] < 0
        assert capi.lib.cf_set_tolerances(capi.h, 1e-10, 1e-9, 1e-3, 500000) == 0
        capi.sensitivities(times, parameters, NAMES)
    finally:
        assert capi.lib.cf_set_tolerances(capi.h, 1e-10, 1e-12, 1e-3, 500000) == 0


def test_cf_step_after_a_sensitivity_run_integrates_the_states_alone(capi):
    '''From the same snapshot, cf_step takes the same steps after cf_run_sensitivities as after cf_run:
    the sensitivities (whose error control would change the steps) are off once a run ends.'''
    lib = capi.lib
    lib.cf_step.argtypes, lib.cf_step.restype = [ctypes.c_void_p, ctypes.c_double], ctypes.c_int
    lib.cf_snapshot.argtypes = lib.cf_drop_snapshot.argtypes = [ctypes.c_void_p]
    lib.cf_restore.argtypes, lib.cf_restore.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    lib.cf_value.argtypes, lib.cf_value.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], ctypes.c_double
    lib.cf_lookup.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    is_state = ctypes.c_int()
    watch = [lib.cf_lookup(n.encode(), ctypes.byref(is_state)) for n in NAMES]

    def steps():
        assert lib.cf_restore(capi.h, 1) == 0, capi.error()
        for _ in range(20):
            assert lib.cf_step(capi.h, 0.05) == 0, capi.error()
        return [lib.cf_value(capi.h, i, 1) for i in watch]

    times = np.linspace(0.0, 0.5, 6)
    capi.run(times)
    lib.cf_snapshot(capi.h)
    try:
        after_run = steps()
        assert steps() == after_run
        capi.sensitivities(times, ['E_lv_A', 'systemic_T/R_T'], NAMES)
        assert steps() == after_run
    finally:
        lib.cf_drop_snapshot(capi.h)
