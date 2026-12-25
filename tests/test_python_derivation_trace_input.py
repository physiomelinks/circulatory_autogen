'''A protocol trace given to a parameter a python derivation reads is refused, not ignored
(#1029); a CellML component follows it.'''

import pytest

from derivation_toy import BACKENDS, costs, toy_model, toy_param_id
from libcuflynx.errors import CAInputError

RAMP = {'protocol_traces': {'ramp': {'t': [0.0, 2.0], 'values': [1.0, 6.0]}}}


def _drives(name):
    return {**RAMP, 'params_to_change': {name: [['ramp']]}}


@pytest.mark.integration
@pytest.mark.parametrize('backend', BACKENDS)
def test_a_traced_input_is_refused_naming_the_derivation(tmp_path, request, backend):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    with pytest.raises(CAInputError, match=r"'drv/k' the protocol trace 'ramp'.*'tau_of_k'"
                                           r".*CellML derivation"):
        toy_param_id(tmp_path, backend, False, ['cell/u'], ((2.0,),), **_drives('drv/k'))


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['myokit', 'casadi'])
def test_a_coupled_component_follows_it_and_other_traces_are_taken(tmp_path, backend):
    followed, = costs(toy_param_id(tmp_path / 'k', backend, True, ['cell/u'], ((2.0,),),
                                   **_drives('drv/k')), (1.0,))
    fixed, = costs(toy_param_id(tmp_path / 'fixed', backend, True, ['cell/u'], ((2.0,),)), (1.0,))
    assert abs(followed - fixed) > 0.1
    # a trace the derivation does not read
    coupled, python = (costs(toy_param_id(tmp_path / 'u', backend, kind, ['drv/k'], ((2.0,),),
                                          **_drives('cell/u')), (3.0,)) for kind in (True, False))
    assert python == pytest.approx(coupled, rel=1e-5)


@pytest.mark.integration
def test_set_param_vals_refuses_it_too(tmp_path):
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = BACKENDS['myokit']
    helper = get_simulation_helper(toy_model(tmp_path, 'myokit', coupled=False), solver,
                                   model_type=model_type, dt=0.01, sim_time=2.0,
                                   solver_info={'solver': solver, **solver_info})
    with pytest.raises(CAInputError, match='tau_of_k'):
        helper.python_derivations.update(['k_drv'], ['ramp'])
