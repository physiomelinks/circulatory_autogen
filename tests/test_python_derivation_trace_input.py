'''A protocol trace given to a parameter a python derivation reads is refused, not ignored
(#1029); a CellML component follows it.'''

import numpy as np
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


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['myokit', 'casadi'])
def test_a_trace_on_a_derivations_output_is_taken_run_after_run(tmp_path, backend):
    """A parameter a python derivation sets at load, then traced by a protocol: reset_and_clear
    leaves the trace driving it (#1098: Myokit's stopped with 'is not a literal')."""
    from libcuflynx.protocol_runners.protocol_runner import ProtocolRunner
    solver, model_type, solver_info = BACKENDS[backend]
    protocol = {**RAMP, 'pre_times': [0.0], 'sim_times': [[1.0]],
                'params_to_change': {'cell/tau': [['ramp']]}}

    def end_of_x(runner):
        _, results, _ = runner.run_protocols(protocol_info=protocol,
                                             result_variables=[['cell/x']])
        return float(np.ravel(results[0][0])[-1])

    def runner(folder):
        (tmp_path / folder).mkdir()
        return ProtocolRunner(toy_model(tmp_path / folder, backend, coupled=False), solver=solver,
                              inp_data_dict={'dt': 0.01,
                                             'solver_info': {'solver': solver, **solver_info}},
                              model_type=model_type)

    again = runner('again')
    first = end_of_x(again)
    assert end_of_x(again) == pytest.approx(first, rel=1e-12)
    assert end_of_x(runner('fresh')) == pytest.approx(first, rel=1e-12)
    # and through a calibration: the same cost at the same point, after another
    engine = toy_param_id(tmp_path / 'cal', backend, False, ['cell/x_init'],
                          **_drives('cell/tau'))
    a, _, b = costs(engine, (2.0,), (3.0,), (2.0,))
    assert b == pytest.approx(a, rel=1e-12)


@pytest.mark.integration
def test_a_constant_set_then_traced_is_left_to_its_trace_by_reset_and_clear(tmp_path):
    """Myokit: a constant set as a number, then bound to a trace, is not set back with
    set_constant (#1098)."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = BACKENDS['myokit']
    helper = get_simulation_helper(toy_model(tmp_path, 'myokit', coupled=True), solver,
                                   model_type=model_type, dt=0.01, sim_time=1.0,
                                   solver_info={'solver': solver, **solver_info})
    helper.set_param_vals(['cell/u'], [2.0])
    assert helper.run()
    helper.set_protocol_info({**RAMP, 'pre_times': [0.0], 'sim_times': [[1.0]],
                              'params_to_change': {'cell/u': [['ramp']]}})

    def traced():
        helper.set_param_vals(['cell/u'], ['ramp'])
        helper.reset_states()
        assert helper.run()
        x = float(np.ravel(helper.get_results([['cell/x']])[0][0])[-1])
        helper.reset_and_clear()
        return x

    assert traced() == traced()


@pytest.mark.integration
def test_a_constant_traced_then_untraced_is_back_at_the_models_value(tmp_path):
    """Myokit: a constant set as a number, then traced, then left out of a later protocol, runs
    at the model's value, not at the number written before the trace (#1098)."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = BACKENDS['myokit']

    def helper(folder):
        (tmp_path / folder).mkdir()
        return get_simulation_helper(toy_model(tmp_path / folder, 'myokit', coupled=True),
                                     solver, model_type=model_type, dt=0.01, sim_time=1.0,
                                     solver_info={'solver': solver, **solver_info})

    def end_of_x(h):
        h.reset_states()
        assert h.run()
        return float(np.ravel(h.get_results([['cell/x']])[0][0])[-1])

    h = helper('again')
    h.set_param_vals(['cell/u'], [2.0])
    h.set_protocol_info({**RAMP, 'pre_times': [0.0], 'sim_times': [[1.0]],
                         'params_to_change': {'cell/u': [['ramp']]}})
    h.set_protocol_info({'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}})
    assert end_of_x(h) == pytest.approx(end_of_x(helper('fresh')), rel=1e-12)


@pytest.mark.integration
def test_values_set_before_a_protocol_that_ends_a_trace_are_kept(tmp_path):
    """Myokit: ending a trace sets back only the traced constant. A value and a start state set
    just before that protocol stay, as on a fresh helper (#1098)."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = BACKENDS['myokit']
    sets = {'cell/u': 2.0, 'cell/x_init': 2.5}
    untraced = {'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}}

    def helper(folder):
        (tmp_path / folder).mkdir()
        return get_simulation_helper(toy_model(tmp_path / folder, 'myokit', coupled=False),
                                     solver, model_type=model_type, dt=0.01, sim_time=1.0,
                                     solver_info={'solver': solver, **solver_info})

    def end_of_x(h):
        h.reset_states()
        assert h.run()
        return float(np.ravel(h.get_results([['cell/x']])[0][0])[-1])

    h = helper('again')
    h.set_protocol_info({**RAMP, 'pre_times': [0.0], 'sim_times': [[1.0]],
                         'params_to_change': {'cell/tau': [['ramp']]}})
    h.set_param_vals(['cell/tau'], ['ramp'])
    end_of_x(h)
    h.reset_and_clear()
    h.set_param_vals(list(sets), list(sets.values()))
    h.set_protocol_info(untraced)
    fresh = helper('fresh')
    fresh.set_protocol_info(untraced)
    fresh.set_param_vals(list(sets), list(sets.values()))
    assert end_of_x(h) == pytest.approx(end_of_x(fresh), rel=1e-12)
