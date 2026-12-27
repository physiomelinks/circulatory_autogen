"""A calibrated state on casadi_python (#1151): the state's calibrated value is where it starts,
in the numeric run (FD) and in the AD graph, as on CVODE_myokit. A state set by
params_to_change in an experiment starts there instead, and its gradient there is 0."""
import json
import os

import numpy as np
import pytest

from libcuflynx.param_id.paramID import CVS0DParamID

pytestmark = [pytest.mark.integration, pytest.mark.solver]

_INPUTS = os.path.join(os.path.dirname(__file__), 'test_inputs')
_LV = 'Lotka_Volterra_module/'
_ONE_EXPERIMENT = {'pre_times': [0.0], 'sim_times': [[1.0, 1.0]], 'params_to_change': {}}
# experiment 0 sets x, experiment 1 starts x at its calibrated value
_X_SET_IN_EXPERIMENT_0 = {'pre_times': [0.0, 0.0], 'sim_times': [[1.0], [1.0]],
                          'params_to_change': {_LV + 'x': [[12.0], [None]]}}


def _write(out, name, content):
    path = os.path.join(out, name)
    with open(path, 'w') as f:
        json.dump(content, f)
    return path


def _param_id(out, model, do_ad, method, targets, protocol, operand=_LV + 'x'):
    segments = [(e, s) for e, subs in enumerate(protocol['sim_times']) for s in range(len(subs))]
    obs_path = _write(out, 'obs.json', {
        'protocol_info': protocol,
        'data_items': [{'data_item_name': f'b{exp}{sub}', 'data_type': 'constant',
                        'operation': 'mean', 'operands': [operand], 'unit': 'dimensionless',
                        'weight': 1.0, 'value': 12.0, 'std': 0.5, 'experiment_idx': exp,
                        'subexperiment_idx': sub} for exp, sub in segments]})
    params_path = _write(out, 'params.json', {'version': 1, 'params': [
        {'targets': [t], 'min': 0.01, 'max': 50.0} for t in targets]})
    return CVS0DParamID(
        model, 'casadi_python', 'genetic_algorithm', False, 'm',
        params_for_id_path=params_path, param_id_obs_path=obs_path, sim_time=2.0,
        pre_time=0.0, solver_info={'solver': 'casadi_integrator', 'method': method,
                                   'max_step_size': 0.05, 'jit': False},
        dt=0.01, optimiser_options=None, do_ad=do_ad, DEBUG=False,
        param_id_output_dir=out, resources_dir=_INPUTS).param_id


def _model(out, cellml, name):
    pytest.importorskip('casadi')
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    return PythonGenerator(cellml, output_dir=out, module_name=name, casadi_compat=True).generate()


@pytest.mark.parametrize('method', ['cvodes', 'bdf', 'semi_implicit_euler'])
@pytest.mark.parametrize('protocol', [_ONE_EXPERIMENT, _X_SET_IN_EXPERIMENT_0],
                         ids=['calibrated', 'set-by-protocol-in-one-experiment'])
def test_the_cost_gradient_of_a_calibrated_state_matches_finite_differences(
        method, protocol, tmp_path):
    out = str(tmp_path)
    model = _model(out, os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'), 'lv_state')
    targets = [_LV + 'beta', _LV + 'x']
    numeric, ad = (_param_id(out, model, do_ad, method, targets, protocol)
                   for do_ad in (False, True))
    p = np.array([0.2, 15.0])
    assert float(np.asarray(ad.get_cost_ca(p)).ravel()[0]) == pytest.approx(
        numeric.get_cost_from_params(p), rel=1e-6)
    h = np.array([1e-4, 1e-3])
    differences = np.array([(numeric.get_cost_from_params(p + d)
                             - numeric.get_cost_from_params(p - d)) / (2 * d.sum())
                            for d in np.diag(h)])
    assert abs(differences[1]) > 0.1  # the cost moves with x's start
    np.testing.assert_allclose(np.asarray(ad.get_gradient(p), dtype=float).ravel(),
                               differences, rtol=1e-3, atol=1e-6)


def test_local_sensitivity_of_a_calibrated_state_started_from_a_constant(tmp_path):
    """x starts at x0 = 2 and dx/dt = -x: d mean(x) / d x is 1 - 1/e, by FD and by AD;
    d / d x0 is 0, since setting x overrides its initial value. CVODE_myokit gives the same."""
    out = str(tmp_path)
    cellml = os.path.join(_INPUTS, 'derivations', 'derivations',
                          'state_initial_value_undefined.cellml')
    text = open(cellml).read().replace(
        '<variable name="x0" units="dimensionless" interface="public"/>',
        '<variable name="x0" units="dimensionless" interface="public" initial_value="2"/>')
    cellml = os.path.join(out, 'state_iv.cellml')
    with open(cellml, 'w') as f:
        f.write(text)
    model = _model(out, cellml, 'state_iv')
    protocol = {'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}}
    sens = {}
    for gradient_method in ('FD', 'AD'):
        pid = _param_id(out, model, True, 'bdf', ['c/x', 'c/x0'], protocol, operand='c/x')
        rows = pid.get_observable_sensitivities(np.array([2.0, 2.0]),
                                                gradient_method=gradient_method)
        sens[gradient_method] = np.array(list(next(iter(rows.values())).values()), dtype=float)
    np.testing.assert_allclose(sens['AD'], sens['FD'], rtol=1e-3, atol=1e-8)
    assert sens['AD'][0] == pytest.approx(1 - np.exp(-1), rel=2e-3)
    assert sens['AD'][1] == pytest.approx(0.0, abs=1e-8)
