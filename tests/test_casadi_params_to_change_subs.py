"""CasADi AD with params_to_change differing between sub-experiments (#932).

Every sub-experiment's trajectory must carry its own params_to_change values: the cost graph
is evaluated once, at the values set last, so it used to evaluate every sub-experiment at the
last sub-experiment's gamma (cost 340.2 against 194.2 by simulation on this case). A state
named in params_to_change must start each experiment at its own value too (#962)."""
import json
import os

import numpy as np
import pytest

from libcuflynx.param_id.paramID import CVS0DParamID

_INPUTS = os.path.join(os.path.dirname(__file__), 'test_inputs')
_LV = 'Lotka_Volterra_module/'


_GAMMA_PER_SUB = {'pre_times': [0.0], 'sim_times': [[1.0, 1.0]],
                  'params_to_change': {_LV + 'gamma': [[3.0, 4.5]]}}
_STATE_PER_EXPERIMENT = {'pre_times': [0.0, 0.0], 'sim_times': [[1.0], [1.0]],
                         'params_to_change': {_LV + 'x': [[12.0], [6.0]]}}


def _param_id(out, model, do_ad, method, calibrated, protocol=_GAMMA_PER_SUB):
    segments = [(e, s) for e, subs in enumerate(protocol['sim_times']) for s in range(len(subs))]
    obs = {'protocol_info': protocol,
           'data_items': [{'data_item_name': f'b{exp}{sub}', 'data_type': 'constant',
                           'operation': 'mean', 'operands': [_LV + 'x'],
                           'unit': 'dimensionless', 'weight': 1.0, 'value': 12.0, 'std': 0.5,
                           'experiment_idx': exp, 'subexperiment_idx': sub,
                           'plot_type': 'horizontal'} for exp, sub in segments]}
    obs_path = os.path.join(out, 'obs.json')
    with open(obs_path, 'w') as f:
        json.dump(obs, f)
    with open(os.path.join(_INPUTS, 'Lotka_Volterra_forced_params_for_id.json')) as f:
        params = json.load(f)
    params['params'] = [row for row in params['params']
                        if row['targets'][0].rpartition('/')[2] in calibrated]
    params_path = os.path.join(out, 'params.json')
    with open(params_path, 'w') as f:
        json.dump(params, f)
    return CVS0DParamID(
        model, 'casadi_python', 'genetic_algorithm', False, 'Lotka_Volterra_forced',
        params_for_id_path=params_path, param_id_obs_path=obs_path, sim_time=2.0,
        pre_time=0.0, solver_info={'solver': 'casadi_integrator', 'method': method,
                                   'max_step_size': 0.05},
        dt=0.01, optimiser_options=None, do_ad=do_ad, DEBUG=False,
        param_id_output_dir=out, resources_dir=_INPUTS).param_id


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('method', ['cvodes', 'bdf', 'semi_implicit_euler'])
@pytest.mark.parametrize('calibrated', [('beta', 'delta'), ('beta', 'delta', 'gamma')],
                         ids=['plain', 'gamma-overridden'])
def test_each_sub_experiment_uses_its_own_params_to_change(method, calibrated, tmp_path):
    # gamma, set by params_to_change in every sub-experiment, moves no run: gradient 0
    _check_cost_and_gradient(method, calibrated, _GAMMA_PER_SUB, tmp_path)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('method', ['cvodes', 'bdf', 'semi_implicit_euler'])
def test_a_state_in_params_to_change_starts_each_experiment_at_its_value(method, tmp_path):
    _check_cost_and_gradient(method, ('beta', 'delta'), _STATE_PER_EXPERIMENT, tmp_path)


def _check_cost_and_gradient(method, calibrated, protocol, tmp_path):
    pytest.importorskip('casadi')
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    out = str(tmp_path)
    model = PythonGenerator(os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'),
                            output_dir=out, module_name='lv_ptc', casadi_compat=True).generate()
    numeric = _param_id(out, model, False, method, calibrated, protocol)
    ad = _param_id(out, model, True, method, calibrated, protocol)
    p = np.array([{'beta': 0.2, 'delta': 0.2, 'gamma': 3.0}[c] for c in calibrated])
    assert float(np.asarray(ad.get_cost_ca(p)).ravel()[0]) == pytest.approx(
        numeric.get_cost_from_params(p), rel=1e-6)
    h = 1e-4
    differences = [(numeric.get_cost_from_params(p + h * e)
                    - numeric.get_cost_from_params(p - h * e)) / (2 * h)
                   for e in np.eye(len(p))]
    gradient = np.asarray(ad.get_gradient(p), dtype=float).ravel()
    np.testing.assert_allclose(gradient, differences, rtol=1e-3, atol=1e-6)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('protocol', [_GAMMA_PER_SUB, _STATE_PER_EXPERIMENT],
                         ids=['sub-experiments', 'experiments'])
def test_a_simulated_cost_after_a_gradient_is_a_number(protocol, tmp_path):
    """get_cost_from_params was nan once the engine had computed a gradient (#980)."""
    pytest.importorskip('casadi')
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    out = str(tmp_path)
    model = PythonGenerator(os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'),
                            output_dir=out, module_name='lv_ptc', casadi_compat=True).generate()
    engine = _param_id(out, model, True, 'bdf', ('beta', 'delta'), protocol)
    p, other = np.array([0.2, 0.2]), np.array([0.25, 0.15])
    cost, cost_other = engine.get_cost_from_params(p), engine.get_cost_from_params(other)
    gradient = np.asarray(engine.get_gradient(p), dtype=float)
    assert engine.get_cost_from_params(p) == pytest.approx(cost, rel=1e-9)
    assert engine.get_cost_from_params(other) == pytest.approx(cost_other, rel=1e-9)
    # the gradient and the symbolic cost still hold after numeric runs
    np.testing.assert_allclose(np.asarray(engine.get_gradient(p), dtype=float), gradient, rtol=1e-9)
    engine.get_observable_sensitivities(p)
    assert engine.get_cost_from_params(p) == pytest.approx(cost, rel=1e-9)
    assert float(engine.get_cost(p)) == pytest.approx(cost, rel=1e-6)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('method', ['cvodes', 'bdf'])
def test_sensitivities_are_unchanged_by_a_simulation(method, tmp_path):
    """After a simulation on the same engine the sensitivities, and Laplace's Fisher matrix with
    them, were zeros with bdf and an error with cvodes (#980)."""
    pytest.importorskip('casadi')
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.identifiabilty_analysis.identifiabilityAnalysis import IdentifiabilityAnalysis
    out = str(tmp_path)
    model = PythonGenerator(os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml'),
                            output_dir=out, module_name='lv_ptc', casadi_compat=True).generate()
    engine = _param_id(out, model, True, method, ('beta', 'delta'))
    p, other = np.array([0.2, 0.2]), np.array([0.25, 0.15])
    laplace = object.__new__(IdentifiabilityAnalysis)
    laplace.param_id, laplace.best_param_vals = engine, p

    def sensitivities(at):
        return np.array([list(row.values())
                         for row in engine.get_observable_sensitivities(at).values()])

    before, before_other = sensitivities(p), sensitivities(other)
    fisher = laplace._fisher_information_matrix('AD')
    assert np.all(np.abs(before).max(axis=0) > 1e-3)
    engine.get_cost_from_params(other)
    np.testing.assert_allclose(sensitivities(p), before, rtol=1e-6)
    np.testing.assert_allclose(sensitivities(other), before_other, rtol=1e-6)
    np.testing.assert_allclose(laplace._fisher_information_matrix('AD'), fisher, rtol=1e-6)
