"""CVODE_myokit's FSA sensitivity for a parameter that reaches a state's initial value: through
an equation (x starts at y = 2 x0), in a group with the state it sets ([x, x0]: setting x
overrides x0), and through an equation that the dynamics also use (finite differences). Each is
compared with finite differences at the local sensitivity analysis' tolerance."""
import json
import os

import numpy as np
import pytest

_DERIVATIONS = os.path.join(os.path.dirname(__file__), 'test_inputs', 'derivations',
                            'derivations')
_X0 = '<variable name="x0" units="dimensionless" interface="public"/>'
_X0_SET = [(_X0, '<variable name="x0" units="dimensionless" interface="public" '
                 'initial_value="2"/>')]
# dx/dt = k (x - x0): x0 in the dynamics as well as (through y) in x's initial value
_X0_IN_RATE = [('<ci>k</ci><ci>x</ci></apply>',
                '<ci>k</ci><apply><minus/><ci>x</ci><ci>x0</ci></apply></apply>')]


def _sa(tmp_path, cellml, replace, params, gradient_method):
    """A local SensitivityAnalysis of mean(c/x) over 1 s, CVODE_myokit, for the params_for_id
    entries ``params``."""
    from libcuflynx.sensitivity_analysis.sensitivityAnalysis import SensitivityAnalysis
    model = open(os.path.join(_DERIVATIONS, cellml)).read()
    for old, new in replace:
        assert old in model
        model = model.replace(old, new)
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_path = str(tmp_path / 'm.cellml')
    open(model_path, 'w').write(model)
    obs_path, params_path = str(tmp_path / 'obs.json'), str(tmp_path / 'params.json')
    json.dump({'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]],
                                 'params_to_change': {}},
               'data_items': [{'data_item_name': 'x', 'data_type': 'constant',
                               'operation': 'mean', 'operands': ['c/x'],
                               'unit': 'dimensionless', 'weight': 1.0, 'value': 3.0,
                               'std': 0.1, 'experiment_idx': 0, 'subexperiment_idx': 0}]},
              open(obs_path, 'w'))
    json.dump({'version': 1, 'params': params}, open(params_path, 'w'))
    solver_info = {'solver': 'CVODE_myokit'}
    sa_options = {'method': 'local', 'output_dir': str(tmp_path / 'sa'),
                  'gradient_method': gradient_method}
    sa = SensitivityAnalysis(model_path, 'cellml', 'm', sa_options, solver_info=solver_info,
                             dt=0.01, param_id_obs_path=obs_path,
                             params_for_id_path=params_path)
    # the config the local engine is built from (init_from_dict sets it from a full config)
    sa._inp_data_dict = dict(
        model_path=model_path, model_type='cellml', file_name_prefix='m', file_prefix='m',
        param_id_method='CMA-ES', solver_info=solver_info, dt=0.01,
        param_id_obs_path=obs_path, params_for_id_path=params_path,
        param_id_output_dir=str(tmp_path), resources_dir=str(tmp_path), DEBUG=False,
        optimiser_options={})
    return sa


def _local(tmp_path, cellml, replace, params, gradient_method):
    return np.asarray(_sa(tmp_path, cellml, replace, params, gradient_method)
                      .run_local_sensitivity()['absolute'])


_ENTRY = {'c/x0': {'targets': ['c/x0'], 'min': 1.0, 'max': 3.0},
          'c/x': {'targets': ['c/x'], 'min': 1.0, 'max': 6.0},
          'group': {'targets': ['c/x', 'c/x0'], 'min': 1.0, 'max': 6.0}}


_CASES = [
    # x0 reaches x's initial value through y = 2 x0
    ('state_initial_value_undefined_through_y.cellml', [], ['c/x0']),
    # setting x overrides x0's initial value
    ('state_initial_value_undefined.cellml', [], ['group']),
    ('state_initial_value_undefined_through_y.cellml', [], ['group']),
    ('state_initial_value_undefined.cellml', [], ['c/x', 'c/x0']),
    # x0 in the dynamics and, through y, in x's initial value
    ('state_initial_value_undefined_through_y.cellml', _X0_IN_RATE, ['c/x0']),
]
_IDS = ['x0-through-y', 'group-direct', 'group-through-y', 'x-and-x0', 'x0-rate-and-y']


@pytest.mark.parametrize('cellml, replace, entries', _CASES, ids=_IDS)
def test_fsa_matches_finite_differences_for_a_parameter_in_an_initial_value(
        tmp_path, cellml, replace, entries):
    params = [_ENTRY[e] for e in entries]
    fsa = _local(tmp_path / 'fsa', cellml, _X0_SET + replace, params, None)
    fd = _local(tmp_path / 'fd', cellml, _X0_SET + replace, params, 'FD')
    assert np.abs(fd).max() > 0.1
    np.testing.assert_allclose(fsa, fd, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize('cellml, replace, entries', _CASES, ids=_IDS)
def test_fsa_cost_gradient_matches_finite_differences_for_a_parameter_in_an_initial_value(
        tmp_path, cellml, replace, entries):
    """The calibration's cost gradient (get_gradient), at the starts x = 2 x0 and x0 = 2."""
    pid = _sa(tmp_path, cellml, _X0_SET + replace, [_ENTRY[e] for e in entries],
              None)._build_local_engine().param_id
    x = 4.0 if 'through_y' in cellml else 2.0
    p = np.array([2.0 if e == 'c/x0' else x for e in entries])
    gradient = np.asarray(pid.get_gradient(p), dtype=float).ravel()
    fd = np.zeros(len(p))
    for i in range(len(p)):
        h = 1e-4 * abs(p[i])
        p_plus, p_minus = p.copy(), p.copy()
        p_plus[i] += h
        p_minus[i] -= h
        fd[i] = (float(pid.get_cost(p_plus)) - float(pid.get_cost(p_minus))) / (2 * h)
    assert np.abs(fd).max() > 0.1
    np.testing.assert_allclose(gradient, fd, rtol=1e-3, atol=1e-6)
