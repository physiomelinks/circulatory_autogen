"""A constant no longer calibrated is back at its value in the model on the CellML solvers, whose
helpers keep constants between runs (#1025). It kept the last value a cost gave it, so later
costs and fits on the same engine were wrong."""
import copy
import os

import numpy as np
import pytest

from libcuflynx.param_id.paramID import CVS0DParamID
from test_batched_c_solver import MATHML, _cellml, _ode, _write, needs_c
from test_python_derivations_runtime import PREFIX, generated  # noqa: F401 (a fixture)

_INPUTS = os.path.join(os.path.dirname(__file__), 'test_inputs')
_MODEL = os.path.join(_INPUTS, 'Lotka_Volterra_forced.cellml')
_LV = 'Lotka_Volterra_module/'
_SOLVER_INFO = {
    'CVODE_myokit': {'MaximumStep': 0.01, 'MaximumNumberOfSteps': 5000},
    'CVODE_libopencor': {'MaximumStep': 0.01, 'MaximumNumberOfSteps': 5000},
    'BE_batched_c': {'dt_solver': 0.01},
    'CVODES_batched_c': {'rtol': 1e-8, 'atol': 1e-8}}
_SOLVERS = pytest.mark.parametrize('solver', [
    'CVODE_myokit',
    pytest.param('CVODE_libopencor', marks=pytest.mark.need_libopencor),
    pytest.param('BE_batched_c', marks=needs_c),
    pytest.param('CVODES_batched_c', marks=needs_c)])
# gamma is set by the protocol, differently in each sub-experiment
_PROTOCOL = {'pre_times': [0.0], 'sim_times': [[0.5, 0.5]],
             'params_to_change': {_LV + 'gamma': [[3.0, 4.5]]}}


def _solver_info(solver, tmp_path):
    info = {'solver': solver, **_SOLVER_INFO[solver]}
    if solver.endswith('batched_c'):
        info['build_dir'] = str(tmp_path / 'build')
    return info


def _obs():
    return {'protocol_info': copy.deepcopy(_PROTOCOL),
            'data_items': [{'data_item_name': f'x{sub}', 'data_type': 'constant',
                            'operation': 'mean', 'operands': [_LV + 'x'],
                            'unit': 'dimensionless', 'weight': 1.0, 'value': 12.0, 'std': 0.5,
                            'experiment_idx': 0, 'subexperiment_idx': sub,
                            'plot_type': 'horizontal'} for sub in (0, 1)]}


def _rows(*names):
    return [{'vessel_name': 'Lotka_Volterra_module', 'param_name': name, 'param_type': 'const',
             'min': 0.01, 'max': 40.0, 'name_for_plotting': name} for name in names]


def _study(solver, tmp_path, *calibrated, do_ad=False, model=_MODEL, rows=None):
    try:
        study = CVS0DParamID(
            model, 'cellml', 'genetic_algorithm', False, 'Lotka_Volterra_forced',
            sim_time=1.0, pre_time=0.0, solver_info=_solver_info(solver, tmp_path), dt=0.01,
            param_id_output_dir=str(tmp_path), resources_dir=_INPUTS, DEBUG=False,
            do_ad=do_ad)
    except Exception as exc:
        if 'SUNDIALS' in str(exc):
            pytest.skip(f'{solver} needs SUNDIALS 6 or later')
        raise
    study.set_ground_truth_data(_obs())
    study.set_params_for_id(copy.deepcopy(rows) or _rows(*calibrated))
    return study


def _cost(study, *values):
    return float(np.ravel(study.param_id.get_cost_from_params(np.array(values)))[0])


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('change', ['set_params_for_id', 'remove_params_by_name'])
@_SOLVERS
def test_the_cost_equals_a_fresh_engines(solver, change, tmp_path):
    """alpha (a constant) and x (a state) are calibrated, then only beta is."""
    fresh = _study(solver, tmp_path, 'beta')
    expected = _cost(fresh, 0.2)
    study = _study(solver, tmp_path, 'alpha', 'beta', 'x')
    assert _cost(study, 2.0, 0.2, 15.0) != pytest.approx(expected, rel=1e-3)
    if change == 'set_params_for_id':
        study.set_params_for_id(_rows('beta'))
    else:
        study.remove_params_by_name([[_LV + 'alpha'], [_LV + 'x']])
    assert _cost(study, 0.2) == pytest.approx(expected, rel=1e-9)
    assert _cost(study, 0.3) == pytest.approx(_cost(fresh, 0.3), rel=1e-9)


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('first', [('alpha', 'beta'), ('beta',), ('delta', 'beta')], ids='+'.join)
def test_a_gradient_after_the_calibrated_set_changes_equals_a_fresh_engines(first, tmp_path):
    """Myokit's sensitivities are those of the parameters calibrated now, not of the first set."""
    values = np.array([0.3, 0.4])
    expected = _study('CVODE_myokit', tmp_path, 'beta', 'delta',
                      do_ad=True).param_id.get_gradient(values)
    study = _study('CVODE_myokit', tmp_path, *first, do_ad=True)
    study.param_id.get_gradient(np.full(len(first), 0.2))
    study.set_params_for_id(_rows('beta', 'delta'))
    gradient = study.param_id.get_gradient(values)
    np.testing.assert_allclose(gradient, expected, rtol=1e-6)
    step = 1e-3
    differences = [(_cost(study, *(values + step * unit)) - _cost(study, *(values - step * unit)))
                   / (2 * step) for unit in np.eye(2)]
    np.testing.assert_allclose(gradient, differences, rtol=1e-2)


@pytest.mark.integration
@pytest.mark.solver
def test_a_second_gradient_based_fit_reaches_the_target(tmp_path):
    study = _study('CVODE_myokit', tmp_path, 'alpha', 'beta', do_ad=True)
    study.set_param_id_method('sp_minimize')
    study.set_optimiser_options({'num_calls_to_function': 60, 'max_patience': 50,
                                 'cost_convergence': 1e-10})
    np.random.seed(1)
    study.run()
    study.set_params_for_id(_rows('beta', 'delta'))
    study.run()
    assert float(np.ravel(study.param_id.best_cost)[0]) < 1e-3
    assert _cost(_study('CVODE_myokit', tmp_path, 'beta', 'delta'),
                 *study.param_id.best_param_vals) < 1e-2


@pytest.fixture
def model_with_x0(tmp_path):
    """The Lotka-Volterra model with x's starting value in a constant, x0."""
    with open(_MODEL) as file:
        text = file.read()
    state = '<variable name="x"       units="dimensionless" initial_value="20"/>'
    assert state in text
    path = tmp_path / 'with_x0.cellml'
    path.write_text(text.replace(
        state, '<variable name="x0" units="dimensionless" initial_value="20"/>'
               '<variable name="x" units="dimensionless" initial_value="x0"/>'))
    return str(path)


_SCALE = {'name': 'factor', 'modifies': [_LV + 'alpha', _LV + 'delta'], 'modifier': 'scale',
          'min': 0.01, 'max': 40.0, 'name_for_plotting': 'factor'}
_BETA = {'targets': [_LV + 'beta'], 'min': 0.01, 'max': 40.0, 'name_for_plotting': 'beta'}


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('rebuild', ['gradient', 'trace'])
@pytest.mark.parametrize('first, value, second, values', [
    (_rows('alpha', 'beta'), 2.0, _rows('beta', 'delta'), (0.3, 0.4)),
    (_rows('x0', 'beta'), 9.0, _rows('beta', 'delta'), (0.3, 0.4)),
    ([_SCALE, _BETA], 0.5, [_SCALE, _BETA], (0.5, 0.3)),
], ids=['constant', 'constant that starts a state', 'scale modifier'])
def test_a_rebuild_after_a_cost_keeps_the_models_own_values(
        first, value, second, values, rebuild, model_with_x0, tmp_path):
    """The first gradient, or a newly traced input, rebuilds Myokit's Simulation when the cost has
    already set the calibrated constants."""
    fresh = _study('CVODE_myokit', tmp_path, do_ad=True, model=model_with_x0, rows=second)
    study = _study('CVODE_myokit', tmp_path, do_ad=True, model=model_with_x0, rows=first)
    _cost(study, value, 0.25)
    if rebuild == 'gradient':
        study.param_id.get_gradient(np.array([value, 0.25]))
    else:
        helper = study.param_id.sim_helper
        simulation = helper.simulation
        helper._bind_trace_inputs([helper._resolve_name(_LV + 'gamma')[1]])
        assert helper.simulation is not simulation
    study.set_params_for_id(copy.deepcopy(second))
    # the solver takes other steps once it also solves the sensitivities
    assert _cost(study, *values) == pytest.approx(_cost(fresh, *values), rel=1e-4)


@pytest.mark.integration
@pytest.mark.solver
def test_a_gradient_after_the_observables_change_equals_a_fresh_engines(tmp_path):
    obs = _obs()
    for item in obs['data_items']:
        item['operands'] = [_LV + 'y']
    fresh = _study('CVODE_myokit', tmp_path, 'beta', do_ad=True)
    fresh.set_ground_truth_data(obs)
    study = _study('CVODE_myokit', tmp_path, 'beta', do_ad=True)
    study.param_id.get_gradient(np.array([0.2]))
    study.set_ground_truth_data(obs)
    np.testing.assert_allclose(study.param_id.get_gradient(np.array([0.3])),
                               fresh.param_id.get_gradient(np.array([0.3])), rtol=1e-6)


@pytest.mark.integration
@pytest.mark.solver
@_SOLVERS
def test_values_set_by_the_protocol_and_by_a_script_stay(solver, tmp_path):
    """Changing the calibrated set puts only the earlier calibrated parameters back: delta, set by
    the script, stays, and each sub-experiment keeps its own gamma."""
    def scripted(*calibrated):
        study = _study(solver, tmp_path, *calibrated)
        study.param_id.sim_helper.set_param_vals([_LV + 'delta'], [0.35])
        return study

    unscripted = _cost(_study(solver, tmp_path, 'beta'), 0.2)
    fresh = scripted('beta')
    expected = _cost(fresh, 0.2)
    assert expected != pytest.approx(unscripted, rel=1e-3)
    study = scripted('alpha', 'beta')
    _cost(study, 2.0, 0.2)
    study.set_params_for_id(_rows('beta'))
    assert _cost(study, 0.2) == pytest.approx(expected, rel=1e-9)
    # gamma moves each sub-experiment by its own value, on both engines
    for engine in (fresh, study):
        engine.protocol_info['params_to_change'][_LV + 'gamma'] = [[3.0, 3.0]]
        engine.param_id.set_protocol_info(engine.protocol_info)
    changed = _cost(fresh, 0.2)
    assert changed != pytest.approx(expected, rel=1e-3)
    assert _cost(study, 0.2) == pytest.approx(changed, rel=1e-9)


@needs_c
@pytest.mark.solver
def test_a_computed_constant_is_computed_again(tmp_path):
    """x starts at x0 = 2 k, a computed constant, which BE_batched_c lets a user set: no longer
    calibrated, x0 follows k again."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    path = _write(tmp_path, 'computed', _cellml(f"""
  <component name="cell">
    <variable name="t" units="dimensionless"/>
    <variable name="k" units="dimensionless" initial_value="1"/>
    <variable name="x0" units="dimensionless"/>
    <variable name="x" units="dimensionless" initial_value="x0"/>
    <math {MATHML}>
      <apply><eq/><ci>x0</ci><apply><plus/><ci>k</ci><ci>k</ci></apply></apply>
      {_ode('x', '<ci>k</ci>')}
    </math>
  </component>"""))
    helper = get_simulation_helper(path, 'BE_batched_c', 'cellml', dt=0.1, sim_time=1.0,
                                   solver_info=_solver_info('BE_batched_c', tmp_path),
                                   pre_time=0.0)

    def start():
        helper.reset_states()
        assert helper.run()
        return helper.get_results([['cell/x']])[0][0][0]

    helper.set_param_vals(['cell/x0'], [7.0])
    assert start() == 7.0
    helper.restore_constants(['cell/x0'])
    assert start() == 2.0
    helper.set_param_vals(['cell/k'], [3.0])
    assert start() == 6.0


@pytest.mark.integration
@pytest.mark.parametrize('calibrated', ['systemic_T/q_us', 'systemic_T/C_T'],
                         ids=['input', 'output'])
def test_a_python_derivation_gives_its_starting_value_again(generated, calibrated):  # noqa: F811
    """C_T is derived from q_us: with either no longer calibrated, both are as at the start."""
    from libcuflynx.parsers.PrimitiveParsers import restore_calibrated_constants
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)

    def pressure():
        helper.reset_and_clear()
        helper.run()
        return np.ravel(helper.get_results([['systemic_T/u']]))

    start = pressure()
    value = helper.get_default_param_vals([calibrated])[0]
    helper.set_param_vals([[calibrated]], [[2 * value]])
    assert not np.allclose(pressure(), start, rtol=1e-4, atol=0)
    restore_calibrated_constants({'param_names': [[calibrated]]}, helper)
    np.testing.assert_allclose(pressure(), start, rtol=1e-9)


@pytest.mark.integration
def test_a_sensitivity_analysis_of_other_parameters_equals_a_fresh_one(tmp_path):
    from libcuflynx.sensitivity_analysis.sobolSA import sobol_SA

    options = {'sample_type': 'saltelli', 'num_samples': 8, 'output_dir': str(tmp_path)}

    def calibrate(sa, *names):
        sa.set_params_for_id(_rows(*names))
        sa.set_sa_options(options)
        return sa

    def analysis(*names):
        sa = sobol_SA(_MODEL, [], _solver_info('CVODE_myokit', tmp_path), options, 0.01,
                      str(tmp_path), sim_time=1.0, pre_time=0.0, model_type='cellml_only')
        sa.set_ground_truth_data(_obs())
        return calibrate(sa, *names)

    expected = np.ravel(analysis('beta').run_model_and_get_results([0.2]))
    sa = analysis('alpha', 'beta')
    sa.run_model_and_get_results([2.0, 0.2])
    calibrate(sa, 'beta')
    np.testing.assert_allclose(np.ravel(sa.run_model_and_get_results([0.2])), expected, rtol=1e-9)
