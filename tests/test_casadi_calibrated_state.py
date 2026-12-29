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
        t if isinstance(t, dict) else {'targets': [t], 'min': 0.01, 'max': 50.0}
        for t in targets]})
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


def _state_iv_model(out, computed_start=False, derived_x0=False):
    """x starts at x0 = 2 (or, with ``computed_start``, at y = x0 + x0), dx/dt = k x, k = -1.
    With ``derived_x0`` a python derivation sets x0 = 2 q, q = 1.5."""
    cellml = os.path.join(_INPUTS, 'derivations', 'derivations',
                          'state_initial_value_undefined.cellml')
    x0 = '<variable name="x0" units="dimensionless" interface="public"/>'
    text = open(cellml).read().replace(
        x0, '<variable name="x0" units="dimensionless" interface="public" initial_value="2"/>')
    name = 'state_iv'
    if derived_x0:
        text = text.replace('<variable name="k"', '<variable name="q" units="dimensionless" '
                            'interface="public" initial_value="1.5"/><variable name="k"')
    if computed_start:
        name = 'state_iv_y'
        text = text.replace('initial_value="x0"', 'initial_value="y"').replace(
            '<variable name="k"',
            '<variable name="y" units="dimensionless" interface="public"/><variable name="k"'
        ).replace('<math xmlns="http://www.w3.org/1998/Math/MathML">',
                  '<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><ci>y</ci>'
                  '<apply><plus/><ci>x0</ci><ci>x0</ci></apply></apply>')
    cellml = os.path.join(out, f'{name}.cellml')
    with open(cellml, 'w') as f:
        f.write(text)
    model = _model(out, cellml, name)
    if derived_x0:
        with open(os.path.join(out, 'derive.py'), 'w') as f:
            f.write('def x0_of(inputs, units):\n    return {"x0": 2 * inputs["q"]}\n')
        _write(out, os.path.splitext(os.path.basename(model))[0] + '_python_derivations.json',
               {'derivations': [{'name': 'x0', 'python': 'derive.py:x0_of',
                                 'inputs': {'q': 'c/q'}, 'outputs': {'x0': 'c/x0'},
                                 'units': {'q': 'dimensionless', 'x0': 'dimensionless'}}]})
    return model


def _assert_numeric_and_ad_agree(numeric, ad, p):
    """The AD cost, evaluated twice, matches the numeric run's, and its gradient matches
    central finite differences of the numeric cost; returns those differences."""
    cost = numeric.get_cost_from_params(p)
    for _ in range(2):
        assert float(np.asarray(ad.get_cost_ca(p)).ravel()[0]) == pytest.approx(cost, rel=1e-6)
    h = 1e-3
    fd = np.array([(numeric.get_cost_from_params(p + h * e)
                    - numeric.get_cost_from_params(p - h * e)) / (2 * h)
                   for e in np.eye(len(p))])
    np.testing.assert_allclose(np.asarray(ad.get_gradient(p), dtype=float).ravel(), fd,
                               rtol=1e-3, atol=1e-6)
    return fd


@pytest.mark.parametrize('computed_start, key', [(False, 'c/x0'), (True, 'c/x0'), (True, 'c/k')],
                         ids=['x0-sets-x', 'x0-sets-y', 'other-constant'])
def test_params_to_change_on_a_constant_keeps_a_calibrated_states_start(
        computed_start, key, tmp_path):
    """x is calibrated; params_to_change sets a constant its start comes from, or with a
    computed start (x starts at y = 2 x0) any constant. x still starts at its calibrated value
    in the numeric run, as in the AD graph and on CVODE_myokit."""
    out = str(tmp_path)
    model = _state_iv_model(out, computed_start)
    protocol = {'pre_times': [0.0, 0.0], 'sim_times': [[1.0], [1.0]],
                'params_to_change': {key: [[None], [-2.0 if key == 'c/k' else 3.0]]}}
    numeric, ad = (_param_id(out, model, do_ad, 'bdf', ['c/x'], protocol, operand='c/x')
                   for do_ad in (False, True))
    p = np.array([5.0])
    cost = numeric.get_cost_from_params(p)
    assert float(np.asarray(ad.get_cost_ca(p)).ravel()[0]) == pytest.approx(cost, rel=1e-6)
    h = 1e-3
    fd = (numeric.get_cost_from_params(p + h) - numeric.get_cost_from_params(p - h)) / (2 * h)
    assert abs(fd) > 0.1
    np.testing.assert_allclose(np.asarray(ad.get_gradient(p), dtype=float).ravel(), [fd],
                               rtol=1e-3)


@pytest.mark.parametrize('entry, p, changes', [
    ({'targets': ['c/x', 'c/x0'], 'min': 0.01, 'max': 50.0}, [5.0], {'c/k': [[None], [-2.0]]}),
    ({'targets': ['c/x', 'c/k'], 'min': 0.01, 'max': 50.0}, [0.8], {'c/k': [[None], [-2.0]]}),
    ({'name': 'f', 'modifies': ['c/x', 'c/k'], 'modifier': 'scale', 'min': 0.5, 'max': 2.0},
     [1.4], {'c/x0': [[None], [3.0]]}),
], ids=['group-with-a-constant', 'group-member-set-by-protocol', 'scale-modifier'])
def test_a_calibrated_state_in_a_group_keeps_its_start(entry, p, changes, tmp_path):
    """x starts at y = 2 x0, so params_to_change on any constant would move it. A calibrated
    entry that groups x with a constant, also one params_to_change sets, or scales it with a
    constant, still starts x at its calibrated value in the numeric run, as in the AD graph."""
    out = str(tmp_path)
    model = _state_iv_model(out, computed_start=True)
    protocol = {'pre_times': [0.0, 0.0], 'sim_times': [[1.0], [1.0]], 'params_to_change': changes}
    numeric, ad = (_param_id(out, model, do_ad, 'bdf', [entry], protocol, operand='c/x')
                   for do_ad in (False, True))
    _assert_numeric_and_ad_agree(numeric, ad, np.array(p))


@pytest.mark.parametrize('targets, p, changes', [
    (['c/x', 'c/q'], [5.0, 1.2], {}),
    (['c/x'], [5.0], {'c/q': [[1.0], [2.0]]}),
], ids=['x-and-q-calibrated', 'q-set-by-protocol'])
@pytest.mark.parametrize('computed_start', [False, True], ids=['x-from-x0', 'x-from-y'])
def test_a_python_derivation_keeps_a_calibrated_states_start(
        targets, p, changes, computed_start, tmp_path):
    """x0 = 2 q comes from a python derivation, and x starts at x0 (or at y = 2 x0). x is
    calibrated, so neither q nor x0 moves its start: the cost does not depend on q, the AD cost
    is the same when evaluated again, and matches the numeric run."""
    out = str(tmp_path)
    model = _state_iv_model(out, computed_start=computed_start, derived_x0=True)
    protocol = {'pre_times': [0.0, 0.0], 'sim_times': [[1.0], [1.0]], 'params_to_change': changes}
    numeric, ad = (_param_id(out, model, do_ad, 'bdf', targets, protocol, operand='c/x')
                   for do_ad in (False, True))
    fd = _assert_numeric_and_ad_agree(numeric, ad, np.array(p))
    assert abs(fd[0]) > 0.1
    if len(p) > 1:
        assert fd[1] == pytest.approx(0.0, abs=1e-6)


def test_reset_and_clear_returns_to_the_offline_warm_up_after_a_state_was_set(tmp_path):
    """A state set by set_param_vals starts every later experiment there, until reset_and_clear,
    which returns it to the offline warm-up's end state (as CVODE_myokit does)."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(
        model_path=_state_iv_model(str(tmp_path)), model_type='casadi_python',
        solver='casadi_integrator', dt=0.01, sim_time=1.0, pre_time=0.0,
        solver_info={'method': 'bdf', 'jit': False})

    def start():
        helper.update_times(0.01, 0.0, 1.0, 0.0)
        assert helper.run()
        return float(np.asarray(helper.get_results(['c/x'], flatten=True)[0]).ravel()[0])

    helper.run_offline_pre_and_set_default_state(0.7)
    warm = start()
    assert warm == pytest.approx(2 * np.exp(-0.7), rel=1e-3)
    helper.set_param_vals(['c/x'], [7.0])
    helper.reset_states()
    assert start() == pytest.approx(7.0)
    helper.reset_states()  # a later experiment
    assert start() == pytest.approx(7.0)
    helper.reset_and_clear()
    assert start() == pytest.approx(warm)


def test_local_sensitivity_of_a_calibrated_state_started_from_a_constant(tmp_path):
    """x starts at x0 = 2 and dx/dt = -x: d mean(x) / d x is 1 - 1/e, by FD and by AD;
    d / d x0 is 0, since setting x overrides its initial value. CVODE_myokit gives the same."""
    out = str(tmp_path)
    model = _state_iv_model(out)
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
