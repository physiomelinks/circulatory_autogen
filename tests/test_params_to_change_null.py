"""null in params_to_change is the model's value: the calibrated value when the parameter is
calibrated, else the value the model gives it. Checked against the closed-form solution of
a linear decay, on every backend, with gradients against finite differences.

Model: dx/dt = u - 2 k x, x(0) = 2, y = a x. Each data item is the mean of y over a
sub-experiment, sampled every 0.01 s.
"""
import contextlib
import io
import json
import os
import shutil

import numpy as np
import pytest

pytestmark = [pytest.mark.integration]

M = 'http://www.w3.org/1998/Math/MathML'
CELLML = f'''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" xmlns:cellml="http://www.cellml.org/cellml/2.0#" name="decay">
 <units name="per_s"><unit units="second" exponent="-1"/></units>
 <component name="tank">
  <variable name="t" units="second"/>
  <variable name="k" units="per_s" initial_value="0.5"/><variable name="k2" units="per_s"/>
  <variable name="u" units="per_s" initial_value="1"/>
  <variable name="a" units="dimensionless" initial_value="1"/>
  <variable name="x" units="dimensionless" initial_value="2"/>
  <variable name="y" units="dimensionless"/>
  <math xmlns="{M}">
   <apply><eq/><ci>k2</ci><apply><times/><cn cellml:units="dimensionless">2</cn><ci>k</ci></apply></apply>
   <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
    <apply><minus/><ci>u</ci><apply><times/><ci>k2</ci><ci>x</ci></apply></apply></apply>
   <apply><eq/><ci>y</ci><apply><times/><ci>a</ci><ci>x</ci></apply></apply>
  </math></component></model>'''

SIM_TIMES = [[1.0, 1.0, 1.0], [1.5, 1.5]]
# u is not calibrated (model value 1); k is calibrated.
PTC = {'tank/u': [[None, 4.0, 0.2], [3.0, None]],
       'tank/k': [[None, 0.9, None], [1.2, None]]}
CALIBRATED = ['a', 'k']
TRUTH = np.array([1.3, 0.7])
U_MODEL = 1.0

MODEL_TYPE = {'CVODE_myokit': 'cellml', 'CVODE_libopencor': 'cellml',
              'CVODES_batched_c': 'cellml', 'casadi_integrator': 'casadi_python',
              'solve_ivp': 'python', 'aadc_semi_implicit': 'aadc_python'}
SOLVER_INFO = {
    'CVODE_myokit': {'rtol': 1e-10, 'atol': 1e-12, 'MaximumStep': 0.01},
    'CVODE_libopencor': {'rtol': 1e-10, 'atol': 1e-12, 'MaximumStep': 0.01},
    'CVODES_batched_c': {'rtol': 1e-10, 'atol': 1e-12, 'MaximumStep': 0.01},
    'casadi_integrator': {'method': 'cvodes', 'reltol': 1e-10, 'abstol': 1e-12},
    'solve_ivp': {'method': 'BDF', 'rtol': 1e-10, 'atol': 1e-12, 'max_step': 0.01},
    'aadc_semi_implicit': {'method': 'bdf_newton', 'max_step': 1e-4},
}


def closed_form_means(a, k, ptc=PTC, u_model=U_MODEL, sim_times=SIM_TIMES):
    """Mean of y per (experiment, sub-experiment), null being the model's (calibrated) value."""
    means = {}
    for e, times in enumerate(sim_times):
        x = 2.0
        for s, T in enumerate(times):
            u = ptc['tank/u'][e][s]
            u = u_model if u is None else u
            kk = ptc['tank/k'][e][s]
            kk = 2 * (k if kk is None else kk)
            t = np.linspace(0, T, int(round(T / 0.01)) + 1)
            x_t = u / kk + (x - u / kk) * np.exp(-kk * t)
            means[(e, s)] = a * x_t.mean()
            x = x_t[-1]
    return means


def _skip_unless_available(backend):
    if backend == 'CVODE_libopencor':
        pytest.importorskip('libopencor')
    elif backend == 'casadi_integrator':
        pytest.importorskip('casadi')
    elif backend == 'aadc_semi_implicit':
        pytest.importorskip('aadc')
    elif backend == 'CVODES_batched_c' and shutil.which('cmake') is None:
        pytest.skip('cmake not found, which the batched C solvers need')


def _model(folder, model_type, cellml_text=CELLML):
    cellml = os.path.join(folder, 'decay.cellml')
    with open(cellml, 'w') as f:
        f.write(cellml_text)
    if model_type == 'cellml':
        return cellml
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    with contextlib.redirect_stdout(io.StringIO()):
        return PythonGenerator(cellml, output_dir=folder, module_name='decay_m',
                               casadi_compat=model_type == 'casadi_python',
                               aadc_compat=model_type == 'aadc_python').generate()


def _engine(tmp_path, backend, do_ad=False, values=None, ptc=PTC, sim_times=SIM_TIMES,
            params=None, cellml_text=CELLML, offline_pre_time=0):
    from libcuflynx.param_id.paramID import CVS0DParamID
    out = os.path.join(str(tmp_path), f'{backend}_{do_ad}')
    os.makedirs(out, exist_ok=True)
    values = values or closed_form_means(*TRUTH, ptc=ptc, sim_times=sim_times)
    items = [{'data_item_name': f'y{e}{s}', 'data_type': 'constant', 'operation': 'mean',
              'operands': ['tank/y'], 'unit': 'dimensionless', 'weight': 1.0,
              'value': float(v), 'std': 0.1, 'experiment_idx': e, 'subexperiment_idx': s}
             for (e, s), v in values.items()]
    with open(os.path.join(out, 'obs.json'), 'w') as f:
        json.dump({'protocol_info': {'pre_times': [0.0] * len(sim_times), 'sim_times': sim_times,
                                     'params_to_change': ptc,
                                     **({'offline_pre_time': offline_pre_time}
                                        if offline_pre_time else {})},
                   'data_items': items}, f)
    with open(os.path.join(out, 'params.json'), 'w') as f:
        json.dump({'version': 1, 'params': params or [
            {'targets': [f'tank/{c}'], 'min': 0.05, 'max': 5, 'name_for_plotting': c,
             'prior': 'uniform'} for c in CALIBRATED]}, f)
    info = dict(SOLVER_INFO[backend], solver=backend)
    with contextlib.redirect_stdout(io.StringIO()):
        outer = CVS0DParamID(
            _model(out, MODEL_TYPE[backend], cellml_text), MODEL_TYPE[backend],
            'sp_minimize', False, 'decay', params_for_id_path=os.path.join(out, 'params.json'),
            param_id_obs_path=os.path.join(out, 'obs.json'), sim_time=None, pre_time=None,
            solver_info=info, dt=0.01, do_ad=do_ad, DEBUG=True, param_id_output_dir=out,
            resources_dir=out)
    return outer.param_id


def _cost(engine, p):
    with contextlib.redirect_stdout(io.StringIO()):
        return float(np.ravel(engine.get_cost_from_params(np.asarray(p, float)))[0])


AADC_NO_CARRY = pytest.mark.xfail(
    strict=True, reason='#943: the AADC forward run does not carry the state across '
                        'sub-experiments')


@pytest.mark.parametrize('backend', [
    pytest.param(b, marks=AADC_NO_CARRY) if b == 'aadc_semi_implicit' else b
    for b in MODEL_TYPE])
def test_null_is_the_models_value_on_every_backend(backend, tmp_path):
    """Data from the closed form, null at the model's u and the candidate's k, cost nothing
    at that candidate, for two candidates; a run at one candidate does not leak its last
    sub-experiment's values into the next run."""
    _skip_unless_available(backend)
    other = TRUTH * [1.1, 0.8]
    engine = _engine(tmp_path / 'truth', backend)
    engine_other = _engine(tmp_path / 'other', backend, values=closed_form_means(*other))
    assert _cost(engine, TRUTH) < 1e-4
    assert _cost(engine, other) > 1
    assert _cost(engine_other, other) < 1e-4
    assert _cost(engine, TRUTH) < 1e-4


def _gradient_and_fd(tmp_path, backend, ptc=PTC, sim_times=SIM_TIMES, fd_backend='CVODE_myokit'):
    values = closed_form_means(*(TRUTH * [1.05, 0.9]), ptc=ptc, sim_times=sim_times)
    engine = _engine(tmp_path / 'ad', backend, do_ad=True, values=values, ptc=ptc,
                     sim_times=sim_times)
    fd_engine = _engine(tmp_path / 'fd', fd_backend, values=values, ptc=ptc, sim_times=sim_times)
    with contextlib.redirect_stdout(io.StringIO()):
        g = np.ravel(np.asarray(engine.get_gradient(TRUTH), dtype=float))
    h = 1e-5
    fd = np.array([(_cost(fd_engine, TRUTH + h * e) - _cost(fd_engine, TRUTH - h * e)) / (2 * h)
                   for e in np.eye(len(TRUTH))])
    return g, fd


def test_the_casadi_gradient_with_a_calibrated_parameter_null_in_some_sub_experiments(tmp_path):
    """k is calibrated, null in three of five sub-experiments and a number in two: the
    sub-experiments where it is null depend on it, those where it is a number do not, and the
    state carried between them keeps each one's k (a later sub's number does not replace an
    earlier sub's symbolic k)."""
    _skip_unless_available('casadi_integrator')
    g, fd = _gradient_and_fd(tmp_path, 'casadi_integrator')
    assert abs(fd[1]) > 1
    np.testing.assert_allclose(g, fd, rtol=2e-3)


# k calibrated and null wherever params_to_change names it; u numbers and nulls
PTC_K_NULL = {'tank/u': PTC['tank/u'], 'tank/k': [[None] * 3, [None] * 2]}


def test_the_myokit_fsa_gradient_with_a_calibrated_parameter_always_null(tmp_path):
    g, fd = _gradient_and_fd(tmp_path, 'CVODE_myokit', ptc=PTC_K_NULL)
    np.testing.assert_allclose(g, fd, rtol=2e-3)


def test_the_myokit_fsa_gradient_refuses_a_calibrated_parameter_set_to_a_number(tmp_path):
    """FSA would follow k's calibrated value through the sub-experiments that set it to 0.9
    and 1.2 too, a wrong gradient."""
    engine = _engine(tmp_path, 'CVODE_myokit', do_ad=True)
    with pytest.raises(NotImplementedError, match='tank/k'):
        engine.get_gradient(TRUTH)


# one sub-experiment per experiment (the AADC tape integrates one segment)
ONE_SUB_TIMES = [[1.0]]
ONE_SUB_PTC = {'tank/u': [[None]], 'tank/k': [[None]]}


def test_null_on_aadc_with_one_sub_experiment_per_experiment(tmp_path):
    _skip_unless_available('aadc_semi_implicit')
    sim_times, ptc = [[1.0], [1.5]], {'tank/u': [[None], [3.0]], 'tank/k': [[0.9], [None]]}
    engine = _engine(tmp_path, 'aadc_semi_implicit', ptc=ptc, sim_times=sim_times)
    assert _cost(engine, TRUTH) < 1e-4


def test_the_aadc_gradient_with_null_parameters(tmp_path):
    """The tape's segment starts at the model's u and the calibrated k: the gradient is the
    one without params_to_change. (It is compared with that, not with finite differences: on
    this model the bdf_newton tape gradient is a few percent off them with or without
    params_to_change.)"""
    _skip_unless_available('aadc_semi_implicit')
    values = closed_form_means(*(TRUTH * [1.05, 0.9]), ptc=ONE_SUB_PTC, sim_times=ONE_SUB_TIMES)
    grads = []
    for name, ptc in (('null', ONE_SUB_PTC), ('none', {})):
        engine = _engine(tmp_path / name, 'aadc_semi_implicit', do_ad=True, values=values,
                         ptc=ptc, sim_times=ONE_SUB_TIMES)
        with contextlib.redirect_stdout(io.StringIO()):
            grads.append(np.ravel(np.asarray(engine.get_gradient(TRUTH), dtype=float)))
    assert abs(grads[1][1]) > 1
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-12)


def test_a_later_executor_on_the_same_helper_reads_the_models_value(tmp_path):
    """A prediction plot builds its own ProtocolExecutor on the calibration's helper, after
    the calibration left u at its last params_to_change value: null is still u's model value."""
    from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
    engine = _engine(tmp_path, 'solve_ivp')
    _cost(engine, TRUTH)
    names = engine.param_id_info['param_names']
    with contextlib.redirect_stdout(io.StringIO()):
        ok, by_sub, _, _ = ProtocolExecutor(engine.sim_helper).run_protocol(
            engine.protocol_info, id_param_names=names, id_param_vals=list(TRUTH),
            result_variables=['tank/y'])
    assert ok
    for key, mean in closed_form_means(*TRUTH).items():
        assert np.mean(by_sub[key][0]) == pytest.approx(mean, rel=1e-6)


def _run_mean(engine, value, param='tank/u', **ids):
    """mean(y) of one 1 s sub-experiment with ``param`` at ``value``, on engine's helper."""
    from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
    protocol = {**engine.protocol_info, 'params_to_change': {param: [[value]]}}
    with contextlib.redirect_stdout(io.StringIO()):
        ok, by_sub, _, _ = ProtocolExecutor(engine.sim_helper).run_protocol(
            protocol, result_variables=['tank/y'], **ids)
    assert ok
    return np.mean(by_sub[0, 0][0])


@pytest.mark.parametrize('before', ['a protocol sets u', 'a protocol sets x', 'set_param_vals'])
@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_is_the_models_value_whatever_was_written_before(backend, before, tmp_path):
    """u = 1 and x(0) = 2 in the model; each is null after a run that gave it 3."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    param, value = ('tank/x', 2.0) if before == 'a protocol sets x' else ('tank/u', 1.0)
    model = _run_mean(engine, value, param)
    if before == 'set_param_vals':
        engine.sim_helper.set_param_vals([param], [3.0])
    else:
        assert _run_mean(engine, 3.0, param) > model + 0.5
    assert _run_mean(engine, None, param) == pytest.approx(model, rel=1e-6)


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_is_the_value_passed_to_the_run(backend, tmp_path):
    """CUFLynx passes its sliders as id_param_names/id_param_vals: null follows the slider,
    though the parameter is not calibrated."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    passed = _run_mean(engine, None, id_param_names=['tank/u'], id_param_vals=[3.0])
    assert passed == pytest.approx(_run_mean(engine, 3.0), rel=1e-6)


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_a_scale_modifier_reads_its_baseline_from_the_model_on_every_backend(backend, tmp_path):
    """get_default_param_vals also gives a modifier its baseline: scaling k = 0.5 by 1.4 is
    k = 0.7, on a second evaluation too."""
    _skip_unless_available(backend)
    kwargs = dict(ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    scaled = _engine(tmp_path / 'scaled', backend, params=[
        {'name': 'k_scale', 'modifies': ['tank/k'], 'modifier': 'scale', 'min': 0.1,
         'max': 5}], **kwargs)
    plain = _engine(tmp_path / 'plain', backend, params=[
        {'targets': ['tank/k'], 'min': 0.05, 'max': 5}], **kwargs)
    expected = pytest.approx(_cost(plain, [0.7]), rel=1e-5)
    assert _cost(scaled, [1.4]) == expected
    assert _cost(scaled, [1.4]) == expected


def test_a_workflow_step_is_generated_without_a_value_for_a_null_start(tmp_path):
    """The generator gets the first sub-experiment's numbers; a null start is the model's own
    value, so it gives none."""
    from libcuflynx.calibration_workflow.select import protocol_values
    path = tmp_path / 'obs.json'
    path.write_text(json.dumps({'protocol_info': {
        'pre_times': [0], 'sim_times': [[1, 1]],
        'params_to_change': {'tank/u': [[None, 2.0]], 'tank/k': [[0.9, None]]}}}))
    assert protocol_values(str(path)) == {'tank/k': 0.9}


# x(0) is the constant x_init, 2 as loaded
CELLML_X_INIT = CELLML.replace(
    '<variable name="x" units="dimensionless" initial_value="2"/>',
    '<variable name="x_init" units="dimensionless" initial_value="2"/>'
    '<variable name="x" units="dimensionless" initial_value="x_init"/>')


def _run_protocol_means(engine, params_to_change, sim_times, **ids):
    """mean(y) of each sub-experiment of one experiment run with ``params_to_change``."""
    from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
    protocol = {**engine.protocol_info, 'pre_times': [0.0] * len(sim_times),
                'sim_times': sim_times, 'num_experiments': len(sim_times),
                'num_sub_total': sum(map(len, sim_times)),
                'num_sub_per_exp': [len(t) for t in sim_times],
                'params_to_change': params_to_change}
    with contextlib.redirect_stdout(io.StringIO()):
        ok, by_sub, _, _ = ProtocolExecutor(engine.sim_helper).run_protocol(
            protocol, result_variables=['tank/y'], **ids)
    assert ok
    return [np.mean(by_sub[e, s][0]) for e, t in enumerate(sim_times) for s in range(len(t))]


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_on_a_state_is_the_start_the_run_gives_it(backend, tmp_path):
    """x(0) = x_init, 2 in the model. null on x is the start the run gives x, as with no null
    line: x_init calibrated, or given in params_to_change, at 5 starts x at 5; x_init written as
    5 by a script or by an earlier run is not part of the run, so x starts at 2 (Q-0797)."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0},
                     cellml_text=CELLML_X_INIT)
    loaded = pytest.approx(_run_mean(engine, 2.0, 'tank/x'), rel=1e-6)
    changed = _run_mean(engine, 5.0, 'tank/x_init')
    assert changed > _run_mean(engine, 2.0, 'tank/x') + 0.5
    assert _run_mean(engine, None, 'tank/x') == loaded
    assert _run_mean(engine, None, 'tank/x', id_param_names=['tank/x_init'],
                     id_param_vals=[5.0]) == pytest.approx(changed, rel=1e-6)
    engine.sim_helper.set_param_vals(['tank/x_init'], [5.0])
    assert _run_mean(engine, None, 'tank/x') == loaded
    assert _run_protocol_means(
        engine, {'tank/x_init': [[5.0], [None]], 'tank/x': [[None], [None]]},
        [[1.0], [1.0]]) == [pytest.approx(changed, rel=1e-6), loaded]


# x(0) is the computed constant x0 = b*c, 2 as loaded
CELLML_X_COMPUTED = CELLML_X_INIT.replace(
    '<variable name="x_init" units="dimensionless" initial_value="2"/>',
    '<variable name="b" units="dimensionless" initial_value="1"/>'
    '<variable name="c" units="dimensionless" initial_value="2"/>'
    '<variable name="x_init" units="dimensionless"/>').replace(
    '<math xmlns="' + M + '">',
    '<math xmlns="' + M + '"><apply><eq/><ci>x_init</ci>'
    '<apply><times/><ci>b</ci><ci>c</ci></apply></apply>')


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_on_a_state_computed_from_a_calibrated_constant_is_the_runs_start(backend, tmp_path):
    """x(0) = x0 = b*c, 2 in the model. b calibrated, or given in params_to_change, at 2.5
    starts x at 5 without a line for x; null on x starts it there too (Q-0797)."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0},
                     cellml_text=CELLML_X_COMPUTED)
    loaded = _run_mean(engine, 2.0, 'tank/x')
    changed = _run_mean(engine, 5.0, 'tank/x')
    assert changed > loaded + 0.5
    assert _run_mean(engine, 2.5, 'tank/b') == pytest.approx(changed, rel=1e-6)
    assert _run_mean(engine, None, 'tank/x', id_param_names=['tank/b'],
                     id_param_vals=[2.5]) == pytest.approx(changed, rel=1e-6)
    assert _run_protocol_means(engine, {'tank/b': [[2.5]], 'tank/x': [[None]]},
                               [[1.0]]) == [pytest.approx(changed, rel=1e-6)]


# x(0) = x_init stored at -2, where an affine probe v -> 1.5*v + 1 stands still
CELLML_X_INIT_FIXED_POINT = CELLML_X_INIT.replace(
    '<variable name="x_init" units="dimensionless" initial_value="2"/>',
    '<variable name="x_init" units="dimensionless" initial_value="-2"/>')

# x(0) is the computed constant x0 = b/c, 1 as loaded with b = c = 1
CELLML_X_RATIO = CELLML_X_COMPUTED.replace(
    '<variable name="c" units="dimensionless" initial_value="2"/>',
    '<variable name="c" units="dimensionless" initial_value="1"/>').replace(
    '<apply><times/><ci>b</ci><ci>c</ci></apply>', '<apply><divide/><ci>b</ci><ci>c</ci></apply>')

# x(0) is the computed constant x0 = b*c, 0 as loaded with b = c = 0
CELLML_X_PRODUCT_AT_0 = CELLML_X_COMPUTED.replace(
    '"b" units="dimensionless" initial_value="1"', '"b" units="dimensionless" initial_value="0"'
    ).replace('"c" units="dimensionless" initial_value="2"', '"c" units="dimensionless" initial_value="0"')


@pytest.mark.parametrize('model', ['x_init stored at -2', 'x0 = b/c, b = c = 1',
                                   'x0 = b*c, b = c = 0'])
@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_finds_a_calibrated_start_whatever_its_stored_values(backend, model, tmp_path):
    """null on x is the start the calibrated constants give x, whatever values they are stored
    at: x_init = -2, where moving each constant by the same affine map leaves it put;
    b = c = 1, where moving both by one map leaves b/c at 1; and b = c = 0, where moving either
    alone leaves b*c at 0 (#1157)."""
    _skip_unless_available(backend)
    cellml, names, vals, x_stored, x_changed = {
        'x_init stored at -2': (CELLML_X_INIT_FIXED_POINT, ['tank/x_init'], [5.0], -2.0, 5.0),
        'x0 = b/c, b = c = 1': (CELLML_X_RATIO, ['tank/b', 'tank/c'], [6.0, 2.0], 1.0, 3.0),
        'x0 = b*c, b = c = 0': (CELLML_X_PRODUCT_AT_0, ['tank/b', 'tank/c'], [2.5, 2.0], 0.0, 5.0),
    }[model]
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0},
                     cellml_text=cellml)
    stored, changed = _run_mean(engine, x_stored, 'tank/x'), _run_mean(engine, x_changed, 'tank/x')
    assert abs(changed - stored) > 0.5
    assert _run_mean(engine, None, 'tank/x', id_param_names=names,
                     id_param_vals=vals) == pytest.approx(changed, rel=1e-6)
    assert _run_protocol_means(
        engine, {**{n: [[v]] for n, v in zip(names, vals)}, 'tank/x': [[None]]},
        [[1.0]]) == [pytest.approx(changed, rel=1e-6)]


def _x_init_is(expression, variables):
    """CELLML_X_COMPUTED with x(0) = x_init = ``expression`` (MathML) of the constants
    ``variables`` ({name: stored value}) in place of b and c."""
    declared = ''.join(f'<variable name="{n}" units="dimensionless" initial_value="{v}"/>'
                       for n, v in variables.items())
    return CELLML_X_COMPUTED.replace(
        '<variable name="b" units="dimensionless" initial_value="1"/>'
        '<variable name="c" units="dimensionless" initial_value="2"/>', declared).replace(
        '<apply><times/><ci>b</ci><ci>c</ci></apply>', expression)


# dx/dt = ln(p) - 2 k x: p, 5 as loaded, is in the rate only
CELLML_RATE_LN_P = CELLML.replace(
    '<variable name="u" units="per_s" initial_value="1"/>',
    '<variable name="u" units="per_s" initial_value="1"/>'
    '<variable name="p" units="dimensionless" initial_value="5"/>').replace(
    '<apply><minus/><ci>u</ci>', '<apply><minus/><apply><ln/><ci>p</ci></apply>')
CELLML_X_LN_EXP = _x_init_is('<apply><plus/><apply><ln/><ci>b</ci></apply>'
                             '<apply><exp/><ci>c</ci></apply></apply>', {'b': 1, 'c': 0})
CELLML_X_MAX = _x_init_is('<apply><max/><ci>b</ci><cn cellml:units="dimensionless">100</cn>'
                          '</apply>', {'b': 4})


@pytest.mark.parametrize('model', ['dx/dt = ln(p) - 2kx', 'x0 = ln(b) + exp(c)',
                                   'x0 = max(b, 100)'])
@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_on_a_state_reads_its_start_from_the_equations(backend, model, tmp_path):
    """null on x is the start the calibrated constants give x, read from the model's equations
    with no evaluation at other values: p in the rate only (x starts at 2, ln(p) defined only
    for p > 0), x0 = ln(b) + exp(c) (b at 3 starts x at 1 + ln 3) and x0 = max(b, 100), b
    stored at 4, which moves only above 100 (b at 150 starts x at 150) (#1157)."""
    _skip_unless_available(backend)
    cellml, names, vals, x_start, x_stored = {
        'dx/dt = ln(p) - 2kx': (CELLML_RATE_LN_P, ['tank/p'], [6.0], 2.0, 2.0),
        'x0 = ln(b) + exp(c)': (CELLML_X_LN_EXP, ['tank/b'], [3.0], 1.0 + np.log(3.0), 1.0),
        'x0 = max(b, 100)': (CELLML_X_MAX, ['tank/b'], [150.0], 150.0, 100.0),
    }[model]
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0},
                     cellml_text=cellml)
    ids = {'id_param_names': names, 'id_param_vals': vals}
    expected = _run_mean(engine, x_start, 'tank/x', **ids)
    if x_start != x_stored:
        assert abs(expected - _run_mean(engine, x_stored, 'tank/x', **ids)) > 0.5
    assert _run_mean(engine, None, 'tank/x', **ids) == pytest.approx(expected, rel=1e-6)
    assert _run_protocol_means(
        engine, {**{n: [[v]] for n, v in zip(names, vals)}, 'tank/x': [[None]]},
        [[1.0]]) == [pytest.approx(expected, rel=1e-6)]


# x(0) = z, with z + z*z = b*m a nonlinear system of constants
CELLML_X_NLA = CELLML.replace(
    '<variable name="x" units="dimensionless" initial_value="2"/>',
    '<variable name="m" units="dimensionless" initial_value="1"/>'
    '<variable name="b" units="dimensionless" initial_value="2"/>'
    '<variable name="z" units="dimensionless"/>'
    '<variable name="x" units="dimensionless" initial_value="z"/>').replace(
    '<math xmlns="' + M + '">',
    '<math xmlns="' + M + '"><apply><eq/><apply><plus/><ci>z</ci>'
    '<apply><times/><ci>z</ci><ci>z</ci></apply></apply>'
    '<apply><times/><ci>b</ci><ci>m</ci></apply></apply>')


def test_the_equations_start_a_state_from_a_nonlinear_systems_constants():
    """The dependence libOpenCOR's and the batched C solvers' set_param_vals read from libCellML's
    analysis: x(0) = z, with z + z*z = b*m, moves with b and m and not with u. libOpenCOR
    itself cannot load such a model (it stops on a state started from z) (#1157)."""
    import libcellml as lc
    from libcuflynx.solver_wrappers.computed_states import analyser_graph, states_moved
    analyser = lc.Analyser()
    analyser.analyseModel(lc.Parser(False).parseModel(CELLML_X_NLA))
    assert analyser.issueCount() == 0
    graph = analyser_graph(analyser.analyserModel(),
                           lambda av: f'{av.variable().parent().name()}/{av.variable().name()}')
    assert states_moved(graph, {'tank/b'}) == states_moved(graph, {'tank/m'}) == {'tank/x'}
    assert states_moved(graph, {'tank/u'}) == states_moved(graph, {'tank/k'}) == set()
    assert states_moved(graph, {'tank/b'}, cut={'tank/z'}) == set()


def test_libopencor_moves_the_states_myokit_moves_for_every_constant_of_a_shipped_model():
    """For every constant of the shipped (imported, then flattened) 3compartment model,
    libOpenCOR's set_param_vals moves the states Myokit finds initialised from it; setting each
    to its own value leaves the run as it was (#1157)."""
    pytest.importorskip('libopencor')
    from libcuflynx.solver_wrappers import get_simulation_helper
    path = os.path.join(os.path.dirname(__file__), 'test_inputs', '3compartment_unflattened',
                        '3compartment.cellml')
    with contextlib.redirect_stdout(io.StringIO()):
        loc = get_simulation_helper(solver='CVODE_libopencor', model_path=path, dt=0.01,
                                    sim_time=0.1, pre_time=0.0)
        myo = get_simulation_helper(solver='CVODE_myokit', model_path=path, dt=0.01,
                                    sim_time=0.1, pre_time=0.0)
    constants = loc._constants
    moved = {c: {name.replace('/', '.') for _, name in loc.states_initialised_by([c])}
             for c in constants}
    assert moved == {c: {name for _, name in myo.states_initialised_by([c])} for c in constants}
    assert any(moved.values())
    states = loc._states
    assert loc.run()
    before = loc.get_results(states, flatten=True)
    loc.reset_and_clear()
    for c, value in zip(constants, loc.get_default_param_vals(constants)):
        loc.set_param_vals([c], [value])
    assert loc.run()
    np.testing.assert_array_equal(loc.get_results(states, flatten=True), before)


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_a_calibrated_initial_value_keeps_an_offline_warm_ups_end_state(backend, tmp_path):
    """After a warm-up, x_init calibrated at 5 leaves x at the warm-up's end state, as with
    x_init not calibrated; x_init given by the protocol starts x at 5."""
    _skip_unless_available(backend)
    if backend == 'CVODES_batched_c':
        pytest.skip(f'{backend} has no offline warm-up')
    if backend == 'aadc_semi_implicit':
        pytest.xfail('AADC starts x at the calibrated x_init after a warm-up (#1160)')
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0},
                     cellml_text=CELLML_X_INIT)
    cold = _run_mean(engine, 5.0, 'tank/x')
    engine.sim_helper.run_offline_pre_and_set_default_state(0.7)
    warm = _run_mean(engine, 1.0)
    assert warm != pytest.approx(cold, rel=1e-3)
    assert _run_mean(engine, 1.0, id_param_names=['tank/x_init'],
                     id_param_vals=[5.0]) == pytest.approx(warm, rel=1e-6)
    assert _run_mean(engine, 5.0, 'tank/x_init') == pytest.approx(cold, rel=1e-6)


@pytest.mark.parametrize('first', [3.0, None])
@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_on_a_state_the_run_starts_carries_it_on_in_a_later_sub_experiment(
        backend, first, tmp_path):
    """x_init calibrated to 3; x is 3 or null (so 3) in the first sub-experiment and null in the
    second: the run is the one with no line for x, so the second runs on from where the first
    ended, as the solver runs sub-experiments (it was refused)."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0},
                     cellml_text=CELLML_X_INIT)
    ids = {'id_param_names': ['tank/x_init'], 'id_param_vals': [3.0]}
    no_line = _run_protocol_means(engine, {'tank/u': [[1.0, 1.0]]}, [[1.0, 1.0]], **ids)
    assert no_line[0] == pytest.approx(_run_mean(engine, 3.0, 'tank/x'), rel=1e-6)
    assert _run_protocol_means(engine, {'tank/x': [[first, None]]}, [[1.0, 1.0]],
                               **ids) == pytest.approx(no_line, rel=1e-6)


def _toy_x_init_from_a_derivation(folder, backend, stored):
    """derivation_toy's model, whose python derivation gives x_init = k q = 2 (x_init stored as
    1, or with no value when not ``stored``), not tau."""
    from derivation_toy import SOLVERS, toy_model
    cellml = toy_model(folder, 'myokit', coupled=False)
    if not stored:
        text = open(cellml).read()
        unset = text.replace('<variable name="x_init" units="dimensionless" initial_value="1"/>',
                             '<variable name="x_init" units="dimensionless"/>')
        assert unset != text
        with open(cellml, 'w') as f:
            f.write(unset)
    path, model_type = cellml, SOLVERS[backend][1]
    if model_type != 'cellml':
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(cellml, output_dir=str(folder), module_name='toy',
                               casadi_compat=model_type == 'casadi_python',
                               aadc_compat=model_type == 'aadc_python').generate()
    with open(os.path.join(str(folder), 'f.py'), 'w') as f:
        f.write('def f(inputs, units):\n    return {"x_init": inputs["k"] * inputs["q"]}\n')
    with open(os.path.splitext(path)[0] + '_python_derivations.json', 'w') as f:
        json.dump({'derivations': [{
            'name': 'x_init_of_k', 'python': 'f.py:f', 'inputs': {'k': 'drv/k', 'q': 'drv/q'},
            'outputs': {'x_init': 'cell/x_init'},
            'units': dict.fromkeys(('k', 'q', 'x_init'), 'dimensionless')}]}, f)
    return path


@pytest.mark.parametrize('stored', [True, False], ids=['x_init stored', 'x_init unset'])
@pytest.mark.parametrize('backend', ['myokit', 'solve_ivp', 'casadi', 'aadc'])
def test_null_on_a_state_a_derivation_starts_is_its_derived_start(backend, stored, tmp_path):
    """x(0) = x_init, which a python derivation sets to 2: null on x starts it at 2, as with no
    null line, also when x_init has no value in the CellML (that was refused)."""
    from derivation_toy import SOLVERS
    from libcuflynx.protocol_runners import ProtocolRunner
    if backend in ('casadi', 'aadc'):
        pytest.importorskip(backend)
    solver, model_type, solver_info = SOLVERS[backend]
    if not stored and model_type != 'cellml':
        pytest.skip('the python generators refuse a constant with no value')
    runner = ProtocolRunner(_toy_x_init_from_a_derivation(tmp_path, backend, stored),
                            solver=solver, model_type=model_type,
                            inp_data_dict={'dt': 0.01,
                                           'solver_info': {'solver': solver, **solver_info}})
    for ptc in ({}, {'cell/x': [[None]]}):
        with contextlib.redirect_stdout(io.StringIO()):
            _, results, _ = runner.run_protocols(
                protocol_info={'pre_times': [0.0], 'sim_times': [[1.0]],
                               'params_to_change': ptc}, result_variables=[['cell/x']])
        assert np.ravel(np.asarray(results[0][0], dtype=float))[0] == pytest.approx(2.0)


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_on_a_state_after_an_offline_warm_up_is_its_loaded_value(backend, tmp_path):
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    if backend == 'CVODES_batched_c':
        pytest.skip(f'{backend} has no offline warm-up')
    loaded = _run_mean(engine, 2.0, 'tank/x')
    engine.sim_helper.run_offline_pre_and_set_default_state(3.0)
    assert engine.sim_helper.get_default_param_vals(['tank/x'])[0] == pytest.approx(2.0)
    assert _run_mean(engine, None, 'tank/x') == pytest.approx(loaded, rel=1e-6)


@pytest.mark.parametrize('backend', ['CVODE_myokit', 'CVODE_libopencor'])
def test_every_run_after_an_offline_warm_up_starts_from_its_end_state(backend, tmp_path):
    """modify_params_and_run_and_get_results ends with reset_and_clear, which keeps the warm-up:
    the next run starts from its end state too, not the model's initial values (#1091)."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    helper = engine.sim_helper

    def run_mean():
        with contextlib.redirect_stdout(io.StringIO()):
            y = helper.modify_params_and_run_and_get_results(['tank/u'], [0.5], ['tank/y'],
                                                             absolute=True)
        return float(np.mean(y[0]))

    cold = run_mean()
    helper.run_offline_pre_and_set_default_state(3.0)
    first, second = run_mean(), run_mean()
    assert first != pytest.approx(cold, rel=1e-3)
    assert second == pytest.approx(first, rel=1e-6)
    assert _run_mean(engine, 0.5) == pytest.approx(first, rel=1e-6)


@pytest.mark.parametrize('backend', ['CVODE_myokit', 'CVODE_libopencor'])
def test_reset_and_clear_after_a_warm_up_restores_the_parameter_and_keeps_the_warm_start(
        backend, tmp_path):
    """After a warm-up and a run with another u, reset_and_clear gives u back at the model's
    value and the start at the warm-up's end state; restoring the constants (which re-reads the
    model's initial values) does not drop the warm-up (#1091, #1098)."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    helper = engine.sim_helper

    def plain_mean():
        with contextlib.redirect_stdout(io.StringIO()):
            assert helper.run()
        y = helper.get_results(['tank/y'])
        helper.reset_and_clear()
        return float(np.mean(y[0]))

    helper.run_offline_pre_and_set_default_state(3.0)
    warm = plain_mean()
    with contextlib.redirect_stdout(io.StringIO()):
        helper.modify_params_and_run_and_get_results(['tank/u'], [0.5], ['tank/y'], absolute=True)
    assert helper.get_init_param_vals(['tank/u'])[0] == pytest.approx(U_MODEL)
    assert plain_mean() == pytest.approx(warm, rel=1e-6)


@pytest.mark.parametrize('backend', ['CVODE_myokit', 'CVODE_libopencor'])
def test_a_factor_on_a_state_after_a_warm_up_scales_its_loaded_value_run_after_run(
        backend, tmp_path):
    """A relative factor on a state multiplies its value as loaded, not the warm-up's end state
    (#1084), in every run; the other states start warm, and reset_and_clear still reports the
    warm start as the state's initial value (#1091)."""
    _skip_unless_available(backend)
    engine = _engine(tmp_path, backend, ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    helper = engine.sim_helper
    helper.run_offline_pre_and_set_default_state(3.0)
    warm_x = helper.get_init_param_vals(['tank/x'])[0]
    loaded_x = helper.get_default_param_vals(['tank/x'])[0]
    assert loaded_x != pytest.approx(warm_x, rel=1e-3)

    def doubled_x_mean():
        with contextlib.redirect_stdout(io.StringIO()):
            y = helper.modify_params_and_run_and_get_results(['tank/x'], [2.0], ['tank/y'])
        assert helper.get_init_param_vals(['tank/x'])[0] == pytest.approx(warm_x, rel=1e-9)
        return float(np.mean(y[0]))

    with contextlib.redirect_stdout(io.StringIO()):
        absolute = helper.modify_params_and_run_and_get_results(['tank/x'], [2 * loaded_x],
                                                                ['tank/y'], absolute=True)
    assert doubled_x_mean() == pytest.approx(float(np.mean(absolute[0])), rel=1e-6)
    assert doubled_x_mean() == pytest.approx(float(np.mean(absolute[0])), rel=1e-6)


@pytest.mark.parametrize('ended', [False, True], ids=['trace set', 'trace set then ended'])
def test_a_trace_bound_after_a_myokit_warm_up_keeps_it_run_after_run(ended, tmp_path):
    """Binding or unbinding a trace rebuilds Myokit's simulation; every run after it still
    starts from the warm-up's end state, not only the first (#1100)."""
    engine = _engine(tmp_path, 'CVODE_myokit', ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    helper = engine.sim_helper
    helper.run_offline_pre_and_set_default_state(3.0)
    warm_x = helper.get_init_param_vals(['tank/x'])[0]
    untraced = {'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}}
    helper.set_protocol_info({**untraced, 'params_to_change': {'tank/k': [['T']]},
                              'protocol_traces': {'T': {'t': [0.0, 1.0], 'values': [0.5, 0.5]}}})
    if ended:
        helper.set_protocol_info(untraced)

    def plain_mean():
        if not ended:
            helper.set_param_vals(['tank/k'], ['T'])
        with contextlib.redirect_stdout(io.StringIO()):
            assert helper.run()
        y = helper.get_results(['tank/y'])
        helper.reset_and_clear()
        return float(np.mean(y[0]))

    assert helper.has_offline_default_state()
    assert helper.get_init_param_vals(['tank/x'])[0] == pytest.approx(warm_x, rel=1e-9)
    first = plain_mean()
    assert [plain_mean(), plain_mean()] == pytest.approx([first, first], rel=1e-6)


def test_enable_fsa_after_a_myokit_warm_up_keeps_it_run_after_run(tmp_path):
    """enable_fsa rebuilds Myokit's simulation with sensitivities; called by a script after an
    offline warm-up, every run after it still starts from the warm-up's end state (#1108)."""
    engine = _engine(tmp_path, 'CVODE_myokit', ptc={}, sim_times=[[1.0]], values={(0, 0): 1.0})
    helper = engine.sim_helper
    helper.run_offline_pre_and_set_default_state(3.0)
    warm_x = helper.get_init_param_vals(['tank/x'])[0]

    def mean_y():
        with contextlib.redirect_stdout(io.StringIO()):
            assert helper.run()
        y = helper.get_results(['tank/y'])
        helper.reset_and_clear()
        return float(np.mean(y[0]))

    warm = mean_y()
    helper.enable_fsa(['tank/y'], ['tank/k'])
    assert helper.has_offline_default_state()
    assert helper.get_init_param_vals(['tank/x'])[0] == pytest.approx(warm_x, rel=1e-9)
    assert [mean_y(), mean_y()] == pytest.approx([warm, warm], rel=1e-6)


def test_the_myokit_loaded_values_survive_a_rebuilt_simulation(tmp_path):
    """A gradient or a new traced input rebuilds the simulation from a model that
    set_param_vals has written to."""
    engine = _engine(tmp_path, 'CVODE_myokit', do_ad=True, ptc={}, sim_times=[[1.0]],
                     values={(0, 0): 1.0}, cellml_text=CELLML_X_INIT)
    helper, names = engine.sim_helper, ['tank/x', 'tank/x_init', 'tank/k']
    helper.set_param_vals(names[1:], [5.0, 3.0])
    with contextlib.redirect_stdout(io.StringIO()):
        engine.get_gradient(TRUTH)
    assert helper.get_default_param_vals(names) == [2.0, 2.0, 0.5]
    helper.set_param_vals(names[1:], [5.0, 3.0])
    helper._recreate_simulation()
    assert helper.get_default_param_vals(names) == [2.0, 2.0, 0.5]


# --- one parameter, named differently in params_for_id and params_to_change --------------------

#: a parameter's name in its component, and in the component a generated model keeps it in
OTHER_NAMES = {'global': ('global/k', 'parameters_global/k'),
               'vessel': ('tank/a', 'parameters/a_tank')}
#: CELLML with k in parameters_global and a in parameters
HOISTED = CELLML.replace(
    '<variable name="k" units="per_s" initial_value="0.5"/>',
    '<variable name="k" units="per_s" interface="public"/>').replace(
    '<variable name="a" units="dimensionless" initial_value="1"/>',
    '<variable name="a" units="dimensionless" interface="public"/>').replace(
    '</component></model>', '''</component>
 <component name="parameters">
  <variable name="a_tank" units="dimensionless" initial_value="1" interface="public"/></component>
 <component name="parameters_global">
  <variable name="k" units="per_s" initial_value="0.5" interface="public"/></component>
 <connection component_1="parameters" component_2="tank">
  <map_variables variable_1="a_tank" variable_2="a"/></connection>
 <connection component_1="parameters_global" component_2="tank">
  <map_variables variable_1="k" variable_2="k"/></connection></model>''')
#: one sub-experiment per experiment, which AADC runs too
TWO_TIMES = [[1.0], [1.0]]


def _named_engine(tmp_path, backend, calibrated, changed, rows, **kwargs):
    return _engine(tmp_path, backend, ptc={changed: rows}, sim_times=TWO_TIMES,
                   values={(0, 0): 1.0, (1, 0): 1.0}, cellml_text=HOISTED, params=[
                       {'targets': [calibrated], 'min': 0.05, 'max': 5, 'name_for_plotting': 'p',
                        'prior': 'uniform'}], **kwargs)


@pytest.mark.parametrize('parameter', list(OTHER_NAMES))
@pytest.mark.parametrize('backend', list(MODEL_TYPE))
def test_null_is_the_calibrated_value_by_any_of_the_parameters_names(backend, parameter, tmp_path):
    from types import SimpleNamespace

    from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs
    _skip_unless_available(backend)
    here, there = OTHER_NAMES[parameter]
    rows, costs = [[None], [0.9]], []
    for i, (calibrated, changed) in enumerate(
            [(here, here), (here, there), (there, here), (there, there)]):
        engine = _named_engine(tmp_path / str(i), backend, calibrated, changed, rows)
        costs.append([_cost(engine, [p]) for p in (0.7, 1.4)])
        engine.best_param_vals = np.array([0.7])
        plotter = ParamIDPlotOutputs(SimpleNamespace(param_id=engine,
                                                     protocol_info=engine.protocol_info))
        assert plotter._model_param_value(changed, 0, 0) == pytest.approx(0.7)
    assert abs(costs[0][0] - costs[0][1]) > 0.1
    np.testing.assert_allclose(costs, [costs[0]] * 4, rtol=1e-9)


@pytest.mark.parametrize('calibrated, changed', [('global/k', 'parameters_global/k'),
                                                 ('parameters_global/k', 'global/k')])
def test_a_gradient_knows_the_calibrated_parameter_by_its_other_name(
        calibrated, changed, tmp_path):
    """Always null, both gradients are the finite differences; with a number in one experiment,
    CasADi's still is and Myokit's FSA refuses."""
    for backend, rows in [('CVODE_myokit', [[None], [None]]),
                          ('casadi_integrator', [[None], [None]]),
                          ('casadi_integrator', [[None], [0.9]])]:
        _skip_unless_available(backend)
        folder = tmp_path / f'{backend}{rows[1][0]}'
        engine = _named_engine(folder, backend, calibrated, changed, rows, do_ad=True)
        plain = _named_engine(folder, backend, calibrated, changed, rows)
        fd = (_cost(plain, [0.701]) - _cost(plain, [0.699])) / 0.002
        assert abs(fd) > 0.1
        with contextlib.redirect_stdout(io.StringIO()):
            assert float(np.ravel(engine.get_gradient(np.array([0.7])))[0]) == pytest.approx(
                fd, rel=2e-3)
    engine = _named_engine(tmp_path / 'set', 'CVODE_myokit', calibrated, changed,
                           [[None], [0.9]], do_ad=True)
    with pytest.raises(NotImplementedError, match=changed):
        engine.get_gradient(np.array([0.7]))


def test_a_pooled_plot_places_a_null_at_the_value_a_modifier_gives(tmp_path):
    """k = 0.5 scaled by 1.4 is drawn at 0.7, not at the scale."""
    from types import SimpleNamespace

    from libcuflynx.param_id.plot_outputs import ParamIDPlotOutputs
    engine = _engine(tmp_path, 'CVODE_myokit', ptc={'tank/k': [[None], [0.9]]}, sim_times=TWO_TIMES,
                     values={(0, 0): 1.0, (1, 0): 1.0}, params=[
                         {'name': 'k_scale', 'modifies': ['tank/k'], 'modifier': 'scale',
                          'min': 0.1, 'max': 5}])
    engine.best_param_vals = np.array([1.4])
    plotter = ParamIDPlotOutputs(SimpleNamespace(param_id=engine,
                                                 protocol_info=engine.protocol_info))
    assert plotter._model_param_value('tank/k', 0, 0) == pytest.approx(0.7)
