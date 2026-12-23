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


def closed_form_means(a, k, ptc=PTC, u_model=U_MODEL):
    """Mean of y per (experiment, sub-experiment), null being the model's (calibrated) value."""
    means = {}
    for e, times in enumerate(SIM_TIMES):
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


def _model(folder, model_type):
    cellml = os.path.join(folder, 'decay.cellml')
    with open(cellml, 'w') as f:
        f.write(CELLML)
    if model_type == 'cellml':
        return cellml
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    with contextlib.redirect_stdout(io.StringIO()):
        return PythonGenerator(cellml, output_dir=folder, module_name='decay_m',
                               casadi_compat=model_type == 'casadi_python',
                               aadc_compat=model_type == 'aadc_python').generate()


def _engine(tmp_path, backend, do_ad=False, values=None):
    from libcuflynx.param_id.paramID import CVS0DParamID
    out = os.path.join(str(tmp_path), f'{backend}_{do_ad}')
    os.makedirs(out, exist_ok=True)
    values = values or closed_form_means(*TRUTH)
    items = [{'data_item_name': f'y{e}{s}', 'data_type': 'constant', 'operation': 'mean',
              'operands': ['tank/y'], 'unit': 'dimensionless', 'weight': 1.0,
              'value': float(v), 'std': 0.1, 'experiment_idx': e, 'subexperiment_idx': s}
             for (e, s), v in values.items()]
    with open(os.path.join(out, 'obs.json'), 'w') as f:
        json.dump({'protocol_info': {'pre_times': [0.0, 0.0], 'sim_times': SIM_TIMES,
                                     'params_to_change': PTC}, 'data_items': items}, f)
    with open(os.path.join(out, 'params.json'), 'w') as f:
        json.dump({'version': 1, 'params': [
            {'targets': [f'tank/{c}'], 'min': 0.05, 'max': 5, 'name_for_plotting': c,
             'prior': 'uniform'} for c in CALIBRATED]}, f)
    info = dict(SOLVER_INFO[backend], solver=backend)
    with contextlib.redirect_stdout(io.StringIO()):
        outer = CVS0DParamID(
            _model(out, MODEL_TYPE[backend]), MODEL_TYPE[backend], 'sp_minimize', False,
            'decay', params_for_id_path=os.path.join(out, 'params.json'),
            param_id_obs_path=os.path.join(out, 'obs.json'), sim_time=None, pre_time=None,
            solver_info=info, dt=0.01, do_ad=do_ad, DEBUG=True, param_id_output_dir=out,
            resources_dir=out)
    return outer.param_id


def _cost(engine, p):
    with contextlib.redirect_stdout(io.StringIO()):
        return float(np.ravel(engine.get_cost_from_params(np.asarray(p, float)))[0])


@pytest.mark.parametrize('backend', list(MODEL_TYPE))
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


@pytest.mark.parametrize('backend', ['casadi_integrator', 'CVODE_myokit', 'aadc_semi_implicit'])
def test_the_gradient_with_a_null_calibrated_parameter_matches_finite_differences(
        backend, tmp_path):
    """k is calibrated and null in three of five sub-experiments: those depend on it, so its
    gradient is not zero (CasADi froze every params_to_change key)."""
    _skip_unless_available(backend)
    values = closed_form_means(*(TRUTH * [1.05, 0.9]))
    engine = _engine(tmp_path, backend, do_ad=True, values=values)
    fd_engine = _engine(tmp_path, 'CVODE_myokit' if backend != 'aadc_semi_implicit'
                        else backend, values=values)
    with contextlib.redirect_stdout(io.StringIO()):
        g = np.ravel(np.asarray(engine.get_gradient(TRUTH), dtype=float))
    h = 1e-5
    fd = np.array([(_cost(fd_engine, TRUTH + h * e) - _cost(fd_engine, TRUTH - h * e)) / (2 * h)
                   for e in np.eye(len(TRUTH))])
    assert abs(fd[1]) > 1
    np.testing.assert_allclose(g, fd, rtol=2e-3)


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
