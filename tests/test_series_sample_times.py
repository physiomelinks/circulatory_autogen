"""A series' cost reads its samples at the times the solver put them (#1136).

On a segment dt does not divide, CVODE_myokit, the CasADi helper, the batched C solvers and
libOpenCOR place their samples sim_time/steps apart and AADC places them dt apart, so the cost
cannot assume k*dt. Model: ``x' = theta``, ``x(0) = 0``: a straight line, which linear
interpolation reproduces exactly, so the cost at the true theta is zero whichever grid the solver
uses, once the samples are compared at their own times.
"""
import contextlib
import io
import json

import numpy as np
import pytest

from libcuflynx.param_id.paramID import CVS0DParamID, ParamID

RAMP = """<?xml version='1.0' encoding='UTF-8'?>
<model name="ramp" xmlns="http://www.cellml.org/cellml/2.0#">
  <component name="ramp">
    <variable name="t" units="dimensionless" interface="public"/>
    <variable name="x" units="dimensionless" initial_value="0" interface="public"/>
    <variable name="theta" units="dimensionless" initial_value="1" interface="public"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply><ci>theta</ci></apply>
    </math>
  </component>
</model>
"""

# (solver, model_type, generator options, solver_info)
SOLVERS = {
    'CVODE_myokit': ('cellml', None, {'rtol': 1e-10, 'atol': 1e-12}),
    'CVODE_libopencor': ('cellml', None, {}),
    'BE_batched_c': ('cellml', None, {}),
    'casadi_integrator': ('casadi_python', {'casadi_compat': True},
                          {'method': 'cvodes', 'reltol': 1e-10, 'abstol': 1e-12}),
    'solve_ivp': ('python', {}, {'method': 'LSODA', 'rtol': 1e-10, 'atol': 1e-12}),
    'aadc_semi_implicit': ('aadc_python', {'aadc_compat': True}, {'method': 'rk4'}),
}
SOLVER_PARAMS = [pytest.param('CVODE_libopencor', marks=pytest.mark.need_libopencor)] + [
    s for s in SOLVERS if s != 'CVODE_libopencor']


def _param_id(tmp_path, solver, dt, sim_time, obs_dt, do_ad=False):
    if solver == 'aadc_semi_implicit':
        pytest.importorskip('aadc')
    model_type, generate, solver_info = SOLVERS[solver]
    path = str(tmp_path / 'ramp.cellml')
    with open(path, 'w') as f:
        f.write(RAMP)
    if generate is not None:
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=str(tmp_path), module_name='ramp',
                               **generate).generate()
    t = np.arange(int(sim_time / obs_dt + 1e-9) + 1) * obs_dt
    obs = {'protocol_info': {'pre_times': [0.0], 'sim_times': [[sim_time]],
                             'params_to_change': {}},
           'data_items': [{'data_item_name': 'x', 'data_type': 'series', 'operation': None,
                           'operands': ['ramp/x'], 'unit': 'dimensionless', 'weight': 1.0,
                           'value': t.tolist(), 'std': 0.01, 'obs_dt': obs_dt,
                           'experiment_idx': 0, 'subexperiment_idx': 0}]}
    params = {'version': 1, 'params': [{'targets': ['ramp/theta'], 'min': 0.3, 'max': 3.0,
                                        'name_for_plotting': 'theta'}]}
    json.dump(obs, open(tmp_path / 'obs.json', 'w'))
    json.dump(params, open(tmp_path / 'params.json', 'w'))
    with contextlib.redirect_stdout(io.StringIO()):
        return CVS0DParamID(path, model_type, 'CMA-ES', False, 'ramp',
                            params_for_id_path=str(tmp_path / 'params.json'),
                            param_id_obs_path=str(tmp_path / 'obs.json'),
                            sim_time=None, pre_time=None, dt=dt,
                            solver_info={'solver': solver, **solver_info}, do_ad=do_ad,
                            DEBUG=False, param_id_output_dir=str(tmp_path),
                            resources_dir=str(tmp_path)).param_id


@pytest.mark.integration
@pytest.mark.parametrize('solver', SOLVER_PARAMS)
@pytest.mark.parametrize('dt, obs_dt', [(0.03, 0.1), (0.07, 0.07)],
                         ids=['interpolated', 'obs_dt-equals-dt'])
def test_the_cost_at_the_truth_is_zero_on_a_segment_dt_does_not_divide(tmp_path, solver, dt,
                                                                      obs_dt):
    pid = _param_id(tmp_path, solver, dt, 1.0, obs_dt)
    with contextlib.redirect_stdout(io.StringIO()):
        cost = float(np.ravel(pid.get_cost_from_params(np.array([1.0])))[0])
    assert cost < 1e-8


@pytest.mark.integration
def test_the_symbolic_cost_reads_the_same_times(tmp_path):
    pid = _param_id(tmp_path, 'casadi_integrator', 0.03, 1.0, 0.1, do_ad=True)
    with contextlib.redirect_stdout(io.StringIO()):
        assert float(np.ravel(pid.get_cost_ca(np.array([1.0])))[0]) < 1e-8
        assert float(np.ravel(pid.get_cost_ca(np.array([1.2])))[0]) > 1.0


class _Fake:
    dt = 0.1
    obs_info = {'ground_truth_series': [np.arange(4) * 0.25], 'std_series_vec': [np.ones(4)],
                'obs_dt': [0.25], 'series_idx_to_obs_idx': [0], 'experiment_idxs': [0],
                'subexperiment_idxs': [0]}


@pytest.mark.unit
def test_samples_dt_apart_keep_the_k_dt_grid_and_others_are_read_where_they_are():
    fake = _Fake()
    fake._segment_sample_times = {(0, 0): np.linspace(0, 1.0, 11) * (1 + 1e-13)}
    assert ParamID._series_sample_times(fake, 0, 11) is None        # k*dt: the cost as before
    assert ParamID._series_sample_times(fake, 0, 12) is None        # not this run's samples
    times = np.linspace(0, 0.75, 4)                                 # 0.25 apart, not dt
    fake._segment_sample_times = {(0, 0): times}
    assert ParamID._series_sample_times(fake, 0, 4) is times
    series, obs, _ = ParamID._align_series_to_ground_truth(fake, times.copy(), 0)
    np.testing.assert_allclose(series, obs, atol=1e-15)
