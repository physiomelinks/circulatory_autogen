"""A derived series whose operation_kwargs name a parameter that params_to_change sets null
(protocol_runners/derived_series.py, protocol_executor.derived_null_values): it gets the value the
run uses, on every backend, and under CasADi do_ad a calibrated parameter stays its symbol."""
import contextlib
import io
import json
import os

import numpy as np
import pytest

import test_params_to_change_null as N
from derivation_toy import toy_param_id
from libcuflynx.param_id.paramID import CVS0DParamID

OPS = '''import numpy as np


def scaled(x, w):
    return 2 * w * x


def kwarg_value(x, w=None):
    return np.full(np.shape(x), np.nan if w is None else w)
'''
TIMES = [[1.0, 1.0], [1.5, 1.5]]
U = [[None, 4.0], [3.0, None]]
K = [[None, 0.9], [1.2, None]]


def _quiet(f, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kwargs)


def _ops(folder):
    path = os.path.join(str(folder), 'ops.py')
    with open(path, 'w') as f:
        f.write(OPS)
    return path


def _closed(a, k):
    """{item: mean} of y = a x and of the derived 2 k x, x' = u - 2 k x from x = 2 (u 1 when null,
    k the calibrated one when null)."""
    out = {}
    for e, times in enumerate(TIMES):
        x = 2.0
        for s, T in enumerate(times):
            u = 1.0 if U[e][s] is None else U[e][s]
            kk = k if K[e][s] is None else K[e][s]
            t = np.linspace(0, T, int(round(T / .01)) + 1)
            xt = u / (2 * kk) + (x - u / (2 * kk)) * np.exp(-2 * kk * t)
            out.update({f'y{e}{s}': a * xt.mean(), f'kx{e}{s}': 2 * kk * xt.mean()})
            x = xt[-1]
    return out


def _engine(folder, names, do_ad):
    """CasADi engine calibrating a and k of the hoisted model; ``names`` spells k in
    (params_for_id, params_to_change, the derived series' kwarg)."""
    folder = str(folder)
    os.makedirs(folder)
    kid, kptc, kkw = names
    items = [{'data_item_name': n, 'data_type': 'constant', 'operation': 'mean',
              'operands': ['tank/y' if n[0] == 'y' else 'kx'], 'unit': 'dimensionless',
              'weight': 1.0, 'value': float(v), 'std': .1, 'experiment_idx': int(n[-2]),
              'subexperiment_idx': int(n[-1])} for n, v in _closed(1.2, 0.8).items()]
    obs = {'protocol_info': {'pre_times': [0.0, 0.0], 'sim_times': TIMES,
                             'params_to_change': {'tank/u': U, kptc: K}},
           'data_items': items,
           'derived_series': [{'name': 'kx', 'operation': 'scaled', 'operands': ['tank/x'],
                               'operation_kwargs': {'w': kkw}}]}
    params = {'version': 1, 'params': [
        {'targets': [target], 'min': .05, 'max': 5, 'name_for_plotting': target}
        for target in ('tank/a', kid)]}
    for name, doc in (('obs.json', obs), ('params.json', params)):
        with open(os.path.join(folder, name), 'w') as f:
            json.dump(doc, f)
    return _quiet(
        CVS0DParamID, N._model(folder, 'casadi_python', N.HOISTED), 'casadi_python',
        'sp_minimize' if do_ad else 'genetic_algorithm', False, 'decay',
        params_for_id_path=folder + '/params.json', param_id_obs_path=folder + '/obs.json',
        sim_time=None, pre_time=None,
        solver_info=dict(N.SOLVER_INFO['casadi_integrator'], solver='casadi_integrator'),
        dt=.01, do_ad=do_ad, DEBUG=False, param_id_output_dir=folder, resources_dir=folder,
        operation_funcs_external_path=_ops(folder)).param_id


@pytest.mark.integration
@pytest.mark.parametrize('names', [
    ('global/k', 'parameters_global/k', 'global/k'),
    ('global/k', 'parameters_global/k', 'parameters_global/k'),
    ('parameters_global/k', 'global/k', 'global/k')])
def test_a_calibrated_parameter_null_under_another_name_stays_symbolic(tmp_path, names):
    # null keeps the calibrated k; the gradient through the derived series' kwarg needs its
    # symbol, not the number a null under another spelling stood for
    N._skip_unless_available('casadi_integrator')
    ad = _engine(tmp_path / 'ad', names, do_ad=True)
    num = _engine(tmp_path / 'num', names, do_ad=False)
    for point in ([1.3, .7], [.8, 1.4]):
        p = np.array(point)
        _quiet(num.get_cost_obs_and_pred_from_params, p)
        got = {n: float(np.ravel(v)[0]) for n, v in num.temp_results.items()}
        for n, want in _closed(*point).items():
            assert got[n] == pytest.approx(want, rel=2e-5), n
        grad = np.ravel(np.asarray(_quiet(ad.get_gradient, p), float))
        h = 1e-5
        cost = lambda q: float(np.ravel(_quiet(num.get_cost_from_params, q))[0])
        fd = np.array([(cost(p + h * i) - cost(p - h * i)) / (2 * h) for i in np.eye(2)])
        np.testing.assert_allclose(grad, fd, rtol=2e-3, atol=1e-3)


@pytest.mark.integration
@pytest.mark.parametrize('null', [True, False])
@pytest.mark.parametrize('backend', ['myokit', 'casadi', 'solve_ivp'])
def test_a_python_derivations_output_is_the_derived_value(tmp_path, backend, null):
    # tau = k q is derived (q 2, the model file's tau 2): k 1.25 gives 2.5, null or not set;
    # an operation whose kwarg defaults to None returns NaN if it is handed None
    derived = [{'name': 'd', 'operation': 'kwarg_value', 'operands': ['cell/x'],
                'operation_kwargs': {'w': 'cell/tau'}}]
    item = {'data_item_name': 'd_max', 'data_type': 'constant', 'operation': 'max',
            'operands': ['d'], 'unit': 'dimensionless', 'weight': 1.0, 'value': 2.5, 'std': 0.5,
            'experiment_idx': 0, 'subexperiment_idx': 0}
    engine = _quiet(toy_param_id, tmp_path, backend, False, ['drv/k'], derived_series=derived,
                    extra_items=[item], operation_funcs_external_path=_ops(tmp_path),
                    **({'params_to_change': {'cell/tau': [[None]]}} if null else {}))
    _quiet(engine.get_cost_obs_and_pred_from_params, np.array([1.25]))
    assert float(np.ravel(engine.temp_results['d_max'])[0]) == pytest.approx(2.5)



@pytest.mark.integration
@pytest.mark.parametrize('protocol', [{}, {'params_to_change': {'drv/k': [[None]]}}])
def test_do_ad_follows_a_kwarg_derived_from_a_calibrated_parameter(tmp_path, protocol):
    # tau = k q is a python derivation read by a derived series: CasADi's graph (get_cost, with
    # or without do_ad) holds tau as a number, so it is rebuilt at each k, and the cost and its
    # gradient (finite differences for k) are those of the numeric run (#1080)
    derived = [{'name': 'd', 'operation': 'scaled', 'operands': ['cell/x'],
                'operation_kwargs': {'w': 'cell/tau'}}]
    item = {'data_item_name': 'd_mean', 'data_type': 'constant', 'operation': 'mean',
            'operands': ['d'], 'unit': 'dimensionless', 'weight': 1.0, 'value': 5.0, 'std': 0.5,
            'experiment_idx': 0, 'subexperiment_idx': 0}
    ad, num = (_quiet(toy_param_id, tmp_path / sub, 'casadi', False, ['drv/k'], do_ad=sub == 'ad',
                      derived_series=derived, extra_items=[item],
                      operation_funcs_external_path=_ops(tmp_path), **protocol)
               for sub in ('ad', 'num'))

    def cost(engine, get, k):
        return float(np.ravel(_quiet(getattr(engine, get), np.array([k])))[0])

    for k in (1.25, 0.6, 2.0):
        want = cost(num, 'get_cost_from_params', k)
        assert cost(ad, 'get_cost', k) == pytest.approx(want, rel=1e-6)
        assert cost(num, 'get_cost', k) == pytest.approx(want, rel=1e-6)
    h = 1e-5
    fd = (cost(num, 'get_cost_from_params', 1.25 + h)
          - cost(num, 'get_cost_from_params', 1.25 - h)) / (2 * h)
    grad = np.ravel(np.asarray(_quiet(ad.get_gradient, np.array([1.25])), float))
    np.testing.assert_allclose(grad, [fd], rtol=2e-3)
