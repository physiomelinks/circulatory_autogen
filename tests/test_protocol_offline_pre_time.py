"""A protocol run applies ``offline_pre_time`` as calibration does (#1048).

The toy model's x obeys dx/dt = 1 - x/tau with tau = 2 and x(0) = 1, so a warm-up of 1 s ends at
2 - exp(-0.5).
"""
import contextlib
import copy
import shutil

import numpy as np
import pytest

from derivation_toy import BACKENDS, BATCHED, SOLVERS, costs, toy_model, toy_param_id
from libcuflynx.errors import CAInputError
from libcuflynx.protocol_runners import ProtocolRunner

pytestmark = [pytest.mark.integration, pytest.mark.solver]

COLD, WARM = 1.0, 2 - np.exp(-0.5)


def protocol(experiments=1, **extra):
    return {'pre_times': [0.0] * experiments, 'sim_times': [[1.0]] * experiments,
            'params_to_change': {}, **extra}


@pytest.fixture(params=[*BACKENDS, pytest.param('libopencor', marks=pytest.mark.need_libopencor)])
def backend(request):
    if request.param in ('casadi', 'aadc'):
        pytest.importorskip(request.param)
    return request.param


@pytest.fixture
def runner(backend, tmp_path):
    return make_runner(backend, tmp_path)


def make_runner(backend, folder):
    solver, model_type, solver_info = SOLVERS[backend]
    return ProtocolRunner(toy_model(folder, backend, coupled=True), solver=solver,
                          inp_data_dict={'dt': 0.01, 'solver_info': {'solver': solver, **solver_info}},
                          model_type=model_type)


def x_of(runner, protocol_info, **kwargs):
    """x over each experiment."""
    _, results, _ = runner.run_protocols(protocol_info=protocol_info,
                                         result_variables=[['cell/x']], **kwargs)
    return [np.ravel(np.asarray(r[0], dtype=float)) for r in results]


def test_every_experiment_starts_from_the_warm_up(runner):
    for x in x_of(runner, protocol(experiments=2, offline_pre_time=1.0)):
        assert x[0] == pytest.approx(WARM, rel=1e-3)


def test_a_repeated_run_starts_from_the_same_state(runner):
    info = protocol(offline_pre_time=1.0)
    first, = x_of(runner, info)
    again, = x_of(runner, info)
    np.testing.assert_allclose(again, first, rtol=1e-9)


def test_a_protocol_without_a_warm_up_after_one_with_it_starts_cold(runner):
    assert x_of(runner, protocol(offline_pre_time=1.0))[0][0] == pytest.approx(WARM, rel=1e-3)
    assert x_of(runner, protocol())[0][0] == pytest.approx(COLD, rel=1e-6)


def test_the_warm_up_uses_the_model_files_values(runner):
    """Calibration's rule (Q-0747): not the run's values, nor those an earlier run left."""
    values = {'id_param_names': [['drv/k']], 'id_param_vals': [5.0]}
    changed = protocol(**{'params_to_change': {'drv/q': [[7.0]], 'cell/x': [[4.0]]}})
    info = protocol(offline_pre_time=1.0)
    assert x_of(runner, info, **values)[0][0] == pytest.approx(WARM, rel=1e-3)
    x_of(runner, changed, id_param_names=[['drv/k'], ['cell/x_init']], id_param_vals=[5.0, 3.0])
    first, = x_of(runner, protocol(offline_pre_time=1.0))
    assert first[0] == pytest.approx(WARM, rel=1e-3)


@pytest.mark.parametrize('backend', ['myokit', 'casadi'], indirect=True)
def test_a_trace_of_an_earlier_protocol_does_not_drive_the_warm_up(runner):
    x_of(runner, protocol(params_to_change={'cell/u': [['drive']]}, protocol_traces={
        'drive': {'t': [0.0, 1.0], 'values': [5.0, 6.0]}}))
    assert x_of(runner, protocol(offline_pre_time=1.0))[0][0] == pytest.approx(WARM, rel=1e-3)


def test_the_warm_up_runs_once_per_protocol(runner, monkeypatch):
    """Also when each run has a new dict of the same protocol, as in CUFLynx."""
    warm_up, times = runner.sim_helper.run_offline_pre_and_set_default_state, []
    monkeypatch.setattr(runner.sim_helper, 'run_offline_pre_and_set_default_state',
                        lambda t: (times.append(t), warm_up(t)))
    for k in (1.0, 2.0, 3.0):
        x, = x_of(runner, protocol(offline_pre_time=1.0), id_param_names=[['drv/k']],
                  id_param_vals=[k])
        assert x[0] == pytest.approx(WARM, rel=1e-3)
    assert times == [1.0]
    x_of(runner, protocol(offline_pre_time=0.5))
    assert times == [1.0, 0.5]


@pytest.mark.parametrize('name', ['cell/nope', 'cell/tau'])
def test_a_name_that_cannot_be_set_does_not_stop_later_warm_ups(runner, name):
    """An unknown name and a computed variable, each with a parameter that was set before it.
    Some solvers accept the computed one (#1035)."""
    for info in (protocol(), protocol(offline_pre_time=1.0)):
        with contextlib.suppress(Exception) if name == 'cell/tau' else pytest.raises(Exception):
            x_of(runner, info, id_param_names=[['drv/k'], [name]], id_param_vals=[5.0, 1.0])
    x_of(runner, protocol())
    assert x_of(runner, protocol(offline_pre_time=1.0))[0][0] == pytest.approx(WARM, rel=1e-3)


def test_a_protocol_without_a_warm_up_after_a_refused_one_starts_cold(runner):
    x_of(runner, protocol(offline_pre_time=0.5))
    with pytest.raises(ValueError, match="offline_pre_time can't be used"):
        x_of(runner, protocol(offline_pre_time=1.0), id_param_names=[['cell/x_init']],
             id_param_vals=[3.0])
    assert x_of(runner, protocol())[0][0] == pytest.approx(COLD, rel=1e-6)


def test_a_failed_warm_up_does_not_make_the_next_run_start_cold(runner, monkeypatch):
    def fail(offline_pre_time):
        runner.sim_helper.clear_offline_default_state()
        raise RuntimeError('the warm-up failed')
    info = protocol(offline_pre_time=1.0)
    x_of(runner, info)
    with monkeypatch.context() as patch:
        patch.setattr(runner.sim_helper, 'run_offline_pre_and_set_default_state', fail)
        with pytest.raises(RuntimeError, match='the warm-up failed'):
            x_of(runner, protocol(offline_pre_time=0.5))
    assert x_of(runner, info)[0][0] == pytest.approx(WARM, rel=1e-3)


def traced(name, *values, **extra):
    return protocol(offline_pre_time=1.0, params_to_change={name: [['trace']]},
                    protocol_traces={'trace': {'t': [0.0, 1.0], 'values': list(values)}}, **extra)


@pytest.mark.parametrize('backend', ['myokit'], indirect=True)
def test_a_refused_protocol_with_another_trace_does_not_make_the_next_run_start_cold(runner):
    """Binding the refused protocol's trace rebuilds the simulation, without the warm-up."""
    info = traced('cell/u', 5.0, 6.0)
    first, = x_of(runner, info)
    with pytest.raises(ValueError, match="offline_pre_time can't be used"):
        x_of(runner, traced('drv/q', 2.0, 4.0), id_param_names=[['cell/x_init']],
             id_param_vals=[3.0])
    np.testing.assert_allclose(x_of(runner, info)[0], first, rtol=1e-6)


@pytest.mark.parametrize('backend', ['myokit'], indirect=True)
def test_a_trace_edited_in_place_is_warmed_up_again(runner):
    """The warm-up holds a traced input at its first value: x then ends at exp(-0.5) for u = 0."""
    info = traced('cell/u', 5.0, 6.0)
    x_of(runner, info)
    info['protocol_traces']['trace']['values'][:] = [0.0, 0.0]
    assert x_of(runner, info)[0][0] == pytest.approx(np.exp(-0.5), rel=1e-3)


def test_the_executor_called_directly_applies_the_warm_up(runner):
    """CUFLynx binds the protocol itself, then calls the runner's executor."""
    info = protocol(offline_pre_time=1.0)
    runner.sim_helper.set_protocol_info(info)
    runner._applied_protocol_info = info
    ok, results, _, _ = runner._executor.run_protocol(info, result_variables=[['cell/x']])
    assert ok
    assert np.ravel(results[(0, 0)][0])[0] == pytest.approx(WARM, rel=1e-3)


@pytest.mark.parametrize('k', [1.0, 3.0])
def test_the_cost_of_a_protocol_run_is_the_calibrations(backend, runner, tmp_path, k):
    engine = toy_param_id(tmp_path / 'calibration', backend, True, ['drv/k'], offline_pre_time=1.0)
    x, = x_of(runner, protocol(offline_pre_time=1.0),
              id_param_names=[['drv/k']], id_param_vals=[k])
    cost = 0.5 * ((np.mean(x) - 3.0) / 0.5) ** 2
    assert cost == pytest.approx(costs(engine, [k])[0], rel=1e-4)


def test_a_parameter_that_sets_an_initial_state_is_refused_as_in_calibration(runner):
    with pytest.raises(ValueError, match="offline_pre_time can't be used"):
        x_of(runner, protocol(offline_pre_time=1.0),
             id_param_names=[['cell/x_init']], id_param_vals=[3.0])


@pytest.mark.skipif(shutil.which('cmake') is None, reason='the batched C solvers need cmake')
@pytest.mark.parametrize('backend', BATCHED, indirect=True)
def test_the_batched_solvers_refuse_a_warm_up_by_name(backend, runner, tmp_path):
    """In a calibration and in a protocol run; the runner then runs without it (#1054)."""
    refused = pytest.raises(CAInputError,
                            match=f'{SOLVERS[backend][0]} does not support offline_pre_time.*its own parameter values')
    with refused:
        toy_param_id(tmp_path / 'calibration', backend, True, ['drv/k'], offline_pre_time=1.0)
    with refused:
        x_of(runner, protocol(offline_pre_time=1.0))
    assert x_of(runner, protocol())[0][0] == pytest.approx(COLD, rel=1e-6)


TRACES = {'protocol_traces': {'trace': {'t': [0.0, 1.0], 'values': [2.0, 4.0]}}}
EARLIER_RUNS = {
    'constant': (protocol(params_to_change={'drv/q': [[7.0]]}), {}),
    'state': (protocol(params_to_change={'cell/x': [[4.0]]}), {}),
    'parameters': (protocol(), {'id_param_names': [['drv/k'], ['cell/x_init']],
                                'id_param_vals': [5.0, 3.0]}),
    'trace': (protocol(params_to_change={'drv/q': [['trace']]}, **TRACES), {}),
    # cell/x cannot be set in a later sub-experiment: the run stops there
    'stopped': ({'pre_times': [0.0], 'sim_times': [[0.5, 0.5]],
                 'params_to_change': {'cell/x': [[4.0, None]]}},
                {'id_param_names': [['cell/x_init']], 'id_param_vals': [3.0]}),
}


@pytest.mark.parametrize('extra', [{}, {'offline_pre_time': 1.0}], ids=['cold', 'warm'])
@pytest.mark.parametrize('earlier', EARLIER_RUNS)
def test_a_run_does_not_keep_what_an_earlier_one_set(runner, backend, earlier, extra):
    """The later run names none of it, so it is the run of a new runner (#1053)."""
    if earlier == 'trace' and backend not in ('myokit', 'casadi'):
        pytest.skip('this solver takes no traces')
    first, = x_of(runner, protocol(**extra))
    info, values = EARLIER_RUNS[earlier]
    with pytest.raises(Exception) if earlier == 'stopped' else contextlib.nullcontext():
        x_of(runner, copy.deepcopy(info), **values)
    np.testing.assert_allclose(x_of(runner, protocol(**extra))[0], first, rtol=1e-6)


TRACE_Q = protocol(params_to_change={'drv/q': [['trace']]}, **TRACES)
X_INIT = {'id_param_names': [['cell/x_init']], 'id_param_vals': [3.0]}


@pytest.mark.parametrize('backend', ['myokit', 'casadi'], indirect=True)
@pytest.mark.parametrize('last', [protocol(offline_pre_time=1.0),
                                  {**TRACE_Q, 'offline_pre_time': 1.0}], ids=['plain', 'traced'])
def test_a_trace_run_with_another_initial_state_does_not_move_the_next_warm_up(runner, last):
    first, = x_of(runner, copy.deepcopy(last))
    x_of(runner, protocol(params_to_change={'cell/u': [['trace']]}, **TRACES), **X_INIT)
    np.testing.assert_allclose(x_of(runner, copy.deepcopy(last))[0], first, rtol=1e-6)


@pytest.mark.parametrize('backend', ['myokit', 'casadi'], indirect=True)
def test_a_refused_trace_of_a_constant_an_earlier_run_set_does_not_keep_it(runner):
    first, = x_of(runner, protocol())
    x_of(runner, protocol(params_to_change={'drv/q': [[1.0]]}))
    with pytest.raises(ValueError, match="offline_pre_time can't be used"):
        x_of(runner, {**copy.deepcopy(TRACE_Q), 'offline_pre_time': 1.0}, **X_INIT)
    np.testing.assert_allclose(x_of(runner, protocol())[0], first, rtol=1e-6)


FIRST_INPUTS = {'trace': (['trace', 3.0], 5.0), 'number': ([4.0, 'trace'], 4.0),
                'null': ([None, 'trace'], 1.0)}


def first_input_protocol(first):
    """drv/k is calibrated; cell/u, 1 in the model, starts at 5, at 4 or at the model's value."""
    values, held = FIRST_INPUTS[first]
    protocol_info = {'offline_pre_time': 1.0, 'params_to_change': {'cell/u': [values, [2.0]]},
                     'protocol_traces': {'trace': {'t': [0.0, 1.0], 'values': [5.0, 6.0]}}}
    return protocol_info, 2 * held + (1 - 2 * held) * np.exp(-0.5)


@pytest.mark.parametrize('backend', ['myokit', 'casadi'], indirect=True)
@pytest.mark.parametrize('first', FIRST_INPUTS)
def test_the_warm_up_holds_a_traced_input_at_its_first_value(backend, runner, first):
    """Null is the model's value. The input is back at the model's value afterwards (#1052)."""
    info, start = first_input_protocol(first)
    info.update(pre_times=[0.0, 0.0], sim_times=[[0.5, 0.5], [1.0]])
    for x in x_of(runner, info):
        assert x[0] == pytest.approx(start, rel=1e-3)
    if backend == 'casadi':
        runner.sim_helper.run_offline_pre_and_set_default_state(1.0)
        assert runner.sim_helper.get_init_param_vals(['cell/u']) == [1.0]


NUMBER_U = protocol(offline_pre_time=1.0, params_to_change={'cell/u': [[5.0]]})
TRACE_U = protocol(offline_pre_time=1.0, params_to_change={'cell/u': [['trace']]},
                   protocol_traces={'trace': {'t': [0.0, 1.0], 'values': [5.0, 6.0]}})


@pytest.mark.parametrize('backend', ['myokit', 'casadi'], indirect=True)
@pytest.mark.parametrize('earlier, later', [(NUMBER_U, TRACE_U), (TRACE_U, NUMBER_U)],
                         ids=['number-then-trace', 'trace-then-number'])
def test_a_number_and_a_trace_with_one_first_value_warm_up_apart(runner, earlier, later):
    """The warm-up holds a traced input at 5, and leaves an input given only a number at the
    model's 1, so a reused runner warms up again between them."""
    held = 5.0 if later is TRACE_U else 1.0
    x_of(runner, copy.deepcopy(earlier))
    assert x_of(runner, copy.deepcopy(later))[0][0] == pytest.approx(
        2 * held + (1 - 2 * held) * np.exp(-0.5), rel=1e-3)


@pytest.mark.parametrize('first', FIRST_INPUTS)
def test_a_calibration_with_a_warm_up_and_a_trace_has_one_cost_on_myokit_and_casadi(
        tmp_path, first):
    pytest.importorskip('casadi')
    info, _ = first_input_protocol(first)
    engine = {b: toy_param_id(tmp_path / b, b, True, ['drv/k'], sim_times=((0.5, 0.5), (1.0,)),
                              do_ad=b == 'casadi', **copy.deepcopy(info))
              for b in ('myokit', 'casadi')}
    points = [1.0], [3.0], [1.0]
    np.testing.assert_allclose(costs(engine['casadi'], *points), costs(engine['myokit'], *points),
                               rtol=1e-5)
    h = 1e-4
    low, high = costs(engine['myokit'], [3.0 - h], [3.0 + h])
    gradient = np.ravel(engine['casadi'].get_gradient(np.array([3.0])))[0]
    assert gradient == pytest.approx((high - low) / (2 * h), rel=1e-2)


def _dx_dk(runner, protocol_info):
    """d cell/x / d drv/k over the run, with forward sensitivities on."""
    x_of(runner, protocol_info)
    return np.ravel(runner.sim_helper.get_sensitivities(['cell/x'], ['drv/k'])['cell/x']['drv/k'])


@pytest.mark.parametrize('backend', ['myokit'], indirect=True)
def test_forward_sensitivities_start_at_zero_after_a_warm_up_and_after_its_protocol(
        backend, tmp_path):
    """The warm state is frozen, so k moves nothing at a warm start; a cold start after it
    starts from the model's values, so neither does it (#1191: both started at the warm-up's
    end d x/d k when forward sensitivities were on during the warm-up)."""
    def fsa_runner(name):
        (tmp_path / name).mkdir()
        r = make_runner(backend, tmp_path / name)
        r.sim_helper.enable_fsa(['cell/x'], ['drv/k'])
        return r
    reused, warm = fsa_runner('a'), protocol(offline_pre_time=1.0)
    (tmp_path / 'c').mkdir()
    after_warm_up = make_runner(backend, tmp_path / 'c')
    x_of(after_warm_up, warm)
    after_warm_up.sim_helper.enable_fsa(['cell/x'], ['drv/k'])
    np.testing.assert_allclose(_dx_dk(reused, warm), _dx_dk(after_warm_up, warm), atol=1e-8)
    cold = _dx_dk(reused, protocol())
    assert cold[0] == 0.0 and abs(cold[-1]) > 1e-3
    np.testing.assert_allclose(cold, _dx_dk(fsa_runner('b'), protocol()), atol=1e-8)


@pytest.mark.parametrize('backend', ['myokit'], indirect=True)
@pytest.mark.parametrize('fsa_first', [True, False])
def test_forward_sensitivities_after_a_warm_up_equal_the_exact_solution(backend, tmp_path, fsa_first):
    """Each evaluation starts from the frozen warm state; a value the protocol sets moves only
    what follows it: k's sensitivity starts at 0, x_init's at 1, as the exact solution
    x = 2k + (WARM - 2k) exp(-t/2k) gives, with sensitivities switched on before or after the
    warm-up (#1191)."""
    exact = {'drv/k': lambda t: 2 * (1 - np.exp(-t / 2) - (2 - WARM) * np.exp(-t / 2) * t / 4),
             'cell/x_init': lambda t: np.exp(-t / 2)}
    for name, sens in (('drv/k', lambda r: r.sim_helper.get_sensitivities(
            ['cell/x'], ['drv/k'])['cell/x']['drv/k']),
                       ('cell/x_init', lambda r: r.sim_helper.get_init_state_sensitivities(
            ['cell/x'], ['cell.x'])['cell/x']['cell.x'])):
        info = protocol(offline_pre_time=1.0, params_to_change={name: [[1.0]]})
        (tmp_path / name.replace('/', '_')).mkdir()
        r = make_runner(backend, tmp_path / name.replace('/', '_'))
        if not fsa_first:
            x_of(r, info)
        r.sim_helper.enable_fsa(['cell/x'], [name])
        x_of(r, info)
        found = np.ravel(sens(r))
        np.testing.assert_allclose(found, exact[name](np.linspace(0.0, 1.0, found.size)),
                                   atol=1e-5)
