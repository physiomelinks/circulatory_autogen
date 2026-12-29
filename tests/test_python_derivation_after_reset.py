'''A python derivation's output after the reset that follows every experiment: the costs of the
same equation written as a coupled CellML component (#1028).'''

import shutil

import numpy as np
import pytest

from derivation_toy import BACKENDS, BATCHED, costs, toy_model, toy_param_id

CASES = {
    'one experiment, twice': (((1.0, 1.0),), {}, [(3.0,), (3.0,)]),
    'pre_time': (((1.0, 1.0),), {'pre_times': [1.0]}, [(3.0,), (3.0,)]),
    'two experiments': (((2.0,), (2.0,)), {}, [(3.0,), (4.0,), (1.0,)]),
    'input set by params_to_change': (
        ((2.0,), (2.0,)), {'params_to_change': {'drv/k': [[4.0], [4.0]]}}, [(3.0,), (3.0,)]),
}


@pytest.mark.integration
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('backend', BACKENDS)
def test_every_cost_is_that_of_the_coupled_component(tmp_path, request, backend, case):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    sim_times, protocol, points = CASES[case]
    # an input that params_to_change sets is not calibrated here
    calibrated = ['cell/u'] if 'params_to_change' in protocol else ['drv/k']
    coupled, python = (costs(toy_param_id(tmp_path, backend, kind, calibrated, sim_times,
                                          **protocol), *points) for kind in (True, False))
    assert python == pytest.approx(coupled, rel=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize('backend', ['solve_ivp', 'casadi'])
def test_after_an_offline_warm_up(tmp_path, backend):
    '''The outputs are set again and runs still start from the end of the warm-up.'''
    coupled, python = (costs(toy_param_id(tmp_path, backend, kind, ['cell/u'],
                                          offline_pre_time=1.0,
                                          params_to_change={'drv/k': [[4.0]]}),
                             (1.0,), (1.0,), (2.0,)) for kind in (True, False))
    assert python == pytest.approx(coupled, rel=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize('backend', BACKENDS)
def test_a_warm_up_refuses_an_input_of_a_derivation_that_sets_a_start(
        tmp_path, request, monkeypatch, backend):
    """drv/k is in no start of the model, but the derivation sets cell/x_init from it (#968)."""
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')

    def sets_x_init(*args, **kwargs):
        path = toy_model(*args, **kwargs)
        for file in tmp_path.glob('**/*_python_derivations.json'):
            file.write_text(file.read_text().replace('cell/tau', 'cell/x_init'))
        return path

    monkeypatch.setattr('derivation_toy.toy_model', sets_x_init)
    with pytest.raises(ValueError, match=r"(?s)offline_pre_time can't be used.*drv/k sets "
                                         r"cell/x_init by a python derivation, which starts "
                                         r"cell/x: cell/x\(0\) = cell/x_init"):
        toy_param_id(tmp_path, backend, False, ['drv/k'], offline_pre_time=1.0)
    toy_param_id(tmp_path / 'cold', backend, False, ['drv/k'])


def _skip_unless_built(backend):
    if backend in BATCHED and shutil.which('cmake') is None:
        pytest.skip('cmake not found, which the batched C solvers need')


@pytest.mark.integration
@pytest.mark.parametrize('calibrated', ['drv/k', 'cell/u'])
@pytest.mark.parametrize('backend', ['myokit', *BATCHED])
def test_one_point_costs_the_same_after_each_reset(tmp_path, backend, calibrated):
    """The cell stores tau = 5, the derivation gives k q = 2: each evaluation's reset sets the
    derived value again, so the same point costs the same each time, as the coupled component."""
    _skip_unless_built(backend)
    coupled, python = (costs(toy_param_id(tmp_path, backend, kind, [calibrated], stored_tau=5.0),
                             (1.5,), (1.5,), (1.5,)) for kind in (True, False))
    assert python == pytest.approx(coupled, rel=1e-5)
    assert python == pytest.approx([python[0]] * 3, rel=1e-9)


@pytest.mark.integration
@pytest.mark.parametrize('backend', [*BACKENDS, *BATCHED])
def test_a_reset_helper_has_the_derived_value_not_the_stored_one(tmp_path, request, backend):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    _skip_unless_built(backend)
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = {**BACKENDS, **BATCHED}[backend]
    if backend == 'be_batched':
        solver_info = {'rtol': 1e-6}   # its default 1e-4 is 1e-3 off the exact x(1) here
    path = toy_model(tmp_path, backend, coupled=False)
    (tmp_path / 'f.py').write_text(
        'def f(inputs, units):\n    return {"tau": 5 * inputs["k"] * inputs["q"]}\n')
    helper = get_simulation_helper(path, solver, model_type=model_type, dt=0.01, sim_time=1.0,
                                   solver_info={'solver': solver, **solver_info})

    def x():
        assert helper.run()
        return np.array(helper.get_results([['cell/x']])[0][0], dtype=float)

    first = x()   # tau = 5 k q = 10; the model stores 2
    for _ in range(2):
        helper.reset_and_clear()
        assert x() == pytest.approx(first, rel=1e-7)
    assert first[-1] == pytest.approx(10 - 9 * np.exp(-0.1), rel=1e-3)
