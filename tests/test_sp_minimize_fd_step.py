"""sp_minimize's finite-difference step, and what it says about how it stopped (#960)."""
import types

import numpy as np
import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.param_id import optimisers

pytestmark = pytest.mark.unit


class _Uneven:
    """One parameter in [0, 1], the minimum near 0.7, with a ripple of 1e-3 on the cost."""
    param_init = np.array([0.2])

    def get_cost(self, p):
        x = float(np.ravel(p)[0])
        return (x - 0.7) ** 2 + 1e-3 * (1 + np.sin(3e3 * x))

    def set_best_param_vals(self, p):
        pass


_INFO = {'param_names': [['m/x']], 'param_mins': np.array([0.0]), 'param_maxs': np.array([1.0])}
_NORM = types.SimpleNamespace(normalise=lambda p: np.asarray(p, dtype=float),
                              unnormalise=lambda q: np.asarray(q, dtype=float))


def _optimiser(cls=optimisers.SciPyMinimizeOptimiser, **options):
    return cls(_Uneven(), _INFO, _NORM, 1, None, {'cost_convergence': 1e-9, **options},
               do_ad=False)


def test_a_larger_fd_step_finds_the_minimum_of_an_uneven_cost(capsys):
    default = _optimiser()
    default.run()
    assert default.best_param_vals[0] == pytest.approx(1.0)   # the ripple's slope, to the bound
    assert 'm/x is at its maximum, 1' in capsys.readouterr().out
    larger = _optimiser(fd_step=1e-2)
    larger.run()
    assert larger.best_param_vals[0] == pytest.approx(0.7, abs=0.03)
    out = capsys.readouterr().out
    assert 'sp_minimize stopped after' in out and 'CONVERGENCE' in out and 'at its' not in out


def test_reaching_cost_convergence_is_said_and_does_not_warn(capsys, recwarn):
    _optimiser(cost_convergence=0.5, fd_step=1e-2).run()
    assert 'the cost reached cost_convergence (0.5)' in capsys.readouterr().out
    assert not [w for w in recwarn if 'did not converge' in str(w.message)]


def test_a_fit_that_gave_up_warns(monkeypatch):
    minimize = optimisers.minimize
    monkeypatch.setattr(optimisers, 'minimize',
                        lambda *a, **k: minimize(*a, **k, options={'maxiter': 1}))
    with pytest.warns(UserWarning, match='did not converge: .*a larger and a smaller fd_step'):
        _optimiser(fd_step=1e-2).run()


def _with_cost(cost):
    fit = _optimiser(fd_step=1e-4)
    fit.param_id_obj.get_cost = lambda p: cost(float(np.ravel(p)[0]))
    return fit


# the edge of the finite costs: met by the first step (0.25), or by the difference beside the start
@pytest.mark.parametrize('edge', [0.25, 0.20005])
def test_a_fit_held_at_its_start_by_an_infinite_cost_warns(edge):
    fit = _with_cost(lambda x: (x - 0.3) ** 2 if x < edge else np.inf)
    with pytest.warns(UserWarning, match='still at its start.*not finite'):
        fit.run()
    assert fit.best_param_vals[0] == pytest.approx(0.2)


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_a_cost_that_is_not_finite_is_named_without_step_advice(value):
    with pytest.warns(UserWarning, match='the cost is not finite') as record:
        _with_cost(lambda x: value).run()
    assert not [w for w in record if 'fd_step' in str(w.message)]


def test_a_fit_that_moved_before_an_infinite_cost_is_not_said_to_be_at_its_start(recwarn):
    asked = []
    fit = _with_cost(lambda x: asked.append(x) or (1 - 0.48 * x if x < 0.9 else np.inf))
    fit.run()
    assert max(asked) > 0.9 and fit.best_param_vals[0] > 0.5
    assert not [w for w in recwarn if 'still at its start' in str(w.message)]


@pytest.mark.parametrize('cls', [optimisers.SciPyMinimizeOptimiser,
                                 optimisers.MultiStartSciPyMinimizeOptimiser])
@pytest.mark.parametrize('step', [0, -1e-3, 0.6, 'small', None])
def test_a_step_outside_the_range_is_refused(cls, step):
    with pytest.raises(CAInputError, match='fd_step'):
        _optimiser(cls, fd_step=step)
