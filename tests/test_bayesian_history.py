"""Bayesian optimisation records its cost as it runs, as the genetic algorithm and CMA-ES do: one
row of best_cost_history.csv per generation beside one row of best_param_vals_history.csv, so a
client (CUFLynx's Progress tab) can plot it. scikit-optimize is not a dependency, so a fake
``Optimizer`` proposes the points."""
import types

import numpy as np
import pytest

from libcuflynx.param_id import optimisers
from libcuflynx.param_id.run_history import read_run_history
from libcuflynx.utilities.utility_funcs import Normalise_class

pytestmark = pytest.mark.unit

MINS, MAXS = np.array([0.0, 0.0]), np.array([10.0, 10.0])
TRUTH = np.array([3.0, 7.0])


class _FakeOptimizer:
    """skopt's ask/tell, proposing points from a fixed random sequence."""

    def __init__(self, dimensions, **kwargs):
        self.rng = np.random.default_rng(0)
        self.lower = np.array([d[0] for d in dimensions])
        self.upper = np.array([d[1] for d in dimensions])

    def _point(self):
        return list(self.lower + self.rng.random(len(self.lower)) * (self.upper - self.lower))

    def ask(self, n_points=None):
        return self._point() if n_points is None else [self._point() for _ in range(n_points)]

    def tell(self, points, costs):
        pass


def test_bayesian_records_its_cost_per_generation_beside_its_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr(optimisers, "Optimizer", _FakeOptimizer)
    monkeypatch.setattr(optimisers, "SKOPT_AVAILABLE", True)
    param_id_obj = types.SimpleNamespace(
        get_cost_from_params=lambda x: float(np.sum((np.asarray(x) - TRUTH) ** 2)))
    info = {"param_names": [["a"], ["b"]], "param_mins": MINS, "param_maxs": MAXS}
    opt = optimisers.BayesianOptimiser(param_id_obj, info, Normalise_class(MINS, MAXS), 2,
                                       str(tmp_path), {"num_calls_to_function": 12})
    opt.run()
    if opt.rank != 0:
        return
    history = read_run_history(str(tmp_path), info)
    costs, params = history["cost_history"], history["param_history_norm"]
    generations = -(-12 // opt.num_procs)
    assert len(costs) == len(params) == generations
    best = [row[0] for row in costs]
    assert all(later <= earlier for earlier, later in zip(best, best[1:]))  # never rises
    assert best[-1] == pytest.approx(float(np.load(tmp_path / "best_cost.npy")), rel=1e-6)
    assert np.allclose(history["param_history"][-1], np.load(tmp_path / "best_param_vals.npy"),
                       rtol=1e-4)
