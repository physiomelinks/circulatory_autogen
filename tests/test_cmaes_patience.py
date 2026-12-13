"""CMA-ES counts ``max_patience`` in generations, not in single cost evaluations.

On one rank the run used to stop after ``max_patience`` *candidates* without an improvement --
fewer than three generations of nevergrad's 4-candidate population on a 2-parameter problem --
so a windkessel fit with a 600-call budget stopped after 42 evaluations, far from the optimum.
These run the optimiser on analytic costs (no model), on whatever MPI rank count the suite has.
"""
import types

import numpy as np
import pytest

ng = pytest.importorskip("nevergrad", reason="CMA-ES needs nevergrad")

from libcuflynx.param_id.optimisers import CMAESOptimiser

TRUTH = np.array([1e8, 1e-8])
MINS, MAXS = np.array([2e7, 2e-9]), np.array([5e8, 5e-8])


def _run(cost, options):
    """Run CMAESOptimiser from a poor start (3x and 0.3x the truth) and return it."""
    param_id_obj = types.SimpleNamespace(
        param_init=np.array([3e8, 3e-9]),
        get_cost_from_params=lambda x: float(cost(np.asarray(x))))
    info = {"param_names": [["R"], ["C"]], "param_mins": MINS, "param_maxs": MAXS}
    opt = CMAESOptimiser(param_id_obj, info, None, 2, None, dict(options))
    opt.run()
    return opt


def _popsize(ranks):
    """CMA-ES's population for 2 bounded parameters: nevergrad's (4, or ranks + 1 when that is
    larger) rounded up to a multiple of the rank count."""
    return -(-max(4, ranks + 1) // ranks) * ranks


def _log_misfit(x):
    return float(np.sum(np.log(x / TRUTH) ** 2))


@pytest.mark.unit
def test_patience_counts_generations_of_the_population():
    """A cost that never improves after the first evaluation stops after max_patience
    generations, not max_patience candidates. One generation is asked per loop."""
    opt = _run(lambda x: 1.0, {"num_calls_to_function": 600, "max_patience": 10, "seed": 1})
    popsize = _popsize(opt.num_procs)
    if opt.rank == 0:
        # the start value, then max_patience generations that never beat it
        assert opt.num_cost_evals == 1 + 10 * popsize


@pytest.mark.unit
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cmaes_reaches_the_optimum_of_a_badly_scaled_two_parameter_problem(seed):
    """Parameters 16 orders of magnitude apart, as R and C of a windkessel. With patience
    counted per candidate this stopped within ~30 evaluations at a cost of order 0.1-1."""
    opt = _run(_log_misfit, {"num_calls_to_function": 600, "max_patience": 10,
                             "cost_convergence": 1e-6, "seed": seed})
    assert opt.best_cost < 1e-6
    assert np.allclose(opt.best_param_vals, TRUTH, rtol=2e-3)


@pytest.mark.unit
def test_a_cmaes_run_given_sigma0_is_refused(capsys):
    """sigma0 was never applied (nevergrad picks the initial step) and has been removed: a run
    given it stops with a message saying to delete the line, and the schema no longer lists it.
    A run without it prints no initial step either."""
    from libcuflynx.parsers.PrimitiveParsers import param_id_method_options
    with pytest.raises(ValueError, match="'sigma0' has been removed.*Delete the sigma0 line "
                                         "from optimiser_options"):
        _run(_log_misfit, {"num_calls_to_function": 8, "sigma0": 0.1, "seed": 1})
    _run(_log_misfit, {"num_calls_to_function": 8, "seed": 1})
    assert "sigma" not in capsys.readouterr().out.lower()
    assert "sigma0" not in [o["name"] for o in param_id_method_options("CMA-ES")]


@pytest.mark.unit
@pytest.mark.parametrize("where", ["optimiser_options", "debug_optimiser_options"])
def test_user_inputs_naming_sigma0_are_refused(where):
    from libcuflynx.parsers.PrimitiveParsers import refuse_removed_user_inputs
    with pytest.raises(ValueError, match=f"Delete the sigma0 line from {where}"):
        refuse_removed_user_inputs({where: {"num_calls_to_function": 8, "sigma0": 0.1}})
    refuse_removed_user_inputs({where: {"num_calls_to_function": 8}})


@pytest.mark.unit
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_run_started_at_the_optimum_never_ends_worse(seed):
    """CMA samples around its start without evaluating it, so a two-parameter run started at
    the optimum (a warm start, a profile likelihood point) could end with a worse cost. The
    start is evaluated first, as one of the budget, so the run ends exactly there."""
    points = []

    def cost(x):
        points.append(np.array(x, dtype=float))
        return _log_misfit(x)

    param_id_obj = types.SimpleNamespace(param_init=TRUTH.copy(),
                                         get_cost_from_params=lambda x: float(cost(np.asarray(x))))
    info = {"param_names": [["R"], ["C"]], "param_mins": MINS, "param_maxs": MAXS}
    opt = CMAESOptimiser(param_id_obj, info, None, 2, None,
                         {"num_calls_to_function": 9, "seed": seed})
    opt.run()
    if opt.rank == 0:
        np.testing.assert_array_equal(points[0], TRUTH)
        assert opt.best_cost == 0.0
        np.testing.assert_array_equal(opt.best_param_vals, TRUTH)
        assert opt.num_cost_evals <= 9  # within the budget, the start included


@pytest.mark.unit
def test_cmaes_records_its_cost_per_generation_beside_its_parameters(tmp_path):
    """Like the genetic algorithm, CMA-ES writes one row of best_cost_history.csv per
    generation (the best cost so far, then the generation's lowest costs) beside one row of
    best_param_vals_history.csv, so a client can plot its cost while it runs."""
    from libcuflynx.param_id.run_history import read_run_history
    from libcuflynx.utilities.utility_funcs import Normalise_class

    param_id_obj = types.SimpleNamespace(
        param_init=np.array([3e8, 3e-9]),
        get_cost_from_params=lambda x: _log_misfit(np.asarray(x)))
    info = {"param_names": [["R"], ["C"]], "param_mins": MINS, "param_maxs": MAXS}
    opt = CMAESOptimiser(param_id_obj, info, Normalise_class(MINS, MAXS), 2, str(tmp_path),
                         {"num_calls_to_function": 41, "max_patience": 50, "seed": 1})
    opt.run()
    if opt.rank != 0:
        return
    history = read_run_history(str(tmp_path), info)
    costs, params = history["cost_history"], history["param_history_norm"]
    popsize = _popsize(opt.num_procs)
    # the start value is one evaluation, then a generation per popsize evaluations
    assert len(costs) == len(params) == -(-(opt.num_cost_evals - 1) // popsize)
    best = [row[0] for row in costs]
    assert all(later <= earlier for earlier, later in zip(best, best[1:]))  # never rises
    # each generation is popsize candidates, the last one what is left of the budget
    sizes = [popsize] * (len(costs) - 1) + [opt.num_cost_evals - 1 - popsize * (len(costs) - 1)]
    assert [len(row) for row in costs] == [min(10, 1 + size) for size in sizes]
    assert all(row[1:] == sorted(row[1:]) for row in costs)
    assert best[-1] == pytest.approx(float(np.load(tmp_path / "best_cost.npy")), rel=1e-6)
    assert np.allclose(history["param_history"][-1], np.load(tmp_path / "best_param_vals.npy"),
                       rtol=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("num_params", [2, 15])
@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 16])
def test_the_cmaes_population_is_a_multiple_of_the_rank_count(num_params, ranks):
    """nevergrad's elitist CMA for a bounded box asks ranks + 1 candidates a generation, so
    16 ranks evaluated 16 candidates and then 1 while 15 ranks waited (#837). The population is
    rounded up to a multiple of the ranks, keeping nevergrad's variant."""
    from libcuflynx.param_id.optimisers import cma_for_ranks

    def box():
        return ng.p.Array(init=np.full(num_params, 0.5), lower=np.zeros(num_params),
                          upper=np.ones(num_params))

    picked = ng.optimizers.CMA(parametrization=box(), budget=1000, num_workers=ranks).optim
    optimizer, popsize = cma_for_ranks(box(), 1000, ranks)
    assert popsize % ranks == 0
    assert picked._popsize <= popsize < picked._popsize + ranks
    assert optimizer._popsize == popsize
    assert optimizer._config.elitist and optimizer._config.scale == picked._config.scale
    asked = [optimizer.ask() for _ in range(popsize)]
    for candidate in asked:
        optimizer.tell(candidate, float(np.sum(candidate.value ** 2)))
    assert optimizer._es.countiter == 1  # the popsize candidates were exactly one generation


@pytest.mark.unit
def test_a_one_parameter_cmaes_search_asks_one_candidate_per_rank():
    """nevergrad picks a (1+1)-ES, which has no population, for one parameter."""
    from libcuflynx.param_id.optimisers import cma_for_ranks

    optimizer, popsize = cma_for_ranks(ng.p.Array(init=[0.5], lower=[0.0], upper=[1.0]), 100, 4)
    assert popsize == 4 and not hasattr(optimizer.optim, "_popsize")
