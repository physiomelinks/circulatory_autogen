'''
Optimiser classes for parameter identification.

This module provides a base class for optimisers and implementations for
genetic algorithm, bayesian optimisation, and scipy minimizers.
'''

import numpy as np
# Not `from mpi4py import MPI`: that import initialises MPI and registers an
# atexit MPI_Finalize, and with no launcher present that finalise is what aborts
# on macOS when a NIC goes away (#396). get_MPI hands back the real
# mpi4py.MPI under mpiexec -- a multi-rank run is unchanged -- and a one-rank
# stub otherwise, so a serial run never opens MPI at all.
from libcuflynx.errors import CAInputError
from libcuflynx.utilities.mpi_utils import get_MPI as _get_MPI

MPI = _get_MPI()
import math
import os
from libcuflynx.utilities import atomic_files
import csv
import time
import warnings
import traceback
from datetime import date
from abc import ABC, abstractmethod
from scipy.optimize import minimize
from scipy.stats import qmc


def save_npy_atomic(path, values):
    """``np.save(path, values)``, but a reader (or a run killed mid-save) only ever sees the
    old file or the new one, never a half-written one: the run rewrites its best so far on
    every improvement, and a stopped run's best is read back from that file. Writes a temp
    file in the same folder and renames it over ``path`` with ``atomic_files.replace`` (``.npy``
    added as ``np.save`` does)."""
    if not str(path).endswith('.npy'):
        path = f'{path}.npy'
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, values)
    atomic_files.replace(tmp, path)


try:
    from skopt import Optimizer
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False
    Optimizer = None

try:
    import nevergrad as ng
    NEVERGRAD_AVAILABLE = True
except ImportError:
    NEVERGRAD_AVAILABLE = False

# nevergrad's bounded CMA variant is elitist: pycma injects the best solution so far into each
# generation and matches it, by exact float bytes, against the solutions told back. nevergrad
# tells back the candidate's value re-standardised (and bounced into the bounds), which differs
# in the last bits, so pycma warns that the injected solution was never told. The warning is
# inside nevergrad's ask/tell and not actionable here, so CMAESOptimiser silences it.
try:
    from cma.evolution_strategy import InjectionWarning as _CMA_INJECTION_WARNING
except ImportError:
    class _CMA_INJECTION_WARNING(UserWarning):
        """Stands in when pycma is absent; never raised."""

# Model types for which ParamID.get_gradient() has an AD backend: a symbolic jacobian
# for casadi models, a tape reverse pass for aadc ones. Everything else falls back to finite
# differences. Keep in sync with ParamID.get_gradient.
AD_GRADIENT_MODEL_TYPES = ('casadi_python', 'aadc_python')


def analytic_gradient_available(param_id_obj, model_type=None):
    """Whether ``param_id_obj.get_gradient()`` has an analytic arm (it raises otherwise): AD for
    casadi and aadc models, Myokit CVODES forward sensitivities for cellml models that advertise
    ``fsa_gradient_available``."""
    model_type = model_type or getattr(param_id_obj, 'model_type', None)
    fsa_available = getattr(param_id_obj, 'fsa_gradient_available', None)
    return model_type in AD_GRADIENT_MODEL_TYPES or (callable(fsa_available) and fsa_available())


def require_analytic_gradient(param_id_obj, method, model_type=None):
    """Raise CAInputError when ``do_ad`` asks ``method`` for an exact gradient that this model
    has none of; ``do_ad: false`` is the way to run on finite differences."""
    if analytic_gradient_available(param_id_obj, model_type):
        return
    model_type = model_type or getattr(param_id_obj, 'model_type', None)
    solver_info = getattr(param_id_obj, 'solver_info', None)
    solver = solver_info.get('solver') if isinstance(solver_info, dict) else None
    raise CAInputError(
        f'{method}: do_ad asks for an exact gradient (AD or forward sensitivities), but '
        f'model_type {model_type!r} with solver {solver!r} has none. One comes from '
        f'model_type casadi_python or aadc_python (AD), or cellml with solver CVODE_myokit '
        f'(forward sensitivities). Set do_ad: false to run on finite differences.')


def fd_gradient_in_box(q_norm, cost_fun, epsilon, upper=1.0):
    """dJ/dq by forward differences, as scipy's ``approx_fprime``, but inside the box: where a
    forward step would pass ``upper`` (the normalised parameter's maximum, 1), the step is taken
    backward instead. A gradient evaluated at a bound then never asks for a cost outside the
    parameter ranges, which an emulator refuses (it is only valid in its training box) and a
    model may not be fit to run."""
    q_norm = np.asarray(q_norm, dtype=float)
    base = cost_fun(q_norm)
    grad = np.empty_like(q_norm)
    for i in range(q_norm.size):
        step = epsilon if q_norm[i] + epsilon <= upper else -epsilon
        stepped = q_norm.copy()
        stepped[i] += step
        grad[i] = (cost_fun(stepped) - base) / step
    return grad


def fd_step_option(optimiser_options):
    """The ``fd_step`` optimiser option (default 1e-4): the finite-difference step, as a
    fraction of each parameter's range."""
    value = optimiser_options.get('fd_step', 1e-4)
    try:
        step = float(value)
    except (TypeError, ValueError):
        step = np.nan
    if not 0.0 < step <= 0.5:
        raise CAInputError(f"optimiser_options fd_step is a fraction of each parameter's range, "
                           f"above 0 and at most 0.5, not {value!r}.")
    return step


class Optimiser(ABC):
    """
    Base class for all optimisers used in parameter identification.
    
    All optimisers must implement the run() method which performs the optimization
    and sets self.best_param_vals and self.best_cost.
    """
    
    def __init__(self, param_id_obj, param_id_info, param_norm_obj, 
                 num_params, output_dir, optimiser_options=None, DEBUG=False):
        """
        Initialize the optimiser.
        
        Args:
            param_id_obj: The ParamID object that provides get_cost_from_params
            param_id_info: Dictionary with param_names, param_mins, param_maxs
            param_norm_obj: Normalise_class object for parameter normalization
            num_params: Number of parameters to optimize
            output_dir: Directory to save optimization results. None (on every rank) writes
                no files, as for profile-likelihood points.
            optimiser_options: Dictionary with optimizer-specific options (preferred)
            DEBUG: Debug flag for reduced population sizes in GA
        """
        self.param_id_obj = param_id_obj
        self.param_id_info = param_id_info
        self.param_norm_obj = param_norm_obj
        self.num_params = num_params
        self.output_dir = output_dir
        self.DEBUG = DEBUG
        
        self.optimiser_options = optimiser_options or {}
        
        # These will be set by the run() method
        self.best_param_vals = None
        self.best_cost = np.inf
        
        # MPI setup
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.num_procs = self.comm.Get_size()
        
        # Set default options if not provided
        if 'cost_convergence' not in self.optimiser_options:
            self.optimiser_options['cost_convergence'] = 0.0001
        if 'max_patience' not in self.optimiser_options:
            self.optimiser_options['max_patience'] = 10

        #: Cost evaluations the run performed, across all ranks. Left None by an optimiser that
        #: does not track one; see _save_best_params.
        self.num_cost_evals = None

    def _batches_costs(self):
        """Whether a whole population is evaluated in one call to the cost object.

        True when the cost object predicts with an emulator (``can_batch_costs``): one
        prediction of the whole population costs about what one point does, and less than
        spreading the population over the ranks, so rank 0 evaluates it all.
        """
        can_batch = getattr(self.param_id_obj, 'can_batch_costs', None)
        return bool(can_batch and can_batch())

    def _seed_rng(self):
        """Seed numpy's global RNG when the run asked for a seed, and say so.

        Opt-in: with no ``seed`` the draws stay exactly as random as they were, so no existing
        run changes.

        What this does and does not buy, measured rather than assumed (#344). It makes two runs
        of the same configuration *at the same rank count* draw the same candidates, so a
        comparison is repeatable at all. It does **not** make a run rank-independent: CMA-ES asks
        a whole generation per loop, and that population is a multiple of the rank count
        (``cma_for_ranks``), so the trajectory and the number of evaluations before the run
        stops change with the rank count once it reaches the population size. Making a
        scaling sweep equal-work needs the population decoupled from the rank count, which is
        why the run records what it actually did rather than claiming the counts must match.
        """
        seed = self.optimiser_options.get('seed')
        if seed is None:
            return None
        np.random.seed(int(seed))
        if self.rank == 0:
            print(f'  Seeded with {int(seed)}: the candidate sequence is reproducible')
        return int(seed)
    
    @abstractmethod
    def run(self):
        """
        Run the optimization algorithm.
        
        This method should:
        1. Perform the optimization
        2. Set self.best_param_vals to the best parameter values found
        3. Set self.best_cost to the best cost found
        4. Save results to output_dir
        """
        pass
    
    def _save_best_params(self):
        """Helper method to save best parameters and cost."""
        if self.rank == 0 and self.output_dir is not None:
            save_npy_atomic(os.path.join(self.output_dir, 'best_cost'), self.best_cost)
            save_npy_atomic(os.path.join(self.output_dir, 'best_param_vals'), self.best_param_vals)
            # How much work this run actually did, for a scaling sweep to be checked against
            # (#344). Rank 0 only, and no collective: this is called from inside `if rank == 0`
            # blocks, so an allreduce here would hang every other rank.
            if self.num_cost_evals is not None:
                save_npy_atomic(os.path.join(self.output_dir, 'num_cost_evals'),
                                np.array(int(self.num_cost_evals)))

    def _save_generation_history(self, best_cost, best_params, costs):
        """Append one generation to the run history, as the genetic algorithm does: to
        ``best_cost_history.csv`` the best cost so far, then this generation's lowest costs
        (ten in all), and to ``best_param_vals_history.csv`` the best parameters so far,
        normalised. CMA-ES and Bayesian optimisation call it once per generation. Rank 0 only."""
        row = np.concatenate(([best_cost], np.sort(np.asarray(costs, dtype=float))[:9]))
        with open(os.path.join(self.output_dir, 'best_cost_history.csv'), 'a') as file:
            np.savetxt(file, row.reshape(1, -1), fmt='%1.9f', delimiter=', ')
        param_vals_norm = self.param_norm_obj.normalise(np.asarray(best_params).reshape(-1, 1))
        with open(os.path.join(self.output_dir, 'best_param_vals_history.csv'), 'a') as file:
            np.savetxt(file, param_vals_norm.reshape(1, -1), fmt='%.5e', delimiter=', ')


class GeneticAlgorithmOptimiser(Optimiser):
    """
    Genetic algorithm optimiser for parameter identification.
    
    This is a refactored version of the original genetic algorithm implementation
    in ParamID, maintaining the same functionality.
    """

    #: The population settings. Neither the *normal* defaults nor the DEBUG quick-run sizes are
    #: duplicated here -- both are read from the schema (PARAM_ID_METHODS['genetic_algorithm']),
    #: which is the single source of truth so a front-end can pre-fill the same values CA actually
    #: uses. The normal value is each option's ``default``; the DEBUG value is its ``debug_default``
    #: (see ``_debug_population()``).
    _POPULATION_KEYS = ('num_elite', 'num_survivors', 'num_mutations_per_survivor',
                        'num_cross_breed')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.objective_function = self.optimiser_options.get('objective_function', 'cost')
        if self.objective_function not in ('cost', 'likelihood'):
            raise ValueError(
                f"Invalid objective_function: {self.objective_function!r}. "
                f"Must be 'cost' or 'likelihood'.")

    def _objective(self, param_vals):
        """The scalar this GA minimises, for the selected ``objective_function``.

        ``'likelihood'`` is **negated**: get_lnlikelihood_lnprior_from_params returns a log
        posterior, where higher is better, and every optimiser here minimises. Handing it over
        unnegated (as #367 did) would have made the GA search for the *least* probable
        parameters -- and worse, an out-of-prior point returns -inf, which minimisation would
        score as the best point there is. Negated, that same -inf becomes +inf, which is exactly
        the "reject and resample" signal the population loop below already handles.
        """
        if self.objective_function == 'likelihood':
            return -self.param_id_obj.get_lnlikelihood_lnprior_from_params(param_vals)
        return self.param_id_obj.get_cost_from_params(param_vals)

    def _objective_batch(self, thetas):
        """:meth:`_objective` for each row of ``thetas``, predicted in one emulator call."""
        if self.objective_function == 'likelihood':
            return -self.param_id_obj.get_lnlikelihood_lnprior_from_ensemble(thetas)
        return self.param_id_obj.get_costs_from_ensemble(thetas)

    def _evaluate_batch(self, param_vals, cost, evaluated):
        """Cost the columns of ``param_vals`` not yet ``evaluated``, in one batch.

        As in the one-at-a-time loop, a column costing inf is replaced by a random point,
        which keeps cost inf and is evaluated in the next generation.
        """
        todo = np.flatnonzero(~evaluated)
        if todo.size == 0:
            return
        cost[todo] = self._objective_batch(param_vals[:, todo].T)
        for II in todo:
            if cost[II] == np.inf:
                print('... choosing a new random point')
                param_vals[:, II:II + 1] = self.param_norm_obj.unnormalise(
                    np.random.rand(self.num_params, 1))
            else:
                evaluated[II] = True

    def _loss_has_stalled(self, cost, last_loss):
        """Whether this generation counts towards ``max_patience``.

        The absolute ``cost_convergence`` test alone is scale dependent: a likelihood objective
        whose values sit in the hundreds never moves by less than 1e-4, so the run only ever
        stops on the generation budget. Opting in to ``use_relative_cost_tolerance`` also stops when
        the *fractional* change falls below ``relative_cost_tolerance``. Either criterion counts, so
        turning it on can only make a run stop sooner, never later.
        """
        diff = abs(cost - last_loss)
        if diff < self.optimiser_options["cost_convergence"]:
            return True
        if self.optimiser_options.get('use_relative_cost_tolerance', False):
            relative_change = diff / max(abs(last_loss), 1e-10)
            return relative_change < self.optimiser_options.get('relative_cost_tolerance', 1e-3)
        return False

    @staticmethod
    def _survival_probabilities(costs):
        """Selection weights for the non-elite population, as a normalised probability vector.

        The inverse-cost rule ``cost**-1`` is kept wherever it is valid, which is every ordinary
        calibration: it assumes a strictly positive cost, and that is what a weighted cost
        function returns. Keeping it means this change is invisible to existing runs -- see
        below for why that matters more than it looks.

        It breaks for ``objective_function='likelihood'``, where the objective is a negative log
        posterior. That goes negative wherever the posterior density exceeds 1, and a negative
        weight is not a probability: np.random.choice raises, or -- with mixed signs summing
        near zero -- silently returns nonsense. Even where it stays positive it barely
        discriminates, because the values are large and close together (1/800 vs 1/830 is almost
        uniform selection, i.e. a GA that has stopped selecting at all).

        So that case falls back to Boltzmann selection, on costs shifted to start at zero and
        scaled by their own spread. Both are necessary: the shift because ``exp(-cost)``
        underflows to zero for every member once the objective passes about 745 (softmax is
        shift invariant, so this changes no probability), and the scaling because an unscaled
        ``exp(-cost)`` makes selection pressure depend on the objective's absolute magnitude.
        #367 used the unscaled, unshifted form for *every* run, which on a measured 3compartment
        GA population (costs 5.3 to 17.3) collapses the effective number of distinct survivors
        from 5.4 of 6 to 1.3 of 6 -- near-deterministic selection, which is the diversity a GA
        exists to keep.
        """
        costs = np.asarray(costs, dtype=float)

        if np.all(np.isfinite(costs)) and np.all(costs > 0):
            inverse = costs ** -1
            total = np.sum(inverse)
            if np.isfinite(total) and total > 0:
                return inverse / total

        finite = costs[np.isfinite(costs)]
        if finite.size == 0:
            return np.full(costs.shape, 1.0 / costs.size)
        # Non-finite members must not win, and must not poison the normalisation.
        costs = np.where(np.isfinite(costs), costs, np.max(finite))
        spread = np.max(costs) - np.min(costs)
        scale = spread if spread > 0 else 1.0
        weights = np.exp(-(costs - np.min(costs)) / scale)
        total = np.sum(weights)
        if not np.isfinite(total) or total <= 0:
            return np.full(costs.shape, 1.0 / costs.size)
        return weights / total

    @classmethod
    def _debug_population(cls):
        """The quick-run population DEBUG substitutes, read from each option's ``debug_default``
        in the schema (``PARAM_ID_METHODS['genetic_algorithm']``) rather than duplicated here, so
        the schema and the code cannot drift (#313)."""
        # Imported lazily to keep optimisers.py importable without the parser package loaded.
        from libcuflynx.parsers.PrimitiveParsers import param_id_method_options
        by_name = {opt['name']: opt for opt in param_id_method_options('genetic_algorithm')}
        return {key: by_name[key]['debug_default'] for key in cls._POPULATION_KEYS}

    def _population_sizes(self):
        """Resolve the GA population sizing from ``optimiser_options``.

        Each of ``num_elite`` / ``num_survivors`` / ``num_mutations_per_survivor`` /
        ``num_cross_breed`` is user-configurable. An omitted (or ``None``) value falls back to the
        schema default advertised in ``PARAM_ID_METHODS['genetic_algorithm']`` -- so the value a
        tool (CUFLynx) shows is exactly the one used -- except under DEBUG, which substitutes the
        smaller quick-run sizes advertised there as ``debug_default``. The population per generation
        is ``num_survivors + num_survivors*num_mutations_per_survivor + num_cross_breed``.
        """
        # Imported lazily to keep optimisers.py importable without the parser package loaded.
        from libcuflynx.parsers.PrimitiveParsers import param_id_method_options
        schema_defaults = {opt['name']: opt['default']
                           for opt in param_id_method_options('genetic_algorithm')}
        debug_population = self._debug_population() if self.DEBUG else None
        sizes = {}
        for key in self._POPULATION_KEYS:
            val = self.optimiser_options.get(key)
            if val is None:
                val = debug_population[key] if self.DEBUG else schema_defaults[key]
            sizes[key] = int(val)
        return sizes

    def run(self):
        """Run the genetic algorithm optimization."""
        comm = self.comm
        rank = self.rank
        num_procs = self.num_procs

        self._seed_rng()

        sizes = self._population_sizes()
        num_elite = sizes['num_elite']
        num_survivors = sizes['num_survivors']
        num_mutations_per_survivor = sizes['num_mutations_per_survivor']
        num_cross_breed = sizes['num_cross_breed']

        num_pop = num_survivors + num_survivors*num_mutations_per_survivor + num_cross_breed
        
        if self.optimiser_options.get('num_calls_to_function') is None:
            raise CAInputError(
                'the genetic algorithm (param_id_method: genetic_algorithm, the method when '
                'none is set) needs optimiser_options.num_calls_to_function, the number of '
                'cost-function evaluations it may use.')
        if self.optimiser_options['num_calls_to_function'] < num_pop:
            raise CAInputError(
                f'optimiser_options num_calls_to_function='
                f'{self.optimiser_options["num_calls_to_function"]} is less than the genetic '
                f'algorithm population (num_pop={num_pop}): no generation can run. Set '
                f'num_calls_to_function to at least {num_pop}, or use another param_id_method '
                f'(CMA-ES runs on any budget).')
        if num_procs > num_pop:
            raise CAInputError(
                f'{num_procs} MPI ranks is more than the genetic algorithm population '
                f'(num_pop={num_pop}): run on at most {num_pop} ranks, or raise the population '
                f'sizes in optimiser_options.')
        
        self.max_generations = math.floor(self.optimiser_options['num_calls_to_function']/num_pop)
        
        batch = self._batches_costs()
        if rank == 0:
            print(f'Running genetic algorithm with a population size of {num_pop},\n'
                  f'and a maximum number of generations of {self.max_generations}')
            if batch:
                print('Each generation is evaluated in one emulator call on rank 0')
        
        simulated_bools = [False]*num_pop
        gen_count = 0
        
        if rank == 0:
            param_vals_norm = np.random.rand(self.num_params, num_pop)
            param_vals = self.param_norm_obj.unnormalise(param_vals_norm)
        else:
            param_vals = None
        
        finished_ga = np.empty(1, dtype=bool)
        finished_ga[0] = False
        cost = np.zeros(num_pop)
        cost[0] = np.inf
        
        last_loss = None
        loss_repeat_counter = 0
        
        while cost[0] > self.optimiser_options["cost_convergence"] and gen_count < self.max_generations and loss_repeat_counter < self.optimiser_options["max_patience"]:
            mutation_weight = 0.1
            gen_count += 1
            
            if rank == 0:
                print('generation num: {}'.format(gen_count))
                # check param_vals are within bounds
                for II in range(self.num_params):
                    for JJ in range(num_pop):
                        if param_vals[II, JJ] < self.param_id_info["param_mins"][II]:
                            param_vals[II, JJ] = self.param_id_info["param_mins"][II]
                        elif param_vals[II, JJ] > self.param_id_info["param_maxs"][II]:
                            param_vals[II, JJ] = self.param_id_info["param_maxs"][II]
                
                send_buf = param_vals.T.copy()
                send_buf_cost = cost
                send_buf_bools = np.array(simulated_bools)
                
                pop_per_proc = np.zeros(num_procs, dtype=int)
                if batch:
                    pop_per_proc[0] = num_pop
                else:
                    ave, res = divmod(param_vals.shape[1], num_procs)
                    for II in range(num_procs):
                        if II < res:
                            pop_per_proc[II] = ave + 1
                        else:
                            pop_per_proc[II] = ave
            else:
                pop_per_proc = np.empty(num_procs, dtype=int)
                send_buf = None
                send_buf_bools = None
                send_buf_cost = None
            
            comm.Bcast(pop_per_proc, root=0)
            recv_buf = np.zeros((pop_per_proc[rank], self.num_params))
            recv_buf_bools = np.empty(pop_per_proc[rank], dtype=bool)
            recv_buf_cost = np.zeros(pop_per_proc[rank])
            
            comm.Scatterv([send_buf, pop_per_proc*self.num_params, None, MPI.DOUBLE],
                          recv_buf, root=0)
            param_vals_proc = recv_buf.T.copy()
            comm.Scatterv([send_buf_bools, pop_per_proc, None, MPI.BOOL],
                          recv_buf_bools, root=0)
            bools_proc = recv_buf_bools
            comm.Scatterv([send_buf_cost, pop_per_proc, None, MPI.DOUBLE],
                          recv_buf_cost, root=0)
            cost_proc = recv_buf_cost
            
            if rank == 0 and gen_count == 1:
                print('population per processor is')
                print(pop_per_proc)
            
            if batch:
                self._evaluate_batch(param_vals_proc, cost_proc, bools_proc)
            # Each processor runs until all param_val_proc sets have been simulated successfully
            for II in range(0 if batch else pop_per_proc[rank]):
                success = False
                while not success:
                    if bools_proc[II]:
                        success = True
                        break
                    
                    cost_proc[II] = self._objective(param_vals_proc[:, II])
                    
                    if cost_proc[II] == np.inf:
                        print('... choosing a new random point')
                        param_vals_proc[:, II:II + 1] = self.param_norm_obj.unnormalise(np.random.rand(self.num_params, 1))
                        cost_proc[II] = np.inf
                        success = False
                        break
                    else:
                        bools_proc[II] = True
                    
                    simulated_bools[II] = True
                    success = True
                    if num_procs == 1:
                        if II%5 == 0 and II > num_survivors:
                            print(' this generation is {:.0f}% done'.format(100.0*(II + 1)/pop_per_proc[0]))
                    else:
                        if rank == num_procs - 1:
                            print(' this generation is {:.0f}% done'.format(100.0*(II + 1)/pop_per_proc[0]))
            
            recv_buf = np.zeros((num_pop, self.num_params))
            recv_buf_cost = np.zeros(num_pop)
            send_buf = param_vals_proc.T.copy()
            send_buf_cost = cost_proc
            
            comm.Gatherv(send_buf, [recv_buf, pop_per_proc*self.num_params,
                                     None, MPI.DOUBLE], root=0)
            comm.Gatherv(send_buf_cost, [recv_buf_cost, pop_per_proc,
                                         None, MPI.DOUBLE], root=0)
            
            if rank == 0:
                param_vals = recv_buf.T.copy()
                cost = recv_buf_cost
                
                # order the vertices in order of cost
                order_indices = np.argsort(cost)
                cost = cost[order_indices]
                param_vals = param_vals[:, order_indices]
                print('Cost of first 10 of population : {}'.format(cost[:10]))
                param_vals_norm = self.param_norm_obj.normalise(param_vals)
                print('worst survivor params normed : {}'.format(param_vals_norm[:, num_survivors - 1]))
                print('best params normed : {}'.format(param_vals_norm[:, 0]))
                
                if self.output_dir is not None:
                    save_npy_atomic(os.path.join(self.output_dir, 'best_cost'), cost[0])
                    save_npy_atomic(os.path.join(self.output_dir, 'best_param_vals'), param_vals[:, 0])

                    with open(os.path.join(self.output_dir, 'best_cost_history.csv'), 'a') as file:
                        np.savetxt(file, cost[:10].reshape(1,-1), fmt='%1.9f', delimiter=', ')

                    with open(os.path.join(self.output_dir, 'best_param_vals_history.csv'), 'a') as file:
                        np.savetxt(file, param_vals_norm[:, 0].reshape(1,-1), fmt='%.5e', delimiter=', ')
                
                #count the repeat number
                if last_loss is not None:
                    if self._loss_has_stalled(cost[0], last_loss):
                        loss_repeat_counter += 1
                    else:
                        loss_repeat_counter = 0
                        last_loss = cost[0]
                else:
                    last_loss = cost[0]
                
                # if cost is small enough then exit
                if cost[0] < self.optimiser_options["cost_convergence"]:
                    print(f'Cost is less than cost_convergence={self.optimiser_options["cost_convergence"]}', 
                            'Exiting calibration with calibration converged to below cost tolerance')
                    finished_ga[0] = True
                elif loss_repeat_counter >= self.optimiser_options["max_patience"]:
                    print(f'loss has been unchanged for max_patience={self.optimiser_options["max_patience"]} generations.',
                            'Exiting calibration with converged optimisation.')
                    finished_ga[0] = True
                else:
                    # At this stage all of the population has been simulated
                    simulated_bools = [True]*num_pop
                    # keep the num_survivors best param_vals, replace these with mutations
                    param_idx = num_elite
                    
                    # set the cases with nan cost to have a very large but not nan cost
                    for idx in range(num_pop):
                        if np.isnan(cost[idx]):
                            cost[idx] = 1e25
                        if cost[idx] > 1e25:
                            cost[idx] = 1e25
                    
                    survive_prob = self._survival_probabilities(cost[num_elite:num_pop])
                    rand_survivor_idxs = np.random.choice(np.arange(num_elite, num_pop),
                                                        size=num_survivors-num_elite, p=survive_prob)
                    param_vals_norm[:, num_elite:num_survivors] = param_vals_norm[:, rand_survivor_idxs]
                    
                    param_idx = num_survivors
                    
                    for survivor_idx in range(num_survivors):
                        for JJ in range(num_mutations_per_survivor):
                            simulated_bools[param_idx] = False
                            fifty_fifty = np.random.rand()
                            if fifty_fifty < 0.5:
                                param_vals_norm[:, param_idx] = param_vals_norm[:, survivor_idx]* \
                                                            (1.0 + mutation_weight*np.random.randn(self.num_params))
                            else:
                                param_vals_norm[:, param_idx] = param_vals_norm[:, survivor_idx] + \
                                                            mutation_weight*np.random.randn(self.num_params)
                            param_idx += 1
                    
                    # now do cross breeding
                    cross_breed_indices = np.random.randint(0, num_survivors, (num_cross_breed, 2))
                    for couple in cross_breed_indices:
                        if couple[0] == couple[1]:
                            couple[1] += 1
                        simulated_bools[param_idx] = False
                        
                        fifty_fifty = np.random.rand()
                        if fifty_fifty < 0.5:
                            param_vals_norm[:, param_idx] = (param_vals_norm[:, couple[0]] +
                                                        param_vals_norm[:, couple[1]])/2* \
                                                        (1 + mutation_weight*np.random.randn(self.num_params))
                        else:
                            param_vals_norm[:, param_idx] = (param_vals_norm[:, couple[0]] +
                                                            param_vals_norm[:, couple[1]])/2 + \
                                                            mutation_weight*np.random.randn(self.num_params)
                        param_idx += 1
                    
                    param_vals = self.param_norm_obj.unnormalise(param_vals_norm)
            
            comm.Bcast(finished_ga, root=0)
            if finished_ga[0]:
                break
        
        if rank == 0:
            self.best_cost = cost[0]
            best_cost_in_array = np.array([self.best_cost])
            self.best_param_vals = param_vals[:, 0]
        else:
            best_cost_in_array = np.empty(1, dtype=float)
            self.best_param_vals = np.empty(self.num_params, dtype=float)
        
        comm.Bcast(best_cost_in_array, root=0)
        self.best_cost = best_cost_in_array[0]
        comm.Bcast(self.best_param_vals, root=0)

        # One whole population is evaluated per generation regardless of how it was spread
        # across ranks, so this is the total work the run did (#344).
        self.num_cost_evals = int(gen_count) * int(num_pop)
        if rank == 0:
            print(f'Genetic algorithm ran {gen_count} generation(s) x {num_pop} '
                  f'= {self.num_cost_evals} cost evaluations')

        self._save_best_params()


class BayesianOptimiser(Optimiser):
    """
    Bayesian optimisation using scikit-optimize.
    
    This is a refactored version of the original bayesian implementation
    in ParamID, maintaining the same functionality.
    """
    
    def __init__(self, param_id_obj, param_id_info, param_norm_obj, 
                 num_params, output_dir, optimiser_options=None, DEBUG=False,
                 acq_func='EI', n_initial_points=5, random_state=1234, acq_func_kwargs=None):
        """
        Initialize the Bayesian optimiser.
        
        Args:
            acq_func: Acquisition function ('EI', 'PI', 'LCB', or 'gp_hedge')
            n_initial_points: Number of random initialization points
            random_state: Random seed
            acq_func_kwargs: Additional kwargs for acquisition function
            DEBUG: Debug flag
        """
        super().__init__(param_id_obj, param_id_info, param_norm_obj, 
                        num_params, output_dir, optimiser_options, DEBUG)
        self.acq_func = acq_func
        self.n_initial_points = n_initial_points
        self.random_state = random_state
        self.acq_func_kwargs = acq_func_kwargs or {}
    
    def run(self):
        """Run the Bayesian optimization."""
        if not SKOPT_AVAILABLE:
            raise ImportError("scikit-optimize (skopt) is required for Bayesian optimiser. Install it with: pip install scikit-optimize")
        
        comm = self.comm
        rank = self.rank
        num_procs = self.num_procs
        
        print('WARNING bayesian will be deprecated and is untested')
        if rank == 0:
            print('Running bayesian optimisation')
        
        param_ranges = [a for a in zip(self.param_id_info["param_mins"], self.param_id_info["param_maxs"])]
        
        if rank == 0:
            opt = Optimizer(param_ranges,
                            base_estimator='GP',
                            acq_func=self.acq_func,
                            n_initial_points=self.n_initial_points,
                            random_state=self.random_state,
                            acq_func_kwargs=self.acq_func_kwargs,
                            n_jobs=num_procs)
        
        call_num = 0
        iter_num = 0
        cost = np.zeros(num_procs)
        
        while call_num < self.optimiser_options['num_calls_to_function']:
            if rank == 0:
                if num_procs > 1:
                    points = opt.ask(n_points=num_procs)
                    points_np = np.array(points)
                else:
                    points = opt.ask()
            else:
                points_np = np.zeros((num_procs, self.num_params))
            
            if num_procs > 1:
                comm.Bcast(points_np, root=0)
                cost_proc = self.param_id_obj.get_cost_from_params(points_np[rank, :])
                
                recv_buf_cost = np.zeros(num_procs)
                send_buf_cost = cost_proc
                comm.Gatherv(send_buf_cost, [recv_buf_cost, 1,
                                              None, MPI.DOUBLE], root=0)
                cost_np = recv_buf_cost
                cost = cost_np.tolist()
            else:
                cost[0] = self.param_id_obj.get_cost_from_params(points)
            
            if rank == 0:
                if num_procs > 1:
                    opt.tell(points, cost)
                else:
                    opt.tell(points, cost[0])
                
                call_num += num_procs
                iter_num += 1
                
                if iter_num % 10 == 0:
                    print(f'iteration {iter_num}, call_num = {call_num}')
                
                # Save best results
                best_idx = np.argmin(cost) if num_procs > 1 else 0
                if num_procs > 1:
                    best_params = points_np[best_idx, :]
                    best_cost_val = cost[best_idx]
                else:
                    best_params = points
                    best_cost_val = cost[0]
                
                if best_cost_val < self.best_cost:
                    self.best_cost = best_cost_val
                    self.best_param_vals = np.asarray(best_params, dtype=float)
                    if self.output_dir is not None:
                        save_npy_atomic(os.path.join(self.output_dir, 'best_cost'), self.best_cost)
                        save_npy_atomic(os.path.join(self.output_dir, 'best_param_vals'), self.best_param_vals)
                if self.output_dir is not None and self.best_param_vals is not None:
                    self._save_generation_history(self.best_cost, self.best_param_vals,
                                                  cost[:num_procs])
        
        # Broadcast final results
        if rank == 0:
            best_cost_in_array = np.array([self.best_cost])
        else:
            best_cost_in_array = np.empty(1, dtype=float)
            self.best_param_vals = np.empty(self.num_params, dtype=float)
        
        comm.Bcast(best_cost_in_array, root=0)
        self.best_cost = best_cost_in_array[0]
        comm.Bcast(self.best_param_vals, root=0)
        
        self._save_best_params()


def cma_for_ranks(parametrization, budget, num_workers):
    """nevergrad's ``CMA`` for this problem, with a population that fills every rank.

    Returns the optimiser and its population (candidates per generation). nevergrad picks the
    CMA variant from the problem; for a bounded ``Array`` that is an elitist CMA, whose
    population nevergrad sets to at least ``num_workers + 1``: each generation would be a full
    round of evaluations and then a round of one. The variant is kept and its population
    rounded up to a multiple of ``num_workers``. A variant without a population (the (1+1)-ES nevergrad picks
    for one parameter) is returned as it is, with one candidate per rank.
    """
    optimizer = ng.optimizers.CMA(parametrization=parametrization, budget=budget,
                                  num_workers=num_workers)
    popsize = getattr(optimizer.optim, '_popsize', None)
    if popsize is None:
        return optimizer, num_workers
    popsize = -(-popsize // num_workers) * num_workers
    config = dict(optimizer.optim._config._config, popsize=popsize)
    optimizer = ng.optimizers.ParametrizedCMA(**config)(
        parametrization=parametrization, budget=budget, num_workers=num_workers)
    return optimizer, popsize


class CMAESOptimiser(Optimiser):
    """
    CMA-ES optimiser for parameter identification using Nevergrad.
    
    This uses the Covariance Matrix Adaptation Evolution Strategy (CMA-ES) algorithm
    from Nevergrad, which supports parallel evaluations.
    """
    
    def __init__(self, param_id_obj, param_id_info, param_norm_obj, 
                 num_params, output_dir, optimiser_options=None, DEBUG=False):
        """
        Initialize the CMA-ES optimiser.
        
        Args:
            optimiser_options: Dictionary with keys:
                - num_calls_to_function: Number of function evaluations (default: 10000)
                - cost_convergence: Convergence tolerance (shared across optimisers)
                - max_patience: generations (populations of candidates) without an
                  improvement in cost before stopping (shared across optimisers)
            DEBUG: Debug flag
            
        Note: 
            - num_workers is determined at runtime from the number of MPI processes
            - Initial parameter values (x0) are automatically loaded from the parameters CSV file
        """
        from libcuflynx.parsers.PrimitiveParsers import refuse_removed_optimiser_options
        refuse_removed_optimiser_options(optimiser_options)
        super().__init__(param_id_obj, param_id_info, param_norm_obj,
                        num_params, output_dir, optimiser_options, DEBUG)

        if not NEVERGRAD_AVAILABLE:
            raise ImportError("Nevergrad is required for CMA-ES optimiser. Install it with: pip install nevergrad")
        
        # Use num_calls_to_function directly (no separate budget option)
        self.budget = self.optimiser_options.get('num_calls_to_function', 10000)
        
        # Number of parallel workers is determined at runtime from num_procs
        # (set in run() method)
        
        # Prepare bounds
        self.param_mins = np.array(self.param_id_info["param_mins"])
        self.param_maxs = np.array(self.param_id_info["param_maxs"])
        
        # Initial parameter values will be loaded from parameters CSV in run() method
        # via param_id_obj.param_init
        
        # nevergrad.optimizers.CMA takes no initial step: with bounds on every parameter it
        # samples in a space scaled per parameter to (max - min) / 6 and picks the step there.
    
    def _search_box(self, x0):
        """``(init, lower, upper)`` of the variables nevergrad searches.

        With one parameter they hold a second variable in [0, 1] that the cost never reads. In
        one dimension nevergrad's ``CMA`` runs its OnePlusOne search instead, which on a bounded
        variable can keep proposing points on the bounds and stop far from the minimum; with two
        variables it runs CMA. Candidates are cut back to the first ``num_params`` values.
        """
        lower, upper = np.asarray(self.param_mins, float), np.asarray(self.param_maxs, float)
        if self.num_params != 1:
            return x0, lower, upper
        return np.append(x0, 0.5), np.append(lower, 0.0), np.append(upper, 1.0)

    def run(self):
        """Run the CMA-ES optimization."""
        comm = self.comm
        rank = self.rank
        num_procs = self.num_procs

        self._seed_rng()

        # Number of workers is determined at runtime from num_procs
        num_workers = num_procs
        
        # Get initial parameter values from the parameters CSV file
        # param_init is a list of lists (one list per parameter, which may have multiple names)
        # We need to extract the first value from each list to get a flat array
        if self.param_id_obj.param_init is not None and len(self.param_id_obj.param_init) > 0:
            x0_list = []
            for vals in self.param_id_obj.param_init:
                if isinstance(vals, list) and len(vals) > 0:
                    x0_list.append(vals[0])
                elif not isinstance(vals, list):
                    x0_list.append(vals)
                else:
                    # Empty list - this shouldn't happen, but handle it
                    if rank == 0:
                        print('Warning: Empty parameter value list found, using random initial guess for this parameter')
                    x0_norm = np.random.rand(1)
                    x0_list.append(self.param_norm_obj.unnormalise(x0_norm.reshape(-1, 1)).flatten()[0])
            x0 = np.array(x0_list)
        else:
            # Fallback to random if param_init is not available
            if rank == 0:
                print('Warning: param_init not available, using random initial guess')
            x0_norm = np.random.rand(self.num_params)
            x0 = self.param_norm_obj.unnormalise(x0_norm.reshape(-1, 1)).flatten()
        
        # Check if initial parameter values are within bounds
        # If not, print warning and set to mean of min and max
        if rank == 0:
            param_names = [name_list[0] if isinstance(name_list, list) else name_list 
                          for name_list in self.param_id_info["param_names"]]
            out_of_bounds = []
            for i in range(self.num_params):
                if x0[i] < self.param_mins[i] or x0[i] > self.param_maxs[i]:
                    out_of_bounds.append(i)
                    # Set to mean of min and max
                    x0[i] = 0.5 * (self.param_mins[i] + self.param_maxs[i])
            
            if out_of_bounds:
                print('\n' + '='*80)
                print('WARNING: Initial parameter values from the parameters file are outside bounds!')
                print('='*80)
                for i in out_of_bounds:
                    param_name = param_names[i] if i < len(param_names) else f'Parameter {i}'
                    print(f'  Parameter: {param_name}')
                    # param_init is an ndarray (one flat theta slot per calibrated variable),
                    # so guard with `is not None` -- bare truthiness on an array raises.
                    print(f'    Value from the parameters file: '
                          f'{self.param_id_obj.param_init[i] if self.param_id_obj.param_init is not None else "N/A"}')
                    print(f'    Bounds: [{self.param_mins[i]:.6e}, {self.param_maxs[i]:.6e}]')
                    print(f'    Setting to mean: {x0[i]:.6e}')
                print('='*80 + '\n')
        
        if rank == 0:
            print(f'Running CMA-ES optimization with Nevergrad')
            print(f'  Budget: {self.budget} function evaluations')
            print(f'  Number of workers: {num_workers}')
            print(f'  Initial parameters: {x0}')
        
        # Broadcast initial guess to all ranks
        comm.Bcast(x0, root=0)
        
        # Create parametrization with bounds
        # Nevergrad uses Array parametrization with bounds
        init, lower, upper = self._search_box(x0)
        parametrization = ng.p.Array(init=init, lower=lower, upper=upper)
        
        # Create CMA-ES optimizer
        if rank == 0:
            optimizer, popsize = cma_for_ranks(parametrization, self.budget, num_workers)
            # nevergrad draws from the parametrization's own RandomState, not numpy's global
            # one, so seeding numpy above is not enough to make the candidates reproducible.
            seed = self.optimiser_options.get('seed')
            if seed is not None:
                optimizer.parametrization.random_state = np.random.RandomState(int(seed))
            # The popsize candidates of a generation are asked and told together each loop and
            # spread over the ranks, so that nevergrad never asks pycma for the next generation
            # before the last one is told.
            print(f'  Population size: {popsize} candidates per generation')

        batch = self._batches_costs()
        if rank == 0 and batch:
            print('  Each generation is evaluated in one emulator call on rank 0')

        # Track best results. `iteration` counts cost evaluations; max_patience counts
        # generations, i.e. max_patience * popsize evaluations without an improvement.
        best_cost = np.inf
        best_params = None
        iteration = 0
        last_improve_iter = 0
        max_patience = self.optimiser_options.get('max_patience', 10)
        if rank == 0:
            # The start value is evaluated first, as one of the budget, so a search started at
            # a known optimum (a profile likelihood point, a warm start) never returns a worse
            # cost. CMA samples around the start without evaluating it. It is not given to
            # nevergrad: a point CMA did not ask for disturbs its step adaptation
            # (benchmarks/cmaes_one_parameter.py).
            best_cost = float(self.param_id_obj.get_cost_from_params(np.array(x0, dtype=float)))
            best_params = np.array(x0, dtype=float)
            self.best_cost, self.best_param_vals = best_cost, np.array(best_params)
            iteration = 1

        # Main optimization loop
        while True:
            if rank == 0:
                # Ask for candidate solutions
                candidates = []
                for _ in range(min(popsize, self.budget - iteration)):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', _CMA_INJECTION_WARNING)
                            candidate = optimizer.ask()
                        candidates.append(candidate)
                    except StopIteration:
                        break
                
                # Convert to numpy array for broadcasting
                num_candidates = len(candidates)
                if num_candidates > 0:
                    candidate_array = np.array([c.value[:self.num_params] for c in candidates])
                else:
                    # Ensure all ranks receive zero candidates and exit cleanly
                    candidate_array = None
            else:
                candidate_array = None
                num_candidates = None
            
            # Broadcast number of candidates
            num_candidates_buf = np.array([0], dtype=int)
            if rank == 0:
                num_candidates_buf[0] = num_candidates
            comm.Bcast(num_candidates_buf, root=0)
            num_candidates = num_candidates_buf[0]
            
            stop_loop = False
            if num_candidates == 0:
                # Nothing to evaluate; terminate loop for all ranks
                stop_loop = True
                continue_flag = np.array([0], dtype='i')
                comm.Bcast(continue_flag, root=0)
                break
            
            # Broadcast candidates to all ranks
            if rank != 0:
                candidate_array = np.zeros((num_candidates, self.num_params))
            comm.Bcast(candidate_array, root=0)
            
            # Evaluate candidates in parallel
            # Each processor evaluates its assigned candidates
            costs_local = np.full(num_candidates, np.inf)  # Initialize with inf
            if batch:
                if rank == 0:
                    costs_local[:] = self.param_id_obj.get_costs_from_ensemble(candidate_array)
            else:
                local_eval_count = len([i for i in range(num_candidates) if i % num_procs == rank])
                eval_counts = comm.gather(local_eval_count, root=0)
                if rank == 0:
                    print(f'[CMA-ES] Evaluating {num_candidates} candidates across {num_procs} rank(s); per-rank load={eval_counts}')
                for i in range(num_candidates):
                    if i % num_procs == rank:
                        cost = self.param_id_obj.get_cost_from_params(candidate_array[i, :])
                        costs_local[i] = cost
            
            # Gather all costs using Allreduce with MIN to combine results
            # (since unassigned candidates will have inf)
            all_costs = np.zeros(num_candidates)
            comm.Allreduce(costs_local, all_costs, op=MPI.MIN)
            
            # Tell optimizer the results (only rank 0)
            if rank == 0:
                for candidate, cost in zip(candidates, all_costs):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', _CMA_INJECTION_WARNING)
                        optimizer.tell(candidate, cost)
                    
                    # Track best result
                    if cost < best_cost:
                        best_cost = cost
                        best_params = candidate.value[:self.num_params]
                        last_improve_iter = iteration
                        
                        # Save intermediate results
                        self.best_cost = best_cost
                        self.best_param_vals = np.array(best_params)
                        if self.output_dir is not None:
                            save_npy_atomic(os.path.join(self.output_dir, 'best_cost'), self.best_cost)
                            save_npy_atomic(os.path.join(self.output_dir, 'best_param_vals'), self.best_param_vals)

                if self.output_dir is not None:
                    self._save_generation_history(best_cost, best_params, all_costs)

                iteration += num_candidates
                
                if iteration % 10 == 0:
                    print(f'Iteration {iteration}/{self.budget}, best cost: {best_cost:.6e}')
                
                # Check convergence / stopping on rank 0 only
                if best_cost < self.optimiser_options.get('cost_convergence', 1e-6):
                    print(f'Cost converged to {best_cost:.6e} (below tolerance {self.optimiser_options.get("cost_convergence", 1e-6)})')
                    stop_loop = True
                if (iteration - last_improve_iter) >= max_patience * popsize:
                    print(f'Stopping CMA-ES: no improvement for {max_patience} generations '
                          f'({iteration - last_improve_iter} cost evaluations, '
                          f'best_cost={best_cost:.6e})')
                    stop_loop = True
                if iteration >= self.budget:
                    stop_loop = True
            
            # Broadcast whether to continue
            continue_flag = np.array([1], dtype='i')
            if rank == 0 and stop_loop:
                continue_flag[0] = 0
            comm.Bcast(continue_flag, root=0)
            
            if continue_flag[0] == 0:
                break
        
        # Get final recommendation (rank 0)
        if rank == 0:
            try:
                recommendation = optimizer.provide_recommendation()
                final_params = recommendation.value[:self.num_params]
                final_cost = self.param_id_obj.get_cost_from_params(final_params)
                
                # Use recommendation if it's better
                if final_cost < best_cost:
                    best_cost = final_cost
                    best_params = final_params
                
                self.best_param_vals = np.array(best_params)
                self.best_cost = best_cost
                
                # `iteration` counts cost evaluations, not generations, and counts them
                # across every rank -- it advances by the whole candidate batch (#344).
                self.num_cost_evals = int(iteration)
                print(f'CMA-ES optimization completed:')
                print(f'  Final cost: {self.best_cost:.6e}')
                print(f'  Cost evaluations: {iteration}')
                
                self._save_best_params()
            except Exception as e:
                print(f'Error getting final recommendation: {e}')
                if best_params is not None:
                    self.best_param_vals = np.array(best_params)
                    self.best_cost = best_cost
                    self._save_best_params()
        else:
            self.best_param_vals = np.empty(self.num_params, dtype=float)
            self.best_cost = np.inf
        
        # Broadcast final results to all ranks
        comm.Bcast(self.best_param_vals, root=0)
        best_cost_array = np.array([self.best_cost])
        comm.Bcast(best_cost_array, root=0)
        self.best_cost = best_cost_array[0]

class SciPyMinimizeOptimiser(Optimiser):
    """
    SciPy minimize optimiser for parameter identification.
    
    This uses the gradients of the cost function for gradient-based optimisation.
    """

    def __init__(self, param_id_obj, param_id_info, param_norm_obj, 
                 num_params, output_dir, optimiser_options=None, 
                 do_ad=True, DEBUG=False):
        """
        Initialize the SciPy minimize optimiser.
        """
        super().__init__(param_id_obj, param_id_info, param_norm_obj, 
                        num_params, output_dir, optimiser_options, DEBUG)
        
        # do_ad: the exact gradient, or an error; otherwise finite differences
        if do_ad:
            require_analytic_gradient(param_id_obj, 'sp_minimize')
        self.do_ad = do_ad
        self.fd_step = fd_step_option(self.optimiser_options)

        # Prepare bounds
        self.param_mins = self.param_id_info["param_mins"]
        self.param_maxs = self.param_id_info["param_maxs"]
        self.param_ranges = self.param_maxs - self.param_mins

    def _report_stop(self, res, iterations, param_vals, cost, blocked):
        """Print how the descent stopped and which parameters ended at a bound, and warn when it
        gave up: neither at a minimum nor at ``cost_convergence``. ``res`` is None when the
        callback stopped it. ``blocked``: it is still at its start and a step it tried gave a
        cost that is not finite, which L-BFGS-B reports as convergence."""
        limit = self.optimiser_options['cost_convergence']
        converged = cost <= limit
        if converged:
            reason = f'the cost reached cost_convergence ({limit:g})'
        else:
            reason = res.message if res is not None else 'stopped by the callback'
        print(f'sp_minimize stopped after {iterations} iterations at cost {cost:.6g}: {reason}')
        tol = 1e-6 * self.param_ranges
        for i, names in enumerate(self.param_id_info["param_names"]):
            label = names if isinstance(names, str) else ', '.join(names)
            for bound, value in (('minimum', self.param_mins[i]), ('maximum', self.param_maxs[i])):
                if abs(param_vals[i] - value) <= tol[i]:
                    print(f'    {label} is at its {bound}, {value:g}')
        if not np.isfinite(cost):
            warnings.warn(f'sp_minimize did not converge: the cost is not finite ({cost}). '
                          'Narrow the parameter ranges or start from other values.')
        elif converged:
            return
        elif blocked:
            warnings.warn('sp_minimize did not converge: it is still at its start, because a step '
                          'it tried gave a cost that is not finite. Narrow the parameter ranges '
                          'or start from other values.')
        elif not getattr(res, 'success', False):
            advice = ('' if self.do_ad else
                      ' Try a larger and a smaller fd_step, and keep the fit with the lowest cost.')
            warnings.warn(f'sp_minimize did not converge: {reason}.{advice}')

    def run(self):
        """Run the SciPy Minimize optimization."""

        comm = self.comm
        rank = self.rank

        # Fresh running best (updated and saved incrementally by the callback below), so a
        # re-run on the same object isn't gated by the previous run's best.
        self.best_cost = np.inf
        self.best_param_vals = None

        best_param_vals = np.empty(self.num_params, dtype=float)
        best_gradient_vals = np.empty(self.num_params, dtype=float)
        best_cost_array = np.empty(1, dtype=float)
        init_gradient = np.empty(self.num_params, dtype=float)

        error_flag = False
        exc_info = None
        
        if rank == 0:
            try:
                init_param_vals = np.asarray(self.param_id_obj.param_init)

                param_mins_norm = self.param_norm_obj.normalise(self.param_mins)
                param_maxs_norm = self.param_norm_obj.normalise(self.param_maxs)
                param_ranges_norm = list(zip(param_mins_norm, param_maxs_norm))

                met_non_finite = [False]

                def noted(cost_val):
                    met_non_finite[0] |= not np.isfinite(cost_val)
                    return cost_val

                cost_fun = lambda p: noted(
                    float(self.param_id_obj.get_cost(self.param_norm_obj.unnormalise(p))))
                
                init_cost = self.param_id_obj.get_cost(init_param_vals)
                print(f'Cost before gradient-based optimisation: {init_cost}')
                if self.do_ad:
                    init_gradient = self.param_id_obj.get_gradient(init_param_vals)
                else:
                    init_gradient = fd_gradient_in_box(self.param_norm_obj.normalise(init_param_vals),
                                                       cost_fun, epsilon=self.fd_step) / self.param_ranges

                if self.DEBUG:
                    print('[sp_minimize] initial parameters and gradient:')
                    for i, names in enumerate(self.param_id_info["param_names"]):
                        label = names[0] if isinstance(names, (list, tuple)) else str(names)
                        print(f'    {label:<30} p={init_param_vals[i]:.6g}  dJ/dp={init_gradient[i]:.6e}')

                # Cache the (cost, gradient) at the most recently visited point. L-BFGS-B
                # evaluates the objective and its gradient at the same parameter vector, and
                # get_cost_and_gradient returns both from ONE solve (a single augmented CVODES
                # solve on the Myokit FSA path). So the objective, the jacobian and the progress
                # callback all reuse that one solve instead of each triggering its own -- on the
                # FSA path this removes the separate cost solve per point and the callback's
                # extra cost/gradient solves per iteration.
                ad_eval_cache = {"key": None, "cost": None, "grad_real": None}

                def _ad_cost_and_grad(q):
                    q = np.asarray(q, dtype=float)
                    key = q.tobytes()
                    if ad_eval_cache["key"] != key:
                        p = self.param_norm_obj.unnormalise(q)
                        # Prefer the one-solve (cost, grad) path (e.g. Myokit FSA) when the
                        # param-id object provides it; otherwise fall back to separate calls so
                        # any object exposing get_cost/get_gradient still works.
                        combined = getattr(self.param_id_obj, "get_cost_and_gradient", None)
                        if combined is not None:
                            cost, grad_real = combined(p)
                        else:
                            cost = self.param_id_obj.get_cost(p)
                            grad_real = self.param_id_obj.get_gradient(p)
                        ad_eval_cache["key"] = key
                        ad_eval_cache["cost"] = float(cost)
                        ad_eval_cache["grad_real"] = np.asarray(grad_real, dtype=float).flatten()
                    return ad_eval_cache["cost"], ad_eval_cache["grad_real"]

                if (self.do_ad):
                    min_cost_fun = lambda q: noted(_ad_cost_and_grad(q)[0])
                    base_gradient_func = lambda q: _ad_cost_and_grad(q)[1] * self.param_ranges
                else:
                    min_cost_fun = cost_fun
                    base_gradient_func = lambda q: fd_gradient_in_box(q, cost_fun, epsilon=self.fd_step)

                # Cache the last normalised-space jacobian L-BFGS-B computed so the progress
                # callback can log the gradient at each iterate without a second (possibly
                # expensive, e.g. finite-difference) gradient evaluation. L-BFGS-B evaluates
                # jac at the accepted iterate, which is the x the callback then fires with, so
                # this is a cache hit in the common case; a miss just recomputes, staying correct.
                jac_cache = {"key": None, "grad_norm": None}

                def gradient_func(q):
                    q = np.asarray(q, dtype=float)
                    key = q.tobytes()
                    if jac_cache["key"] != key:
                        jac_cache["key"] = key
                        jac_cache["grad_norm"] = np.asarray(base_gradient_func(q),
                                                            dtype=float).flatten()
                    return jac_cache["grad_norm"]

                def _grad_real_at(x_norm):
                    # dJ/dp (real parameter space), the physically meaningful gradient, matching
                    # self.init_gradient / self.best_gradient. gradient_func gives dJ/dq in
                    # normalised space; dJ/dp = dJ/dq / (max - min) = grad_norm / param_ranges.
                    return gradient_func(x_norm) / self.param_ranges

                writes_files = self.output_dir is not None
                if writes_files:
                    cost_history_path = os.path.join(self.output_dir, 'best_cost_history.csv')
                    param_history_path = os.path.join(self.output_dir, 'best_param_vals_history.csv')
                    gradient_history_path = os.path.join(self.output_dir, 'best_gradient_history.csv')

                # Start the gradient stream fresh with a header of parameter labels (one dJ/dp
                # column per parameter). Self-contained to this gradient-based optimiser -- unlike
                # best_cost_history / best_param_vals_history it is not created for the
                # population-based methods, which have no gradient. Companion file, keyed by the
                # same iteration order as best_cost_history, so it is non-breaking for existing
                # readers of those files.
                grad_labels = [(names[0] if isinstance(names, (list, tuple)) else str(names)).replace('/', ' ')
                               for names in self.param_id_info["param_names"]]
                if writes_files:
                    with open(gradient_history_path, 'w') as file:
                        file.write(', '.join(grad_labels) + '\n')

                def _append_history(cost_val, x_norm, grad_real):
                    # Append one row per L-BFGS-B iteration so the cost / parameter / gradient
                    # progress plots update live during the run (same CSV format the
                    # population-based optimisers use). x_norm is already in
                    # normalised parameter space, matching best_param_vals_history; grad_real is
                    # dJ/dp in real parameter space.
                    if not writes_files:
                        return
                    with open(cost_history_path, 'a') as file:
                        np.savetxt(file, np.array([[float(cost_val)]]), fmt='%1.9f', delimiter=', ')
                    with open(param_history_path, 'a') as file:
                        np.savetxt(file, np.asarray(x_norm, dtype=float).reshape(1, -1),
                                   fmt='%.5e', delimiter=', ')
                    with open(gradient_history_path, 'a') as file:
                        np.savetxt(file, np.asarray(grad_real, dtype=float).reshape(1, -1),
                                   fmt='%.9e', delimiter=', ')

                def _update_running_best(cost_val, param_vals):
                    # Keep best_cost.npy / best_param_vals.npy current *during* the run, the way
                    # the population-based optimisers (GA, CMA-ES, Bayesian) do, so a run that is
                    # cancelled partway still leaves a recoverable best-so-far (issue #300).
                    # best_param_vals_history.csv is no substitute: it stores NORMALISED values.
                    # param_vals is therefore the actual (unnormalised) parameter vector, and
                    # cost_val comes from the same cost the minimiser is driving (min_cost_fun),
                    # so it is directly comparable to the final res.fun recorded at the end.
                    cost_val = float(cost_val)
                    if not np.isfinite(cost_val) or cost_val >= self.best_cost:
                        return
                    self.best_cost = cost_val
                    self.best_param_vals = np.asarray(param_vals, dtype=float).flatten()
                    # rank-0-guarded inside; only rank 0 gets here anyway.
                    self._save_best_params()

                # Record the starting point so the progress curves begin at the
                # pre-optimisation cost and gradient.
                _append_history(init_cost, self.param_norm_obj.normalise(init_param_vals),
                                init_gradient)
                # ... and as the initial best-so-far, so even a run stopped before the first
                # accepted iterate leaves a usable best_param_vals.npy.
                _update_running_best(init_cost, init_param_vals)

                step_counter = [0]
                last_iterate = {"x_norm": None, "cost": None}

                def lbfgsb_callback(x_norm):
                    step_counter[0] += 1
                    x_norm = np.asarray(x_norm, dtype=float).copy()
                    last_iterate["x_norm"] = x_norm
                    param_vals = self.param_norm_obj.unnormalise(x_norm)
                    if self.do_ad:
                        # Reuse the solve L-BFGS-B already did at this iterate (cache hit) rather
                        # than recomputing the cost -- and, under DEBUG, the gradient too.
                        cost_val = float(_ad_cost_and_grad(x_norm)[0])
                    else:
                        cost_val = float(self.param_id_obj.get_cost(param_vals))
                    last_iterate["cost"] = cost_val
                    # Real-space gradient at this iterate; a cache hit on the jacobian L-BFGS-B
                    # already computed here, so no extra (finite-difference) solve.
                    grad_real = _grad_real_at(x_norm)
                    # Live progress: one history row per accepted iteration.
                    _append_history(cost_val, x_norm, grad_real)
                    # ... and keep the saved best-so-far (actual parameter values) current.
                    _update_running_best(cost_val, param_vals)
                    if self.DEBUG:
                        print(f'[sp_minimize] step {step_counter[0]}: cost = {cost_val:.6e}')
                        for i, names in enumerate(self.param_id_info["param_names"]):
                            label = names[0] if isinstance(names, (list, tuple)) else str(names)
                            print(f'    {label:<30} {param_vals[i]:.6g}')
                        print(f'    |grad|_inf = {np.max(np.abs(grad_real)):.6e}')
                    if cost_val <= self.optimiser_options['cost_convergence']:
                        raise StopIteration(f"Cost converged: {cost_val}")

                res = None
                try:
                    res = minimize(min_cost_fun, self.param_norm_obj.normalise(init_param_vals), method='L-BFGS-B',
                            bounds=param_ranges_norm, jac=gradient_func, callback=lbfgsb_callback)
                except StopIteration as e:
                    print(str(e))

                if res is not None:
                    best_param_vals = self.param_norm_obj.unnormalise(res.x)
                    best_gradient_vals = res.jac / self.param_ranges
                    best_cost_array = np.array([res.fun])
                elif last_iterate["x_norm"] is not None:
                    best_param_vals = self.param_norm_obj.unnormalise(last_iterate["x_norm"])
                    best_cost_array = np.array([last_iterate["cost"]])
                    if self.do_ad:
                        best_gradient_vals = np.asarray(
                            self.param_id_obj.get_gradient(best_param_vals), dtype=float
                        ).flatten()
                    else:
                        best_gradient_vals = fd_gradient_in_box(
                            last_iterate["x_norm"], cost_fun, epsilon=self.fd_step
                        ) / self.param_ranges
                else:
                    raise RuntimeError("L-BFGS-B finished without a result or callback iterate")

                blocked = met_non_finite[0] and np.all(
                    np.abs(best_param_vals - init_param_vals) <= 1e-12 * self.param_ranges)
                self._report_stop(res, step_counter[0], best_param_vals,
                                  float(best_cost_array[0]), blocked)

            except (Exception) as e:
                error_flag = True
                exc_info = {
                    "type": type(e).__name__,
                    "message": str(e)
                }

        # Broadcast error flag to all ranks
        error_flag_buf = np.array([error_flag], dtype=bool)
        comm.Bcast(error_flag_buf, root=0)
        exc_info = comm.bcast(exc_info, root=0)
        
        if error_flag_buf[0]:
            raise RuntimeError(
                f"Exception occurred!\n"
                f"{exc_info['type']}: {exc_info['message']}"
            )

        comm.Bcast(best_param_vals, root=0)
        comm.Bcast(best_gradient_vals, root=0)
        comm.Bcast(best_cost_array, root=0)
        comm.Bcast(init_gradient, root=0)

        self.param_id_obj.set_best_param_vals(best_param_vals)

        self.best_cost = best_cost_array[0]
        self.best_param_vals = best_param_vals
        self.init_gradient = init_gradient
        self.best_gradient = best_gradient_vals

        if rank == 0:
            # The per-iteration callback already streamed the cost / parameter
            # history during the run. Record the final best as the last point, but
            # only when L-BFGS-B refined past the last callback iterate (otherwise
            # it would duplicate the last streamed row).
            refined = (last_iterate["cost"] is None
                       or float(best_cost_array[0]) < float(last_iterate["cost"]))
            if self.output_dir is not None and refined:
                with open(os.path.join(self.output_dir, 'best_cost_history.csv'), 'a') as file:
                    np.savetxt(file, np.array([[float(best_cost_array[0])]]), fmt='%1.9f', delimiter=', ')
                with open(os.path.join(self.output_dir, 'best_param_vals_history.csv'), 'a') as file:
                    param_vals_norm = self.param_norm_obj.normalise(self.best_param_vals)
                    np.savetxt(file, np.asarray(param_vals_norm, dtype=float).reshape(1, -1),
                               fmt='%.5e', delimiter=', ')
                with open(os.path.join(self.output_dir, 'best_gradient_history.csv'), 'a') as file:
                    np.savetxt(file, np.asarray(best_gradient_vals, dtype=float).reshape(1, -1),
                               fmt='%.9e', delimiter=', ')

            self._save_best_params()


class MultiStartSciPyMinimizeOptimiser(Optimiser):
    """
    Multi-start L-BFGS-B optimiser for parameter identification.

    L-BFGS-B on its own only ever finds the minimum of the basin it starts in, so on a
    multi-modal cost surface it is at the mercy of the initial parameter values. This
    optimiser scatters `num_starts` starting points over the bounded parameter space and
    runs a bounded L-BFGS-B descent from each one, keeping the best minimum found. It
    therefore explores globally (like the population-based optimisers) while still
    exploiting the gradient for a fast, accurate descent within each basin.

    The starts are independent, so they are distributed round-robin over the MPI ranks and
    each rank runs its own descents with no collective communication in between. The
    results are gathered once at the end.

    Gradients come from `param_id_obj.get_gradient()`, which has an AD backend for
    `casadi_python` (symbolic jacobian) and `aadc_python` (tape) models. For every other model
    type there is no AD gradient, so it falls back to finite differences on the ordinary
    simulation cost.

    Optimiser options:
        num_starts:         number of L-BFGS-B descents (default 10, or 4 when DEBUG).
        start_sampling:     'sobol' (default), 'latin_hypercube' or 'random'.
        include_init_point: if True (default) the first start is the initial parameter
                            values from the parameters csv, so this can never do worse
                            than a single-start sp_minimize run.
        seed:               seed for the start sampler (default 0), so runs are repeatable.
        cost_convergence:   once any start reaches this cost, every rank stops launching new
                            starts (a non-blocking message tells the others), so no rank keeps
                            grinding through starts after a good-enough solution has been found.
        fd_step:            see fd_step_option.

    Parallelism: the starts are distributed statically round-robin over the MPI ranks with no
    per-start communication, so the speedup approaches the rank count only when there are many
    more starts than ranks (individual descents vary widely in length, and that variance only
    averages out across ranks when each rank runs many of them). With num_starts <= num_procs
    each rank runs one long-or-short descent and the wall-clock is bounded by the slowest single
    one, so there is little to gain. run() records the achieved speedup on rank 0 (self.speedup).
    """

    # Cost returned to L-BFGS-B when a simulation fails. Must be finite, otherwise the
    # finite-difference gradient becomes nan and the descent silently stalls.
    FAILED_SIM_COST = 1e10

    # MPI tag for the global early-stop signal.
    _STOP_TAG = 11711

    def __init__(self, param_id_obj, param_id_info, param_norm_obj,
                 num_params, output_dir, optimiser_options=None,
                 do_ad=True, model_type=None, DEBUG=False):
        super().__init__(param_id_obj, param_id_info, param_norm_obj,
                         num_params, output_dir, optimiser_options, DEBUG)

        self.do_ad = do_ad
        self.model_type = model_type
        # do_ad: the exact gradient, or an error; otherwise finite differences
        if do_ad:
            require_analytic_gradient(param_id_obj, 'multi_start_sp_minimize', model_type)
        self.use_ad_gradient = do_ad

        self.param_mins = self.param_id_info["param_mins"]
        self.param_maxs = self.param_id_info["param_maxs"]
        self.param_ranges = self.param_maxs - self.param_mins

        # The live-stream output dir, broadcast to every rank at the start of run() (output_dir
        # itself is set on rank 0 only). Defined here so a stray _append_start_cost before run()
        # is a no-op rather than an AttributeError.
        self._stream_output_dir = None

        if 'num_starts' not in self.optimiser_options:
            self.optimiser_options['num_starts'] = 4 if DEBUG else 10
        if 'start_sampling' not in self.optimiser_options:
            self.optimiser_options['start_sampling'] = 'sobol'
        if 'include_init_point' not in self.optimiser_options:
            self.optimiser_options['include_init_point'] = True
        if 'seed' not in self.optimiser_options:
            self.optimiser_options['seed'] = 0
        self.fd_step = fd_step_option(self.optimiser_options)
        if 'no_new_starts_on_convergence' not in self.optimiser_options:
            # True (default): once any start reaches cost_convergence, no rank launches new
            # starts. False: run every start to completion regardless -- useful for mapping the
            # basins of a multi-modal problem (how many starts land in each minimum).
            self.optimiser_options['no_new_starts_on_convergence'] = True
        if 'convergence_cluster_tol_frac' not in self.optimiser_options:
            # Two converged starts are the "same" solution if every parameter agrees to within
            # this fraction of that parameter's range (max - min).
            self.optimiser_options['convergence_cluster_tol_frac'] = 0.02

        self.init_gradient = None
        self.best_gradient = None

        # Convergence report, filled in by run() on rank 0.
        self.num_converged = None
        self.convergence_clusters = None

        # Scaling bookkeeping, filled in by run() on rank 0.
        self.num_starts_run = None
        self.starts_run_per_rank = None
        self.serial_seconds = None
        self.wall_seconds = None
        self.speedup = None

    def _generate_starts(self):
        """Starting points in normalised [0, 1] parameter space, shape (num_starts, num_params).

        Deterministic given the seed, so every rank generates the identical set and no
        broadcast is needed to agree on who runs which start.
        """
        num_starts = int(self.optimiser_options['num_starts'])
        if num_starts < 1:
            raise ValueError(f'num_starts must be at least 1, got {num_starts}')
        sampling = self.optimiser_options['start_sampling']
        seed = self.optimiser_options['seed']
        include_init = self.optimiser_options['include_init_point']

        num_sampled = num_starts - 1 if include_init else num_starts

        sampled = np.zeros((0, self.num_params))
        if num_sampled > 0:
            if sampling == 'sobol':
                # Sobol warns for sample counts that aren't a power of two; the balance
                # properties we lose don't matter for scattering a handful of starts.
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    sampled = qmc.Sobol(d=self.num_params, scramble=True,
                                        seed=seed).random(num_sampled)
            elif sampling == 'latin_hypercube':
                sampled = qmc.LatinHypercube(d=self.num_params, seed=seed).random(num_sampled)
            elif sampling == 'random':
                sampled = np.random.default_rng(seed).random((num_sampled, self.num_params))
            else:
                raise ValueError(f'unknown start_sampling "{sampling}", expected one of '
                                 f'sobol, latin_hypercube or random')

        if include_init:
            init_norm = np.clip(
                np.asarray(self.param_norm_obj.normalise(np.asarray(self.param_id_obj.param_init)),
                           dtype=float).flatten(), 0.0, 1.0)
            starts = np.vstack([init_norm.reshape(1, -1), sampled])
        else:
            starts = sampled

        return starts

    def _make_cost_func(self):
        """Cost as a function of normalised parameters."""
        def cost_fun(q_norm):
            p = self.param_norm_obj.unnormalise(np.asarray(q_norm, dtype=float))
            # get_cost dispatches on model_type: the symbolic cost for casadi models, the
            # ordinary simulation cost otherwise.
            cost = float(self.param_id_obj.get_cost(p))
            # A failed simulation returns inf, which would poison the finite-difference
            # gradient and stall L-BFGS-B.
            return cost if np.isfinite(cost) else self.FAILED_SIM_COST
        return cost_fun

    def _make_gradient_func(self, cost_fun):
        """dJ/dq in normalised parameter space."""
        def fd_gradient(q_norm):
            return fd_gradient_in_box(np.asarray(q_norm, dtype=float), cost_fun,
                                      epsilon=self.fd_step)

        if self.use_ad_gradient:
            def gradient_func(q_norm):
                p = self.param_norm_obj.unnormalise(np.asarray(q_norm, dtype=float))
                # get_gradient dispatches on model_type: the CasADi symbolic jacobian, the
                # AADC tape gradient, or the Myokit CVODES FSA gradient. If the AD backend
                # cannot handle this configuration (e.g. a protocol shape it does not support),
                # fall back to finite differences rather than crash the descent -- warn once so
                # a silent switch to the slower/less-exact path is visible.
                try:
                    dJ_dp = np.asarray(self.param_id_obj.get_gradient(p), dtype=float).flatten()
                    if not np.all(np.isfinite(dJ_dp)):
                        raise ValueError("AD gradient returned non-finite values")
                except Exception as e:
                    if not getattr(self, '_ad_gradient_fallback_warned', False):
                        warnings.warn(
                            f"AD gradient unavailable for this configuration ({type(e).__name__}: "
                            f"{e}); falling back to finite differences for the gradient.")
                        self._ad_gradient_fallback_warned = True
                    return fd_gradient(q_norm)
                # chain rule: dJ/dq = dJ/dp * dp/dq = dJ/dp * (max - min)
                return dJ_dp * self.param_ranges
            return gradient_func

        return fd_gradient

    def _append_start_cost(self, start_idx, iteration, cost_val):
        """Append one ``start_idx, iteration, cost`` row to the live per-start cost stream.

        Streamed per L-BFGS-B iteration (iteration 0 is the start point) so a GUI can plot one
        cost-vs-iteration line per start *during* the run, closing the gap with single-start
        ``sp_minimize`` (issue #286). Written unconditionally (not gated on DEBUG).

        Keyed by the global ``start_idx``, so rows from starts running concurrently on different
        MPI ranks demux cleanly no matter how they interleave -- the consumer groups by start and
        orders by iteration. Each row is a single short line written under O_APPEND, which is
        atomic on POSIX, so concurrent multi-rank appends never tear a line. Best-effort: a write
        failure must not abort the optimisation (the end-of-run csvs are the record of truth).

        Uses ``self._stream_output_dir`` (the output dir broadcast to every rank in ``run()``),
        not ``self.output_dir``, which is set on rank 0 only. Skips silently when no output dir
        is configured.
        """
        if self._stream_output_dir is None:
            return
        try:
            path = os.path.join(self._stream_output_dir, 'multi_start_cost_history.csv')
            with open(path, 'a') as file:
                file.write(f'{int(start_idx)}, {int(iteration)}, {float(cost_val):.9e}\n')
        except OSError:
            pass

    def _param_labels(self):
        """Column labels for the parameters (one per calibrated variable: a grouped row joins
        its qnames, a modifier uses its own name), with '/' replaced by ' ' -- matching
        multi_start_summary.csv so both files line up."""
        from libcuflynx.parsers.PrimitiveParsers import param_entry_labels
        return [label.replace('/', ' ')
                for label in param_entry_labels(self.param_id_info)]

    def _append_start_params(self, start_idx, iteration, x_norm):
        """Append one ``start_idx, iteration, <param values>`` row to the live per-start parameter
        stream, so a GUI can plot each parameter's per-start trajectory during the run alongside
        the cost (issue #286 follow-up). The values are the *actual* (unnormalised) parameters,
        matching multi_start_summary.csv; the header column order is ``_param_labels()``.

        Sibling of ``_append_start_cost`` -- same global ``start_idx`` keying, same unconditional
        (not DEBUG-gated) best-effort write via ``self._stream_output_dir``. Each row is one line
        under O_APPEND (atomic on POSIX for the typical short rows), keyed by start_idx+iteration,
        so concurrent multi-rank appends demux cleanly. Skips silently when no output dir is set.
        """
        if self._stream_output_dir is None:
            return
        try:
            vals = np.asarray(self.param_norm_obj.unnormalise(np.asarray(x_norm, dtype=float)),
                              dtype=float).flatten()
            row = (f'{int(start_idx)}, {int(iteration)}, '
                   + ', '.join(f'{v:.9e}' for v in vals) + '\n')
            path = os.path.join(self._stream_output_dir, 'multi_start_param_vals_history.csv')
            with open(path, 'a') as file:
                file.write(row)
        except OSError:
            pass

    def _append_start_gradient(self, start_idx, iteration, grad_real):
        """Append one ``start_idx, iteration, <dJ/dp values>`` row to the live per-start gradient
        stream (multi_start_gradient_history.csv), so a GUI can plot each parameter's gradient
        trajectory during the run alongside the cost and parameters. ``grad_real`` is dJ/dp in
        real parameter space (chain-rule un-scaled from the normalised jacobian), the physically
        meaningful gradient; the header column order is ``_param_labels()``.

        Sibling of ``_append_start_params`` -- same global ``start_idx`` keying, same unconditional
        (not DEBUG-gated) best-effort write via ``self._stream_output_dir``. Each row is one line
        under O_APPEND (atomic on POSIX for the typical short rows), keyed by start_idx+iteration,
        so concurrent multi-rank appends demux cleanly. Skips silently when no output dir is set.
        """
        if self._stream_output_dir is None:
            return
        try:
            vals = np.asarray(grad_real, dtype=float).flatten()
            row = (f'{int(start_idx)}, {int(iteration)}, '
                   + ', '.join(f'{v:.9e}' for v in vals) + '\n')
            path = os.path.join(self._stream_output_dir, 'multi_start_gradient_history.csv')
            with open(path, 'a') as file:
                file.write(row)
        except OSError:
            pass

    def _update_running_best(self, cost_val, x_norm):
        """Update the running *global* best across all starts and persist it immediately.

        Mirrors the incremental saves of the population-based optimisers (GA, CMA-ES, Bayesian)
        so a multi-start run that is cancelled partway still leaves a recoverable
        best_param_vals.npy / best_cost.npy (issue #300). The per-start streams are no
        substitute for the cost/params pair, and best_param_vals_history.csv stores NORMALISED
        values, so the actual (unnormalised) parameter vector is written here.

        cost_val comes from the same cost_fun the descents minimise (so it is directly
        comparable to the final best_result['final_cost'] recorded at the end of run()).
        Only rank 0 writes -- _save_best_params is rank-0-guarded -- so a best found on another
        rank is only persisted at the end of the run, when the results are gathered.
        """
        cost_val = float(cost_val)
        if not np.isfinite(cost_val) or cost_val >= self.best_cost:
            return
        self.best_cost = cost_val
        self.best_param_vals = np.asarray(
            self.param_norm_obj.unnormalise(np.asarray(x_norm, dtype=float)),
            dtype=float).flatten()
        # No output dir configured at all (as for the live streams) -> nothing to save.
        if self.output_dir is not None:
            self._save_best_params()

    def _run_one_start(self, start_idx, x0_norm, cost_fun, gradient_func, bounds_norm):
        """Run a single bounded L-BFGS-B descent. Returns a result dict (never raises for a
        cost-converged early stop)."""
        iterates = []  # (cost, x_norm) per accepted L-BFGS-B iteration, for the history csv

        # Cache the last normalised-space jacobian L-BFGS-B computed so the callback can log the
        # gradient at each iterate without a second (possibly finite-difference) gradient solve.
        # L-BFGS-B evaluates jac at the accepted iterate -- the x the callback then fires with --
        # so this is a cache hit in the common case; a miss just recomputes, staying correct.
        jac_cache = {"key": None, "grad_norm": None}

        def cached_gradient_func(q):
            q = np.asarray(q, dtype=float)
            key = q.tobytes()
            if jac_cache["key"] != key:
                jac_cache["key"] = key
                jac_cache["grad_norm"] = np.asarray(gradient_func(q), dtype=float).flatten()
            return jac_cache["grad_norm"]

        def grad_real_at(x_norm):
            # dJ/dp (real parameter space): dJ/dq / (max - min) = grad_norm / param_ranges.
            return cached_gradient_func(x_norm) / self.param_ranges

        start_wall = time.perf_counter()
        init_cost = cost_fun(x0_norm)
        iterates.append((init_cost, np.asarray(x0_norm, dtype=float).copy()))
        # iteration 0 = the start point, so the live curves begin at the pre-descent state.
        self._append_start_cost(start_idx, 0, init_cost)
        self._append_start_params(start_idx, 0, x0_norm)
        self._append_start_gradient(start_idx, 0, grad_real_at(x0_norm))
        # The start point itself is a candidate for the running global best, so even a run
        # cancelled before the first accepted iterate leaves a usable best_param_vals.npy.
        self._update_running_best(init_cost, x0_norm)

        last_iterate = {"x_norm": None, "cost": None}

        def callback(x_norm):
            x_norm = np.asarray(x_norm, dtype=float).copy()
            cost_val = cost_fun(x_norm)
            last_iterate["x_norm"] = x_norm
            last_iterate["cost"] = cost_val
            iterates.append((cost_val, x_norm))
            # len(iterates)-1 is this iteration's number (0 was the start point above).
            self._append_start_cost(start_idx, len(iterates) - 1, cost_val)
            self._append_start_params(start_idx, len(iterates) - 1, x_norm)
            self._append_start_gradient(start_idx, len(iterates) - 1, grad_real_at(x_norm))
            # Keep the saved best-so-far (actual parameter values) current across all starts.
            self._update_running_best(cost_val, x_norm)
            if self.DEBUG:
                print(f'[multi_start_sp_minimize] rank {self.rank} start {start_idx}: '
                      f'cost = {cost_val:.6e}')
            if cost_val <= self.optimiser_options['cost_convergence']:
                raise StopIteration(f'Cost converged: {cost_val}')

        res = None
        try:
            res = minimize(cost_fun, np.asarray(x0_norm, dtype=float), method='L-BFGS-B',
                           bounds=bounds_norm, jac=cached_gradient_func, callback=callback)
        except StopIteration:
            pass

        if res is not None:
            final_x_norm = np.asarray(res.x, dtype=float)
            final_cost = float(res.fun)
        elif last_iterate["x_norm"] is not None:
            final_x_norm = last_iterate["x_norm"]
            final_cost = float(last_iterate["cost"])
        else:
            # L-BFGS-B stopped before the first accepted iteration; the start itself is the
            # best we have from this descent.
            final_x_norm = np.asarray(x0_norm, dtype=float)
            final_cost = float(init_cost)

        return {
            'start_idx': start_idx,
            'init_cost': float(init_cost),
            'final_cost': final_cost,
            'final_x_norm': final_x_norm,
            'num_iterations': max(len(iterates) - 1, 0),
            'iterates': iterates,
            'duration': time.perf_counter() - start_wall,
        }

    def run(self):
        """Run L-BFGS-B from every start, distributed over the MPI ranks."""
        comm = self.comm
        rank = self.rank
        num_procs = self.num_procs

        # Fresh running global best (updated and saved incrementally by _update_running_best as
        # the starts run), so a re-run on the same object isn't gated by the previous run's best.
        self.best_cost = np.inf
        self.best_param_vals = None

        # Live per-start streams: cost (multi_start_cost_history.csv), parameter values
        # (multi_start_param_vals_history.csv) and gradient (multi_start_gradient_history.csv), one
        # row per L-BFGS-B iteration so a GUI can plot a cost-, parameter- and gradient-vs-iteration
        # line per start *during* the run. output_dir
        # is set on rank 0 only (set_output_dir is rank-0-guarded, so it is None on every other
        # rank), but every rank streams the starts it runs, so broadcast the path first. Directory
        # creation stays on rank 0. If no output dir is configured at all (rank 0 also None) the
        # streams are skipped.
        self._stream_output_dir = comm.bcast(self.output_dir, root=0)
        # Start the streams fresh (header + empty). Rank 0 truncates before any rank writes a row;
        # the barrier makes that ordering safe. This is done here, at the very top before any
        # per-rank divergence, so every rank reaches the barrier together (a blocking collective
        # inside the start loop could hang with uneven start counts, hence the point-to-point
        # machinery there -- but this prelude is identical on every rank). Failing to prepare a
        # stream must not abort the run: the end-of-run csvs are the record of truth, these files
        # are only the live feed. See _append_start_cost / _append_start_params / issue #286.
        if rank == 0 and self._stream_output_dir is not None:
            try:
                cost_path = os.path.join(self._stream_output_dir, 'multi_start_cost_history.csv')
                with open(cost_path, 'w') as f:
                    f.write('start_idx, iteration, cost\n')
                param_path = os.path.join(self._stream_output_dir,
                                          'multi_start_param_vals_history.csv')
                with open(param_path, 'w') as f:
                    f.write('start_idx, iteration, ' + ', '.join(self._param_labels()) + '\n')
                gradient_path = os.path.join(self._stream_output_dir,
                                             'multi_start_gradient_history.csv')
                with open(gradient_path, 'w') as f:
                    f.write('start_idx, iteration, ' + ', '.join(self._param_labels()) + '\n')
            except OSError as exc:
                print(f'warning: could not initialise the multi_start live-history csvs: {exc}')
        comm.Barrier()

        cost_fun = self._make_cost_func()
        gradient_func = self._make_gradient_func(cost_fun)

        # Non-blocking global early stop. When a start meets the convergence threshold, that rank
        # tells every OTHER rank to stop via a point-to-point message; between starts each rank
        # checks (without ever blocking) whether such a message has arrived. Point-to-point and
        # non-blocking is what keeps this deadlock-free with uneven start counts -- a blocking
        # collective inside the loop would hang the instant two ranks had different numbers of
        # starts left to run.
        stop_tag = self._STOP_TAG
        i_signalled = False
        should_stop = False
        stop_send_requests = []
        num_stop_received = 0

        # Every rank must take part in the same collectives, so any failure is caught
        # locally and only turned into an exception after all ranks have agreed on it.
        local_results = []
        local_error = None
        loop_wall = 0.0
        try:
            starts = self._generate_starts()
            num_starts = starts.shape[0]
            cost_convergence = self.optimiser_options['cost_convergence']
            stop_on_convergence = self.optimiser_options['no_new_starts_on_convergence']

            param_mins_norm = self.param_norm_obj.normalise(self.param_mins)
            param_maxs_norm = self.param_norm_obj.normalise(self.param_maxs)
            bounds_norm = list(zip(param_mins_norm, param_maxs_norm))

            if rank == 0:
                grad_source = (f'{self.model_type} AD' if self.use_ad_gradient
                               else 'finite differences')
                print(f'Running multi-start L-BFGS-B: {num_starts} starts '
                      f'({self.optimiser_options["start_sampling"]} sampling) over '
                      f'{num_procs} rank(s), gradients from {grad_source}')

            # Static round-robin: rank r runs starts r, r+P, r+2P, ... No communication is needed
            # to agree who runs what. With num_starts >> num_procs the per-rank workloads even out
            # even though individual starts vary a lot in length -- which is exactly why parallel
            # multi-start only pays off for many starts (see the docs).
            my_start_indices = [s for s in range(num_starts) if s % num_procs == rank]

            loop_t0 = time.perf_counter()
            for start_idx in my_start_indices:
                # Has any other rank reached the threshold? Drain every pending stop message
                # without blocking. (Only relevant when stop_on_convergence is on; when it is
                # off no rank ever signals, so the probe simply always finds nothing.)
                if stop_on_convergence:
                    while comm.iprobe(source=MPI.ANY_SOURCE, tag=stop_tag):
                        comm.recv(source=MPI.ANY_SOURCE, tag=stop_tag)
                        num_stop_received += 1
                        should_stop = True
                    if should_stop:
                        break

                result = self._run_one_start(start_idx, starts[start_idx, :], cost_fun,
                                             gradient_func, bounds_norm)
                local_results.append(result)

                # This start met the threshold. If early stopping is on, tell every other rank to
                # stop launching new starts (once); isend is non-blocking, drained after the loop.
                # If it is off, keep going -- every start runs, so the basins can be mapped.
                if (stop_on_convergence and not i_signalled
                        and result['final_cost'] <= cost_convergence):
                    for other in range(num_procs):
                        if other != rank:
                            stop_send_requests.append(comm.isend(1, dest=other, tag=stop_tag))
                    i_signalled = True
                    should_stop = True  # stop this rank's own remaining starts too
            loop_wall = time.perf_counter() - loop_t0
        except Exception as e:
            local_error = {"rank": rank, "type": type(e).__name__, "message": str(e),
                           "traceback": traceback.format_exc()}

        # Collective 1: agree on failures, and exchange the stop-signal bookkeeping so the
        # non-blocking messages can be drained without leaking.
        status = comm.allgather({"error": local_error, "signalled": i_signalled,
                                 "loop_wall": loop_wall})

        # Drain the stop machinery. Each signalling rank sent one message to every OTHER rank, so
        # this rank must receive one per other signalling rank; both counts are known here, so
        # neither the receives nor the waits can block. Done even on the error path so that no MPI
        # message or request is left dangling.
        num_signalling_others = sum(1 for i, st in enumerate(status)
                                    if st["signalled"] and i != rank)
        while num_stop_received < num_signalling_others:
            comm.recv(source=MPI.ANY_SOURCE, tag=stop_tag)
            num_stop_received += 1
        if stop_send_requests:
            MPI.Request.Waitall(stop_send_requests)

        errors = [st["error"] for st in status if st["error"] is not None]
        if errors:
            first = errors[0]
            raise RuntimeError(
                f"multi-start L-BFGS-B failed on rank {first['rank']}\n"
                f"{first['type']}: {first['message']}\n{first['traceback']}"
            )

        # Collective 2: gather every start's result on rank 0.
        gathered = comm.gather(local_results, root=0)

        best = None
        # Everything rank 0 does below happens while the other ranks are already blocked in
        # the bcast at the end of this block. If rank 0 raises in here -- no results, a
        # read-only or full output directory in one of the _write_* calls, an empty `status`
        # in the max() -- it leaves the function and every other rank waits on that bcast
        # forever. The job hangs instead of failing, which under a scheduler burns the entire
        # wall-clock allocation with no diagnostic. Capture the failure and broadcast it
        # alongside the result so all ranks raise together, mirroring the all-ranks-agree
        # handling already used for per-start errors above.
        rank0_error = None
        if rank == 0:
            try:
                all_results = sorted([r for rank_results in gathered for r in rank_results],
                                     key=lambda r: r['start_idx'])
                if not all_results:
                    raise RuntimeError('multi-start L-BFGS-B produced no results')

                best_result = min(all_results, key=lambda r: r['final_cost'])
                best_param_vals = self.param_norm_obj.unnormalise(best_result['final_x_norm'])

                if self.output_dir is not None:
                    self._write_history(all_results)
                    self._write_start_summary(all_results)
                self._cluster_converged_starts(all_results)

                # Scaling bookkeeping. The serial cost is the sum of every start's own wall time; the
                # parallel cost is the slowest rank's loop time. Their ratio is the achieved speedup,
                # which approaches num_procs only when there are many more starts than ranks.
                durations = [r['duration'] for r in all_results]
                self.num_starts_run = len(all_results)
                self.starts_run_per_rank = [len(rank_results) for rank_results in gathered]
                self.serial_seconds = float(sum(durations))
                self.wall_seconds = max(st['loop_wall'] for st in status)
                self.speedup = (self.serial_seconds / self.wall_seconds
                                if self.wall_seconds > 0 else float('nan'))

                skipped_note = ('the rest were skipped after a start converged'
                                if self.optimiser_options['no_new_starts_on_convergence']
                                else 'no_new_starts_on_convergence is off, so all ran')
                print(f'Multi-start L-BFGS-B ran {len(all_results)} of '
                      f'{int(self.optimiser_options["num_starts"])} starts '
                      f'({skipped_note}); '
                      f'best cost {best_result["final_cost"]:.6e} came from start '
                      f'{best_result["start_idx"]}; '
                      f'speedup {self.speedup:.1f}x over {num_procs} rank(s)')
                print(f'  {self.num_converged} of {len(all_results)} starts converged '
                      f'(cost <= {self.optimiser_options["cost_convergence"]:g}), landing in '
                      f'{len(self.convergence_clusters)} distinct solution(s):')
                for i, cl in enumerate(self.convergence_clusters):
                    params_str = ' '.join(f'{v:.4g}' for v in cl['params'])
                    print(f'    solution {i}: {cl["count"]} start(s), cost {cl["best_cost"]:.3e}, '
                          f'params [{params_str}]')

                best = {
                    'param_vals': np.asarray(best_param_vals, dtype=float).flatten(),
                    'cost': float(best_result['final_cost']),
                }
            except Exception as exc:
                best = None
                rank0_error = {
                    'type': type(exc).__name__,
                    'message': str(exc),
                    'traceback': traceback.format_exc(),
                }

        # Collective 3: give every rank the winner -- or rank 0's failure, so that an error
        # here raises on every rank instead of stranding them all in this bcast.
        best, rank0_error = comm.bcast((best, rank0_error), root=0)
        if rank0_error is not None:
            raise RuntimeError(
                'multi-start L-BFGS-B failed while collecting results on rank 0: '
                f"{rank0_error['type']}: {rank0_error['message']}\n{rank0_error['traceback']}"
            )

        self.best_param_vals = best['param_vals']
        self.best_cost = best['cost']
        self.param_id_obj.set_best_param_vals(self.best_param_vals)

        if self.use_ad_gradient:
            self.init_gradient = np.asarray(
                self.param_id_obj.get_gradient(np.asarray(self.param_id_obj.param_init)),
                dtype=float).flatten()
            self.best_gradient = np.asarray(
                self.param_id_obj.get_gradient(self.best_param_vals), dtype=float).flatten()

        self._save_best_params()

    def _write_history(self, all_results):
        """Write the running-best cost/parameter history over the concatenated starts.

        The history csvs are read as a monotonically improving progress curve by the
        plotting code, so we record a row only when a start improves on the best cost seen
        so far, walking the starts in order.
        """
        cost_history_path = os.path.join(self.output_dir, 'best_cost_history.csv')
        param_history_path = os.path.join(self.output_dir, 'best_param_vals_history.csv')

        best_so_far = np.inf
        rows_cost = []
        rows_params = []
        for result in all_results:
            for cost_val, x_norm in result['iterates']:
                if cost_val < best_so_far:
                    best_so_far = cost_val
                    rows_cost.append([float(cost_val)])
                    rows_params.append(np.asarray(x_norm, dtype=float).flatten())

        if not rows_cost:
            return

        with open(cost_history_path, 'a') as file:
            np.savetxt(file, np.array(rows_cost), fmt='%1.9f', delimiter=', ')
        with open(param_history_path, 'a') as file:
            np.savetxt(file, np.array(rows_params), fmt='%.5e', delimiter=', ')

    def _write_start_summary(self, all_results):
        """One row per start, so the basins the starts fell into can be inspected."""
        from libcuflynx.parsers.PrimitiveParsers import param_entry_labels
        param_labels = param_entry_labels(self.param_id_info)

        summary_path = os.path.join(self.output_dir, 'multi_start_summary.csv')
        with open(summary_path, 'w') as file:
            writer = csv.writer(file)
            writer.writerow(['start_idx', 'init_cost', 'final_cost', 'num_iterations',
                             'duration_s'] +
                            [label.replace('/', ' ') for label in param_labels])
            for result in all_results:
                param_vals = self.param_norm_obj.unnormalise(result['final_x_norm'])
                writer.writerow(
                    [result['start_idx'], f'{result["init_cost"]:.9e}',
                     f'{result["final_cost"]:.9e}', result['num_iterations'],
                     f'{result.get("duration", float("nan")):.6f}'] +
                    [f'{val:.9e}' for val in np.asarray(param_vals, dtype=float).flatten()])

    def _cluster_converged_starts(self, all_results):
        """Group the converged starts by which solution they reached, and record how many landed
        in each.

        A start has "converged" if its final cost is at or below cost_convergence. Two converged
        starts are the same solution if every parameter agrees to within
        convergence_cluster_tol_frac of that parameter's range (max - min) -- so on a multi-modal
        problem the clusters are the distinct minima found, and their sizes say how the starts
        split between them. Sets self.num_converged and self.convergence_clusters (largest first)
        and writes multi_start_convergence_clusters.csv (unless output_dir is None).
        """
        cost_convergence = self.optimiser_options['cost_convergence']
        tol = self.optimiser_options['convergence_cluster_tol_frac'] * self.param_ranges

        converged = [r for r in all_results if r['final_cost'] <= cost_convergence]
        self.num_converged = len(converged)

        clusters = []  # each: {'params', 'best_cost', 'count', 'start_idxs'}
        for result in converged:
            params = np.asarray(self.param_norm_obj.unnormalise(result['final_x_norm']),
                                dtype=float).flatten()
            for cluster in clusters:
                if np.all(np.abs(params - cluster['params']) <= tol):
                    cluster['count'] += 1
                    cluster['start_idxs'].append(result['start_idx'])
                    if result['final_cost'] < cluster['best_cost']:
                        # keep the lowest-cost member as the cluster's representative point
                        cluster['params'] = params
                        cluster['best_cost'] = result['final_cost']
                    break
            else:
                clusters.append({'params': params, 'best_cost': result['final_cost'],
                                 'count': 1, 'start_idxs': [result['start_idx']]})

        clusters.sort(key=lambda c: c['count'], reverse=True)
        self.convergence_clusters = clusters

        from libcuflynx.parsers.PrimitiveParsers import param_entry_labels
        param_labels = param_entry_labels(self.param_id_info)
        if self.output_dir is None:
            return
        path = os.path.join(self.output_dir, 'multi_start_convergence_clusters.csv')
        with open(path, 'w') as file:
            writer = csv.writer(file)
            writer.writerow(['solution_idx', 'num_starts', 'best_cost'] +
                            [label.replace('/', ' ') for label in param_labels])
            for i, cluster in enumerate(clusters):
                writer.writerow([i, cluster['count'], f'{cluster["best_cost"]:.9e}'] +
                                [f'{v:.9e}' for v in cluster['params']])
