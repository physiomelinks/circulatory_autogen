"""Optimiser benchmark definitions, shared by the pytest tests and the standalone runner.

Each benchmark builds an OptimiserComparison, runs a set of methods, and returns a
``BenchmarkResult`` (a plain data structure of costs / runtimes / parameter errors). The
pytest tests wrap ``run_*`` with ``assert_*`` for regression; ``run_benchmarks.py`` formats
the same ``BenchmarkResult``s into the documentation.

Keeping the run logic here (not in the tests) is what lets the fast FitzHugh-Nagumo benchmark
stay a normal test AND be invoked from the benchmark runner without duplicating the setup.
"""
import json
import os

import numpy as np

from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from benchmarks.compare_optimisers import OptimiserComparison
from benchmarks.docs_results import BenchmarkResult, BenchmarkRow
from benchmarks.registry import BENCHMARK_CI


def max_relative_param_err(params, true_params):
    """Largest RELATIVE deviation of a recovered parameter from its true value.

    Relative, not absolute, and uniformly so across every benchmark: parameters within a single
    model routinely span orders of magnitude (3compartment's run from ~8e-4 to ~3.7e8, Teusink's
    v_max values from 226 to 1185), so an absolute maximum reports only the largest parameter and
    says nothing about the rest. It also makes the column comparable between benchmarks, which an
    absolute error is not -- a 0.01 on FitzHugh-Nagumo and a 0.01 on 3compartment would otherwise
    describe completely different qualities of fit.
    """
    params = np.asarray(params, dtype=float)
    true_params = np.asarray(true_params, dtype=float)
    return float(np.max(np.abs((params - true_params) / true_params)))


# FitzHugh-Nagumo ground-truth parameters (a, b, c) the obs data was generated at.
FHN_TRUE_PARAMS = np.array([0.2, 0.2, 3.0])
FHN_PARAM_LABELS = ['a', 'b', 'c']


def aadc_license_available():
    """Whether AADC is installed AND licensed, reusing the test suite's check.

    The check must precede ``import mpi4py.MPI`` (importing MPI first breaks AADC's licence
    validation), which ``tests.conftest`` already handles at import time; we defer to it and
    fall back to False if it (or AADC) is unavailable.
    """
    try:
        from tests.conftest import AADC_LICENSE_AVAILABLE
        return bool(AADC_LICENSE_AVAILABLE)
    except Exception:
        return False


# ----------------------------------------------------------------------------------------
# FitzHugh-Nagumo (fast, non-stiff, multi-modal) -- runs in CI
# ----------------------------------------------------------------------------------------

def fitzhugh_nagumo_config(base_config, resources_dir, output_dir, generated_models_dir,
                           param_id_method):
    config = dict(base_config)
    config.update({
        'file_prefix': 'FitzHugh_Nagumo',
        'input_param_file': 'FitzHugh_Nagumo_parameters.json',
        'params_for_id_file': 'FitzHugh_Nagumo_params_for_id.json',
        'model_type': 'casadi_python',
        'solver': 'casadi_integrator',
        'param_id_method': param_id_method,
        'do_ad': True,
        'pre_time': 0.0,
        'sim_time': 60.0,
        'dt': 0.2,
        'DEBUG': False,
        'do_uq': False,
        'plot_predictions': False,
        'do_ia': False,
        'solver_info': {
            'max_step_size': 0.01,
            'max_num_steps': 20000,
            'method': 'cvodes',
        },
        'param_id_obs_path': os.path.join(resources_dir, 'FitzHugh_Nagumo_obs_data.json'),
        'param_id_output_dir': output_dir,
        'generated_models_dir': generated_models_dir,
    })
    return config


def run_fitzhugh_nagumo(base_config, resources_dir, output_dir, generated_models_dir,
                        mpi_comm, num_calls=30000, num_starts=16, include_aadc=None):
    """Run the FitzHugh-Nagumo optimiser comparison and return a BenchmarkResult.

    Compares GA / CMA-ES against multi-start L-BFGS-B driven by finite differences, CasADi AD,
    Myokit CVODES FSA, and (if licensed) AADC AD. Non-stiff, so every gradient backend works.
    """
    if include_aadc is None:
        include_aadc = aadc_license_available()
    rank = mpi_comm.Get_rank()

    casadi_models = os.path.join(generated_models_dir, 'casadi')
    aadc_models = os.path.join(generated_models_dir, 'aadc')
    fsa_models = os.path.join(generated_models_dir, 'fsa')

    config = fitzhugh_nagumo_config(base_config, resources_dir, output_dir,
                                    casadi_models, 'genetic_algorithm')
    config['optimiser_options'] = {
        'cost_convergence': 1e-4,
        'max_patience': 500,
        'num_starts': num_starts, 'start_sampling': 'sobol', 'seed': 0,
        # Run every start regardless of convergence so the same work is done at every core count
        # -- a fair parallel-scaling comparison (and a core-independent best cost).
        'no_new_starts_on_convergence': False,
    }

    multi_start_casadi = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'casadi_python', 'solver': 'casadi_integrator', 'do_ad': True,
        'generated_models_dir': casadi_models,
    }
    multi_start_fd = dict(multi_start_casadi, do_ad=False)
    multi_start_aadc = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'aadc_python', 'solver': 'aadc_semi_implicit',
        'solver_info': {'method': 'rk4'}, 'dt': 0.02, 'do_ad': True,
        'generated_models_dir': aadc_models,
    }
    multi_start_fsa = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'do_ad': True,
        'solver_info': {'rtol': 1e-9, 'atol': 1e-9},
        'generated_models_dir': fsa_models,
    }

    extra = {
        'multi_start (CasADi AD)': multi_start_casadi,
        'multi_start (Myokit FSA)': multi_start_fsa,
        'multi_start (FD)': multi_start_fd,
    }
    methods = ['genetic_algorithm', 'CMA-ES', 'multi_start (FD)',
               'multi_start (CasADi AD)', 'multi_start (Myokit FSA)']
    if include_aadc:
        extra['multi_start (AADC AD)'] = multi_start_aadc
        methods.append('multi_start (AADC AD)')

    if rank == 0:
        casadi_cfg = config.copy(); casadi_cfg.update(multi_start_casadi)
        assert generate_with_new_architecture(False, casadi_cfg), \
            'CasADi model generation should succeed for FitzHugh-Nagumo'
        fsa_cfg = config.copy(); fsa_cfg.update(multi_start_fsa)
        assert generate_with_new_architecture(False, fsa_cfg), \
            'FSA (cellml) model generation should succeed for FitzHugh-Nagumo'
        if include_aadc:
            aadc_cfg = config.copy(); aadc_cfg.update(multi_start_aadc)
            assert generate_with_new_architecture(False, aadc_cfg), \
                'AADC model generation should succeed for FitzHugh-Nagumo'
    mpi_comm.Barrier()

    comparison = OptimiserComparison(config, methods=methods, num_calls=num_calls,
                                     extra_method_configs=extra)
    for method in methods:
        assert comparison.run_method(method) is not False, f'{method} optimisation should succeed'

    result = BenchmarkResult(
        name='fitzhugh_nagumo',
        title='FitzHugh-Nagumo (non-stiff, multi-modal)',
        description=('Gradient-free global searches (genetic algorithm, CMA-ES) vs multi-start '
                     'L-BFGS-B driven by four gradient sources. Holding the optimiser fixed and '
                     'varying only the gradient isolates what the gradient buys.'),
        env_note=(f'{mpi_comm.Get_size()} MPI rank(s); {num_calls} cost evaluations for the '
                  f'population methods; {num_starts} starts for multi-start'),
        true_params=list(FHN_TRUE_PARAMS), param_labels=FHN_PARAM_LABELS)
    if rank == 0:
        for method in methods:
            params = np.asarray(comparison.results[method]['params'], dtype=float)
            result.rows.append(BenchmarkRow(
                method=method,
                cost=float(comparison.results[method]['cost']),
                time_s=float(comparison.runtimes[method]),
                param_err=max_relative_param_err(params, FHN_TRUE_PARAMS),
                params=[float(p) for p in params],
                # What the run actually did, so a reader can tell a genuine fast
                # convergence from a search that gave up (#344). None when the optimiser
                # does not track one -- the multi-start variants do not.
                evals=comparison.load_eval_count(comparison.get_output_dir(method))))
        if not include_aadc:
            result.rows.append(BenchmarkRow(
                method='multi_start (AADC AD)',
                skipped_reason='no Matlogica licence in this environment'))
    result._comparison = comparison  # for assertions
    return result


def assert_fitzhugh_nagumo(result, mpi_comm):
    """Regression assertions for the FitzHugh-Nagumo benchmark (rank 0 only)."""
    if mpi_comm.Get_rank() != 0:
        mpi_comm.Barrier()
        return
    ran = [r for r in result.rows if r.skipped_reason is None]
    costs = {r.method: r.cost for r in ran}
    times = {r.method: r.time_s for r in ran}
    params = {r.method: np.asarray(r.params, dtype=float) for r in ran}

    for r in ran:
        assert np.isfinite(r.cost) and r.cost >= 0, \
            f'{r.method} produced a non-finite or negative cost: {r.cost}'

    multi_start_methods = [m for m in costs if m.startswith('multi_start')]
    for method in multi_start_methods:
        assert costs[method] < costs['genetic_algorithm'], (
            f'expected {method} ({costs[method]:.3e}) to beat the genetic algorithm '
            f'({costs["genetic_algorithm"]:.3e})')
        assert costs[method] < costs['CMA-ES'], (
            f'expected {method} ({costs[method]:.3e}) to beat CMA-ES ({costs["CMA-ES"]:.3e})')
        np.testing.assert_allclose(params[method], FHN_TRUE_PARAMS, atol=0.02,
                                   err_msg=f'{method} did not recover the true parameters')

    for method in multi_start_methods:
        if 'AD' in method:
            np.testing.assert_allclose(
                params[method], params['multi_start (FD)'], atol=0.02,
                err_msg=f'{method} converged somewhere different from the FD variant')
    # Only AADC's compiled AD is asserted faster than FD. With three parameters an FD gradient is
    # three extra (jit-compiled) simulations, while a CasADi AD gradient re-solves the trajectory
    # once per parameter (#907), so the two are close and either can win.
    if 'multi_start (AADC AD)' in times:
        method = 'multi_start (AADC AD)'
        assert times[method] < times['multi_start (FD)'], (
            f'expected {method} ({times[method]:.0f}s) to beat finite differences '
            f'({times["multi_start (FD)"]:.0f}s)')
    mpi_comm.Barrier()


# ----------------------------------------------------------------------------------------
# 3compartment (slow, STIFF, long pre_time) -- local only, NOT run in CI
# ----------------------------------------------------------------------------------------

# Ground-truth parameters the synthetic 3compartment obs data is generated at, by forward
# simulating the model. All four lie inside the identification bounds in
# 3compartment_params_for_id.json, as does the model's own q_lv_init default (1e-3 m3, in
# [2e-4, 1.5e-3]).
THREE_COMPARTMENT_TRUE_PARAMS = np.array([8.0e-4, 1.2028e-8, 3.66575e8, 1.0664e7])
THREE_COMPARTMENT_PARAM_LABELS = ['q_lv_init', 'C_ao', 'E_lv_A', 'E_lv_B']
THREE_COMPARTMENT_PARAM_NAMES = ['global/q_lv_init', 'aortic_root/C',
                                 'global/E_lv_A', 'global/E_lv_B']

# operation -> how to reduce a logged series to the scalar the obs data records.
_OBS_REDUCERS = {
    'mean': lambda y: float(np.mean(y)),
    'max': lambda y: float(np.max(y)),
    'min': lambda y: float(np.min(y)),
    'max_minus_min': lambda y: float(np.max(y) - np.min(y)),
}


def _write_three_compartment_synthetic_obs(config, model_path, template_path, out_path):
    """Forward simulate at THREE_COMPARTMENT_TRUE_PARAMS and write obs data with those values.

    Keeps the template's structure (variables, operations, weights, cost types) and only replaces
    each item's ``value``, so the cost function and its weighting are unchanged. ``std`` is scaled
    to preserve each item's std/value ratio, so the relative weighting between observables also
    survives -- an absolute std carried over onto a different value would silently re-weight the
    cost.

    Returns the ground-truth parameter vector actually used.
    """
    from libcuflynx.solver_wrappers import get_simulation_helper

    with open(template_path) as f:
        document = json.load(f)

    # generate_with_new_architecture() runs the config through the parser, which moves 'solver'
    # into solver_info -- so accept it from either place.
    solver_info = config.get('solver_info') or {}
    solver = config.get('solver') or solver_info.get('solver')
    sim = get_simulation_helper(
        model_path=model_path, model_type=config['model_type'], solver=solver,
        dt=config['dt'], sim_time=config['sim_time'], pre_time=config['pre_time'],
        solver_info=solver_info)
    sim.set_param_vals(THREE_COMPARTMENT_PARAM_NAMES, THREE_COMPARTMENT_TRUE_PARAMS)
    sim.reset_states()
    if not sim.run():
        raise RuntimeError('3compartment ground-truth simulation failed')

    out_items = []
    for item in document['data_items']:
        item = dict(item)
        operand = item['operands'][0]
        reducer = _OBS_REDUCERS.get(item['operation'])
        if reducer is None:
            raise RuntimeError(f"no reducer for obs operation {item['operation']!r}")
        y = np.asarray(sim.get_results([operand], flatten=True), dtype=float).ravel()
        new_value = reducer(y)
        old_value, old_std = float(item['value']), float(item['std'])
        item['value'] = new_value
        # preserve std as the same fraction of the value
        item['std'] = abs(new_value) * (old_std / abs(old_value)) if old_value else old_std
        out_items.append(item)
    sim.close_simulation()

    # the template's protocol_info and other keys stay; only the data_items' values change
    with open(out_path, 'w') as f:
        json.dump(dict(document, data_items=out_items), f, indent=2)
    return THREE_COMPARTMENT_TRUE_PARAMS


def three_compartment_config(base_config, resources_dir, output_dir, generated_models_dir,
                             obs_path=None):
    config = dict(base_config)
    config.update({
        'file_prefix': '3compartment',
        'input_param_file': '3compartment_parameters.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'pre_time': 20,
        'sim_time': 2,
        'dt': 0.01,
        # DEBUG must stay False for benchmarks: DEBUG shrinks the genetic-algorithm population
        # (744 -> 28), which -- at a fixed cost budget -- changes how many generations it gets and
        # biases the optimiser comparison. Benchmark settings go in optimiser_options, not the
        # DEBUG-gated debug_optimiser_options.
        'DEBUG': False,
        'do_uq': False,
        'plot_predictions': False,
        'do_ia': False,
        'solver_info': {'MaximumStep': 0.001},
        'param_id_obs_path': obs_path or os.path.join(resources_dir, '3compartment_obs_data.json'),
        'param_id_output_dir': output_dir,
        'generated_models_dir': generated_models_dir,
        'optimiser_options': {'max_patience': 500,
                              'num_starts': 16, 'start_sampling': 'sobol', 'seed': 0,
                              # all starts run at every core count -- fair scaling comparison
                              'no_new_starts_on_convergence': False},
    })
    return config


def run_three_compartment(base_config, resources_dir, output_dir, generated_models_dir,
                          mpi_comm, num_calls=20000):
    """Run the STIFF 3compartment optimiser comparison and return a BenchmarkResult.

    GA / CMA-ES vs multi-start L-BFGS-B with the two stiff-capable gradient backends (Myokit
    CVODES FSA, CasADi bdf). AADC is not run -- its fixed-step tape integrators are
    inaccurate/unstable on a stiff model -- and is recorded as a skipped row.
    """
    rank = mpi_comm.Get_rank()
    casadi_models = os.path.join(generated_models_dir, 'casadi')
    # GA/CMA-ES (base config) and the FSA variant are all cellml + CVODE_myokit, so they
    # share one generated Myokit model. (The CasADi bdf variant needs its own casadi_python
    # model.) Every method's generated_models_dir must point at a model that actually gets
    # generated below, or that method fails at load with FileNotFoundError.
    myokit_models = os.path.join(generated_models_dir, 'myokit')

    synthetic_obs_path = os.path.join(output_dir, '3compartment_synthetic_obs_data.json')
    config = three_compartment_config(base_config, resources_dir, output_dir, myokit_models)

    multi_start_fsa = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'do_ad': True,
        'solver_info': {'MaximumStep': 0.005,
                        'rtol': 1e-9, 'atol': 1e-9},
        'generated_models_dir': myokit_models,
    }
    multi_start_casadi = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'casadi_python', 'solver': 'casadi_integrator', 'do_ad': True,
        'solver_info': {'max_step_size': 0.001, 'max_num_steps': 50000, 'method': 'bdf'},
        'generated_models_dir': casadi_models,
    }
    extra = {
        'multi_start (Myokit FSA)': multi_start_fsa,
        'multi_start (CasADi bdf)': multi_start_casadi,
    }
    # AADC is left off this benchmark: its tape cost can only represent observables whose
    # operand is a *state* with a reimplemented operation (max/min/mean). On 3compartment 4 of
    # the 6 observables -- the aortic_root/u features (an algebraic variable, not a state) and
    # heart/q_lv's max_minus_min -- are dropped from the tape, so AADC would minimise a reduced
    # 2-of-6-observable cost rather than the same cost the other methods use. The on-tape
    # damping fix made the gradient exact for the observables it *can* tape, but full-cost
    # parity needs the algebraic variables recomputed on the tape and max_minus_min supported
    # (tracked upstream, issue #258). Until then AADC is not comparable here.
    skipped = {
        'multi_start (AADC AD)':
            "AADC's tape cost covers only state-operand observables with a reimplemented op "
            "(max/min/mean); 3compartment's algebraic-variable observables (aortic_root/u) and "
            "its max_minus_min are dropped, so AADC would optimise a reduced cost, not the full "
            "one -- excluded until it can replicate the same cost (upstream issue #258)",
    }

    if rank == 0:
        # Base cellml (Myokit) model, used by GA / CMA-ES and the FSA multi-start.
        assert generate_with_new_architecture(False, config), \
            'Myokit (cellml) model generation should succeed for 3compartment'
        casadi_cfg = config.copy(); casadi_cfg.update(multi_start_casadi)
        assert generate_with_new_architecture(False, casadi_cfg), \
            'CasADi bdf model generation should succeed for 3compartment'
        # Ground truth by forward simulation: the shipped obs data is a set of hand-picked
        # physiological targets with no known parameter vector behind it, so a parameter error
        # cannot be reported against it. Simulating at a known parameter vector and recording the
        # resulting observables gives a benchmark where recovery error is meaningful.
        _write_three_compartment_synthetic_obs(
            config, os.path.join(myokit_models, '3compartment', '3compartment.cellml'),
            os.path.join(resources_dir, '3compartment_obs_data.json'), synthetic_obs_path)
    mpi_comm.Barrier()
    config['param_id_obs_path'] = synthetic_obs_path
    for _cfg in (multi_start_fsa, multi_start_casadi):
        _cfg['param_id_obs_path'] = synthetic_obs_path

    methods = ['genetic_algorithm', 'CMA-ES',
               'multi_start (Myokit FSA)', 'multi_start (CasADi bdf)']
    comparison = OptimiserComparison(config, methods=methods, num_calls=num_calls,
                                     extra_method_configs=extra)
    for method in methods:
        assert comparison.run_method(method) is not False, f'{method} optimisation should succeed'

    result = BenchmarkResult(
        name='three_compartment',
        title='3compartment cardiovascular (stiff, 20 s warmup)',
        description=('Gradient-free global searches vs multi-start L-BFGS-B with the two '
                     'stiff-capable gradient backends. AADC is not run on this stiff model. '
                     'Observations are synthetic, generated by forward simulating at a known '
                     'parameter vector, so parameter recovery is measurable; the reported error '
                     'is the max relative deviation, as for every benchmark.'),
        env_note=f'{mpi_comm.Get_size()} MPI rank(s); pre_time=20 s; 16 starts for multi-start',
        true_params=list(THREE_COMPARTMENT_TRUE_PARAMS),
        param_labels=THREE_COMPARTMENT_PARAM_LABELS)
    if rank == 0:
        for method in methods:
            params = np.asarray(comparison.results[method]['params'], dtype=float)
            result.rows.append(BenchmarkRow(
                method=method,
                cost=float(comparison.results[method]['cost']),
                time_s=float(comparison.runtimes[method]),
                param_err=max_relative_param_err(params, THREE_COMPARTMENT_TRUE_PARAMS),
                params=[float(p) for p in params],
                # What the run actually did, so a reader can tell a genuine fast
                # convergence from a search that gave up (#344). None when the optimiser
                # does not track one -- the multi-start variants do not.
                evals=comparison.load_eval_count(comparison.get_output_dir(method))))
        for method, reason in skipped.items():
            result.rows.append(BenchmarkRow(method=method, skipped_reason=reason))
    result._comparison = comparison
    return result


def assert_three_compartment(result, mpi_comm):
    """Regression assertions for the 3compartment benchmark (rank 0 only)."""
    if mpi_comm.Get_rank() != 0:
        mpi_comm.Barrier()
        return
    ran = [r for r in result.rows if r.skipped_reason is None]
    costs = {r.method: r.cost for r in ran}
    for r in ran:
        assert np.isfinite(r.cost) and r.cost >= 0, \
            f'{r.method} produced a non-finite or negative cost: {r.cost}'
    best_pop = min(costs['genetic_algorithm'], costs['CMA-ES'])
    for method in ('multi_start (Myokit FSA)', 'multi_start (CasADi bdf)'):
        assert costs[method] <= best_pop * 5.0 + 1e-9, (
            f"{method} cost {costs[method]:.3e} is far worse than the best population method "
            f"{best_pop:.3e}")
    mpi_comm.Barrier()


# ----------------------------------------------------------------------------------------
# Goodwin oscillator -- an EXTERNAL CellML model (Goodwin 1965) taken straight from the
# Physiome Model Repository, not generated from CA's CSV module arrays. Demonstrates that the
# benchmarks (and CA's calibration) can consume any valid CellML placed at the expected path.
# Non-stiff, oscillatory -> multimodal (a wrong rate constant puts the oscillation out of phase
# with the data, the same trap FitzHugh-Nagumo has). Runs in CI (Myokit).
# ----------------------------------------------------------------------------------------

# Ground-truth parameters the synthetic obs data was generated at (the model's own PMR values).
GOODWIN_TRUE_PARAMS = np.array([72.0, 2.0, 36.0])
GOODWIN_PARAM_LABELS = ['a_i', 'b_i', 'A_i']
#: the CellML variables (component Xi) of GOODWIN_TRUE_PARAMS
GOODWIN_CELLML_NAMES = ['ai', 'bi', 'Ai']
#: where CMA-ES starts: 1.25 x the truth, inside the bounds of Goodwin_params_for_id.json. CMA-ES
#: starts at the model's own values, which are the truth, and scores its start, so a run from
#: there converges at once and tests nothing.
GOODWIN_CMAES_START = 1.25 * GOODWIN_TRUE_PARAMS


def _place_external_cellml_with_values(resources_dir, generated_models_dir, file_prefix, values):
    """_place_external_cellml, with the initial values of the named variables replaced:
    ``values`` is {variable name: value}, each name declared once in the file."""
    import re
    _place_external_cellml(resources_dir, generated_models_dir, file_prefix)
    path = os.path.join(generated_models_dir, file_prefix, f'{file_prefix}.cellml')
    with open(path) as f:
        text = f.read()
    for name, value in values.items():
        text, count = re.subn(rf'initial_value="[^"]*"(\s+name="{re.escape(name)}")',
                              rf'initial_value="{float(value)!r}"\1', text)
        if count != 1:
            raise ValueError(f'{path} declares variable "{name}" with an initial value {count} '
                             f'times; expected once.')
    with open(path, 'w') as f:
        f.write(text)


def _place_external_cellml(resources_dir, generated_models_dir, file_prefix):
    """Copy a committed external CellML from resources/ to the exact path CA's loader derives
    from file_prefix ({generated_models_dir}/{file_prefix}/{file_prefix}.cellml), so it is used
    in place of the CSV->CellML generation step."""
    import shutil
    dest_dir = os.path.join(generated_models_dir, file_prefix)
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copy(os.path.join(resources_dir, f'{file_prefix}.cellml'),
                os.path.join(dest_dir, f'{file_prefix}.cellml'))


def _generate_casadi_from_external_cellml(resources_dir, generated_models_dir, file_prefix):
    """Emit a casadi_python model from a committed external CellML, so the CasADi AD gradient can
    be used on a model CA did not generate from CSV module arrays.

    PythonGenerator consumes a CellML *file* (the CSV pipeline only exists to produce one), so an
    external model works here -- provided it satisfies the libCellML Analyser, which is far
    stricter than the non-strict parse the Myokit path uses. The vendored PMR files were sanitised
    for exactly that (see tests/test_inputs/resources/modifications.txt).
    """
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    dest_dir = os.path.join(generated_models_dir, file_prefix)
    _place_external_cellml(resources_dir, generated_models_dir, file_prefix)
    PythonGenerator(os.path.join(dest_dir, f'{file_prefix}.cellml'), output_dir=dest_dir,
                    module_name=file_prefix, human_readable=True,
                    casadi_compat=True, aadc_compat=False).generate()


def goodwin_config(base_config, resources_dir, output_dir, generated_models_dir, param_id_method):
    config = dict(base_config)
    config.update({
        'file_prefix': 'Goodwin',
        'input_param_file': 'Goodwin_parameters.json',  # unused: x0 comes from the CellML itself
        'params_for_id_file': 'Goodwin_params_for_id.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'param_id_method': param_id_method,
        'pre_time': 0.0,
        'sim_time': 40.0,
        'dt': 0.1,
        'DEBUG': False,
        'do_uq': False,
        'plot_predictions': False,
        'do_ia': False,
        'cost_type': 'gaussian_MLE',
        'solver_info': {'MaximumStep': 0.01,
                        'rtol': 1e-8, 'atol': 1e-8},
        'param_id_obs_path': os.path.join(resources_dir, 'Goodwin_obs_data.json'),
        'param_id_output_dir': output_dir,
        'generated_models_dir': generated_models_dir,
    })
    return config


def run_goodwin(base_config, resources_dir, output_dir, generated_models_dir,
                mpi_comm, num_calls=30000, num_starts=16):
    """Run the Goodwin-oscillator optimiser comparison and return a BenchmarkResult.

    Gradient-free global searches (GA, CMA-ES) vs multi-start L-BFGS-B driven by finite
    differences, Myokit CVODES forward sensitivity (FSA) and CasADi AD. CasADi AD works on this
    *external* CellML because the vendored file was sanitised to satisfy the libCellML Analyser
    (see tests/test_inputs/resources/modifications.txt), which lets PythonGenerator emit a casadi_python model.
    AADC is still not offered (its tape backend is a separate port).
    """
    rank = mpi_comm.Get_rank()
    models = os.path.join(generated_models_dir, 'goodwin')
    casadi_models = os.path.join(generated_models_dir, 'goodwin_casadi')
    cmaes_models = os.path.join(generated_models_dir, 'goodwin_cmaes_start')

    config = goodwin_config(base_config, resources_dir, output_dir, models, 'genetic_algorithm')
    config['optimiser_options'] = {
        'cost_convergence': 1e-6,
        'max_patience': 500,
        'num_starts': num_starts, 'start_sampling': 'sobol', 'seed': 0,
        # every start runs at every core count -- fair scaling comparison, core-independent cost.
        'no_new_starts_on_convergence': False,
    }

    multi_start_fd = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'do_ad': False,
        'generated_models_dir': models,
    }
    multi_start_fsa = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'do_ad': True,
        'solver_info': {'MaximumStep': 0.01,
                        'rtol': 1e-9, 'atol': 1e-9},
        'generated_models_dir': models,
    }
    # 'bdf' (not cvodes/idas) because only the symbolic fixed-step methods are AD-suitable --
    # the adjoint ones cannot produce a usable CasADi gradient (SOLVER_SCHEMA.ad_suitable_methods).
    multi_start_casadi = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'casadi_python', 'solver': 'casadi_integrator', 'do_ad': True,
        'solver_info': {'method': 'bdf', 'max_step_size': 0.01, 'max_num_steps': 200000},
        'generated_models_dir': casadi_models,
    }
    extra = {'multi_start (FD)': multi_start_fd, 'multi_start (Myokit FSA)': multi_start_fsa,
             'multi_start (CasADi AD)': multi_start_casadi}
    methods = ['genetic_algorithm', 'CMA-ES', 'multi_start (FD)', 'multi_start (Myokit FSA)',
               'multi_start (CasADi AD)']

    # Place the external PMR CellML where CA's loader expects it (no CSV generation step), emit
    # the casadi_python model beside it for the CasADi AD variant, and a copy starting at
    # GOODWIN_CMAES_START for CMA-ES, which starts at the model's values.
    if rank == 0:
        _place_external_cellml(resources_dir, models, 'Goodwin')
        _generate_casadi_from_external_cellml(resources_dir, casadi_models, 'Goodwin')
        _place_external_cellml_with_values(
            resources_dir, cmaes_models, 'Goodwin',
            dict(zip(GOODWIN_CELLML_NAMES, GOODWIN_CMAES_START)))
    mpi_comm.Barrier()

    comparison = OptimiserComparison(config, methods=methods, num_calls=num_calls,
                                     extra_method_configs=extra)
    comparison.method_configs['CMA-ES']['generated_models_dir'] = cmaes_models
    for method in methods:
        assert comparison.run_method(method) is not False, f'{method} optimisation should succeed'

    result = BenchmarkResult(
        name='goodwin',
        title='Goodwin oscillator (external PMR CellML, non-stiff, multimodal)',
        description=('Gradient-free global searches (genetic algorithm, CMA-ES) vs multi-start '
                     'L-BFGS-B (finite differences and Myokit CVODES FSA) recovering rate '
                     'constants of the Goodwin 1965 oscillator, taken directly from the Physiome '
                     'Model Repository as external CellML. Oscillatory dynamics make the '
                     'least-squares surface multimodal.'),
        env_note=(f'{mpi_comm.Get_size()} MPI rank(s); {num_calls} cost evaluations for the '
                  f'population methods; {num_starts} starts for multi-start'),
        true_params=list(GOODWIN_TRUE_PARAMS), param_labels=GOODWIN_PARAM_LABELS)
    if rank == 0:
        for method in methods:
            params = np.asarray(comparison.results[method]['params'], dtype=float)
            result.rows.append(BenchmarkRow(
                method=method,
                cost=float(comparison.results[method]['cost']),
                time_s=float(comparison.runtimes[method]),
                param_err=max_relative_param_err(params, GOODWIN_TRUE_PARAMS),
                params=[float(p) for p in params],
                # What the run actually did, so a reader can tell a genuine fast
                # convergence from a search that gave up (#344). None when the optimiser
                # does not track one -- the multi-start variants do not.
                evals=comparison.load_eval_count(comparison.get_output_dir(method))))
    result._comparison = comparison
    return result


def assert_goodwin(result, mpi_comm):
    """Regression assertions for the Goodwin benchmark (rank 0 only)."""
    if mpi_comm.Get_rank() != 0:
        mpi_comm.Barrier()
        return
    ran = [r for r in result.rows if r.skipped_reason is None]
    costs = {r.method: r.cost for r in ran}
    for r in ran:
        assert np.isfinite(r.cost) and r.cost >= 0, \
            f'{r.method} produced a non-finite or negative cost: {r.cost}'
    # The multi-start methods should reach the global basin, so they must not be beaten by the
    # gradient-free population methods (which get trapped in an out-of-phase local minimum).
    best_pop = min(costs['genetic_algorithm'], costs['CMA-ES'])
    for method in ('multi_start (FD)', 'multi_start (Myokit FSA)', 'multi_start (CasADi AD)'):
        assert costs[method] <= best_pop + 1e-9, (
            f"{method} cost {costs[method]:.3e} is worse than the best population method "
            f"{best_pop:.3e}")
    mpi_comm.Barrier()


# ----------------------------------------------------------------------------------------
# Teusink 2000 yeast glycolysis -- the "realistic model, many parameters" case. An EXTERNAL
# CellML model from the Physiome Model Repository (itself exported there from the BioModels
# SBML), and by far the most complex benchmark: 41 components / 238 variables / 14 coupled
# metabolite states / 90 constants, vs Goodwin's 2 states. Recovers four enzyme v_max values
# from metabolite time courses -- the classic glycolysis calibration problem. CI-safe (Myokit).
# ----------------------------------------------------------------------------------------

# Ground-truth v_max values the synthetic obs data was generated at (the model's published PMR
# values), in the order of Teusink_params_for_id.json.
TEUSINK_TRUE_PARAMS = np.array([226.452, 339.677, 1088.71, 1184.52])
TEUSINK_PARAM_LABELS = ['Vmax_GLK', 'Vmax_PGI', 'Vmax_PYK', 'Vmax_GAPDH_f']


def teusink_config(base_config, resources_dir, output_dir, generated_models_dir, param_id_method):
    config = dict(base_config)
    config.update({
        'file_prefix': 'Teusink',
        'input_param_file': 'Teusink_parameters.json',  # unused: x0 comes from the CellML itself
        'params_for_id_file': 'Teusink_params_for_id.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'param_id_method': param_id_method,
        'pre_time': 0.0,
        'sim_time': 5.0,
        'dt': 0.05,
        'DEBUG': False,
        'do_uq': False,
        'plot_predictions': False,
        'do_ia': False,
        'cost_type': 'gaussian_MLE',
        # Tight tolerances: the same settings the synthetic obs data was generated with, so the
        # true parameters really are the global minimum. Glycolysis goes stiff for some parameter
        # combinations in the search box, so allow plenty of internal steps -- the few that still
        # fail return an infinite cost and the optimiser simply avoids that region.
        'solver_info': {'MaximumStep': 0.005,
                        'rtol': 1e-9, 'atol': 1e-9},
        'param_id_obs_path': os.path.join(resources_dir, 'Teusink_obs_data.json'),
        'param_id_output_dir': output_dir,
        'generated_models_dir': generated_models_dir,
    })
    return config


TEUSINK_BATCHED_METHODS = ['multi_start (FD, CVODES_batched_c)', 'multi_start (FD, BE_batched_c)']


def teusink_batched_method_configs(models):
    """The batched C solvers' Teusink variants: multi-start L-BFGS-B on finite differences, as
    'multi_start (FD)' on CVODE_myokit, so the rows compare the solvers. Neither offers FSA.

    Tolerances keep the FD gradients as clean as CVODE_myokit's: CVODES_batched_c at the Myokit
    variant's 1e-9; BE_batched_c (first order) at rtol 1e-6, which is within 1e-10 of Myokit on
    the observed metabolites, where its 1e-4 default is within 3e-7. ``threads`` stays 1, so the
    MPI rank count is the only parallel axis of the scaling study (Teusink is one block, so
    threads would not help). ``build_dir`` is shared: the first rank builds the C library under
    a lock and the others reuse it.
    """
    build_dir = os.path.join(models, 'batched_c_build')
    configs = {}
    for method, solver, tolerances in (
            (TEUSINK_BATCHED_METHODS[0], 'CVODES_batched_c', {'rtol': 1e-9, 'atol': 1e-9}),
            (TEUSINK_BATCHED_METHODS[1], 'BE_batched_c', {'rtol': 1e-6, 'atol': 1e-10})):
        configs[method] = {
            'param_id_method': 'multi_start_sp_minimize',
            'model_type': 'cellml', 'solver': solver, 'do_ad': False,
            'solver_info': {**tolerances, 'threads': 1, 'build_dir': build_dir},
            'generated_models_dir': models,
        }
    return configs


def run_teusink(base_config, resources_dir, output_dir, generated_models_dir,
                mpi_comm, num_calls=5000, num_starts=16):
    """Run the Teusink yeast-glycolysis optimiser comparison and return a BenchmarkResult.

    Gradient-free global searches (GA, CMA-ES) vs multi-start L-BFGS-B driven by finite
    differences and by Myokit CVODES forward sensitivity (FSA), and multi-start finite
    differences on the batched C solvers (teusink_batched_method_configs), so the parallel-scaling
    study times them across MPI ranks too.

    CasADi AD is *not* offered for Teusink even though the file was sanitised so PythonGenerator
    can emit a casadi_python model (see tests/test_inputs/resources/modifications.txt and run_goodwin, where CasADi
    AD does run). The reason is numerical: CasADi's AD-suitable integrators are fixed-step, and on
    this stiff 14-state metabolic system 'bdf' fails to converge (FastNewton error) and
    'semi_implicit_euler' produces NaN. Myokit's adaptive CVODES handles the stiffness, so FSA is
    the working analytic gradient here. AADC (fixed-step tape) is not offered for the same reason.

    Note on solver settings: MaximumStep is only a *cap* -- rtol/atol govern accuracy -- and
    relaxing it 100x (0.005 -> 0.5) does not speed FSA up (37 -> 39 s over 4 starts, unchanged
    cost). FSA's cost here is intrinsic: a 14-state + 14x4-sensitivity augmented system.
    """
    rank = mpi_comm.Get_rank()
    models = os.path.join(generated_models_dir, 'teusink')

    config = teusink_config(base_config, resources_dir, output_dir, models, 'genetic_algorithm')
    config['optimiser_options'] = {
        'cost_convergence': 1e-8,
        'max_patience': 500,
        'num_starts': num_starts, 'start_sampling': 'sobol', 'seed': 0,
        # every start runs at every core count -- fair scaling comparison, core-independent cost.
        'no_new_starts_on_convergence': False,
        # A population sized for this evaluation budget (~180 generations at num_calls=5000)
        # instead of the 744-member production default, which would only get ~7 generations here
        # and leave the GA barely evolved. Configurable since the GA population landed in the
        # schema; DEBUG stays off.
        'num_elite': 4, 'num_survivors': 6, 'num_mutations_per_survivor': 2,
        'num_cross_breed': 10,
    }

    multi_start_fd = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'do_ad': False,
        'generated_models_dir': models,
    }
    multi_start_fsa = {
        'param_id_method': 'multi_start_sp_minimize',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'do_ad': True,
        'generated_models_dir': models,
    }
    extra = {'multi_start (FD)': multi_start_fd, 'multi_start (Myokit FSA)': multi_start_fsa,
             **teusink_batched_method_configs(models)}
    methods = ['genetic_algorithm', 'CMA-ES', 'multi_start (FD)', 'multi_start (Myokit FSA)',
               *TEUSINK_BATCHED_METHODS]

    # Place the external PMR CellML where CA's loader expects it (no CSV generation step).
    if rank == 0:
        _place_external_cellml(resources_dir, models, 'Teusink')
    mpi_comm.Barrier()

    comparison = OptimiserComparison(config, methods=methods, num_calls=num_calls,
                                     extra_method_configs=extra)
    for method in methods:
        assert comparison.run_method(method) is not False, f'{method} optimisation should succeed'

    result = BenchmarkResult(
        name='teusink',
        title='Teusink 2000 yeast glycolysis (external PMR CellML, 14 states, stiff regions)',
        description=('The realistic, many-parameter case: recover four enzyme v_max values from '
                     'metabolite time courses of the Teusink 2000 glycolysis model, taken from '
                     'the Physiome Model Repository as external CellML (originally a BioModels '
                     'SBML export). 14 coupled metabolite states and 90 constants, with stiff '
                     'regions in the search box -- a much harder calibration than the small '
                     'oscillator benchmarks. Multi-start finite differences also run on the '
                     'batched C solvers (CVODES_batched_c, BE_batched_c).'),
        env_note=(f'{mpi_comm.Get_size()} MPI rank(s); {num_calls} cost evaluations for the '
                  f'population methods; {num_starts} starts for multi-start'),
        true_params=list(TEUSINK_TRUE_PARAMS), param_labels=TEUSINK_PARAM_LABELS)
    if rank == 0:
        for method in methods:
            params = np.asarray(comparison.results[method]['params'], dtype=float)
            result.rows.append(BenchmarkRow(
                method=method,
                cost=float(comparison.results[method]['cost']),
                time_s=float(comparison.runtimes[method]),
                param_err=max_relative_param_err(params, TEUSINK_TRUE_PARAMS),
                params=[float(p) for p in params],
                # What the run actually did, so a reader can tell a genuine fast
                # convergence from a search that gave up (#344). None when the optimiser
                # does not track one -- the multi-start variants do not.
                evals=comparison.load_eval_count(comparison.get_output_dir(method))))
    result._comparison = comparison
    return result


def assert_teusink(result, mpi_comm):
    """Regression assertions for the Teusink benchmark (rank 0 only)."""
    if mpi_comm.Get_rank() != 0:
        mpi_comm.Barrier()
        return
    ran = [r for r in result.rows if r.skipped_reason is None]
    costs = {r.method: r.cost for r in ran}
    errs = {r.method: r.param_err for r in ran}
    for r in ran:
        assert np.isfinite(r.cost) and r.cost >= 0, \
            f'{r.method} produced a non-finite or negative cost: {r.cost}'
    # The gradient-based multi-starts should reach the true parameters on this smooth (if stiff)
    # problem, so they must not be beaten by the gradient-free population methods.
    best_pop = min(costs['genetic_algorithm'], costs['CMA-ES'])
    for method in ('multi_start (FD)', 'multi_start (Myokit FSA)', TEUSINK_BATCHED_METHODS[0]):
        assert costs[method] <= best_pop + 1e-9, (
            f"{method} cost {costs[method]:.3e} is worse than the best population method "
            f"{best_pop:.3e}")
    # BE_batched_c (first order, rtol 1e-6) cannot reproduce the CVODES-made data closer than its
    # tolerance, so its cost stops near 1e-6 (8.6e-7 measured) while it still recovers v_max.
    be = TEUSINK_BATCHED_METHODS[1]
    assert costs[be] < 1e-5, f"{be} cost {costs[be]:.3e} is above its tolerance floor"
    for method in ('multi_start (FD)', 'multi_start (Myokit FSA)', *TEUSINK_BATCHED_METHODS):
        assert errs[method] < 0.05, (
            f"{method} did not recover the v_max values (max relative error "
            f"{errs[method]:.3f})")
    mpi_comm.Barrier()


# Registry: which benchmarks run in which context. All current benchmarks run on Myokit/CasADi,
# so all are CI-enabled; the flag lets a benchmark too slow or too dependent for CI opt out.
BENCHMARKS = {
    'fitzhugh_nagumo': {'run': run_fitzhugh_nagumo, 'assert': assert_fitzhugh_nagumo,
                        'ci': BENCHMARK_CI['fitzhugh_nagumo']},
    'three_compartment': {'run': run_three_compartment, 'assert': assert_three_compartment,
                          'ci': BENCHMARK_CI['three_compartment']},
    'goodwin': {'run': run_goodwin, 'assert': assert_goodwin, 'ci': BENCHMARK_CI['goodwin']},
    'teusink': {'run': run_teusink, 'assert': assert_teusink, 'ci': BENCHMARK_CI['teusink']},
}
