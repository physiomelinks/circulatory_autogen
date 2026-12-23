# Tests: files, markers, fixtures

Agent reference, linked from `CLAUDE.md`. Read the section you need.

## Testing (required for every change)

Add/extend tests in `tests/` for **every feature and bugfix**; a bugfix should include a test that fails before the fix.

| Test file | Covers |
|---|---|
| `test_solvers.py` | All four solver backends (markers: `solver`, `need_libopencor`) |
| `test_libopencor_solver.py` | `CVODE_libopencor` against `CVODE_myokit` (`need_libopencor`) |
| `test_progress_files.py` | `progress.json`: the writer, the ranks' reports, Sobol convergence and status files, the emulator training phase (`unit`) |
| `test_solver_comparison_benchmark.py` | `benchmarks/solver_comparison.py` on one tiny model |
| `test_autogeneration.py` | CSV → model generation (markers: `integration`, `slow`, `autogen_rank(idx)`) |
| `test_param_id.py` | Calibration across optimisers (`integration`, `slow`, `mpi`, `compare_optimisers`) |
| `test_sensitivity_analysis.py` | Sobol SA (`integration`, `mpi`) |
| `test_emulator_settings.py`, `test_emulator_solver_helper.py` | Emulator artefact, refusals and the cost-path seam, with a stub emulator (`unit`, no autoemulate) |
| `test_emulator_training.py` | Emulator training end-to-end (`integration`, `slow`, `mpi`; the real fit is `importorskip('autoemulate')`) |
| `test_external_simulation_helper.py`, `test_scipy_ode_example.py` | The user-supplied model type, end to end (`unit` for the contract checks; `integration`/`slow`/`mpi` for calibration, SA and local sensitivities). |
| `test_protocol_funcs.py`, `test_unit_conversion.py`, `test_solver_info_validation.py`, `test_casadi_conditionals.py` | Unit-level (`unit`) |
| `test_omex_analysis_pipeline.py` | OMEX/SED-ML pipeline (`integration`, `misc_task`) |
| `test_pde_definition.py`, `test_pde_fem.py`, `test_pde_cvode.py` | `libcuflynx.pde`: the PDE definition, its reference cases with exact solutions, the finite-difference and finite-element discretisers converging on them, and the generated C solver (`pde.cvode`, method of lines with CVODE) matching the discretised rates and converging too; it needs SUNDIALS with KLU (`SUNDIALS_DIR`). `test_pde_fem.py` needs dolfinx (conda only): run it from a venv made with `--system-site-packages` on a FEniCSx conda env, with libcuflynx's deps installed; it skips without dolfinx |

- Markers are declared in pyproject.toml (`--strict-markers` is on, so an unregistered marker fails the run). Notable: `slow`, `integration`, `unit`, `mpi`, `solver`, `need_libopencor` (auto-skips without libopencor), `compare_optimisers`, and the rank/task-coordination markers (`one_rank_task`, `autogen_rank`, `solver_task`, `misc_task`) used for MPI ordering.
- Under `mpiexec` only rank 0 prints pytest's report. Another rank's failures go to stderr as `[rank N] FAILED <test> (<phase>)` lines, followed by the traceback and `[rank N] pytest exit status N` (`tests/_rank_failures.py`, registered by the conftest). Look for them when a run shows rank 0 passing and another process exiting with code 1.
- **`manual`** is stronger than `slow`: those tests are **not collected at all** without `--run-manual`, so they run neither in CI nor in a default local run. It is for a test that is too expensive to justify on every run *and* has a faster stand-in — the notebook execution tests in `tests/interactive_tests/` (1800 s timeouts, run with the `python_path.sh` interpreter) and the full-model UQ posterior-recovery tests in `test_UQ.py` (~80 min; the bimodal one alone took 56 on CI) versus `test_uq_on_emulator.py`, which makes the same assertions through an emulator in ~5. Reach for `manual` only with that pairing; a slow test with no cheaper equivalent should stay `slow` and keep running.
- Fixtures in `tests/conftest.py`: `base_user_inputs`, `resources_dir`, `temp_output_dir`, `temp_generated_models_dir`, `mpi_comm`.
- Test models (module arrays, parameters, obs_data, CellML) live in `tests/test_inputs/resources/`, which the `resources_dir` fixture returns; reuse them, and put new ones there. The repo's `resources/` holds the 3compartment example the tutorial and `cuflynx-init` use, and four study files physiome-modules has no model for yet (`aortic_bif_hybrid_V2_*`, `cvs_model_with_arm_extra_parameters.json`, `pulmonary_lobe_imped-{pre,post}PEA_obs_data.json`); they move there when it does.
