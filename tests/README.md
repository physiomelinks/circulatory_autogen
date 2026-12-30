# Running Tests

This project uses pytest for testing, in a venv with `pip install -e ".[dev]"`. The `CVODE_libopencor` tests (marker `need_libopencor`) skip unless libOpenCOR is installed, which needs Python 3.12 or later.

## Quick Start

Run all tests using the provided script:

```bash
./run_pytest.sh
```

Run in parallel and verbose without the slow compare_optimisers (this is the fast way to test nearly everything)

```bash
./run_pytest.sh -n NUM_RANKS -v -s -m "not compare_optimisers"
```

This script automatically:
1. Reads the interpreter from `user_run_files/python_path.sh`
2. Installs pytest and related packages if needed
3. Runs pytest with that interpreter under `mpiexec`

## Running Specific Tests

You can pass any pytest arguments to the script:

```bash
# Run a specific test file
./run_pytest.sh tests/test_example.py

# Run a single test function across all parametrizations
./run_pytest.sh tests/test_solvers.py::test_all_solvers -v -s

# Run a single parametrized case
./run_pytest.sh "tests/test_solvers.py::test_all_solvers[3compartment-3compartment_parameters.json-0.1]" -v -s

# Run tests matching a pattern
./run_pytest.sh -k "test_name_pattern"

# Run with coverage
./run_pytest.sh --cov=src --cov-report=html

# Run only unit tests (skip slow/integration tests)
./run_pytest.sh -m "not slow and not integration"

# Run with verbose output
./run_pytest.sh -v

# Run in parallel
./run_pytest.sh -n NUM_RANKS 

# Run in parallel and verbose (this is the standard way to test everything)

./run_pytest.sh -n NUM_RANKS -v -s

# Run the optimiser-comparison benchmarks (moved to benchmarks/; see benchmarks/README.md)
./benchmarks/run_benchmarks.sh -n 8
# The fast FitzHugh-Nagumo comparison is also a test:
./run_pytest.sh -n 8 tests/test_param_id.py::test_compare_optimisers_on_fitzhugh_nagumo -v -s

# Or you can run all tests with a local python without the bash script as
pytest -v -s
```

The notebook execution tests (`tests/interactive_tests/test_interactive_tutorial_notebooks.py`,
up to 1800 s each, run with the `python_path.sh` interpreter) are marked `manual`: they are not
collected unless you pass `--run-manual`, e.g.
`./run_pytest.sh tests/interactive_tests/test_interactive_tutorial_notebooks.py --run-manual`.


## Manual Setup

If you prefer to run pytest manually, you can:

1. Source the interpreter path:
   ```bash
   source user_run_files/python_path.sh
   ```

2. Install pytest in that environment:
   ```bash
   ${python_path} -m pip install pytest pytest-cov pytest-mpi pytest-xdist
   ```

3. Run pytest:
   ```bash
   ${python_path} -m pytest
   ```

## Test Structure

The test suite includes:
- `test_autogeneration.py` - Autogeneration tests (marked as `integration` and `slow`)
- `test_param_id.py` - Parameter identification tests (marked as `integration`, `slow`, and `mpi`)
- `test_sensitivity_analysis.py` - Sensitivity analysis tests (marked as `integration`, `slow`, and `mpi`)
- `test_solvers.py` - Solver tests (marked as `integration` and `solver`); includes `test_all_solvers` which runs all supported backends on each model and compares outputs
- `conftest.py` - Shared fixtures and pytest configuration

All test files follow pytest conventions:
- Test files are named `test_*.py`
- Test functions are named `test_*` following the pattern `test_function_behavior()`
- Tests use parametrization to avoid repetition
- Tests use fixtures to eliminate side effects
- Tests are deterministic (random seeds are set automatically)
- Tests use proper assertions instead of print statements

Use pytest markers to categorize tests:
- `@pytest.mark.slow` - for slow-running tests
- `@pytest.mark.integration` - for integration tests
- `@pytest.mark.unit` - for unit tests
- `@pytest.mark.mpi` - for tests requiring MPI

## Running Specific Test Categories

```bash
# Run only fast tests (skip slow ones)
./run_pytest.sh -m "not slow"

# Run only unit tests
./run_pytest.sh -m "unit"

# Run only integration tests
./run_pytest.sh -m "integration"

# Skip MPI tests (if you don't have MPI set up)
./run_pytest.sh -m "not mpi"
```

## Fixtures

The `conftest.py` file provides:
- `project_root` - Returns the project root directory
- `configured_python_path` - The interpreter `user_run_files/python_path.sh` names, if it exists


## Solver matrix

`test_solver_matrix.py` runs every forward backend (CVODE_myokit, CVODE_libopencor, the batched
C solvers, CasADi cvodes, solve_ivp, AADC, `model_type: cpp` CVODE) against one converged
reference per model, on small, event and large models. The reference is CVODE_myokit at rtol
1e-11, checked against rtol 1e-10 before use (`_reference_solutions.py`), and cached as `.npz`
under `$CUFLYNX_TEST_CACHE` (default `tests/test_outputs/references/`). The gates are one table,
`TOLERANCES` in `_solver_metrics.py`. A pair a backend cannot run is listed in `EXCLUDED` with
its reason, and `test_every_solver_in_schema_has_a_matrix_row` fails when `SOLVER_SCHEMA` gains
a solver or method the matrix does not account for. `tests/data/references/Lotka_Volterra.npz`
is a committed golden reference that catches drift between Myokit or SUNDIALS releases.

## Required backends

`CUFLYNX_REQUIRED_BACKENDS=myokit,casadi,...` turns a test's skip into a failure when the skip
says one of those backends is missing (`_required_backends.py`). Each CI job sets it to what it
installs. The pytest header and the junit file list every backend's version, and warn when
Myokit's SUNDIALS was not built as Release.

## CI runs of a PR

A new push to a PR cancels the CI runs of its older commits (the `concurrency` group in
`tests.yml`). Runs on `master` and `devel` are never cancelled.

## Release checks

`tests/run_release_checks.sh` runs what CI cannot: AADC (it needs a Matlogica licence),
CVODE_libopencor, every main and MPI shard, the solver matrix and the tutorial notebooks, with
every backend required. Run it before tagging a release (CONTRIBUTING.md), in a venv with
`pip install -e ".[dev,aadc,uq,emulation,libopencor]"` and `SUNDIALS_DIR` set:

```
PYTHON=venv/bin/python tests/run_release_checks.sh          # every check, ~40 min
PYTHON=venv/bin/python tests/run_release_checks.sh aadc     # one check; --list names them
```

Each check is one pytest session under 10 minutes; it ends with a pass/fail table.
