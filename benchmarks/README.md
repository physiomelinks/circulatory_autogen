# Optimiser benchmarks

Wall-clock + accuracy comparisons of the parameter-identification optimisers (gradient-free
global search vs multi-start L-BFGS-B driven by different gradient backends).

## What's here

| File | Purpose |
|---|---|
| `benchmark_specs.py` | The benchmark definitions: `run_*` (execute a comparison → `BenchmarkResult`) and `assert_*` (regression checks). Shared by the tests and the runner. |
| `compare_optimisers.py` | `OptimiserComparison` — the harness that runs each method through `run_param_id` and collects costs/runtimes. |
| `docs_results.py` | Format `BenchmarkResult`s as Markdown and splice them into the docs. |
| `run_benchmarks.py` | CLI runner. |
| `run_benchmarks.sh` | Local wrapper: runs `run_benchmarks.py` under a Python venv + MPI (see *Interpreter* below). |
| `batched_solver_scaling.py` | Solver benchmark (no MPI): `BE_batched_c`, `CVODES_batched_c` and `CVODE_myokit` on colonies of 2 to 512 cells, 1 and 8 threads. See *Batched CellML solvers* below. |
| `cmaes_one_parameter.py` | Optimiser check (no MPI): nevergrad's CMA on a one-parameter bounded cost (it runs OnePlusOne there and can stall on the bounds) against the unused second variable `CMAESOptimiser` adds, an `arctan` bound and a scalar minimiser, over 200 seeds. |
| `casadi_coverage.py` | Coverage report (no MPI): every `tests/test_inputs/resources/` model on `CVODE_myokit` and on `casadi_python` + `casadi_integrator`/`cvodes` with `jit` off and on — whether it generates and simulates, wall times, and the worst state error against Myokit. `--abstol` sets casadi's absolute tolerance; `--model-file` adds a CellML file from elsewhere. |
| `resources/fermenter_colony/` | Its model: AdaptOrDeity's fermenter cell as a module library (licence and provenance in its README). |
| `solver_comparison.py` | Solver benchmark (no MPI): the same CellML models through Myokit, libOpenCOR and CasADi, whichever are installed, at equal settings. See *Comparing solvers* below. |

## Comparing solvers

`solver_comparison.py` runs the same CellML models through every installed backend, at the same
relative and absolute tolerance, maximum step and output grid, from the model's initial values:

| Backend | Solver | Needs |
|---|---|---|
| `myokit` | `CVODE_myokit` | nothing beyond libcuflynx |
| `libopencor` | `CVODE_libopencor` | `pip install "libcuflynx[libopencor]"` (Python 3.12+) |
| `casadi` / `casadi_jit` | `casadi_integrator`, method `cvodes`, JIT off / on | `pip install "libcuflynx[casadi]"` (and a C compiler for the JIT) |

A backend that is not installed is skipped with the reason, so a Myokit-only or libOpenCOR-only
install runs it too. For each model and backend it reports setup time (flattening and compiling
the model; for CasADi, generating its Python model first), the first run, the median of
`--repeats` (at least 3) further runs, CVODE's steps and right-hand-side evaluations where the
backend exposes them (Myokit), and the largest difference from the reference backend over every
state, relative to that state's largest magnitude.

```bash
python benchmarks/solver_comparison.py                                  # lotka_volterra, goodwin, 3compartment
python benchmarks/solver_comparison.py --models goodwin --backends libopencor
python benchmarks/solver_comparison.py --models '' --model-file my_model.cellml --sim-time 10
python benchmarks/solver_comparison.py --rtol 1e-8 --atol 1e-10 --max-step 1e-4 --reference libopencor
```

Results go to `benchmarks/_results/solver_comparison/` (`--out`) as JSON and a Markdown table.
They record which SUNDIALS library Myokit loaded (path and version, read from the process maps on
Linux, `unknown` elsewhere). **Myokit's timings depend on SUNDIALS being an optimised build**: one
built with CMake and no build type (`-O0`) makes Myokit 3-5x slower than a Release build, which
would flatter the other backends. Point `~/.config/myokit/myokit.ini` (`[sundials]`) at a Release build.

**Pin to one performance core.** The script pins the process (and its children) to one core
before timing (`--cpu N`; by default the core it starts on; `--no-pin` to disable) and records the
core and the CPU model in the output. On a hybrid CPU (performance and efficiency cores, e.g. an
i7-12700H) the same run is about 3x slower on an efficiency core, so unpinned timings scatter 2-3x
and ratios between backends are meaningless: pass a performance core (`lscpu -e` shows which have
the higher max MHz), and when comparing, repeat the runs alternating the backends rather than
running one backend's rounds after the other's, so drift (thermal, other jobs) hits both.

`tests/test_solver_comparison_benchmark.py` runs it on Lotka-Volterra; the `test-libopencor` CI job
runs it on all three models and adds the table to the job summary.

## Benchmarks

| Name | Model | Backend | Runs in CI? |
|---|---|---|---|
| `fitzhugh_nagumo` | FitzHugh-Nagumo (non-stiff, multi-modal) | Myokit | yes |
| `three_compartment` | 3compartment cardiovascular (stiff, 20 s warmup) | Myokit/CasADi | yes (slow, ~20+ min) |
| `goodwin` | Goodwin 1965 oscillator — **external CellML from the Physiome Model Repository** (non-stiff, multimodal) | Myokit | yes (fast) |
| `teusink` | Teusink 2000 yeast glycolysis — **external PMR CellML** (14 metabolite states, 90 constants, stiff regions); recovers 4 enzyme `v_max` values; multi-start FD also on `CVODES_batched_c` and `BE_batched_c` | Myokit, batched C | yes (fast) |

### External CellML models (Goodwin)

`goodwin` is the template for benchmarking an **arbitrary external CellML model** — here the
Goodwin 1965 oscillator taken straight from the [Physiome Model Repository](https://models.physiomeproject.org/exposure/b69b4d821f5b2996cda5f2b4a3e9ca8f)
(CellML 1.0; libCellML converts it to 2.0 on load). No CSV module array is generated: the
committed `tests/test_inputs/resources/Goodwin.cellml` is copied to the path CA's loader derives from `file_prefix`
(`{generated_models_dir}/Goodwin/Goodwin.cellml`), and calibration runs against
`tests/test_inputs/resources/Goodwin_obs_data.json` (synthetic data generated by simulating the model at its
published parameters) with `tests/test_inputs/resources/Goodwin_params_for_id.json`. Those parameters are the
model's own values, so CMA-ES, which starts there, runs on a copy whose three calibrated values
start at 1.25 x the truth (`GOODWIN_CMAES_START`). Only the gradient sources that
work on a plain loaded CellML apply — finite differences and Myokit CVODES FSA; the CasADi/AADC AD
backends need a CA-generated symbolic model and are not offered. To add another PMR model, drop its
`.cellml` + obs + params-for-id into `tests/test_inputs/resources/` and add a `run_*` spec the same way.

All the benchmarks run on Myokit/CasADi and all run in CI. AADC is
recorded as a skipped row on the 3compartment benchmark: its tape cost can only represent
observables whose operand is a state with a reimplemented op (max/min/mean), so 3compartment's
algebraic-variable observables (`aortic_root/u`) and its `max_minus_min` are dropped — AADC
would optimise a reduced cost, not the full one the other methods use. It stays off until it
can replicate the same cost (upstream issue #258).

The FitzHugh-Nagumo benchmark is also a normal pytest test
(`tests/test_param_id.py::test_compare_optimisers_on_fitzhugh_nagumo`) — the test and the
runner call the same `run_fitzhugh_nagumo` in `benchmark_specs.py`.

## Running

Everything, locally with MPI:

```bash
./benchmarks/run_benchmarks.sh                 # 1 MPI rank
./benchmarks/run_benchmarks.sh -n 8            # 8 MPI ranks
./benchmarks/run_benchmarks.sh --update-docs   # and splice results into the docs
```

### Interpreter

`run_benchmarks.sh` runs under a plain Python venv. It picks the interpreter in this order:
**`$BENCH_PYTHON`** (explicit override) → **`/venv/bin/python`** (the standard project venv) →
`python_path` in `user_run_files/python_path.sh`. Point it at your venv with either:

```bash
BENCH_PYTHON=/path/to/venv/bin/python ./benchmarks/run_benchmarks.sh --scaling
```

The venv needs the deps installed (`pip install -e ".[dev]"` plus `myokit` and `casadi`), and its
`mpi4py` must match the system `mpiexec`.

Or with any Python that has the deps installed (this is what CI does):

```bash
python benchmarks/run_benchmarks.py --set ci --update-docs
```

A single benchmark, with the regression assertions:

```bash
python benchmarks/run_benchmarks.py --benchmark fitzhugh_nagumo --assert
```

Options: `--set {all,ci}`, `--benchmark NAME`, `--update-docs`, `--assert`, `--num-calls N`.

## Parallel-scaling study (cores per column)

`--scaling` runs each benchmark once at each of several core counts and builds a table with one
**wall-clock column per core count** (default `1, 2, 4, 8`), so you can see how each optimiser
speeds up with cores.

For the ratio to mean throughput, every core count has to do the *same* work. Multi-start does by
construction: 16 starts with `no_new_starts_on_convergence: False`, so all of them run whatever
the rank count. The population methods (GA, CMA-ES) stop when they reach `cost_convergence`, so
their work is whatever the search happened to need — and while the search was unseeded that was a
fresh draw at every core count, which is how CMA-ES came to report a 22.8x speedup on 8 cores
(issue #344).

The benchmarks now pass a `seed`, which GA and CMA-ES honour. That makes a run repeatable at a
given core count, but it does **not** make CMA-ES rank-independent: it asks for one candidate
per rank, so the ask/tell interleaving still changes with the rank count. Measured: with a fixed
batch, 1/2/4 ranks draw the same candidates and 8 does not, because nevergrad also derives
internal settings from `num_workers`. Equal work across core counts needs the population
decoupled from the rank count, which has not been done.

So rather than assert equal work, each run records how many cost evaluations it actually
performed; the sweep prints them per core count and the table's env note says whether they
matched. **Read that note before reading a speedup** — if the counts differ, the ratio is not a
throughput measurement.

### `max_patience` is not commensurate between the optimisers

Worth knowing before you read any CMA-ES row. `max_patience` is a shared
`optimiser_options` key, but the two population methods count it in different units:

| optimiser | counts | `max_patience: 500` means |
|---|---|---|
| `genetic_algorithm` | generations | 500 × 744 = **372,000** evaluations |
| `CMA-ES` | evaluations | **500** evaluations |

A factor of 744 from one setting. On FitzHugh-Nagumo that stopped CMA-ES after 2,080 of
30,000 evaluations at `cost = 1.4e+02` and `max param err = 4.0` — a failed search that then
reads as a fast 24.5 s run in the table. The GA's limit, at 372,000, never binds at any
budget used here.

`compare_optimisers.py` compensates by giving CMA-ES a patience equal to the evaluation
budget, so both run until they converge or spend it. **The library behaviour is unchanged** —
a study that sets `max_patience` for CMA-ES is still setting it in evaluations. Making the
units consistent, or renaming one of them, is a change to the optimisers rather than the
benchmarks and has not been made.

The best cost is core-independent when the work is equal (reported once) and the per-core columns
are then pure wall-clock:

```bash
./benchmarks/run_benchmarks.sh --scaling                       # 1,2,4,8 cores, all benchmarks
./benchmarks/run_benchmarks.sh --scaling --update-docs         # and splice tables into the docs
./benchmarks/run_benchmarks.sh --cores 1,4,8 --benchmark fitzhugh_nagumo
```

A requested core count above the machine's physical cores is **skipped** (its child fails with
"not enough slots" and the orchestrator omits that column) rather than oversubscribed onto logical
threads — an oversubscribed leg would report a contended wall-clock, not a real speedup.

How it works: in this mode `run_benchmarks.py` is an **orchestrator** — it launches its own
`mpiexec -n C` child per core count (each child runs the benchmark and hands its numbers back as
JSON), so it must *not* itself be under `mpiexec`. `run_benchmarks.sh` detects `--scaling`/`--cores`
and drops the outer `mpiexec` automatically (and exports `BENCH_PYTHON`, so the children use the
same interpreter). Each child's numbers are cached under
`benchmarks/_results/<name>/scaling_<C>core.json`; `--from-cache` rebuilds the tables (and can
`--update-docs`) from those cached JSONs without re-running anything — handy when the benchmarks
were run separately.

Extra options: `--scaling`, `--cores C1,C2,...`, `--from-cache`.

AADC variants run only if AADC is installed **and** licensed; otherwise they are reported as
skipped. (The licence check must precede `import mpi4py`, which `run_benchmarks.py` handles.)

### To test: the genetic algorithm's population against the number of parameters

The genetic algorithm's default population is 744 per generation whatever the number of
calibrated parameters (`num_survivors` 48, `num_mutations_per_survivor` 12, `num_cross_breed`
120). No benchmark here measures whether it should scale with that number. To decide, run each
benchmark's genetic algorithm at several populations (for example survivors of 4n, 8n and 48 for
n parameters, the other sizes in proportion) at equal evaluation budgets and seeds, and compare
the final cost and parameter error. Until that is measured the default stays fixed.

## Publishing to the docs

`--update-docs` rewrites the region between `<!-- BENCHMARK_RESULTS_START -->` and
`<!-- BENCHMARK_RESULTS_END -->` in `tutorial/docs/parameter-identification.md`. The
**Benchmarks** GitHub Actions workflow (`.github/workflows/benchmarks.yml`) does this
automatically on a weekly schedule (and on manual dispatch) for the CI-safe set, then — on the
default branch — **opens a PR** with the refreshed table (`benchmarks/refresh-results`).
Merging that PR lands the numbers in source and triggers the Docs Release workflow, which
republishes the tutorial. A direct push/deploy is not used because `master` is branch-protected
(the runner push is rejected) and a one-off `gh-deploy` would be overwritten by the next docs
deploy from source. Because the numbers depend on the hardware and MPI rank count, treat the
published table as indicative, not exact.

## Batched CellML solvers

**When to choose them.** `CVODE_myokit` is the more general-purpose solver. `BE_batched_c` and `CVODES_batched_c`
are good when you have many perturbations through time, because CVODE would have to keep stopping and restarting
its adaptive time steps at each one; the batched solvers restart only the blocks whose inputs changed. They are
opt-in: they run only when named in the config (`solver: BE_batched_c` or `solver: CVODES_batched_c`). See the
*Choosing a batched solver* note in `tutorial/docs/parameter-identification.md`.

`batched_solver_scaling.py` times the solvers of a CellML model made of many unconnected parts. The model is a
module array of N copies of AdaptOrDeity's fermenter cell (`resources/fermenter_colony`: 23 states per cell, one
block each), N = 2, 4, ..., 512. Every cell runs the same protocol: membrane glucose 0.1 mM for 60 s, 50 mM for
120 s, 0.1 mM for 120 s, outputs each second. It reports each solver's wall time and multiple of real time on 1
and 8 threads, the setup time, and the worst error of one cell's states against CVODES at rtol 1e-10.

```bash
SUNDIALS_DIR=~/software/sundials-7.1.1 python benchmarks/batched_solver_scaling.py --jobs 4
python benchmarks/batched_solver_scaling.py --cells 2,16,128 --threads 1,4 --myokit-max-cells 0
```

Setup, not the run, is what limits N: each solver flattens, analyses and compiles the whole colony, which
takes about four times as long at each doubling of N (80 s at 64 cells, over 5 minutes at 128). `--jobs` builds
the libraries several at a time before timing; built libraries are cached in the results folder.

The batched solvers are also in the calibration benchmarks, so they run in CI and in the parallel-scaling
study (`--scaling`): `teusink` calibrates with multi-start finite differences on `CVODES_batched_c` (rtol = atol
= 1e-9, as the Myokit rows) and `BE_batched_c` (rtol 1e-6), next to `multi_start (FD)` on `CVODE_myokit`. Each
rank runs one thread, so the core count is the MPI rank count, and the ranks share one build folder (the first
builds the library under a lock). `CVODES_batched_c` needs SUNDIALS 6 or later (`SUNDIALS_DIR`).

Results go to `benchmarks/_results/batched_solver_scaling/` (`results.json`, `results.md`); the last run's are in
`results/batched_solver_scaling.md`.
