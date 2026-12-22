# circulatory_autogen — Agent Guide

Python framework for **automated generation and parameter identification of computational physiology models** (CellML-based circulatory / electrophysiology models). It turns module/vessel CSV arrays into flat CellML (or Python/C++/CasADi) models, then calibrates and analyses them.

This file documents the conventions, gotchas, and entry points an agent needs that are **not** obvious from the code. Don't re-explain what the code already makes clear; do read the referenced files before changing behavior around them.

This file holds what every task needs. Detail an agent needs only for some tasks is in `docs/agents/`: **read the matching file before changing code in its area** (table below), and read only the section you need (`grep -n '^#'`).

| Read before working on | File |
|---|---|
| a console command, launcher, `cuflynx-upgrade`, or the Python API | `docs/agents/commands.md` |
| a `user_inputs.yaml` key, emulators, prediction features, `external_python`, `obs_data.json` and its timeline | `docs/agents/user-inputs.md` |
| an input-file JSON Schema, physiome_schemas, or the discoverable schemas CUFLynx reads | `docs/agents/schemas.md` |
| a package directory, the `SimulationHelper` surface, or the CasADi / SN backends | `docs/agents/internals.md` |
| which test file covers what, markers, `manual` tests, fixtures | `docs/agents/testing.md` |

## Build / run / test

**Run everything in a normal venv.** CA does not run in OpenCOR's bundled `pythonshell`; OpenCOR's engine is the optional `CVODE_libopencor` solver, from `pip install -e ".[libopencor]"` (libOpenCOR's wheels need Python 3.12 or later). The solver name `CVODE_opencor` is an alias for `CVODE_libopencor`, with a FutureWarning (`parsers/solver_names.py`).

- **Set up**: `python -m venv venv && venv/bin/pip install -e ".[dev]"`. The default solver is `CVODE_myokit`; `[dev]` brings libOpenCOR too on Python 3.12+.
- **`user_run_files/python_path.sh` sets `python_path`**, the interpreter `run_pytest.sh` invokes (default `venv/bin/python`, relative to the repo root). **Point it at your venv.**
- `./run_pytest.sh` — full suite, 1 MPI rank.
- `./run_pytest.sh -n 4 -v -s` — `-n N` sets **MPI rank count** (it is *not* pytest-xdist; xdist is force-disabled with `-p no:xdist` because ranks and xdist workers conflict).
- `./run_pytest.sh -m "not slow"` / `-m "not compare_optimisers"` — deselect expensive tests. `-k <expr>` and other args pass straight through to pytest.
- Equivalent without the script (useful when `python_path.sh` holds someone else's path): `mpiexec -n 1 venv/bin/python -m pytest -p no:xdist <args>`.
- **`need_libopencor`** marks the `CVODE_libopencor` tests; conftest skips them when `libopencor` is not importable (Python < 3.12, or the extra not installed). CI runs them on Python 3.12 and in the `test-libopencor` job.
- Editable install: `pip install -e ".[dev]"` (the test runner auto-installs dev deps into whatever `python_path` points at, if pytest is missing there).
- pyproject.toml holds deps, pytest config, markers, black (line-length 100), coverage. Python `>=3.9` (the floor `importlib.resources.files` needs).

Runs are launched by `user_run_files/*.sh`, each calling a console command from `[project.scripts]` (`mpiexec -n 4 cuflynx-param-id`), so **`pip install -e .` is a prerequisite for every launcher**. They read `user_run_files/user_inputs.yaml`. Import from the `libcuflynx` namespace and put nothing on `sys.path`; the flat names (`import solver_wrappers`) were removed in 0.6.0.

## Rules that apply to every change

- **Every change gets a test** in `tests/`; a bugfix gets one that fails before the fix. Reuse the models in `tests/test_inputs/resources/` (the `resources_dir` fixture) and put new ones there. Markers must be registered in pyproject.toml (`--strict-markers`); `manual` is only for an expensive test that has a faster stand-in (`docs/agents/testing.md`).
- **A new console command is a `main()` listed in `[project.scripts]`**; `tests/test_console_entry_points.py` is table-driven off that list, so it is tested automatically.
- **The schema owns a file's structure.** Every reader validates its file against its JSON Schema in `src/libcuflynx/schemas/` on load: change the schema in the same commit as the key, or the reader refuses it. Never edit the vendored `schemas/physiome_schemas/` copies: change physiome_schemas by PR, tag, then re-pin. Regenerate registry enums with `python -m libcuflynx.schemas.registries --write`.
- **A user-configurable setting changes its discoverable schema in the same PR** (`SOLVER_SCHEMA`, `PARAM_ID_METHODS`, `gradient_sources`, `ANALYSIS_OPTIONS` in `parsers/PrimitiveParsers.py`), or CUFLynx silently won't expose it. `tests/test_solver_info_validation.py` checks each schema against what the code reads; extend it.
- **Library code never calls `exit()`.** Bad user input raises `libcuflynx.errors.CAInputError`; only a console `main()` in `scripts/` sets an exit status (`tests/test_input_errors_raise.py`; `solver1d/` excepted).
- **Users add cost / operation / modifier funcs only through the `*_funcs_external_path` keys**, never by editing `src/libcuflynx/funcs/` (#433).
- **Read module registries through `ModuleSources.component_registry()` / `supermodule_registry()`**, not its raw `config_files`, or shadowed definitions come back.
- **`protocol_shapes` are expanded into `protocol_traces` at parse time**: add new shape types in `utilities/protocol_shapes.py`, never teach the solvers about shapes.
- **A new `SimulationHelper` backend implements the full surface** and registers in the `get_simulation_helper` factory (`docs/agents/internals.md`).
- **`progress.json` changes go with its schema**, its `schema_version` and the docs section: CUFLynx reads the file.
- **Never commit `user_inputs_<yymmdd>.yaml` run archives**, or anything else that shows up modified only because you ran the suite. Every run writes one (`save_dated_user_inputs`); they hold one machine's absolute paths and are gitignored. Don't `git add -A` them back in.
- Generated models keep `{variable}_{vessel}` names (CellML names cannot contain `/`); users write `<vessel>/<variable>`.

## Releases and PRs

- Tutorial (authoritative how-to): https://physiomelinks.github.io/circulatory_autogen/ — source under `tutorial/docs/` (`getting-started`, `design-model`, `parameter-identification`, `sensitivity-analysis`, `identifiability-analysis`, `other-features`, `running-on-hpc`).
- AI wiki (orientation only): https://deepwiki.com/FinbarArgus/circulatory_autogen/1-overview
- **Releasing**: `CONTRIBUTING.md` ("Making a release"). **Before tagging, run `tests/run_release_checks.sh`** and get ALL PASSED: it runs what CI cannot (AADC needs a licence, CVODE_libopencor, the notebooks) with every backend required; see `tests/README.md`. Cut from a `v*` tag; `.github/workflows/release.yml` builds wheel + sdist and publishes to PyPI by trusted publishing (OIDC), in the environment `pypi` — the workflow filename and that environment name are bound to PyPI's registered publisher, so renaming either breaks publishing. The tag must match `version` in `pyproject.toml` (CI checks), and a PyPI version can never be re-uploaded — a bad release means a new version, not a fixed one.
- **`branches.json` says where a PR goes**: fixes to the released line go directly to its `fixes.base` (`master`); new features, and fixes to those features, merge into `devel` and go to its `features.base` (`v1-devel`). Each line's `next_release` is the version it makes next. A base without CI (v1-devel): the PR body gives the full-suite command, result and head.
- This repo is a fork (`origin` = your fork, e.g. `FinbarArgus/circulatory_autogen`). **PRs must be opened against the upstream `physiomelinks/circulatory_autogen` repo** (the `upstream` remote), not against the fork, targeting the base `branches.json` gives. With `gh`, pass `--repo physiomelinks/circulatory_autogen` and a cross-fork head ref like `FinbarArgus:<branch>`. Note `gh pr create` can fail to resolve refs on a fork ("Head sha can't be blank"); the REST API works: `gh api repos/physiomelinks/circulatory_autogen/pulls -f head=FinbarArgus:<branch> -f base=<base from branches.json> -f title=... -f body=...`.
- **PR review pages** follow `Finbar_loop_repo/PR-REVIEWS.md` (a loop spec sent to the merge coordinator), as `git_projects/CLAUDE.md` says.
