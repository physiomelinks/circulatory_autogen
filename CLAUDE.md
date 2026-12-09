# circulatory_autogen — Agent Guide

Python framework for **automated generation and parameter identification of computational physiology models** (CellML-based circulatory / electrophysiology models). It turns module/vessel CSV arrays into flat CellML (or Python/C++/CasADi) models, then calibrates and analyses them.

This file documents the conventions, gotchas, and entry points an agent needs that are **not** obvious from the code. Don't re-explain what the code already makes clear; do read the referenced files before changing behavior around them.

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

## How users actually drive it

Runs are launched via shell scripts in `user_run_files/`. Each one invokes a **console command** declared in `[project.scripts]` — `mpiexec -n 4 cuflynx-param-id`, not a path into `src/` — so a launcher never has to know where the package was installed. That means **`pip install -e .` is a prerequisite for every one of them**; without it the command is not on `PATH` and `user_run_files/cuflynx_entry_point.sh` says so before `mpiexec` is reached. All read config from **`user_run_files/user_inputs.yaml`** (overridable via `user_inputs_path_override` in that file).

| Shell script (`user_run_files/`) | Command → `libcuflynx.scripts.` | Purpose |
|---|---|---|
| `run_autogeneration.sh` | `cuflynx-generate False` → `script_generate_with_new_architecture` | Generate model from CSV arrays |
| `run_autogeneration_with_id_params.sh` | `cuflynx-generate True` → (same) | Regenerate using previously fitted params |
| `run_param_id.sh` (arg: `num_processors`, uses `mpiexec`) | `cuflynx-param-id` → `param_id_run_script` | Generate + calibrate |
| _(no run script)_ | `cuflynx-calibration-workflow <calibration_workflow.json>` → `calibration_workflow_run_script` | Ordered calibrations of module-library parameterisations (submodules, then a supermodule), each against its own obs_data/params_for_id, merged into the target parameterisation; `fixed_from` / `priors_from` pass values or stored posteriors between steps. Takes the workflow path, not the yaml — see `libcuflynx.calibration_workflow` and the "Calibration workflows" docs section. A `figure` step calls a Python function on other steps' loaded results (`calibration_workflow/figures.py`: the `INPUT_KINDS` registry, `figure_main` for a script run alone, `output_differences`); it never simulates, a `simulate` step (a sweep of no parameters) does. `calibration_workflow/standard_figures.py` is the shipped figure script (one function per figure; `figures.write_standard_figures(dir)` copies it beside a workflow); a new standard figure is a function there, added to `FIGURES`, with a both-ways test in `tests/test_standard_figures.py`. A new figure input kind is one `@input_kind` entry plus `python -m libcuflynx.schemas.registries --write`. |
| _(no run script)_ | `cuflynx-variable-mapping` / `cuflynx-methods-latex` → `variable_mapping_script` / `methods_latex_script` | Write-up: a model's `<prefix>_variable_mapping.csv` (LaTeX symbol per canonical variable name; regenerating keeps edits), and a methods `.tex` — equations per module (Myokit's LaTeX writer), a TikZ flow chart of the calibration (workflow steps or single-calibration stages), and per-step methods. `libcuflynx.reporting`; docs `tutorial/docs/methods-latex.md`. |
| _(no run script)_ | `cuflynx-derive <name>_derivations.json --obs <obs_data.json> [--write]` → `derive_script` | Parameter derivations: parameters calculated from obs_data `input_items` / `data_items` and other parameters by a CellML model (libCellML-generated Python, units checked) or a Python function. Checks the values cached in the parameters file (rtol 1e-9, exit 1 when stale, 2 with a message on an error); `--write` updates them. Never runs in a simulation. `libcuflynx.derivations`; docs `tutorial/docs/parameter-derivations.md`. |
| _(no run script)_ | `cuflynx-provenance` → `provenance_script` | A finished calibration workflow's provenance: `provenance_graph.json` and an SVG diagram, built from its output directory without the module library. `libcuflynx.reporting.provenance`; docs `tutorial/docs/parameter-identification.md`. |
| `run_multiple_param_id.sh` | *(no console command)* → `python -m libcuflynx.scripts.run_multiple_param_id` | Batch calibration over models |
| `run_sensitivity_analysis.sh` | `cuflynx-sensitivity` → `sensitivity_analysis_run_script` | Sobol SA (`mpiexec`) |
| `run_identifiability_analysis.sh` | `cuflynx-identifiability` → `identifiability_run_script` | Laplace / profile-likelihood |
| `run_emulator_training.sh` (arg: `num_processors`, uses `mpiexec`) | `cuflynx-train-emulator` → `train_emulator_run_script` | Train a surrogate of the obs features |
| `plot_param_id.sh` | `cuflynx-plot` → `plot_param_id_script` | Plot calibration results |
| _(no run script)_ | `cuflynx-generate-pipeline` → `generate_pipeline_script` | Write a self-contained bundle — model, resources, a `user_inputs_*.yaml` with every path relative, and a `run_pipeline.py` — that reruns the study elsewhere. Not driven by a `user_run_files/*.sh`: it takes `--user-inputs` and `--output-dir` directly. |
| _(no run script)_ | `cuflynx-run-predictions <model> <obs_data> --dt ...` → `run_predictions_script` | An obs_data's prediction items on a model, with no calibration: `traces.npz`, `features.csv`, `validation_results.json` and the obs_data's `prediction_plots` figures. The command form of `libcuflynx.protocol_runners.run_prediction_items` (`predict_on` over an existing executor; `save_prediction_data` uses it after a calibration). Takes paths, not the yaml. |
| _(no run script)_ | `cuflynx-init [DIR] [--force]` → `init_script` | Write a starter study into DIR (default cwd): `user_run_files/user_inputs.yaml` and the 3compartment resources, copied from `scripts/starter/` (package data; `tests/test_cuflynx_init.py` keeps them identical to `resources/`). Never overwrites without `--force`. |
| _(no run script)_ | `cuflynx-modules fetch\|status [--config yaml\|workflow.json] [--url --sha256]` → `modules_script` | Download module-library releases (`{url, sha256}` entries of `module_library_dirs`, and the pinned physiome-modules release in `utilities/module_library_pin.json`) into `$CUFLYNX_CACHE_DIR` or the platform cache ahead of an offline run, or say which are downloaded. `libcuflynx.utilities.library_download`. An unset `use_builtin_modules` means the pinned release in place of the built-ins once the pin names a tag. |
| _(no run script)_ | `cuflynx-couple` → `libcuflynx.coupling.runner` | Run a generated C++ model (`model_type: cpp`) coupled to its external Python models (api `transport: python`, e.g. FEniCS): builds the model's shared library, then steps both. Takes the generated model folder (its `external_models.json`); `--check` lists the exchange. |


**`cuflynx-upgrade`** (`libcuflynx.upgrade`) converts, once and in place, files written for an earlier libcuflynx: readers refuse the older forms and name the subcommand that converts them. `module-config` (older keys `vessel_type`/`BC_type`/`module_file`, `default_instance`, a `"False"` `multi_port`, a supermodule's `default_parameters` CSV), `module-array` (older keys or columns, `<prefix>_vessel_array.*` file names; it adds no modules, so a one-output heart gets no `par`/`pvn`), `obs-data FILE --user-inputs user_inputs.yaml` (an obs_data without `protocol_info`), `parameter-names` (`{variable}_{vessel}` to `<vessel>/<variable>` in a host parameters file (`--module-array`) or a supermodule's parameterisations (`--supermodule-config`), and single-`_` nested joins to `__`; `libcuflynx.scripts.migrate_parameter_names`), `parameters` (a parameters CSV, a module config's parameterisations or a directory of them to nested JSON, folding in per-instance supermodule files and a supermodule version's older parameters file), `supermodule-instances` (copies a supermodule version's template into a model's parameters file under each instance that has no entry), `params-for-id` (a params_for_id CSV to the flat JSON beside it, `utilities/params_for_id_file.py`; libcuflynx reads params_for_id only as JSON), `user-inputs` (a user_inputs file's `pre_time`/`sim_time` into the `protocol_info` of the obs_data it names, then removed from the file), and `workflow` (a calibration workflow step's `vessel`/`vessel_map` to `module`/`module_map`, and the `vessel` of the records in a run's `step_result.json` to `module`; a directory converts every one below it, and a converted run stays current). Convert module configs and arrays, then parameter names (checked against the converted model), then parameters. The `/` form is what people write; generated models keep `{variable}_{vessel}`, as CellML names cannot contain `/` (`utilities/parameter_names.py`).

Every other command takes `--help` and no options beyond the optional `True|False` the two generation launchers pass; the configuration is the yaml. Each is a `main()` in the named module — `tests/test_console_entry_points.py` is table-driven off `[project.scripts]`, so a new entry point cannot be added without being tested.

Three utilities have no console command of their own — `read_and_insert_parameters.sh`, `run_multiple_param_id.sh` and `run_module_generator.sh`. They source the same helper and call `require_cuflynx_module libcuflynx.scripts.<module>`, which runs `python -m <module>` on whichever interpreter on `PATH` can import libcuflynx. They are one-off utilities rather than pipeline stages (and `run_multiple_param_id` still has one study's paths baked into it), so promoting them to `[project.scripts]` would advertise more than the code supports.

`python_path.sh` is **not** sourced by these launchers; it is for `run_pytest.sh`. To run a stage under a specific interpreter without putting its `bin/` on `PATH`, set `CUFLYNX_PYTHON` and the launcher uses `$CUFLYNX_PYTHON -m libcuflynx.scripts.<module>` instead.

Other useful scripts in `src/libcuflynx/scripts/`: `generate_obs_json.py`, `example_format_obs_data_json_file.py`, `generate_modules_files.py`, `convert_0d_to_1d.py`, `read_and_insert_parameters.py`, `generate_omex_analysis_script.py`.

## Calling from Python (programmatic API)

The whole pipeline can be driven directly from Python instead of the shell scripts — this is how the interactive tutorials work (`tutorial/interactive/generation_and_calibration.ipynb`). **Import from the `libcuflynx` namespace and put nothing on `sys.path`**: an installed package (`pip install libcuflynx`, or `pip install -e .` on a checkout) is importable from any directory. The flat names (`import solver_wrappers`, `from param_id.paramID import ...`) were deprecation shims in 0.4.0/0.5.x and are **removed in 0.6.0** — they raise `ModuleNotFoundError`, so don't write code or docs against them. The default solver is `CVODE_myokit`.

Instead of editing `user_inputs.yaml`, build the config dict in code and mutate it:
```python
from libcuflynx.utilities.utility_funcs import get_default_inp_data_dict
inp = get_default_inp_data_dict(file_prefix, input_param_file, resources_dir)  # == user_inputs.yaml defaults
inp["sim_time"], inp["pre_time"] = 2, 20.0   # in code only; a yaml file takes them from its obs_data
inp["DEBUG"] = True
```
Then call the same stages the scripts call, all taking that dict:
- **Generate**: `from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture` → `generate_with_new_architecture(inp_data_dict=inp)` (returns success bool).
- **Simulate**: `from libcuflynx.solver_wrappers import get_simulation_helper_from_inp_data_dict` → `sim = get_simulation_helper_from_inp_data_dict(inp)`; `sim.run()`, `sim.get_results(names, flatten=True)`, `sim.get_time()`.
- **Calibrate**: `from libcuflynx.param_id.paramID import CVS0DParamID` → `pid = CVS0DParamID.init_from_dict(inp)`; then `set_ground_truth_data(obs)`, `set_params_for_id(params_for_id_dict)`, `set_param_id_method(...)`, `set_optimiser_options(...)`, `run()`, `simulate_with_best_param_vals()`, `plot_outputs()`; results under `pid.output_dir`.
- **Sensitivity**: `from libcuflynx.sensitivity_analysis.sensitivityAnalysis import SensitivityAnalysis` → `SensitivityAnalysis.init_from_dict(inp)`; `set_ground_truth_data`, `set_params_for_id`, `set_sa_options`, `run_sensitivity_analysis(sa_options)`, `choose_most_impactful_params_sobol(top_n=..., index_type='ST', ...)`.
- **Build obs data in code**: `from libcuflynx.utilities.obs_data_helpers import ObsDataCreator` → `add_protocol_info(pre_times, sim_times, params_to_change, offline_pre_time=...)`, `add_data_item(entry)`, `get_obs_data_dict()` — produces the same structure as an `obs_data.json` file.
- **Custom features**: register a Python function with `add_user_operation_func(fn)` on the param-id / SA object, then reference it by name in a data item's `"operation"` (operands map to the function args). Set `fn.series_to_constant = True` for series→scalar features so auto-plotting works.

`params_for_id_dict` is a list of `{vessel_name, param_name, min, max, name_for_plotting}` (the in-memory equivalent of the entries of `{prefix}_params_for_id.json`); `vessel_name` may be a single name or a list to share one calibrated param across many vessels.

## `user_inputs.yaml` — key fields

- `file_prefix` — model name; ties together `{prefix}_module_array.json` or `.csv` (JSON records, or CSV converted to the same records; see `utilities/config_schemas.py`, and `utilities/supermodules.py` for supermodule instances), `{prefix}_parameters.json` (nested instance, sub-instance, variable; `utilities/parameters_file.py`; a CSV is refused), `{prefix}_obs_data.json` and `{prefix}_params_for_id.json` (a flat list of entries naming `targets` or `modifies`; `utilities/params_for_id_file.py`; a CSV is refused) in `resources/`. Generation writes one parameters file beside the generated model, also `{prefix}_parameters.json` (every value the model uses, nested; there is no generated CSV); `parameters_file.model_parameter_rows` reads it with the model's names (`C_aortic_root`).
- `model_type` — `cellml` (default, `DEFAULT_MODEL_TYPE` in `PrimitiveParsers.py`) | `python` | `casadi_python` | `cpp` | `aadc_python` | `external_python`. With no model_type, a named solver picks its own (`default_model_type_for`: `solver: casadi_integrator` alone is `casadi_python`).
- `solver` — defaults to the model_type's (`default_solver_by_model_type`): `CVODE_myokit` (cellml, the default) | `CVODE_libopencor` (libOpenCOR; no protocol traces, no FSA) | `casadi_integrator` (casadi_python, method `cvodes` and `jit: true` by default) | `solve_ivp` (python models) | `RK4`, `CVODE`, `explEul`, `Heun`, `midpoint` (cpp) | `external` (external_python).
- `solver_info` — `MaximumStep`, `MaximumNumberOfSteps`, and `method` (e.g. `RK45` for solve_ivp; `cvodes`/`idas`/`collocation`/`rk` for CasADi). Validated — see `tests/test_solver_info_validation.py`.
- **The user-supplied model type.** `external_python` is the **one** way to bring your own Python model: a **solver class** that does its own time stepping — an FE/FV code, a compiled library, or a plain `scipy.solve_ivp` call — which CA only wraps (`external_model_path`, default `funcs_user/{prefix}_model.py`). The file must define `SIM_HELPER = YourClass`, and the class must declare literal `parameters` / `output_names` attributes (read by AST, without importing) plus `init_solver` / `update_times` / `set_param_vals` / `run` / `get_results`; `get_init_param_vals` / `reset` / `extra_plots` / `close` are optional. Its solver_info settings are `user_config`, a free-form dict handed to `init_solver`, and `external_parameters_file`, which the parser fills from the user input of that name: a parameters file whose values replace the class defaults (a calibration workflow runs each step's values through it; `{"external_model_path": ...}` is a workflow model form). There is no generation step. Two shipped examples: `funcs_user/example_model_scipy/` (a damped oscillator integrated by scipy inside `run()` — the simple case) and `funcs_user/example_model_external/` (a 1D heat equation with a hand-written scheme); `funcs_user/heat_fenics/` is the heavyweight FEniCSx one. See `src/libcuflynx/solver_wrappers/external_simulation_helper.py` for the full contract and `tutorial/docs/external-python-solvers.md` for the how-to.
- `dt` — output sampling step; it must be ≤ every dt in the obs_data.json. The times are not user_inputs: every run, a plain simulation too, is timed by the `protocol_info` of the obs_data `param_id_obs_path` names (`protocol_times` in `PrimitiveParsers.py`: experiment 0's `pre_times[0]` and first `sim_times`, filled into `inp['pre_time']`/`['sim_time']` by the parser). A user_inputs *file* that sets `pre_time`/`sim_time` is refused (`refuse_protocol_time_keys`, `cuflynx-upgrade user-inputs`); a dict built in code may set them, and they win. The dated archive leaves them out.
- `param_id_method` — `CMA-ES` (the default, `DEFAULT_PARAM_ID_METHOD`) | `genetic_algorithm` | `bayesian` | `sp_minimize`. x0 auto-loaded from `{prefix}_parameters.json`.
- `optimiser_options` / `debug_optimiser_options` — when `DEBUG: true`, the debug block overrides. `cost_type` (e.g. `gaussian_MLE`) selects the cost function from the registry (`libcuflynx.funcs.cost_funcs_user` plus any `cost_funcs_external_path`).
- Feature flags: `do_ad`, `do_sensitivity` (`sa_options`), `do_uq` (`UQ_options`), `do_ia` (`ia_options`).
- Path overrides (recommended for real work, to keep inputs/outputs outside the repo): `resources_dir`, `generated_models_dir`, `param_id_output_dir`, `external_modules_dir`, `module_library_dirs` (with `use_builtin_modules: false` to use only external modules). A `(module_type, module_subtype)` that several sources define comes from the most specific source (external > libraries in order > `module_config_user` > built-in), with a `ModuleShadowWarning`. The rule lives in `ModuleSources` (`utilities/module_library.py`): read registries through `ModuleSources.component_registry()` / `supermodule_registry()`, not from its raw `config_files`, or the shadowed definitions come back.
- `operation_funcs_external_path` / `cost_funcs_external_path` — optional paths to external Python files with extra user operation / cost funcs, loaded and registered alongside the built-ins the package ships in `src/libcuflynx/funcs/` (same decorators). Since #433 this is the **only** supported way to add your own: the built-in modules are library files that an upgrade replaces, so editing them in place silently loses the edits. Absent/empty is a no-op; templates in `funcs_user/*_funcs_example.py`, migration note in `CHANGELOG.md`. Threaded from the config into the param-id, MCMC and sensitivity runs via `scriptFunctionParser(operation_funcs_external_path=…, cost_funcs_external_path=…)`.
- `modifier_funcs_external_path` — same pattern for **modifier functions** (issue #383): a params_for_id `modifies` entry's `modifier` key names a registered function `p_i = fn(theta, baseline_i, **inputs)` (built-ins `scale`, `remainder`; user funcs go in an external file via this key, decorated `@modifier_func(inputs={name: 'float'|'list'})`). Entry `inputs` supply model qnames whose *defaults* the function receives (resolved once, like baselines). Functions must be affine in theta (probed at setup) so the FSA chain-rule weight `a = dp/dtheta` is constant and theta's x0 comes from inverting at the baseline. Works on `cellml` + `CVODE_myokit` (FSA) **and** `casadi_python` (symbolic AD): the CasADi arm takes one symbol per *member* and folds its per-member jacobian with the same affine weights, so both backends report the same d/dtheta. Discoverable via `param_modifiers(external_path)` — each record carries `description`/`inputs`/`user_defined`. Vocabulary: an **operation** acts on an *output* (obs_data), a **modifier** acts on a *parameter* (params_for_id); an `operation` key on a params_for_id entry is refused.

**Never commit `user_inputs_<yymmdd>.yaml` run archives.** Every run archives its resolved config via `save_dated_user_inputs` (`src/libcuflynx/parsers/PrimitiveParsers.py`) — into the study working dir, `<param_id_output_dir>/inputs/user_inputs/`, or into `resources/` with `cuflynx_study_copy_inputs: false` — so these files appear constantly as modified or untracked — they are per-machine run artifacts, not inputs. They bake in absolute local paths (`resources_dir`, `generated_models_dir`, and `/tmp/pytest-*` dirs when a test run writes them), so committing them adds churn and leaks one machine's layout into the repo. They are gitignored; leave them untracked, and do not `git add -A` them back in. The same goes for anything else that shows up modified purely because you ran the suite.

- `do_emulation` / `use_emulator` + `emulator_settings` — **emulators (surrogate models, issue #333)**. The emulator maps theta (the params_for_id vector, one slot per entry) to the *scalar* features of the obs_data data_items, i.e. the value after the `operation` reduction — the same numbers the cost uses. `do_emulation` trains one against the solver named by `solver`; `use_emulator` makes calibration/SA/UQ/IA evaluate it. `solver` deliberately keeps meaning the truth solver, so an emulator run can be compared with it. Backend is the optional `autoemulate` (`pip install ".[emulation]"`, needs Python >=3.10,<3.13). Series/frequency observables, prediction traces and output plots are **refused** in emulator mode, not approximated.
- **Prediction features**: a `prediction_item` with an `operation` (+ `operation_kwargs`) is a scalar feature -- validated as `operation(operands)` against its held-out value, and an extra SA / emulator output when `sa_options.include_prediction_items` / `emulator_settings.include_prediction_items` is true (default false = byte-for-byte unchanged). Items without an operation are skipped with a `PredictionFeatureWarning`; a non-scalar result raises. A prediction item may set `subexperiment_idx` (default: its experiment's last). An experiment no data_item belongs to is prediction/validation-only: `cost_experiment_idxs(protocol_info)` (set by `process_protocol_and_weights`) leaves it out of every cost path (numeric/casadi/FSA/AADC, the best-fit check, the all-outputs npz), and it is simulated only by `save_prediction_data` and by SA/emulator training when a feature needs it. Every data/prediction item is a scalar (`constant`: number value/std) or a series (list value, obs_dt), checked by `check_value_shape`; a series may have an operation. All the rules (segments, the scalar check, FD sensitivities, emulator checks) live in `param_id/prediction_features.py`; the emulator stores them after the data_item features, with a separate `prediction_sha256` a calibration never checks. Feature-detect with `libcuflynx.sensitivity_analysis.SUPPORTS_PREDICTION_FEATURES`.

## Input-file JSON Schemas (`src/libcuflynx/schemas/`)

`obs_data`, `params_for_id`, `module_config`, `module_array`, `calibration_workflow` and `parameters`
(a model's `<prefix>_parameters.json` and a parameterisation's `<name>_parameters.json`) each have
a JSON Schema, and **every reader validates its file against it on load**
(`schemas/validation.py`). The schema owns a file's structure. When you add or change a key,
change the schema in the same commit, or the reader refuses the key.
- **physiome_schemas:** `module_config`, `module_array` and `parameters` are
  [physiome_schemas](https://github.com/physiomelinks/physiome_schemas)', vendored at a tag in
  `schemas/physiome_schemas/` (`pin.json`, readable as `libcuflynx.schemas.PHYSIOME_SCHEMAS`;
  CUFLynx reports it). Never edit those copies: change physiome_schemas by PR (reviewed by
  Finbar, Jarrah and Hugh), tag it, then re-pin with
  `python -m libcuflynx.schemas.pin_physiome_schemas <checkout>`. `tests/test_physiome_schemas.py`
  checks the copies against the tag (CI checks it out; locally a `physiome_schemas` clone beside
  the repo, or `PHYSIOME_SCHEMAS_DIR`).
- **Registry enums:** enums kept as Python registries (prior types, step kinds, data types,
  variable kinds and access, workflow settings, ...) are generated by
  `python -m libcuflynx.schemas.registries --write`. `tests/test_schema_registries.py` fails when
  a schema is out of step.
- **Rule wording:** a conditional rule's `description` is what its error shows, so write it as
  the rule ("A series needs obs_dt.").
- **PhLynx:** `tests/test_phlynx_consistency.py` checks PhLynx main's files and value lists against
  the readers and schemas (`PHLYNX_DIR`).

## Discoverable schemas (keep settings machine-readable for CUFLynx)

The GUI front-end **CUFLynx** auto-populates its menus and settings forms by reading discoverable schemas in `src/libcuflynx/parsers/PrimitiveParsers.py` — it does **not** hardcode the options. **Whenever you add or change a user-configurable setting, update the matching schema in the same PR**, or CUFLynx silently won't expose it:

- `SOLVER_SCHEMA` — `solver_aliases_by_model_type` (shorthands read as another solver when user_inputs are read, by `resolve_solver_alias`: `CVODE` for cellml is `CVODE_myokit`; the dated user_inputs copy keeps what was written), model types (including `external_python`, whose solver `external` has the single placeholder method `external`: the user's class owns its scheme, so there is nothing for CA to offer), solvers per model type, integrator `method`s per solver, and `solver_info_fields_by_solver` (`SOLVER_INFO_FIELDS`: the `solver_info` settings per solver). `_SOLVER_INTEGRATOR_KEYS` (validation) is **derived** from `SOLVER_INFO_FIELDS`, so add a solver_info field there. Also carries per-integrator analytic-gradient suitability for a tool's Gradient menu: `ad_suitable_methods` (casadi_integrator methods that support CasADi AD — all of them: `cvodes`/`idas` by CVODES forward sensitivities, `param_id.casadi_backend.FORWARD_SENSITIVITY_METHODS`, because their adjoint fails with CV_TOO_MUCH_WORK on valve models; the fixed-step methods by reverse mode), `fsa_suitable_methods` (Myokit CVODES FSA methods per solver), and `default_method_by_solver` (the method CA uses when none is named, e.g. `casadi_integrator` → `cvodes`). The defaults a front-end should read rather than hardcode: `default_model_type`, `default_solver_by_model_type`, `default_method_by_solver`, `default_do_ad`, `default_param_id_method` (`DEFAULT_PARAM_ID_METHOD`, CMA-ES: the method when user_inputs names none), and `default_gradient_source(model_type, solver)`.
- `PARAM_ID_METHODS` — calibration methods, each with an `options` list = the `optimiser_options` it reads. Add a new optimiser knob here.
- `gradient_sources(model_type, solver, method=None)` — the gradient sources (FD / AD / FSA) the gradient-based methods (`sp_minimize`, `multi_start_sp_minimize`) can use for a given model, each with the `do_ad` flag it implies. There is **no** per-method "gradient" option: AD vs FD is the top-level `do_ad` flag, and which analytic backend runs follows from `model_type`/`solver` (mirrors `ParamID.get_gradient`). When the integrator `method` is passed, the analytic source is additionally gated on `ad_suitable_methods`/`fsa_suitable_methods` (e.g. no AADC AD for `adaptive_rk45`). Each source carries `default`: the one to pre-select, the model's analytic source when it has one (CasADi AD for casadi_python, FSA for cellml + CVODE_myokit); `do_ad` itself defaults to false (`DEFAULT_DO_AD`). Keep it in step with that dispatch.
- `ANALYSIS_OPTIONS` — the `sa_options` / `UQ_options` / `ia_options` / `emulator_settings` settings for the sensitivity / MCMC / identifiability / emulation modes. `emulation` is the only entry with a **`use_flag`** as well as an `enable_flag`, because it has a train step and a use step, and the only one with a `group` (`'surrogate'`, `group_label` `'Surrogate'`): the heading a front end shows the emulator under, beside reduced-order models (which run as `external_python` models and have no settings here). `gradient_sources(..., use_emulator=True)` collapses to FD alone (the analytic arms differentiate the real model, which an emulator run is not evaluating). Emulator model names are a runtime registry like the cost funcs — `libcuflynx.emulators.emulator_trainer.emulator_model_names()`.
- Cost functions are a runtime registry (user-extensible), so they're discovered via `libcuflynx.funcs.cost_funcs_user.cost_func_metadata()` (names + `is_MLE`/`is_combiner`/`differentiable` flags), not a static schema. Both this and the operation-funcs dict take an optional `external_path` (and `scriptFunctionParser` an `operation_funcs_external_path` / `cost_funcs_external_path`) so the merged set — including funcs from an external file — is introspectable.

Each setting is a descriptor `{name, type, default, required, description, choices?}`. An `ANALYSIS_OPTIONS` descriptor read by only some of its mode's methods names them in `methods` (`fd_rel_step`: `["local"]`); mark a new method-specific option, and `analysis_options(mode, method)` and a front end's form leave it out for the others. Accessors: `solver_info_fields(solver)`, `param_id_method_options(method)`, `analysis_options(mode, method=None)`, `gradient_sources(model_type, solver, method=None)`. Tests in `tests/test_solver_info_validation.py` lock every schema's shape **and** its correspondence to what the code actually reads (e.g. an option the optimiser doesn't read, or a read the schema omits, fails the suite) — extend those when you add settings.

## Source layout (`src/libcuflynx/`)

| Dir | Contents / purpose |
|---|---|
| `solver_wrappers/` | `SimulationHelper` backends + `get_simulation_helper()` factory (`__init__.py`). Backends: `myokit_helper.py`, `libopencor_helper.py` (libOpenCOR: flattens with libCellML, applies parameters as SED-ML changes, carries state between runs until a reset), `python_solver_helper.py`, `casadi_python_solver_helper.py`, `emulator_solver_helper.py` (answers from a trained emulator; `emulates_features = True` tells the two reduction sites to skip the obs `operation`), `external_simulation_helper.py` (wraps a user-supplied solver class for `model_type: external_python`; the wrapper owns the timeline, the user owns the stepping). `name_resolver.py` maps variable names. |
| `generators/` | `CVSCellMLGenerator.py`, `PythonGenerator.py` (libCellML Analyser, strict ODE), `cpp/` (model_type cpp: `generator.py` renders libCellML's C output plus Jinja2 `templates/`; external variables come from `delay_info` and module-config `api` blocks, `api.py`/`externals.py`), `Python1DGenerator.py` + `Python1DModelFilesGenerator.py` (1D solver inputs). `port_order.py`: which port a neighbour takes (the n-th neighbour in `inp_instances`/`out_instances` with a port of a type takes the n-th such port); no module type or instance name is special-cased, the heart included. |
| `param_id/` | `paramID.py` (calibration), `optimisers.py`, `differentiable.py` + `math_backend.py` + `operation_funcs.py` (AD), `plot_outputs.py`. |
| `protocol_runners/` | `protocol_runner.py`, `protocol_executor.py` — the multi-experiment/sub-experiment simulation loop. |
| `sensitivity_analysis/` | `sensitivityAnalysis.py`, `sobolSA.py`. |
| `emulators/` | `emulator_trainer.py` (design -> simulate -> fit -> validate -> persist; `emulator_settings.reuse_samples` skips the first two and refits the samples a previous run saved, refusing when their fingerprint no longer matches the run at hand), `emulator_bundle.py` (the artefact + every refusal rule, plus `error_stats()` / `error_points()` -- the per-feature held-out statistics and the held-out points themselves, which is what an error analysis is drawn from). Backend: optional `autoemulate`. |
| `identifiabilty_analysis/` | `identifiabilityAnalysis.py` (note the dir is spelled `identifiabilty`). |
| `parsers/` | `ModelParsers.py`, `PrimitiveParsers.py`, `OMEXParsers.py` — CSV/YAML/JSON/OMEX loading. `MyokitParsers.py` (`.mmt`) and `EasyMLParsers.py` (openCARP `.model`) read other model formats into CellML at the door, so nothing downstream learns a second format — see `tutorial/docs/model-formats.md`. |
| `models/` | `LumpedModels.py` (`CVS0DModel`). `checks/LumpedModelChecks.py` validates structure/connectivity. |
| `funcs/` | The built-in cost / operation / modifier funcs the library ships (`cost_funcs_user.py`, `operation_funcs_user.py`, `modifier_funcs_user.py`). Library files — users add their own via the `*_funcs_external_path` config keys, never by editing these (#433). |
| `utilities/` | `utility_funcs.py`, `libcellml_utilities.py`, `obs_data_helpers.py`, `diagnostics.py`, plotting helpers. |
| `utilities/progress.py` | `progress.json`, the live progress of a Sobol run, an emulator training and a profile likelihood (`ProgressFile`: rank 0, atomic, rate-limited; `RankReports`: the other ranks' counts, sent to rank 0 while the items run). Schema `schemas/progress.schema.json`; CUFLynx reads the file, so change the schema, its `schema_version` and the docs section with it. |
| `scripts/` | Entry points (see table above). |
| `coupler/`, `solver1d/` | 0D–1D coupling / 1D solver (in development). |

User-extensible (kept outside the package): `module_config_user/` (custom CellML modules), `funcs_user/` (your own cost / operation / modifier funcs, plus the `external_python` model examples — see `funcs_user/README.md`). `resources/` holds input CSVs and obs_data.json; `generated_models/` is build output.

**Library code never calls `exit()`.** Bad user input raises `libcuflynx.errors.CAInputError` (a `ValueError`) carrying the message, so an in-process caller (CUFLynx, a notebook, a workflow step) can catch and show it; only a console `main()` in `scripts/` sets an exit status. `tests/test_input_errors_raise.py` checks the converted modules by AST; add a module there when you convert it. Directory entries there cover every file in them; `solver1d/` keeps its exits: it runs as its own process (the coupler starts `main1D.py`), whose exit status reports a failure.

## `SimulationHelper` API (common across backends)

`get_simulation_helper(...)` in `src/libcuflynx/solver_wrappers/__init__.py` returns the backend for the configured `solver`. Common methods: `run()`, `update_times(...)`, `get_results(var_names)`, `get_all_results()`, `get_all_variable_names()`, `get_init_param_vals()`, `set_param_vals(names, values)`. When adding a backend, implement this full surface and register it in the factory.

## `obs_data.json` — experiment descriptor

```json
{
  "protocol_info": {
    "pre_times":  [0.0, 0.0],
    "sim_times":  [[5], [5]],
    "params_to_change": { "component/param": [[exp0_sub0, …], [exp1_sub0, …]] },
    "protocol_traces": { "trace_key": {"t": [...], "values": [...]} },
    "protocol_shapes": { "trace_key": {"events": [{"level": 1.0, "start": 100,
                                                   "length": 2, "period": 1000,
                                                   "multiplier": 0}]} }
  },
  "data_items": [...],
  "prediction_items": [...],
  "input_items": [...]
}
```
`input_items` (`{data_item_name, value, unit, std, data_reference, ...}`; `source` is refused, naming `data_reference`) are numbers only parameter derivations read (`libcuflynx.derivations`, `cuflynx-derive`): `parse_obs_data_json` returns them under `"input_items"` and nothing that scores, plots or validates reads them.
`protocol_info` with `pre_times` and `sim_times` is required; a bare list of data items is refused (`cuflynx-upgrade obs-data`).
A `params_to_change` value is a **float** (constant) or a **string** (trace key into `protocol_traces`). Series entries currently must have a `std` set (single-likelihood assumption — see commit history).

`protocol_shapes` is the **same waveform written as Myokit `[[protocol]]` events** rather than as a table of points, in Myokit's own field names (`level` / `start` / `length` / `period` / `multiplier`, plus an optional `baseline`) — so a protocol imported from a `.mmt` needs no translation. `libcuflynx.utilities.protocol_shapes.materialise_shapes` expands them **into `protocol_traces`** at parse time (and again, idempotently, in `set_protocol_info`), so **nothing downstream needs to know shapes exist** — keep it that way and add new shape types there rather than teaching the solvers about them. A shape is sized by the sub-experiment that references it unless it names its own `duration`; a name belongs to `protocol_traces` **or** `protocol_shapes`, not both.

`params_to_change_factors` (same shape as `params_to_change`) works the same way one level up: the calibration workflow runner resolves it per step, against the step model's values, into `params_to_change` in `<step>/inputs/<step>_obs_data.json` (`calibration_workflow/protocol_factors.py`; `_Run.obs_data_read` is the path a step reads). `parse_obs_data_json` refuses it, so nothing outside the runner (and `workflow_model`) sees it.

**Timeline conventions** (subtle — get these right):
- `pre_times[j]` is the **unlogged pre-pass** before the first sub-experiment of experiment `j`; `sim_times[j][k]` is the duration of sub-experiment `(j, k)`.
- `protocol_traces[...].t` are **seconds from the start of the Myokit segment** where the trace applies; match or exceed the segment length in `sim_times[j][k]`.
- Myokit (`myokit_helper`): each `update_times` calls `simulation.reset()`; logging instants are shifted so the first requested output time aligns with `simulation.time()` after `pre(pre_time)`.
- **`offline_pre_time`**: a generic steady state can be reached **offline** once and reused, so per-run `pre_time` only needs to cover parameter-specific settling — speeds up calibration. See obs_data / tutorial docs for `offline_pre_time`, `val_path`, `t_path`.

## Backend caveats

- **SN_simple / SN_full**: states initialised from `*_init` computed constants (libCellML sets them inside `compute_computed_constants`). The generated Python takes them as an optional `states` argument (`compute_computed_constants(variables, states=None)`, only on models that have such states); the `python`, `casadi_python` and `aadc_python` helpers read them via `solver_wrappers/computed_states.py`, and casadi_python keeps them symbolic in the constants they come from. `tests/test_computed_initial_states.py` checks SN_simple against Myokit and the AD gradient through `Cai_init` against finite differences.
- **CasADi**: piecewise/conditional models emit `ca.if_else` so they stay symbolically differentiable (needed for AD-based param ID). See `tests/test_casadi_conditionals.py`. `cvodes`/`idas` integrate a run as one CVODES solve over the output grid (`_run_sundials_grid`, integrators cached per grid), pass the model the true time, and drive a constant from a `protocol_traces` trace (linear between points, sorted and held at the ends as Myokit does; CVODES restarts only at a trace's repeated times). The symbolic trajectory is built only when AD reads `state_traj_symb`. The fixed-step methods hold time at the run's start (they warn) and refuse traces. `jit` (default `CASADI_JIT_DEFAULT = True`) adds CasADi's jit options (`jit_options()` in the helper) to the integrator, which compiles its C when built; unset with no compiler it warns and runs without, explicit `true` raises. Integrators are cached process-wide in `_INTEGRATORS` (model path + mtime + grid + options), so a model compiles once per process. The symbolic (AD) trajectory uses the jit integrator on CasADi >= 3.8 (`jit_supports_ad()`; `casadi_backend.jacobian` and the first gradient evaluation run inside `_jit_build`, where the sensitivity functions compile) and a non-jit one on 3.7, which hangs in `ca.forward` through a jit CVODES integrator. The process never changes directory for jit: the shell compiler's objects and library go to a private temp dir (`directory` option, removed at exit), and the generated C, which CasADi can only write to the cwd, is named `libcuflynx_jit_<pid>_*.c` and deleted by `_jit_build` after each build (a killed process can leave those, and the temp dir, behind). `benchmarks/casadi_coverage.py` compares casadi_python (jit off/on) with CVODE_myokit across the test models.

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

- Markers are declared in pyproject.toml (`--strict-markers` is on, so an unregistered marker fails the run). Notable: `slow`, `integration`, `unit`, `mpi`, `solver`, `need_libopencor` (auto-skips without libopencor), `compare_optimisers`, and the rank/task-coordination markers (`one_rank_task`, `autogen_rank`, `solver_task`, `misc_task`) used for MPI ordering.
- **`manual`** is stronger than `slow`: those tests are **not collected at all** without `--run-manual`, so they run neither in CI nor in a default local run. It is for a test that is too expensive to justify on every run *and* has a faster stand-in — the notebook execution tests in `tests/interactive_tests/` (1800 s timeouts, run with the `python_path.sh` interpreter) and the full-model UQ posterior-recovery tests in `test_UQ.py` (~80 min; the bimodal one alone took 56 on CI) versus `test_uq_on_emulator.py`, which makes the same assertions through an emulator in ~5. Reach for `manual` only with that pairing; a slow test with no cheaper equivalent should stay `slow` and keep running.
- Fixtures in `tests/conftest.py`: `base_user_inputs`, `resources_dir`, `temp_output_dir`, `temp_generated_models_dir`, `mpi_comm`.
- Reuse existing CellML models / obs_data.json patterns from `resources/`; put new fixtures under `tests/test_inputs/` when needed.

## PR review guides

When asked for a review page for a PR, publish an HTML artifact with:

- **What it does**, in the PR's main parts, from the current diff rather than the PR description; say where the description is out of date.
- **Multiple-choice questions**: four options, one correct; picking one marks it right or wrong at once and shows the reason with a `file:line` reference, with a running score and a reset.
- **No give-aways**: options of similar length (the correct one is not the longest or shortest more than chance would make it), correct answers spread evenly over A-D, and wrong options that are plausible misreadings of the code.
- **Before you merge**: merge-order holds, conflicts with other open PRs, stale descriptions, and what a local test run needs.

Check every answer against the code at the PR's head before publishing.

## Docs

- Tutorial (authoritative how-to): https://physiomelinks.github.io/circulatory_autogen/ — source under `tutorial/docs/` (`getting-started`, `design-model`, `parameter-identification`, `sensitivity-analysis`, `identifiability-analysis`, `other-features`, `running-on-hpc`).
- AI wiki (orientation only): https://deepwiki.com/FinbarArgus/circulatory_autogen/1-overview
- **Releasing**: `CONTRIBUTING.md` ("Making a release"). **Before tagging, run `tests/run_release_checks.sh`** and get ALL PASSED: it runs what CI cannot (AADC needs a licence, CVODE_libopencor, the notebooks) with every backend required; see `tests/README.md`. Cut from a `v*` tag; `.github/workflows/release.yml` builds wheel + sdist and publishes to PyPI by trusted publishing (OIDC), in the environment `pypi` — the workflow filename and that environment name are bound to PyPI's registered publisher, so renaming either breaks publishing. The tag must match `version` in `pyproject.toml` (CI checks), and a PyPI version can never be re-uploaded — a bad release means a new version, not a fixed one.
- Main dev branch is `devel`; PRs target `master`.
- This repo is a fork (`origin` = your fork, e.g. `FinbarArgus/circulatory_autogen`). **PRs must be opened against the upstream `physiomelinks/circulatory_autogen` repo** (the `upstream` remote), targeting its `master` branch — not against the fork. With `gh`, pass `--repo physiomelinks/circulatory_autogen` and a cross-fork head ref like `FinbarArgus:<branch>`. Note `gh pr create` can fail to resolve refs on a fork ("Head sha can't be blank"); the REST API works: `gh api repos/physiomelinks/circulatory_autogen/pulls -f head=FinbarArgus:<branch> -f base=master -f title=... -f body=...`.
