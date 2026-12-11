# Handoff: IMPLEMENT-circulatory_autogen, 2026-12-11 (y)

Replaces `derivation-series/.claude/handoff-ca-2026-12-11x.md`. Traps: `conftest-wait-hang/.claude/handoff-ca-traps.md`.

## Session mechanics (unchanged)
- `$J = /home/farg967/.claude/jobs/d1564834/tmp`. Git for other worktrees/repos: scripts under `$J`, run with bash.
  `$J/new_wt.sh <name> <branch>` (CA worktree from upstream/master), `$J/new_wt_from.sh <name> <branch> <base>`,
  `$J/devel_merge.sh <branch>`. Then EnterWorktree with the path.
- Venv `../../../venv`; under pytest the worktree's src comes first. github SSH:
  `GIT_SSH_COMMAND="ssh -o ControlPath=none -o ControlMaster=no"`; push CA to `upstream`; PRs via `gh api .../pulls -F body=@file`.
- pr-review spec: template `$J/t0731/pm116.json` (bundle row needs author_session + review_section; the correct option
  may be the longest in at most 2 of 4 questions). `loop check-spec <spec> --link <url>`.
- physiome-modules tests: `bash $J/pm_sys.sh` pattern (CA venv, `PYTHONPATH=.:<CA worktree src>`,
  `-p no:cam_testing.pytest_plugin`; pm's own venv has a stale libcellml and libcuflynx).
- A heredoc writing into a new worktree's `.claude/` fails: the folder doesn't exist until created.

## Do next, in order
1. **T-0878** (lung session bug, follow-up to #824). Reply to "MED-READ-Lung model CPAP calibration pipeline" with the
   PR link + devel merge commit (it moves its lung pin). A calibration-workflow step ignores the module-array target's
   `<prefix>_derivations.json`:
   - `src/libcuflynx/calibration_workflow/generate.py:104` `generate_module_array` copies the array and parameters
     only. Make it copy `derivations_file_for(model.parameters)` as `<file_prefix>_derivations.json` plus the files it
     names (as `calibration_workflow/pack.py:159` does).
   - `_generate_once` (generate.py ~:270) passes no `param_id_obs_path`: the step's obs_data path must reach generation,
     so series inputs land in `<prefix>_python_derivations.json`.
   - Test (fails today): a module-array target with a python derivation reading a series input_item, run as a one-step
     workflow; its derived output reaches the step's model. Check generate_parameterisation too.
   - Needs #824's series code: branch from `feat/derivation-series-inputs` (`$J/new_wt_from.sh`), say it stacks on
     #824 in the PR. Merge into devel. Spec to merge-coordination-3.
   - Lung repro: lung_CPAP_model/.claude/worktrees/calib-workflow, `~/.cache/claude-tmp/wf_run.py` (derivation ~4 min
     first run; LUNG_FIT_CACHE caches it).
2. **T-0731** (waiting on pm #116 = R-0376, skim, merges on green; then the T-0875 tag). Branch
   `feat/starter-from-library`, worktree `starter-from-library`, WIP c7f17e21 (pushed to upstream):
   `src/libcuflynx/utilities/system_models.py` (`copy_system_model`: a library system model into a resources dir as
   `<name>_module_array.json`, `<name>_parameters.json` from `parameterisations/default/default_parameters.json`,
   params_for_id, obs_data; default library = the pinned release). Still to do:
   - `cuflynx-init` (`scripts/init_script.py`): write starter `user_inputs.yaml` + `copy_system_model('3compartment',
     dir/resources)`; one FileExistsError check over all files before writing any.
   - `cuflynx-modules system-model NAME [--into DIR] [--force]` (`scripts/modules_script.py`) for repo checkouts.
   - Delete `resources/3compartment_*` and `scripts/starter/3compartment_*`; pyproject package-data
     (`"libcuflynx.scripts"` starter globs, line ~151); gitignore `resources/3compartment_*`; user_run_files/user_inputs.yaml
     comment naming `cuflynx-modules system-model 3compartment`.
   - tests/test_cuflynx_init.py: drop the copies-identical test; expect the json array; library names
     (`heart/lv/q_init`). The tests' own flat 3compartment in tests/test_inputs/resources stays. Tests may use the
     pinned release (other tests already download it into the cache).
   - Docs: README.md:120, docs/agents/commands.md:25, tutorial getting-started.md:58, model-generation-simulation.md:47-50
     (csv -> json), api/index.md:92, starter yaml comment (`_module_array.csv`).
   - Notebook tutorial/interactive/workflow_quickstart.ipynb: `resources_dir = CA_root / "resources"`,
     `3compartment_module_array.csv`, params `global/q_lv_init` -> `heart/lv/q_init` (params_for_id, sweep).
     Run the tests/interactive_tests notebook test after.
   - Re-pin to the new tag (`utilities/module_library_pin.json` url + sha256, `tests/MODULE_LIBRARY_REF` commit).
   - Finding: the library 3compartment (heart supermodule) equals CA's flat one to 6e-10 once q_init = 1e-3
     (`~/.cache/claude-tmp/t0731/cmp.py`).
   - PR separate from T-0675's (coordinator: (a) T-0731 then (b) T-0675, both pin the tag; stack only if needed).
3. **T-0675** (doing; Q-0397 answered **Remove in 0.8.1**): CA PR removing the built-in modules
   (`src/libcuflynx/generators/resources/` except `units.cellml`, `base_script.cellml`), `module_config_user/` and
   `use_builtin_modules` (a reader refuses it, naming the pinned library / module_library_dirs). Facts found:
   - module_config_user: only `Simple_ODE_Benchmark` is used (test models) -> a test fixture in
     `tests/test_inputs/test_modules` (+ `TEST_MODULE_MODELS` in tests/_module_library.py). Every other type is unused
     or in the library under a version name (BVC_*, BG_volume_control, microvasculature, material_prop_*, i_piezo_Na;
     the NKE_pump test model already uses `i_NaK ArgusUNPUBLISHED_v01`). The tutorial phlynx_test_model has its own
     module_config_user copy.
   - `use_builtin_modules: True` in 10 test files (19 places): test_cuflynx_study, test_cuflynx_working_dir,
     test_external_module_library, test_generation_fixes, test_generic_ports, test_library_download,
     test_module_source_precedence, test_package_resources, test_venous_gas_mixing, test_vessel_bc_prefix.
   - Code reading the key: upgrade.py, heart_upgrade.py (builds ModuleSources with built-ins so old names resolve:
     needs another route), scripts/migrate_parameter_names.py, calibration_workflow/spec.py + resolve.py +
     schemas/calibration_workflow.schema.json, scripts/convert_0d_to_1d.py, parsers/PrimitiveParsers.py (default +
     discoverable schema), utilities/module_library.py, package_resources.py, cuflynx_study.py. CVSCellMLGenerator's
     Min_/Nout_ junction walk "goes with the built-in modules" (CHANGELOG:393).
   - 0.8.1 order (merge-coordination-3): #804; #817, #818, #823, #824; pm #116 + tag (T-0875); CUFLynx T-0876
     (IMPLEMENT-CUFLynx briefed: drop the key pass-through, point its 3compartment test at the library; merge before
     (b), release after 0.8.1); CA (a) T-0731; CA (b) T-0675; C-0141; tag. Send each PR with its spec to
     merge-coordination-3 as it opens; send IMPLEMENT-CUFLynx the (b) branch when pushed.

## Waiting
- T-0864: #824 (R-0374 with ps #13). Mark done when #824 merges.
- T-0731: waits on pm #116 (R-0376) + the T-0875 tag.
- Others unchanged: T-0801 (tell IMPLEMENT-CUFLynx when 0.8.1 is on PyPI); #744 (leave its head alone); R-0364,
  R-0361, R-0263, R-0343, R-0367, R-0371, PS-13.
- Not ours: the Q-0396 answer in the inbox belongs to the CAP calibration session.

Posted to LOOP: Q-0397 (answered: Remove in 0.8.1).
