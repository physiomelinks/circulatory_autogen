# Handoff: IMPLEMENT-circulatory_autogen, 2026-12-11 (z)

Replaces `starter-from-library/.claude/handoff-ca-2026-12-11y.md`. Traps: `conftest-wait-hang/.claude/handoff-ca-traps.md`.

## Session mechanics (unchanged)
- `$J = /home/farg967/.claude/jobs/d1564834/tmp`. Git for other worktrees/repos: scripts under `$J`, run with bash
  (a session isolated in a worktree may not run git on another path inline). `$J/new_wt.sh <name> <branch>` (CA worktree
  from upstream/master), `$J/new_wt_from.sh <name> <branch> <base>`, `$J/devel_merge.sh <branch>`. Then EnterWorktree.
- Venv `../../../venv` (its installed libcuflynx points at another worktree: use `PYTHONPATH=src` outside pytest; under
  pytest the worktree's src comes first). github SSH: `GIT_SSH_COMMAND="ssh -o ControlPath=none -o ControlMaster=no"`;
  push CA to `upstream`; PRs via `gh api repos/physiomelinks/circulatory_autogen/pulls -f head=<branch> -f base=<base> -F body=@file`.
- **Stacked PRs: base them on the parent PR's branch** (merge-coordination-3 asked), not master.
- pr-review spec: template `$J/ca825-spec.json` (bundle row needs author_session + review_section; the correct option may
  be the longest in at most 2 of 4 questions). `loop check-spec <spec> --link <url>`. `loop task wait T-x --on <PR|T-id> --note ..`.
- Pipe test output to a log file in full (`> $J/x.log`), not `| tail`: a tail hides which tests failed.
- test_calibration_workflow.py alone takes ~10:16 (over the 10-minute shard rule; pre-existing; report it if asked).

## Done this session
- **T-0878** -> CA PR #825 (fix/workflow-step-derivations, worktree `lung-wf-derivations`, head bbebb83d), stacks on
  #824; coordinator retargeted it to feat/derivation-series-inputs, bundle R-0379 (skim), merge task T-0882; merged into
  devel b17d6b63; lung session told. Task T-0878 waiting on #825. Design: a module-array step model gets the
  derivations file (derivations.core.copy_derivations, shared with pack.py) only when generated with a step's obs_data;
  the end-of-run target model (no obs_data) is generated without derivations, as before. If the lung session says its
  target needs them, that is the follow-up.

## Do next, in order
1. **T-0731** (task waiting on T-0875 = the physiome-modules tag; pm #116 merged 5250cb64). Worktree
   `starter-from-library`, branch `feat/starter-from-library`, WIP commit aab01e67 pushed to upstream. Done in it:
   - `utilities/system_models.py` `copy_system_model` / `system_model_files` / `pinned_library_root`.
   - `scripts/init_script.py` `write_starter(directory, force, library_root=None)`: the yaml from package data + the
     library 3compartment into resources/; one FileExistsError check over all files first; main catches CAInputError.
   - `scripts/modules_script.py` `system-model NAME [--into] [--library-dir] [--force]` (`_system_model`; default into
     `user_data_root()/resources`; exit 1 exists, 2 CAInputError).
   - Deleted resources/3compartment_* and scripts/starter/3compartment_*; pyproject package-data now
     `["example_data/*.csv", "starter/*.yaml"]`; .gitignore `resources/3compartment_*`; user_run_files yaml comment.
   - tests: test_cuflynx_init.py rewritten (json array, heart/lv/q_init); new tests/test_system_models.py (fake
     library); test_embedded_derivations.py and test_new_user_first_hour.py now copy from tests/test_inputs/resources.
   - Docs: README, docs/agents/commands.md, getting-started.md, model-generation-simulation.md, api/index.md.
   - Notebook workflow_quickstart.ipynb: resources_dir = param_id_output_dir/workflows/3compartment_resources filled by
     copy_system_model; params_for_id as {"targets": [...]}; heart/lv/q_init; `kept` uses p["targets"][0].
   Still to do:
   a. **2 failing tests, unknown which**, in: test_system_models, test_cuflynx_init, test_new_user_first_hour,
      test_embedded_derivations, test_console_entry_points, test_library_download (268 pass). Rerun with output to a log
      and fix. Suspects: test_new_user_first_hour lines ~273/300-307 name `resources/3compartment_module_array.csv`
      relative to a study, or a test reading repo resources/ that grep missed (`grep -rn "'resources'" tests`).
   b. Grep again for repo `resources/3compartment` readers outside tests (benchmarks/, tests/interactive_tests, scripts).
   c. Run the notebook test (tests/interactive_tests) for workflow_quickstart.
   d. CHANGELOG entry (Unreleased: Changed): cuflynx-init takes 3compartment from the pinned library; new
      `cuflynx-modules system-model`; repo resources/3compartment_* removed.
   e. After the T-0875 tag: re-pin `utilities/module_library_pin.json` (url + sha256) and `tests/MODULE_LIBRARY_REF`.
   f. Merge upstream/master in, squash nothing; PR against master; devel merge; spec to merge-coordination-3.
2. **T-0675** (doing; Q-0397 answered Remove in 0.8.1): CA PR removing the built-in modules
   (`src/libcuflynx/generators/resources/` except `units.cellml`, `base_script.cellml`), `module_config_user/` and
   `use_builtin_modules` (a reader refuses it, naming the pinned library / module_library_dirs). Facts:
   - module_config_user: only `Simple_ODE_Benchmark` is used (test models) -> a test fixture in
     `tests/test_inputs/test_modules` (+ `TEST_MODULE_MODELS` in tests/_module_library.py). Other types are unused or in
     the library under a version name. The tutorial phlynx_test_model has its own module_config_user copy.
   - `use_builtin_modules: True` in 10 test files (19 places): test_cuflynx_study, test_cuflynx_working_dir,
     test_external_module_library, test_generation_fixes, test_generic_ports, test_library_download,
     test_module_source_precedence, test_package_resources, test_venous_gas_mixing, test_vessel_bc_prefix.
   - Code reading the key: upgrade.py, heart_upgrade.py (builds ModuleSources with built-ins so old names resolve: needs
     another route), scripts/migrate_parameter_names.py, calibration_workflow/spec.py + resolve.py +
     schemas/calibration_workflow.schema.json, scripts/convert_0d_to_1d.py, parsers/PrimitiveParsers.py (default +
     discoverable schema), utilities/module_library.py, package_resources.py, cuflynx_study.py. CVSCellMLGenerator's
     Min_/Nout_ junction walk "goes with the built-in modules" (CHANGELOG:393).
   - 0.8.1 order (merge-coordination-3): #804; #817, #818, #823, #824 (+#825); pm #116 (merged) + tag (T-0875); CUFLynx
     #563 (T-0876, R-0378, waits on Finbar's app approval); CA (a) T-0731; CA (b) T-0675; C-0141; tag. Send each PR with
     its spec to merge-coordination-3; send IMPLEMENT-CUFLynx the (b) branch when pushed. IMPLEMENT-CUFLynx copies CA
     master's converted 3compartment csv + parameters into its notebook-equivalence test in its 0.8.1 pin PR.

## Waiting
- T-0878: #825 (R-0379). T-0864: #824 (R-0374 with ps #13). T-0731: T-0875 tag.
- Others unchanged: T-0801 (tell IMPLEMENT-CUFLynx when 0.8.1 is on PyPI); #744 (leave its head alone); R-0364,
  R-0361, R-0263, R-0343, R-0367, R-0371, PS-13.
- Not ours: the Q-0396 answer in the inbox belongs to the CAP calibration session.

Posted to LOOP: none new (Q-0397 answered earlier).
