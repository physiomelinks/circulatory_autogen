# Changelog

Notable changes to libcuflynx (circulatory_autogen). Entries under *Unreleased* ship with the
next release; add to that section as you land a change.

## Unreleased

### Added

- `write_default_set` writes a calibration workflow's run as the parameter set beside it
  (`default_parameters.json`) with a calibration record (`default_calibration.json`, schema
  `calibration_record.schema.json`) holding the sha256 of every workflow input, and
  `default_set_stale` says which inputs changed since, in `libcuflynx.calibration_workflow`.
  Both files are replaced or neither is, through a symbolic link to its target, keeping the
  file's permissions; CUFLynx's chart layout files (`*.layout.json`) are not inputs.
  These replace physiome-modules' own copies in its test package.
- `model_type: cpp` models can be calibrated and analysed: CA runs the generated model through its
  C interface (`solver_wrappers/cpp_helper.py`, built with CMake on first use), reading its states
  and Python derivations of them. Gradients are by finite differences (`do_ad: false`); no
  sensitivities, algebraic variables or `protocol_traces` yet. `solver_info` `MaximumStep` (default
  `dt_solver`) bounds each step and `pre_time_MaximumStep` the `pre_time` warm-up's, when CA runs
  the model (the generated program run on its own steps at `dt_solver`).
- `estimate_distribution`, a workflow step that estimates a distribution over many cells for each
  feature of a template obs_data (the declared protocol and items) from the cells' own obs_data,
  and writes the obs_data that later steps name as their `obs_data_from`. It runs no model. It
  also writes each cell's value, each count family's leave-one-out score, the recorded against
  the simulated input, and a figure. `WorkflowBuilder.add_estimate_distribution`.
- An emulator's cost-weighted metric weights a `gaussian` `distribution_MLE` item by its `sd`.
- A calibration warns, naming the parameter, when `params_to_change` sets a calibrated
  parameter in every sub-experiment: its calibrated value is never used, so the fit returned
  its start value as if it were a result (#971).
- `distribution_MLE`, one cost for a distribution over many cells: `prob_dist_params` names its
  `family` (`gaussian`, `poisson`, `negative_binomial`, `poisson_mixture` or `rate_histogram`)
  and parameters. `cost_kwargs` `absent_at` leaves out a feature the model does not have, such
  as a silent cell's spike peak. `libcuflynx.funcs.distribution_families` estimates the
  distributions from one value per cell and compares count families by leave-one-out score.
- `calc_spike_count_windowed` takes `min_gap_s`: peaks closer together than that many seconds
  count as one spike, so noise on a recorded spike's top is not a second spike. Without it
  every peak counts, as before.
- obs_data `derived_series`: named values computed once from each sub-experiment's outputs,
  in order, before the items. An entry is `{name, operation, operands, operation_kwargs, unit,
  reject_if_true}`; its value (a series or a scalar) is read by data_items and prediction_items
  as an operand and saved with the model outputs, in calibration, sensitivity analysis and
  predictions alike. Operands are model variables, `time`, earlier entries, or a glob pattern
  (`axon/V__cable_*`) passed as one 2D array ordered by the number in each name; a string
  kwarg naming an earlier entry, or a parameter in any spelling (`comp/var`, `comp.var`, with
  or without `_module`), is its value in that sub-experiment, and is differentiated under
  CasADi `do_ad`. A true `reject_if_true` entry fails the run (infinite cost), except in
  CasADi's symbolic cost (gradient optimisers, `do_ad`) and AADC gradients, which refuse a
  `reject_if_true` entry with an error: calibrate those with CMA-ES or the genetic algorithm.
  Myokit forward sensitivities and AADC refuse a cost that reads a derived series. Emulators
  learn items that read derived series like any other (training simulates the model); they
  cannot apply `reject_if_true`, and training warns when an entry has it (#931).
- Built-in operations for derived series: `expression` (arithmetic on parameters and earlier
  entries), `arrival_slope` (1 / conduction velocity along a cable), `gaussian_delay_convolution`
  (a signal spread by Gaussian conduction delays, legs in series) and `weighted_sum`. A derived
  series's operands may be empty, and its kwargs may be lists of names (#937).
- Operations for a peak in a time window, `max_between`, `t_at_max_between` and
  `prominence_between`, and `spike_missing`, a derived series that, with `reject_if_true`, rejects
  a run where a spike fired but never arrived downstream (#939).
- A 1D PDE can be a module of a C++ model (`model_type: cpp`): a module config entry with
  `"module_format": "pde"` names a PDE definition (`<name>_pde.json`, schema
  `pde_definition.schema.json`), discretised by finite differences (or, on its own, by finite
  elements with FEniCSx) and integrated with the 0D model by CVODE. Its values come from the
  parameters file, as a CellML module's do; a parameter listed as a `boundary_condition` is set
  by the module connected to it, and its `point_values` are read by the modules connected to
  them. CellML membranes supply reaction terms on whole domains or on regions of them (#901).
  The module config's `pde` block gives the cell count `nx` along each domain (a count, or
  `{domain: count}`); the spacing is the domain's length over it, so a length changes the
  spacing, not the count. A module-array record's own `pde` block (JSON arrays) replaces its
  module's keys one by one, e.g. `"pde": {"nx": 49}` for one instance; a model with 1D
  vessels refuses it, since its 0D part is written as CSV.
- A PDE definition's domain is a mesh: a `straight_line` from a to b in x (boundaries `start`,
  `end`) or a 2D `rectangle` (boundaries `left`, `right`, `bottom`, `top`); regions are
  subdomains of the same shape and points are coordinates. A 2D definition is discretised by
  finite elements on quadrilaterals, on its own (not yet as a module of a C++ model) (#901).
- The finite-element discretiser gives derivatives by parameters
  (`FiniteElement(...).discretise(sensitivities=[...])`): `system.derivatives[symbol]` holds the
  derivative of every matrix, load, pointwise row, initial value, membrane input and point value
  (values and basis weights) by that parameter, for a domain's length or corner, a coefficient
  (constant or varying in space), a region's bound or a boundary value. Forms are differentiated
  in UFL on the mesh moving with the parameter, so they are exact; they agree with central
  differences of two discretisations.
- Every C++ model gets a C interface, version 2 (`model0d_capi`, built on demand), for
  calibrating it from other programs: whole runs (`cf_run`: the chosen states at given output
  times from a start time and initial states), the parameters-file constants by name
  (`cf_constant_index`, `cf_set_constant`; every one, a PDE's lengths included: `cf_run`
  fails, naming the membrane and node, when the values move a membrane's region onto a node it
  was left off when generated, or a point value off its two nodes),
  initial states (`cf_default_states`, `cf_set_initial_states`; a state whose initial value names
  a constant follows it) and solver tolerances (`cf_set_tolerances`).
- The C interface, now version 3, gives forward sensitivities: `cf_set_sensitivity_parameters`
  names constants, and `cf_run_sensitivities` returns `cf_run`'s states and their derivatives by
  those constants, integrated by CVODES (staggered, with error control) with difference-quotient
  right-hand sides, PDE modules included. The model links CVODES in place of CVODE when the
  SUNDIALS install has it; models with delays, exchanging values with external models, or with a
  PDE point value of a membrane output (read from the last evaluation of the rates) have no
  sensitivities. A run leaves them off, so `cf_step` integrates the states alone, and a difference
  step that crosses a region's placement bound fails the run naming the parameter, keeping its value.
- A PDE point value read between a domain's end node and its end face (the cell grid's last
  half cell) is interpolated with the ghost node the boundary condition gives, so it meets the
  condition: a sealed end's face value is its end node's, a dirichlet end's the condition's.
- **Each step's `step_result.json` records `libcuflynx_version`**, the version that ran the
  step, and a step reused by a later run keeps it. Until now only the run's
  `workflow_result.json` named a version, rewritten by every run, so nothing said which version
  computed an older step (#1119).

### Results that change

- On a CasADi model (`casadi_python`), a derived series whose `operation_kwargs` read a python
  derivation's output gave a wrong cost, with no warning, when a calibrated parameter is an input
  of that derivation (#1080): the output kept the value it had when the cost was first built.
  Calibrations with `sp_minimize` and `multi_start_sp_minimize` minimised that wrong cost, with
  or without `do_ad` (toy model: ended at k 2.11, reported cost 2.88, true cost 43.9), and the
  `do_ad` gradient was wrong too (1.62, right 14.94). The cost is now rebuilt at each new value
  of those parameters, as it already was when `params_to_change` sets the output or its inputs,
  so it and its gradient match the numeric run (`get_cost_from_params`): the toy calibration
  now ends at k 1.036, cost 3.17, its optimum. CMA-ES without `do_ad` was not affected.
- On `CVODE_myokit`, `BE_batched_c` and `CVODES_batched_c`, a model whose equations read time
  gave a wrong result from the second sub-experiment on, with no warning: its clock went back
  to 0 at the start of each one (#987). Its time now continues from the start of the
  experiment's warm-up, as on the other solvers. Runs with several sub-experiments of a model
  with, for example, a periodic stimulus or inflow given as a function of time change, unless
  each earlier sub-experiment (with its warm-up) lasted whole periods. Models whose equations
  do not read time, and experiments with one sub-experiment, are unchanged.
- On `BE_batched_c` and `CVODES_batched_c`, a protocol trace in an experiment with a `pre_time`
  now starts after the warm-up, as on `CVODE_myokit`, not at its beginning (#987).
- **casadi_python's AD cost follows a protocol changed with `set_protocol_info`** after a cost
  was evaluated. An `offline_pre_time` added or removed, or new values under a protocol trace's
  name, left the AD cost and gradient on the graph built before, and a warm-up set after an AD
  evaluation ran at the values that evaluation left (the calibrated values and the last
  experiment's params_to_change values), not at the model file's. Both were wrong with no
  warning. Calibrations and CUFLynx, which build a new engine per step, were not affected; a
  script that reused an engine and changed its protocol was (#1169).
- **A state started from a variable in other units starts from the converted value** on
  casadi_python, solve_ivp, AADC, BE_batched_c and CVODES_batched_c, and on CVODE_myokit when
  the variable is used only as that start: `x` in mm with `initial_value="L0"`, where `L0` maps
  to `L = 0.002` metre, started at 0.002 instead of 2 (libCellML 0.7.2 and Myokit leave the
  factor out). CVODE_libopencor was right. Such a start is now a computed constant `x_start` in
  the state's units, so setting or calibrating `L` moves it too; states in encapsulated
  components included. A variable that is not a state, started the same way, still takes the
  unconverted value, as before. No CellML file in CA or physiome-modules has such a start; redo
  results of a model of your own that has one (#1163).
- **casadi_python calibrates a state from the value it is given.** A state in params_for_id
  started every experiment at its CellML initial value, so with `gradient_method: FD` its local
  sensitivity and cost gradient read 0, and `AD` refused the state. The state now starts at its
  calibrated value in the run and in the AD graph, as on CVODE_myokit, unless params_to_change
  sets it in that experiment.
- **A constant set by params_to_change or by a python derivation no longer moves a calibrated
  state's start**, on any backend, also when the state is calibrated in a group or a modifier
  with constants. It did on every backend but CVODE_myokit (on CVODE_libopencor, for some
  states). On
  casadi_python a state set by `set_param_vals` starts every later experiment there, until a
  later call sets a constant it starts from, or `reset_and_clear` returns it to the model's
  start or the offline warm-up's end. Redo calibrations, sensitivity and identifiability
  analyses that calibrate a state: on casadi_python any state, on other backends but
  CVODE_myokit a state whose start a params_to_change constant sets (#1151).
- **CVODE_myokit's FSA gradient for a parameter in a state's initial value** matches finite
  differences. A calibrated state that a calibrated parameter also starts (a group `[x, x0]`, or
  `x` and `x0` as separate entries) no longer adds `x0`'s term through `x`'s initial value, which
  setting `x` overrides: the cost gradient was twice the true one for the group and nonzero for
  `x0`. Local sensitivity no longer reads 0 for a parameter the FSA cannot take (such as one
  in the dynamics as well as an initial value): it takes it by finite differences, as the cost
  gradient does. A parameter that reaches an initial value through equations (`x` starts at
  `y = 2 x0`) is taken by the chain rule; one whose factor names a constant (`y = b x0`) by
  finite differences, since a protocol or a derivation can change that constant between runs.
- **A series fitted on a segment that `dt` does not divide is compared at the times the solver
  sampled it** (#1136). The cost took sample k to be at `k*dt`, but CVODE_myokit, the CasADi
  helper, the batched C solvers and libOpenCOR space their samples `sim_time/steps` apart there,
  so the data were compared with the model at other times, with no error: a fit to exact data
  over 1 s at `dt` 0.07 gave theta 0.98 instead of 1. Costs, fits and the error vectors in the
  figures change for such segments on those solvers; segments `dt` divides, and AADC and
  solve_ivp, give exactly the costs they did.

- **Figures spread a recorded series over the whole sub-experiment**, not at its own sample
  times, when the data covered less or more than the run. A shorter recording was stretched: a
  280 ms recording in a 305 ms run ended 9 % late, so a good fit looked mistimed. A longer one was
  squeezed: a 3 s recording in a 2 s sub-experiment starting at 1 s ended at 3 s, not 4 s. When
  `obs_dt` differed from `dt`, the saved percent and std errors also compared the data with the
  model at shifted times (5 % for an exact fit in the test). Sample k is now at k * `obs_dt`, and
  the errors use the cost's alignment. The cost was right. Redraw the figures of runs whose data
  were shorter or longer than the run, and rewrite the error vectors of runs with `obs_dt` != `dt`
  (#1070).
- **CVODE_myokit logs every output of a sub-experiment at large protocol times.** From about
  1e5 s into a protocol at `dt` 0.01, 1e4 s at 0.001 and 1e3 s at 0.0001 or less, float rounding
  put the last output time just past the end of the integration, so many sub-experiments returned
  one output too few and the next one started a `dt` early, from the second-last output: its first
  value was 5 % off at `dt` 0.01 for `dx/dt = -5x`. No error or warning. Output times are now built
  on Myokit's own clock. Rerun CVODE_myokit runs whose protocols reach those times for their `dt`
  (#1133).

### Changed

- `BE_batched_c` and `CVODES_batched_c` compute a power with an integer exponent from 1 to 16 by
  multiplications, which is faster for models with Hill terms, also when the exponent is a
  parameter. The values can differ from before in their last bits.
- `BE_batched_c` with `bk_set_stop_at_outputs` (off by default) takes equal steps up to each stop, so
  most steps share their LU factors, also with many steps to a stop. Results with stops change
  within the tolerance; runs without them are bit-identical.
- `BE_batched_c` skips the zeros of the LU factors when it solves for a Newton step, so a model with
  many states in one block runs faster (a neonatal circulation model by about 30%). Results are
  bit-identical.

### Fixed

- A prediction item can read a `derived_series` name, as the tutorial says: it was refused as an
  operand the model does not have (#1072). On `model_type: cpp`, a prediction item reading an
  algebraic variable now says that only states are logged.
- `cuflynx-plot False` (plot without regenerating) runs on a `model_type: cpp` model, with the
  calibrated values set at run time: it failed writing a best-fit CellML file the model does not
  have (#1071).
- A generated C++ model's forward sensitivity run (`cf_run_sensitivities`) that stops, usually
  with `CV_TOO_MUCH_WORK`, names the sensitivity parameters whose value is 0 and what to do:
  their size is unknown, so a tight `atol` can stall the run.
- The finite-element discretiser orders a rectangle's degrees of freedom by y, then x, for every
  width: coordinates differing in their last bits are one row (they could split a row before).
- **A pipeline bundle of a CellML model that imports other files runs** (#1179). The bundle
  copied only the model file, so the default bundle of a generated cellml model (`<prefix>.cellml`,
  which imports its `_modules`, `_units` and `_parameters` files) stopped at any stage that loads
  the model with `'NoneType' object has no attribute 'componentCount'`. The bundle now copies
  every file the model imports, recursively, at its path relative to the model, and refuses a
  model with an import that is missing or outside the model's folder. Only `<import>` elements
  count as imports: a commented-out import or a documentation link is neither copied nor refused.
- **A pipeline bundle with `model_type: aadc_python` runs.** Its `run_pipeline.py` generated the
  Python model only for python and casadi_python, so AADC was given the CellML and every stage
  stopped at the start with `'NoneType' object has no attribute 'loader'`. A python,
  casadi_python or aadc_python model path that is not an existing `.py` file is now refused with
  an error that names it (#1059).
- **CasADi with one constant data_item plots its best fit and writes its error vectors** (#1058).
  Its best-fit constants came back as a scalar, so a calibration wrote no `percent_error_vec.npy`
  or `std_error_vec.npy`, and `plot_outputs` (and a pipeline bundle's script) stopped with
  `IndexError: invalid index to scalar variable`. They now come back as an array of one, as on
  the other solvers.
- **A module library release downloads when the home folder is read-only** (#1125). The cache
  folder could not be made, and the run stopped with `PermissionError`. The download now goes to a
  folder private to the process (mode 0700, removed when it ends), with a warning that
  `CUFLYNX_CACHE_DIR` keeps downloads between runs.
- **An algebraic model that declares a `time` it never uses is refused with the message that
  names CVODE_myokit**, as one with no `time` is, on the batched C, C++ and Python/CasADi
  generators. They gave libCellML's analyser error instead ("The type of variable 'time' ... is
  unknown"), which did not say the model has nothing to integrate.
- **`WorkflowBuilder.write` writes through a symbolic link and never replaces a read-only file.**
  It wrote a new file and renamed it over the old one, so a workflow file (or a step data file)
  opened through a link became a plain copy while the file the link names kept the old content,
  a read-only file was replaced by a writable one, and every file lost its permissions. It now
  writes into the file the link names, keeps that file's permissions, and raises
  `PermissionError` naming a read-only file it would change (one it leaves the same is not
  touched). Every file a write would change (data, functions, workflow and the record of
  them) is checked first, so a refused write leaves them all as they were. (CUFLynx #813)
- **The best-fit figure of a solve_ivp calibration no longer stops with `x and y must have same
  first dimension`** when a sub-experiment's length is a whole number of steps that rounding puts
  just under it (0.29 s at `dt` 0.01): it counted 28 steps where solve_ivp takes 29. Each trace is
  now drawn over its sub-experiment at every sample the solver returns, on every solver (#982).
- **`store_input` makes the input stored last the latest, also within one clock tick** (#1158).
  Storing a content again in the same clock reading as another (fast on Windows, whose clock
  moves in coarse steps) gave both the same `stored` time, and `latest_input` returned the one
  listed later in `inputs/index.json`. `stored` is now later than every other version's
  (its `stored`, else `updated`, else `first_used`, which `latest_input` orders by too), so a
  version only a run recorded, dated in the future, no longer beats a new save. A time in the
  index with an offset or `Z` is compared as local time, and one that cannot be read is skipped.
- Local sensitivity analysis with `include_prediction_items: true` stopped with a `TypeError`
  when the obs_data came only from the file named by `param_id_obs_path` (#976).
- Setting a parameter to a value that is not a number with `solve_ivp` failed with `NameError:
  name 'JJ' is not defined` (#986). The error now names the parameter and the value.
- **A calibration workflow kept in its module library runs again** (#1182). Its first run copied
  the library into its output directory (`workflow_output/<name>/` beside the workflow, inside the
  library): the packed workflow's `modules/` and the study's `inputs/system/`. The next run, or a
  plan, read those copies as the library's own and stopped with "(module) is defined 2 times".
  Scanning a library now skips the folders a run's `inputs/index.json` lists, a run's step folders
  and `_target/` (whose generated models hold units files, so a unit edited in the library after a
  run no longer stops the next run as "defined differently"), and the libraries a
  `calibration_workflow.json` below the library root names inside its own folder; a module missing
  because such a folder holds it is named in the error. A pack holds every units file the scan
  reads, also with the output dir on a module's folder, and leaves runs' output directories out:
  each run's pack would otherwise take every earlier run's output and packs, growing the output
  eightfold a run.
- **A calibration workflow run deletes only the folders a run made** (#1187). A rerun cleared
  `<output dir>/<step id>` and `_target/` whatever they held, so with the output directory set to
  the module library and a step named like a module, the run deleted that module's files. A run
  now marks each folder it makes and clears only marked folders, empty ones, or those an earlier
  release left with a step's `step_result.json` (the target model `workflow_result.json` names,
  also in an output directory moved or copied since). Anything else, a symbolic link included,
  stops the run before it writes anything, if the run would clear it (a run with `only` is not
  stopped by another step's folder). `plan_workflow` lists such folders as `folders_in_the_way`
  when given an `output_dir`; a dry run checks the folder the run would go to. A view
  (`workflow_model`) clears only a view folder it marked. **After upgrading**, the folder of a
  step an earlier release cancelled or failed has no result, so it stops a rerun of that step,
  with a message naming it: delete the folder (it holds no step result) and run again. A view
  folder an earlier release made stops that view the same way.
- **solve_ivp runs a sub-experiment shorter than `dt`, and ends every segment at its stop time**
  (#1122). A segment shorter than `dt` failed with an indexing error. One that `dt` does not divide
  stopped at its last whole step, so the next segment started early. The output times are now
  steps of `dt` spanning exactly `sim_time`, counted so that a whole number of steps is not lost to
  rounding (0.3 s at `dt` 0.1 is 3 steps). That is the grid of CVODE_myokit and the CasADi helper,
  except that those two still lose a step to rounding in some segments (#982). A warm-up no longer
  leaves a sample in the results.
- **On `CVODE_myokit`, `enable_fsa` after an offline warm-up keeps the warm-up** (#1108). A
  script calling `SimulationHelper.enable_fsa` itself after `run_offline_pre_and_set_default_state`
  started every run from the model's initial values, with no warning, and
  `has_offline_default_state()` gave False. Calibrations with FSA gradients were not affected:
  they restored the warm-up themselves, which `enable_fsa` now does.
- **Local sensitivity refuses a parameter with no value in the CellML** (no `initial_value`, no
  equation), naming it. Local sensitivity is taken at the model's parameter values, so it ran at
  0 and failed with "variable ... not found. Did you mean" the same name. Give the parameter an
  `initial_value`, or use the Sobol method, which samples it between its bounds. A state whose
  initial value uses such a variable is refused too; in a group, only the first member needs a
  value (every member starts at it), and in a modifier every target. A constant that
  CVODE_myokit cannot evaluate is now reported as such, not as missing (#1145).

- **CVODE_myokit refuses to run a CellML variable that the model uses but that has no value** (no
  `initial_value`, no equation), naming it and what uses it (#1124). Myokit only warned, and ran
  it as 0, or as time in a model with no state: `R = P/Q` with `Q` unset gave R = inf, 120, 60,
  ... A state's `initial_value` naming such a variable counts as a use, unless a parameter sets
  that state itself. The check is made when a run starts, so a variable a parameter
  (`set_param_vals`, `params_to_change`) or a protocol trace sets before the run still works, as
  before. An `offline_pre_time` warm-up runs before any parameter is set, so there the refusal says
  to drive the variable with a protocol trace or use `pre_time` instead. A variable with no value that nothing uses still
  runs. In a model with no state, an unset variable named `t` or `time` in units of time is the
  model's time (outputs that are functions of time); any other unset variable, in seconds too, is
  an input.
- **A protocol that gives null (the model's value) to a variable with no value in the CellML is
  refused** on CVODE_myokit, naming it, unless a calibrated parameter sets it. It ran the variable
  as 0, with no error, past the check above. So is null for a state whose initial value uses
  such a variable, directly or through other equations, naming that variable; when every such
  variable is calibrated, the state starts at its initial value from their calibrated values. A variable used only in the initial value of a state that is
  calibrated or set in params_to_change is not used, and runs. Before an `offline_pre_time`
  warm-up whose first value is null, a python derivation's output is held at its derivation's
  value (it was held at the CellML's value, or at 0 with none), and a variable with no value is
  left unset, so the check above names it (#1146).
- **casadi_integrator, BE_batched_c and CVODES_batched_c carry a segment shorter than `dt` into
  the next one** (#1132), as CVODE_myokit now does (#1128). Such a segment was not integrated at all: the next
  sub-experiment or experiment started from its start, so 0 to 1.0 s, 1.0 to 1.1 s, 1.1 to 1.4 s
  at `dt` 0.25 gave `x' = -0.5 x` about 5 % high after it, with no warning. Its one output is
  still its start; the CasADi AD graph carries its end too.
- **CVODE_myokit carries a segment shorter than `dt` into the next one** (#1128). Such a segment
  logs only its start, and the next sub-experiment or experiment started from that start, not
  from where the integration ended: 0 to 1.0 s, 1.0 to 1.1 s, 1.1 to 1.4 s at `dt` 0.25 gave
  `x' = -0.5 x` about 5 % high after the short segment, with no warning. The FSA sensitivities
  carried across it now match the state too.
- **A local sensitivity analysis keeps a row for every data_item** (#1121). Two items with the
  same `item_name_for_plotting`, experiment and sub-experiment shared one row, and the second's
  sensitivities replaced the first's in all three `local_sensitivity_*.csv` files. Such labels
  now also name the operation (`x [exp 0, sub 0] [min]`), then, if that repeats too, the
  `data_item_name`. Labels that were unique are unchanged. In `local_sensitivity_signed.csv` an
  item with weight 0 that shares its label with a weighted one gets its operation, then `#k`, so
  the weighted item keeps the Sobol label. **Laplace uncertainties change for such studies:** the
  Fisher information matrix looks its rows up by these labels, so every item sharing one used the
  last item's sensitivities; it now uses each item's own.
- **`reset_and_clear` on the batched C solvers puts back the model's constants** (#1115). It put
  back the states only, so a value set before it (by `set_param_vals` or a protocol's
  `params_to_change`) stayed for the next run that did not set it, as #1096 fixed on Myokit and
  libOpenCOR. A calibration was not affected; a sensitivity analysis or a sequence of protocols
  that leaves a parameter out was.
- **A unit that is not a CellML name is refused as such** (#1117). A unit in obs_data or a
  parameters file is read only as a CellML unit name (letters, digits and underscores; a ratio
  written with `_per_`). Before, a slash, `*`, a space, `.`, `-`, `%` or a non-ASCII letter was
  dropped and the rest read as a product: `m/s` was refused as `meter * second`, `-` was read as
  dimensionless, and some conversions gave a wrong factor (`m/s` to `m_s` gave 1, `um` written
  with `µ` to `m` gave 1, and `%` to `dimensionless` gave 1, so 45 % was scored as 45). These are
  now refused with an error that says to write `m_per_s`, or `dimensionless` for a quantity with
  no unit. Spaces around a name, `''` and `1` (dimensionless), and two identical unit strings
  still convert.
- **Items sharing a label but not a unit get a posterior predictive panel each** (#1110). A
  series and a constant with one label in different units were drawn in one panel, with the
  first item's unit on the axis. Each is now its own feature, `<label> (<unit>)`, in the
  figures and in `posterior_predictions.csv`.
- **Building a `ModuleSources` on a downloaded module release no longer resolves every file
  again** (#1112). A release is unpacked once and never changes, so the realpaths of its folder
  and files, and of the download cache folder, are now resolved once per process, as its listing
  already was (#854). CUFLynx's Workflow view builds one on every describe: with the enterocyte
  study a describe now makes about 140 `realpath` calls instead of about 6100, and a second
  describe takes 0.46 s instead of 0.69 s. A library you edit yourself, and a library folder that
  is a link (which can be moved), are still resolved every time.
- **The posterior predictive figures show the unit of the item they draw** (#1106). When a
  frequency item came first in obs_data with a series' or constant's label and another unit,
  that label's panel of `all_features_kde_grid.png` and its `posterior_<label>.png` showed the
  frequency item's unit. The values were right.
- **`libcuflynx.scripts.heart_paper_plots` is removed** (#1092). The 2021 heart-paper plot
  script called functions with signatures they no longer have and could not run.
- **A Sobol analysis samples the parameters last given to `set_params_for_id`** (#1095).
  Called after `set_sa_options`, it kept sampling the earlier parameters' bounds, with no
  warning, or stopped with a broadcast error when the number of parameters changed.
- **A Sobol sensitivity analysis runs with a modifier parameter** (#1037), e.g. a `scale`
  modifier of a model parameter. It stopped on the first sample with `ValueError: modifier ...
  has no resolved baselines`; theta now multiplies the model value, as in calibrations.
- **On `CVODE_myokit` and `CVODE_libopencor`, a run no longer keeps the parameter values an
  earlier run set** (#1096). A sensitivity analysis or calibration given fewer parameters with
  `set_params_for_id` kept each dropped parameter at its last sampled value (outputs up to 33%
  off, with no warning), and an `offline_pre_time` warm-up run again, after `set_ground_truth_data`
  for example, ran with the last sample's values. `reset_and_clear` now puts every value
  `set_param_vals` wrote back at the model's value, as the CasADi and Python solvers already did,
  and a Sobol sample whose run fails calls it too.
- **Models with Python derivations load on `CVODE_libopencor`** (#1043). Loading one stopped
  with `TypeError: float() argument must be a string or a real number, not 'list'`.
  `get_init_param_vals` of the libOpenCOR helper now gives a number for a name and a list for a
  list of names, as the other solvers do.
- **MCMC posterior predictive boxplots and `posterior_predictions.csv` show each item's own
  simulated and measured values** (#1086). When the obs_data mixed constant, series and frequency
  items, an item could show another item's simulated value, a constant another constant's mean
  and std, or nothing at all, with no warning; or the plot stopped with an `IndexError`.
  Frequency items are left out of these plots and the csv, with a printed message: their
  simulated value is one amplitude per frequency, which one box cannot show.
- **`modify_params_and_run_and_get_results` with relative factors scales the value as loaded**
  on `CVODE_myokit`, `CVODE_libopencor` and the batched C solvers (#1084). On `CVODE_libopencor`,
  and on the batched C solvers for an initial state, it scaled the value the previous call or
  `set_param_vals` had left, so repeated calls on one helper gave different results. After an
  `offline_pre_time` warm-up, a factor on a state now scales its loaded initial value, not the
  warmed-up one. A grouped row now scales each of its members; before, it stopped with a
  `TypeError` on every solver.
- **A calibration of a python derivation's input together with its output is refused at
  setup** (#1082). With `drv/k` and `cell/tau` both in params_for_id, where a derivation sets
  tau = k q, the run used k q while the calibrated tau was searched as a flat dimension, with no
  warning (and a derived series read the calibrated tau). A `CAInputError` now names both: keep
  the input, with the output derived from it, or the output alone. A modifier of the input
  counts as the input.
- **A Sobol sensitivity step refuses the same setup** (#1088). It sampled tau and k together
  and reported tau's indices as 0, with no warning, since the derivation set tau from k on
  every run. It now stops with the same error before it writes its design.
- **MCMC runs when a `frequency` item's `weight` or `phase_weight` is a list**, one per
  frequency (#1021). It stopped at its first likelihood evaluation with `ValueError: setting an
  array element with a sequence`. Each entry is now set to 1, and a 0 still leaves its frequency
  out of the likelihood.
- **A moved or copied study reads its own files** (#1001). After the folder holding a
  workflow, its module library and its results was moved, a `uq` step on a shared fit (or a
  fit after a reduction) run alone stopped with `FileNotFoundError` on the old folder's
  params_for_id; in a copy it read the original's file. The provenance graph compared the
  original's inputs, so a file changed in the copy showed as current, and a refusal to reuse a
  result named the original's file. Each now reads the files where the study is now.
- **On `CVODE_myokit`, every run after an offline warm-up starts from its end state** (#1091).
  `reset_and_clear` went back to the model's initial values, so a run right after it, such as
  the second `modify_params_and_run_and_get_results` after `offline_pre_time`, started cold with
  no warning. It now keeps the warm-up, as the other solvers do. Protocol runs were not affected:
  they call `reset_states` first, which restored the warm-up.
- **On `CVODE_myokit`, a trace set or ended after an offline warm-up keeps the warm-up** (#1100).
  Every run after the first started from the model's initial values, with no warning, and
  `has_offline_default_state()` gave False. Only scripts calling the helper directly were
  affected: calibrations, Sobol and `ProtocolRunner` run the warm-up after setting the protocol.
- **A workflow packed on Windows opens on every system** (CUFLynx #765). `pack_workflow` (and
  CUFLynx's workflow export) wrote the names in the packed `calibration_workflow.json` with `\`
  on Windows, as in `inputs\_target\chain_parameters.json`, so macOS and Linux could not find
  the files. A pack now names its files with `/` on every system. A pack made on Windows by
  0.9.3 or earlier still opens: a relative name with `\` that is not a file as written is
  read with `/`.
- **A study written on Windows opens on every system** (#1102). A study manifest
  (`*_cuflynx_study.json`) and its working dir's `inputs/index.json` named their files with
  `\` on Windows. They now use `/` on every system. A study written on Windows by 0.9.3 or
  earlier still opens elsewhere, and on Windows its stored inputs are reused, not copied again.
  On other systems, pruning such a study keeps the inputs it names, a rerun updates its
  entries rather than adding a second one, and its runs are listed and exported in full. A zip
  exported on Windows holds the hash of each yaml it rewrote.
- **A units name that is celsius in one library file and kelvin in another is refused again**
  (#911). Since 0.9.0 (#908) the two were taken as one unit and the first definition kept, so a
  temperature read by modules of both files was 273.15 off in one of them, with no message. Units
  made from them, such as joule per celsius and joule per kelvin, are refused too: give both files
  the same definition.

## 0.9.3 — 2026-12-26

Fixes results that were wrong with no warning: CasADi calibrations, gradients and sensitivities,
workflows and generated models with Python derivations, and `ProtocolRunner` runs that kept an
earlier run's values or skipped `offline_pre_time`. Rerun the calibrations each entry under
*Results that change* names. Models now build offline and on Windows without long paths, and
module CellML files that failed to generate now do. No input format, dependency or
minimum-Python changes (Python >=3.10; `[emulation]` and `[all]` need <3.13). CUFLynx 0.8.0 pins
it.

### Results that change

- **A `ProtocolRunner` used for more than one protocol kept what an earlier run set**, with no
  warning, on `CVODE_myokit` and `CVODE_libopencor`: a constant of `params_to_change` or a value
  of `id_param_vals` stayed set in a later run that did not name it, and on `CVODE_myokit` a
  traced input stayed bound to its trace. On every solver, a run that stopped with an error left
  its parameters and initial states set. Each run now starts from the model file's values, as on
  a new runner. On `casadi_integrator`, a protocol whose traced input started at the number an
  earlier protocol gave that input also kept the earlier warm-up. Calibration was right. Rerun
  protocols that shared a runner (#1053).
- **A calibration or sensitivity workflow of a CellML model with Python derivations ran on the
  model's stored values, with no warning,** in 0.9.0 to 0.9.2. The workflow's copy of the model left
  the derivations' files behind, so a calibrated parameter that a derivation reads did nothing. The
  files now go with every copy: each step's and the target's model, `<model>_calibrated.cellml`, a
  packed workflow and a run's stored inputs, a pipeline bundle, and a model `store_input` stores. A
  value that a step calibrated or set is not derived again, as in a module array, and editing a
  derivation's function makes the workflow's steps stale. The target's parameters list each derived
  value at every step's values together. Run such a workflow again (#1055).
- **`ProtocolRunner` ignored `offline_pre_time`**, with no warning, so a protocol run (a plot in
  CUFLynx, `run_prediction_items`, a sweep) started from the model's initial values where the
  calibration started from the warm-up's end state, and showed another cost. It now runs the
  warm-up once per protocol, at the model file's values, as calibration does, and refuses it in
  the same cases: a run that sets a state's initial value, and external models (#1048).
- **`null` in `params_to_change` ignored the calibrated value when `params_for_id` names the
  parameter differently**, such as `global/G` and `parameters_global/G`: the calibrated parameter
  did nothing where it is null, with no warning. Every name of a parameter now counts as that
  parameter, also in the pooled output figure and in the check that refuses a Myokit FSA
  gradient of a calibrated parameter set to a number (#1046). That figure also places a null
  parameter calibrated by a modifier at the modified value, not at the modifier's.
- **A repeated run on one CasADi simulation helper was wrong.** After `reset_and_clear()` and
  `update_times()`, the next run started from the last run's end state instead of the model's
  initial state, with no warning. Plain runs without a protocol were affected, such as CUFLynx's
  live plot with the CasADi solver. Runs with a protocol and calibrations were right (#1044).
- **A generated model with Python derivations ran on the parameters file's values, with no
  warning, when it was opened without its `<prefix>_python_derivations.json`** (a copy of the
  `.cellml` alone, or `<prefix>_flat.cellml` even with the file beside it). Such a model now names
  its Python derivations and is refused without their files; the flattened model runs them; and
  the `.cellml` holds the derived values. Generate the model again, and rerun results from a copy.
  `derivations.runtime.python_derivation_files` lists the files a copy needs and
  `copy_python_derivations` copies them; an OMEX archive's are extracted with its model (#1036).
- `casadi_python` with `do_ad: true`: the cost and gradient of a parameter that a python
  derivation reads were wrong (the gradient was 0, so a gradient calibration did not move the
  parameter), and so were its observable sensitivities, on `CVODE_myokit` (FSA) too, which local
  sensitivity analysis and the Laplace approximation use. The derived value now follows the
  calibrated ones, and those sensitivities are taken by finite differences. Rerun such an
  analysis (#1030).
- With a CasADi model, `get_cost_from_params` returned `nan` once the same engine had computed a
  gradient or `get_cost` (#980). It now returns the simulated cost. Gradient-based calibrations
  take theirs from `get_cost`, which was right.
- On the `solve_ivp`, `casadi_python` and `aadc_python` backends, a python derivation's output
  went back to the parameters file's stored value after each experiment, so every cost after the
  first could be wrong, with no warning. It now keeps the derived value. Rerun a calibration,
  sensitivity analysis or MCMC on these backends that calibrates an input of a python derivation,
  or sets one with `params_to_change`. `CVODE_myokit` and the batched C solvers were right
  (#1028).
- **Laplace uncertainties and local sensitivities from CasADi (`AD`) were wrong when the
  data comes from several sub-experiments; run them again.** Every observable got the
  sensitivities of the last sub-experiment. Costs, gradients and best fits were right (#970).
- **`local_sensitivity_relative.csv` and `local_sensitivity_signed.csv` were wrong with every
  solver when the data comes from several experiments or sub-experiments; run them again.**
  Every observable was divided by its value in the first sub-experiment instead of its own
  (#970).
- A calibration workflow's target, and the step's result, now hold the values the step's own
  CellML derivations give at the best fit, as they did for Python derivations. Before, the
  target kept the parameters file's stored value, so it was not the fitted model.
- `cuflynx-derive` gives an obs_data input the parameters file's `derivation_<name>/<input>`
  value when the file has one, as the generated model does.
- In a chain of derivations, a derivation reading a parameter that the parameters file keeps
  (origin `calibrated` or `set_by_hand`) now reads the kept value, as the generated model does.
  Before, `cuflynx-derive` and a workflow's target used the value the earlier derivation
  calculated. Re-run `cuflynx-derive` if a derivation of yours reads the output of another
  derivation that you calibrated or set by hand; other derived values do not change (#954).
- A model's own CellML derivation that reads a global written `global/X` now reads its value,
  so the derivation's outputs and the best fit change.
- On `solve_ivp` and `casadi_integrator`, calibrating or setting the constant that initialises a
  state now moves that state whatever the constant is called. Before, `solve_ivp` needed the name
  `<state>_init`, and CasADi a name containing "init", a constant no rate reads, and only one state
  started by it; otherwise the state kept its old start with no warning, so the cost, gradient and
  best fit were wrong (#965).
- On `solve_ivp`, `casadi_integrator`, `CVODE_libopencor` and AADC, a state set in
  `params_to_change` beside the constant that initialises it keeps its own value, or the loaded
  one for `null`, in either order. Before, the one listed last won (#966).
- CasADi's cost and gradient with `offline_pre_time` start from the warm-up's end state after
  every reset; a later evaluation could start from the model's initial constants instead (#965).
- **CasADi calibrations whose `params_to_change` sets a state were wrong; run them again.** With
  `casadi_python` and `do_ad: true`, the runs did not start from the values given for the state,
  so the cost, gradient and best fit were wrong (#962). Other
  solvers and `do_ad: false` were right for a state set this way. Setting the constant that
  initialises the state instead was right only for some constants, as described above (#965).
- **CasADi calibrations with a grouped row were wrong; run them again.** This affects
  `casadi_python` with `do_ad: true` and a `params_for_id` row that names several parameters for
  one value, in 0.3.0 to 0.9.2 (#961). From the second evaluation on, the cost, its gradient and the
  observable sensitivities used wrong values for some parameters, so the best fit and its
  reported cost were wrong. Modifiers, other solvers and `do_ad: false` were right.
- **With a CasADi model, the `offline_pre_time` warm-up ignored a traced input's first value**, with
  no warning: the input kept the model's own value, where `CVODE_myokit` holds it at the first
  value of experiment 0. The two solvers calibrated from different states and gave different
  costs. Rerun a `casadi_integrator` calibration that has both a warm-up and a trace. On
  `CVODE_myokit`, a warm-up no longer fails when that first value is `null` (#1052).
- A Python derivation's input or output may be named as the generated model names it
  (`parameters/k_derivation_C_T`, `parameters_global/G`) in `set_param_vals`, `params_to_change`
  and `params_for_id`. Before, setting an input by that name did not run the derivation, with no
  warning: the model kept the output's old value.

### Fixed

- A calibration or protocol run with `offline_pre_time` on `BE_batched_c` or `CVODES_batched_c`
  now stops with a message that names the solver and says to use `pre_times`. Before, it stopped
  with an `AttributeError` (#1054).
- `params_to_change` giving a protocol trace to a parameter that a python derivation reads is now
  refused, naming the derivation. Before, the derivation's output silently stayed at its last
  value, so the costs were wrong; write such a derivation as a CellML derivation (#1029).
- A calibration workflow's target was generated with the stored value of a parameter a CellML
  derivation sets, not the value at the best fit, and its generation failed when the
  parameters file gave a derivation's own parameter (`derivation_<name>/<symbol>`). The
  target now gets the derived values, and leaves out the derivations' own parameters and a
  global that only a derivation reads. A derivation reading a Python derivation's output, or a
  global only another derivation sets, now gets that value, and a target value that cannot be
  derived stops the workflow instead of keeping the stored one. A derivation reading a value
  that a module library's derivation gives reads it from the step's calibrated model, so the
  target gets the fitted model's value; before, the workflow stopped after the fit (#950).
- A CellML derivation in a model's own derivations file that read a global constant written
  `{"parameter": "global/X"}` got no value for it, and the calibration went on as if its
  output were 0 with no error. `global/X` and `X` now both name the global (#949).
- A derivation input naming a parameter that no module of the model has and the parameters
  file does not give is now refused when the model is generated, naming it, instead of
  failing later as an unset value (#949).
- **`null` in `params_to_change` is the parameter's own value**: the model's, or the calibrated
  value when the parameter is calibrated or passed to the run, whatever an earlier run or
  `set_param_vals` wrote. On a parameter a Python derivation sets it is the value the
  derivation gives in that sub-experiment. On a state it is the starting value in the model file, even when the
  constant that sets that start is changed or calibrated. Before, a `null` entry stopped the run
  with an error on every backend. The `CVODE_myokit` sensitivity (FSA) gradient now refuses a
  calibrated parameter that `params_to_change` sets to a number, where it gave a wrong, non-zero
  gradient. AADC's forward run still does not carry the state across sub-experiments (#943).
- A calibration workflow's pooled best-fit figure puts a `null` of `params_to_change` at the
  value of its own sub-experiment; it used the experiment's first value for all of them (#1041).
  Where the saved outputs do not hold that value the point is left out, with a warning. That is
  every `null` after the first sub-experiment on CasADi, whose outputs hold a constant for the
  first one only. For your own figure functions, `model_params` of the `best_fit` input now
  holds a list per parameter, one value per sub-experiment (None where it is not known).
- A parameter with a `modifier` can be calibrated with the `solve_ivp`, `CVODE_libopencor` and
  AADC solvers, which refused it.
- Generation failed with `UnboundLocalError` for a module whose CellML file has a comment
  containing the word "component" above its first component (#946). The header is now
  skipped up to the first `<component name`.
- A module CellML file whose `<component>` gave `name` after another attribute (`id`,
  `cmeta:id`), on the next line or in single quotes was not copied into the generated model,
  so generation failed with "requires component named ... which cannot be found" (#955).
  A component is now found by its start tag wherever `name` stands.
- **A model builds offline from a module library you give, on first use.** With an empty cache
  and no network, building a model failed with "could not download module library" even when
  `module_library_dirs` or `external_modules_dir` named a library. It now warns
  (`PinnedLibraryUnavailableWarning`) and goes on without the pinned physiome-modules release.
  With no library given, or with a downloaded archive that fails its sha256, it is still an error.
- **The physiome-modules download works on Windows without long paths turned on.** Most of the
  release's files had paths over Windows' 259 characters in the cache, so on a default Windows
  install the library could not be read after downloading. A release is now unpacked into
  `<cache>/lib/<first 12 hex digits of its sha256>/`, without the archive's top folder. The longest
  path is then 258 characters for a 20-character user name, Windows' longest. A release in the old
  `<cache>/module_libraries/` folder is downloaded again on first use; that folder can be deleted.
  The Windows CI job now downloads and reads the pinned release with long paths off.
- **A calibration workflow of library modules runs from the pinned physiome-modules release**
  when it names no `module_library_dirs`; before, it was refused with "uses a library module but
  names no module library". It is still refused when this libcuflynx pins no release, and a
  pinned release that cannot be downloaded says so. Its steps record the pinned release as their
  module library, so a new pin marks them `library_changed`.
- **A calibration workflow of CellML or external model files runs offline** when it names no
  module library. It reads no modules, but resolving it looked up the pinned physiome-modules
  release, so with an empty cache and no network it failed with "could not download". It now
  never asks for the release.

### Known limits

- Setting a Python derivation's input and its output in the same call uses the output's value
  only when the input did not change in that call; otherwise the derivation overwrites it (#985).
- `plot_outputs()` stops with an error after a CasADi fit with two sub-experiments per
  experiment. The fit and its cost are right (#1040).
- A model with Python derivations does not load on `CVODE_libopencor` (`TypeError` in
  `attach_python_derivations`) (#1043).
- Plots spread a recorded series that is shorter than the run over the whole run, and show a
  wrong percent error when `obs_dt` differs from `dt`. The calibration cost is not affected
  (#1070).

## 0.9.2 — 2026-12-23

Fixes two calibration errors that gave wrong results with no warning. No input format,
dependency or minimum-Python changes (Python >=3.10; `[emulation]` and `[all]` need <3.13).

### Results that change

- CasADi calibrations whose sub-experiments set different `params_to_change` values now
  evaluate each sub-experiment at its own values, so their cost, gradient and best fit change.
- In a model CA generated and PhLynx sent back, `<instance>/<param>` now sets that instance's
  parameter, where before it failed or set another instance's.

### Fixed

- CasADi calibrations (`casadi_python`, with `do_ad` or a gradient optimiser) evaluated every
  sub-experiment at the last sub-experiment's `params_to_change` values when they differed
  between sub-experiments, giving a wrong cost and gradient with no warning. Each
  sub-experiment now uses its own, and a calibrated parameter that `params_to_change` sets
  gets gradient 0 (#932).
- **A model CA generated and PhLynx sent back resolves its instance parameters again.** PhLynx keeps
  CA's names (`C_aortic_root`) in its `instance_parameters` component; `aortic_root/C` now finds
  them, before a bare `C` that belongs to another instance. Before, setting or calibrating such a
  parameter failed, or changed the other instance's (`parameter_names.HOISTED_PARAMETER_CONVENTIONS`, #934).

## 0.9.1 — 2026-12-22

Fixes a calibration that could stop on Windows with `PermissionError: [WinError 5] Access is
denied`. No input format or result changes; nothing changes on Mac or Linux.

### Fixed

- **A file rewritten during a run is replaced again for up to 2 s when Windows refuses the
  replace** because another program (often an antivirus or indexing scan) briefly has it open.
  0.9.0 raised at once, so CMA-ES stopped while it was saving `best_param_vals.npy`. The retry
  covers the best-so-far `.npy` files, `progress.json`, the calibration workflow's JSON files
  and step logs, the MCMC chain and Myokit's prepared models
  (`libcuflynx.utilities.atomic_files.replace`).

## 0.9.0 — 2026-12-22

The first release since 0.8.0 (0.8.1 was never published; its changes are here). It adds shared fits of
several models in one calibration workflow step, obs_data items in any unit of their variable's
dimension and port types on module-array connections. Every model is now generated from the
physiome-modules release libcuflynx pins. It changes input formats and some results: read
**Before you upgrade** and **Results that change** first.

### Before you upgrade

- **`user_inputs.yaml` no longer holds `pre_time` or `sim_time`**: every run takes its times from
  the obs_data's `protocol_info`. `cuflynx-upgrade user-inputs <user_inputs.yaml>` moves them
  (#597).
- **Delete `use_builtin_modules`** from user_inputs files, workflows and `ModuleSources` calls:
  either value is refused. Models are generated from the pinned physiome-modules release
  (v2026.12.2) plus `module_library_dirs`, `external_modules_dir` and `module_config_user/`.
  libcuflynx ships no modules of its own; its `module_config_user/` types are in the library
  (`arteriole`, `venule`, `vein` and `capillary pv/vv_micro` in uL rather than m3).
- **Junction modules** (`Min_`, `Nout_`, `MinNout_` types) are refused: convert the model with
  `cuflynx-upgrade junctions` (#829). A module version the library renamed is refused, naming
  what it is now (#832).
- **`plot_type` `separate_vs_subexp` and `separate_vs_params_to_change`** (written by CUFLynx
  from 10 December 2026) are refused when an obs_data is read: change them to `pooled`.
- **A model with a delayed module (`delay_info`)** is generated as `model_type: cpp`; `cellml`
  and `python` are refused.
- **`sp_minimize` and `multi_start_sp_minimize` with `do_ad: true`** are refused on a model with
  no exact gradient; set `do_ad: false` to run them on finite differences.
- **The AADC gradient** refuses a protocol with several sub-experiments or cost experiments
  (#258) and a params_for_id grouped row or modifier (#391).
- `resources/` holds only the 3compartment example (`cuflynx-init` copies it from the module
  library); the test models are in `tests/test_inputs/resources/`.
- Python names: `derivations.is_calibrated` / `calibrated_outputs` are `is_kept` /
  `kept_outputs`; `package_resources.builtin_module*` are `generator_resource` /
  `generator_resource_path`; `launcher_environment` is in `libcuflynx.utilities.mpi_utils`.
- The module config, module array and parameters schemas are physiome_schemas v0.2.0.
- **A generated model's CellML name is its `file_prefix`** (`N_3compartment` for `3compartment`),
  not `CardiovascularSystem`: a script or tool that looks the model up by that name needs the new
  one (#893).
- **A provider api's chamber-enum macro** is `CVS_WITH_<NAMESPACE>` (or the api's
  `chamber_enum.build_macro`), not `CVS_WITH_LIFEX`: build the 3D heart model with the new macro
  (#895).

### Results that change

- **A Laplace uq step whose covariance is not positive definite fails** and names the parameters
  along which the best fit is not a minimum. Before, it stored the distribution and its samples,
  which a later step could take as a prior. The Laplace warning now checks the eigenvalues, not
  only the variances (#915).
- **CMA-ES on several ranks** rounds its population up to a multiple of the rank count (16
  ranks: 17 candidates a generation, now 32) (#837).
- **The `*_in_range` and windowed operations** include their window's end sample: a feature can
  move by one sample.
- **A calibrated parameter a python derivation sets** starts from the derivation's value.
- **`CVODE_myokit`**: setting a constant moves a state whose initial value depends on it through
  computed variables; calibrating such a constant changed nothing before.
- **casadi_python** differentiates through a state's initial value whatever its init parameter
  is called, and a warm-up or sub-experiment carry moves such a state (#362).
- **python, casadi_python and aadc_python** keep an offline warm-up on every evaluation, not
  only the first (#267).
- **AADC**: `semi_implicit_signed` computes the rates at each sub-step's time (#359), a tape is
  recorded again when a value it holds changes (#265), and `implicit_euler_ift` raises when a
  step's solve stops unsolved (#348).
- **Runs on a trained emulator** use the `min_r2`, `out_of_bounds` and `fd_rel_step` it was
  trained with when the run sets none.
- **`sp_minimize` with `do_ad: false`** takes its finite-difference step backward at a
  parameter's maximum; `multi_start_sp_minimize` no longer falls back to finite differences
  silently, and profile likelihood re-calibrations use the exact gradient again.
- **Reported errors**: a data_item with reference value 0 has a percent error of NaN, and an
  item referencing another sub-experiment shows the value the cost scored. The fits are
  unchanged.

### Added

- `CVS0DParamID.evaluate_features(param_vals)` returns `{data_item_name: value}` for every
  constant data_item, evaluated as the cost evaluates it, and every scalar prediction item, from
  one simulation at `param_vals` (#546).
- A working dir tracked by git can keep one copy of each input (`cuflynx_study.keep_one_copy`,
  recorded as `"copies": "one"` in `inputs/index.json`): an input inside it, or inside a study
  nested in it, is used where it is, one outside it has one folder `inputs/<kind>/<its name>/`
  overwritten when it changes, and a calibration workflow inside it is not packed. A rerun after
  an edit adds no dated folder (#896).
- In a one-copy working dir inside a git repository, each `runs` and `sensitivity` entry of the
  study manifest records `git` when the run starts: the `commit` and, in `dirty`, each of its
  input files that differs from it (path relative to the repository: sha256, or null when
  deleted). Inputs used in place change with later edits; this tells whether a commit holds the
  inputs a run read (`cuflynx_study.git_record`, #899).
- A module-array connection may name the port types it couples:
  `{"name": "aorta", "port_types": ["vessel_port"]}` in `inp_instances`/`out_instances`
  (physiome_schemas module_array). Without them a connection couples every shared port type, as
  before. The two sides must agree, and each type must be on both modules' facing ports.
- A `shared_fit` calibration workflow step fits two or more `parts` together in one fit, each
  a model with its own obs_data and params_for_id given inline in the step, over the mean cost
  of all their observables. The parts are not steps and are not fitted on their own first: the
  fit starts from each part's model values and shows as one step in the workflow. Each group of
  `tie` names target values that are one parameter of the fit, so separate module models can
  share a constant the target holds once. Its values pass to later steps and the target as a
  calibration's. Part `p` writes to `<step>/parts/p` and is viewed
  (`workflow_model(..., '<step>/p')`) as its own model with the values the shared fit gave it,
  its outputs and the shared fit cost history beside them; builder
  `add_shared_fit(id, parts, tie=, fixed_from=, settings=)` (#882).
- A shared fit step's cost (`SharedFitCost`) has a log posterior, which MCMC or the `likelihood`
  objective can use: the sum of its parts' log likelihoods plus one prior term per slot, so a
  tied value's prior counts once and must be the same in every part. Built on parts made with
  `MCMC.from_param_id`, each likelihood is the one that part's own MCMC samples (weights
  flattened). `ParamID.lnprior_term`, `prior_spec` and `joint_lnprior` give a part's prior
  term by term.
- A `uq` workflow step with no model, whose `result_from` is a shared fit step, samples the joint
  posterior of its parts with MCMC from the shared fit, and stores it as its distribution, one
  parameter per shared fit value (`shared_fit_cost.shared_fit_mcmc`; builder `add_uq(id, result_from=...)`).
- `cuflynx_study.working_dir_runs` lists a working dir's runs (manifest `runs` and
  `sensitivity` entries, and each calibration workflow's run folder) with their time, size and
  status, locking a workflow step's run while a later step or the target takes from it, and
  `cuflynx_study.prune_working_dir` deletes the runs not kept, the input versions only they
  used and their manifest entries (`dry_run` says what it would delete), for preparing a
  working dir for export (#878). A packed calibration workflow that a later pack replaced and
  no manifest names goes too. `export_working_dir(..., leave_out=)` can keep the traces of
  sweep and simulate steps (`'traces'`) or every run (`'results'`) out of the zip.

- `optimiser_options` `save_all_outputs` (default true) turns off the best fit's
  `all_outputs_with_best_param_vals_exp_<e>.npz` (and its `_plot` copy), and
  `all_outputs_variables` keeps only the variables it names besides time and the obs_data
  operands. Every `param_id_method` reads both, and `PARAM_ID_METHODS` lists them. A `best_fit`
  workflow figure of a step that saved no npz says why (#858).

- A calibration workflow run ends by drawing the trace plots of every calibration step it ran
  into the step's `plots_param_id/` (png and pdf), with no figure step; a plot that cannot be
  drawn is a warning. Each is the model's trace over the whole experiment with the inputs that
  change in it on strips above, its subexperiments as labelled phases, each target's ±1 std
  band, a legend naming each target's source and whether it is fitted (weight 0 or a std of
  1e10 or more is not), and a title naming the data: the rules CUFLynx's trace view uses
  (`libcuflynx.param_id.trace_plot_rules`). `figures.write_trace_plots(run_dir, step_id)`
  redraws a finished run's; the `best_fit` standard figure draws the same pictures. obs_data
  `protocol_info.subexperiment_labels` names the phases (T-1070).

- A calibration workflow's selection step of one instance may name a `parameterisation` of the
  instance's module (`{"select": ["Kir"], "parameterisation": "hansen2002"}`; the builder's
  `selection(..., parameterisation=)`), found where that module keeps its parameterisations.
  The step starts from its values in place of the target's for that instance, for that step
  only; its calibrated values reach the target as a selection's do (#848).

- A calibration workflow step may write `"fixed_from": "all"`: every calibration, set and
  combine step listed before it whose values reach the target, in workflow order (not a point
  step, nor the inputs of an earlier combine step). A whole-model calibration after per-module
  ones then needs no new `fixed_from` entry for each new module step. The plan, the workflow
  view and the methods report list the steps it names (#849).
- A module array naming a module version that a module library's `version_renames.json`
  renamed raises `CAInputError` naming the type and version it is now (following renames of
  renames) and the reasons given, instead of saying only that the combination doesn't exist.
  The file is read from each `module_library_dirs` entry (or its `modules/` folder), each
  `external_modules_dir` and the pinned physiome-modules release (#832).
- A calibration workflow's plan lists a value the target takes from its module library only
  if some model of the workflow uses it: the target's or a step's, as generated. A port
  default that a connection replaces in every model is left out; one a step uses (running a
  module with the port unconnected) stays. A uq step's entry gives its parameters as
  `estimates`, and each `target_values` row lists the uq steps that estimate it as
  `estimated_by`, beside `calibrated_by`.
- Each `target_values` row of a calibration workflow's plan says where the value is used and
  what replaces it: `used_by`, the steps whose model uses it, in the run's order; `in_target`,
  whether the target's model keeps it (False for a value only a step's model uses, as a port
  default a connection replaces in the target); `set_by`, the set steps that give it a value by
  hand, beside `calibrated_by` and `estimated_by`. A set step's entry gives its parameters as
  `sets`. A target whose derivation reads an obs_data input is generated with a step's obs_data
  to find the names it keeps.
- `cuflynx-upgrade obs-data` renames an obs_data item's older keys: `variable` to
  `data_item_name` (a name shared by several items gets the item's ` sub<k>`, then
  ` exp<e> sub<k>`, so that names are unique; a prediction item's `variable` is also its
  `operands`), `name_for_plotting` to `trace_name_for_plotting` and `dt` to `obs_dt`. The reader
  refuses an item with `variable` or `name_for_plotting` naming the command. `--user-inputs` is
  needed only for a file without `protocol_info`.
- A generated model's `python` derivations run at run time: the simulation helper calls each
  at the start and whenever a parameter it reads is set, and sets its outputs, so a calibration
  may vary their inputs (`derivations.runtime`). Their obs_data inputs and fixed constants are
  parameters `derivation_<name>/<symbol>`, as an embedded derivation's are, listed in a workflow
  plan's `target_values` with `constant_of`. A python derivation's `fixed_constants` give a
  `value` and `units`. Generation writes `<prefix>_python_derivations.json` beside the model.
  The gradient for a calibrated parameter a python derivation reads is taken by central finite
  differences on the cost.
- An obs_data item that reads one model variable directly (no `operation`) may be in any unit
  of the variable's dimension (#243). Its value and std are converted to the variable's units
  for the cost (from the model's CellML units, else pint); calibration plots and the posterior
  predictive draw it in its own unit, and validation of a prediction item compares in its
  unit. A unit of another dimension, or a distribution item in other units, raises
  `CAInputError`. Items with an operation, and external_python models, are not converted.
- A calibration workflow plan's `target_values` lists every embedded derivation's own
  parameters (`derivation_<name>/<symbol>`, an obs_data input or a fixed constant), with
  `constant_of` naming the derivation (None for every other row), so a front-end can offer them
  to calibrate or set by hand. One the parameters file does not hold has its derivation
  model's value, or None when it is read from obs_data.
- Each of a calibration workflow plan's `target_values` names the derivation whose output it is
  in the generated model, `derivation` (the target's own derivation, or a library one as its
  instance's, `heart/la_E_A`), None where no derivation sets it or its value is calibrated or
  set by hand (`derivations.embed.derived_outputs`).
- `cuflynx-upgrade heart` gives a flat heart the parameterisation its `renames.json`
  `heart_versions` entry names (`"parameterisation": "LVprop"` for `vp_LVprop`, once the module
  library says so). The heart then starts from that parameterisation's values, and its
  derivations set the parameters the flat version computed (`la`, `ra`, `rv` elastances from
  `lv`'s) in the model, so a calibration of `E_lv_A` becomes one of `heart/lv/E_A` instead of
  being refused.
- A calibration workflow's plan says where a value is replaced or used differently along one
  serial path: each step's `overwritten_by` (the parameters it gives that a later step gives
  again) and the plan's `value_differences` (a parameter two steps on one path run with
  different values of), with a warning (`calibration_workflow.overwrites`).
- Generation embeds a model's CellML derivations (`<prefix>_derivations.json` beside its
  parameters file): each is a component `derivation_<name>` of the generated model, the
  parameters it sets are connected from it and leave the parameters file (one calibrated or
  set by hand stays), and its obs_data inputs and fixed constants become parameters
  `derivation_<name>/<symbol>` that can be edited and calibrated. Python derivations are
  unchanged.
- A module library's parameterisation may have derivations (`<name>_derivations.json` beside
  its parameters file, naming parameters as the parameterisation does). Each instance that uses
  it gets its own copy, the component `<instance>__derivation_<name>`, with its own parameters
  `<instance>/derivation_<name>/<symbol>` (default: the parameterisation's
  `derivation_<name>/<symbol>`). An output the model file gives a `calibrated` or `set_by_hand`
  value stays a parameter.
- `plot_type: pooled` for a constant data_item: drawn on one figure with every constant of its
  label (`item_name_for_plotting`), in any experiment or subexperiment, the data (+-1 std) beside
  the best fit, against the `params_to_change` value that varies across them
  (`pooled_<prefix>_<obs>_<n>`, and the workflow's `best_fit_<item>_pooled`). The data_item key
  `plot_vs` names that key; a second varying key colours the points, its legend in order of value;
  points that share an x (other colours, or a repeated experiment) are drawn side by side; a null
  value is the model's (the best fit's when calibrated), marked "model value"; with nothing varying it is drawn
  against the experiment. `plot_type: pooled_vs_exp_name` draws the same figure against each
  item's experiment label. A constant with no `plot_type` is drawn `horizontal`, plus `pooled`
  when another constant shares its label, and only `pooled` when its unit is not its trace's;
  such a constant is no longer drawn on its trace's page.
- An obs_data whose `plot_type` holds `separate_vs_subexp` or `separate_vs_params_to_change`
  (written by CUFLynx from 10 December 2026) is refused when it is read: change them to
  `pooled`. Any other unknown `plot_type` is refused then too, not when the figures are saved
  after the fit. `vertical_from_subexp_start` is listed among the valid types.
- Module libraries as downloaded releases: a `module_library_dirs` entry can be
  `{url, sha256}`, a library archive downloaded on first use, sha256-checked and kept in the
  user cache (`$CUFLYNX_CACHE_DIR`, else the platform's). libcuflynx pins one physiome-modules
  release (`module_library_pin.json`), and an unset `use_builtin_modules` means that release in
  place of the built-in modules once the pin names one. `cuflynx-modules fetch|status` downloads
  them ahead of time for offline machines.
- A CellML model with no variable of integration (algebraic: no `<diff/>`, no `time`) runs under
  `CVODE_myokit`: the solver's copy gets an `environment.time`, the file is unchanged, and each
  output is its value at the current parameters, at every output time. The python, casadi and
  `BE_batched_c` generators refuse one, naming `CVODE_myokit`.

- `cuflynx-upgrade module-names <module_array> --module-library-dir <library>/modules` retypes a
  model's modules whose version the module library renamed (`BVC_GI nn` to
  `BVC_GI ArgusUNPUBLISHED_v01`), from the plain renames of the library's `renames.json`, and
  lists the instances `cuflynx-upgrade junctions` converts. Generation's "combination ... doesn't
  exist" error names the command.
- `cuflynx-upgrade heart <module_array> --module-library-dir <library>/modules` moves a model's
  flat heart (`heart vp`, `vp_LVprop`, `vp_wCont`, `vp_wCont_ASD`, `vp_wCont_nonstiff`, or their
  older types) onto the module library's heart supermodule, as the library's `renames.json`
  `heart_parameters` says: the module array (neighbours per submodule, the ASD shunt as an
  instance; a neighbour under an older name whose ports the submodules do not take, such as
  an `nn_lv` elastance effector, takes the library's name; a CSV becomes JSON), the parameters
  file, and the names in obs_data and
  params_for_id (a `scale` modifier entry takes each new parameter, at whatever factor; a
  `targets` entry whose new parameters take different factors is refused, naming that
  entry form). The converted models give the same pressures, volumes and flows. See
  "Models made with the flat heart" in the design-model docs.
- CMA-ES writes a row to `best_cost_history.csv` each generation (the best cost so far, then
  the generation's lowest costs) and the best parameters so far to
  `best_param_vals_history.csv`, so its cost can be plotted while it runs and each row lines up
  with its parameters.
- Bayesian optimisation (`param_id_method: bayesian`) writes the same rows each generation, so
  its cost can be plotted while it runs too. On one process it used to stop at its first
  improvement with `'list' object has no attribute 'reshape'`. (#755)
- Series operations `series_minus_initial`, `series_over_initial` and `series_over_max`: a series
  data item is compared after removing its baseline or scale. Differentiable, so gradient-based
  calibration still works. (#545)
- A constant or series data_item with `weight: 0` may have `"value": null` and no `std` (#544).
  It is never scored, and its plot shows the model's trace or feature with no data beside it.

### Changed

- A generated model's CellML name (`<model name="...">`) is its `file_prefix`, made a valid CellML
  identifier (characters other than letters, digits and `_` become `_`; a leading digit gets
  `N_`: `3compartment` is named `N_3compartment`, `br-1977` `br_1977`). It was
  `CardiovascularSystem` for every model. Output file names still come from `file_prefix` (#893).
- The C++ generated for a provider api names no particular 3D heart model. The macro that takes
  the chamber enum from the other model's header is `CVS_WITH_<NAMESPACE>`, or
  `chamber_enum.build_macro` when the api gives one; without `chamber_enum.header` the enum is
  declared in the generated header and no macro is written (#895).
- **Breaking:** `user_inputs.yaml` no longer holds `pre_time` or `sim_time`. Every run, a plain
  simulation too, takes its times from the `protocol_info` of the obs_data that
  `param_id_obs_path` names (a plain simulation runs experiment 0's first sub-experiment; its
  obs_data may have no data items). A user_inputs file that sets them is refused;
  `cuflynx-upgrade user-inputs <user_inputs.yaml>` moves them into that obs_data's
  `protocol_info` when it has none, warns when it has different times, and removes them from
  the file. A configuration dict built in code may still set them. (#597)
- A calibration workflow's calibration step saves no reconstruction or error-bar figure: each page
  was three files (eps, pdf and png) per observable and experiment, which filled a study of many
  runs with thousands of files. The step keeps its data and error vectors, and the run still draws its
  trace plots; `WorkflowBuilder.plot_step(id)` draws the other figures of a finished step.
  `cuflynx-calibration-workflow --no-trace-plots` (`run_calibration_workflow(...,
  trace_plots=False)`) leaves out the trace plots too, for an app that draws its own. The
  `all_outputs_with_best_param_vals_exp_<e>_plot.npz` copies are no longer written in a step. A
  step's result names its error vectors also when an item's label could not be drawn.
- `ModuleShadowWarning` is one line: how many module types more than one source defines
  differently, and how many are taken from each source (the types named when five or fewer).
  It was one line per type with both config paths, about 490 KB for a physiome-modules
  checkout listed in `module_library_dirs`. The debug log (`libcuflynx.utilities.module_library`)
  lists every copy, and the warning's `shadowed` maps each type it counts to its copies. A copy
  whose config entry and CellML file match the one it shadows gives no warning.
- The 3compartment starter model comes from the module library: `cuflynx-init` copies the
  pinned release's `3compartment` system model (module array JSON, parameters, obs_data,
  params_for_id) into `resources/`, and `cuflynx-modules system-model NAME [--into DIR]
  [--library-dir DIR] [--force]` copies any system model of a library
  (`utilities.system_models.copy_system_model`). The repository's `resources/3compartment_*`
  files are removed; the tests keep theirs in `tests/test_inputs/resources/`. The
  `workflow_quickstart` notebook copies the model the same way and names the library to its
  `WorkflowBuilder`.
- A derivation leaves a parameter set by hand as it is, as it does a calibrated one: the
  host's derivations too, not only a library's (`cuflynx-derive` neither checks nor writes it,
  and generation keeps it a parameter). `derivations.is_calibrated` and `calibrated_outputs`
  are now `is_kept` and `kept_outputs`, with the origins in `KEPT_ORIGINS`.
- libcuflynx pins physiome-modules v2026.12.2 and generates every model from it (see
  *Removed*). Every model shipped with libcuflynx (`resources/`, the test
  models, the `cuflynx-init` starter, the tutorial and the benchmarks) is converted to the
  library's module names with `cuflynx-upgrade module-names`, `junctions` and `heart`; the flat
  hearts move onto the library's heart supermodule, except `vp_Ca` and `vp_wCont_mitral`, which
  the library keeps as versions. The test-only module types move from the built-ins to
  `tests/test_inputs/test_modules`.
- `module_config_user` no longer defines the module types the module library has with the same
  equations: the `artery`, `arteriole`, `capillary`, `venule` and `vein` `pp/pv/vp/vv_micro` types
  and `simple pp/pv/vp/vv_noI`, so a run no longer warns that the library shadows them. The
  library's `arteriole`, `venule`, `vein` and `capillary pv/vv_micro` are in uL rather than m3.
  `artery vv_micro` stays until its `u = u_0 + u_C + u_ext + 2` (the library's has no `+ 2`) is
  settled.
- On an emulator (`use_emulator: true`), the genetic algorithm and CMA-ES predict each
  generation in one emulator call on rank 0 (`ParamID.get_costs_from_ensemble`), as the MCMC
  ensemble does since #490, instead of one call per candidate spread over the ranks. Same
  candidates, same result; solver-backed runs are unchanged (#493).
- `resources/` holds only the 3compartment example that the tutorial, `user_inputs.yaml` and
  `cuflynx-init` use. The test models moved to `tests/test_inputs/resources/` (the tests'
  `resources_dir`; the benchmarks and the `generation_and_calibration` notebook read them there).
  Models that physiome-modules already holds, backup copies and one-off scripts were removed,
  with `libcuflynx/utilities/elic_run.py`. The few study files physiome-modules lacks
  (`aortic_bif_hybrid_V2`, the ADAN arm's extra parameters, the pulmonary lobe obs data) stay in
  `resources/` until physiome-modules takes them.
- The `cuflynx-upgrade` conversions (`libcuflynx.upgrade`, `heart_upgrade`, `junction_upgrade`)
  raise `CAInputError` on bad input when called from Python; the command still exits with the
  message.
- The `*_in_range` operations, and the windowed spike, AP-threshold and `steady_state_min`/`avg`
  operations, include their window's end sample: `[start_frac, end_frac]` covers samples
  `int(start_frac*(n-1))` to `int(end_frac*(n-1))`, both included. A feature can move by one
  sample; `steady_state_min`/`avg` are `min_in_range`/`mean_in_range` over `[0.5, 1]`. The
  `*_in_range` operations now also run on `casadi_python` models.
- `CVODE_myokit` returns a constant output (one Myokit cannot log) at every output time, not as
  a single value, so it lines up with the time series.
- The module config, module array and parameters schemas are now
  [physiome_schemas](https://github.com/physiomelinks/physiome_schemas) v0.2.0, shared with
  PhLynx, CUFLynx and physiome-modules. Apart from port types in module arrays (above), their
  rules are unchanged; their `$id` names physiome_schemas. They ship in
  `libcuflynx/schemas/physiome_schemas/`, and
  `libcuflynx.schemas.PHYSIOME_SCHEMAS` gives the pinned tag and commit. Format changes to these
  files are physiome_schemas PRs; `python -m libcuflynx.schemas.pin_physiome_schemas` re-pins.
- The module library is now [physiome-modules](https://github.com/physiomelinks/physiome-modules)
  (renamed from circulatory-autogen-modules; its reports are at
  https://physiomelinks.github.io/physiome-modules/). The docs and CI use the new name; the tests
  find a `physiome-modules` checkout beside this repository, or one still in a
  `circulatory-autogen-modules` folder.
- `sp_minimize` and `multi_start_sp_minimize` with `do_ad: true` stop at the start with a
  `CAInputError` when the model has no exact gradient, naming its model type and solver and the
  ones that have one (`casadi_python` and `aadc_python` by AD, `cellml` with `CVODE_myokit` by
  forward sensitivities). Reading a user_inputs file refuses the same. `multi_start_sp_minimize`
  used to switch to finite differences without saying so; `do_ad: false` is the way to run on
  them, and a user_inputs file with `sp_minimize` and `do_ad: false` on such a model is no longer
  refused. A profile likelihood's re-calibrations use the model's exact gradient again: since
  #542 they had switched to finite differences on every model.
- Generating a model with a module that has `delay_info` as `cellml` or `python` stops with a
  `CAInputError` that names the delayed modules. Those generators have no delay, so the delayed
  variable silently equalled the undelayed one; generate such a model with `model_type: cpp`.
- `CVODE_myokit` extracts each output once per sub-experiment, however many obs_data items name
  it. A variable computed from constants only is not logged but evaluated through Myokit's
  expression tree, and was evaluated again for every item: a steady-state fit with 188 items
  on one such variable spent 8 s of each cost evaluation there.

### Removed

- The generator's generic junction walk (the `generic_junction_connection` component and the
  special mapping of modules whose type starts with `Min_`, `Nout_` or `MinNout_`) is gone; no
  module the pinned physiome-modules release defines has those types. A model that still uses one
  raises `CAInputError` naming its junction modules and `cuflynx-upgrade junctions`, which replaces
  them with vessels whose end sums the flows at the node (#829).
- libcuflynx ships no modules of its own: `generators/resources` keeps only
  `base_script.cellml` and `units.cellml`, and the checkout's `module_config_user/` modules
  are gone. Every model is generated from the physiome-modules release libcuflynx pins, plus any
  `module_library_dirs`, `external_modules_dir` and the user directory's `module_config_user/`
  (read whenever it exists). A user_inputs file, workflow or `ModuleSources` given
  `use_builtin_modules` (either value) raises `CAInputError` saying the flag is no longer needed
  and to delete the line: the pinned release is always read, so it has nothing to switch.
  With no pinned release, generation needs `module_library_dirs` or `external_modules_dir`. A study manifest's
  older `use_builtin_modules` is dropped when it is read. `cuflynx-upgrade module-config` /
  `supermodule-instances` and `cuflynx-upgrade parameter-names` lose `--no-builtin-modules`;
  `package_resources.builtin_module*` become `generator_resource` / `generator_resource_path`.
  `cuflynx-upgrade parameter-names` reads its registries through `ModuleSources`, so a
  library that redefines a pinned-release module shadows it instead of failing as defined twice.

### Fixed

- A units name that two module library files define in different spellings of the same unit
  (`pL_per_s` as `pico` `litre` per second in one, as `pL` per second in another) is accepted,
  the first definition kept. Definitions of a different dimension or scale are still refused
  (#906, #908).
- The image-to-model tutorial pipeline names its inlet, outlet and junction vessels with the module
  library's types (`artery pv_micro` where it wrote `artery_inlet pv_micro`, as `cuflynx-upgrade
  junctions` converts them): since the built-in modules were removed, generating its parameters
  stopped with "No module config defines module_type 'artery_inlet'". With pandas 3 it also
  stopped setting the open ends' pressures (#903).
- A coupled 0D-1D run starts the 1D solver with the venv of `python_path` even when that venv is
  not activated. The coupler had passed `python` as the interpreter's argv[0], so Python looked it
  up on PATH, found another installation and stopped with `No module named 'numpy'` (#900).
- The `[aadc]` extra requires aadc-ode 0.16.3. Before it, a `gradient_strategy: vbdf` solve whose
  stored Newton LUs exceeded aadc-ode's `max_lu_bytes` (default 1 GiB: long or tight-tolerance
  solves of the larger models) could get a different forward solution and gradient (#892).
- A calibration workflow's target takes nothing from a result whose model its step no longer runs:
  another model, another place in the target, or an edited model file or library module it uses
  (its config, CellML or module array, not the values its parameterisations set); nor from a step that took values from such a result. The run
  warns, lists those steps in `workflow_result.json`'s `left_out` and is not `complete`, where it
  stopped on parameters the target does not have. The steps are stale (`--stale-only` runs them),
  `workflow_status` says `model_changed`, and a step's inputs gain `library_modules`, the files
  defining the library modules its model uses. A change elsewhere in the module library is still only a warning (#852).

- A trace plot's phase label no longer runs through a trace that is high under it: the y-axis
  is raised until every label sits above the data under it (T-1087).
- A trace plot no longer lists an empty "(not fitted)" legend entry for a helper item (a std
  of 1e10 or more, read by a later item's `operation_kwargs`): it draws the calibrated model's
  value over the item's window, solid, labelled with the items it feeds
  (`u_e_with_sugar (model, feeds u_e_depolarisation)`). A legend key says the solid lines
  are the calibrated model's values; they are drawn above the model's trace (T-1108).
- A trace plot draws each target's data dashed with its 80% likelihood interval shaded, in
  place of a ±1 std band, so a target scored by any likelihood gets the right interval:
  `trace_plot_rules.likelihood_interval` gives value ± 1.28 std for `gaussian_MLE` and `MSE`,
  ± ln 5 std for `AE`, and for any other `@is_MLE` cost the 10th and 90th percentiles of its
  likelihood on a grid. A cost that is not a likelihood says `no interval`; an item with
  weight 0 says `weight=0` in the legend (T-1108).

- AADC's `semi_implicit_signed` tape strategy computes the rates at each sub-step's time, as
  the forward run does. It computed them at t = 0, so for a model whose rates depend on the
  time its cost and gradient were those of another model. `bdf_newton` and
  `gradient_strategy: kernel`, which record the rates once with no time input, raise
  `NotImplementedError` for such a model. Generated models drive time through a clock state and
  are unaffected (#359).
- `all_outputs_with_best_param_vals_exp_<e>.npz` (and its `_plot` copy) holds the whole
  experiment: every sub-experiment's outputs joined, with `environment.time` the experiment's
  time after its warm-up. It held only the last sub-experiment, so the trace plots stretched
  that over the whole experiment (`ProtocolExecutor.run_experiment_all_outputs`).
- AADC's `implicit_euler_ift` raises, naming the state, when the solve of a step stops before
  the step is solved; each state's residual is checked against its own scale. On a stiff model
  the solve stopped with the small states unsolved and the run returned a smooth, wrong trace
  (3compartment: `u_lv` 42 % off on average), which a calibration would fit (#348).
- The python, casadi_python and aadc_python helpers keep an offline warm-up
  (`offline_pre_time`) on every evaluation; after the first one the cost started from the
  model's cold initial values. The AADC gradient starts from the state the forward cost starts
  from (the warm state, a state override, a calibrated `<state>_init`), with the first
  sub-experiment's horizon and `params_to_change`. Its tape ignored a calibrated
  `<state>_init` and gave it a gradient of 0 (#267).
- An AADC tape or kernel is recorded again when a value it holds as a constant changes (a
  parameter that is not calibrated, the times, the method, the observed variables). Each was
  recorded once and then replayed those first values: `bdf_newton`'s forward run simulated its
  first parameter set on every later run, and its gradient failed with an `IndexError` after a
  forward run (#265).
- A test that runs Myokit's CVODE (`CVODE_myokit`) skips where Myokit finds no SUNDIALS, with a
  reason that names SUNDIALS, instead of failing on the compiler not finding its headers. A job
  with `sundials` in `CUFLYNX_REQUIRED_BACKENDS` fails it as before (`tests/_myokit_sundials.py`).
- The AADC gradient (`model_type: aadc_python` with `do_ad`) refuses a protocol with several
  sub-experiments or cost experiments on every method, not only on the standard tape:
  `bdf_newton` and both `semi_implicit_signed` strategies (`tape`, `kernel`) returned the cost
  and gradient of the first segment alone, without an error (#258).
- A run whose launcher started several ranks but whose processes each see an MPI.COMM_WORLD of
  one (an mpiexec from another MPI implementation than mpi4py's, such as MPICH's Hydra with an
  Open MPI mpi4py) raises naming the mismatch before it writes anything. Each process used to
  run the whole job as rank 0, all of them in the same output directories.
- A CellML derivation's fixed constant takes the parameters file's
  `derivation_<name>/<constant>` when it has one, as the generated model does, in
  `evaluate_derivations`, `check_derivations` and `cuflynx-derive`. They took the CellML file's
  initial value, so `cuflynx-derive` reported a correct cached value as stale and `--write`
  would have overwritten it. `cuflynx-derive` says where each fixed constant's value comes from.
- CMA-ES fills every rank in each generation: its population is rounded up to a multiple of
  the rank count. nevergrad's CMA for a bounded box asked ranks + 1 candidates, so every
  generation was a full round of evaluations and then one evaluation while the other ranks
  waited (16 ranks: population 17, now 32) (#837).
- `workflow_model(..., "target")` lists in `waiting_for` only the steps not yet run that give the
  target values (calibration, set and combine steps that are not point steps). A sweep, simulate,
  figure, analysis or point step that had not run was listed too, so CUFLynx's Target box said
  "Not yet calibrated: <sweep>".
- A unit defined in two module libraries is compared by value: an exponent of `-1` is `-1.0`,
  an exponent or multiplier of 1 is the same written or left out, and `meter`/`liter` are
  `metre`/`litre`. Such units are written once, not refused as defined differently.
- A calibration of a parameter a python derivation sets starts from the derivation's value
  (clipped to the entry's bounds), not the model file's, as the simulation helper does. The
  step's calibrated model holds what its python derivations give at the best fit, and those
  values go to `merged_parameters` (origin `derived`) under every value a step calibrated or
  set, so the end-of-run target, generated without obs_data, is the fitted model; a calibrated
  parameters file keeps their `derivation`.
- A calibration workflow step whose model is a module array generates it with the array's
  `<prefix>_derivations.json` (and the files it names), and with the step's obs_data, so its
  derivations' obs_data inputs and series reach the step's model. Before, a step ignored them.
  The target model generated at the end of a run, which has no obs_data, still keeps its
  parameters file's values for what they derive.
- `cuflynx-upgrade module-config` and `parameters` convert a module config whatever its file is
  called (a JSON list such as `heart_wCont_2port.json`, as an external modules directory may
  hold). Before, `module-config` renamed its keys and then stopped with an AttributeError.
- `--external-modules-dir` of `cuflynx-upgrade parameter-names`, `junctions`, `heart` and
  `supermodule-instances` is repeatable, as `external_modules_dir` may list several directories.
  Before, only the last one given was read, and the parameters of modules in the others kept
  their older names without a message.
- `prediction_plots` draw a data_item that reads a model variable directly in its own unit
  (#243), as the calibration plots do: a time course's model output is converted to the unit
  of the output's series data_item and the axis names it, and a feature point's model value
  and data are both in the item's unit. Before, `cuflynx-run-predictions` and the workflow's
  `prediction_plots` figure drew the data in its unit beside the model output in the model's,
  and a calibration drew both in the model's under the item's unit. A nested vessel's variable
  (`SN/soma/membrane/V`) now has its units found, so its items are converted too.
- A console command whose MCMC ran emcee or zeus on several ranks (`cuflynx-param-id`,
  `cuflynx-calibration-workflow`) exited 1 after writing every result: the sampler's worker pool
  sent its stop message again at exit, after `MPI.Finalize`, and Open MPI aborted the job. It now
  exits 0.
- `CVODE_myokit`: setting a constant moves a state whose initial value depends on it through
  computed variables (`x(0) = x_init`, `x_init = a * b`), not only one whose initial value
  names it. Before, such a state kept its old initial value, so calibrating the constant
  changed nothing. With FSA on and every parameter left to finite differences, a run no longer
  fails.
- `substitute_parameter_values` (the calibrated-model writer) finds PhLynx's
  `instance_parameters` and `global_parameters` by their component ids. In a model where a
  modeller's own component has the name, PhLynx calls its own `instance_parameters_1`; the
  value went into the modeller's component, or was left unresolved (CUFLynx #307).
- A model coupled to 1D (`couple_to_1d`) with a supermodule, such as a heart supermodule, now
  generates: the 0D part of the 1D split no longer stops on its expanded names (`heart__lv`).
- A parameterisation value of `TODO` (the module library's placeholder for a value the model
  must supply, such as a boundary condition's input) is left out, so the parameter is reported
  missing. It had been written into the model's CellML as the value `TODO`.
- A model's modules file writes each component only from the CellML file of the module config
  entry the model uses. Two sources defining a component of one name for different modules
  (`module_config_user`'s `material_prop_visco_const` and the library's `Olufsen2000_v01` both
  define `material_prop_visco_const_type`) had both been written, and the first one read won.

- The AADC gradient (`model_type: aadc_python` with `do_ad`) refuses a params_for_id grouped row
  or modifier entry, naming the backends that support them. It had returned the gradient for the
  entry's first member only, and set a modifier's members to theta itself (#391).
- UQ with `library: pymc` and `pymc_method: smc` runs. `pm.sample_smc` pickles the model for its
  worker process, even with `cores=1`, and the log posterior's pytensor Op could not be pickled,
  so every SMC run aborted with `Can't pickle as_op()` (CUFLynx#360).
- An MCMC started from a calibration whose best fit sits on a bound of a parameter's range no
  longer fails, now and then, with emcee's `ValueError: Initial state has a large condition
  number`. The walkers the starting ball puts past the bound are reflected back inside, rather
  than clipped to one shared value.
- A calibration workflow's `run(ranks=N)` also leaves MPICH's `HYDRA_CONTROL_FD` out of the
  environment of the `mpiexec` it starts. `launcher_environment` (the environment of a child
  process started from inside an MPI job) moves to `libcuflynx.utilities.mpi_utils`.
- Tests that start a child process now give it the environment without the suite's MPI job.
  Under `mpiexec` the child had tried to join the job, failed in `MPI_Init`, and left the run
  hanging in `MPI_Finalize` after its tests had finished (#772).
- After a `CVODE_myokit` model compiled, every warning sent through Python's logging (such as
  matplotlib's PostScript one when `plot_outputs` saves `.eps` figures) printed
  `--- Logging error --- ValueError: I/O operation on closed file` instead of the warning.
  setuptools set up the root logger during Myokit's compile, while Myokit had pointed stdout
  and stderr at temporary files it then closed. Those handlers are now removed after each
  compile; logging the user configured is left alone.
- A module whose CellML gives its elements ids (`id`, or the CellML 1.1 `cmeta:id` that PhLynx
  annotations name variables by) generates. The ids were copied into the generated modules file,
  so two instances of the module repeated them in the flattened model, which libCellML and Myokit
  refuse, and a `cmeta:id` made the file invalid XML. The generated model leaves them out.
- `CVS0DParamID.plot_outputs()` under MPI plots on rank 0 and returns on the other ranks. Every
  other rank stopped with `AttributeError: ... no attribute 'plot_dir'`, as only rank 0 has the
  output directories, so a calibration script calling it on every rank (as
  `cuflynx-generate-pipeline`'s `run_pipeline.py` and `run_multiple_param_id` do) failed.
- `casadi_python` AD differentiates through a state's initial value whatever its init
  parameter is called. It linked `q_lv_init` to `q_lv` by name only, so a heart supermodule
  chamber's `q_init` (state `q`) got an AD sensitivity of exactly zero. Outside AD mode a
  run starts from the helper's states, so an offline warm-up or a sub-experiment carry now
  also moves a state that has an init parameter. (#362)
- `test_local_observable_sensitivities_casadi_agrees_with_myokit` compares the mean
  observables again (it matched an older label form, so it compared none) and no longer
  expects a failure: Myokit and CasADi agree within 0.6% on the current heart. (#362)
- A calibration workflow run directory that was moved, unzipped or cloned reads its own step
  outputs. `step_result.json` recorded absolute paths, so a figure step's inputs and
  `workflow_model` looked in the folder the run was made in. Reading a step result now moves
  every path under the step's directory onto where it is now; the step's inputs outside it are
  kept. A step result also records its `step_dir`. (#735)
- AADC's `tape` gradient strategy no longer keeps a disk cache of its tape (#748). The tape
  could not be saved, so the first calibration left an empty file and the next one on the same
  model stopped with `EOFError`. Tapes are now cached in memory, keyed on the cost as well as
  the model, so one study's tape is never replayed for another.

- `sp_minimize` and `multi_start_sp_minimize` with `do_ad: false` take their finite-difference
  gradient inside the parameter ranges: at a parameter's maximum the step is taken backward. A
  descent that reached a bound on an emulator stopped with `EmulatorBoundsError` (the forward
  step asked it for a value outside its training box), and a model was run just outside its
  ranges (CUFLynx#356).
- `sp_minimize` with `do_ad: false` runs on finite differences on any model. It called the
  exact gradient at the start of every run, so a model without one (a CellML model without
  forward sensitivities) stopped with "Gradient not available". (#542)
- A calibration, sensitivity or UQ run on a trained emulator uses the `min_r2`,
  `out_of_bounds` and `fd_rel_step` the emulator was trained with when the run sets none.
  The settings parser filled in the defaults (0.9, `error`, 1e-3) for every run, so an
  emulator accepted at a lower `min_r2` was refused by every run on it. A run's own value
  still wins.
- `read_run_history` keeps the first row of `best_param_vals_history.csv`. It dropped that row
  as a header, which no optimiser writes, so the parameter history was one generation short
  and out of step with the cost history.
- The best-fit reconstruction pages and `percent_error_vec` give a data_item that references
  an item in an earlier sub-experiment or experiment (for example a ratio of two
  sub-experiments' currents) the value the cost was scored on. They recomputed the referenced
  item from the referencing segment's own trace, so such a ratio read 1.0. The calibration
  itself was not affected.
- A data_item whose reference value is 0 reports a percent error of NaN in
  `percent_error_vec.npy` (no bar in the error plots, `nan %` in the console) instead of about
  ±1e12 times its value from dividing by `value + 1e-10`. A percent error has no meaning there,
  as for a no-data term of a ratio (value 0, std 1e15). The std error is unchanged.
- A module file reached through more than one module source (a directory listed twice, one
  inside another such as a workflow's `modules` and a working dir used as the module library,
  or an external directory also listed as a library) is read once, from the most specific
  source. It was counted as a second definition, and generation stopped with "defined 2 times".
  (CUFLynx #457)
- The warning for a jsonschema that is installed but fails to import says so ("is installed
  but does not import: <error>"). It said jsonschema was missing, from a CUFLynx app bundled
  before libcuflynx required it, which only fits a jsonschema that is not installed.
- Running a calibration workflow with a selection step (`{"select": ...}`) no longer stops with a
  `KeyError` at the step's progress line, which now reads, for example, `select heart/lv, aorta`.
- Profile likelihood results write a failed point's cost as `null`, so the file is valid JSON.
  It was written as `Infinity`, which strict JSON readers refuse; plots read `null` as NaN.
- A calibration stopped during a save (Ctrl+C, a killed MPI job, CUFLynx's Stop) keeps a whole
  `best_param_vals.npy` and `best_cost.npy`: they, and `num_cost_evals.npy`, are written to a
  temporary file and renamed into place, so a stop leaves the previous best or the new one. A
  stop inside the save used to leave a torn file, so the run had no best so far to continue
  from and no error vectors. (#754)

## 0.8.0 — 2026-11-27

The first release since 0.7.3. It changes input file formats (convert yours once with
`cuflynx-upgrade`), adds calibration workflows, makes CMA-ES the default calibration method and
changes some results: read **Before you upgrade** and **Results that change** first. The
entries below are grouped by feature.

### Before you upgrade

- **Convert your input files once with `cuflynx-upgrade`.** Readers refuse the older forms
  and name the subcommand that converts them: module configs and arrays, then parameter names,
  then parameters (one nested `<prefix>_parameters.json`), an obs_data without
  `protocol_info`, and a params_for_id CSV (now JSON only). See *Upgrading* below.
- **libCellML 0.7.2 or later** is required.
- **Calibration workflow files** name modules with `module` / `module_map`, not `vessel` /
  `vessel_map`: convert them, and earlier runs' `step_result.json`, with
  `cuflynx-upgrade workflow <file or directory>`.
- **CMA-ES's `sigma0` option is removed**, and CMA-ES is the default `param_id_method`.
- obs_data items name their origin in `data_reference`; `source` is refused.
- Old configuration keys, Python names and the commands `cuflynx-sequential-param-id` and
  `cuflynx-migrate-obs-data` are removed.
- Bad input to the parsers and generators raises `CAInputError` instead of exiting; an
  application embedding libcuflynx catches it.
- A `tissue_GE_simple` connected straight to a `gas_transport_simple` is refused: mix the
  regions' venous gas with a `venous_gas_mixing` module.
- `model_type: cpp` is generated from libCellML's C output: regenerate C++ models.

### Results that change

- **Calibrations that name no `param_id_method`** now run CMA-ES (#699).
- **CMA-ES**: every run evaluates its start value first (#710); `max_patience` counts
  generations, not single evaluations; a one-parameter run uses CMA instead of nevergrad's
  OnePlusOne, so it no longer stalls at a bound (#701).
- **PCA parameter reduction**: unconverged derivative points are left out by default (#708),
  and the redundant parameter kept is the one the Sobol indices rank highest.
- **A series data item's "error in stds"** is mean(|obs - fit| / std) (#717): the reported
  values change, the fit does not.
- **casadi_python** uses CVODE_myokit's output times when `dt` does not divide the run (#709).
- **The 3compartment model** starts with `global/q_lv_init = 1e-3`, inside its calibration
  bounds (#695).
- **`time` with `pre_time > 0`** on the python, casadi_python, aadc_python, external_python and
  OpenCOR backends is the time after the warm-up, as on Myokit (#557).
- **`CVODE_myokit` on modules in other time units** (#604): such modules ran 1000x too slowly;
  the shipped tutorial piezo modules are affected.
- **`offline_pre_time`** is applied on the dict route and in Sobol SA as on the file route
  (#655).
- **Mixed venous O2 and CO2 contents** weight each region by its own flow.
- The built-in hearts compute their chamber phases in closed form; trajectories agree with
  the integrated phases to 7e-8.

### Upgrading: input files, names and removed forms

#### Added — `cuflynx-upgrade junctions`

The module library (circulatory-autogen-modules) removes its junction module types: vessels whose
compliant end now has a summing port (`"multi_port": ["sum", "True"]`) do what they did, for any
number of vessels at a node (node sums #609, node rule D #617).

- `cuflynx-upgrade junctions <module_array> --module-library-dir <library>/modules` converts a
  model: each junction version is retyped to the version the library's `renames.json` names in an
  entry marked `"by": "cuflynx-upgrade junctions"` (same equations); an `inlet_flow constant_2`
  becomes two `constant` sources; a `flow_merge`/`flow_split` is removed and its neighbours joined.
  It renames what changed in `<prefix>_parameters.json`, `<prefix>_obs_data*.json` and
  `<prefix>_params_for_id*.json`: `v_in_sum`/`v_out_sum` to `v_in`/`v_out`, and a numbered port
  flow (`J/v_out_1`) to the inflow of the neighbour on that port (`s1/v`). Values the new version
  has no variable for are dropped and listed. Run it after `cuflynx-upgrade module-names`.
- The refusal of a node with several ends on both sides no longer suggests a `2in2out_junction`;
  it suggests a lumped `vv` vessel between them.
- The generator still connects the built-in junction modules (the `Min_`/`Nout_` walk in
  `CVSCellMLGenerator`) while `resources/` uses them; it goes with the built-in modules.

#### Changed — obs_data items name their origin in an optional `data_reference`, which replaces `source`

`data_reference` says where a calibration or validation datum comes from, spelled as the
parameters-file column. It is optional, and a value that is not a string is refused.

- The free-text `source` key is replaced by `data_reference` and still accepted, on data_items
  and prediction_items (string or null). The parser reads it as the item's `data_reference`, so it
  reaches everything below; an item with both keeps its `data_reference`. A file that uses it gets
  one warning, giving the number of items: rename the key. A series item now needs `value` or
  `value_path`: `source` no longer satisfies that rule (the parser already refused such an item
  for having a `std` and no data).
- Accepted by `obs_data.schema.json` and the parser on both item kinds; published as
  `obs_info["data_references"]` and `prediction_info["data_references"]` (accessor
  `obs_data_helpers.obs_item_references`). `ObsDataCreator.add_prediction_item` takes
  `data_reference=`.
- Reported in the results: `error_vec_data_references.npy` beside `error_vec_names.npy`, and a
  `data_reference` per item in `validation_results.json`.
- Shown on the plots: a `Data: ...` line on each reconstruction page and on `prediction_plots`
  feature figures that draw data; listed under *Sources* in the methods text, where a BibTeX key
  in it becomes `\cite{key}` (and goes into the document's `.bib`) as in a parameter's
  `data_reference`.
- Each item names its own source: there is no file-level default (decided by Finbar Argus,
  2026-10-31).

#### Changed — libCellML 0.7.2 or later

libCellML 0.7 generates Python and C with constants, computed constants, algebraic and external variables in separate
arrays. `PythonGenerator` and the C++ generator join them into the one `variables` array the solvers and the C++ model
use, so generated models behave as before: on the test models, the values (Python and C) and the generated C++
statements are the same as with 0.6.3. 0.6.3 flattened some models with wrong units (a conversion factor's units
replaced by their inverse), which 0.7.1 fixes (#271). The requirement is `libcellml>=0.7.2`, the PyPI
release: 0.7.1 drops an imported unit's exponent (SN_simple and the coupling `k_reduce` fail with a
units mismatch), which 0.7.2 fixes (cellml/libcellml#1498).

#### Changed — a generated model has one parameters file, nested JSON; the generated CSV is gone

Generation writes one parameters file beside the generated model, `<prefix>_parameters.json` (in
the generated-models directory; the model's own input file of that name stays in its resources
directory), and no `<prefix>_parameters.csv`: every value the model uses, in the form of a
model's parameters file (`aortic_root/C`, `heart/lv/E_A`, globals under `global`), with its units
and data_reference. A value the model's parameters file does not set (a supermodule instance
written `"heart": {}`, a module's default parameterisation, a supermodule parameterisation's
global) names its source at the start of its data_reference:
`"from <module_type>/<module_subtype> parameterisation <name>: <its own data_reference>"`; a
data_reference already starting `from ` is not prefixed again, and none is cut at 80 characters.
Generating again from it alone, with the same module array, gives the same model. A
`<prefix>_parameters.csv` an older libcuflynx left in the generated model's directory is removed
when the model is generated again.

Everything that read the generated CSV reads the JSON, naming each parameter as the model does
with `parameters_file.model_parameter_rows` (`C_aortic_root`, `E_A_heart__lv`, `R`): the
calibration workflow (fixed values, identifiability's start point, the target's check of the
calibrated names) and the methods LaTeX (`cuflynx-methods-latex --parameters` takes the JSON; a
parameters file that does not exist, named or the default beside the model, is an error naming its
path rather than a methods section citing no source).

A calibration workflow's calibrated parameters (`write_calibrated`,
`write_calibrated_parameters_to`) are the target's parameters file completed with every other
value its model uses, with the calibrated values set, so a result reproduces the run without the
module library; `write_calibrated_parameters_to` builds on the run's own generated target
parameters file (regenerating the target only when the run has none) and still writes only its
`path`.

Renamed, so the names match the file: `generate_model(...)['used_parameters_path']` and
`workflow_result['target_model']['used_parameters_path']` are `parameters_path` (which named the
CSV); `runner.run_target_used_parameters` is `run_target_parameters`,
`runner.target_used_parameters` is `target_generated_parameters`, and the `used_path` argument
of `write_calibrated_parameters` is `generated_path`; `parameters_file.used_parameters_file_name`
is gone (`parameters_file_name`). A workflow run whose `workflow_result.json` records a parameters
CSV for its target model is refused when its calibrated parameters are written: run the workflow
again.

#### Changed — parameter values are nested JSON

A model's parameter values are `<prefix>_parameters.json` beside its module array (schema
`parameters.schema.json`), nested instance, sub-instance, variable:

```json
{"schema_version": 1,
 "global": {"R": {"value": 8.314, "units": "J_per_mol_K", "data_reference": "..."}},
 "aortic_root": {"C": {"value": 1.2e-8, "units": "m3_per_Pa", "data_reference": "Liang2009"}},
 "heart": {"lv": {"E_A": {"value": 366575000, "units": "J_per_m6", "data_reference": "..."}}}}
```

- A parameter is an object with `value` (a number, or text such as `EMPTY_MUST_BE_FILLED`; an empty
  one is read as `EMPTY_MUST_BE_FILLED`), `units`, `data_reference` and any other string key (a
  library's `sourced`). A number keeps the text it is written with. Every other object is an instance
  or sub-instance. `global` holds the global constants. `global`, `value` and `schema_version` are
  reserved: no module-array record, submodule or variable may have those names.
- A path is the name users write: `aortic_root/C`, `heart/lv/E_A`, `global/R` or `R`.
- A parameterisation, `parameterisations/<name>/<name>_parameters.json`, has the same form rooted at
  its module: a component's own variables at the top (`{"C": {...}}`) and its global constants under
  `global`; a supermodule's sub-instances (`{"lv": {"E_A": {...}}}`) and its globals.
- A supermodule instance's values are in the model's file under its name. `cuflynx-upgrade
  supermodule-instances <module array> --module-library-dir <library> [--instance N] [--replace]
  [--parameters FILE]` copies them once from the version's template (its default parameterisation,
  or the one the record names in its place, which must set every instance value the default sets,
  and nested supermodules' templates under it); an instance that
  has an entry keeps it. Generation refuses a supermodule instance the file has no entry for, naming that command.
  Of a supermodule's parameterisation it reads only the globals; a value the model's file lacks comes
  from the submodule version's `default_parameterisation`.
- Calibration workflows write `<name>_calibrated_parameters.json` in the same form: a module array
  target's full file with the calibrated values set, or a parameterisation's.
- A parameters CSV is refused. `cuflynx-upgrade parameters <file | *_modules_config.json | directory>`
  converts it to the `.json` beside it: a model's file (and the per-instance
  `<prefix>_supermodule_parameters/` files beside its module array, moved in under each instance), a
  parameterisation (globals by its config), a config's parameterisations (and a supermodule version's
  `<module_type>_<module_subtype>_parameters.json`, folded into its default parameterisation), or every
  one below a directory. Name the `.json` file in `input_param_file`.
- Generation writes the generated model's parameters as `<prefix>_parameters.json` beside the
  generated model (see "a generated model has one parameters file" above). A model with missing
  values gets `<prefix>_parameters_unfinished.json` in its resources directory.

#### Changed — params_for_id is JSON

A calibration's parameters are `<prefix>_params_for_id.json` (schema `params_for_id.schema.json`), a
flat list of entries, not nested by instance: an entry groups parameters or modifies them, so it is
not one parameter.

```json
{"version": 1,
 "params": [
  {"targets": ["aortic_root/C"], "min": 1e-9, "max": 5e-8, "name_for_plotting": "C_{ao}"},
  {"targets": ["heart/lv/E_A", "heart/rv/E_A"], "min": 1e8, "max": 5e8},
  {"name": "R_scale", "modifies": ["venous_svc/R", "venous_ivc/R"], "modifier": "scale", "min": 0.5, "max": 2}]}
```

- Parameters are named as users write them: `<vessel>/<variable>`, a nested vessel by its path
  (`heart/lv/E_A`, read as the model's `heart__lv`) and a global as `global/<variable>`.
- A params_for_id CSV is refused (`params_for_id_file`, the default `<prefix>_params_for_id.*`, a
  workflow step's `params_for_id`). `cuflynx-upgrade params-for-id <CSV | directory>` writes the
  `.json` beside each CSV and removes it: one entry per row, `vessel_name "a b"` with `param_name "C"`
  as `"targets": ["a/C", "b/C"]`, the `prior_*` columns under `prior_params`, numbers as written.
  `ObsAndParamDataParser.params_for_id_csv_to_json` returns the same document.
- Calibration workflows write a step's params_for_id with its priors' parameters, and a reduction's,
  as `<step>_params_for_id.json`; a prior over parameters of different names is no longer refused.

#### Changed — `solver: CVODE` for a cellml model is `CVODE_myokit`

`solver: CVODE` (or `solver_info.solver: CVODE`) with `model_type: cellml` is read as
`CVODE_myokit` when user_inputs are read, with one printed line saying so; a `solver_info` error
then names the shorthand. The dated `user_inputs_<yymmdd>.yaml` keeps `CVODE`, as written; a
pipeline bundle's config records `CVODE_myokit`, since its `run_pipeline.py` does not go through
the reader. `CVODE` for a cpp model is unchanged. The shorthand is listed in
`SOLVER_SCHEMA['solver_aliases_by_model_type']`.

#### Changed — a nested vessel is written by its path

An output or obs_data operand names a nested vessel by its path, as a host parameter already
does: `SN/soma/membrane/V` (everything before the last `/` is the vessel's path) for the
model's `SN__soma__membrane/V`. The flat `__` form is still accepted. A host parameter without
a vessel (`R`, `global/R`) that no module of the model declares as a global constant is
refused, as `<vessel>/<variable>` names the model doesn't have already are; models with 1D
vessels are not checked.

#### Removed — older module config, module array, parameter name and obs_data forms

libcuflynx reads only the current forms of its input files. A file in an older form is refused
with an error naming the `cuflynx-upgrade` command that converts it once, in place. Convert a
model's module configs and module array before its parameter names.
- Module configs (`cuflynx-upgrade module-config FILE`): the keys `vessel_type`, `BC_type`,
  `module_file` and `module_type` (the component) -> `module_type`, `module_subtype`,
  `component_file`, `component_type`; `default_instance` -> `default_parameterisation`; a
  supermodule's `default_parameters` CSV -> its parameterisation `parameterisations/default/`;
  `multi_port: "False"` (leave it out, or `null`/`false`).
- Module arrays (`cuflynx-upgrade module-array FILE`): the keys and columns `vessel_type`,
  `BC_type`, `inp_vessels`, `out_vessels`; `<prefix>_vessel_array.*` file names (renamed
  `<prefix>_module_array.*`). A heart with one output no longer gets `par` and `pvn` added, by
  the generator or the converter: a heart is a module like any other, and the array lists every
  module. A model that relied on them adds the two rows the generator used to add,
  `par,arterial_simple,vp,<heart>,pvn` and `pvn,arterial_simple,vp,par,<heart>`, and their
  parameters. A heart's vessel inputs fill its ports in order, `v_ivc`, `v_svc`, then `v_pvn`,
  and its vessel outputs `v_aov` (aorta) then `v_puv` (`par`): list the inferior vena cava, the
  superior vena cava, then `pvn` in its inputs, and `par` after the aorta in its outputs. A
  heart with only one vena cava lists a `zero_flow` instance first in its inputs, as the
  `3compartment` arrays do. Without the two rows the heart's pulmonary ports are unconnected,
  so `heart/u_par` and `heart/v_pvn` are boundary conditions that need values.
- Generation lists the missing parameters, and names each boundary condition that no connected
  module supplies with its module, so an unconnected port is easy to find.
- Parameter names (`cuflynx-upgrade parameter-names --module-array ARRAY` or
  `--supermodule-config CONFIG`, with `--module-library-dir` for library modules): a host
  parameters file names a module's parameter `<vessel>/<variable>` (`aortic_root/C`), and
  `C_aortic_root` is refused; a name without `/` is a global. A supermodule parameterisation row
  is `<submodule>/<variable>`; `{var}_{sub}` is refused. Nested levels joined with a single `_`
  are refused (`__` is the join).
- Parameterisations: a version with an `instances/` directory and no `parameterisations/` is
  refused; rename the directory.
- obs_data (`cuflynx-upgrade obs-data FILE --user-inputs user_inputs.yaml`, or `--pre-time T
  --sim-time T`, which win over the yaml's values): an obs_data must
  have a `protocol_info` with `pre_times` and `sim_times`. A bare list of data items, or an
  object without `protocol_info` timed by user_inputs.yaml's `pre_time`/`sim_time`, is refused.
  `parse_obs_data_json` no longer takes `pre_time` / `sim_time`.
- `python -m libcuflynx.utilities.config_schemas to-json` no longer takes `--style`, and
  `module_array_to_json` no longer takes `style`: they write the current keys.

#### Added — `cuflynx-upgrade`

`cuflynx-upgrade module-config | module-array | obs-data | parameter-names` converts files written
for an earlier libcuflynx, in place, and prints what it changed; `--dry-run` only prints. A file
already in the current form is left as it is. It replaces `cuflynx-migrate-parameter-names`, which
is removed (`cuflynx-upgrade parameter-names` takes the same options).

#### Removed — old obs_data and params_for_id spellings, and `cuflynx-migrate-obs-data`

No shipped or library file used them, so they are no longer read; the schema refuses them by name
("'variable' was unexpected"):
- obs_data items: `variable` (use `data_item_name` and `operands`), `name_for_plotting` (use
  `trace_name_for_plotting` / `item_name_for_plotting`), `obs_type` (use `operation`),
  `vm_path` / `im_path` and paths inside a `source` object (use `t_path` and `value_path`), and
  `data_type: "timeseries"` (use `"series"`); the top-level `data_item` key (use `data_items`).
- params_for_id: `operation` on a modifier entry (use `modifier`), and on a saved modifiers
  record.

- obs_data's `data_type: "prob_dist"` no longer gets its own advice: it is refused like any
  other unknown data_type. An observable scored against a distribution is a `constant` with a
  distribution `cost_type` and `prob_dist_params`.

`cuflynx-migrate-obs-data`, which rewrote those spellings, is removed with them. A bare list of
data items is refused too (see above).

#### Removed — old configuration keys and Python names

`user_inputs.yaml` keys and values that are no longer read are refused with a `ValueError`
naming what to write instead:
- `ga_options` / `debug_ga_options` -> `optimiser_options` / `debug_optimiser_options`.
- `do_mcmc` / `mcmc_options` / `debug_mcmc_options` -> `do_uq` / `UQ_options` /
  `debug_UQ_options`.
- `model_type: cellml_only` -> `cellml`.
- AADC `method: bdf_tape` / `bdf_kernel` -> `method: semi_implicit_signed` with
  `gradient_strategy: tape` / `kernel`.
- `sa_options.gradient_method: analytic` -> `auto`.
- solver_info keys of another solver are no longer moved across: `MaximumStep` on solve_ivp
  (`max_step`), casadi_integrator (`max_step_size`) or the cpp solvers (`dt_solver`), and
  `MaximumNumberOfSteps` on solve_ivp or CVODE_myokit (no such setting) or casadi_integrator
  (`max_num_steps`). The error lists the solver's own keys.

External funcs files import the built-in funcs as `libcuflynx.funcs.cost_funcs_user` (and
`operation_funcs_user`, `modifier_funcs_user`); the bare `from cost_funcs_user import ...` is
refused with that import.

Python names removed (use the second):
- `OpencorParamID`, `OpencorMCMC` -> `ParamID`, `MCMC`.
- `CVS0DParamID.run_mcmc()` -> `run_UQ()`; the `mcmc_options=` argument of `CVS0DParamID`,
  `run_UQ`, `MCMC`, `MCMC.from_param_id` and `MCMC_plotter` -> `UQ_options=`.
- `PARAM_MODIFIER_OPERATIONS`, `DEFAULT_PARAM_MODIFIER_OPERATION`, `param_modifier_operations`
  -> `PARAM_MODIFIERS`, `DEFAULT_PARAM_MODIFIER`, `param_modifiers`.
- `MODEL_TYPE_ALIASES`, `normalise_model_type`, `AADC_LEGACY_METHOD_ALIASES`,
  `migrate_legacy_solver_info_keys` (none needed), `paramID.TAPE_CONSISTENT_AADC_METHODS` ->
  `aadc_backend.TAPE_CONSISTENT_METHODS`, `CSV0DModelParser.split_0d_1d_vessel_array` ->
  `split_0d_1d_module_array`, `sobol_SA.create_SA_info` -> `_create_SA_info`.
- `libcuflynx.utilities.protocol_funcs` -> `libcuflynx.protocol_runners.ProtocolRunner`, and
  the dead `libcuflynx.obsolete` package.

The exported `run_pipeline.py` imports `libcuflynx.*` only and reads `do_uq` / `UQ_options`.

#### Changed — input files are checked against their JSON Schemas on read

obs_data, params_for_id, module config, module array and calibration workflow files are
validated against the schemas shipped in `libcuflynx/schemas/` whenever libcuflynx reads them,
so what an editor, PhLynx or CUFLynx validates is what libcuflynx accepts. `jsonschema` is a
core dependency.

- An error lists every problem, each with where it is (an item by its name) and what the field
  is for: `at data_items[2] ('systolic').value: [1.0, 2.0] is not of type 'number' (A
  constant's value and std are single numbers.)`.
- obs_data and params_for_id: the schema replaces the readers' own key and type checks, which
  are gone. Errors about unknown keys, types and missing settings read differently. Unknown
  `prior_params` keys, which were ignored, are refused, and prior names are still read in any
  case.
- Calibration workflows: schema first too. `spec.py` keeps only what spans keys and steps
  (which kinds use which sources, an emulator step's own values, where a model sits).
- Module configs and module arrays: their readers' checks run first, then the schema.
  The schema refuses what the readers did not check, for example `variables_and_units` access
  other than `access`/`no_access`, a variable kind other than `constant`, `global_constant`,
  `boundary_condition` or `variable`, and a port with no `variables`.
- Enums are generated from libcuflynx's registries: `python -m libcuflynx.schemas.registries
  --write`. The variable kind is now an enum, and `module_config_user/BVC_Kidney_module_config.json`
  had two `"variable "` (trailing space) fixed.
- PhLynx main's CA-format files and value lists are tested against the readers and schemas
  (`tests/test_phlynx_consistency.py`, `PHLYNX_DIR`; CI checks PhLynx out).

#### Changed — PhLynx's key names (#163)

- Module configs and module arrays use PhLynx's keys: `module_type`, `module_subtype`,
  `component_file`, `component_type`, `inp_instances`, `out_instances`. **Files CA writes use
  them**, and so do `resources/`, `module_config_user/` and the built-in module configs. The
  older `vessel_type`, `BC_type`, `module_file`, `module_type` (= the component, beside the other
  older keys), `inp_vessels` and `out_vessels` are refused; `cuflynx-upgrade module-config` and
  `cuflynx-upgrade module-array` convert them. Code reading a module dataframe's columns, or a
  normalised record's keys, sees the new names.

#### Changed — nested names, path references and interfaces (#582)

- **Nested levels are joined with `__`**: the submodule `lv` of the supermodule instance `heart`
  is `heart__lv`, its parameter `E_heart__lv`. A module-array or submodule name may not contain
  `__` nor begin or end with `_`. Names joined with a single `_` (`heart_lv/q`, `E_heart_lv`)
  are refused in parameters files, params_for_id and obs operands; `cuflynx-upgrade
  parameter-names` converts a parameters file.
- A host may name a submodule by its path (`heart/ra`, `neuron/soma/membrane`) in its own
  inp/out list, keeping its own order; a `per_submodule_*` key may be a path into a nested
  instance.
- A supermodule entry may declare an `interface` that hosts bind to by port type.
- `phlynx_*` keys on records and config entries are read and ignored.

#### Removed — `cuflynx-sequential-param-id`

The command and `user_run_files/run_sequential_param_id.sh` are gone, with the script and the
two obsolete copies behind them. The stage was never implemented: the command only said so.
Ordered calibrations and analyses are run by `cuflynx-calibration-workflow`.

#### Added — JSON Schemas for all four input files

- **`params_for_id.schema.json`**, new: the JSON form of params_for_id (version 1) that a CSV is converted to on read. Its entry keys, priors and prior settings are tested against `PARAMS_FOR_ID_ENTRY_KEYS` and `PARAM_PRIOR_TYPES`.
- **`obs_data.schema.json`** now describes the data items, prediction items and `protocol_info` (with `protocol_traces` and `protocol_shapes`), not just the top level: every key with its default, and the rules the parser enforces (unknown keys, required keys, constant vs series shapes, a ground truth per item).
- **`module_config.schema.json`, `module_array.schema.json`**: every key described; `variables_and_units` rows checked as `[name, units, access, kind]`; `multiply_factor` only on a Multiply port (and as a numeric string); list-form `multi_port` entries `"sum"`/`"True"`; `only_one_port` and `delay_info` added; names may carry surrounding whitespace, as the reader strips it.
- Tests check each schema against its reader: key sets, and inputs both refuse.

#### Added — parameter names written `<vessel>/<variable>`

- **The `/` form.** A parameters file may name a module's parameter `aortic_root/C` (or `heart/lv/E`, for a supermodule's expanded submodule; `global/R` or `R` for a global). A supermodule's parameterisation and `default_parameters` rows name a submodule's parameter `lv/E`, or `soma/i_M/rho_M` when nested.
  - Generated models keep their names (`C_aortic_root`), because CellML names cannot contain `/`.
- **Why.** The `_` form cannot be split reliably when names contain `_`, which supermodule rows had to do: `g_leak_Na` is `g` of `leak_Na` or `g_leak` of `Na`.
- **The old form is refused**, in host parameters files and supermodule rows; `cuflynx-upgrade parameter-names` converts it.
- **Checks on the new form.**
  - A host `/` row naming a vessel or variable the model does not have, or a global constant through a vessel, is an error.
  - A supermodule row naming a path that is not a submodule is an error.
  - A parameterisation's rows must stay bare variable names.
- **`cuflynx-upgrade parameter-names`** rewrites old names, in a host file (`--module-array`) or in a supermodule's files (`--supermodule-config`). It rewrites a name only when exactly one reading of it names a real variable of that module, and reports the others.

#### Changed — vessel arrays are now called module arrays

The file is `[file_prefix]_module_array.json` or `.csv`, and every model in `resources/` has been
renamed. A `[file_prefix]_vessel_array.json`/`.csv` is refused; `cuflynx-upgrade module-array`
renames and converts it. The
functions and constants that carried the old name are renamed in the same way
(`module_array_path`, `read_module_array_records`, `load_module_array`, `module_array_to_json`,
`PHLYNX_MODULE_ARRAY_COLUMNS`, ...), without aliases, as none of them was released;
`CSV0DModelParser.split_0d_1d_vessel_array`, which was, is now `split_0d_1d_module_array`
(the old name is removed). The 0D/1D split writes `[file_prefix]_{0d,1d}_module_array.csv`,
`convert_0d_to_1d` writes `[model]_hybrid_module_array.*`, and the JSON Schema is
`libcuflynx/schemas/module_array.schema.json`. The `vessels_csv_abs_path` config key is unchanged (the record keys are renamed by #163, above).

#### Changed — module instances are now called parameterisations

A module version's named parameter sets live in `parameterisations/<name>/<name>_parameters.csv`
(with `<name>_obs_data.json` and `<name>_params_for_id.csv`); a record or submodule picks one with
`"parameterisation"`, and a config entry names its default with `"default_parameterisation"`.
"Instance" now means one use of a version in a module array, as a PhLynx node does. The older
names are refused: rename an `instances/` directory to `parameterisations/`, and convert
`"default_instance"` with `cuflynx-upgrade module-config`. A module-array record or submodule must use
`"parameterisation"`: `"instance"` there is a ValueError, and invalid in the JSON Schemas. The
module is `libcuflynx.utilities.parameterisations` (was `module_instances`), with
`record_parameterisation`, `parameterisations_dir`, `parameterisation_parameters_path`,
`available_parameterisations`, `parameterisation_rows` and `component_parameterisation_rows`.

#### Added — JSON module arrays and supermodules

A module array can be a JSON list of records, `[file_prefix]_module_array.json`, with PhLynx's
keys (`name, module_type, module_subtype, inp_instances, out_instances`) or libcuflynx's (`name,
vessel_type, BC_type, inp_vessels, out_vessels`). A CSV array is now read by converting each row
to the same record, so both are processed identically; the `.json` file is preferred when both
exist, then `.csv`. Convert CSV arrays with
`python -m libcuflynx.utilities.config_schemas to-json <csv>... [--style phlynx|libcuflynx]`.
Every model in `resources/` that generated before generates byte-identical CellML from its CSV
and from its JSON conversion.

A module config entry with `"module_format": "supermodule"` and a list of `submodules` defines a
supermodule. An instance of it in a module array expands into `[instance]_[submodule]` modules
before anything else reads the array; `per_submodule_inputs`/`per_submodule_outputs` on the
instance link its hosts to individual submodules. Supermodules may nest. An optional
`default_parameters` CSV supplies parameters (renamed to the expanded names) wherever the
model's parameters file does not set them. See `tutorial/docs/design-model.md`.

JSON Schemas for both files ship in `libcuflynx/schemas/` (`module_array.schema.json`,
`module_config.schema.json`). The loaders check the same rules without a schema library;
`jsonschema` is a `[dev]` dependency only, for the tests.

The 0D/1D split for `couple_to_1d` now always writes `[file_prefix]_0d_module_array.csv` and
`[file_prefix]_1d_module_array.csv`, and the 1D generator reads the file the split wrote. Before,
an input named `_module_array.csv` gave split files the 1D generator could not find.

### Calibration and optimisers

#### Changed — every CMA-ES run evaluates its start value first (changes results)

- A CMA-ES run with two or more parameters sampled around its start value without evaluating
  it, so a run started at a known optimum (a warm start, a profile likelihood point with several
  free parameters) could end with a worse cost than its start. Every CMA-ES run now evaluates
  the start first, as one of `num_calls_to_function`, as one-parameter runs already did; the
  result is never worse than the start. CMA-ES results change slightly: one fewer CMA
  candidate fits in the budget, and a run whose candidates never beat the start stops one
  evaluation later.

#### Removed — the CMA-ES `sigma0` option

- `sigma0` was never applied (nevergrad picks the initial step from the bounds), and it is no
  longer in `PARAM_ID_METHODS['CMA-ES']`. user_inputs whose `optimiser_options` or
  `debug_optimiser_options` name it are refused with a `ValueError` saying to delete the line;
  so is a `CMAESOptimiser` given it directly.

#### Fixed — CMA-ES on one parameter no longer stalls at the bounds (changes results)

- A `CMA-ES` calibration of a single parameter could keep proposing points on the parameter's
  bounds and stop far from the minimum of a smooth cost. In one dimension nevergrad's `CMA`
  runs its OnePlusOne search, not CMA; on a stand-in cost it ended more than 1% of the box from
  the minimum in about a tenth of the seeds, and in a third when started on a bound. The
  optimiser now gives nevergrad a second, unused variable, so it runs CMA: none of 1,000 such
  runs fail. One-parameter CMA-ES runs give different numbers; runs with two or more
  parameters are unchanged. The start value is still the first point evaluated, so a search
  started at a known optimum (a profile likelihood point) never returns a worse cost.

#### Changed — a calibration writes its best fit's error per observable when it ends

- `CVS0DParamID.run()` ends by simulating once at the best fit and saving `percent_error_vec.npy`,
  `std_error_vec.npy`, `error_vec_names.npy` and `error_vec_data_references.npy`
  (`plot_outputs.ERROR_VEC_FILES`) in its output directory, with no figure. These were written
  only by `plot_outputs` (`cuflynx-plot`). One extra simulation per calibration; a failure to
  write them is a warning, not a failed calibration.
- A calibration interrupted (Ctrl-C, `KeyboardInterrupt`) writes them for its best fit so far
  (`best_param_vals.npy`, which the optimisers keep current). A run that is killed writes none:
  `CVS0DParamID.save_best_fit_errors()`, on an object built from the same inputs, writes them
  afterwards from its `best_param_vals.npy`.
- A run removes the last run's error files when it starts, so they always belong to the
  `best_param_vals.npy` beside them.
- `ParamIDPlotOutputs.plot_reconstruction_pages(..., save_figures=False)` computes the vectors
  without saving a figure; its label checks, which stopped the process, apply only when it saves.

#### Changed — the Goodwin benchmark's CMA-ES starts off the truth

`benchmarks/benchmark_specs.py`: CMA-ES starts at its model's values, and the Goodwin CellML's
values are the truth the synthetic data was made at; since CMA-ES scores its start it stopped at
once. It now runs on a copy of the CellML whose `ai`, `bi` and `Ai` start at 1.25 x the truth
(`GOODWIN_CMAES_START`, inside the bounds); the other methods are unchanged.

#### Changed — CMA-ES counts `max_patience` in generations: calibration results change

- **CMA-ES results change.** `max_patience` now counts generations (one population of
  candidates: 4 for two bounded parameters, at least the MPI rank count + 1) without an
  improvement, as the schema already documented. It counted single cost evaluations, so on one
  rank the default of 10 stopped a run after ten candidates without an improvement, under three
  generations: a 2-parameter windkessel fit with a 600-call budget stopped after 21-42
  evaluations at costs of 1e2, and now converges (cost < 1e-4, R and C within 0.02% of the
  truth) in 290-520. Runs use more of `num_calls_to_function` and reach lower costs.
- CMA-ES asks one whole generation per loop and spreads it over the ranks, instead of one
  candidate per rank. On one rank the candidates are the same as before; on more ranks the
  trajectory changes, because asking one per rank split generations so that nevergrad asked pycma
  for the next generation before the last was told.
- The CMA-ES `sigma0` option is not applied (nevergrad picks the initial step from the bounds), so
  the run no longer prints an "Initial sigma" computed from the mean of the parameter ranges; a run
  given `sigma0` says it is not applied. pycma's `InjectionWarning: orphanated injected solution`,
  raised inside nevergrad's ask/tell, is silenced.

#### Changed — the 3compartment model starts inside its calibration bounds (changes results)

- `resources/3compartment_parameters.json`: `global/q_lv_init` is 1e-3 m3, inside the bounds
  [2e-4, 1.5e-3] of `3compartment_params_for_id.json`. Simulations of this model, and
  calibrations started from its defaults, give different numbers.

#### Changed — CMA-ES is the default calibration method (changes results)

- A calibration whose user_inputs name no `param_id_method` runs CMA-ES; it ran the genetic
  algorithm, whose population of 744 per generation needs a budget of at least that many
  evaluations. Set `param_id_method: genetic_algorithm` to keep the old behaviour. The output
  directory name follows the method (`CMA-ES_<prefix>_<obs>`). A front end reads the default
  from `SOLVER_SCHEMA['default_param_id_method']` (`DEFAULT_PARAM_ID_METHOD`).
- The shipped `user_run_files/user_inputs.yaml` names `param_id_method: CMA-ES` (it named
  `genetic_algorithm`), so a calibration run from it, or from a test config read from it that
  sets no method, runs CMA-ES.
- The genetic algorithm's default population is unchanged. `benchmarks/README.md` notes the
  test that would decide whether it should scale with the number of parameters.

#### Fixed — the dict route, the file route, workflows and CUFLynx give the same results

- `offline_pre_time` is applied on every route. The dict route (`init_from_dict`, then
  `set_ground_truth_data` / `set_params_for_id`) skipped the warm-up and the
  `OFFLINE_PRE_TIME_INIT_STATE_ERROR` guard, which only the constructor ran, and Sobol SA never
  applied `offline_pre_time` on any route. One helper, `paramID.apply_offline_pre_time`, now
  runs both from the constructor, the setters and Sobol SA. **A calibration or Sobol SA of a
  parameter that sets a state's initial value (e.g. `q_lv_init`) with `offline_pre_time` now
  raises on the dict route and in Sobol SA as it already did on the file route**: the warm-up
  froze that state, so the parameter had no effect. Drop `offline_pre_time` and put the whole
  warm-up in `pre_times`, or calibrate a constant instead. On every backend the warm-up starts
  from the model's initial values each time, so setting the obs_data twice gives the state once
  does, and a protocol without `offline_pre_time` set after one with it clears the warm-up
  (`clear_offline_default_state` on the helpers).
- For the CellML (variable-step) solvers, `MaximumStep` sets the maximum step and `dt_solver`
  is not read. The user_inputs parser no longer overwrites `MaximumStep` with `dt_solver` (so
  workflow steps and `SensitivityAnalysis.init_from_dict` ran with a different maximum step than
  `CVS0DParamID.init_from_dict` and CUFLynx). **Giving both with different values now raises**,
  in the parser, `CVS0DParamID` and `SensitivityAnalysis`. A `dt_solver` alone no longer sets
  `MaximumStep` for these solvers: it warns, once per run, that `dt_solver` has no effect and
  the step is unbounded unless `MaximumStep` is set.
- `CVODE_myokit`'s default `rtol` is 1e-6 everywhere: `get_solver_info_default('cellml')` now
  reads the declared defaults (`SOLVER_INFO_FIELDS`) instead of its own 1e-8. A config with no
  `solver_info` that went through the user_inputs parser ran at 1e-8 before.
- `run_param_id` with `DEBUG` and no `debug_UQ_options` uses `UQ_options` (it raised `KeyError`).
- `SensitivityAnalysis.init_from_dict` no longer edits the caller's dict.
- A workflow's `step_result.json` records `solver_info`, the solver settings the step ran
  with, for every step that runs a solver (calibration, sensitivity, emulation,
  identifiability, sweep).

### Calibration workflows

#### Changed — a workflow step goes stale only when what it runs with changes

- **A parameters file counts by its values.** A step's recorded `parameters`,
  `target_parameters` and `target_parameters_file` inputs, and a module library's
  `*_parameters.json` files, are hashed by each parameter's path, `value` and `units`
  (`runner.parameters_digest`). Editing a note (`data_reference`), `origin`, `reason` or
  derivation leaves the steps current; the outputs that show them read the file when they are
  written, so the next run (`--stale-only` too) writes the calibrated parameters, the
  calibrated CellML, the target model and the provenance graph's value boxes with the edited
  notes. A step's own generated model keeps the notes it ran with.
- **The funcs files leave the settings digest.** `operation_funcs_external_path`,
  `cost_funcs_external_path` and `modifier_funcs_external_path` are not hashed with a
  step's settings: each file is an input of its own, by its content (`operation_funcs`,
  ...). So a workflow folder that is moved, or a packed workflow (which carries its funcs
  under `settings/`) unzipped elsewhere, keeps its steps current; editing a funcs file
  still makes them stale.
- Runs recorded before this change are stale once, on the next status or `--stale-only` run.

#### Added — the plan lists every value of the target, with where it comes from

- `plan_workflow` (and `run_calibration_workflow(dry_run=True)`) returns `target_values`:
  every value the target's model uses, before any step runs, each
  `{name, value, units, origin, data_reference, reason, source, calibrated_by}`. They are the
  target's parameters file's rows, then a module array's values from its module library (its
  supermodules' and records' parameterisations, as generation merges them in), or a CellML or
  external model's constants that file does not set. `origin` is the one recorded by the file
  that sets the value, the library's parameterisation included (`None` where none is
  recorded); `source` names that parameterisation (`''` for the target's own file);
  `calibrated_by` lists the calibration steps whose values land on it. Names are written as the
  target's parameters file writes them (`A/p`, `heart/lv/E`, a global by its name).

#### Fixed — a calibration workflow run copied elsewhere stays current

- A step's settings digest counts a path setting (`external_modules_dir`) by the module files
  it names, not by its absolute path, and leaves the funcs files out (each is an input of its
  own, by its content; see "a workflow step goes stale only when what it runs with changes"
  above). A workflow
  and its run copied to another folder no longer show every step stale, and editing the funcs
  file now makes the steps that read it stale. A step with such a setting that ran before
  this release shows its settings as changed until it runs again.

#### Added — figure and simulate steps in a calibration workflow; `external_figures` is refused

- **A `figure` step** draws a workflow's figures: `"function": "figures/fig.py:draw"` names a
  Python function, and `"inputs": {"curves": {"sweep": "scan"}, "fit": {"values": "fit_a"}}`
  gives each of its parameters one kind of result of one step (`sweep`, `values`, `obs_data`,
  `params_for_id`, `sensitivity`, `progress`, `fit_errors`, `best_fit`,
  `emulator_validation`,
  `distribution`, `laplace`, `reduction`, `mcmc_chain`, `validation`,
  `posterior_predictive`). libcuflynx loads the results, calls the function with them and `out_dir`, and records the files it returns. The function runs no
  simulation, and is called with Matplotlib's settings as the rc file gives them. `"files"` lists
  helpers the script reads. A run draws every figure step that is out of date (its script, files
  or declaration changed, or a step it reads ran again) and whose inputs are current, whatever
  `--from-step` and `--only` say; a failing figure does not stop the merge. Figure steps are in
  the provenance diagram, `plan_workflow`, the methods LaTeX and `pack_workflow`
  (`figures/<step_id>/`). See "Figure steps" in the parameter-identification docs.
- A figure input also reads the newer step kinds: `values` a combine step, `distribution` and
  `laplace` a uq step, and `profile_likelihood` an identifiability step's profiles.
- `WorkflowBuilder.add_simulate(...)` and `add_figure(id, function='figs/draw.py:draw',
  inputs={...}, files=[...])` write these steps, with their paths relative to the workflow file.
- **Every figure script runs on its own too**: its `main` calls
  `libcuflynx.calibration_workflow.figures.figure_main(draw, argv)`, which loads the same inputs
  from a run directory with the same loaders (`python fig.py <run_dir> [--step ID] [--out-dir
  DIR]`, or `--input name=kind:step`). `figures.output_differences(dir_a, dir_b)` compares two
  sets of outputs: the same files, images pixel by pixel, other files byte for byte.
- **Standard figures**: libcuflynx ships `standard_figures.py`, a figure script with
  `sweep_traces`, `sweep_features`, `prediction_plots` (an obs_data's `prediction_plots` from a
  simulate step), `validation` (the held-out prediction items against the model: a score
  table, a parity plot of the scalar items and a plot per series item, from the `validation`
  input), `protocol_inputs` (each `params_to_change` entry over time, numbers, traces
  and shapes, from an obs_data), `sobol_indices`, `local_sensitivity` (a heatmap of a local
  analysis's relative sensitivities), `pca_modes` (per PCA mode its feature loadings and each
  parameter's ST, from a reduction step), `calibration_progress` (cost and normalised
  parameters per generation, from the `progress` input: a calibration's optimiser history),
  `mcmc_diagnostics` (each walker's trace, running mean and autocorrelation, from the
  `mcmc_chain` input: a calibration's MCMC chain),
  `emulator_validation` (parity and residual plots at an emulation step's held-out points),
  `fit_errors` (the best fit's error per data_item, in percent and in noise stds, from a
  calibration step's `fit_errors` input), `best_fit` (each data_item against the calibrated
  model over its trace, a page per trace and experiment, from a calibration step's `best_fit`
  input: its saved best-fit outputs and obs_data), `posterior`, `laplace` and
  `posterior_predictive` (a uq step's check: each scalar observable's model intervals
  in noise stds from its data, titled with the coverage, and the kept traces against
  the recorded ones). A `sensitivity` input also carries `local` (a local analysis's
  relative and absolute sensitivities), and a `reduction` input is a reduction step's report
  with its PCA modes.
  `figures.write_standard_figures(<dir>)` copies it beside a workflow, where figure steps name
  its functions. A `sweep` input now also carries `manifest` (`sweep_manifest.json`), which
  records the feature plots' point groups (`plot_groups`).
- **A `simulate` step** runs a model once through its protocol: a sweep of no parameters, with
  the same files, `fixed_from`, `result_from` and `on_target`. `"simulate": {"outputs": [...]}`
  names the variables recorded over time. A step of one point also writes
  `validation_results.json`, the obs_data's prediction items that carry a value against the
  model, as `cuflynx-run-predictions` does.
- **Migration: `external_figures` is refused.** The key recorded commands that libcuflynx never
  ran. A workflow file with it now fails to load, with a message naming the entries: write each
  as a `figure` step (a `simulate` step runs the model for it). Nothing converts it
  automatically, because a command is not a Python function. The provenance graph keeps
  `schema_version` 3: it no longer produces `external` nodes, and still draws one in a graph
  written earlier.
- A run's recorded workflow digest leaves figure steps out, so adding or changing one after a
  run keeps the run's values current.

#### Fixed — a step error raised on rank 0 reaches the other ranks

- A `WorkflowStepError` raised inside rank 0's part of a step (a reduction that fails, a Sobol
  run that wrote no indices) could not be unpickled on the way to the other ranks, so the run
  ended with a `TypeError` about `__init__` in place of the step's message.

#### Changed — calibration workflows name modules `module`, not `vessel`: convert workflow files

- A workflow step places a library module with `module` (was `vessel`) and renames a module
  array's modules with `module_map` (was `vessel_map`). Each calibrated, fixed or set record in a
  run's `step_result.json` names its module `module` (was `vessel`), and a selection step's plan
  entry (`--dry-run`) names where its library module sits `place` (was `vessel`).
- The older keys are refused, naming `cuflynx-upgrade workflow <workflow file or directory>`,
  which converts workflow files and the `step_result.json` files of earlier runs in place
  (given a directory, every one below it). A converted run stays current: its steps are not
  run again.

#### Added — a sweep parameter takes `values` and `factors` together

A calibration workflow's sweep parameter may give both: its values are the `values`, then
the `factors` x the value the step's model gives it (`{"values": [1, 10, 100], "factors": [1]}`
sweeps 1, 10, 100 and the model's own value). Other keys are refused.

#### Added — protocol factors: a workflow step's protocol multiplies the values its model has

- `protocol_info.params_to_change_factors`, in the shape of `params_to_change`, gives a parameter
  as factors on the value the step's model gives it (after `fixed_from` / `result_from`; on the
  target, the merged values). The calibration workflow resolves them once per step into absolute
  `params_to_change` in `<step_id>/inputs/<step_id>_obs_data.json`, which the step reads; the
  step's `step_result.json` records each base value and the step it came from under
  `protocol_factors`, and the provenance diagram names them. A parameter in both keys, or one the
  step calibrates or sweeps, is refused, and so is the key outside a workflow
  (`parse_obs_data_json`). `workflow_model` hands over the obs_data resolved against the view's
  model.

#### Fixed — a sweep step is stale when its `sweep` block changes

- A sweep step's recorded `settings` digest now covers its `sweep` block (parameters, values,
  outputs, design, zip) as well as its settings, so editing it makes the step stale:
  `--stale-only` reruns it and the provenance diagram marks it. Before, only the settings were
  digested, and a changed sweep kept its old results. Sweeps run before this release show as
  stale once.

#### Fixed — a packed workflow leaves out each module version's test output

- `pack_workflow` (and so a workflow run's packed inputs, CUFLynx's OMEX export of a workflow
  and a study's `inputs/system/`) copied every file of each module version it uses, including
  what the module library's tests write there: the `results/` and `plots/` directories and the
  HTML report. These are local output, not part of the module, and were most of an archive's
  size. They are no longer copied (`pack.VERSION_OUTPUT_DIRS`, `VERSION_OUTPUT_SUFFIXES`); a
  directory of those names deeper inside a version is still packed.

#### Changed — a workflow tab's model is generated faster

- `workflow_model(..., validate=False)` skips the trial run generation ends with (a Myokit
  compile, about half the time of a view), for a caller that compiles or runs the model itself
  straight after. A model with parameters left unset is still refused. The default is
  unchanged. In code, the generation dict key is `validate_generated_model: False`.
- One pint `UnitRegistry` per process (`utility_funcs.unit_registry()`), where every
  `UnitConverter`, so every generator, built its own (about a second each).

#### Changed — the tutorial notebooks calibrate through a calibration workflow

- Section B of `tutorial/interactive/generation_and_calibration.ipynb` builds a calibration
  workflow with `WorkflowBuilder`: the obs_data from `ObsDataCreator`, the notebook's own
  feature through `add_operation`, then the steps `screen` (sensitivity), `top2` (reduction,
  in place of `choose_most_impactful_params_sobol`) and `fit` (calibration of what `top2`
  kept), each added and run (`wf.run()`) in its own cell, read with `wf.result` and plotted with
  `plot_step`. The ProtocolRunner
  demo runs `wf.model("fit")`. The notebook ends by writing `calibration_workflow.json`, which
  `cuflynx-calibration-workflow` (also under `mpiexec`) and CUFLynx's Workflow tab run with the
  same results. Sections A and C are unchanged.
- The inputs changed so that every route runs the same study: the solver settings are given
  once, at workflow level (`solver: CVODE_myokit`, `MaximumStep` 0.001, `rtol` 1e-6, `atol` 1e-8,
  no `dt_solver`), where the notebook replaced `solver_info` with `{"dt_solver": 0.01}`, which
  dropped the solver's step and tolerances; the Sobol samples and the genetic algorithm are
  seeded; the genetic algorithm's population is given in full (`DEBUG`'s small sizes) instead
  of through `DEBUG`; `cost_type`, which the genetic algorithm does not read, is gone; and the
  protocol has no `offline_pre_time`, which would have overwritten the calibrated initial blood
  volume `q_lv_init` with a steady state saved at its default value (the warm-up is all
  `pre_times`).
- `generation_and_calibration_test.ipynb` is replaced by `workflow_quickstart.ipynb`: every
  `WorkflowBuilder` call on the 3-compartment model in a few minutes (sensitivity, reduction,
  calibration, identifiability, an emulator when `[emulation]` is installed, a set step, an
  on-target sweep; `run()`, `run(only=, ranks=2)`, `status`, `result`, `plan`, `plot_step`,
  `model`, `WorkflowBuilder.load`, `pack_workflow`). Both notebooks run again from the top in
  the same folder: steps that are done and current are not run again. Its quick test is the CI coverage of the builder in
  a kernel.

#### Fixed — the calibration workflow's provenance diagram and study manifest

- A step's parameter count includes the parameters `priors_from` adds (`params_for_id_used`).
- Every step generated from a model gets an arrow from its model source, not only steps with no
  `depends_on`; a step whose model is not the target's has a source box of its own.
- `provenance.svg` names the values: a step's calibrated values, its priors and the values
  earlier steps fixed (calibrated by which step on which obs_data, or set by hand and why), the
  merged values in the target and the model source's values, a few per box.
- The study manifest names a step's `manifest` only when that file exists (a `set` step has
  none), and an external target's merged values file as `target.generated_parameters` instead of
  calling its `.py` a `generated_model`.
- `workflow_model(..., 'target')` takes the obs_data, params_for_id and results of the last
  calibration on the target that has run, not the first, and marks merged values set by hand
  with their `origin` and `reason`.

#### Added — calibration workflows can express a GUI study

- **A CellML model as a workflow's target and steps' model:**
  `{"cellml_model_path": "model.cellml", "parameters": "values.json"}` (`parameters` optional;
  `spec.CellMLModel`, the builder's `cellml_model()`). Its parameters are its constants, named
  `component/variable`. A step runs a copy with its values written in by the calibrated-model
  writer (below; flattened when the file has imports, checked after writing), as
  `model_type: cellml`, or with `model_type` `python`, `casadi_python` or `aadc_python` as the
  Python generated from that copy (`spec.CELLML_MODEL_TYPES`; the values still go into the
  CellML). `write_calibrated` writes `<stem>_calibrated_parameters.json` and
  `<stem>_calibrated.cellml` beside it; a pack copies it with its imports.
- A step on a CellML model reads a params_for_id, set entry or sweep name as the engine
  does: `global/q_lv_init` is the constant `parameters_global/q_lv_init`
  (`calibrated_model.constant_named`, the first of `model_qname_candidates` the model has).
  Such a name was refused as "not a constant of the CellML model", though a direct run of
  the same files calibrated it.
- **`fixed_from` with a parameter subset:** an entry may be
  `{"step": "<id>", "parameters": [...]}` (the builder's `fixed()`), which fixes only those of
  the values the step calibrated or set, named as its model names them (as `priors_from`'s
  `parameters`); its other values, and the values it was itself given, are not passed on. A
  name the step does not calibrate or set is refused with the names it has. A step id alone
  still fixes every value. A front end can tell from
  `$defs.step.properties.fixed_from.items` accepting an object.
- **A `combine` step kind:** `{"kind": "combine", "combine_from": [ids], "combine": {"method":
  "best_fit" | "mean"}}` gives one value per parameter from several calibration, set or combine
  steps: the values of the calibration with the lowest cost (calibrations of the same obs_data,
  `cost_type` and parameters), or each parameter's mean. Later steps take from it
  (`fixed_from`, `start_from`, `result_from`, a scale), and the target takes its values in
  place of its inputs'. The builder's `add_combine()`. A front end can tell from `combine` in
  `$defs.step.properties.kind.enum`.
- **A reduction chosen by hand:** `param_reduction_options` `{"method": "manual", "parameters":
  [names], "reason": "..."}` keeps the params_for_id entries named (as their entries are
  labelled) and reads no Sobol run (`parameter_reduction.ManualReduction`). In a workflow, such
  a reduction step has no `sensitivity_from` and names the `params_for_id` it keeps entries of;
  a step fitting its choice (`params_for_id_from`) is checked before anything runs, since what
  it calibrates is known from the file. The provenance graph marks the step's box
  `set_by_hand`. The builder's `add_reduction(method='manual', parameters=, reason=,
  params_for_id=)`. `ANALYSIS_OPTIONS['param_reduction']` has the two options, `parameters`
  with the new descriptor type `list`. A front end can tell from `manual` in
  `$defs.param_reduction_options.properties.method.enum`.
- **`start_from`** on a calibration: a calibration or set step whose values of the step's own
  parameters are where its fit starts (the model is generated with them, so they are x0). They
  are not fixed. The builder's `add_calibration(start_from=)`.
- **A `uq` step kind:** MCMC or a Laplace approximation (`UQ_options.method`: `mcmc`, `laplace`)
  at `result_from` (a calibration or set step) or at the model's values, with no fit. It stores
  its distribution (`<step>/distribution/`), which `priors_from` takes. The builder's
  `add_uq()`. Outside a workflow, `param_id_run_script.run_uq(inp_data_dict, best_param_vals,
  method)`, and `do_uq` with `method: laplace`. `ANALYSIS_OPTIONS['uq']` offers `laplace` and
  its `num_samples`. A calibration with `store_distribution` and `method: laplace` is refused
  (use a uq step). An empty `UQ_options` is MCMC with the defaults, and `add_uq()`'s
  `uq_options` defaults to `{}`.
- **A uq step runs the posterior predictive check** after its MCMC (draws from the chain after
  `burn_in`) or Laplace approximation (draws from its stored samples), into
  `<step>/posterior_predictive/`; `step_result.json` names `posterior_predictive_dir`,
  `posterior_predictive_draws`, `posterior_predictive_coverage`, `posterior_predictive_series`
  and a `posterior_predictive_summary`. New `UQ_options`: `posterior_predictive` (default true)
  and `posterior_predictive_samples` (default 100). `posterior_predictive(samples=...)` checks
  given draws in place of a chain, and a `CVS0DParamID` built to run MCMC can be the `client`
  (`posterior_predictive.engine_of`).
- **One calibrated-model writer** (`param_id.calibrated_model`): `write_cellml_values(path,
  values, output_path, flatten=None)` and `substitute_parameter_values(text, values)` write
  values named `vessel/param` or `component/variable` and return a report, `{'updated',
  'unresolved', 'resolved': {name: 'component/variable'}}` (with `path` and `flattened` from
  the file writer). `flatten=None` flattens a file with imports (a generated model) and writes
  a single-file model in its own form, with only the values changed.
  `write_calibrated_model(..., flatten=None, return_report=False)` and
  `CVS0DParamID.write_calibrated_model(..., flatten=None)` (report in
  `calibrated_model_report`) use it, as do a workflow's CellML steps, so a best fit gives the
  same file from CA, a workflow and CUFLynx. An unresolved name is a warning.
- **Signed local sensitivities:** `method: local` also writes `local_sensitivity_signed.csv`,
  d ln Y / d ln p = (p / Y) dY/dp, NaN where Y = 0, its rows labelled as the Sobol outputs
  (`<item_name_for_plotting> (Exp<e>, Sub<s>)`, `sobolSA.output_labels`). The nominal features
  are evaluated before the sensitivities. `get_local_sensitivities()` adds `signed`,
  `signed_output_names` and `nominal_feature_vals`; a workflow's local sensitivity step records
  the file as `local_sensitivity_signed`.
- **`emulator_dir`** on a calibration, sensitivity or uq step: an emulator trained outside the
  workflow, in place of `emulator_from`; hashed into the step's inputs and packed.
- **An identifiability step on an emulator:** `emulator_from` or `emulator_dir` (the builder's
  `add_identifiability(emulator_from=, emulator_dir=)`), for a Laplace analysis or a profile
  likelihood; `cuflynx-identifiability` reads `use_emulator` as a calibration does. The
  `result_from` point of a step on an `emulator_dir` is no longer written into its model,
  which made the emulator stale.
- An identifiability step's `result_from` is optional (the analysis is then at the model's
  values), and `result_from` may name a set step.
- After a calibration step, the observables at its best fit and the error vectors
  (`percent_error_vec.npy`, `error_vec_names.npy`), and, for a CellML model, the step's
  calibrated CellML; a local sensitivity step records its nominal point (`nominal`), an
  identifiability or uq step its point (`at_source`).
- A calibration step checks its best fit against the obs_data's held-out data (prediction
  items with a `value`): `validation_results.json` in its run directory, named by
  `validation_results` in `step_result.json`, with each item's statistics under `validation`.
- An identifiability step with `ia_options.method: profile_likelihood` records its profiles:
  `profile_likelihood_dir`, and under `profile_likelihood` each parameter's file, the value
  profiled about, its cost and its 95% interval.
- A calibration step whose params_for_id has a modifier entry records and merges the values
  of the parameters it modifies, `modifier(theta, baseline)`, and records theta under
  `modifiers`. It recorded theta as each parameter's value, so the merged target had theta in
  place of the parameter.
- **A modifier's theta as a point:** a point set step entry `{"entry": <params_for_id
  modifier entry name>, "theta": ..., "reason": ...}` (the builder's `set_theta`), and the
  thetas a calibration fitted, are where a step with `start_from` or `result_from` starts or
  analyses that modifier entry; the parameters it modifies keep their values in the step's
  model. A params_for_id modifier entry takes `theta`, its starting and nominal value, which
  the step's copy of the params_for_id carries. An identifiability, uq or local sensitivity
  step with a modifier entry and no point was at the first modified parameter's value read
  as theta; it is now at the theta that leaves the parameters at the model's values.
- **`"point": true` on a set step:** its values are only a point for `start_from`,
  `result_from` or `fixed_from`. They are not merged into the target (nor given to an
  `on_target` sweep), so they give the target no second value of a parameter, and the
  provenance diagram labels the step "point only, not in the target". The builder's
  `add_set(..., point=True)`. An explicit key, so a hand-written workflow's meaning never
  depends on how its steps are used.

#### Changed — a parameter is given by one step

- Two calibration (or combine) steps that give the target, or a step, the same parameter and
  do not take from each other are a `WorkflowError`, naming the parameter, the steps and what
  they give it to; a `combine` step settles it. For the target it is raised where the target
  is merged for use (a run of more than one step, an `on_target` sweep, the calibrated
  parameters); reading, the plan (its `target_overlap`) and a run of one step warn and use the
  later step's value (`resolve_workflow(workflow, target_overlap='warn' | 'error')`). Two set
  steps that do not take from each other setting one parameter warn, naming the one used. This replaces the "calibrated by more than one
  step" warning: a step that takes from the other, directly or through other steps, replaces
  its value with no warning, as does a set step. A step given a parameter by a step and by one
  that took from it (`fixed_from`, `result_from`) gets the later one's value, where it was
  "given two different fixed values" before. A step fitting a reduction's choice is checked at
  the merge, once the reduction has run. **Migration:** a workflow that calibrated a parameter
  in two unrelated steps and relied on the later one winning now names that: give the later
  step `"fixed_from"` or `"start_from"` the earlier one, or add a combine step.

#### Fixed — calibration workflow fixes

- The provenance diagram marked every step on a CellML model stale: it compared the file's
  sha256 with the step's `cellml_model` input, which the runner records as the digest of the
  file and its imports. Both now use `runner.input_digest`, which also checks an
  `emulator_dir` input (a directory) rather than reporting it missing.

- Local sensitivity analysis run from a configuration that names its obs_data and params_for_id
  files (`cuflynx-sensitivity`, a workflow's sensitivity step) raised "Local SA needs the config,
  ground-truth data and params for id": its engine now reads those files itself.

- A parameter given by more than one step was checked against every candidate a step fitting a
  reduction's choice (`params_for_id_from`) might calibrate. Such a step is checked once the
  reduction has run, against what it kept.
- A sensitivity, identifiability or uq step's `fixed` (in `step_result.json` and the
  `workflow_model` view) listed its own parameters' values from `result_from`. They are the
  point it analyses (`at`, or a local analysis's `nominal`), not fixed values; the view's model
  now has them too.
- An MCMC or Laplace uq step announced optimiser defaults, and a local sensitivity analysis
  Sobol's `num_samples` and `sample_type` defaults, that they do not use.
- `write_calibrated` rounded the calibrated parameters file, and so the target's calibrated
  CellML, to 10 significant figures; both keep full precision, as a step's calibrated CellML
  does. The command reports the calibrated CellML it writes, and `--help` names it and every
  step kind.
- A pack put a CellML target at `inputs/_target/<its folder>/`; it is now in
  `inputs/_target/`, with its imports at their relative paths.

#### Added — external Python models in calibration workflows

- A calibration workflow's `target`, and its steps' `model`, may be an external Python model:
  `{"external_model_path": "model.py"}` (`spec.ExternalModel`, the builder's
  `external_model()`). It is never generated: each step runs the `.py` with its values -- the
  `SIM_HELPER.parameters` defaults with the step's fixed values over them -- in
  `<step>/model/generated_models/<step>/<step>_parameters.json`. Every step kind runs on it.
  It must be the target and every step's model; parameters keep their `component/variable`
  names, and a name the class does not declare is refused when the workflow is resolved.
  `write_calibrated` writes `<prefix>_calibrated_parameters.json` beside the `.py`
  (`heat1d_model.py` -> `heat1d_calibrated_parameters.json`), and a pack copies the `.py` with
  the files beside it.
- New user input **`external_parameters_file`** (`model_type: external_python`): a parameters
  file whose values replace the class defaults, set on the user class after `init_solver` and
  kept by `reset_and_clear`. The parser passes it to the helper as the `external` solver's new
  `solver_info` field `external_parameters_file`.
- Example: `funcs_user/example_model_external/heat1d_calibration_workflow.json` (a `set` step,
  a calibration with MCMC, and a refinement with its posterior as the prior).

#### Added — building a calibration workflow in Python (`WorkflowBuilder`)

- `libcuflynx.calibration_workflow.WorkflowBuilder` makes a `calibration_workflow.json` with
  API calls: `add_calibration`, `add_sensitivity`, `add_reduction`, `add_emulation`,
  `add_identifiability`, `add_set`, `add_sweep` and `add_step`, whose keyword arguments are the
  schema's step keys, with the helpers `library_module`, `module_array`, `selection`, `prior`,
  `set_value` and `scale_value`; then `check`, `write`, `plan`, `run(only=, from_step=, force=,
  ranks=)`, `status`, `result`, `model`, `step_dir` and `plot_step`. Each step, and the
  workflow's settings, are checked against the schema when they are given. obs_data and
  params_for_id may be dicts (or the in-code `{vessel_name, param_name, min, max}` entries),
  written as files under `data/` beside the workflow. The result is an ordinary workflow file
  that the command line and CUFLynx run and `pack_workflow` packs.
  A run's first line names the steps it runs and those it keeps (done and current), or says
  that nothing is left to run and how to run every step again (`wf.run(force=True)`).
  See "Building a workflow in Python" in the parameter-identification docs, and the
  "Calibration workflows" page of the API reference.
- `run()` without `only` or `from_step` runs the steps that have not run or are stale and keeps
  the rest, printing a line for each step kept, so a script or notebook can be run again;
  `force=True` runs every step. `check()` (and `plan()`, `run()`) names what a run still
  needs: a module library when a model names library modules, and the `optimiser_options` the
  calibration method requires. `result(id)` returns what a step recorded.
- `add_operation` (and `add_cost_func`, `add_modifier_func`) writes functions defined in a
  script or notebook cell to the workflow's functions file; `remove_operation` and `functions`
  remove and list them. The file's header records a checksum of what was generated: a builder
  regenerates a file nobody edited (in a later session too) and refuses one edited by hand,
  written by something else, or (when writing) holding functions it does not have (another
  writer added them), until `add_operation(f, overwrite=True)` or
  `write(overwrite=True)`. `WorkflowBuilder.load` reads a hand-edited file's functions, and
  refuses to rewrite a file whose other top-level statements (a constant, a class) it would
  drop.
- `cuflynx-calibration-workflow --stale-only` and `run_calibration_workflow(stale_only=True)`
  run only the steps that have not run or are stale. Their defaults are unchanged: every step
  runs.
- A step can no longer be named `models`, `target`, `_target` or `inputs`, names the run's
  output directory uses itself (the schema refuses them). `WorkflowBuilder.model` generates
  under the run's `models/` folder.
- The genetic algorithm without `optimiser_options.num_calls_to_function` says so, instead of
  a `KeyError`. The messages for a result a step needs name the Python call
  (`wf.run(from_step=...)`) beside the command-line option, and a step left out of an `--only`
  run that never ran is reported as "not run", not as reusing its earlier result.
- `utilities.params_for_id_file.entries_to_document` converts the in-code params_for_id entries
  to the JSON document.
- `utilities.user_funcs_file` holds the layout of a user functions file (header, checksum line,
  extra imports, the `CUFLYNX_OPERATIONS` / `CUFLYNX_COSTS` / `CUFLYNX_MODIFIERS` list, one
  `def` per function): `funcs_file_source`, `write_funcs_file`, `read_funcs_file`,
  `is_unedited` and `unkept_statements`, for `add_operation` and for CUFLynx's "Custom funcs"
  dialog. The checksum line is a comment (`# libcuflynx-generated sha256: ...`).
- A workflow step's recorded inputs include the user function files it runs with
  (`operation_funcs_external_path`, `cost_funcs_external_path`,
  `modifier_funcs_external_path`), so editing one makes the steps that use it stale. Steps run
  before this are not made stale by it.
- **Run output.** `wf.run()` prints the `[workflow]` lines only. A step's full output goes to
  `<output_dir>/<step>/log.txt`, the rest to `<output_dir>/workflow_log.txt`;
  `run(verbose=True)` prints everything as well.
- **Paths.** `wf.directory`, `wf.path`, `wf.output_dir`, `wf.write()`, `wf.step_dir()` and the
  files in `wf.result()`, `wf.model()` and `wf.plot_step()` are `pathlib.Path`.
- `add_reduction` takes the reduction's options as `param_reduction_options={...}`.
- `wf.show_status()` and `wf.show_plan()` print `status()` and `plan()` as tables.
- `wf.clean()` lists the files the builder wrote that no workflow in the directory uses any
  more; `wf.clean(delete=True)` moves them to `data/removed/` and deletes nothing.
- `wf.plot_step(id, formats=('png',))` saves the figures in the formats asked for.

#### Changed — a workflow run with no output directory goes beside the workflow file

- `cuflynx-calibration-workflow <file>` and `run_calibration_workflow(<file>)` without an
  output directory run into `workflow_output/<workflow_name>` in the workflow file's
  directory, where they used the working directory. It is the builder's `wf.output_dir`, so the
  command and the builder continue one run. A workflow given as a dict still uses the working
  directory. To keep the earlier place, pass `--output-dir ./workflow_output/<name>`.
- `pack_workflow(..., overwrite=True)` (`--pack DIR --overwrite`) replaces an earlier pack. A
  directory holding anything a pack does not write is still refused.

#### Added — `set` and `sweep` workflow steps

- A `set` step declares values or scales by hand, each with a required `reason`. A scale multiplies
  a calibration or set step's value, or the target's own (`"of": "inherited"`). Later steps take
  the values with `fixed_from`, and they are merged into the target. Reports, the target's
  parameters, the calibrated parameters file and the provenance diagram mark them `set_by_hand`.
- A `sweep` step runs a model across chosen parameter values, by `grid` or `one_at_a_time`, and
  keeps every run in `<step_id>/sweep/`, spread across MPI ranks. A failed point stays as a NaN row.
  An obs_data's `prediction_items` give a feature per point, drawn as `feature_vs_input` plots. A
  sweep feeds nothing forward, so no step can take from it and it does not reach the target.
  On `CVODE_myokit` a point runs with no `MaximumStep` unless the step's `solver_info` gives one,
  as a calibration evaluation does, so a long `pre_time` costs no more per point than per evaluation.
- A sweep with `"on_target": true` runs on the target with every calibration's and set step's
  values merged as the target merges them, after all of them: each step's own values, in run
  order, so a value a step was only given as fixed never overrides a later set step. Its `zip` groups move parameters
  together as one axis, and a sweep with no parameters is one run of its protocol. The provenance
  diagram draws it below the merged box, with one box under it naming the files it wrote (their
  folder once, then each file), done only when every file exists.
- A workflow's optional `external_figures` declares figure scripts that run outside it: the
  command, the step or target they read from, and the files they read and write. libcuflynx never
  runs them. The provenance diagram draws each as a dashed box with its files, current, stale or
  not run by file times. A run's recorded workflow digest leaves `external_figures` out, so
  declaring them after a run keeps it current.
- The provenance graph is `schema_version` 2, for the new `figure` and `external` node kinds and
  `writes` and `reads` edge styles. The schema is closed, so the version goes up whenever it gains
  or changes a kind, style or key. `read_provenance_graph` and `provenance_svg` refuse a version
  they don't know, naming the version found and the versions they read; write an older run's
  graph again with `cuflynx-provenance <output_dir>`.
- `pack_workflow` gives an on-target sweep no model of its own: it runs on the packed target.
- The workflow's study manifest (`cuflynx_study`) stores a sweep step's `sweep_dir` and
  `sweep_results` relative to the working directory and resolves them on read, as it does every
  step's other outputs.

#### Added — a calibration workflow run writes its provenance

- A run writes `provenance_graph.json`, with a schema and a version, and `provenance.svg`, a
  self-contained diagram for reports. `cuflynx-provenance <output_dir>` writes them again from the
  output directory alone. Each box says what set its values: calibrated, measured, inherited or
  set by hand. A value nothing describes counts as unclassified, never as inherited.
- A step box counts only scored data_items as observables. Helper items, with weight 0, only
  feed other items, so they appear as `helper_items` in the graph.
- `workflow_result.json` records `libcuflynx_git` and `project_git` (`commit`, `dirty`) and
  `libcellml_version`.
- A parameter may carry `origin` (`measured`, `inherited` or `set_by_hand`) and `reason`, which
  `set_by_hand` requires. Generation carries both into its parameters file.

#### Changed — a step's result stays current only if everything before it does

- A step's recorded inputs now include its settings and the module library. Changed settings
  stop a later step reusing its result. A changed library is a warning and `library_changed` in
  `workflow_status`, since a library holds far more than one model uses.
- The provenance graph judges a step's settings as the runner does, by that step's settings
  alone: re-saving the workflow file with other formatting leaves every step current, and a
  change to one step's settings makes that step and the steps after it stale, not the others.
  `file_status` still says whether the file itself changed.
- `--from-step` and `--only` now check the whole chain of steps a result came from, not only the
  direct source, and refuse a result whose source ran again after it.

#### Added — calibration workflow steps that select instances of the target

A step's model may be `{"select": ["C"]}` (or `["heart/lv"]`, or several records) against a
module-array target. One instance runs as its library module placed at that instance; several run
as the module array they form, cut from the target. The step starts from the target's values for
them, and its obs_data and params_for_id name vessels as the target does. A boundary condition
the selection leaves open takes its value from the step's protocol (`params_to_change`), and one
with no value anywhere raises `UnsetParametersError`, which lists them. Any workflow step's
protocol now gives the parameters its model would otherwise leave unset. A nested selection starts
from the model's values under its path (`heart/lv`). The calibrated values are written
(`write_calibrated`, and `write_calibrated_parameters_to(source, output_dir, path)`, which writes
only `path`) as a copy of the target's parameters file with them set, a value inside a super
instance under its path; the target's own files and the supermodule version's template are not
changed.

#### Added — packing a calibration workflow

`pack_workflow(workflow, dest_dir)` and `cuflynx-calibration-workflow <workflow> --pack DIR`
copy every file a workflow needs to run into one directory: the workflow rewritten to the
packed files, each step's obs_data, params_for_id and module array with its parameters file,
each module version it uses (with every units file of its library), and the files its settings
name. Results are not packed. CUFLynx's OMEX export packs a workflow with it.

#### Changed — workflow settings paths are relative to the workflow file

`external_modules_dir` and the `*_funcs_external_path` settings of a calibration workflow are
read relative to the workflow file, like its other paths, not to the directory it is run from.

#### Added — analysis steps in calibration workflows

A workflow step has a `kind`: `calibration` (the default, so existing files are unchanged),
`sensitivity`, `reduction`, `emulation` or `identifiability`, so one `calibration_workflow.json`
records the whole order of a study.

- `sensitivity` runs Sobol or local sensitivity analysis (`settings.sa_options`).
- `reduction` ranks a Sobol step's parameters (`sensitivity_from`) and keeps the `top_n`
  (`reduction`: `index_type`, `criterion`, `threshold`), writing those rows of its
  params_for_id; a calibration fits them with `params_for_id_from`.
- `emulation` trains an emulator (`settings.emulator_settings`); a calibration or sensitivity
  step with `emulator_from` runs on it, with a copy of the emulation step's model.
- `identifiability` runs a Laplace analysis (`settings.ia_options`) at the values of the
  calibration in its `result_from`.

An emulation step may be trained on a reduction's parameters (`params_for_id_from`), and a
calibration with the same `params_for_id_from` and `emulator_from` pointing at it can sample
its posterior on that emulator (`store_distribution`). `SobolReduction`
(`libcuflynx.sensitivity_analysis.parameter_reduction`) is the reduction, usable on its own.

Only calibrations are merged into the target. The study manifest, `--dry-run` plan, status and
methods LaTeX (text and flow chart) show each step's kind, what it takes from where and its
outputs. `run_identifiability_analysis` takes `best_param_vals`, and Sobol indices are ranked by
`libcuflynx.sensitivity_analysis.sobol_ranking`.

#### Added — calibration workflows

`cuflynx-calibration-workflow <workflow.json>` (and
`libcuflynx.calibration_workflow.run_calibration_workflow`) runs calibrations in order and merges
their results into one target model. Each step names the three inputs of an ordinary param_id
run -- `model`, `obs_data` and `params_for_id`, paths relative to the workflow file -- so a
workflow works in any repository. A model is a CA module array, or a module of a module library
(`{module_type, version, parameterisation}`).

- **Names between models.** A module array keeps its vessel names (`vessel_map` renames them
  into the target's); a library module sits at a `submodule` of a supermodule target or a
  `vessel` of a module-array target, inferred when it occurs once. `--dry-run` checks that every
  calibrated parameter lands on a vessel of the target.
- **Fixed values.** A step can take earlier steps' calibrated values as fixed parameter values
  (`fixed_from`); it runs after the steps it takes values from.
- **Distributions and priors.** A step can store its MCMC posterior (`store_distribution`:
  chain, samples, stats; `StoredDistribution` samples and evaluates it). A later step can use it
  as a joint prior (`priors_from`), represented as a multivariate normal, independent normals or
  a KDE, each on a bounds-respecting scale.
- **Reruns.** `--from-step` / `--only` rerun part of a workflow, refusing when an input it would
  reuse has changed. `--dry-run` checks everything against the library and prints the plan.
  `--write-calibrated` writes the merged set beside the target's parameters file, as
  `<name>_calibrated_parameters.csv`, naming parameters `<vessel>/<variable>` and replacing rows
  written in either form.
- **A parameter calibrated by two steps** takes the later step's value, with a warning that
  suggests `priors_from` for a Bayesian update instead.
- **A step's `submodule`** is written `soma/i_M` when nested (`soma_i_M` is also read).
- **Schema.** `libcuflynx/schemas/calibration_workflow.schema.json`.
- **param_id.** `ParamID.set_joint_priors` / `CVS0DParamID.set_joint_priors` add log densities
  over several parameters to the log prior. `run_param_id` passes `joint_priors` from its input
  dict to both the calibration and the MCMC, and now returns
  `{'output_dir', 'best_param_vals', 'param_id', 'mcmc'}` instead of None.
- **Testing.** `libcuflynx.external_testing.workflow_library.build_workflow_library` writes a
  small module library with two workflows, for tests here and in CUFLynx.
- **Docs.** The params_for_id prior columns are now documented; the docs had said only uniform
  priors existed.

### Sensitivity, parameter reduction, identifiability and UQ

#### Changed — the PCA reduction leaves out unconverged derivative points by default: reduction results change

- **Reduction results change for every user.** `sa_options.jacobian_check_steps` and
  `param_reduction_options.redundancy_converged_only` now default to true: a Sobol run takes its
  local derivatives at `jacobian_step` and at half of it, and a `pca` reduction's redundancy check
  takes the `median` over the points where the two agree (within `redundancy_convergence_tol`).
  On the Goodwin benchmark this keeps 4 parameters, its Fisher count, where the old defaults kept
  5; FitzHugh-Nagumo (5) and Teusink (5) do not change, and on the 3-compartment test model all 8
  points converge. `benchmarks/param_reduction/redundancy_comparison_results.md` is unchanged: its
  rows name both settings, and the new defaults are its `K8_central_1e-2_checked`,
  `median_converged` entries.
- A Sobol run's derivatives cost twice the runs: `4 x jacobian_points x M` simulations, 5.8% of
  a 12-parameter run at `num_samples: 256` (was 2.9%).
- Reducing a Sobol run that has derivatives at one step (one made before this release, or with
  `jacobian_check_steps: false`) is refused, naming the two fixes: rerun it with both steps, or
  set `redundancy_converged_only: false` to use every point as before.

#### Fixed — identifiability, plotting and multi-run engines use the user operation, cost and modifier files

- `cuflynx-identifiability` (and an `identifiability` step of a calibration workflow) built its
  engine without `operation_funcs_external_path`, `cost_funcs_external_path` and
  `modifier_funcs_external_path`, so an obs_data naming a user operation stopped with an unknown
  operation there, although the calibration and sensitivity stages of the same run worked. The
  script now passes the three paths to the engine, as `param_id_run_script` does.
- The same paths were also missing from the engines built by `plot_param_id_script.py`,
  `run_multiple_param_id.py` and `MCMC_plotter.plot_mcmc_and_predictions`; `MCMC_plotter` now
  takes and keeps the three paths, and the plot script passes them.

#### Fixed — a Sobol analysis runs on casadi_python models

- A Sobol analysis of a `casadi_python` model failed (`'numpy.ndarray' object has no attribute
  'numel'`, or SALib's "could not broadcast input array"): it computed its features from
  numeric traces with the CasADi operation funcs. It now uses the numpy operation funcs for
  every model type, as a calibration does for its numeric evaluations.

#### Fixed — the PCA reduction keeps the redundant parameter the Sobol indices rank highest (changes results)

- With `redundancy_check`, the reduction kept at each step the parameter with the largest
  local effect not yet explained. Of two parameters that are redundant in the informative
  modes it could so keep the one with the lower Sobol index, on a small difference in local
  effect: on a 3compartment run, `E_lv_B` (local effect 24.3, ST 0.34 in the first mode) over
  `q_lv_init` (23.7, ST 0.61). It now keeps, of the parameters whose unexplained effect is
  still at least `min_mode_std`, the one with the highest Sobol index over the informative
  modes. The local effects decide which parameters are redundant; the Sobol indices, over the
  whole prior box, decide which is kept. Which parameters a reduction keeps can change; when it stops is
  decided as before.

#### Added — analysis options name the methods that read them

- An `ANALYSIS_OPTIONS` option read by only some of its mode's methods has `"methods": [...]`
  (sa_options `gradient_method` and `fd_rel_step`: `["local"]`; `num_samples`, `sample_type`
  and the `jacobian_*` options: `["sobol"]`; ia_options `num_points`: `["profile_likelihood"]`;
  the param_reduction options by reduction; the MCMC options of UQ_options: `["mcmc"]`). An
  option without it is read by every method. `analysis_options(mode, method)` returns a
  method's options, so a settings form shows and sends only those. No run reads the marker:
  what each method accepts is unchanged.

#### Changed — the PCA parameter reduction checks for redundant parameters

- `param_reduction_options.redundancy_check` (default true): a parameter is kept only if its
  effect on the informative PCA modes over its prior range, beyond what the parameters already
  kept explain, is at least `min_mode_std` noise stds. The effects come from a local Jacobian
  every Sobol run now saves (`all_outputs_n<N>_Sobol_local_jacobian.csv`: central differences
  at the first `sa_options.jacobian_points`, default 8, Saltelli base points, so
  with a step of 0.01 in ln(parameter), so 2 x `jacobian_points` x M extra runs, about 2.9% of
  a 12-parameter run at `num_samples: 256`; `jacobian_location`, `jacobian_scheme`,
  `jacobian_step` and `jacobian_check_steps` choose others). The redundancy is judged at each
  point and summarised over the points by `redundancy_statistic` (`median`, or `rms`),
  optionally leaving out points whose derivatives change with the step
  (`redundancy_converged_only`). The defaults come from
  `benchmarks/param_reduction/compare_redundancy.py`. One parameter per informative mode
  (`redundancy_check: false`) kept every parameter of a time course, which has more modes than
  parameters, and every parameter of a ratio or scaling symmetry.

#### Fixed — a failed Sobol sample is filled from its own outputs

- A failed simulation or feature in a Sobol run was replaced by the mean of all earlier outputs
  of every kind, mixing units. Each is now filled with that output's mean over the samples that
  ran, and `sobol_problem.json` counts them (`failed_samples`) with a warning.
- A Sobol run with `use_MPI=False` called a `generate_outputs` that does not exist. Every run
  now spreads its samples over the MPI ranks, one process running them all.

#### Fixed — `DEBUG: true` without `debug_UQ_options`

- A calibration (user_inputs.yaml or a calibration workflow step) with `DEBUG: true` and no
  `debug_UQ_options` stopped with `KeyError: 'debug_UQ_options'`. It now uses `UQ_options`, as the
  parser already does.

#### Added — parameter reduction by PCA modes of the Sobol outputs

- `param_reduction_options` (with `do_param_reduction`; `ANALYSIS_OPTIONS['param_reduction']`)
  chooses the parameters to calibrate after a Sobol analysis and writes them as
  `reduced_params_for_id.json` with a report, `param_reduction.json`.
- Why: (1) redundancy -- keep one parameter per direction the data can fix; on the
  3compartment study the full fits have a singular Fisher information (condition number about
  1e16 or singular) and the reduced fits 12-16. (2) noise-blindness -- a large Sobol index on an
  output that moves by less than its noise is not kept.
- `variance_fraction` defaults to 1: no relative cut, every mode above `min_mode_std` (the noise
  floor) counts. A smaller value is a cut that ignores the noise and can drop a small mode the
  data resolve.
- `method: pca` (the default) scales the Sobol outputs by their obs_data std and weight, takes
  their principal components, computes Sobol indices of each component's score, and keeps one
  parameter per component whose std is at least `min_mode_std` (1, the data's noise), largest
  first. Parameters that move the data the same way, and effects smaller than the noise, are
  not kept. `method: sobol` is the top-`n_params` ranking by Sobol index.
- The Sobol run also writes `all_outputs_n<N>_Sobol_samples.csv`,
  `all_outputs_n<N>_Sobol_outputs.csv` and `sobol_problem.json`.
- `tests/test_param_reduction_study.py` smoke-tests the 3compartment study end to end at a tiny
  budget (`run_study.py --methods` picks the parameter sets to calibrate, default all three).

#### Changed — a workflow reduction step takes `settings.param_reduction_options`

- A reduction step's options move from `"reduction": {"top_n": ...}` to
  `"settings": {"param_reduction_options": {"method": "sobol", "n_params": ...}}`; the old key
  is refused. Without `method`, a reduction is now `pca`.
- `param_reduction_options` belong to the reduction step's own `settings`; the workflow's
  settings and other steps refuse them. `{}` on a reduction step is `pca` with every default.
- `min_mode_std` is measured over the whole prior box, a global measure, not local to the fit.
- `SobolReduction(top_n=...)` is `SobolReduction(n_params=...)`, and `reduce` takes the Sobol
  run's directory rather than its indices CSV.

#### Added — profile likelihood for identifiability analysis (#519)

- `ia_options: {method: profile_likelihood, num_points, range_factor, optimiser_options}` holds
  each calibrated entry at a sweep of values around the best fit and re-calibrates the others at
  each one, on `@is_MLE` costs (`MSE` becomes `gaussian_MLE` with a warning; a cost with no MLE
  form is an error). The 95% interval is where `-ln L` stays within 1.92 of its minimum.
- `<param_id_output_dir>/profile_likelihood/` gets one JSON and PDF per entry and `summary.json`.
  Each JSON holds `param_values`, `costs` and `ci_95`, and each point's optimum:
  `other_param_names` and `optima`, one row of the other entries' values per point. The points'
  optimisers write no files, so the calibration's best-fit files are never overwritten.
- `ParamID.make_optimiser` builds the optimiser for a cost object; `ParamID.run` uses it.
  `remove_params_by_idx` re-indexes modifiers and per-entry lists.

#### Changed — local SA differentiates prediction features analytically

With `sa_options.include_prediction_items`, local SA's prediction-feature rows now use the same
arm as the data_item rows (CasADi jacobian, or Myokit CVODES sensitivities) instead of always
central finite differences: one extra solve rather than 2M. The prediction features are written
as the data_items of a second engine and differentiated by the existing code. Finite
differences are still used with `gradient_method: FD`, over an emulator, and, with a warning,
when Myokit's arm cannot take them: it needs every prediction feature in one and the same
sub-experiment.

### Emulators and surrogates

#### Added — a reduced parameter set is calibrated on the emulator of the full set

- A workflow calibration with `params_for_id_from` a reduction and `emulator_from` the emulator
  of the params_for_id that reduction chose from (it was refused) calibrates the parameters
  the reduction kept and holds the emulator's other parameters at their values in the
  emulation step's model. No second emulator is trained. The step's result has `held` (the
  held parameters and values), `held_at` and `emulator_params_for_id`; `calibrated`,
  `best_fit` and the values merged into the target are the kept parameters only. A held value
  outside its params_for_id bounds is refused, as are `store_distribution` and `priors_from`
  on such a step.
- `ParamID.set_calibrated_entries(labels)` (`calibrated_entries` in the dict given to
  `run_param_id`): calibrate only those params_for_id entries, the others held at their values
  in the model. The cost is evaluated at the full vector (`param_id.held_entries.HeldEntries`,
  which profile likelihood now uses for its held entry); `best_param_vals.npy` is the full
  vector and `held_entries.json` records what was held. Not with `do_uq` or `do_ia`.
- `workflow_model(..., validate=False)` skips the trial run generation ends with (a Myokit
  compile, about half the time of a view), for a caller that compiles or runs the model itself
  straight after. A model with parameters left unset is still refused. The default is
  unchanged. In code, the generation dict key is `validate_generated_model: False`.
- One pint `UnitRegistry` per process (`utility_funcs.unit_registry()`), where every
  `UnitConverter`, so every generator, built its own (about a second each).

#### Fixed — an emulator is not refused because its Python model has another file name

- A generated Python model (`python`, `casadi_python`, `aadc_python`) names its own
  `<prefix>_utilities.py`, so one CellML generated under two prefixes hashed differently and a
  run on an emulator trained under another prefix (a workflow step's emulator used by another
  step or run) was refused with "emulator is stale: model_sha256 has changed". The emulator's
  fingerprint now also holds `model_content_sha256`: the model file with that file name left
  out, and the utilities file, which the earlier hash did not cover. An emulator stored
  without it is checked on `model_sha256` as before, so it needs no retraining unless it hit
  this refusal.

#### Changed — "surrogate" is the heading over emulators and reduced-order models

- **Docs:** a *Surrogates* section with two pages under it, *Emulators* (the existing page) and
  *Reduced-order models (ROMs)*: a ROM runs as an `external_python` model, also as a workflow
  step's model.
- **`ANALYSIS_OPTIONS['emulation']`** has `group: 'surrogate'` and `group_label: 'Surrogate'`,
  and its `label` is `'Emulator'` (it was `'Emulator (surrogate model)'`), so a front end can
  show the emulator under a Surrogate heading.
- No key, command, package or result key is renamed: `do_emulation`, `use_emulator`,
  `emulator_settings`, `emulator_from`, `emulator_dir`, the `emulation` step kind and
  `cuflynx-train-emulator` are unchanged, and no file needs upgrading.

### Solvers and backends

#### Fixed — casadi_python uses CVODE_myokit's output times when dt does not divide the run

- When `dt` did not divide `sim_time` (or `pre_time`), `casadi_python` stepped at exactly `dt`
  and reported one more point than `CVODE_myokit`, ending past `sim_time` (138 points ending at
  1.0001 s for `dt: 0.0073`, `sim_time: 1`). It now takes Myokit's grid: `int(sim_time/dt)`
  steps spanning exactly `sim_time`, after `pre_time` run in full in `int(pre_time/dt)` steps
  (at least one). Those steps are slightly longer than `dt`. The two backends now give the same
  times sample by sample.
- **casadi_python results change** where `dt` does not divide `sim_time` or `pre_time`: the
  samples move to Myokit's times, and a `pre_time` shorter than `dt` is now run. Where `dt`
  divides both, results are unchanged.
- The python, aadc_python and external_python helpers still step at exactly `dt` on such grids.

#### Fixed — casadi_integrator's jit falls back on Windows without MSVC

- The check for a C compiler before jit looked for `gcc` on every platform, but CasADi's
  `shell` plugin runs `cl.exe` and `link.exe` on Windows (and `clang` on macOS from CasADi 3.8).
  On Windows with gcc on PATH and no MSVC the check passed, CasADi then failed to compile, and an
  unset `jit` raised instead of falling back. The check now looks for the compiler and linker
  the plugin will run (`shell_executables`: `jit_options` `compiler`/`linker`, else CasADi's
  defaults), so an unset `jit` warns and runs without jit there.

#### Fixed — the batched C solvers build with MSVC on a model with no non-state variables

- The C that a `BE_batched_c` or `CVODES_batched_c` model compiles from had
  `VARIABLE_INFO[] = {};` when the model has no constants, computed constants or algebraic
  variables. An empty initialiser is not standard C, and MSVC 14.44 stopped on it with an internal
  compiler error, so these models did not build in CUFLynx's Windows app.
  `c_code_with_one_variables_array` now writes one placeholder entry there; `VARIABLE_COUNT`
  stays 0, so the entry is never read. GCC and Clang builds are unchanged in behaviour.

#### Changed — with `couple_to_1d`, a summing port is refused only where 1D and 0D modules meet (#649)

The C++ generator refused, when coupling to a 1D model, any module next to an `FV1D_vessel` that had
a `"sum"`, `"Multiply"` or list-form multi_port on any of its ports. It now refuses only the port
facing the 1D vessel (the one the 0D-1D coupling sets), and only when that port also has 0D
neighbours: the coupler sets that port's variables, so it would overwrite their sum. The error names
the module, the port's variables, the 1D vessel and the 0D modules.

- A sum whose only neighbour on its port is the 1D vessel generates. The CellML generator skips the
  connection to an FV1D vessel, so the sum has no terms and its variable stays the boundary
  condition the coupler sets.
- Sums on the module's other ports generate; they are ordinary CellML.
- The generated models are unchanged. This lets the module library's FV1D_vessel versions, whose
  vessel `v` ends sum, couple to 1D.

- `cuflynx-upgrade junctions <module_array> --module-library-dir <library>/modules` converts a
  model: each junction version is retyped to the version the library's `renames.json` names in an
  entry marked `"by": "cuflynx-upgrade junctions"` (same equations); an `inlet_flow constant_2`
  becomes two `constant` sources; a `flow_merge`/`flow_split` is removed and its neighbours joined.
  It renames what changed in `<prefix>_parameters.json`, `<prefix>_obs_data*.json` and
  `<prefix>_params_for_id*.json`: `v_in_sum`/`v_out_sum` to `v_in`/`v_out`, and a numbered port
  flow (`J/v_out_1`) to the inflow of the neighbour on that port (`s1/v`). Values the new version
  has no variable for are dropped and listed. Run it after `cuflynx-upgrade module-names`.
- The refusal of a node with several ends on both sides no longer suggests a `2in2out_junction`;
  it suggests a lumped `vv` vessel between them.
- The generator still connects the built-in junction modules (the `Min_`/`Nout_` walk in
  `CVSCellMLGenerator`) while `resources/` uses them; it goes with the built-in modules.

#### Fixed — the 0D-1D coupled run with CVODE, and a coupler that hung when a solver died

- With the 0D model on CVODE, the 1D solver weights its boundary fluxes by each 0D step attempt
  within a coupling step. An attempt CVODE rejected (error test or nonlinear solve) was counted at
  its full size and its retry not at all, so the weights could sum to more than 1 and the 1D
  solver stopped (`Sum of integration weights > 1`, on `cvs_model_with_arm_hybrid` at the first
  coupling step). The generated `cvodeRhs` now reports every attempt, retries included, and
  the 1D solver replaces a rejected attempt's contribution with its retry's
  (`solver1d/auxCouplingFunctions.CvodeSubstepWeights`). The first step of a run, which was not
  reported, is too. The weight check allows the time tolerance the 0D model rounds step ends to.
- The coupler waited for ever on its pipes when one solver stopped. It now stops the other one
  and exits with status 1 when a solver exits non-zero, or when the other has not finished
  `exit_grace_s` (coupler_config, default 60 s) after the first. The 1D solver exits non-zero on
  its errors (it exited 0 on several).
- `run_coupler1d0d.bash` runs the solvers with one BLAS/OpenMP thread (unless set): the 1D
  solver's arrays are small, and threaded BLAS used six cores for no gain.
- Notebook fixes this needed: `generation_and_calibration.ipynb` read `aortic_root/u` from a model
  without it and ran the C++ 0D model through the coupler script (which needs a hybrid model's
  `coupler_config.json`), and passed `MaximumStep` to the C++ generator; `generation_and_calibration_test.ipynb`
  had a hard-coded checkout path, the old `from_dict` / `CVS0DParamID(...)` calls and an unregistered
  custom feature. Outputs go to `$CUFLYNX_USER_DIR`, or the checkout when it is unset.

#### Changed — OpenCOR's solver is libOpenCOR (`CVODE_libopencor`), and a solver comparison benchmark

- **`solver: CVODE_libopencor`** runs CellML models with [libOpenCOR](https://opencor.ws/libopencor/),
  OpenCOR's simulation engine as a Python library: `pip install "libcuflynx[libopencor]"`
  (wheels for Python 3.12 or later; `[dev]` and `[all]` include it there). `solver_info` takes
  `MaximumStep`, `MaximumNumberOfSteps`, `rtol` and `atol` (`SOLVER_INFO_FIELDS`). It supports
  everything `CVODE_opencor` did: `pre_time`, multi-sub-experiment protocols with constant
  `params_to_change`, `offline_pre_time`, states and `*_init` constants set by calibration,
  results for states, algebraic variables and constants. It has no time-varying inputs
  (`protocol_traces` / `protocol_shapes` raise `NotImplementedError`) and no forward
  sensitivities, so calibrations with it use finite-difference gradients.
- `solver: CVODE_opencor` is an alias for `CVODE_libopencor` (OpenCOR's bundled Python shell is
  not needed). Naming it runs libOpenCOR and emits a `FutureWarning`; without libOpenCOR
  installed, the `CVODE_libopencor` install error applies. The `opencor_helper` module, the
  `need_opencor` test marker and the disabled `test-with-opencor` CI job are gone;
  `need_libopencor` tests skip without libopencor and run in the `test-libopencor` job.
  `user_run_files/python_path.sh` names `venv/bin/python` (it is read by `run_pytest.sh` only).
- A `cellml` model with no solver named runs on `CVODE_myokit`, the schema's default, in the
  solver factory too.
- `benchmarks/solver_comparison.py` runs the same models (built-in, or `--model-file`) through
  Myokit, libOpenCOR and CasADi cvodes (JIT off and on), whichever are installed, at equal
  tolerances, maximum step and output grid, and writes setup, first-run and median run times,
  CVODE step counts where exposed and the error against a reference backend, as JSON and
  Markdown.

#### Changed — casadi_python on cvodes: one solve per run, protocol traces, CasADi AD, JIT

- `cvodes` / `idas` runs are one CVODES solve over the output grid instead of a restart at every
  output step: 0.133 s -> 0.007 s on Lotka-Volterra (5000 steps), 0.33 s -> 0.054 s on
  3compartment (2000 steps). The model is given the true time, so a model whose rates read the
  variable of integration now runs correctly on them; the fixed-step methods warn that they hold
  it at the run's start.
- casadi_python on `cvodes` / `idas` drives a constant from a `protocol_traces` trace (and so
  from `protocol_shapes`) as CVODE_myokit does: linear between points, sorted as Myokit sorts
  them, end values held, the first value held through pre_time. CVODES restarts only where a
  trace steps. It used to refuse a trace.
- CasADi AD on `cvodes` / `idas` uses CVODES forward sensitivities, which match finite
  differences on the stiff 3compartment model, warm-up included, and Myokit FSA on a
  trace-driven model; the adjoint fails there with `CV_TOO_MUCH_WORK`. Every casadi_integrator
  method is now in `ad_suitable_methods`, and the warning about a nonzero pre_time with an
  adjoint integrator is gone.
- casadi_integrator `cvodes` / `idas` use the `csparse` (sparse LU) linear solver instead of CasADi's
  default sparse QR, which mis-solves the ill-conditioned Newton matrix of large stiff models
  (physiological: 5x the steps and an error of 1.8 against CVODE_myokit, now 9e-4). Override with
  `solver_info.options: {linear_solver: ...}`.
- A solver given no `method` gets its default from `SOLVER_SCHEMA['default_method_by_solver']`
  (`aadc_semi_implicit` -> `implicit_newton`, `casadi_integrator` -> `cvodes`) instead of RK45 and an exit.
- `solver_info.jit` (default `true`, with optional `compiler` and `jit_options`) compiles the
  casadi_integrator's right-hand side and derivatives to C, once per process per model,
  timeline and options, for forward runs and, on CasADi >= 3.8, for the AD gradient too
  (about 2.4x faster per gradient on a 2 s physiological run, after a one-off compile of the
  sensitivity functions; CasADi 3.7 does not differentiate through a jit-compiled CVODES
  integrator, so there the AD graph stays interpreted). With `jit` unset
  and no C compiler or a non-writable working directory, it runs without jit and warns; an
  explicit `jit: true` is then an error. `jit: false` turns it off.
  A jit build never changes the working directory: objects and library go to a private temp
  directory. CasADi 3.7 writes the generated C source to the cwd and 3.8 to that private
  directory; this process's files are deleted after each build in both places.
- `default_method_by_solver['casadi_integrator']` is `cvodes` (was `bdf`), the method CA uses
  when none is named.
- With no `model_type`, a named solver sets it: `solver: casadi_integrator` alone is a
  casadi_python run. The default stays `cellml` on `CVODE_myokit`, with `do_ad: false`.
- For front-ends: constants `DEFAULT_MODEL_TYPE`, `DEFAULT_DO_AD`, `SOLVER_SCHEMA
  ['default_model_type']` and `['default_do_ad']`, `default_gradient_source(model_type,
  solver)`, and a `default` flag on each `gradient_sources()` entry (the analytic source: Myokit
  FSA for cellml + CVODE_myokit, CasADi AD for casadi_python).
- SN_simple and other models that initialise a state from `*_init` computed constants now run
  on `python` and `casadi_python`: libCellML sets those states in `compute_computed_constants`,
  which the generated module now takes as an optional `states` argument (models without such
  states keep `compute_computed_constants(variables)`). The solver helpers read the states from
  it, `set_param_vals` refreshes them, and on casadi_python they stay symbolic in the constants
  they come from, so the AD gradient through an `*_init`-driving parameter matches finite
  differences. Trajectories agree with `CVODE_myokit` within 3e-7 (relative to the range).

#### Added — the Teusink benchmark calibrates on the batched C solvers

`benchmarks/benchmark_specs.py`: `teusink` adds `multi_start (FD, CVODES_batched_c)` and
`multi_start (FD, BE_batched_c)`, so the weekly CI benchmarks and the parallel-scaling study
(`run_benchmarks.py --scaling`) run the batched solvers across MPI ranks, one thread per rank.

#### Changed — no rtol warning for FSA gradients on Myokit 1.40 and later

Myokit 1.40 (myokit#1203) puts the CVODES sensitivities in the local error test, so a tight
`rtol` (below 1e-9) now improves `do_ad` FSA gradients instead of degrading them (#387), and
CA warns about it only on older Myokit (`myokit>=1.39.1` still allows an installed 1.39.x).
FSA solves can be slower on 1.40, because the steps now have to resolve the sensitivities too:
myokit#1203 measured about 40% slower on one 27-state CA cardiovascular model at CA's default
FSA tolerance (1e-8; a single measurement), and with sensitivities on, rtol=atol=1e-14 did
not finish in practice.

#### Added — `BE_batched_c`: generated C, one block of states at a time, on several threads

A CellML solver for models made of many weakly connected parts, such as a module array of cells
(#573). `get_simulation_helper(..., solver='BE_batched_c')` takes the same CellML file and protocols
as `CVODE_myokit`.

- **When to choose it.** `CVODE_myokit` stays the general-purpose default. `BE_batched_c` and
  `CVODES_batched_c` are good when you have many perturbations through time, because CVODE would keep
  stopping and restarting its adaptive time steps. They are opt-in: they run only when named in the config.
  The solver section of `tutorial/docs/parameter-identification.md` says so.
- **Blocks.** `generators/kernel_ir.py` reads libCellML's analysis into a language-neutral form and
  splits the states into blocks that do not depend on one another. Blocks with the same equations
  share one kernel, so 64 identical cells compile one kernel.
- **Exact Jacobians.** Each kernel's Jacobian is made by forward-mode differentiation of the
  equations. Only its structurally non-zero entries are written.
- **C.** `generators/cpp/batched.py` writes the kernels as C next to libCellML's own C (as
  `model_type: cpp` writes it, which gives initial values and outputs), renders the runtime from
  `templates/batched_*.j2` and builds it with CMake. A built model is cached under a digest of its
  CellML files, so later helpers load it in milliseconds.
- **Integrators.** Each block gets its own adaptive, L-stable one-step method, chosen by
  `solver_info` `method`:
  - `backward_euler`, the default;
  - `trbdf2`, second order, which is far more accurate at the same tolerance and usually faster.

  Both use modified Newton, with the Jacobian and LU factors kept across steps. The step size changes only
  when the error control allows more than 20% growth (or asks for any shrink), so the factors serve several
  steps: 1.10-1.14x faster on AdaptOrDeity's colonies at the same error.
- **Inputs that change at every call.** `bk_set_stop_at_outputs` (`BatchedSimulation.set_stop_at_outputs`, off
  by default) ends steps on each run's last output time; a block whose inputs changed there restarts softly,
  keeping its step size, Jacobian and LU factors (never from an interpolated state). With an input changed every
  0.1 s, as a game's macro step does, that is 4.3-4.6x faster; with inputs that rarely change, 0.93-1.02x, hence
  off. `CVODES_batched_c` accepts the call and ignores it.
- **Threads and restarts.** OpenMP runs over the blocks, and results are the same for any number
  of threads. A block whose inputs did not change between sub-experiments keeps its steps.
- **Protocol traces.** A `params_to_change` entry naming a trace drives that constant along it, as on
  `CVODE_myokit`: piecewise linear on the model's clock, held at its ends. Steps end on the trace's
  breakpoints, and the kernels compute their computed constants, so everything that depends on the
  traced constant follows it. SN_simple's protocol agrees with `CVODE_myokit` within 5e-4 of each
  variable's range, 20x faster.
- **Instances and outputs.** `bk_instance_*` steps copies of the model from the caller's own threads
  (AdaptOrDeity's cells); `outputs` computes a few algebraic variables alone after each step.
- **Limits.**
  - It is meant for moderate tolerances (default `rtol` 1e-4).
  - Its LU is dense, so a single block of hundreds of states is slow.
  - It does not take models with algebraic loops or external variables.
  - Excitable models want a `MaximumStep` or a tighter `rtol`: at `rtol` 1e-6 and no step cap, an action
    potential in SN_simple lands 0.25 ms late (1.3 mV on its upstroke); with `MaximumStep` 1e-3, 0.09 mV.
  - It has no sensitivities.
- **user_inputs.** `solver: BE_batched_c` takes `method` `backward_euler` (the default) or `trbdf2`; each CellML
  solver's methods are checked against its own list, not `CVODE_myokit`'s.
- **First step after a restart.** Hairer, Norsett and Wanner's starting step, from weighted RMS norms over the
  block's states and a second-derivative estimate, at least 64 ulps of t, so a state restarting at zero (weight
  1/atol) no longer forces a step too small for t + h to differ from t (late restarts failed as "step too small").

#### Added — `CVODES_batched_c`: one CVODES per block, on the same generated C

`get_simulation_helper(..., solver='CVODES_batched_c')` builds `BE_batched_c`'s kernels, blocks, traces and
outputs with a different runtime (`templates/batched_cvodes_runtime.c.j2`, which extends `batched_runtime.c.j2`).
Each block gets its own CVODES: BDF with Newton, a dense LU and the exact Jacobian (CVODES's difference
quotients with `jacobian: finite_difference`).

- **Threads.** Blocks share nothing, so OpenMP runs over them with results that are the same for any number
  of threads.
- **Restarts.** A block is reinitialised (`CVodeReInit`) only when its inputs, its states, a trace or its time
  origin change. A trace's breakpoints are CVODES stop times.
- **Swapping solvers.** The library exports every `bk_*` function of `BE_batched_c`, plus
  `bk_block_cvodes_flag`, so a program that steps `bk_instance_*` copies can swap one library for the other.
  The one difference is `bk_instance_copy`: a copy starts CVODES afresh from the copied states, so it
  follows its original to the tolerance rather than bit for bit.
- **Settings.** The defaults are `CVODE_myokit`'s tolerances (`rtol` 1e-6, `atol` 1e-8).
  `MaximumNumberOfSteps` counts the steps of one block in one run, as on `BE_batched_c`.
- **Needs SUNDIALS 6 or later.** It is found from `SUNDIALS_DIR` or CMake's search path. Without SUNDIALS the
  build fails with a message that says so, and its tests skip.
- Both batched libraries also get `bk_solver_name`, and `bk_instances_advance`, which advances many
  instances on OpenMP threads.

#### Fixed — the batched C libraries build with MSVC (#615)

`build_library` (`coupling/model0d_lib.py`) builds with `cmake --build <dir> --config Release`.
Multi-config generators (Visual Studio, Xcode) ignore `CMAKE_BUILD_TYPE` and built Debug, whose
`/RTC1` MSVC refuses next to the `-O1` (read as `/O1`) given to `model0d_core.c` (D8016).
Single-config generators (Make, Ninja) ignore `--config`. The printed build hints add
`--config Release` too.

#### Fixed — the generated `BE_batched_c` / `CVODES_batched_c` C compiles with MSVC (#627)

MSVC's OpenMP 2.0 rejects a declaration in a `#pragma omp parallel for` loop's initialisation
(C3015), so the batched runtime declares each loop index as an `int` before the loop. MSVC's
`stdlib.h` defines `min` and `max` as macros (C2059), so the generated model C names libCellML's
min/max helpers `cellml_min` and `cellml_max` (`model_type: cpp` too). Results are unchanged.

#### Fixed — libCellML 0.7's C for models with a state set by a computed constant, or with no algebraic variables

The one-`variables`-array rewrite of libCellML 0.7's C now keeps `voi`, `states` and `rates` in
`computeComputedConstants`. libCellML sets the states initialised by a computed constant there, so
`SN_simple` did not compile. The rewrite also no longer leaves a stray `{` in `VARIABLE_INFO` when
a kind of variable is empty.

#### Fixed — `CVODE_myokit` on modules in other time units (#604)

- A module whose time variable is in other units than the model's (e.g. `t` in ms in CA's
  seconds-based model) has its derivatives taken w.r.t. its own time, as CellML defines them.
  Myokit converted the module's `t` but not `dx/dt`, so such a module ran 1000x too slowly
  under `CVODE_myokit` (libCellML's analyser, behind the python and C++ models, already
  applies the factor). Results of
  models with such modules change: `module_config_user/tutorial_modules.cellml`'s
  `i_piezo_Na_tutorial` and `smc_hernandez_with_piezo` are the shipped ones.

#### Changed — `time` means the same on every backend (#557)

- `get_results(['time'])` and `get_time()` are the cumulative time after the experiment's
  warm-up, the axis of the executor's `t_by_exp`, in every sub-experiment. **With
  `pre_time > 0` this changes what the `python`, `casadi_python`, `aadc_python`,
  `external_python` and OpenCOR backends return**: they gave the raw solver clock
  (warm-up included); OpenCOR's `get_time` restarted at 0 in each sub-experiment; Myokit was
  `pre_time` too large after the first sub-experiment. A time-based operation (e.g.
  `first_peak_time`) on those backends now reads the same times Myokit gives.

#### Fixed — traced inputs on Myokit (#556, #559)

- A trace or shape of an experiment's first sub-experiment starts at that sub-experiment, not
  at the start of the warm-up, and holds its first value through the warm-up.
- Several inputs can follow traces in one sub-experiment: each is bound to its own Myokit label
  (`pace`, `pace_1`, ...; a variable that already has a binding keeps it).
- The offline warm-up (`offline_pre_time`) holds each traced input at its first value of
  experiment 0, instead of 0.

#### Changed! — `model_type: cpp` is generated from libCellML's C output and Jinja2 templates

The C++ generator is rewritten (`libcuflynx/generators/cpp/`). The model equations are
libCellML's C code (`model0d_core.c/.h`), with its non-state variables in one `variables` array
and named indices; the `Model0d` class, the solvers, `main0d` and a `CMakeLists.txt` are rendered
from templates. Build with CMake (add `-DSUNDIALS_DIR=<prefix>` if SUNDIALS isn't found; versions
5-7 work). Solvers are CVODE and the fixed-step RK4/Heun/midpoint/explEul; **PETSC is no longer
supported** and is refused when `user_inputs.yaml` is validated. Generated models no longer get
the `solver1d/Make_files` copied next to them (they built the old C++), and the coupler builds
with CMake. FV_1d coupled output is identical to before.

A model coupled to 1D can have a volume sum over its 1D vessels: the 1D solver sends their volume,
which is a term of the volume sum, and it needs no value in the parameters file (the old generator
stopped with `KeyError: 'bc_inlet0_or_outlet1'`). A value the 1D solver sends never needs one.

#### Added — `api` blocks: couplings to other models described in module configs

A module config entry can carry an `api` block. `role: consumer` describes calls the generated
C++ makes (the FV 1D named-pipe protocol is now described this way in
`coupling_modules_config.json`); `role: provider` generates a C++ class another program calls,
e.g. a drop-in `lifex::Circulation`. A provider is its own module-array row
(`module_format: external_api`) coupled to CellML modules through ports; values it sets become
libCellML external variables. `external_modules_dir` also accepts a list of directories.

#### Added — the FV 1D solver as a `process` module; `coupler_config.json` is generated

A new `api` role, `process`, describes a program run alongside the generated model: what to
launch (`program`), who launches it (`coordinator: coupler`) and the pipes it talks over
(`channels`, `message_length`). `FV1D_solver` in `coupling_modules_config.json` is the FV 1D
solver. The `FV1D_vessel` and `FV1D_volume_sum` entries name it (`"process": "FV1D_solver"`)
instead of each repeating the pipe names. From it, C++ generation of a model coupled to 1D now
writes `coupler_config.json`, which until now had to be written by hand:
- `T0` is the global parameter `T`;
- `nCC` is the number of whole periods covering `pre_time + sim_time`;
- the pipe folder is the user input `coupler_pipe_dir` (default `cuflynx_pipes/<model>/` in the
  system temp folder, which `TMPDIR` moves);
- `python_path` is the generating Python, and the 1D solver is the installed one.

`convert_0d_to_1d` adds an `FV1D_solver` row to the hybrid module array, and reads
`<model>_module_array.csv` when there is no `<model>_0d_module_array.csv`. The coupler creates
the pipe folder, and its default pipe folder and Python are no longer paths on one machine.
`main0d`'s coupled defaults (`T0`, `nCC`) match the configuration. New example model
`aortic_bif_0d` (all 0D); a test runs it against the same model with its vessels in 1D.

#### Added — coupling generated C++ to external Python models (e.g. FEniCS)

A module config entry with `"module_format": "external_api"` and
`"api": {"role": "provider", "transport": "python", "python": {"file": ..., "class": ...}}` is an
external Python model: a row of the module array, connected to CellML modules through its ports.
- **Generation.** Generating the model as C++ also writes a C interface (`model0d_capi.cpp`,
  built as the shared library `model0d_capi`) and `external_models.json`.
- **Running.** `cuflynx-couple <model folder>` (or `libcuflynx.coupling.run_coupled`) builds the
  library, then steps the C++ model and the class together.
- **Directions.** No function list is needed: each port variable connected to a boundary
  condition of the 0D model is set by the class, and each connected to a computed variable is
  read by it. A port connected to several modules exchanges arrays.
- **Coupling scheme.** Explicit staggered coupling (first order), or `subiterations` for a
  trapezoidal fixed point (second order).
- **Also:** MPI (the 0D model runs on every rank), output on the model's `dt`, and timings.

New tutorial section "Coupling to External Models": an overview, coupling your own Python
model, FEniCS tissue O2 with capillaries, FEniCS NE around a sympathetic varicosity, 1D
finite-volume coupling, and troubleshooting. The FEniCS modules and system models live in
circulatory-autogen-modules.

#### Fixed — C++ generation

- `Model0d::solveOneStep` returns a status (and `lastError()`) instead of calling `exit(1)`, and
  `main0d` now exits non-zero when the solver fails (it returned 0).
- CVODE restarts from the last good state after an error-test or convergence failure, so
  models with time switches (a stimulus pulse train) run.
- State initial values given by computed variables (e.g. a gate starting at its steady state)
  are evaluated with Myokit; libCellML 0.6 accepts only constants there, so these models
  could not be generated as C++ before.
- CellML generation connects variables of equivalent units under different names (e.g.
  `mol_per_m3` and `millimolar`) directly. It used to create an unconnected "converter".
- `GE_capillary` listed `d_1` ... `s_2` twice in its config, and `capillary_GE` and
  `pulmonary_GE_5_lobe_type` used `saturation_cap` without declaring it.

#### Added — readable generated C/C++

Generated C code names every state and variable index: `rates[S_heart_module_q_lv] =
(variables[V_parameters_r_pvn] ...)` instead of `rates[3] = (variables[12] ...)`.
`model0d_core.h` declares the `StateIndex`/`VariableIndex` enums, with each name's component,
variable, units and type, and the wrapper, pipe hooks and api classes use the same names. The
names are the generated Python's attribute names (shared `generators/naming.py`). Results are
unchanged.

#### Fixed — cpp generation and 1D coupling

- `model_type: cpp` with CVODE always failed solver-settings validation.
- Models with more than one delay variable did not compile; delays now use a time-stamped
  history that works with variable CVODE steps.
- 1D volume sum: the 1D solver opened its volume pipe in an order that deadlocked with the
  coupler, and sent the volume in cm³ instead of m³.
- 1D input generation wrote an unknown artery/vein type for vessels not named `A_*`/`V_*`;
  an `art_ven_type_<vessel>` parameter now sets it.

### Model generation and the module library

#### Changed — `cuflynx-generate` exits 1 when generation fails

- `cuflynx-generate` exits with status 1 when generation, or the trial run that validates the
  generated model, fails; it exited 0 either way. `run_param_id.sh` (and the other launchers
  that generate first) now stop before calibrating a model that was not written. A missing
  `model_1d_config_path` for a coupled C++ model is a failure (it exited 0), and regenerating a
  CellML 2.0 model with fitted parameters reports success.

#### Changed — the built-in hearts compute their chamber phases from the beat phase

- The eight built-in heart components (`generators/resources/heart_modules.cellml`: `heart_simple`,
  `heart_Ca_input`, `heart_simple_LVprop`, `heart_devel`, `heart_new_valve`, `heart_simple_wCont`,
  `heart_simple_wCont_ASD`, `heart_nonstiff`) no longer integrate the phase states `chi_a` and `chi_v`.
  Each phase is the closed form of the law they integrated: with `phi = (s - t_start_norm) -
  floor(s - t_start_norm)`, `chi_floor` is 0 before the first onset, then `0.25 phi T/T_c` in
  contraction, `0.25 + 0.25 (phi T - T_c)/T_r` in relaxation and `0.5 + 0.5 (phi T - T_c - T_r)/(T - T_c - T_r)`
  in rest; `chi = floor(s - t_start_norm) + chi_floor` (0 before the first onset) stays an output and
  equals the old state from the initial state every model had. Trajectories agree to 7e-8 (relative, worst
  state, 3compartment at CVODE 1e-12). `eps_1` and `eps_2` are gone. The derivation is
  circulatory-autogen-modules' `docs/heart/cardiac_clock_phase.md`, where the module library's hearts
  made the same change.
- Why: the integrated law switched on `floor(chi_a)` of a state that waits at exactly 0 until the atrial
  onset; a Newton iterate a hair below 0 read the rest piece, the finite-difference Jacobian spanned the
  jump, and in about one run in ten the atrium started 35-76 ms early or late (at any tolerance; seen in
  libOpenCOR, Myokit and a C replica). `tests/test_heart_clock_phase.py` checks the closed form against
  the integrated law, both forms of 3compartment against each other, and that no rate jumps when a clock
  state changes by round-off at the onset.
- A model that set its own initial `chi_a`, `chi_v` (a stored warm-up state) starts from the phase of its
  `s` instead: the output `chi` follows `floor(s - t_start_norm)`.

#### Fixed — the mixed venous O2 and CO2 contents weight each region by its own flow

- The venous blood of several `tissue_GE_simple` regions is now mixed by a `venous_gas_mixing`
  module. Each region gives its outflow and the gas it carries (`v_out`, `j_O2 = v C_O2_p`,
  `j_CO2 = v C_CO2_p`) on a `gas_flux_port`; the module sums them through a multi_port "sum"
  port and gives `C_O2_mix`, `C_CO2_mix` and `v_mix` to the venous `gas_transport_simple`.
  Each mixed content is `C_mix = J v / (v^2 + eps^2)`, eps = 1e-12 m3/s: `J / v` to within
  `(eps / v)^2` at any real flow, 0 at zero flow (t = 0) instead of 0/0, the right sign when
  the total flow reverses, and smooth, so the solver sees no switch. The generated
  `terminal_venous_connection` averaged the contents itself, pairing contents with terminal
  flows by their order in the module array, so whenever the terminals and the gas-exchange
  modules were listed in different orders each content was weighted by another region's flow.
- **Breaking:** a `tissue_GE_simple` connected straight to a `gas_transport_simple` is now a
  ValueError, and so is a `venous_gas_mixing` connected to a module through no port (e.g. a
  `tissue_GE_simple` version without the `gas_flux_port`), which would leave that region out of
  the mix. Migrate a module array by adding a `venous_gas_mixing` record whose
  `inp_instances` are the gas-exchange modules and whose `out_instances` is the venous gas
  transport, and pointing those at it (as `resources/control_parasymp_module_array.csv` does).
  The built-in `tissue_GE_simple/nn` has the `gas_flux_port`, and `venous_gas_mixing/nn` is
  built in; in the module library they are `tissue_GE_simple/Ursino2001_v02` and
  `venous_gas_mixing/ArgusUNPUBLISHED_v01`.

#### Added — generation stops on an old libCellML and names an edge that joins two computed variables

- Generation raises an error on libCellML below 0.7.2, whose unit scaling rewrites variables:
  `milliV_per_kiloV` compared equal to `dimensionless`, so `dim` variables took its 1e-6 scale.
- When the analyser finds an over-constrained variable, generation raises a `ValueError` naming
  the two computed variables a port mapping joined. Modules sharing a port type are joined on it
  by any edge between them; pass a single signal through a variable on a node both connect to.

#### Changed — at a node of three or more vessel ends, the end alone on its side must be compliant

Decided by Finbar Argus on 2026-10-30 (#616, option D of the node-sums design).

- Where three or more `vessel_port` ends meet, the end alone on its side of the node (a split's
  parent outlet, a merge's child inlet) must be compliant: a vessel end with subtype letter `v`,
  or, for a module that is not a vessel, a port whose `multi_port` has a `"sum"` entry (a
  whole-port `"sum"` or a list containing `"sum"`), such as a heart chamber's `[v_in, u]` port
  with `["sum", "True"]`. A `"Multiply"` or plain `"True"` port on a module that is not a vessel
  does not own a node: "compliant" means the end that takes the sum and shares the pressure, and
  those ports broadcast a value and sum nothing (decided by Finbar Argus on 2026-10-30). A
  Multiply vessel_port feeding several neighbours is therefore refused; feeding one is
  unchanged. A node that breaks this, or that has several ends
  on both sides, stops generation before any mapping with a `ValueError` that names the node's
  ends and the two fixes (swap subtypes so that end is `v`, or add a lumped `vv` vessel). These
  nodes were already refused, through one connection at a time ("output BC is p, the input BC of
  ... should be v", or an overused port), except where a `Min_`/`MinNout_` junction let a `p`
  outlet feed several daughters; that exemption is removed. Nodes with an `FV1D_vessel` end and
  two-ended nodes are unaffected. See *Connecting vessels at a node* in the design-model docs.
- Every model in `resources/` and every system model of the module library generates the same
  CellML as before (their non-vessel node owners are all summing heart-chamber ports), except
  `generic_junction_test2_{open,closed}_loop`, whose six such nodes are now refused; their tests
  are expected failures. `generic_junction_test_{open,closed}_loop` is the rule-following version
  of the same network: test2 differs from it only at those six nodes (parent `Nout_junction pv`
  -> `arterial pp`, one daughter `pv` -> `vv` as a `Min_`/`MinNout_junction`).

#### Changed — an unconnected multi_port "sum" is a boundary condition; a term counted twice is refused

Decided by Finbar Argus: the duplicate refusal and the boundary-condition rule on 2026-10-28;
keeping the error for an unconnected `"sum"` that is not a `boundary_condition` confirmed on
2026-10-29.

- A `"sum"` variable with no module connected through its port is an ordinary unconnected
  boundary condition: a constant whose value must be in the parameters file
  (`<module>/<variable>`), and generation fails with the missing-parameters report when it is not.
  It used to be 0 with a warning and needed no value; a model that relied on that needs the value
  (0, to keep the same model) added to its parameters file. No sum component is written for it.
  A `"sum"` variable that is not a `boundary_condition` with nothing connected is an error, since
  nothing would give it a value. The built-in `volume_sum`'s `q` is now a `boundary_condition`.
- A neighbour variable that reaches a `"sum"` (or a `"Multiply"` target) through two connections
  between the same two modules is a `ValueError` naming both modules and both variables: it would be
  counted twice. It used to be dropped silently. This happens when a module is listed twice in
  another's `out_instances` through a multi_port, or when either module has two ports of the
  matching `port_type` carrying the variable.

#### Changed — a `volume_port` "sum" is an ordinary multi_port sum

No `port_type` has a meaning of its own. A whole-port `"sum"` (any case) on any port, a `volume_port`
included, is the list form with `"sum"` for every port variable: each variable is the sum, over every
module connected through the port, of the neighbour's corresponding variable, computed in
`multiport_sum_<module>_<variable>`. A port with several variables sums each of them, and on a
general port a neighbour counts whichever side of the connection it is drawn on, as in PhLynx.

- The `sum_blood_volume` component is gone. A blood-volume total such as the 3compartment
  `volume_sum` is now read as `multiport_sum_volume_sum_q/q` (it was
  `sum_blood_volume/q_volume_sum_sum`); obs_data, plots and checks that name the old output need
  the new name. The values are the same for every model in `resources/` and the module library.
- `FV1D_volume_sum`'s exit `volume_port` maps `q_sum`, so it is an ordinary term of the volume sum it
  feeds.
- With `couple_to_1d`, a `"sum"`, `"Multiply"` or list-form port is refused only on the port facing a
  1D vessel, and only when 0D modules connect to that port too (see the #649 entry); sums elsewhere
  in the 0D model are allowed.

#### Changed — a variable may be summed through several ports

A variable marked `"sum"` on two or more of a module's ports is the sum over the neighbours of all
of those ports, in one `multiport_sum_<module>_<variable>` component.

#### Added — `"multiply"` in a list-form `multi_port`

A list-form port's entry may be `"multiply"` (any case), as PhLynx exports a port whose
variables have different types: that variable reaches its neighbour times its factor, like a
whole-port `"Multiply"`. `multiply_factor` may be a list aligned with the port's variables (a
number for each Multiply variable, null for the others). A variable pair cannot be Multiply on
both ends.

#### Changed — a supermodule names its submodule versions; its instances are its own module array

A supermodule version's config lists the module versions it is built from, `submodule_versions:
[{"module_type", "module_subtype"}]`. Its instances and their connections are a module array of their
own, `<module_type>_<module_subtype>_module_array.json` beside the config, whose records name no
`parameterisation`. Its default parameterisation is the template of a new instance's values. An inline
`submodules` list is refused; `cuflynx-upgrade module-config <file> --module-library-dir <library>`
converts it: the records to the module array, and each instance's values (from the parameterisation it
named, else its version's default, with the supermodule's default parameterisation's
`<instance>/<variable>` rows over them) into the default parameterisation, nested by instance.

#### Changed — the heart is connected like any other module

Nothing in generation depends on a module being a heart or on an instance's name:
- A module's inputs take its entrance ports of one `port_type` in the order its
  `inp_instances` lists them (instances with no port of that type skipped), as its outputs
  already took its exit ports in `out_instances` order. The rows' order no longer decides it:
  a junction with two entrance ports of a type took its inputs in the order of their rows.
  A model whose junction inputs were listed against their rows' order lists them in the order
  it was generated with (CA's `physiological`, `control_phys*`, `cerebral*`, `elic`,
  `FinalModel` arrays are reordered; their models are unchanged).
- No zero-flow vena cava is added for a heart with one vena cava. List a `zero_flow`
  instance (`module_type` `zero_flow`, `module_subtype` `nn`, a new built-in module with a
  `vessel_port` exit) first among the heart's vessel inputs, as `3compartment` now does.
  Otherwise its two vessel inputs take the `v_ivc` and `v_svc` ports, and `heart/v_pvn` is a
  boundary condition to fill, named in the missing-parameters report. The `zero_flow` component
  is in a model's `_modules.cellml` only when an instance uses it.
- A model may have more than one heart.
- A 1D vessel is coupled to the port of its 0D neighbour that joins them, found as above,
  in the cpp generator and in `convert_0d_to_1d` (which takes the module sources as
  `module_sources_inputs`); a heart's 1D outflow vessel no longer needs `aorta` in its name,
  nor its venous inputs `ivc`, `svc` or `pvn`.
- The CasADi solver diagnostics report, for each stiff mode, the inertance `I_<module>` of the
  module of its dominant state and the inertance that would make it steppable, in place of the
  `par` and `systemic_T` estimates.

#### Fixed — PhLynx's `instance_parameters` / `global_parameters` (#558)

- Parameters PhLynx (v0.3.0 on) hoists into `instance_parameters` and `global_parameters` resolve,
  in the solvers, in `model_qname_candidates`, the variable mapping, methods and the
  calibrated-value writer. One list, `parameter_names.HOISTED_PARAMETER_CONVENTIONS`, holds the
  conventions they all read.

#### Changed — multi-port coupling follows PhLynx (#575)

- **Multiply on either end.** A `"Multiply"` port scales its variable into the neighbour
  whichever end of the connection it is on; a downstream Multiply port was mapped like `"True"`
  and its `multiply_factor` ignored. Multiply on both ends of a connection is a `ValueError`.
- **One sum port per variable.** A variable summed through two different ports is a
  `ValueError`; terms used to be merged into one sum.
- **Boundary conditions.** Only a BC that a plain mapping connects to a non-blank partner, or
  that is a sum result or Multiply output, is removed. A BC that is only a sum term, the source
  of a Multiply, or mapped to a blank (`""`) slot keeps its own value (it used to lose it and
  leave the model underdetermined). BCs connected only to each other are a `ValueError`.
  The built-in `pulmonary_GE` computes `C_CO2_a` and `C_O2_a`, so they are now `variable`, not
  `boundary_condition`.
- **Units.** A coupling between different but compatible units is mapped directly, and the
  solver converts it in the direction the value flows; the generated `unit_converter_*`
  components are gone. Couplings between affine units (kelvin and celsius) are a `ValueError`.
- **Port sizes.** A plain port pair with different numbers of variables is a `ValueError`; it
  used to raise an `IndexError` or silently shift later mappings.

#### Changed — a module type several sources define comes from the most specific one

A `(vessel_type, BC_type)` defined in more than one module source used to keep the first entry
in the type registry, then stop generation with a print and `exit()`. That is why a module
library that copies built-in modules needed `use_builtin_modules: false`.

- **Precedence.** The type is now taken from the most specific source: `external_modules_dir`,
  then `module_library_dirs` in order, then `module_config_user`, then the built-in modules.
- **One rule for everything.** The type registries (so instances resolve next to the winning
  config), the module-config join and the CellML modules file all apply it, through
  `ModuleSources` (`excluded_entries`, `excluded_components`, `component_registry()`,
  `supermodule_registry()`).
- **What is left out.** The shadowed definitions' config entries and CellML components. A
  component that a type still in use needs is kept.
- **Competition is reported.** A `ModuleShadowWarning` lists every type defined more than once
  and the source that won.
- **Within one source, a duplicate is a `ValueError`** naming the files. So is a repeated type
  at the module-config join, which used to `exit()`.

#### Added — module versions and instances

A module library can lay a module version out as `<module_type>/versions/<version>/` with named
parameter sets in `instances/<instance>/<instance>_parameters.csv` (names without a vessel
suffix). A module-array record, or a supermodule's submodule, picks one with
`"instance": "<name>"`; without it, the config entry's `"default_instance"` is used if that file
exists. The instance directory is found next to the config file the record's type came from.
Rows become `{var}_{vessel}`, except the module's `global_constant`s, and are merged as default
parameters: the host parameters file wins, then a supermodule's instance, then its
`default_parameters`, then submodule/component instances. A supermodule entry can have instances
too, named like `default_parameters` (`{var}_{submodule}` or global); `default_parameters` still
works. An unknown instance is an error that lists the version's instances. Models without
instances generate byte-identical CellML.

A global constant is one value for the whole model, so when instances set one to different values
the first is used and a `ConflictingGlobalWarning` names each value, its units and the record that
set it. The warning is skipped when the host parameters file sets the global, and when a
supermodule's instance overrides the instances inside it. It also says when the units differ: two
modules then most likely mean different quantities by one name (in the module library, `T` is a
temperature in the ion channels and a period in the cardiac clock).

obs_data files accept a top-level `"obs_data_name"` (returned as `obs_data_name` by
`parse_obs_data_json`); a file in `instances/<name>/` whose `obs_data_name` is not `<name>` is
warned about. The JSON Schemas gain `instance` and `default_instance`, and a new
`obs_data.schema.json` describes the top level of an obs_data file.

#### Fixed — a BC_type's first two letters are a BC pair only for vessels

Non-vessel modules (cells, ion channels, controllers, heart parts, BC modules) can now have any
`BC_type` / `module_subtype`, with no `nn` prefix. Before, every connection whose two sides did
not start with `nn` had their first two letters checked as vessel BCs, so a version named
`lv_...`, `rv_...` or `Up...` stopped generation, and a non-vessel neighbour of an Nout junction
lost its connection. A module now counts as a vessel when its `BC_type` starts with `vv`, `vp`,
`pv` or `pp` and it has vessel ports (a `vessel_port`, or a `flow_port` and a `pressure_port` at
its entrance/exit); see `libcuflynx.utilities.vessel_bc`. Vessel BC pairs are checked as before,
and all the built-in example models generate byte-identical CellML.

#### Added — PhLynx module-config and module-array schemas; `"Sum"` and `"Multiply"` multi_ports

The module library is moving its configs to PhLynx's key names, and libcuflynx now reads both
schemas. In PhLynx's schema, `module_type` is the vessel_type, `module_subtype` is the BC_type,
`component_file` is the module_file and `component_type` is the CellML component name. Each
entry is detected on its own, by `module_subtype`, `component_file` or `component_type`, and is
converted to the libcuflynx names when the config is loaded
(`libcuflynx.utilities.config_schemas.normalise_module_config_entry`). An entry that mixes the
two schemas is an error. Module arrays can use PhLynx's export layout too
(`name, module_type, module_subtype, inp_instances, out_instances`). The layout is detected from
the header.

`multi_port` values are now case-insensitive. Before, only lowercase `"sum"` summed, and PhLynx's
`"Sum"` behaved like `"True"`. On a `volume_port`, `"Sum"` now gives the same `sum_blood_volume`
sum as `"sum"`. On any other port, `"sum"`/`"Sum"` needs exactly one variable, and that variable
is the sum of the connected modules' corresponding variables. This is PhLynx's semantics, and it
is implemented as the list form `["sum"]`. The module library's microvasculature_network
`v_out_sum` ports need it. The new `"Multiply"` value, with an optional numeric
`multiply_factor` (default 1), sets each downstream neighbour's variable to the factor times
this module's variable, as PhLynx does. All the models in `resources/` that generated before
still generate byte-identical CellML.

#### Added — per-variable `multi_port`, for flow merge and split nodes

A port's `multi_port` can now be a list with one entry per port variable. Use it when a port
connected to several modules must sum some variables and share others:

```json
{"port_type": "vessel_port", "variables": ["v_in", "u"], "multi_port": ["sum", "True"]}
```

A `"sum"` variable (an input) equals the sum, over every module connected through the port, of
the neighbour's corresponding port variable. A generated algebraic component,
`multiport_sum_<vessel>_<variable>`, computes it. The component scales a neighbour in different
but compatible units, and generation stops on incompatible units. With no neighbour, the variable
is 0 and a warning is printed. A `"True"` variable (normally an output) is mapped to the
corresponding variable of every neighbour. This works on entrance, exit and general ports.

The module library's algebraic `flow_merge` (many inflows, one outflow) and `flow_split` (one
inflow, many outflows) nodes need this: they sum the flows and share the node pressure. The string
forms (`"True"`, `"sum"`) are unchanged, and models without a list-form port generate
byte-identical CellML. The model checks reject a malformed list (wrong length, or an entry other
than `"sum"`/`"True"`). The C++ generator's 0D-1D coupling (`couple_to_1d`) does not support
list-form ports and raises `NotImplementedError`. Plain C++ generation works from the generated
CellML and is not affected. See *Designing a model* in the tutorial.

#### Added — `module_library_dirs` and `use_builtin_modules`

Models can now be generated from an external module library laid out one module per
directory, such as circulatory-autogen-modules (`modules/<name>/<name>_modules.cellml`,
`<name>_modules_config.json`, `<name>_units.cellml`). `module_library_dirs` takes one path
or a list, each searched recursively; only `*_modules_config.json` / `*_module_config.json`
files are read as configs there, so parameter or obs_data JSON can sit next to a module.
`use_builtin_modules: false` stops the built-in and `module_config_user` modules and units
from loading, so a library can be the only source of modules and can redefine a built-in
`(vessel_type, BC_type)` without the duplicate-entry exit. Both default to today's behaviour.

#### Fixed — units files in `external_modules_dir` are loaded

The docs said a `user_units.cellml` in `external_modules_dir` was picked up; it was not.
Every `*units.cellml` there (and in `module_library_dirs`) is now merged into the generated
units file. A unit defined identically in several files is written once; one defined
differently in two files raises a `ValueError` naming both files.

#### Fixed — generation fixes

- `model_type: python` (and the CasADi / AADC variants) now defines every helper libCellML's
  Python profile can emit: `eq_func`, `neq_func`, `or_func`, `xor_func`, `not_func`, `min` and
  the reciprocal trig functions `sec` ... `acoth`. A model using `<eq/>`, `<or/>`, `<min/>` etc.
  used to fail at run time with `NameError: name 'eq_func' is not defined` (#526).
- A `sum` multi-port (e.g. a `volume_sum` vessel) with no inputs connected is now 0, with a
  warning naming the vessel, and is still mapped to the vessel's port variable. Generation used
  to fail with `IndexError: list index out of range` (#525).
- The built-in constant boundary conditions (`inlet_pressure`, `outlet_pressure`, `inlet_flow`,
  `outlet_flow` with BC_type `nn_constant`) list their port's flow / pressure variable in
  `variables_and_units`, so they can be connected. Generation used to stop with "the port variable
  v is not a variable for vessel type: inlet_pressure" (#529).
- Generic junctions (`Min_junction`, `Nout_junction`, `MinNout_junction`) now include every
  neighbour with a `vessel_port` facing the junction node, taking its flow and pressure from that
  port, instead of skipping any neighbour whose BC_type starts with `nn`. A junction fed directly by
  boundary conditions such as `inlet_flow nn_constant` used to fail with "Min_junction junc has NO
  other vessels connected to its inlet node". Existing models generate byte-identical CellML (#524).
- Unit converter components are named after the connection they sit on,
  `unit_converter_[from module]_[from variable]_to_[to module]_[to variable]`, with one per
  variable pair. They were named `unit_converter_[from units]_to_[to units]`, so a module output
  shared (multi_port `"True"`) with two modules that both needed the same conversion gave two
  components with the same name, and libCellML / Myokit rejected the model ("Component name must
  be unique within model").
- A venous module fed by a terminal takes the terminal flow into `v_in` through the
  `terminal_venous_connection` when one of its *other* entrance ports has a list-form
  multi_port, e.g. a separate `blood_uptake_port` with `multi_port: "sum"`. Only a list-form
  multi_port on the module's `vessel_port` entrance (which sums the terminal flow itself) skips
  that mapping now; before, any list-form entrance port did, and `v_in` was left unconnected.

### obs_data, predictions and plots

#### Fixed — validating a held-out series of a variable constant in the model

- A prediction item's series on a variable that is constant in the model (recorded once) failed
  the validation with "fp and xp are not of the same length"; the value is now held over the
  sub-experiment, in `cuflynx-run-predictions`, after a calibration and in a simulate step.

#### Changed — importing libcuflynx no longer changes Matplotlib's settings

- libcuflynx's paper style (serif font, inward ticks, its font sizes and figure size) applies to
  libcuflynx's own figures only: its plot functions draw inside
  `libcuflynx.utilities.paperPlotSetup.paper_style()`. Importing `paramID`,
  `sensitivityAnalysis`, `identifiabilityAnalysis` or `plot_generated_model_outputs` set it in
  `matplotlib.rcParams` for the whole process, so a notebook's or another program's own figures
  changed look once libcuflynx was imported. They now keep the caller's settings. libcuflynx's
  figures look as before. A script that wants the style on its own figures can call
  `paperPlotSetup.Setup_Plot(3)` (as before, global) or draw inside `paper_style()`.
- Importing libcuflynx still picks the Agg backend when none was chosen and not in IPython
  (`mpl_backend.use_agg_unless_interactive`); that is the only `rcParams` entry it sets.

#### Fixed — a series data item's "error in stds" is mean(|obs - fit| / std): its values change

- `plot_outputs` computed a series item's "error in stds" (`std_error_vec.npy` and the
  error-in-stds bar plot) as mean(|obs - fit / std|), dividing only the fit by the std. It is
  now mean(|obs - fit| / std), as for a constant item. Every series item's value changes; constant
  and frequency items, the percent errors and the calibration cost are unchanged.

#### Fixed — plots show in notebooks after importing libcuflynx, and coupled C++ outputs stay in the generated models folder

- Importing `paramID`, `sensitivityAnalysis`, `identifiabilityAnalysis` or
  `plot_generated_model_outputs` switched matplotlib to Agg for the whole session, so a later
  `plt.show()` in a notebook warned "FigureCanvasAgg is non-interactive" and showed nothing. They,
  `plot_prediction_plots` and the PCA-Sobol report now call
  `libcuflynx.utilities.mpl_backend.use_agg_unless_interactive`, which selects Agg only when no
  backend was chosen and the code is not running in IPython/Jupyter. Scripts and MPI runs still
  render figures with Agg, with or without a display.
- A C++ model coupled to 1D (`couple_to_1d`) wrote its 0D results to
  `simulation_outputs_cpp/<model>/` two folders above the generated C++ model (the checkout root
  in the tutorial). Its default output folder is now `simulation_outputs_cpp/` in the generated
  C++ models directory, as for an uncoupled model; `cpp_output_dir` still overrides it. The
  tutorial notebook reads the hybrid run's 0D results from there.

#### Added — parameter derivations and obs_data `input_items`

Decided by Finbar Argus on 2026-10-31.

- obs_data has a third list, `input_items`: numbers (`data_item_name`, `value`, `unit`, with an
  optional `std`, `data_reference`, `comment`, `species`, `location` and `prob_dist_params`)
  that parameter derivations read. They are never scored, plotted or
  validated; `parse_obs_data_json` returns them under `"input_items"`, and their names share the
  uniqueness rule of data and prediction items. `ObsDataCreator.add_input_item` adds one.
- A `<name>_derivations.json` beside a parameters file (`schemas/derivations.schema.json`) says
  how parameters are calculated: inputs from parameters, `input_items` or constant `data_items`,
  outputs naming parameters, and a CellML derivation model (evaluated once through libCellML's
  generated Python, units checked and converted) or a Python function (`file.py:function`, called
  `f(inputs, units)`). Derivations chain in the order their inputs need; a loop or a parameter set
  twice is an error. `libcuflynx.derivations` has the API.
- A parameter leaf may name its derivation (`"derivation": "R_T0"`); its `value` is the cached
  result. `cuflynx-derive <derivations.json> --obs <obs_data.json>` checks every cached value
  (rtol 1e-9; exit 1 when one is stale) and `--write` updates them.
- A CellML derivation model must take every constant it has as an input (or list it in
  `fixed_constants`, below): one the derivation leaves out is an error naming it, not its placeholder initial value. Imported CellML files are among
  the files a derivation reads. An output that is not finite, or an equation that cannot be
  evaluated (a zero flow), is an error naming the derivation.
- `cuflynx-derive --write` exits 1 when a parameter names a derivation that does not set it, and
  an unreadable file or failing derivation is a message with exit 2, not a traceback.
- `load_obs_items` reads a data item's `source` as its `data_reference`, as
  `parse_obs_data_json` does (#618).

Decided by Finbar Argus on 2026-11-06:

- An input item takes `data_reference` only. One with `source` is refused (by the obs_data
  schema, `parse_input_items` and `ObsDataCreator.add_input_item`), with a message saying to use
  `data_reference`. Data and prediction items still read `source` as `data_reference`, with a
  warning (#618).
- A parameter's `origin` may be `derived` or `calibrated`, beside `measured`, `inherited` and
  `set_by_hand`. A leaf with `derivation` must have origin `derived` (a schema rule naming the
  fix), and `cuflynx-derive --write` sets it on each leaf it writes.
- A calibrated value drops its `derivation`: `write_calibrated_parameters` (and
  `write_calibrated_parameters_to`) and generation with fit parameters (`cuflynx-generate True`)
  give a calibrated leaf origin `calibrated` and remove its `derivation` and `reason`.
  `cuflynx-derive` prints a calibrated parameter's derived value but never checks or writes it.
  The derived value is not lost: the target's own parameters file keeps it (only the calibrated
  file is written), the derivations file still calculates it, and the step's generated
  parameters file (`generated.parameters_path` in its result) holds it as the value the step
  started from.
- The provenance diagram marks derived values `derived`, in a "Derived values" box, and a value
  calibrated before the run (origin `calibrated` in its parameters file) as calibrated, in a
  "Values calibrated before this run" box. `provenance_graph.schema.json` has `derived` in its
  origins and marks, so the provenance graph is `schema_version` 3; `read_provenance_graph` and
  `provenance_svg` refuse a version 2 graph, and `cuflynx-provenance <output_dir>` writes it again.
- A set step's value in the calibrated parameters file drops its `derivation` too, and has origin
  `set_by_hand` with the step's reason.
- `pack_workflow` copies the derivations file beside each parameters file it packs, with its CellML
  (and the CellML it imports) and Python files. So does a study's working dir, into
  `inputs/system/` beside the parameters file (#619). Docs:
  `tutorial/docs/parameter-derivations.md`.

Decided by Finbar Argus on 2026-11-13:

- A CellML derivation may list `fixed_constants` (`["R", "F"]`): constants of its model that keep
  the initial value the CellML file gives them, so they are not inputs. Every other constant must
  still be an input. A name that is not a constant of the model, or that is also an input, is an
  error, and `fixed_constants` on a `python` derivation is refused by the schema. Each
  `DerivationResult` records its fixed constants with their values and units
  (`fixed_constants`), `fixed_constant_values` reads them from a model, and `cuflynx-derive`
  prints them.

#### Fixed — plotting a data item whose operand is a model constant

- `plot_outputs()` raised `ValueError: x and y must have same first dimension` after a
  calibration when an obs_data item's operand was a model constant (e.g. `mean` of
  `heart/clock/T_eff`). The solver does not log constants, so the operand comes back as one value;
  the reconstruction page now draws it as a flat line over the subexperiment. The MCMC
  prediction plots pad a constant prediction to its segment's length the same way.

#### Added — trace inputs and time courses in `prediction_plots`

- An input reference (`x`, `series`) takes an optional `reduce` that makes a trace one number:
  `"final"`, `"mean"`, `"max"`, `"min"` or `{"at": <seconds from the start of the
  sub-experiment>}`. A trace without `reduce` is no longer refused when the obs_data is read:
  that experiment's point is left out with a `PredictionPlotWarning`.
- Two kinds drawn from a simulation: `input_and_output` (per experiment, a `params_to_change`
  input and a model output over time on two y-axes, with sub-experiment boundaries and any
  series data for the output) and `output_vs_input` (the output against the input at the same
  times, one line per experiment). Both take `{"name", "kind", "input": {"params_to_change"},
  "output", "experiments"?}`; the schema enforces each kind's keys.

#### Added — predictions without a calibration (#569)

- `libcuflynx.protocol_runners.run_prediction_items(model, obs, dt, solver_info, ...)` runs an
  obs_data's protocol and returns its prediction items as traces, scalar features, per-segment
  results and validation; `predict_on` does the same on an executor you have.
- `cuflynx-run-predictions MODEL OBS_DATA --dt ...` writes `traces.npz`, `features.csv`,
  `validation_results.json` and the `prediction_plots` figures.
- `ProtocolRunner.run_protocols` takes `result_variables` and `return_segments`; `model_path` is
  optional. **Its join of sub-experiments pads a scalar result to its own segment**
  (`int(sim_time/dt)+1` samples, as the solvers step); it used to pad sub-experiment 0 to the
  whole experiment and use `round`, so the result could be longer than `t`.
- `save_prediction_data` is built on `predict_on`; its files are unchanged.

#### Added — `prediction_plots` in obs_data (#568)

- An optional top-level list of figures: a scalar feature against another feature or against
  the number an input is set to, across experiments, optionally one line per value of a series
  input. A group is the data_items and prediction_items sharing an `item_name_for_plotting`.
  Drawn by `save_prediction_data` and `cuflynx-run-predictions`; see the tutorial.

#### Fixed — docs of `offline_pre_time` (#560)

- The tutorial lists every backend that runs it (now also OpenCOR and `aadc_python`) and the
  calibration-parameter restriction; the benchmarks note and the Myokit docstring describe the
  run-once behaviour.

#### Added — prediction items as scalar features

A `prediction_item` may carry an `operation` and `operation_kwargs`, with the same vocabulary and
checks as a data_item. Such an item is a scalar feature, e.g. the max of a trace over its
experiment, reduced over the last sub-experiment of that experiment. `prediction_info` gains
parallel `operations` and `operation_kwargs` columns (`None` / `{}` when absent).

- **Validation.** Held-out data on such an item (`data_type: constant`) is compared with
  `operation(operands)`. `save_prediction_data` records every operand of the item, so an
  operation with two operands works. Each item in `validation_results.json` now names its
  `operation`.
- **SA.** New `sa_options.include_prediction_items` (bool, default false). Sobol and local SA
  report these features as extra outputs, labelled `<data_item_name> (Exp<e>, Sub<s>)`. The
  run also writes `sobol_output_features.json`, which says what each output column is. Local SA
  computes these rows by finite differences.
- **Emulators.** New `emulator_settings.include_prediction_items` (bool, default false). The
  emulator is also trained on these features. The bundle records them in
  `prediction_feature_labels`, and they get a separate `prediction_sha256` fingerprint.
  Calibration on such an emulator still fits and checks only the data_item features. An SA that
  asks for prediction features on an emulator trained without them stops and says to retrain.

**Sub-experiments and validation-only experiments.** A prediction item may set
`subexperiment_idx` (default: its experiment's last; `prediction_info` gains
`subexperiment_idxs`). Validation, the features and `save_prediction_data` use that segment, and
series times run from its start, as for a data_item series. An item on a non-default segment is
saved in `prediction_variable_data_exp_<e>_sub_<s>.npy`; the existing files are unchanged. For a
multi-sub-experiment experiment, held-out series times now start at the start of the
sub-experiment rather than the experiment. An experiment that no data_item belongs to is not
simulated during calibration: not in any cost path, the best-fit check, or the
all-outputs npz. It is simulated for the prediction data and validation, and for SA/emulator
training only when a prediction feature needs it. A one-line message names such experiments.
`libcuflynx.parsers.PrimitiveParsers.cost_experiment_idxs(protocol_info)` lists the ones the
cost uses. An obs_data with no data_items at all has nothing to fit: calibration and UQ refuse it
with a ValueError before simulating anything (it used to crash with an IndexError).

**Scalar or series.** Every data_item and prediction_item is a scalar (`constant`: value and
std are numbers) or a series (`series`: value is a list, std is a number or a list of the same
length, obs_dt is required). The parser checks this and names the item; before, a `constant` with
a list value was accepted, and a `series` with a number crashed. A series prediction item may
have an operation, and is validated with the operation's series. Only scalar prediction items
are features.

Only scalar prediction items with an operation become features. The others are skipped, with a
`PredictionFeatureWarning` that names them, and an operation that does not return a scalar
raises `NonScalarPredictionFeatureError`. With both options off, SA outputs and emulator
fingerprints are unchanged. Callers can feature-detect with
`libcuflynx.sensitivity_analysis.SUPPORTS_PREDICTION_FEATURES`.

#### Added — held-out data in `prediction_items`, scored after calibration

A `prediction_item` may carry data that calibration never fits: `value` (with `data_type`,
`std`, and `obs_dt` for a series). `prediction_info` gains parallel `data_types`, `values`,
`stds` and `obs_dts` columns. After a calibration, `libcuflynx.param_id.validation` compares the
calibrated model's prediction with the held-out data (a series at `k*obs_dt` within the run, a
constant at the end of its experiment), and `save_prediction_data` writes
`validation_results.json` with rmse, nrmse, mean |z|, the fraction within 2 std, and the model
and data at the observation times. Prediction items without a `value` behave as before. See
`tutorial/docs/parameter-identification.md`.

The `std` is optional; without it there are no z-scores. When given, it is checked like a data
item's: one finite positive number for a constant, and for a series one such number or one per
point. A zero, negative or wrong-length `std` is a parse error naming the item.

### Studies, commands, provenance and reporting

#### Fixed — a config with no `UQ_options` or `plot_predictions` calibrates and plots

- A config that names no `UQ_options` (the `cuflynx-init` starter, which sets `do_uq: false`)
  ran its calibration and then stopped with `KeyError: 'UQ_options'`, and `cuflynx-plot`
  stopped the same way, and then on `plot_predictions`. The parser gives `UQ_options` the
  defaults (`{}`) and `plot_predictions` the shipped yaml's `true`, so the starter generates,
  calibrates and plots from a clean `pip install libcuflynx`.

#### Changed — bad input to the parsers and generators raises `CAInputError` instead of exiting

- The user_inputs, module array and parameters parsers (`PrimitiveParsers`, `ModelParsers`), the
  CellML and 1D Python generators, and `generate_with_new_architecture` raise
  `libcuflynx.errors.CAInputError` (a `ValueError`) with the message they used to print before
  calling `exit()` (#706). A caller running libcuflynx in-process (a notebook, CUFLynx, a
  calibration workflow step) can catch it with `except Exception` and show the message; `exit()`
  raised `SystemExit`, which ended a notebook kernel. `ObsDataError` is now a `CAInputError`.
- The model checks run during generation (`checks/LumpedModelChecks.py`: a module type/subtype the
  library lacks, a port variable the module does not have, a calibrated parameter missing from the
  parameters file) raise `CAInputError` too.
- So do calibration and sensitivity analysis on bad settings: an unknown `param_id_method` or
  sensitivity `method`, a genetic-algorithm population larger than `num_calls_to_function` or
  smaller than the MPI rank count, bad `multimodal_gaussian` `prob_dist_params`, an obs_data
  `plot_type` or plot name that cannot be drawn, and a sensitivity data item with more than one
  operand. Calling these objects out of order (SA before its data is set, `simulate_once` off rank
  0, `set_bayesian_parameters` on a non-bayesian run) raises `RuntimeError`.
- The console commands still exit non-zero, printing the traceback with the message.
- Code that caught `SystemExit` from these modules catches `CAInputError` instead. A calibration
  workflow step reports the message in its `WorkflowStepError`.

#### Added — progress files for Sobol, emulator training and profile likelihood

- Each of these runs writes `progress.json` into its output directory while it runs:
  `{schema_version, kind, state, started, updated, phases}`, each phase with `name`, `state`,
  `done`, `total` and `failed`. Rank 0 rewrites it atomically, at most about once a second, and
  the state is `done` only once the result files are written. Schema:
  `schemas/progress.schema.json`; writer: `libcuflynx.utilities.progress`.
- The other MPI ranks report the items they finish to rank 0 about once a second
  (`RankReports`), so the counts cover every rank while the run goes, not rank 0's block alone.
- An emulator training's `training` phase lists each emulator compared (`models`: `name`,
  `state`, `score`, `duration_s`); each design stage is its own `sampling` phase.
- A Sobol run also writes `sobol_design.npy` and `sobol_design_params.json` before the first
  simulation, `sobol_sample_status.npy` (0 not run, 1 ran, 2 failed per design row; it stays
  after the run, where the outputs CSV holds the filled values), and `sobol_convergence.json`
  (S1 and ST with confidence half-widths at num_samples / 8, / 4, / 2 and num_samples).
- Docs: "Following a run: progress files" in `tutorial/docs/sensitivity-analysis.md`.

#### Fixed — a config dict resolves its funcs paths against the cwd, like its other paths

- A config passed to `parse_user_inputs_file` as a dict (a study script that changes into its
  study directory and builds the config) resolved a relative `cost_funcs_external_path`,
  `operation_funcs_external_path`, `modifier_funcs_external_path`, `external_model_path` or
  `generated_model_path` against the checkout root (`user_data_root()`), while `resources_dir`
  and `param_id_obs_path` resolved against the cwd, so `funcs_user/...` was looked for inside
  circulatory_autogen. They now resolve against the cwd too. A `user_inputs.yaml` read by the
  launchers still resolves them from the checkout root, and one named by
  `user_inputs_path_override` from its own directory.

#### Fixed — the provenance diagram draws given values into the model source

- The boxes of values given in the parameters files (measured, derived, set by hand, calibrated
  before the run) pointed to the target, as if the calibration steps had run without them. They
  point to the model source, whose every generated step model holds them; to the target only
  when no step comes from the model source. A reader of `provenance_graph.json` that draws
  these edges must accept `__source__` as their end (the schema is unchanged).

#### Fixed — the flattened-CellML cache in TMPDIR keeps at most 200 files

- `CVODE_myokit` writes each model's flattened CellML to
  `$TMPDIR/circulatory_autogen_flattened/`, one file per model path, and nothing removed
  them: test runs and studies with many model paths filled TMPDIR. After each write only the
  200 newest files are kept (`myokit_helper.FLATTENED_CELLML_CACHE_MAX_FILES`); a removed
  model is flattened again when it is next run.

#### Added — `cuflynx-init` writes a starter study

- `cuflynx-init [DIR]` writes `user_run_files/user_inputs.yaml` and the 3compartment model's
  resources (module array, parameters, params_for_id, obs_data) into DIR (default the current
  directory) and prints what to run next, so a `pip install libcuflynx` has a config to start
  from. It overwrites nothing unless given `--force`.

#### Fixed — what a new user meets in the first hour

Found by installing libcuflynx as a new user and following the tutorial from an empty directory.

- **A missing `user_inputs.yaml`** is one line naming the user directory, how it was chosen
  (`$CUFLYNX_USER_DIR`, the checkout, or the current directory) and what to do, in place of a
  `FileNotFoundError` traceback (`paths.missing_user_inputs_message`).
- **The shipped `user_run_files/user_inputs.yaml` names no path of one machine.**
  `param_id_obs_path` is `resources/3compartment_obs_data.json` and the cpp paths are commented
  out. A relative `param_id_obs_path` that is not there from the current directory (or from the
  directory of the file `user_inputs_path_override` names) is now taken from the user directory,
  so `cd user_run_files && ./run_param_id.sh` finds it. A path that resolved before still does.
- **A key of a `user_inputs.yaml` that libcuflynx does not read is refused** with a
  `UserInputsError` naming every such key and the closest key it does read (`param_id_methd`:
  "Did you mean 'param_id_method'?"). It was ignored in silence and the default used. Keys the
  parser derives (`model_path`, `parameters_csv_abs_path`, ...) are accepted, so a dated
  `user_inputs_<yymmdd>.yaml` reads back, but never suggested; an optimiser option at the top
  level (`num_calls_to_function`) is pointed to `optimiser_options`. Only files are checked, not
  dicts built in code. `KNOWN_USER_INPUTS_KEYS` in `PrimitiveParsers.py` lists the keys, among
  them `model_file`, `do_simulation` and `do_calibration`, which pipeline bundles and CUFLynx's
  export write. **A tool that writes a new key into a user_inputs file must add it there**, or
  libcuflynx refuses the file.
- **`module_array_path` and `parameters_path`** may stand in for `file_prefix` + `resources_dir`
  (`module_array_path: resources/3compartment_module_array.json`) and for `input_param_file`
  (any path, not only in `resources_dir`). A relative path resolves as `resources_dir` does; an
  alias that disagrees with the key it stands for is refused.
- The version is 0.8.0.dev0.
- **`parse_user_inputs_file` and the genetic algorithm raise instead of calling `exit()`** on a
  configuration they refuse: `UserInputsError` (a `ValueError`) for an invalid `solver`,
  `model_type`, solver method, `dt` or `solver_info` key, a missing `file_prefix` and the
  `sp_minimize` requirements; `FileNotFoundError` for a `user_inputs_path_override`,
  `param_id_obs_path`, `external_modules_dir` or `module_library_dirs` entry that does not exist;
  `ValueError` for a genetic algorithm budget below its population or more MPI ranks than its
  population. `cuflynx-generate` exited 0 on these, and a script calling `pid.run()` stopped with
  exit 0; both now exit 1 with the message. Code that caught `SystemExit` around
  `parse_user_inputs_file` should catch `ValueError` / `FileNotFoundError`.
- `model_type: cpp` with no `solver_info.dt_solver` says which key to add, in place of
  `KeyError: 'dt_solver'`.
- A module array naming a module that no module library holds says how to give the library
  (`module_library_dirs`, or `--module-library-dir`).
- A calibration workflow run no longer writes `param_id_output/inputs/user_inputs/` in the
  current directory: the generation steps' dated user_inputs copy goes with their staged
  resources under `--output-dir`.
- `CVS0DParamID.set_params_for_id` (and `get_param_id_info_from_entries`) also take the content
  of a params_for_id file: the `{"version", "params"}` document or its list of entries with
  `targets` or `modifies`. The `{vessel_name, param_name, ...}` entries are read as before.
- "parameter X not found" and "variable X not found" from the Myokit helper name the model,
  the closest names in it and the file such a name is written in.
- When Myokit cannot compile a model because `Python.h` or SUNDIALS' `cvode/cvode.h` is missing,
  generation prints what to install in place of the compiler traceback. The generated
  `CMakeLists.txt` stops with how to install SUNDIALS or pass `-DSUNDIALS_DIR`.
- Messages: "running on 1 rank; use mpiexec -n N to parallelise", the DEBUG warning says what
  DEBUG does, "the parameters file" where a message said "CSV", and `cuflynx-plot` no longer
  prints `doing ia for rank 0`.
- Docs: Python 3.10 or newer, `python3-dev` in the prerequisites, one venv name (`venv`), the
  clone URL, where the API example's resources come from, what generation writes, that
  workflows need a newer libcuflynx than PyPI's 0.7.3, and the removed
  `run_param_id_without_autogen.sh`.

#### Changed — one working dir layout for CA runs, pipeline bundles and CUFLynx

- **An MCMC run has its own run directory**, `mcmc_<prefix>_<obs>` beside the calibration's
  `<param_id_method>_<prefix>_<obs>` (`paramID.case_dir_name`, `UQ_CASE_METHOD`), and its own
  entry in the study manifest's `runs`. The chain, `mcmc_statistics.json`, the posterior point
  estimates and the posterior predictive check go there; the calibration's directory keeps the
  best fit. `CVS0DParamID.uq_output_dir` and `calibration_output_dir` name the two, and
  `CVS0DParamID.mcmc_chain_path()` finds the chain (in a calibration's directory too, for a
  run whose chain is there). `run_param_id` returns `uq_output_dir`. Readers that took the chain
  from the calibration's directory now take it from the MCMC run's.
- **A run in a working dir no longer copies its obs_data and params_for_id into its run
  directory**: `inputs/` holds them, with `inputs/index.json`. A run with no working dir
  (`write_cuflynx_study: false` or `cuflynx_study_copy_inputs: false`) still copies them.
- **`CVS0DParamID.write_calibrated_model(cellml_path=None, output_dir=None)`** writes
  `<param_id_output_dir>/<file_prefix>_calibrated.cellml`, the model with the best fit written
  in (grouped and modifier rows expanded), and records it as the manifest's `model`.
  `libcuflynx.param_id.calibrated_model.write_calibrated_model` does the same from a CellML, a
  `param_id_info` and the values.
- **A pipeline bundle is its study's working dir.** `run_pipeline.py` writes its results, the
  manifest and `inputs/` into the bundle folder rather than `output/`; its sensitivity analysis
  writes to `sensitivity/` there (an absolute `sa_options` `output_dir` is dropped from the
  bundled yaml, a relative one goes under `sensitivity/`); the MLE obs_data its UQ stage scores
  with is stored as `inputs/obs_data/<stamp>/uq_obs_data.json`; and a calibration leaves
  `<prefix>_calibrated.cellml`. `plot_utilities.py` reads the chain and the posterior predictive
  check from the MCMC run's directory, and still reads a bundle's `output/` folder when there is
  one.

#### Added — a pre-release test suite

- `tests/test_solver_matrix.py` checks every forward backend against one converged
  CVODE_myokit reference, by scaled RMS, a shift-tolerant maximum and the mean/min/max
  features, with the gates in `tests/_solver_metrics.py`. CI also runs the `mpi` tests outside
  the param-id files (test-mpi-rest), the simulation and solver-matrix tests at the oldest
  supported backend versions (test-min-deps) and the batched C solvers under MSVC
  (test-windows). `CUFLYNX_REQUIRED_BACKENDS` turns a skip for a backend the job installed into
  a failure. `tests/run_release_checks.sh` runs every check, and is required before tagging a
  release (CONTRIBUTING.md).

#### Changed — the tutorial notebooks run end to end in CI, with quick settings

- Each tutorial notebook has one settings cell (tagged `parameters`) holding its costly knobs:
  warm-up length, Sobol samples and genetic-algorithm calls in the two calibration notebooks;
  pip install, example-image download, Fiji, an image of your own, sub-volume and Ilastik in the
  image notebook. The defaults are what the tutorials teach with.
- `tests/interactive_tests/test_interactive_tutorial_notebooks.py` executes **every cell** of each
  notebook in a Jupyter kernel (`nbclient`, in `[dev]`) with smaller values injected after the
  settings cell, and checks the key outputs: about 110 s for `generation_and_calibration.ipynb`
  (including the C++ 0D build and run and the hybrid run), 20 s for
  `generation_and_calibration_test.ipynb` and 6 s for `image_to_hemodynamics_model.ipynb`.
  The same notebooks with their shipped settings are the `manual` tests (`--run-manual`).
- The hybrid section of `generation_and_calibration.ipynb` runs too: its run length is two
  settings, `hybrid_num_periods` (3) and `hybrid_period_s` (1.0 s), which the quick test sets to
  two periods of 10 ms (the full run takes about 4 minutes per simulated second). The coupler's
  pipes go under `generated_models_dir/coupler_pipes/` rather than `/tmp/`.
- `image_to_hemodynamics_model.ipynb` runs to the end on a synthetic segmentation in the quick
  test; the full run (example-image download) stays `manual`. `image_proc_funcs.py` built its
  parameters for the model named in `user_inputs.yaml` (`3compartment` in a checkout, whose
  `resources/3compartment_parameters.json` it overwrote) instead of for the network it had just
  built, and read modules only from `module_config_user/`. It now takes the vessels of its own
  module array and finds their modules with `ModuleSources`, as model generation does. The
  network's open ends are no longer joined to pressure-inlet / pressure-outlet nodes (`P_inlet`
  was removed in #155): an inlet vessel's entrance and an outlet vessel's exit are left
  unconnected, generation makes their boundary conditions parameters (`<vessel>/u_in`,
  `<vessel>/u_out`), and the pipeline writes the inlet and outlet pressures into them.

#### Added — fixed constants in the provenance diagram

Decided by Finbar Argus on 2026-11-14, a follow-up to the parameter derivations below.

- A derivation's `fixed_constants` entry may be a name or `{"name", "origin", "data_reference",
  "reason"}` (`origin` `measured`, `inherited` or `set_by_hand`, which needs a `reason`). A bare
  name has no origin and is drawn `unclassified`, never as inherited by default. A constant named
  twice in one derivation is a `DerivationError`.
- `cuflynx-derive --write` records the constants of a derived value's derivation, with value,
  units and origin, in the leaf's new `fixed_constants` key (JSON text); generation carries it
  into the generated parameters file, and a calibrated value drops it.
- The provenance diagram has a "Fixed constants of derivations" box, with an arrow to the derived
  values, listing each constant as `<derivation>/<constant>` with its value, units and origin
  (first six, then "and k more in the graph file", as for other boxes of values). A run with no
  fixed constants has no such box. It sits in the top row, left of the model source, above the
  derived values, so its arrow crosses no other. The diagram's footer adds `N unclassified
  constants` to its count of unclassified values, so no undescribed constant hides behind a zero.
  The graph schema is unchanged (a `values` node).

#### Changed — every calibration has a merge arrow in the methods flow chart

- The chart drew merge arrows only for calibrations no other step took values from, though every
  calibration reaches the target. It now draws one for each calibration with a value in the
  target. `flowchart.workflow_graph` holds plain text, with code between backticks, and `tikz`
  writes the LaTeX, so the SVG diagram draws the same graph.

#### Changed — the study's working dir holds every input; the manifest's paths are all relative

`param_id_output_dir` is the study's working dir: one folder that can be zipped and opened
anywhere in CUFLynx (see "The study working dir" in the parameter-identification tutorial).

- The study manifest (`<study_name>_cuflynx_study.json`) copies each input from outside the
  working dir into `inputs/<kind>/<yyyy-mm-dd_HHMMSS>/`, a folder named for the local date-time
  it was first used (model with the CellML it imports, obs_data, params_for_id,
  the user_inputs yaml, user funcs, an emulator, and in `system/` a generated model's module
  array, parameters file, the module library versions it uses and its `external_modules_dir`),
  once per content (matched by content hash; `_2`, `_3`... for a second content first used in
  the same second), and records every path relative to the manifest's folder. No copy sits
  outside a dated folder, so none looks like the current version: each run's entry names the
  copies it ran with, and `inputs/index.json` (`cuflynx_study.read_index`) lists every version
  with its kind, file, folder, content hash, first use and the runs that used it. It no longer
  writes `study_dir`. New manifest key `system` (with `module_library_dirs`,
  `external_modules_dir` and `use_builtin_modules`; built-in modules are recorded, not
  copied), and `cuflynx_study.generation_inputs(read_study(<W>))` gives the user_inputs keys
  that generate the model again from the working dir alone. Schema 1, unchanged:
  readers ignore keys they do not know, and resolve relative paths against the manifest's
  folder.
- `cuflynx_study.store_input(working_dir, kind, source, name=None)` stores a file, a folder or
  bytes as an input of `kind` the same way (a new dated folder per content, the same content
  reused; a folder's hidden files and folders, such as `.git`, are neither copied nor hashed,
  as the working dir's zip leaves them out) and returns its path relative to the working dir; `latest_input(working_dir, kind,
  name=None)` gives the version stored last. An app saving edited inputs (CUFLynx) writes the
  same layout through them, so an edit never rewrites an earlier version.
- `cuflynx_study.export_working_dir(working_dir, zip_path)` writes a zip to share a working dir
  and leaves the working dir as it is. In the zip only, the archived user_inputs yamls name
  relative output directories (an outside `sa_options` `output_dir` becomes
  `sensitivity/<its name>`) and name each input by its copy under `inputs/`, the version that
  yaml's run used, and the manifests and `inputs/index.json` hold no `"outside"` entry or
  absolute path. So a zip's yaml, run through `user_inputs_path_override`, runs on any machine
  with no edits and reads and writes only in the unzipped folder. Each outside path gets a
  warning naming its new relative path and saying its results are not in the zip, each rewritten
  input a warning naming its copy, and the function returns them. An input with no copy keeps its
  absolute path, with a warning.
- New user_inputs key `generated_model_path`: a generated model to run from elsewhere, in place of
  `<generated_models_dir>/<file_prefix>/<file_prefix>.<ext>`, taken relative to the yaml as
  `external_model_path` is.
- A relative `emulator_settings` `emulator_dir` in a yaml named by `user_inputs_path_override` is
  taken from that yaml's folder, not the current directory.
- The study manifest's `yaml_inputs` records, for each archived yaml, the stored inputs its run
  read.
- The dated `user_inputs_<yymmdd>.yaml` goes in `<param_id_output_dir>/inputs/user_inputs/`, not
  `resources_dir`.
- The default `sa_options` `output_dir` is `<param_id_output_dir>/sensitivity`, not
  `sensitivity_outputs/<file_prefix>_SA_results`, and a relative one is taken under it. An
  absolute `output_dir` is unchanged.
- A calibration workflow run packs its workflow (`pack_workflow`) into
  `<output_dir>/inputs/workflows/<workflow_name>/<yyyy-mm-dd_HHMMSS>/`, a new dated folder only
  when the packed workflow differs from one stored already; its manifest and each step's name the
  packed copies, relative. `pack_workflow` also returns `sources`, each input's packed path.
  `calibration_workflow.pack.module_version_files` lists the module version files it packs;
  the study's `inputs/system/` copies the same files.
- An output directory outside the working dir (an absolute `sa_options` `output_dir` elsewhere)
  is allowed, but a zip of the working dir does not hold it: the run prints a warning naming it
  (rank 0, once per directory), its `runs`/`sensitivity` entry keeps the absolute path with
  `"outside": true`, and `cuflynx_study.outside_outputs(study)` lists such entries for an app
  exporting the working dir. Nothing re-runs a study from its manifest, so a study opened
  elsewhere never writes into the recorded path.
- New user_inputs (and workflow settings) key `cuflynx_study_copy_inputs` (default `true`):
  `false` keeps the previous behaviour: absolute paths for inputs outside the study,
  `study_dir`, and the previous sensitivity and dated-user_inputs locations.
- `CVS0DParamID` takes `study_settings` (filled by `init_from_dict` and the param-id script)
  for the manifest's further keys.

#### Added — every analysis records itself in a study manifest CUFLynx opens

Calibration, UQ, sensitivity analysis and emulator training now record themselves in
`<param_id_output_dir>/<study_name>_cuflynx_study.json` (`libcuflynx.utilities.cuflynx_study`):
the model (the calibrated one once written), obs_data, params_for_id, the
`*_funcs_external_path` files, the solver settings and `dt`, and each output directory —
including sensitivity results written outside `param_id_output_dir`. A calibration or MCMC run
is entered when it starts (`status: running`), so a run cut short is there with what it wrote
each iteration, and is marked `finished`, `stopped` or `failed` when it ends. Dropping that
file into CUFLynx reopens the whole study. Two new user_inputs keys: `study_name` (default
`file_prefix`) and `write_cuflynx_study` (default `true`). Writing is atomic, merges rather
than overwrites, and only ever warns on failure. `cuflynx-param-id` now also forwards
`modifier_funcs_external_path`, which it used to drop.

A calibration workflow writes one manifest for the whole run,
`<output_dir>/<workflow_name>_cuflynx_study.json`, whose `workflow` key records the workflow as
run, its result, the target (as named and as generated, and its calibrated parameters file) and
each step (model, obs_data, params_for_id, sources, status, run directory). Each step's own
manifest links back with `workflow: {manifest, step}`. `write_cuflynx_study` is also a workflow
setting.

#### Added — writing a model and its calibration up in LaTeX

- **`cuflynx-variable-mapping`** writes a model's `<prefix>_variable_mapping.csv`.
  - It lists every variable and parameter by its canonical `component/variable` name, with a LaTeX symbol from a default rule (Greek names, `_` subscripts, the module as a last subscript).
  - Regenerating the file keeps edited symbols.
- **`cuflynx-methods-latex`** writes a methods section in LaTeX, for a calibration workflow or for one calibration:
  - the equations of each module in the mapped symbols, with their parameter tables;
  - a table of every parameter with its value and source: BibTeX keys in a parameter's
    `data_reference` are cited (from the modules' `*_references.bib`, or `--bib`), the cited
    entries are written to a `.bib` beside the `.tex`, and a calibrated parameter names the
    step that calibrated it;
  - a TikZ flow chart of the calibration;
  - the protocol, observables, parameters, method, cost function, fixed values, priors, MCMC settings and results of each step.
- **`libcuflynx.reporting`** is the Python API for both.

## 0.7.3 — 2026-09-05

### Changed! — `calculate_two_observable_difference` takes `subtract_from` / `subtract_this`

Two changes to one operation: its inputs are declared, and they are renamed.

**Declared.** It was written `(x=None, series_output=False, **kwargs)` and read its two inputs
out of `kwargs` in the body, so nothing that introspects an operation could see them:
`get_operation_kwarg_spec` could only answer *accepts anything*. A form built from it had no
fields to offer, and a misspelled key was accepted and ignored — leaving the real one unset,
to surface later as a missing value. They are now ordinary keyword arguments. Both keep a
default, which is what makes them keyword arguments rather than operands: a parameter with no
default is filled positionally from the data_item's `operands`, and these come from
`operation_kwargs`. The vestigial `x` is gone — an operation that takes no operands was never
handed it.

**Renamed.** `pred1` / `pred2` said nothing about which way round the subtraction went. The
function returns `pred2 - pred1`, which you could only learn by reading it, and getting it
backwards is a sign error that looks like a plausible number. The names now say it:

```
    result = subtract_from - subtract_this
```

**This changes obs_data.** An item using this operation must be updated, and the mapping is
*not* positional — `pred2` is the value subtracted **from**:

| before | after |
|---|---|
| `"pred2": "max flow aortic root"` | `"subtract_from": "max flow aortic root"` |
| `"pred1": "mean flow aortic root"` | `"subtract_this": "mean flow aortic root"` |

Swapping the two flips the sign of the result. Nothing silently accepts the old spelling: the
inputs are declared now, so `pred1` and `pred2` are unknown keys and the ordinary
`operation_kwargs` check refuses them, naming the operation. A file that is not updated fails
at parse time rather than calibrating against a wrong number — which is exactly why the
declaration had to come first. Both shipped files using this operation
(`resources/3compartment_extra_ops_obs_data.json` and the cross-experiment test fixture) are
updated here.

**The paired GUI change is CUFLynx #351.** CUFLynx builds its obs_data editor from these
accessors, and this operation was the one it could not render a form for: with the inputs
undeclared, `get_operation_kwarg_spec` answered *accepts anything* and there were no fields to
offer. CUFLynx #351 deletes the workaround it had grown for that (an `ast` parse of the
function body) and reads the signature like it does for every other operation. That release is
the one to take this with, and it picks the new names up automatically — it reads them from
the signature rather than restating them. CUFLynx's floor (`libcuflynx>=0.7.1`) is unchanged,
but a study whose obs_data still says `pred1`/`pred2` needs editing either way.

No change to the dependency extras, the minimum Python, or the flat-import shims (removed in
0.6.0, and unaffected here).

## 0.7.2 — 2026-09-04

### Fixed — one reconstruction page per trace, not per feature (#515)

Before #466 a data_item's `variable` was both its identity and the model variable it reduced,
so `max` and `min` of one pressure shared a `variable` and were drawn on one figure. #466
split those two jobs and made `data_item_name` unique by construction — and
`plot_reconstruction_pages` still grouped on it. Every feature therefore got a page of its
own: the 3compartment example went from four figures to six, and a study with several
features per trace lost the merged figures entirely.

Pages are now keyed on `trace_name_for_plotting` — the series a feature is measured on, which
is allowed to repeat and is already what the y-axis is labelled with. On the shipped fixtures
that is 3compartment back to four pages from six, with `mean`/`max` of `v_{AR}` and
`mean`/`max_minus_min` of `u_{AR}` reunited, while the four-experiment multi-trace fixture
stays at eight, one per trace per experiment.

Subexperiment is deliberately *not* part of the key, which is the second half of the issue: a
trace measured on several subexperiments is one page carrying a segment for each, drawn along
the experiment's timeline and sharing a single legend entry. `Lotka_Volterra_multisub` goes
from four pages to two, each spanning both subexperiments. A subexperiment nothing was
measured on is still left out, so #474's narrowed axis is unchanged — the window is the union
of the segments actually measured, not the whole experiment.

The y-axis label now comes from the same resolved name the page is grouped by, so a page
cannot be grouped under one name and labelled with another.

Not affected: the error vectors stay one entry per data_item. Grouping changes how many
figures are drawn, not what is scored — `percent_error_vec` / `std_error_vec` and the
`error_vec_names` beside them (#341) are untouched.

### Fixed — a partial `apt-get update` no longer fails a job several steps later

`apt-get update` exits 0 when it could not fetch an index: it says *"Some index files failed
to download. They have been ignored, or old ones used instead"* and carries on with the stale
one. The install then asks for the package version that index names, the mirror has moved to
a newer point release, and the fetch 404s — so a mirror wobble arrives as a hard failure in an
unrelated job rather than as a slow update. On this release's own PR it took out `test-uq` and
`test-param-id-serial-full-scale` over `libcurl4-openssl-dev`.

`install-system-deps` now notices the partial update and re-runs it (three attempts, backing
off), and gives the install one refresh-and-retry of its own. The per-fetch timeouts and
retries already there bound a single request; neither can see that the update as a whole came
back incomplete. A genuinely broken apt still fails the job — the retries do not swallow it.

## 0.7.1 — 2026-09-01

### Added — a contract for what `process_obs_info` publishes

`obs_info` is a public API with no schema and no version, indexed by string literal around
three hundred times here and thirty-one times in CUFLynx. Renaming two of its keys in 0.7.0
broke the then-current CUFLynx release, and the first thing to notice was an hour-long CI job
that downloads a built binary.

`tests/test_obs_info_contract.py` now describes all thirty-two keys: which index space each
belongs to, and whether anything outside this repository may read it. Renaming one fails a
test whose id is the key's own name, in seconds. Eighteen of them are public with no
accessor; those are the ones a rename has to plan for.

### Fixed — `process_obs_info` on frames it said it accepted

Two crashes, both on inputs the docstrings invite:

* A caller handing it a `gt_df` it built itself hit `KeyError: 'prob_dist_params'` -- a column
  the schema adds, read with a bare `[...]`.
* An obs_data carrying only `protocol_info` parsed to a frame with no rows *and no columns*,
  so every read raised and such a file could not be opened at all.

### Fixed — the obs_info accessors on numpy columns

`obs_item_names` and its siblings returned `... or []`, which raises "the truth value of an
array with more than one element is ambiguous" when handed a numpy array. The keys they read
happen to be lists, so this never fired here; several sibling `obs_info` values *are* arrays,
and a downstream adapter copying the idiom onto them broke forty-seven tests. They now test
for `None`.

### Added — `obs_experiment_indices`, `obs_subexperiment_indices`, `obs_scalar_rows`

So the keys CUFLynx reads have the same rename-immunity the label keys already had.

### Changed — the release waits for PyPI to serve what it published

PyPI accepts an upload before its index offers it, and two downstream jobs went red in that
window on the 0.7.0 release with a message that reads like a dependency mistake.

### Changed — the solver wrapper says what it skipped

Four `except Exception: pass` sites in `myokit_helper` now log at debug. A dropped
`MaximumStep`, or a variable with no default value, was previously silent.

## 0.7.0 — 2026-09-01

### Changed — one spelling per concept in `obs_info` and `prediction_info`

The obs_data *file* vocabulary was split by #466; the parsed dicts were not, and kept the old
spellings as live aliases. `obs_info` held `obs_names` with `data_item_names` aliased to the
same list, and `names_for_plotting` aliased to `item_names_for_plotting`. `prediction_info`
was worse: its `names_for_plotting` meant the **trace** label where obs_info's meant the
**item** label, so one key named two different things depending on which dict you held.

Now: `obs_info` has `data_item_names`, `trace_names_for_plotting` and
`item_names_for_plotting` and nothing else; `prediction_info` mirrors it exactly, with its
`names` becoming `operands` (a list per item, as on obs_info) and its `names_for_plotting`
becoming `trace_names_for_plotting`. `obs_item_names` / `obs_item_labels` /
`obs_trace_labels` / `obs_operand_lists` now work on either dict.

**If you build one of these dicts by hand**, `ParamID` normalises what it is handed and warns
once per superseded key; a dict setting both an old key and its replacement is an error.
Reading the old keys off a parsed dict no longer works, because they are no longer written.

Two bugs fell out. `posterior_predictive` captioned a series panel with the item's *identity*
where it meant the trace label, and `print_observable_errors` named one of its six branches by
identity where the other five used the label.

## 0.6.0 — 2026-08-31

### Removed — the flat-import shims (#428)

`import parsers`, `from param_id.paramID import CVS0DParamID` and the other nine top-level
names were moved under `libcuflynx` in 0.4.0 and kept working since as deprecation shims that
warned once. They are gone: the eleven `src/<name>/` packages, the `_AliasFinder` meta-path
hook and `libcuflynx._deprecated_aliases` are all deleted, and the old spellings now raise
`ModuleNotFoundError`.

**Migrate by prefixing the import with `libcuflynx.`** — `from libcuflynx.param_id.paramID
import CVS0DParamID`. Nothing else changed: the modules, classes and functions are the same
objects at the same paths they have had since 0.4.0, so this is a rename of the import line
and nothing more. An installed package is importable from any directory, so a
`sys.path.insert(0, 'src')` that preceded the old spelling can go too.

This was announced for 0.5.0 and deferred once, so that one release did not ask for two
unrelated migrations alongside the #466 obs_data break.

### Note — `names_for_plotting` is still here

0.4.1 said this `obs_info` alias would go in 0.6.0. It has not: the engine still reads it
internally (`paramID.py`), so removing it is a change to the parser and its call sites rather
than a deletion, and it does not belong in the same release as the namespace removal for the
same reason that removal was deferred out of 0.5.0. Prefer `data_item_names`,
`trace_names_for_plotting` or `item_names_for_plotting`; the alias will go in a later release.
*(Done in Unreleased — see "one spelling per concept" above.)*

## 0.5.1 — 2026-08-25

### Changed — the MCMC ensemble is evaluated in one emulator call (#490)

An ensemble sampler asks for its whole walker population at every step, and a fitted surrogate
costs almost the same at sixty-four points as at one: per-call overhead dominates. Measured on a
two-phase RBF emulator with 84 outputs, one parameter vector took 84.8 ms and sixty-four took
355 ms — 5.6 ms each. The emulator-backed sampler now asks once per step instead of once per
walker.

### Changed — `OpencorParamID` is now `ParamID`, and `OpencorMCMC` is `MCMC` (#491)

They are the parameter-identification and MCMC engines, and they run against myokit/CVODE,
casadi and trained emulators as readily as against OpenCOR — the name came from the only backend
that existed when they were written. **The old names still work**: `OpencorParamID` and
`OpencorMCMC` remain as aliases, so nothing importing them has to change.

## 0.5.0 — 2026-08-24

### Added — check a posterior against the data it was fitted to (#478, #473)

A chain says what the parameters could be. It does not say whether the model, at those
parameters, reproduces what was measured — a calibration that fits badly can still produce a
tidy posterior. `libcuflynx.param_id.posterior_predictive` draws from the chain, simulates each
draw and scores the result: predictions in units of each measurement's own std, so observables on
different scales share one axis, plus coverage against its nominal level. The draws are spread
across MPI ranks, and both engines honour `use_emulator`, without which a check against the
solver is only affordable on a chain that was.

### Added — the plotting scripts ship with the engine (#479)

`plot_utilities.py` and `plot_outputs.py` are written into every generated bundle, so a folder
that reproduces a study can also draw it. Three panels nothing drew before: the pairwise
posterior (`plot_corner`), the posterior predictive against the measurements, and coverage
against its nominal level. All three read what `posterior_predictive` writes and return quietly
when it is absent, so they are safe on a calibration-only run.

### Added — emulator designs can be drawn in stages (#488)

A Sobol design spreads points evenly over the parameter box, which is right when nothing is known
about the response and wasteful once something is. `emulator_settings` now accepts staged
designs: a first stage explores, and a later one aims at where the model is hard — by output
gradient (`gradient_weighted`) or by the emulator's own held-out error (`error_weighted`), with a
weight dial between "follow the signal" and "keep exploring". Validation stays on a Sobol-only
subset, so the score is not measured on the points the design deliberately clustered.

### Added — two-phase emulators for observables that sit on a floor (#486)

autoemulate's emulators are regressors, and a regressor is the wrong shape for an observable
pinned at one value over most of its range: a smooth fit splits the difference across the flat
region and undershoots beyond it. A two-phase emulator classifies which side of the cliff a point
is on, then regresses only on the side that varies. One rule now decides which non-scalar
observables an emulator must refuse, rather than several places each deciding differently.

### Added — draw the recorded trace behind the posterior draws (#485)

A recorded trace carried in an obs_data purely to be plotted is now drawn behind the model's own
draws, the trace panels say which line is which (simulation, data trace, data max, sim max), and
the model's own value of each statistic travels in the plot metadata rather than only the
scalars.

### Fixed — sensitivity analysis on an obs_data holding a recorded trace (#487)

`generate_outputs_mpi` looked up an operation func for every data_item, and a trace carried for
plotting has none, so a Sobol run died on `KeyError: None` before the first sample finished. A
series observable's weight is now checked before it is interpolated, not after, so a
zero-weighted trace costs nothing and asks the model for nothing.

### Changed — tested on 3.12, and 3.9 is dropped (#459, #480)

The declared dependencies have required >= 3.10 since 0.4.0; the test matrix now says so.

### Changed — the flat-import shims now go away in 0.6.0, not 0.5.0

They were promised for removal in this release. They survive it instead. This release already
asks users to migrate their obs_data files (below), and removing the `libcuflynx.` namespace
shims at the same time would make one upgrade demand two unrelated migrations — one touching
data, one touching imports. `REMOVAL_VERSION` now reads `0.6.0`, and every shim's warning, the
README, CONTRIBUTING, CLAUDE.md and the tutorial say so.

The tests that check those docs agree now read `REMOVAL_VERSION` rather than restating it: the
literal `"0.5.0"` in three test files would have passed happily while every document said
something else.

### Added — a whole study in one call, shipped for readers outside this repo (#478)

`libcuflynx.external_testing.full_pipeline_run.build_full_pipeline_run()` runs sensitivity, an
emulator, a calibration, a chain and a posterior predictive check into one directory, small
enough for a test. Every stage already had its own test; nothing tested the combination, which
is what the readers downstream depend on — the generated `plot_outputs.py` and CUFLynx's
outputs-directory loader both find files by CA's naming rule. Those readers were checked against
fixtures written by hand, which agree with the reader by construction and cannot notice CA
renaming a file.

It ships in the package rather than living in `tests/` because the wheel carries no `tests/`:
CUFLynx resolves CA through whatever `libcuflynx` is installed, so a builder it cannot import is
a builder it cannot use. It sits in `external_testing` — shipped code whose only callers are
tests outside this repository — and deliberately not in `checks`, which validates a *user's*
model during generation. Nothing an ordinary run reaches imports it.

### Changed — the scaling benchmark now reports how much work it did (#344)

The 3compartment core-scaling sweep reported CMA-ES speeding up **22.8x on 8 cores**, past the
physical ceiling, in three independent sweeps. The cause is that the population methods stop when
they reach `cost_convergence`, so the work they do is whatever the search happened to need — and
unseeded, that is a fresh draw every run. The wall-clock ratio was measuring how soon each core
count happened to converge, not throughput.

Two things change, and it is worth being precise about which does what:

- **Every run records the cost evaluations it performed** (`num_cost_evals.npy`, carried through
  `BenchmarkRow.evals`). The scaling sweep prints them per core count and states in the table's
  env note whether they matched. This is the load-bearing part: wall-clock on this hardware
  varies 1.3–2.1x on identical code, so a ratio only reads as throughput once the counts are
  known to agree.
- **`seed` is honoured by `genetic_algorithm` and `CMA-ES`** (it already was by
  `multi_start_sp_minimize`), and is published in `PARAM_ID_METHODS`. This makes a run repeatable
  at a given rank count. Measured, it does **not** make CMA-ES rank-independent: it asks one
  candidate per MPI rank, so the ask/tell interleaving still changes with the rank count. With a
  fixed batch, 1/2/4 ranks agree and 8 does not, because nevergrad also derives internal settings
  from `num_workers`. Equal work across core counts needs the population decoupled from the rank
  count, which has **not** been done — so #344 stays open, with the numbers now visible rather
  than implied.

Also: `--leg-timeout` (default 1 hour) kills a hung core-count leg instead of stalling the sweep —
the AADC path has gone silent for 87 minutes against an 8.6 s nominal — and the benchmarks CI job
gets `timeout-minutes: 180` instead of inheriting GitHub's 6-hour default. The README's claim that
"every core count runs the same work" was true only of multi-start and has been corrected.

### Added — an observable can be built from one in another experiment (#466, #127)

An `operation_kwargs` value naming another `data_item_name` may now name an item in a different
`experiment_idx` / `subexperiment_idx`. The table those names resolve against used to be cleared
once per sub-experiment, so a reference could only ever see the segment being evaluated; it now
spans a whole cost evaluation, with segments visited in order, so a reference reaches backwards
across experiments. This makes the difference between a baseline run and a treated one — often
the quantity actually measured — expressible as an observable.

Two related fixes fall out of it. A reference to an item that has not been computed yet now
raises, naming the item to move, instead of passing the name through as a plain string (which
surfaced as `str - str`, or as a plausible wrong number). And on the sensitivity path the table
is cleared per sample rather than once per run, so a forward reference can no longer read the
previous sample's value.

The Myokit CVODES FSA and CasADi AD gradients refuse a cross-segment reference: each builds its
observables from one sub-experiment's operands, so it would differentiate a different feature
than the cost is built from. Finite differences and the gradient-free methods are unaffected.

### Changed (breaking) — an obs_data item's name is now separate from its labels (#466)

`variable` and `name_for_plotting` each named two different things, and one of the collisions
was silently producing wrong numbers. Four fields replace them:

| was | now | what it is |
|---|---|---|
| `variable` | **`data_item_name`** | the item's identity; **must be unique** across `data_items` and `prediction_items` |
| `variable` (as a fallback operand) | **`operands`** | the model variable(s) the item reduces — now always required |
| `name_for_plotting` | **`trace_name_for_plotting`** | the axis label of the trace; may repeat |
| `name_for_plotting` | **`item_name_for_plotting`** | the label of the scalar feature; defaults to `"<trace> (<operation>)"` |

`prediction_items` take the same four.

**Why uniqueness matters.** A string in `operation_kwargs` that names another item is how an
observable is built from other observables, and `data_item_name` is what it resolves against.
When two items answered to one name the reference took whichever was computed last — so the
shipped `resources/3compartment_extra_ops_obs_data.json`, which asks for the max minus the mean
of one trace, was computing `max - max`, a constant `0.0` against a ground truth of `4e-4`. Every
test passed, because none asserted a value. A repeated `data_item_name` is now an error that
names the offenders, and the example is fixed and pinned by a test.

**Migrating.** Run:

```
cuflynx-migrate-obs-data path/to/resources        # or a single obs_data.json; --dry-run to look
```

It renames the keys, gives `prediction_items` the `operands` they never had, and — the part that
is not mechanical — makes `data_item_name` unique, deriving a name from whatever actually
distinguishes the colliding items (the operation first, then the experiment and sub-experiment).
Edits are textual, so each file keeps its own formatting and the diff shows only what moved. An
`operation_kwargs` value that referenced a renamed item is followed through; where one name split
into several the command says so rather than guessing.

Measured against the 27 obs_data files shipped before this change: 18 load as-is with a
deprecation warning and 9 are refused; after running the command, 25 load with no warning at all.
(The remaining 2 fail on an unrelated `state_or_alg` key that has never been in the schema.)

Without the command, the old keys still load with a `DeprecationWarning` naming their
replacements — `variable` is read as `data_item_name`, `name_for_plotting` as
`trace_name_for_plotting`, in files, in a hand-built dataframe, and in `ObsDataCreator`. Two
things are not automatic:

- **`operands` is required.** An item that relied on `obs_type: min|max|mean` taking its operand
  from `variable` now raises; state the model variable in `operands`.
- **Names must be made unique.** Where one variable carried several features (the mean and the
  max of a trace, or one variable measured across experiments), give each item its own
  `data_item_name` — `"mean flow aortic root"` / `"max flow aortic root"` — and let them keep a
  shared `trace_name_for_plotting`. `ObsDataCreator` now rejects a repeat at the
  `add_data_item` call rather than leaving it to surface at parse time.

Also fixed: the mean of `heart/u_la` in `resources/3compartment_obs_data.json` was labelled
`u_{AR}`, so it plotted as an aortic-root pressure. It is now `u_{LA}`.

Reading `obs_info` from python: `names_for_plotting` remains as a deprecated alias of
`item_names_for_plotting` and was to be removed in 0.6.0 (deferred -- see 0.6.0's note). Prefer `data_item_names`,
`trace_names_for_plotting` or `item_names_for_plotting`.

## 0.4.1 — 2026-08-19

Three bug fixes, all found by running 0.4.0. Nothing about the API or the packaging changed,
so upgrading is a `pip install -U libcuflynx`.

### Fixed — an mpi4py that is imported but not initialised no longer kills the process

`mpi_utils` treated "`mpi4py.MPI` is in `sys.modules`" as "MPI is open", and read the rank
through it. There is a third state: `MPI4PY_RC_INITIALIZE=0` (or `mpi4py.rc.initialize = False`)
loads the library and skips `MPI_Init`. In that state every routine except `MPI_Initialized` and
`MPI_Finalized` is erroneous, and MPICH and Microsoft MPI both answer by printing

```
Attempting to use an MPI routine before initializing MPI
```

and killing the process — not raising, so the `except Exception` around the call could not help.

`PrimitiveParsers` reads `rank = mpi_utils.rank()` at module scope, so *importing* libcuflynx
was enough to hit it. It killed the CUFLynx v0.4.0 Windows release build twice: PyInstaller
imports every bundled package into one isolated child, mpi4py.futures loaded MPI uninitialised,
and the child then died importing `libcuflynx.solver_wrappers`.

`rank`/`size`/`is_root` and `get_MPI` now ask `mpi_is_live()` first and fall back to the
one-rank answers, which are the right ones for a process whose MPI was never opened. Nothing
changes when MPI is genuinely open, and a rank started by a launcher is left alone — N ranks
each believing they are rank 0 would be worse than the abort.

### Fixed — reading a constant back from a Myokit run raised KeyError

`get_results('component/some_constant')` on the `CVODE_myokit` backend raised
`KeyError: 'component.some_constant'` (issue #453). `_make_log` deliberately leaves constants
out of the log — Myokit cannot log something that never varies — while `_resolve_name`
classifies a constant as a `"var"`, like every other non-state. So the read indexed a log that
was never going to contain it.

The arm that answers correctly was already two lines below and simply unreachable while a log
existed: for a `"var"`, evaluate the variable. It now falls through to it.

### Fixed — an unsupported `model_type` says so, instead of failing several frames later

Calibrating a `model_type` that parameter identification cannot run — `cpp` is the case that
gets there by being *valid*, a real model type for generation that neither `param_id` nor
`solver_wrappers` can simulate — surfaced as
`AttributeError: 'CVS0DParamID' object has no attribute 'param_id'`, from inside
`EmulatorTrainer.init_from_dict` (CUFLynx #270). `__init__` built `self.param_id` only for the
supported types and `set_output_dir` then dereferenced it unconditionally, so the failure named
an internal attribute rather than the setting the user chose.

`CVS0DParamID` now checks `model_type` against `PARAM_ID_MODEL_TYPES` up front and says which
part is missing, quoting the list it was checked against.

## 0.4.0 — 2026-08-18

The release that makes the project installable: `pip install libcuflynx` now gives you
generation, simulation and calibration from any directory, with no checkout and nothing to put
on `sys.path`. The distribution is named `libcuflynx` and every module moved under the
`libcuflynx` namespace.

### Breaking — the flat import names are deprecated, and go away in 0.5.0

`import parsers`, `from param_id.paramID import CVS0DParamID` and the rest of the flat names
still work in 0.4.0: each is a shim that emits one `DeprecationWarning` and then hands back the
real `libcuflynx.*` package — the *same* module object, so `isinstance` checks and
monkeypatching against classes reached through the old name are unaffected. **They are removed
in 0.5.0**, which is one full release of overlap. Migrate by prefixing the import:

```python
from param_id.paramID import CVS0DParamID            # 0.4.0: warns
from libcuflynx.param_id.paramID import CVS0DParamID  # do this instead
```

### Added — a console command per pipeline stage

Every stage now has a command that setuptools puts on `PATH`, so nothing has to know where the
package was installed:

| Command | Stage |
|---|---|
| `cuflynx-generate` | generate a model from the CSV arrays |
| `cuflynx-param-id` | generate + calibrate (`mpiexec -n N` for parallel) |
| `cuflynx-sequential-param-id` | staged calibration — declared, not yet implemented |
| `cuflynx-sensitivity` | Sobol sensitivity analysis |
| `cuflynx-identifiability` | Laplace / profile-likelihood identifiability |
| `cuflynx-train-emulator` | train a surrogate of the obs features |
| `cuflynx-plot` | plot calibration results |

Each takes `--help` and no options beyond the optional `True|False` the two generation
launchers pass; the configuration is still `user_run_files/user_inputs.yaml`.
`user_run_files/*.sh` invoke these commands rather than `${python_path}
../src/libcuflynx/scripts/<file>.py`, which stopped being a real path the moment libcuflynx
was installed anywhere but a checkout — **so `pip install -e .` (or `pip install libcuflynx`)
is now a prerequisite for every launcher**, and `cuflynx_entry_point.sh` says so, before
`mpiexec` is reached, rather than letting rank 3 raise an ImportError an hour into a queue.
Set `CUFLYNX_PYTHON` to run a stage under a specific interpreter without putting its `bin/`
on `PATH`. Three utilities without a console command —
`read_and_insert_parameters.sh`, `run_multiple_param_id.sh`, `run_module_generator.sh` — go
through `python -m libcuflynx.scripts.<module>` instead.

### Added — `CUFLYNX_USER_DIR`, and nothing is written inside the package

A dozen modules used to compute "the repo root" from their own location, which resolves
inside `site-packages` once installed — a meaningless place to look for a user's model
inputs, and a writable one, so per-run artefacts were scattered through the installed package
(#431). Inputs and outputs now default under a *user directory*: `$CUFLYNX_USER_DIR` if set,
otherwise the checkout being run from if this is one, otherwise the current working
directory. `resources_dir`, `generated_models_dir`, `param_id_output_dir` and
`external_modules_dir` in `user_inputs.yaml` still override individually. The CellML module
library and the other non-Python files ship as *package data* and are located with
`importlib.resources` (#432).

### Changed — the heavy dependencies are extras

A default `pip install libcuflynx` brings what a generate + simulate + calibrate run needs
and nothing else (~540 MB of site-packages). The rest are extras, each named by the error you
get when it is missing (#435):

| Extra | Brings | Why it is optional |
|---|---|---|
| `[mpi]` | mpi4py, schwimmbad | only 5 MB, but it compiles against a system MPI at install time — the commonest `pip install` failure on macOS and Windows. A serial run needs none of it. |
| `[casadi]` | casadi | 221 MB; only `model_type: casadi_python`, `solver: casadi_integrator` and symbolic-adjoint AD use it |
| `[uq]` | pymc, arviz | 65 MB and pytensor builds C extensions; the built-in emcee sampler needs neither |
| `[emulation]` | autoemulate | ~750 MB of torch/gpytorch/lightgbm, and requires Python >=3.10,<3.13 |
| `[cpp]` | *(nothing)* | `model_type: cpp` needs a toolchain, not a Python package |
| `[all]` | every runtime extra | inherits `[emulation]`'s narrower Python range |

`requires-python` is `>=3.9` — the floor `importlib.resources.files` actually needs. It
previously claimed `>=3.7`, on which `pip install` succeeded and the first generator import
then failed.

### Docs — every documented import is now `libcuflynx.`

The tutorial (`tutorial/docs/`, published at
<https://physiomelinks.github.io/circulatory_autogen/>), the interactive notebooks, the README
and the shipped `example_format_obs_data_json_file.py` all import from the `libcuflynx`
namespace, install with `pip install libcuflynx`, and no longer put anything on the import path.
The API reference's mkdocstrings identifiers moved with them
(`::: libcuflynx.param_id.paramID.CVS0DParamID`). The README carries the measured install sizes
per extra, and says in as many words that the repository is `circulatory_autogen` while the
package is `libcuflynx` — cite the former, `pip install` the latter.

### Renamed — `model_type: cellml_only` is now `model_type: cellml`

The `_only` distinguished it from nothing. `cellml` is the default `model_type`, so this is the
most-read name in `user_inputs.yaml`. **The old spelling still works**: it is what every config
written before this release says — including the dated copies `save_dated_user_inputs` archives
beside every run — so `cellml_only` is translated with a warning naming the replacement, and
will be removed in a later release. `SOLVER_SCHEMA` advertises `cellml` only, so a tool building
its menus from the schema writes the current name into new configs.

### Changed — `cellml` defaults to `CVODE_myokit`

A config that omits `solver` used to be routed to `CVODE_opencor`, the one backend a pip
install cannot provide (OpenCOR's `opencor` module is not on PyPI). The default is now
`CVODE_myokit`, which is a drop-in replacement: same CellML model, same CVODE integrator, no
OpenCOR. `solver: CVODE_opencor` is unchanged and still works inside an OpenCOR install; asking
for it anywhere else now fails with a message naming `CVODE_myokit` rather than a traceback.

### Breaking — action required if you edited `funcs_user/*_funcs_user.py`

**The built-in cost, operation and modifier functions moved into the package** (issue #433).

| Was | Is now |
|---|---|
| `funcs_user/cost_funcs_user.py` | `libcuflynx.funcs.cost_funcs_user` |
| `funcs_user/operation_funcs_user.py` | `libcuflynx.funcs.operation_funcs_user` |
| `funcs_user/modifier_funcs_user.py` | `libcuflynx.funcs.modifier_funcs_user` |

They were library code living outside the package and imported by bare module name
(`import cost_funcs_user`), which only resolved because CA appended the repo's `funcs_user/`
directory to `sys.path`. That cannot work from an installed package, and a library must not
ask its users to edit files inside it.

**If you added your own cost / operation / modifier function by editing one of those files in
place, it will silently stop being registered** — the registry now reads the package copy, and
your edited file is no longer loaded at all. Move your functions into a file of your own and
name it in `user_run_files/user_inputs.yaml`:

```yaml
cost_funcs_external_path:      funcs_user/my_costs.py
operation_funcs_external_path: funcs_user/my_ops.py
modifier_funcs_external_path:  funcs_user/my_modifiers.py
```

Relative paths like those resolve from the repository root (from the directory of the config
named by `user_inputs_path_override` if you use one, and from `$CUFLYNX_USER_DIR` or the
current directory when libcuflynx is pip-installed with no checkout). Absolute paths are
taken as-is.

Nothing else about your functions has to change: the external file's top-level functions are
merged into the *same* registry as the built-ins, with `@is_MLE` / `@cost_combiner` /
`@differentiable` / `@series_to_constant` / `@modifier_func` intact and reported by
`cost_func_metadata()` and `param_modifiers()`; a function reusing a built-in name overrides
it. This mechanism is not new (issues #303, #383) — it is now the only supported way to add
your own.

Templates to copy: `funcs_user/cost_funcs_example.py`, `funcs_user/operation_funcs_example.py`,
`funcs_user/modifier_funcs_example.py`. See `funcs_user/README.md`.

Imports of the *shipped* functions change accordingly — `from funcs_user.cost_funcs_user import
cost_func_metadata` becomes `from libcuflynx.funcs.cost_funcs_user import cost_func_metadata`.
For external funcs files, the old bare-name imports (`from cost_funcs_user import is_MLE`)
still work: CA aliases the three legacy module names onto the package modules when it loads an
external file. New files should import `from libcuflynx.funcs.cost_funcs_user import is_MLE`.

`funcs_user/` itself stays, and is now purely yours: the three templates above, plus the
unrelated `model_type: external_python` examples (`example_model_scipy/`,
`example_model_external/`, `heat_fenics/`).
