# Emulators

An **emulator** is one kind of [surrogate](surrogates.md): a fast statistical stand-in for your
model. Circulatory Autogen
fits one that maps the parameters in your `params_for_id.json` to the **scalar features** of your
`obs_data.json` data items — the same numbers the cost function is computed from. Once it is
trained, calibration, sensitivity analysis, UQ/MCMC and identifiability analysis can all evaluate
the emulator instead of running the solver.

!!! warning "The training runs are paid up front"
    Training costs `num_train_samples` simulations. That is only worth it when the downstream use
    is much larger:

    * **Sobol sensitivity analysis** — `num_samples × (2M + 2)` model evaluations. Worth it.
    * **MCMC / UQ** — tens of thousands of evaluations. Worth it.
    * **Identifiability analysis** — a Hessian's worth per parameter pair. Usually worth it.
    * **A single genetic-algorithm calibration** — often *cheaper run directly*. Not worth it.

!!! note "Scope: scalar features, not waveforms"
    The emulator predicts each data item's value **after** its `operation` (`max`, `mean`,
    `max_minus_min`, …). It does not produce simulated traces, so `data_type: series` and
    `frequency` observables, prediction traces and output plots are not available in emulator
    mode — CA refuses them explicitly rather than returning something that looks plausible.
    Emulating full time series is a planned follow-up. Prediction items that reduce to a scalar
    can be emulated: see [Prediction features](#prediction-features).

## Installation

The emulator backend is [autoemulate](https://pypi.org/project/autoemulate/), an optional
dependency (it pulls in torch, gpytorch and lightgbm — about 750 MB — and needs Python ≥3.10,
<3.13):

```bash
pip install "libcuflynx[emulation]"
```

Everything else in CA works without it; only `do_emulation` / `use_emulator` need it. CA never
imports autoemulate unless one of those flags is set — it checks whether the package exists
without loading it, so a normal run does not pay torch's import time.

!!! tip "Two installation gotchas"
    **Pin a CPU torch.** Left alone, pip installs the CUDA build and its ~2.5 GB of `nvidia-*`
    wheels. On a machine without a GPU:

    ```bash
    pip install torch==2.12.1+cpu --index-url https://download.pytorch.org/whl/cpu
    pip install "autoemulate>=2.1,<3" --extra-index-url https://download.pytorch.org/whl/cpu
    ```

    **autoemulate 2.1.2 cannot sit alongside torch ≥ 2.13.** Its `harmonic` dependency pins
    `setuptools==68.0.0` while torch 2.13 requires `setuptools>=77.0.3`, so pip reports
    `ResolutionImpossible`. Pinning torch to 2.12.x (as above) resolves it. Without a pin, pip
    silently backtracks through several 500 MB torch wheels looking for a combination that works.

## Configuration

Two independent flags, because emulation has two steps:

```yaml
do_emulation: false   # train an emulator against the solver named by `solver`
use_emulator: false   # make the analyses evaluate the trained emulator
```

`solver:` keeps meaning the **truth solver** — the one the emulator is trained against, and the
one you compare it with. That is deliberate: switching to an emulator should not lose track of
what it is approximating.

```yaml
emulator_settings:
  # emulator_dir:            # default <param_id_output_dir>/emulators/<file_prefix>_<obs_prefix>
  models: default            # 'default', 'all', or a comma-separated list of emulator names
  num_train_samples: 128     # simulations run to build the training set
  reuse_samples: false       # refit the samples a previous run saved, instead of simulating
  sample_type: sobol         # sobol | latin_hypercube | random
  log_scale_params: false    # space the design logarithmically (needs every min > 0)
  random_seed: 0
  test_fraction: 0.2         # held out and never trained on -- what R2/RMSE are measured on
  n_splits: 5                # autoemulate cross-validation folds
  n_iter: 10                 # hyper-parameter settings sampled per emulator
  min_r2: 0.9                # refuse to USE an emulator worse than this
  out_of_bounds: error       # error | warn | clip
  fd_rel_step: 1.0e-3        # step for the finite-difference gradient over the emulator
  include_prediction_items: false  # also emulate prediction items that have an operation
  check_obs_data_coverage: true    # chained: check emulator_ranges cover the resources_dir obs_data first
  check_start_states: true         # chained: check each start state against what training saw
  end_state_rtol: 0.001            # chained: drift allowed for end_states "start" (fraction of spread)
```

The available `models` names come from the installed autoemulate and are discoverable in code:

```python
from libcuflynx.emulators.emulator_trainer import emulator_model_names
print(emulator_model_names())   # GaussianProcessRBF, RadialBasisFunctions, LightGBM, ...
```

## Training

```bash
cd user_run_files
./run_emulator_training.sh 8      # 8 MPI processes
```

The design points are spread across MPI ranks, each runs the real solver, and rank 0 fits and
saves the emulator. The script prints the held-out R² per observable:

```
[emulator] training on 64 samples across 8 rank(s)
[emulator] saved to .../emulators/Simple_ODE_Benchmark_Simple_ODE_Benchmark_obs_data
    held-out R2   1.0000   x_{SS} (steady_state_avg benchmark/x)
    held-out R2   1.0000   y_{SS} (steady_state_avg benchmark/y)
```

**Read those numbers before using it.** They are the only thing standing between you and a set
of Sobol indices for a model you did not simulate.

!!! warning "How good an emulator you can get depends on the parameter box"
    Difficulty grows with the width of the `params_for_id` ranges, the number of parameters and
    how rough the feature is. Two worked examples from this repo, at opposite ends:

    * **`Simple_ODE_Benchmark`** — steady states of `dx/dt = -x + p`, `dy/dt = -3y + q`, i.e. a
      smooth monotone response. 64 Sobol samples give held-out R² of **0.99999** and **0.99997**.
      This is what a well-posed emulation problem looks like.
    * **`Lotka_Volterra`** — `max` of each state over the *full* declared ranges (`alpha` 0.1–7,
      `gamma` 0.1–10, the response spanning 20–3900). A 128-sample Gaussian process manages only
      about **0.2 and 0.5**, and 256 samples does not reliably improve it: `max` of an
      oscillation whose period shifts sharply with the parameters is close to discontinuous.

    If your R² is poor, the useful moves are, in order: narrow the parameter ranges to the
    region you actually care about; add samples; set `log_scale_params: true` when a bound spans
    decades; try `models: all`; and consider whether the feature is a smooth function of the
    parameters at all. What you should *not* do is lower `min_r2` to make the run proceed.

The saved directory contains:

| File | What it is |
|---|---|
| `emulator.joblib` | the fitted emulator |
| `emulator_metadata.json` | per-feature R², RMSE, MAE, bias, max abs error and nRMSE; the training box; the design; provenance |
| `training_data.npz` | the design and its simulated targets, so it can be refitted or extended without re-simulating |
| `emulator_validation.npz` | the held-out points: `theta`, the simulator's `y_true` and the emulator's `y_pred`, in real units |

### Trying another emulator without re-running the simulations

Training is two costs: the `num_train_samples` runs of your model — minutes to hours, and the
whole reason emulators exist — and the fit, which takes seconds. `training_data.npz` above is
what makes the second one repeatable on its own:

```yaml
emulator_settings:
  reuse_samples: true        # refit what emulator_dir already holds; run no new simulations
  models: all                # ... with a different emulator,
  test_fraction: 0.3         # ... or a different split, n_iter, n_splits, min_r2, random_seed
```

```bash
./run_emulator_training.sh 1    # one rank is enough: there is nothing left to parallelise
```

The result is an ordinary emulator bundle, written over the same directory, and its metadata
records `design.reused_samples: true` so the provenance never claims simulations that run did
not perform.

!!! warning "What it does *not* do"
    * It runs **no simulations**, so `num_train_samples`, `sample_type` and `log_scale_params`
      are ignored — the saved design is what gets fitted, however many points it holds. If your
      `num_train_samples` disagrees with what was saved, CA prints the number it is really
      using rather than letting the requested one stand.
    * It needs a previous training run in `emulator_dir`. The first run has to have
      `reuse_samples: false`; that is the run that pays for the simulations.
    * `random_seed` still applies — it seeds the fit and the train/test split — so re-fitting
      with a different seed is a meaningful thing to do.
    * Samples belong to one problem. If the parameter bounds, `obs_data.json`, protocol or the
      model file have changed since they were simulated, CA **refuses** rather than refitting
      them: retrain with `reuse_samples: false` instead. Reusing them would produce an emulator
      that is confidently wrong about a study it was never trained for.

### Analysing the error

The statistics say how wrong the emulator is on average; the held-out points say
**where**, which is what decides whether the region you care about is one of the good
ones. Both are read through the bundle:

```python
from libcuflynx.emulators.emulator_bundle import EmulatorBundle
bundle = EmulatorBundle.load(emulator_dir)

for row in bundle.error_stats():
    print(row['label'], row['r2'], row['bias'], row['nrmse'])

points = bundle.error_points()      # None if the bundle predates this
# points['y_pred'] vs points['y_true']  -> parity plot
# points['residual'] vs points['theta'] -> where in the space it goes wrong
```

`residual` is **prediction minus truth**, fixed here so every consumer agrees on
the sign: positive means the emulator reads high. Why more than R²:

* **`bias`** — a feature can score a good R² and still read systematically high,
  which shifts every downstream cost rather than just adding noise to it.
* **`nrmse`** — RMSE in one feature's units says nothing against another's, so it
  is the only one of these that can rank features against each other.
* **`max_abs_error`** — an emulator that is good almost everywhere still misleads
  a calibration that walks through the one place it is not.

These points are free: training already paid to simulate them and then deliberately
did not fit to them.

## Using it

Set `use_emulator: true` and run any of the usual scripts unchanged:

```bash
./run_param_id.sh 4
./run_sensitivity_analysis.sh 4
./run_identifiability_analysis.sh
```

Nothing else in the configuration changes. To sanity-check a result, run the same analysis with
`use_emulator: false` and compare — that is what keeping `solver:` meaningful is for.

On an emulator, the genetic algorithm and CMA-ES predict each generation, and emcee and zeus
each step's walkers, in one emulator call on rank 0: one prediction of a whole population costs
about what one point does. The other ranks wait during those calls, so a calibration on an
emulator gains nothing from more than one rank.

## Prediction features

With `include_prediction_items: true`, the emulator is also trained on the `prediction_items`
that have an `operation` (see
[Prediction items as scalar features](parameter-identification.md#prediction-items-as-scalar-features)).
This is for a sensitivity analysis with `sa_options.include_prediction_items: true` on the
emulator.

- **Only scalar prediction items with an operation are included**: `data_type: constant`, or
  no data and a reducing operation such as `max`. Series items are never included. The others are skipped, with a warning that names them. An operation that returns
  more than one number is an error.
- They are the last emulator outputs, after the data_item features, named by `data_item_name`.
  The bundle lists them in `emulator_metadata.json` as `prediction_feature_labels`, and
  `EmulatorBundle.prediction_feature_labels` / `data_feature_labels` split `feature_labels`.
- The fingerprint gains a separate `prediction_sha256` covering them. `inputs_sha256` does not
  change, so an emulator trained without the option has the same fingerprint as before.
- A **calibration** (or UQ, or IA) on this emulator still fits only the data_item features. It
  does not check the prediction features, so editing a prediction item does not make the
  emulator stale for calibration, and a poorly emulated prediction feature does not stop it.
- An SA with `include_prediction_items: true` checks both: the same prediction items as at
  training (otherwise stale), and their held-out R² against `min_r2`. On an emulator trained
  without the option it stops, saying to retrain with
  `emulator_settings.include_prediction_items: true`.

## Chained emulators: one per sub-experiment type

The emulator above is trained for **one protocol**: θ → every feature of that protocol. A
different protocol (other input values or timings, or more sub-experiments) needs a new
emulator. When your protocols vary but are built from the same kinds of
sub-experiment, train a **chained emulator** instead: one emulator per *type* of
sub-experiment, joined through the model's states.

* one per **type**: (θ, the type's inputs, its start states) → (its features, its end states)

Each experiment starts from the states after its `pre_time`, which CA gets by running the
model itself (a `pre_time` run is cheap next to training an emulator for it), with
sub-experiment 0's `params_to_change`. Any protocol made of the trained types is then emulated
by running each sub-experiment's emulator in order, from the previous one's end states. One
training serves every protocol of those types: one experiment of many sub-experiments, or many
experiments of a few, with any number of each type in any order, as long as the inputs stay
inside the trained ranges.

### Labelling the types and giving the ranges

Both go in `protocol_info`. A calibration with the model ignores them and runs the exact
`sim_times` and `params_to_change`.

For a model with an input `q` (here `dx/dt = -x + p`, `dy/dt = -3y + q`, calibrating `p`),
stepped up and back down:

```json
"protocol_info": {
  "pre_times": [2.0],
  "sim_times": [[1.0, 2.0, 1.0, 3.0, 1.0]],
  "subexperiment_types": [["baseline", "step", "baseline", "step", "baseline"]],
  "params_to_change": {"benchmark/q": [[1.0, 3.0, 1.0, 5.0, 1.0]]},
  "emulator_ranges": {
    "baseline": {"pre_times": {"min": 1.0, "max": 3.0}},
    "step":     {"sim_times": {"min": 0.5, "max": 3.5},
                 "params_to_change": {"benchmark/q": {"min": 0.0, "max": 6.0}}}
  }
}
```

* `subexperiment_types` has one label per sub-experiment, the same shape as `sim_times`.
* `emulator_ranges` gives, per type, the `{min, max}` ranges training draws from: `sim_times`
  (its sub-experiments' durations, required) and any constant `params_to_change` value. A
  value without a range keeps the protocol's value and must be the same in every
  sub-experiment of its type. A `pre_times` range on a type that starts experiments varies the
  training's `pre_time`; it is not an emulator input, as `pre_time` is run on the model.
* Sub-experiment 0 of each experiment gives its `params_to_change` as numbers (they are what
  `pre_time` runs with), not a trace or shape.

#### Shaped inputs

An input given as a `protocol_shapes` shape (a pulse, a step) is ranged field by field. A
type whose sub-experiments each start with a pulse of `q`, of drawn height and length,
followed by the response:

```json
"protocol_info": {
  "pre_times": [2.0],
  "sim_times": [[1.0, 3.0, 2.5]],
  "subexperiment_types": [["rest", "pulse", "pulse"]],
  "params_to_change": {"benchmark/q": [[0.0, "q1", "q2"]],
                       "benchmark/r": [[0.0, "r1", "r2"]]},
  "protocol_shapes": {
    "q1": {"events": [{"level": 2.0, "start": 0, "length": 0.5}]},
    "q2": {"events": [{"level": 4.0, "start": 0, "length": 0.8}]},
    "r1": {"events": [{"level": 1.0, "start": 0, "length": 0.5}]},
    "r2": {"events": [{"level": 1.0, "start": 0, "length": 0.8}]}
  },
  "emulator_ranges": {
    "pulse": {
      "sim_times": {"min": 0.5, "max": 4.0},
      "inputs": {"pulse_length": {"min": 0.1, "max": 1.0}},
      "params_to_change": {
        "benchmark/q": {"shape": {"level": {"min": 0.0, "max": 6.0},
                                  "length": "pulse_length"}},
        "benchmark/r": {"shape": {"length": "pulse_length"}}
      }
    }
  },
  "emulator_types": {"rest": {"start_states": false, "end_states": "start"}}
}
```

* `{"shape": {field: range}}` draws that field of a one-event shape (`level`, `start`,
  `length`, `period`, `baseline`) or a ramp (`from`, `to`). Fields not named keep the
  protocol's values, the same in every sub-experiment of the type.
* `inputs` are values drawn once per sub-experiment and shared: a field given an input's name
  instead of a range takes that input's value, so `q` and `r` above always have the same
  length. Each input must be used by a field.
* Each drawn shape is run as a trace for that sub-experiment; the emulator's inputs are the
  drawn fields and `inputs` (`benchmark/q.level`, `pulse_length`, `sim_times`). In a
  calibration the same values are read from the obs_data's shapes, which must have the form
  training drew (one event, the same unranged fields, one value per input).

#### Per-type state settings

`emulator_types` sets, per type:

* `start_states` (default true): false leaves the start states out of the type's inputs.
  Such a type can only start experiments, where its start state is the `pre_time` state,
  which θ and its inputs already decide.
* `end_states`: `"emulated"` (default) learns them; `"start"` passes the start states on
  unchanged, for a type that stays at steady state. Training checks that every such
  sub-experiment ends within `emulator_settings.end_state_rtol` (default 0.001, i.e. 0.1%) of
  each state's spread of where it started, and refuses otherwise. The drift it allows is
  carried into the next sub-experiment as an error, so keep it below what an emulator of
  the end states would get wrong. A type with `"start"` and no features is not fitted at all.
* A type's **features** are the distinct `operation` / `operands` / `operation_kwargs` of the
  data items on sub-experiments of that type; their measured `value`s are not used in
  training. Each feature is computed within its own sub-experiment, so define a feature the
  same way in every sub-experiment of a type (for example a window in seconds from the start
  of the sub-experiment rather than a fraction of it), and not from another data item.
* A feature on the `time` operand (`first_peak_time`, a time of maximum) is learned from the
  start of its sub-experiment and put back on the calibration's clock when used. Training
  checks that each such feature moves with the start time; one that neither moves with it nor
  stays the same is refused.

### Training

Train as for any emulator, with this obs_data as `param_id_obs_path`. A protocol with
`subexperiment_types` trains a chained emulator; nothing else is needed. Each of the
`num_train_samples` **realizations** draws θ from the `params_for_id` box and every ranged
value from `emulator_ranges`, and runs the whole protocol through the model once. Every
sub-experiment of it is one training sample for its type, with the start states the model
actually reached, so the states need no ranges. Longer training protocols give more samples
per realization.

Before the first simulation, training checks that `emulator_ranges` cover the values in
every obs_data under `resources_dir` (the default resources directory when none is given): in
each sub-experiment of a type with ranges, its `sim_times`, each ranged `params_to_change`
value or shape field and each `inputs` value, and each experiment's `pre_times` value when its
first type has a `pre_times` range. When a
value is outside, training stops and lists the files and sub-experiments, so a range can be
widened before the simulations are paid for:

```
1 of the 21 obs_data file(s) in resources have values outside emulator_ranges, ...:
  obs_data/protocol_7/obs_cal03.json:
    [0][12] step: sim_times 4.0 outside 0.5-3.5
```

Only ranged values are checked: types without ranges, values without a range, obs_data with
none of the ranged types, and the training obs_data itself are left alone. Set
`emulator_settings.check_obs_data_coverage: false` to train without the check.

`test_fraction` holds out whole realizations. Each emulator is scored on them, and they are
run through the chain from the *predicted* states (**chain validation**), so the error that
builds up along a chain is measured too:

```
[emulator] chain validation on 8 held-out realization(s) (0 step(s) started outside the training states):
    R2   <r2>   step: mean(benchmark/x)
    R2   <r2>   step: max(benchmark/y)
```

The folder holds `chained_emulator.json` (types, features, ranges, the chain validation
report), `types/<n>_<type>/` (ordinary emulators, each with its own held-out
scores) and `chain_validation.npz` (every held-out point: realization, experiment, position
in the chain, type, feature, true and predicted value). Keep it in its own `emulator_dir`:
neither kind of emulator is written into a folder holding the other.

!!! warning "Which states a chain carries well"
    A type emulator learns the end states from the start states, and the next one starts from
    those predictions. That works for states that move smoothly with the inputs and settle.
    It works badly for:

    * **oscillating states** (a beating heart, a pacing cell): the end state depends on where
      in a cycle a sub-experiment stops, which swings once per cycle as the duration or period
      changes. Keep the boundaries at the same phase: durations in whole cycles, at a fixed
      period.
    * **switching states** (a valve open or closed): mostly at one value at a boundary,
      occasionally at another. A small prediction error then puts the next emulator where
      training never was.
    * **states that count time** (a cycle clock, a running integral): they grow with the
      protocol's length, so a longer calibration protocol takes them outside training.

    A state that does not vary in training at all is held constant and not carried.
    Training prints, per emulator, the worst feature's held-out R² and the worst end state's
    error as a fraction of that state's range; a single-step feature R² close to 1 with a
    poor chain-validation R² points at the states.

### Calibrating with it

Label the calibration's obs_data with the same types, and set `use_emulator: true` with
`emulator_dir` pointing at the chained emulator. The calibration's protocol need not be the
training protocol: any order and number of the trained types will do. Before the first
evaluation CA checks it and refuses, naming the sub-experiment or data item, when

* a sub-experiment is untyped or of a type that was not trained,
* a type trained without start states is anywhere but the start of an experiment,
* sub-experiment 0 of an experiment uses a trace or shape,
* a value without a range (a `sim_times` value, a `params_to_change` value or shape) differs
  from training, a shape does not have the form training drew, or `params_to_change` names a
  parameter training never set or misses one it did,
* a data item's definition is not one of its type's features,
* the chain-validation R² of a feature it reads is below `min_r2`.

Each experiment's start states come from a `pre_time` run of the model (the `solver` named in
`user_inputs`), once per distinct `pre_time` and sub-experiment-0 values for each θ.

Calibration (param id) and MCMC use a chained emulator. Sobol sensitivity analysis and the
other uses need a whole-protocol emulator for now, and refuse a chained one.

## When CA refuses

An unvalidated emulator does not fail loudly; it returns plausible wrong numbers, and every
downstream index, cost and posterior inherits the error with nothing to show for it. So CA
refuses rather than proceeding quietly:

| Situation | What happens |
|---|---|
| Worst held-out R² below `min_r2` | refused at setup, naming the observable and its R² |
| A parameter outside the training box | refused (or warns/clips, per `out_of_bounds`) |
| Parameter bounds, observables, operations, protocol or the model file changed since training (for a chained emulator: the parameters, their bounds or the model) | refused as **stale** — retrain |
| A `series` or `frequency` data item | refused: the emulator predicts scalars only |
| `sa_options.include_prediction_items` on an emulator trained without `include_prediction_items`, or for other prediction items | refused — retrain with `emulator_settings.include_prediction_items: true` |
| `reuse_samples: true` with no previous emulator, or one saved without its samples | refused, naming the directory it looked in — train once without the setting first |
| `reuse_samples: true` after the bounds, obs_data, protocol or model changed | refused as **stale** — retrain with `reuse_samples: false` |
| `autoemulate` not installed | refused, naming the install command |
| A chained emulator: an untyped or untrained sub-experiment, a fixed value that differs from training, a data item that is not one of its type's features, or a chain-validation R² below `min_r2` | refused at setup, naming the sub-experiment or data item ([Chained emulators](#calibrating-with-it)) |
| Training a chained emulator when an obs_data in `resources_dir` has a value outside `emulator_ranges` | refused before the training simulations, listing the files and sub-experiments (`check_obs_data_coverage: false` turns it off) |
| A chained emulator given a start state outside what training reached for that type (plus 10% of the state's spread over all of training) | refused (or warns/clips, per `out_of_bounds`), naming the type and the state; `check_start_states: false` passes start states through unchecked. A start state that was constant over a type's training is held at that value when it is inside the bounds |
| A folder holding both a chained and a whole-protocol emulator | refused: keep each in its own `emulator_dir` |

An emulator is an interpolant. Outside the box it was trained in it is an extrapolation with no
error estimate at all, which is why `out_of_bounds: error` is the default.

## If saving fails: `model_serialiser`

Training pays for every simulation *before* it writes anything, so a model that cannot be
pickled costs the whole run rather than just the save. Some fitted emulators hold an
uninitialised C-extension descriptor that `pickle` cannot take apart, and the run ends with:

```
TypeError: cannot pickle '_abc._abc_data' object
```

`emulator_settings.model_serialiser` decides which container is used:

| Value | Behaviour |
|---|---|
| `auto` (default) | joblib, then cloudpickle, then dill, until one works — with a warning saying which |
| `joblib` | joblib only — fail rather than switch container |
| `cloudpickle` | cloudpickle only |
| `dill` | dill only |

**None of the three is a superset of the others**, which is why `auto` falls back in order
rather than simply preferring the most capable one. Measured against autoemulate 2.1.2:

| | an object pickle cannot name | a torch-backed emulator |
|---|---|---|
| joblib | fails | works |
| cloudpickle | works | works |
| dill | works | **fails** (a `PyCapsule` it recurses on) |

So joblib stays first — it is what `autoemulate` itself writes and reads — and switching to
dill outright would break the common case to fix the rare one.

Which container wrote a bundle is recorded in `emulator_metadata.json` as `model_serialiser`,
so it reads back without the setting having to be repeated; a bundle written before the
setting existed still loads, because all three are tried. Note that a bundle saved with a
fallback needs that library present wherever it is loaded.

If a training run dies while saving, leave this at `auto` and make sure the fallbacks are
installed (`pip install "libcuflynx[emulation]"` brings them), or name one outright.

### One failure no container can fix

```
PicklingError: Can't pickle sentinel: it's not the same object as typing_extensions.sentinel
```

This one is not about the container, and changing `model_serialiser` will not help — joblib,
cloudpickle and dill all fail identically. A [PEP 661](https://peps.python.org/pep-0661/)
sentinel pickles by *name*: its `__reduce__` returns a string, and pickle stores it as a global,
checking on the way back in that the name still refers to the same object.
`typing_extensions` 4.16.0 ships one where that check cannot pass:

```python
_marker = sentinel("sentinel")     # named "sentinel", bound to _marker
```

`typing_extensions.sentinel` is the *class*, so the identity check fails for any object holding
`_marker`. CA handles it by reducing sentinels to where they actually live rather than to what
they call themselves, so nothing needs configuring — but if you meet this outside CA, the
workaround is `pip install "typing_extensions!=4.16.0"` (4.15.0 is unaffected).

## Gradients

Over an emulator the only gradient source is **finite differences on the emulator itself**. The
analytic arms (CasADi AD, Myokit CVODES FSA, AADC) all differentiate the *real* model, which is
not the function an emulator run is evaluating — using one would mean the optimiser descends a
different function than the cost it reports.

This costs `2M` emulator evaluations per gradient, which is a matrix multiply apiece rather than
`2M` simulations, so gradient-based calibration (`sp_minimize`, `multi_start_sp_minimize`) and
the Laplace identifiability analysis work normally. `do_ad` is turned off automatically, with a
message, when `use_emulator` is set.

## From Python

```python
from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
from libcuflynx.param_id.paramID import CVS0DParamID

inp["do_emulation"] = True
inp["emulator_settings"] = {"num_train_samples": 200, "models": "GaussianProcessRBF"}
bundle = EmulatorTrainer.init_from_dict(inp).train()
print(dict(zip(bundle.feature_labels, bundle.meta["feature_r2"])))

inp["use_emulator"] = True
pid = CVS0DParamID.init_from_dict(inp)   # calibrates against the emulator
```

`EmulatorTrainer.init_from_dict` always builds its engine with `use_emulator` forced off, so
training runs the real solver even when the config asks for an emulator elsewhere.

## Notes

* The training targets are computed through the **same code path as the cost**
  (`libcuflynx.param_id.fd_backend.observable_features`), so the emulator approximates exactly what your
  calibration is fitting rather than a second implementation of it.
* Parameters are mapped to the unit box and features are standardised before fitting. CA
  parameters routinely span a compliance near `1e-9` and a resistance near `1e8`, and autoemulate
  works in float32; the transforms are stored in the bundle and inverted on prediction.
* Modifier and grouped parameters are supported: the emulator is trained on θ — one value per
  `params_for_id` entry — not on the expanded per-parameter values.
* `params_to_change` from your protocol are held at the values they had during training. Change
  the protocol and the emulator is refused as stale.
