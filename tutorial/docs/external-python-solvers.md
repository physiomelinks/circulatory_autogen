# External Python Solvers

Circulatory Autogen can calibrate, sweep and emulate a model it did not generate and does not
integrate. You write a Python class that owns its own time-stepping — a finite-element solver, a
compiled library behind a `ctypes` wrapper, a hand-rolled scheme, anything — drop it in a file,
and CA drives it through the same calibration, sensitivity-analysis and emulator pipelines it
uses for CellML models.

This is `model_type: external_python` with `solver: external`.

!!! note "Running alongside a generated model instead?"
    This page is for a model CA runs on its own, for calibration, sweeps and emulators. To run
    your model **together with** a generated C++ 0D model, exchanging values every step (a
    FEniCS tissue fed by 0D capillaries, say), see
    [Coupling to External Models](external-coupling/index.md).

## Which backend do I want?

There is **one** way to bring your own Python, and this is it. The choice is only between
letting CA build the model for you and writing it yourself:

| | You provide | CA does the time-stepping | Use when |
|---|---|---|---|
| `cellml` | CellML modules and a module array | yes (Myokit / libOpenCOR CVODE) | the model is a network of reusable CellML components |
| `python` | the same, emitted as Python | yes (`scipy.solve_ivp`) | you want CA's generated model in Python |
| **`external_python`** | **a solver class with its own `run()`** | **no — you do** | **the model is code you already have, or an ODE you would rather write directly** |

!!! note "The distinction that matters"
    CA hands over the record grid, asks for a run, and reads named traces back. Everything in
    between is yours. That is the shape a real solver needs — a PDE code has a mesh to build,
    forms to compile, an operator to assemble and a factorisation to reuse, and none of it
    survives being squeezed through a per-step RHS callback — and it costs an ODE almost
    nothing, because "integrate this" is one `solve_ivp` call inside your `run()`.

## The contract

Put a class in a Python file and name it `SIM_HELPER` at module level. CA loads the file by
path and instantiates the class once.

```python
import numpy as np


class MyModel:
    # --- self-description (required) ---------------------------------------------
    parameters = {"heat/k": 0.05, "heat/u_D": 0.25}        # name -> default
    output_names = ["heat/T_p1", "heat/T_p2", "heat/T_p3"]

    # --- required methods --------------------------------------------------------
    def init_solver(self, config):
        """Called once. Do the expensive setup here: mesh, assembly, JIT."""

    def update_times(self, dt, start_time, sim_time, pre_time):
        """Set the record grid. Must be cheap — no re-assembly."""

    def set_param_vals(self, param_dict):
        """A subset of `parameters`. Must not require a re-init."""

    def run(self):
        """Solve the whole grid from the initial condition. Returns True/False."""

    def get_results(self):
        """{output_name: 1D np.ndarray}, on the grid, pre_time samples included."""

    # --- optional ----------------------------------------------------------------
    def get_init_param_vals(self, names): ...
    def reset(self): ...
    def extra_plots(self): ...      # -> list[matplotlib.figure.Figure]
    def close(self): ...


SIM_HELPER = MyModel
```

### `parameters` and `output_names` — literals, not expressions

Both are read **by parsing the file, without importing it**, so that a tool (or a machine with
none of your solver's dependencies installed) can list a model's parameters and outputs. Keep
them plain dict and list literals.

```python
parameters = {"heat/k": 1.0}                    # ✅ readable without importing
parameters = {f"heat/{name}": 1.0 for ...}      # ❌ invisible to the parser
parameters = dict(DEFAULTS)                     # ❌ likewise
```

Names use CA's canonical `component/variable` form, so they line up with the `targets` of
`params_for_id.json` and with the `operands` in `obs_data.json` without
any translation.

### `init_solver(config)`

Called once, before anything else. This is where the cost goes: build the mesh, compile the
forms, factorise what can be factorised, locate your probes.

`config` carries:

| key | meaning |
|---|---|
| `dt` | output sampling step |
| `sim_time` | logged simulation duration |
| `pre_time` | unlogged spin-up duration |
| `start_time` | time of the first sample |
| `solver_info` | the `solver_info` block from `user_inputs.yaml` |

`solver_info.get('user_config')` is a free-form dict, untouched by CA, that carries whatever
your solver needs — a mesh resolution, a tolerance, a path to a data file.

```python
def init_solver(self, config):
    user_config = (config.get('solver_info') or {}).get('user_config') or {}
    nx = int(user_config.get('nx', 16))
    ...
```

### `update_times(dt, start_time, sim_time, pre_time)`

Sets the **record grid**, and nothing else. CA may call it many times over a run, so it must be
cheap — no re-meshing, no re-assembly, no recompilation.

After it, `run()` must produce samples at `start_time + i*dt` for `i` in `0..N`, where

```python
from libcuflynx.utilities.step_count import step_count

N = step_count(pre_time, dt) + step_count(sim_time, dt)
```

Compute `N` with `step_count`, the function CA counts with, not with `int(sim_time/dt)` or
`np.arange`: `int(0.29/0.01)` is 28 because of rounding, where CA expects 29 steps, and a result
of any other length is an error.

!!! tip
    If a quantity like `dt` appears inside a compiled expression (a UFL form, a generated
    kernel), store it as a mutable constant that the expression already references. Then
    `update_times` is one array write instead of a round trip through the compiler.

### `set_param_vals(param_dict)`

Receives a **subset** of `parameters` — whatever the calibration is currently varying — and must
not require a re-init. A calibration calls this thousands of times on one instance; if each call
had to rebuild the model, the run would be dominated by setup.

Reject unknown names loudly. A typo in `params_for_id.json` that is silently ignored produces a
calibration that reports success and has fitted nothing.

### `run()`

Solves the whole grid **from the initial condition**, and is repeatable: two calls with the same
parameters must give the same trace. This is the rule most often broken by accident — a solver
that carries its final state into the next call makes sample 500's cost depend on sample 499's
parameters, which shows up as a calibration that "almost works" and never converges.

Return `True` on success and `False` if the solve diverged or produced non-finite values. `False`
is not an error: CA drops that sample and carries on, which is exactly what you want when an
optimiser wanders into a corner of parameter space where your scheme is unstable.

### `get_results()`

Returns `{output_name: 1D np.ndarray}` — one array per name in `output_names`, each of length
`N + 1`, on the record grid. **Include the `pre_time` samples**; CA discards the leading
`step_count(pre_time, dt)` of them itself.

### The optional four

* **`get_init_param_vals(names)`** — the defaults for the named parameters. CA falls back to the
  `parameters` dict when you do not implement it.
* **`reset()`** — return to the initial state. Useful to call from your own `run()`.
* **`extra_plots()`** — a list of `matplotlib.figure.Figure` objects: fields, meshes, convergence
  histories, anything CA cannot know how to draw. CA collects them alongside its own plots, and
  the CUFLynx GUI surfaces them as extra tabs on the run. Build them with
  `matplotlib.figure.Figure` directly rather than `pyplot` — no global state, no backend to
  configure, safe on a headless node.
* **`close()`** — release whatever needs releasing. Called when CA is done with the instance.

## `user_inputs.yaml`

```yaml
file_prefix: my_model
model_type: external_python
solver: external

# Defaults to funcs_user/{file_prefix}_model.py, so this is only needed when the file
# lives elsewhere. Absolute, or relative to the yaml.
external_model_path: /path/to/my_model.py

# The run window comes from the obs_data's protocol_info, e.g. pre_times: [0.0],
# sim_times: [[2.0]].
param_id_obs_path: /path/to/my_model_obs_data.json
dt: 0.02

# Anything under user_config reaches init_solver untouched, as
# config['solver_info']['user_config'].
solver_info:
  user_config:
    nx: 16
    tolerance: 1e-8
```

Everything else — `params_for_id`, `obs_data.json`, `param_id_method`, `resources_dir` — works
exactly as it does for a CellML model. See
[Parameter Identification](parameter-identification.md).

### Starting from other values: `external_parameters_file`

`external_parameters_file` names a parameters file, in the nested form of a model's
`<prefix>_parameters.json`, whose values replace the class defaults:

```yaml
# Absolute, or relative as external_model_path is
external_parameters_file: /path/to/heat1d_calibrated_parameters.json
```

```json
{"schema_version": 1,
 "heat": {"k": {"value": 0.25, "units": "", "data_reference": "..."},
          "u_D": {"value": 0.1, "units": "", "data_reference": "..."}}}
```

The values are set on your class right after `init_solver`, and they are the defaults that a
reset returns to. A name your class does not declare in `parameters` is refused. Calibration
workflows use this file to run each step with its values, and write their result in this form.

## Calibration workflows

A [calibration workflow](parameter-identification.md#calibration-workflows) can run an
external model. Name it with `{"external_model_path": ...}`, relative to the workflow file, as the
workflow's `target` and as the `model` of every step that runs one:

```json
{"workflow_name": "heat1d",
 "target": {"external_model_path": "heat1d_model.py"},
 "settings": {"dt": 0.005, "param_id_method": "CMA-ES"},
 "steps": [
   {"id": "boundary", "kind": "set",
    "set": [{"parameter": "heat/u_D", "value": 0.1, "reason": "boundary temperature is measured"}]},
   {"id": "fit-k", "model": {"external_model_path": "heat1d_model.py"},
    "obs_data": "heat1d_obs_data.json", "params_for_id": "heat1d_k_params_for_id.json",
    "fixed_from": ["boundary"]}]}
```

- **The model is never generated.** Each step runs your `.py` with its values in
  `<step>/model/generated_models/<step>/<step>_parameters.json`: your class defaults, with the
  values the step is given (`fixed_from`, `result_from`) over them. CA passes that file as the
  step's `external_parameters_file`.
- **The model is also the target.** Every step that names a model names the same file. A
  `module_map`, `submodule`, `module` or `select` is refused.
- **Parameters keep your names.** In a params_for_id, a `set` step or a sweep, a parameter is
  `component/variable`, as your `parameters` declares it. A name your class does not declare is
  refused before anything runs.
- `model_type` and `solver` are always `external_python` and `external`. `solver_info`'s
  `user_config` still reaches `init_solver`.
- Every step kind works: calibrations (with `store_distribution` and `priors_from`), sensitivity,
  reduction, emulation, identifiability, `set` and sweeps (also `on_target`).
- `--write-calibrated` writes the merged values as `<prefix>_calibrated_parameters.json` beside
  the `.py`. The prefix is the file name without `_model.py`, so `heat1d_model.py` gives
  `heat1d_calibrated_parameters.json`. Run the model from it with `external_parameters_file`.
- `--pack` copies the `.py` with every file beside it, since a model may read data there.

The shipped example `funcs_user/example_model_external/heat1d_calibration_workflow.json`:

1. sets `u_D` by hand;
2. fits `k` with `u_D` held, and samples `k`'s posterior by MCMC;
3. refines `u_D`, with `k`'s posterior as its prior.

```
cuflynx-calibration-workflow funcs_user/example_model_external/heat1d_calibration_workflow.json \
    --output-dir heat1d_run --write-calibrated
```

It recovers `k ≈ 0.25` and `u_D ≈ 0.1` in under a minute. `refine` takes from `fit-k`, which
takes from `boundary`, so its `u_D` and `k` replace theirs.
`tests/test_workflow_external_python.py` runs every step kind on this model.

## The simple case first: an ODE with scipy

`funcs_user/example_model_scipy/` is the smallest thing this contract can be. A damped
oscillator `x'' + c·x' + k·x = 0`, integrated by `scipy.integrate.solve_ivp` inside the class's
own `run()`:

```python
def run(self):
    solution = solve_ivp(self._rhs, (self.t_eval[0], self.t_eval[-1]),
                         y0=_INITIAL_STATE, t_eval=self.t_eval,
                         method=self.method, rtol=self.rtol, atol=self.atol)
    if not solution.success or not np.all(np.isfinite(solution.y)):
        return False
    self._solution = solution
    return True
```

That is the entire cost of owning the time loop for an ODE — the grid is built once in
`update_times`, and `get_results()` slices the trajectory into `{name: array}`. Read this one
first, and copy it.

`funcs_user/example_model_external/` is the next step up: the same contract on a 1D heat equation
with an explicit finite-difference scheme it wrote itself, NumPy only, no external dependencies.

## Walkthrough: a FEniCSx heat solver

`funcs_user/heat_fenics/` is the real one — a [FEniCSx](https://fenicsproject.org/) (dolfinx)
finite-element solver for

```
u_t = k Δu    on the unit square

u(x, 0) = 1                    a uniformly hot plate
u = u_D  on the left edge      calibratable
u = 0    on the other three    fixed
```

backward Euler in time, P1 Lagrange in space, and three point probes read out every step as
`heat/T_p1`, `heat/T_p2`, `heat/T_p3`. Two parameters are exposed for calibration: the
diffusivity `heat/k` and the driven-edge value `heat/u_D`.

Driving one edge and fixing the other three is what makes the three probes independent: p1 is
nearest the driven edge and answers mostly to `u_D`, p3 is furthest and answers mostly to `k`.
(`u_D` defaults to 0.25 rather than 0 for the same reason — at `u_D = 0` every edge is
identical and the structure disappears.)

It is small on purpose — a 16×16 mesh and 100 steps, milliseconds per run once the forms are
compiled — because it is a teaching artefact, not a convergence study.

### 1. Install FEniCSx

dolfinx is a **conda-forge** package. It is not on PyPI, and it is not the legacy `dolfin`.

```bash
conda create -n fenicsx -c conda-forge fenics-dolfinx python=3.11
conda activate fenicsx
```

### 2. Install CA into the same environment

```bash
cd /path/to/circulatory_autogen
pip install -e ".[dev,emulation]"
```

`[dev]` brings pytest, `[emulation]` brings `autoemulate` — needed only if you want to train a
surrogate of the model (see [Emulators](emulators.md)). Drop it otherwise.

### 3. Check it runs

```bash
python funcs_user/heat_fenics/heat_fenics_model.py
```

The example has a `__main__` block that drives the class directly, with no CA involved, and
prints the sample count and the two observable values. A few seconds, including the one-off
form compilation.

!!! note "Tested against dolfinx 0.8.x and 0.9.x"
    The calls most prone to move between dolfinx releases — the function-space constructor, the
    bounding-box tree, the PETSc assembly helpers — are looked up through a small `_resolve`
    helper in the example, which raises a message naming the tested versions instead of an
    `AttributeError` from three frames down. If you are on a newer dolfinx and something raises,
    that message tells you which call moved.

### 4. Point `user_inputs.yaml` at it

```yaml
file_prefix: heat_fenics
model_type: external_python
solver: external
external_model_path: <CA_dir>/funcs_user/heat_fenics/heat_fenics_model.py
resources_dir: <CA_dir>/funcs_user/heat_fenics
param_id_obs_path: <CA_dir>/funcs_user/heat_fenics/heat_fenics_obs_data.json

# The run window comes from the obs_data's protocol_info (pre_times: [0.0],
# sim_times: [[2.0]]). dt is a yaml setting.
dt: 0.02

param_id_method: genetic_algorithm

solver_info:
  user_config:
    nx: 16
```

`resources_dir` is where CA looks for `heat_fenics_params_for_id.json`, which defines the
calibration box:

```json
{
 "version": 1,
 "params": [
  {"targets": ["heat/k"], "min": 0.001, "max": 0.2, "param_type": "const", "name_for_plotting": "k"},
  {"targets": ["heat/u_D"], "min": -0.5, "max": 0.5, "param_type": "const", "name_for_plotting": "u_{D}"}
 ]
}
```

and `heat_fenics_obs_data.json` holds the run window and six scalar targets — the `mean` and the
`min` of each of the three probes, so every probe is scored rather than just the centre one. The
window is its `protocol_info` (`pre_times: [0.0]`, `sim_times: [[2.0]]`), which is where it
belongs: the six values are what *that* window produces, so the two cannot drift apart, and the
CUFLynx GUI reads the window from there rather than from the yaml.

### 5. Calibrate and sweep it

Nothing about the entry points is special-cased for an external model:

```bash
./run_param_id.sh 4               # calibration on 4 MPI ranks
./run_sensitivity_analysis.sh 4   # Sobol indices for k and u_D
```

And a surrogate, if you are heading for MCMC or a large Sobol design:

```yaml
do_emulation: true
emulator_settings:
  num_train_samples: 64
  sample_type: sobol
  models: RadialBasisFunctions
```

## Gotchas worth knowing before you write yours

!!! warning "Build your mesh on `MPI.COMM_SELF`, not `COMM_WORLD`"
    CA parallelises over *independent simulations* — each MPI rank runs its own parameter
    sample. A solver that builds a distributed mesh on `COMM_WORLD` is instead splitting **one**
    problem across the ranks, and it will deadlock the moment two ranks ask for different
    parameters. Each rank must own a complete serial problem.

!!! warning "`run()` must restart from the initial condition"
    See above. Test it: run at parameters A, run at B, run at A again, and assert the first and
    third traces are identical. `tests/test_heat_fenics_example.py` does exactly that.

!!! tip "Pick observables that actually vary"
    The heat example deliberately does *not* use `max(heat/T_p2)`: the centre probe's maximum is
    its initial value, which is 1 for every parameter set. A constant feature contributes nothing
    to the cost and scores `NaN` R² as an emulator target. `min` (the relaxed final value) and
    `mean` both move with the parameters, so that pair is well conditioned.

!!! tip "Give yourself a free correctness check"
    In the heat example, p1 sits nearer the driven left edge than p3, so with `u_D` above the
    fixed edge temperature p1 *must* run warmer — on any mesh, at any step size. One assertion
    covers the probe locating, the assembly and the boundary split at once. Look for an
    inequality your physics guarantees rather than a value your discretisation happens to
    produce.

## See also

* `funcs_user/example_model_scipy/README.md` — the ODE example in detail.
* `funcs_user/heat_fenics/README.md` — the FEniCSx example in detail, including how to
  regenerate its `obs_data.json` values for your own build.
* `funcs_user/example_model_external/` — the dependency-free NumPy version of the same contract.
* `tests/test_scipy_ode_example.py` and `tests/test_heat_fenics_example.py` — smoke,
  physics-sanity, plotting and emulator round-trip tests you can copy for your own model.
* [Parameter Identification](parameter-identification.md) and
  [Sensitivity Analysis](sensitivity-analysis.md) — the pipelines this backend plugs into.
* [Emulators](emulators.md) — when a surrogate of your solver is worth
  training.
