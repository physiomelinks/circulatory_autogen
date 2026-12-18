# AADC backend: the `vbdf` gradient strategy (aadc-ode ≥ 0.15)

This adds a `gradient_strategy` to the `semi_implicit_signed` AADC method, `'vbdf'`,
that computes cost and gradient through aadc-ode's **variable-order (1–5),
variable-step BDF** (`VbdfIntegrator`) instead of the fixed-step, frozen-diagonal
kernel loop of the `'kernel'` strategy.

> **Availability.** It needs aadc-ode **0.15 or newer**, and the `[aadc]` extra requires
> **0.16.3** (`pip install aadc aadc-ode`, aadc core 2.41): before 0.16.3, a solve whose stored
> Newton LUs exceeded `max_lu_bytes` (default 1 GiB) got a different forward solution and gradient. The measurements in
> this document were taken on the 0.15.0 release-candidate wheel with aadc core 2.29.0;
> 0.15.x–0.16.1 ship the same solver code (0.16.x changed only the core pin and the
> packaging), and the driver's tests and gradient checks pass unchanged on 0.16.1 with
> core 2.41. The comparison table below, re-run on the public 0.16.1 wheel with core 2.41,
> gives the same verdicts (39 WIN / 2 MATCH / 0 LOSS), with times within a few percent. On an older aadc-ode the guard
> (`_vbdf_available()`) sends `gradient_strategy='vbdf'` back to `'kernel'` with a
> loud warning; with a grouped parameter row it refuses instead (see "Known limits").
> Install it with the `aadc` extra; `pip` resolves the newest aadc-ode (0.15 or later is required for `vbdf`).

## What it computes

- **Cost.** The step and order are chosen by error control to meet `vbdf_rtol`, so
  the cost converges to the converged-solve cost as `vbdf_rtol` tightens (the
  `'kernel'` path's cost sits a fixed distance from it). The cost is assembled
  exactly as the pipeline's `get_cost_from_params` assembles it: same time window
  (`pre_time` is integrated and not scored), same operations, weights (indexed by
  data_item row), weighted-observable denominator and series alignment.
- **Gradient.** The discrete adjoint of the computed solution over the accepted
  (step, order) sequence — no dropped Jacobian dependence. It is **not** the exact
  derivative of the continuous problem: at a moving switch it has no explicit
  switch-time term (see "Switching models" for how large the difference is measured
  to be, and why the defaults are what they are).
- Every target of a **grouped** params_for_id row (one value driving several
  vessels) is differentiated; `dJ/dθ` is the sum over the row's targets.
- **`*_init` parameters** get their gradient through the adjoint's initial-state
  seed, using the same initial-value link the forward's `set_param_vals` applies (read from the model's
  `initialise_variables`)
  (`SimulationHelper.init_state_index`).
- **Computed constants** (e.g. 3compartment `R_v = 0.01 / C`) are recomputed on the
  kernel tape from the calibrated parameters, so a parameter acting only through
  one gets its gradient. (The AADC helper's forward now refreshes them too; before,
  it integrated the stale value.)

## How to use

```yaml
model_type: aadc_python
solver: aadc_semi_implicit
solver_info:
  method: semi_implicit_signed
  gradient_strategy: vbdf
  vbdf_rtol: 1.0e-8              # error-control tolerance (default 1e-8)
  vbdf_controller: cvode         # cvode | auto | classic   (default cvode)
  vbdf_switch_stops: off         # off | auto               (default off)
  vbdf_gradient: adjoint         # adjoint | tangent        (default adjoint)
  vbdf_scale_floor: 1.0e-9       # error-scale floor, see below (default 1e-9)
```

Only `gradient_strategy: vbdf` is needed; every other key has a measured default.
`vbdf_controller: cvode` is the CVODES-style controller (conservative step growth and a
CVODES Newton test, which stops the controller chattering at the valves); `auto` uses it
for a switching rhs (`kernel.jacobian_branch_count > 0`: valves, a heart clock) and the
plain `'classic'` controller for a smooth one. The solve **steps through** the switches;
`vbdf_switch_stops: auto` makes it land its steps on located crossings instead.
`vbdf_gradient: tangent` computes the gradient by forward sensitivities (one direction per
calibrated value) instead of the discrete adjoint; the two agree to round-off.

## Defaults: what was measured

Time to reach a given accuracy, against CasADi CVODES / IDAS (forward and adjoint
sensitivities, scaled and unscaled, the fastest of them per cell), on four models:
Teusink (14 states, smooth), 3compartment (25 states), simple_physiological (107) and
control_parasymp (295), all with 4–5 calibrated parameters. Each solver is swept over
rtol; a cell is the cheapest median time (over 3–11 interleaved rounds on one pinned core)
at which a configuration *reliably* reaches the target — that rtol and every tighter one
meet it — for the relative cost error (1e-3 … 1e-6), the parameter-scaled gradient error
(1e-2 … 1e-6) and the strict per-component gradient error (1e-2 … 1e-4), against converged
references. Cells below 10× the reference's own uncertainty are dropped: 41 remain.
aadc-ode 0.15.0 release candidate, aadc core 2.29.0. Ratio = aadc-ode time / best
CVODES / IDAS time (below 1 is faster; WIN < 1/1.15, MATCH within 1.15× either way).

| configuration | Teusink | 3compartment | simple_physiological | control_parasymp | WIN / MATCH / LOSS |
|---|---|---|---|---|---|
| **cvode, stops off, adjoint (default)** | 0.39–0.61 | 0.30–0.59 | 0.16–1.01 | 0.26–0.62 | **39 / 2 / 0** |
| cvode, stops off, tangent | 0.35–0.53 | 0.29–0.71 | 0.33–4.2 | 0.91–3.3 | 26 / 4 / 11 |
| cvode, stops auto, adjoint | 0.39–0.60 | 0.34–0.59 (4 targets missed) | 0.24–1.83 (2 missed) | 0.28–0.53 (1 missed) | 31 / 0 / 3, 7 missed |
| classic, stops off, adjoint | 0.38–0.61 | 0.35–0.84 | 0.24–25 (3 missed) | 0.34–1.12 | 31 / 1 / 6, 3 missed |

- **Gradient: adjoint.** With 0.15.0 the forward tangent costs 2–6× the adjoint (same rtol) on the
  two larger models (simple_physiological, control_parasymp), where it loses to CVODES; it
  is ~10 % faster only on Teusink. The adjoint's cost also does not grow with the number of
  calibrated parameters. (A cheaper fused tangent with sensitivity error control is on
  aadc-ode's development line, not in 0.15.0; re-measure when it ships.)
- **Controller: cvode, for every model.** On the smooth model the two controllers are
  within about ±20 % cell by cell with no systematic winner; on the switching models
  `'classic'` takes 0.9–1.8× (3compartment), 1.2–2× (control_parasymp) and up to ~40× the
  time of `'cvode'` (simple_physiological, where it misses the tighter gradient targets).
- **Switch stops: off.** With stops 7 of the 41 targets are not reached at all, all of them
  tight gradient targets on the three switching models (the frozen crossing times drop the
  switch-time term, below), and it is slower on simple_physiological.
- **The two MATCH cells** are simple_physiological at gradient error 1e-5 (parameter-scaled
  and per-component): 3.55 s against CVODES's 3.53 s, both at their tightest settings.
- The machine was shared during the runs (load 1–50 on 40 cores, the four models on
  separate pinned cores); ratios are comparable because the solvers were timed interleaved
  in each round, absolute times are not.

### Observables

State or algebraic-variable operands, cost type `gaussian_MLE` or `MSE`:

- **constant** (`data_type: constant`): `mean` / `max` / `min` / `max_minus_min`
  (or the final value) of the sampled operand;
- **series** (`data_type: series`): the sampled operand against a target series,
  aligned to `obs_dt` by the pipeline's linear interpolation; the two bracketing
  samples are seeded with the interpolation weights (grid-only), so the seed is exact.

Anything else (frequency features, several experiments / sub-experiments, other
cost types) raises `NotImplementedError` naming the observable.

## Switching models: the switch-time term, and the choice of defaults

The adjoint is that of the computed discrete solution. At a switch whose crossing
time moves with the parameters the continuous gradient has a switch-time
(saltation) term `(f⁻ − f⁺)·dt*/dp`; the discrete adjoint has no explicit such term.

- With **`switch_stops='auto'`** the located crossing times are frozen grid nodes in
  the adjoint, so the term is simply missing; aadc-ode says so on every gradient call
  (`VbdfWarning`: "OMITS the switch-time (saltation) term … can even have the WRONG
  SIGN"). The driver passes this and every other `VbdfWarning` through.
- With **`switch_stops='off'`** (the default) the step straddling a crossing is
  resolved by error control and the adjoint differentiates through it; the missing
  part is confined to that (small) step and shrinks with `rtol`. aadc-ode does not
  warn here — so the measurements below are the evidence, not a guarantee.
- The aadc-ode route that **does** carry the term (`aadc_ode.events.switch_events` +
  `EventIntegrator(segment='vbdf')`) was tried on 3compartment: 532 events over the
  22 s window, 102 dropped as unclassifiable plus "missed event" / "located only to …"
  warnings, **132 s** (vs ~1 s) and 2 % off in cost, up to 47 % off in gradient. The
  event layer is pure Python and documented for "a handful of events"; a beating heart
  has hundreds. Not usable here.

Measured against converged references, all gradient components, max relative error
(aadc-ode 0.15.0 RC, core 2.29.0, 2 threads on a shared host; times are one
cost+gradient call after recording):

| setup (reference spread) | option | rtol 1e-6 | rtol 1e-8 | rtol 1e-10 | time @1e-6 / 1e-8 |
|---|---|---|---|---|---|
| 3compartment, fair harness 20 s + 2 s, CVODES ref (≤ 7.5e-4) | cvode, stops off **(default)** | 7.2e-4 | 4.0e-5 | — | 0.57 s / 1.02 s |
| | cvode, stops auto | 3.1e-3 | 9.4e-5 | — | 0.73 s / 1.14 s |
| | classic | 1.8e-3 | 1.9e-5 | — | 1.22 s / 2.56 s |
| | events path (saltation) | 4.7e-1 | — | — | 132 s / — |
| 3compartment, test fixture 1 s + 1 s, CVODES ref (≤ 2.3e-4) | cvode, stops off **(default)** | — | 4.6e-5 | 7.4e-6 | — / 0.98 s |
| | cvode, stops auto | 5.4e-2 | 3.4e-3 | 1.8e-4 | 0.68 s / 1.11 s |
| | classic | — | 1.1e-4 | 1.0e-5 | — / 0.98 s |
| simple_physiological, 20 s + 2 s (≤ 1.3e-4) | cvode, stops off **(default)** | 2.6e-3 | 1.2e-4 | — | 2.30 s / 3.21 s |
| | cvode, stops auto | 1.3e-3 | 6.2e-5 | — | — / 3.30 s |

Reading:

- With the stops the gradient error is large on the short-window fixture (5 % on
  `E_lv_A` at 1e-6, 3.4e-3 at 1e-8) and only converges slowly with `rtol` — the
  signature of a missing term. Stepping through, it falls to the reference's own
  uncertainty. On simple_physiological both settings are within ~1e-4 at 1e-8.
  The stops buy no speed on these models (1.0 vs 1.1 s, 3.2 vs 3.3 s). Hence the
  default: **`cvode` stepping through the switches**.
- **`vbdf_rtol` defaults to 1e-8.** At 1e-6 one component of simple_physiological is
  2.6e-3 off and 3compartment's `E_lv_A` 7.2e-4; at 1e-8 every component of every
  benchmark model is within 1.2e-4 of converged CVODES, for ~1.4–1.8× the time.
- These are measurements on these models and parameters. A model whose calibrated
  parameters move a field-discontinuous switch more strongly could show a larger
  error; check against a converged reference (scripts/verify_vbdf_3compartment.py,
  scripts/make_vbdf_3compartment_reference.py) before trusting a new model.
- aadc-ode also warns "under-resolves the sensitivity near an equilibrium … near
  t ≈ 3e-17" on 3compartment: the first BDF1 start-up steps from a flat initial
  state. The agreement above shows no corresponding error.

## Per-state error scale (`vbdf_scale_floor`)

The error and Newton tests weigh each state by a per-state magnitude from aadc-ode's
`vbdf.nominal_scale` (max |x| over a short pre-run), floored at `floor_rel` × the largest
magnitude. aadc-ode's default `floor_rel` is 1e-12. On control_parasymp the largest state is
~1.8e7 and 159 of 295 states are compliance volumes of ~1e-7…1e-9, so their weights sit at
~1.8e-5 or below and, at rtol 1e-8, the 'cvode' Newton test asks for corrections far below the
round-off of the coupled linear solve. Newton then fails on most attempts and the step stays
at ~1e-5 s: **460k steps and ~260 s per cost+gradient** (forward 155 s, adjoint 108 s).
Measured on its first 0.4 s:

| setting | steps | Newton-rejected | Newton failures | error-test rejected | time |
|---|---|---|---|---|---|
| floor 1e-12 (aadc-ode default) | 32,870 | 17,630 | 24,193 | 198 | 26 s |
| ForwardJacobian off (coloured/dense fallback) | 32,794 | 17,349 | 23,762 | 230 | 38 s |
| structural row-coloured pattern installed | same as default | | | | 26 s |
| floor 1e-9 | 1,060 | 0 | 95 | 63 | 0.18 s |
| floor 1e-6 | 592 | 0 | 7 | 48 | 0.08 s |
| no scale (aadc-ode's relative weights) | 667 | 0 | 4 | 49 | 0.12 s |

The Jacobian provider, the sparsity pattern and the controller are not the cause; the scale
is. The driver now passes `floor_rel = vbdf_scale_floor` (default **1e-9**). Swept over
1e-12 / 1e-9 / 1e-6 / 1e-3 / unscaled at rtol 1e-6 and 1e-8 on all four models: 1e-9 is the
most accurate floor that removes the collapse (control_parasymp 11.5k steps, 2.4 s, every
component within its reference spread; 1e-6 is faster there but puts `q_lv_init` 23 % off at
1e-8); it changes nothing on Teusink / 3compartment / simple_physiological at the default rtol.
Unscaled is not an option: 60 s on simple_physiological. (simple_physiological alone would
prefer 1e-6: all components within 5e-5 already at rtol 1e-6.)

**Proposed aadc-ode fix** (not applied here): the 'cvode' Newton convergence test
`max_i |dy_i| / w_i <= 0.1·rtol` (`vbdf_impl.inc`, `newton()`) has no round-off floor, so
a weight below what the linear solve can resolve turns every step into a Newton failure.
Either floor each component's tolerance at the attainable precision (e.g. accept when
`|dy_i| <= max(0.1·rtol·w_i, c·eps·(|J||y|)_i)`, or treat a correction that has stopped
decreasing at that level as converged, as the replay path already does with
`kReplayRoundoff`), or raise `nominal_scale`'s default `floor_rel` (with rtol 1e-8 a 1e-12 floor asks the
smallest states for 1e-20 of the largest state's magnitude). Separately, `nominal_scale` runs its pre-run
with `switch_stops='auto'`, which emits aadc-ode's own "switch_stops='auto' runs the 'cvode'
controller" warning on every first call.

Note on the comparison with aadc-ode's own benchmark (~2.5 s for control_parasymp): that ran
an older 297-state build of this model whose heart activation `chi_a`/`chi_v` are smooth
ODE states; this branch's model (295 states) computes them with `floor()` of the cardiac
phase. Same cost to 1e-5, different numerics, so the two timings are not directly comparable.

## Validation

- **Self-contained tests** (`tests/test_vbdf_driver.py`, run in the repo, no
  outside files):
  - on an inline smooth model built through the pipeline, for each of mean / max /
    min (algebraic operand) / max_minus_min / series (`obs_dt = 1.5 dt`) / a mixed
    set (series first, a zero-weight item), with `pre_time > 0`, a grouped row, an
    `*_init` parameter and a computed-constant parameter: the vbdf cost equals the
    pipeline's own cost (forward converged with scipy DOP853) to 1e-7, and every
    gradient component equals a central FD of that pipeline cost to 1e-5
    (parameter-scaled);
  - on 3compartment (1 s + 1 s): cost (1e-6) and **every** gradient component
    (within max(1e-3, 5 × the reference spread)) against a committed converged
    reference of the same setup (`tests/data/references/vbdf_3compartment_reference.json`:
    the same model as `casadi_python` on CVODES at rtol 1e-10/1e-11, the pipeline's
    own cost, central FD; generated by `scripts/make_vbdf_3compartment_reference.py`);
  - library warnings reach the caller.
  These catch 14 of the 15 driver mutations of the review (the 15th, dropping the
  `*_init` value from `x0`, is equivalent: `set_param_vals` has already put it in
  the state); the earlier tests caught 2.
- **Four benchmark models vs converged CVODES**: `docs/VALIDATION_vbdf_4models.md`,
  produced by `scripts/verify_vbdf_3compartment.py`.

## Known limits

- The AADC `'tape'` / `'kernel'` / `bdf_newton` paths differentiate one variable
  per params_for_id row, so devel's guard (`refuse_grouped_entries`, #391) refuses a
  grouped row for them; it lets a grouped row through to `'vbdf'` only. Modifier
  entries (`modifies`) are refused on every AADC path, `'vbdf'` included.
- One experiment with one sub-experiment; frequency features and cost types other than
  `gaussian_MLE` / `MSE` are refused with `NotImplementedError`.
- The kernel is recorded at `t = 0`; the generated circulation models are
  autonomous (time enters through a state), a model whose rates read `voi`
  directly would be integrated with time frozen.
- aadc-ode's own `vbdf.nominal_scale` (called by the driver once per scale floor) emits
  its "switch_stops='auto' runs the 'cvode' controller" warning even though the
  driver's own solve does not use stops; it comes from aadc-ode's internal pre-run
  (an aadc-ode issue, not this driver's).
- Found while testing this and fixed in their own commits: the AADC `'tape'`, `'kernel'`
  and `bdf_newton` cost paths read weights by a per-type counter (now by data_item row; the
  constant-only ones refuse a series instead of dropping it), the AADC rk4 forward and tape
  scored x(0) as the first sample when `pre_time > 0`, the AADC helper linked an
  initial-value constant to its state by name (`x_init_<module>` never matched; the CasADi
  helper reads the link from the model on devel, #362), and the AADC `'tape'` / `'kernel'` /
  `bdf_newton` paths gave a zero gradient for an `*_init` parameter and for a parameter acting
  only through a computed constant.
