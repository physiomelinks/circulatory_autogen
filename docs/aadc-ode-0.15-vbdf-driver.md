# AADC backend: the `vbdf` gradient strategy (aadc-ode ≥ 0.15)

Branch `feat/aadc-ode-0.15-drivers`. Internal draft — not submitted upstream.

This adds a new `gradient_strategy` to the `semi_implicit_signed` AADC method,
`'vbdf'`, that drives cost and gradient through aadc-ode's **variable-order (1–5),
variable-step BDF** (`VbdfIntegrator`) instead of the fixed-step, frozen-diagonal
kernel loop of the `'kernel'` strategy. It is the recommended strategy for the
stiff circulation models.

> **Availability.** aadc-ode 0.15 is **not yet released** — it exists in aadc-ode's
> open PRs (the `switching-performance` + `forward-jacobian` work) and will be in the
> next aadc-ode release. On any currently installable aadc-ode (PyPI 0.6.x), the guard
> below sends `gradient_strategy='vbdf'` back to `'kernel'` with a loud warning, so
> **nobody can actually run vbdf until 0.15 ships or is built locally**. See the
> "Before an upstream PR" checklist at the end.

## Why

The `'kernel'` strategy (the aadc-ode `bdf_solve` path landed for #596) takes a
**fixed** sub-step and freezes the **diagonal** of the Jacobian. Two consequences
the earlier public comments on PRs #579/#596 got wrong (the internal correction and
report drafts on branch `drafts/finbar-2026-11` spell this out):

- its cost sits a fixed distance from a converged solve (the "matched CVODE/CasADi
  to ~0.01 %" was agreement at a **shared coarse step**, never error against a
  converged reference);
- its gradient drops the parameter dependence of the frozen Jacobian diagonal (the
  "<1 % AD/FD gap", and up to tens of % on one component on the switching models).

`vbdf` fixes both: the step and order are chosen by error control to meet `rtol`,
so the cost **converges** to the reference as `rtol` tightens, and the adjoint is
**exact for the computed discrete solution** over the accepted (step, order)
sequence — no dropped Jacobian dependence.

It also, as a side effect, fixes two older issues on this path: computed constants
are recomputed on the kernel tape from the calibrated parameters (so a parameter
feeding e.g. `R_v = 0.01 / C` gets its gradient — the stale-constant bug), and
`*_init` parameters get their gradient through the adjoint's initial-state seed.
It additionally handles `max_minus_min` observables, on which the `'kernel'` path
raises `KeyError` (its accumulator never initialises that reduction).

## Required aadc-ode version / PRs

- **aadc-ode ≥ 0.15** (`matlogica/aadc-bdf`): the merge of
  `feat/switching-performance` (the selectable `controller`, `switch_stops`,
  `nominal_scale`, CVODES-style Newton test — PRs behind #107/#109/#113 plus the
  switching controller) **with** `feat/forward-jacobian` (#106: the aadc-ng
  `ForwardJacobian` path, `VbdfOptions.jacobian`). On the internal Forgejo this is
  branch `feat/forward-jacobian-vbdf`, `VERSION.txt` = 0.15.0.
- **aadc-ng / `aadc`**: SDK ≥ 2.25.2 works. The **forward-mode Jacobian**
  (`jacobian=2` "auto", requested by this driver) only *activates* on **SDK ≥ 2.27**
  (it needs the `CAADNG_Ctl_TapeTransform` export + `ForwardJacobian.h`); on 2.25.2
  `Kernel.forward_jacobian_available()` is `False` and the solver transparently
  falls back to the coloured/dense reverse Jacobian — **same numbers, slightly
  slower on the large smooth models only**.

The driver is guarded: `_vbdf_available()` checks the installed aadc-ode actually
exposes `vbdf` with `controller`/`switch_stops` and `VbdfIntegrator.adjoint_multi`.
If an **older aadc-ode** is installed, `gradient_strategy='vbdf'` warns and falls
back to `'kernel'` rather than failing a running calibration.

## How to use

```yaml
# user_inputs.yaml
model_type: aadc_python
solver: aadc_semi_implicit
solver_info:
  method: semi_implicit_signed
  gradient_strategy: vbdf        # the new strategy
  vbdf_controller: auto          # auto | classic | cvode   (default auto)
  vbdf_rtol: 1.0e-6              # error-control tolerance   (default 1e-6)
```

`vbdf_controller: auto` (the default) inspects the recorded Jacobian: a **switching**
rhs (valves, a heart clock — `kernel.jacobian_branch_count > 0`) gets
`controller='cvode'` + `switch_stops='auto'` (the CVODES-style controller with a
Newton convergence test and stops snapped onto the switch surfaces, which keeps the
adaptive step from chattering to `h_min` at a valve); a **smooth stiff** rhs gets the
plain `'classic'` controller. Override with `vbdf_controller: classic|cvode` and
`vbdf_switch_stops: auto|off`.

### Observable coverage (scalar and series)

This driver samples two observable kinds, both on a state or algebraic-variable
operand with cost type `gaussian_MLE` or `MSE`:

- **scalar** (`data_type: constant`): the operand reduced by
  `mean`/`max`/`min`/`max_minus_min` (or a final value);
- **series** (`data_type: series`): the operand's whole sampled trajectory scored
  against a target series, point by point. The simulation grid (`dt`) is aligned
  to the observation grid (`obs_dt`) by linear interpolation — the same on-grid
  interpolation the `'tape'` path uses — so the cost matches
  `get_cost_obs_and_pred_from_params` and the two bracketing samples are seeded
  with the interpolation weights, which depend only on the grids (never the
  parameters), making the adjoint seed **exact**.

Anything else — frequency features, a multi-experiment / sub-experiment protocol,
or an unsupported cost type — still raises `NotImplementedError` naming the
offending observable, rather than silently minimising a different cost.

Because series observables are now supported, **Teusink** (four series:
`G6P`/`F16P`/`PYR`/`NADH`) **runs through `gradient_strategy='vbdf'`** (this closes
review finding I4). Its exact series adjoint matches central finite differences of
the vbdf cost to `1.3e-7` (its obs_data is synthetic, so the cost is ~0 at the
default parameters and the check is done at a perturbed point). 3compartment /
simple_physiological / control_parasymp use scalar observables.

## Validation (this branch)

`scripts/verify_vbdf_3compartment.py` runs the driver on the cached 3compartment
`aadc_python` model and scores cost **and** gradient against the converged CVODES
reference (`reference.json`, CVODES at rtol 1e-9…1e-11). Measured, aadc-ode 0.15
build (SDK 2.25.2, forward-Jacobian inactive → colour fallback), `vbdf_rtol=1e-6`:

```
[3compartment] n_p=4  controller=cvode  switch_stops=auto  branch=34  (fjac active: False)
cost  vbdf=32.46398  (rel 1.1e-04)   ref=32.460428
 gradient (meaningful components) vs converged CVODES reference:
  component                         vbdf      rel |          ref
  global/q_lv_init                 53609  4.1e-05 |        53607
  aortic_root/C                -4.29e+09  1.6e-04 | -4.2907e+09
vbdf adjoint vs converged reference: max meaningful rel-err = 1.62e-04  -> PASS
```

So at matched accuracy the cost is 1.1e-4 from the converged reference and the
gradient is within **1.6e-4** on every meaningful component — versus the `'kernel'`
path's fixed cost offset and biased gradient. (A naive finite difference is **not**
a valid check of an adaptive-vbdf adjoint: perturbing a parameter changes the
accepted step/order sequence, so the FD differentiates a re-gridded discrete map.
The converged reference is the right yardstick; `aadc_ode.vbdf`'s
`frozen_grid_costgrad` is the exact-FD route if needed.)

### Four-model matched-accuracy table

The full cost+gradient-vs-converged-CVODES, WIN/MATCH/LOSS table over all four
models (Teusink / 3compartment / simple_physiological / control_parasymp) is the
independently reviewed **v5** table (the internal `REPORT_fair_comparison_v5.md`;
summarised in the Finbar report draft on branch `drafts/finbar-2026-11`), now
re-measured on the expected-release build as **v6** (`REPORT_fair_comparison_v6.md`).
**These are aadc-ode-level benchmark numbers** (`circulation_wp.py`); the CA driver
now also runs all four (Teusink included, via the series support above), validated
cost+gradient vs the converged CVODES references / central FD (see the
`VALIDATION_vbdf_4models` summary). Reproduced on this
0.15 build: Teusink and 3compartment reproduce v5's vbdf numbers to the step count
(e.g. 3compartment `cvode` 1e-6 → 29258 internal steps, cost_err 1.83e-6) with
`fjac active: False` (colour fallback on SDK 2.25.2). The verdicts are unchanged:
vbdf wins every reachable target — modestly on smooth Teusink (~1.2–2.4×), ~2–7× on
the switching models — against a correctly configured CVODES (scaled, single-call,
1e6 steps). It is **not** the 15–50× of the first draft, and CVODES does **not**
fail (it reaches every cost target in the swept range except the tightest, 1e-6, on
the two large models).

## Before an upstream PR

This branch is an internal draft, **not ready to open against upstream**. Why, and
what has to happen first (review findings I1–I4):

1. **A released aadc-ode ≥ 0.15.** The feature is unreachable from any installable
   aadc-ode today (PyPI 0.6.x; the internal registry tops out at 0.6.6). Until 0.15
   ships (and the 0.15-vs-0.6.x version-line numbering is reconciled), every user who
   sets `gradient_strategy: vbdf` gets the loud fallback to `'kernel'`. Do not open a
   PR that tells people to install something that does not exist yet.
2. **Rebase onto current upstream `devel`.** This branch's base is ~6 weeks stale. The
   integration test fixture uses the **CSV** resource convention
   (`3compartment_parameters.csv`, `3compartment_params_for_id.csv`); current upstream
   has moved to **JSON** params files and refuses CSV, so `tests/test_vbdf_driver.py`
   won't run there until the fixture is migrated to JSON. On rebase, re-verify the
   `obs_info` / `_resolve_name` / `protocol_info` key names the driver reads directly
   against the newer tree.
3. **Document the scalar-observable limit in user-facing docs** (done here; carry it
   into any upstream docs) so nobody assumes `vbdf` calibrates series-observable models.
4. The discoverable schema (`PrimitiveParsers.py`: the `gradient_strategy` enum +
   `vbdf_controller` / `vbdf_switch_stops` / `vbdf_rtol`) is updated on this branch;
   confirm `tests/test_solver_info_validation.py` still passes after the rebase (the
   newer upstream test also locks the schema↔code correspondence).
