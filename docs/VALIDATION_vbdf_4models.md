# vbdf driver validation — 4 models, every gradient component

Driver: `gradient_strategy='vbdf'` on `aadc_python` + `semi_implicit_signed`, at its
defaults (`vbdf_rtol` 1e-8, `vbdf_scale_floor` 1e-9; `cvode` controller stepping through
the switches on the switching models, `classic` on Teusink). Build: aadc-ode **0.15.0 release-candidate**
wheel, aadc core 2.29.0 (ForwardJacobian active on all four). The public release
(aadc-ode 0.16.1, core 2.41) has the same solver code; this table was not re-run on it. 2 threads on a shared
host, so the times are indicative.

Reference: the fair harness's converged CVODES reference
(`benchmarks/fair/results_v4/<model>/reference.json`, outside this repo): CVODES at
rtol 1e-9…1e-11, central FD at several steps, the spread over those stored per
component. The harness scores the pipeline's own cost (it checks itself against
`cost_calc`) at the reference point — including Teusink's perturbed evaluation point
and control_parasymp's synthetic obs data — so every row is a like-for-like comparison
of the CA driver's cost and gradient. (The previous version of this table said the
Teusink / control_parasymp references were not the CA cost; that was wrong — the
control_parasymp mismatch it saw was the harness's synthetic obs file missing from the
work directory.)

A component passes when its relative error is within **max(1e-3, 5 × the reference's
own spread)**: the reference cannot certify agreement tighter than its spread.
Produced by `scripts/verify_vbdf_3compartment.py <model>` (exit status 0 = all pass).

| model | n_p | controller | cost rel err | gradient rel err per component | bar | time | verdict |
|---|---|---|---|---|---|---|---|
| 3compartment | 4 | cvode | 4.4e-8 | q_lv_init 3.0e-7 · C 2.4e-6 · E_lv_A 4.0e-5 · E_lv_B 1.7e-6 | 1e-3 (E_lv_A 3.8e-3) | 1.0 s | PASS |
| simple_physiological | 5 | cvode | 2.3e-10 | q_lv_init 8.7e-6 · R_T leg 1.2e-4 · arm 6.6e-6 · head 1.6e-5 · trunk 8.4e-6 | 1e-3 | 3.2 s | PASS |
| Teusink (series) | 4 | classic | 7.4e-9 | GLK 9.4e-7 · PGI 2.8e-7 · PYK 4.7e-5 · GAPDH 1.2e-6 | 1e-3 (PYK 3.8e-3) | 0.02 s | PASS |
| control_parasymp | 4 | cvode | 8.6e-6 | q_lv_init 5.6e-2 · E_lv_A 2.2e-3 · E_rv_A 1.6e-3 · par/R 6.8e-4 | 7e-2…2.7e-1 (ref spread 1.4–5.4 %) | 2.4 s | PASS, but see notes |

Same check at `vbdf_rtol` 1e-6 (the previous default): 3compartment passes (max
7.2e-4, E_lv_A); **simple_physiological fails** — the two-sided leg resistance is
2.6e-3 off (head 4.9e-4, trunk 2.7e-4). This is why the default is now 1e-8.

Notes

- **simple_physiological**: three of its five rows are GROUPED (one value drives the
  left and right vessel). Before this round the driver differentiated only the first
  target of each, which put those three components at exactly half the reference
  (rel 5.0e-1); the earlier "1.3e-6 vs CVODES, PASS" covered `q_lv_init` alone.
- **3compartment** additionally has a self-contained check in the test suite against a
  committed CVODES reference of the test's own setup (1 s + 1 s): every component
  within 4.6e-5 at the default settings (`tests/test_vbdf_driver.py`).
- **control_parasymp**: the reference itself is only good to 1.4–5.4 % (its cost has an
  argmax/`max_minus_min` kink near p0, which the FD steps straddle), so the PASS says
  "agrees as far as the reference can tell", not "accurate to 1e-3". `q_lv_init` is the
  kink-dominated component (5.6e-2 against a 5.4e-2 spread).
- **control_parasymp run time**: 2.4 s per cost+gradient. It was ~260 s before the scale
  floor (aadc-ode's default `floor_rel` 1e-12 starved Newton on the ~1e-7 compliance
  volumes: 460k steps); see `docs/aadc-ode-0.15-vbdf-driver.md`, "Per-state error scale".
- With `vbdf_switch_stops: auto` (the previous default) the four-model numbers at 1e-8
  are similar (3compartment E_lv_A 9.4e-5, simple_physiological leg 6.2e-5), but on the
  3compartment test fixture the stops leave E_lv_A 3.4e-3 off; see
  `docs/aadc-ode-0.15-vbdf-driver.md`, "Switching models".

## Time to accuracy vs CVODES

Same references, same host, one cost+gradient call. CVODES is CasADi's, JIT-compiled, on the
same model generated as `casadi_python`, per-state scaled, single call, forward sensitivities
(its adjoint mode failed on every switching model: "Error occured while integrating backward
problem"). Max relative gradient error over all components / time:

| model | vbdf rtol 1e-6 | vbdf 1e-8 (default) | vbdf 1e-10 | CVODES 1e-6 | CVODES 1e-8 | CVODES 1e-10 |
|---|---|---|---|---|---|---|
| Teusink | 4.2e-5 / 0.012 s | 4.7e-5 / 0.018 s | 4.7e-5 / 0.043 s | 4.5e-5 / 0.029 s | 4.7e-5 / 0.047 s | 4.7e-5 / 0.077 s |
| 3compartment | 7.2e-4 / 0.64 s | 4.0e-5 / 1.04 s | 9.8e-6 / 1.65 s | 9.2e-6 / 3.5 s | 4.8e-6 / 6.6 s | 5.1e-6 / 6.7 s |
| simple_physiological | 2.6e-3 / 2.5 s | 1.2e-4 / 3.3 s | 6.1e-5 / 5.1 s | 8.8e-5 / 3.6 s | 8.1e-5 / 6.8 s | 6.9e-5 / 11.9 s |
| control_parasymp | 6.9e-2 / 2.2 s | 5.6e-2 / 2.4 s | 5.1e-2 / 3.4 s | failed | 5.1e-2 / 26 s | 5.1e-2 / 38 s |

At matched gradient accuracy vbdf is ~2.4x faster on Teusink, ~2x on 3compartment (1e-5:
1.65 s vs 3.5 s) and ~11x on control_parasymp (at the reference's resolution: 2.4 s vs 26 s);
on simple_physiological it is level with CVODES (1e-4: 3.3 s vs 3.6 s; 6e-5: 5.1 s vs 11.9 s).
The references' own spread (Teusink PYK 7.5e-4, 3compartment E_lv_A 7.5e-4,
control_parasymp 1.4-5.4 %) bounds what these numbers can certify.
