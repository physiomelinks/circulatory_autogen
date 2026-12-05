# vbdf driver validation — 4 models, every gradient component

Driver: `gradient_strategy='vbdf'` on `aadc_python` + `semi_implicit_signed`, at its
defaults (`vbdf_rtol` 1e-8; `cvode` controller stepping through the switches on the
switching models, `classic` on Teusink). Build: aadc-ode **0.15.0 release-candidate**
wheel, aadc core 2.29.0 (ForwardJacobian active on all four). 2 threads on a shared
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
| control_parasymp | 4 | cvode | 4.6e-5 | q_lv_init 5.1e-2 · E_lv_A 4.0e-5 · E_rv_A 1.4e-3 · par/R 4.5e-4 | 7e-2…2.7e-1 (ref spread 1.4–5.4 %) | 257 s | PASS, but see notes |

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
  kink-dominated component (5.1e-2 against a 5.4e-2 spread). The run time — 257 s per
  cost+gradient on this host, against the ~2.6 s aadc-ode's own circulation benchmark
  reports for the same model — is not explained yet and is left open.
- With `vbdf_switch_stops: auto` (the previous default) the four-model numbers at 1e-8
  are similar (3compartment E_lv_A 9.4e-5, simple_physiological leg 6.2e-5), but on the
  3compartment test fixture the stops leave E_lv_A 3.4e-3 off; see
  `docs/aadc-ode-0.15-vbdf-driver.md`, "Switching models".
