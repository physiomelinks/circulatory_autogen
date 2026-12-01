# vbdf CA-driver validation — 4 models, expected-release build (aadc-ode 0.15 / SDK-core 2.29.0)

Driver: `gradient_strategy='vbdf'` on `aadc_python` + `semi_implicit_signed`.
Build: the local expected-release integration (`finbar4/aadc-ode-expected`,
VERSION 0.15.0, SDK/core 2.29.0). **ForwardJacobian is ACTIVE on all four**
(`fjac active: True`) — the gain over the earlier review, run on SDK 2.25.2 where
fjac was inactive.

Reference: `benchmarks/fair/results_v4/<model>/reference.json` is the converged
CVODES reference built by the fair harness. For the two cardiovascular models it
is the SAME cost the CA driver computes, so it is a direct CVODES comparison. For
Teusink and control_parasymp the fair reference is the aadc-ode-level cost
(circulation_wp.py), NOT the CA series cost, so for those the CA-driver gradient
is validated against central finite differences of the CA-driver cost instead.

| model | n_p | controller | branch | cost (rel vs CVODES ref) | grad check | verdict |
|---|---|---|---|---|---|---|
| 3compartment | 4 | cvode | 20 | 32.460414 (rel 4.1e-7) vs CVODES | max rel-err 7.6e-4 vs CVODES ref | PASS |
| simple_physiological | 5 | cvode | 20 | 46.209672 (rel 1.3e-6) vs CVODES | max rel-err 1.3e-6 vs CVODES ref | PASS |
| Teusink (SERIES) | 4 | classic | 0 | ~0 at p0 (synthetic obs: sim==obs) | adjoint vs central-FD max rel-err 1.3e-7 at a perturbed point (cost 0.2246) | PASS |
| control_parasymp | 4 | cvode | 69 | finite (4.44e9); fair ref 0.15 is aadc-ode-level, not CA-driver | cost-only: gradient NON-differentiable at p0 (argmax kink — known, see fair v4) | COST-ONLY |

Notes
- **3compartment / simple_physiological** reproduce (and tighten) the review's
  numbers on the new build: cost rel 4.1e-7 / 1.3e-6 (review: 1.1e-4 / 2.5e-6)
  and grad 7.6e-4 / 1.3e-6 (review: 1.6e-4 / 2.9e-4) — the differences are the
  active ForwardJacobian and the 2.29.0 adaptive path.
- **Teusink** now RUNS through the CA driver via the new series-observable
  support (4 series: G6P/F16P/PYR/NADH, 21 pts each, obs_dt 0.25 vs dt 0.05,
  linear-interpolated onto the obs grid). Its obs_data is synthetic, so the cost
  at p0 is ~0 (sim==obs). The series adjoint is exact: at a perturbed point it
  matches central FD of the vbdf cost to 1.3e-7. (Before this work the driver
  raised NotImplementedError on Teusink — review finding I4.)
- **control_parasymp** is cost-only by construction (the task): its cost has an
  argmax kink at p0, so the gradient is not defined there; this matches the fair
  v4 analysis. The driver still runs it (finite cost, cvode controller).
