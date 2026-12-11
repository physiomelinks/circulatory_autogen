"""Validate the gradient_strategy='vbdf' driver against a converged reference, EVERY component.

Scores the driver's cost and all gradient components on one of the four benchmark problems of
the fair AADC-vs-CasADi harness against that harness's converged CVODES reference
(results_v4/<model>/reference.json: CVODES at rtol 1e-9..1e-11, central FD at several steps,
the spread over those stored per component). The cost the harness scores is the pipeline's own
(it checks itself against cost_calc), so this is a like-for-like comparison.

A component PASSES when its relative error is within max(TOL, 5 x the reference's own spread):
the reference cannot certify agreement tighter than its spread. TOL defaults to 1e-3, the bar
docs/VALIDATION_vbdf_4models.md states. There is no "meaningful component" filter: every
component is reported and judged.

The harness and its references are a separate fair-comparison harness, not part of this
repository (FAIR_DIR points at it); the self-contained check of the same property is
tests/test_vbdf_driver.py::test_vbdf_grad_matches_converged_reference_3compartment.

    FAIR_DIR=<checkout>/benchmarks/fair WP_WORK=/tmp/wp_fair \\
        python scripts/verify_vbdf_3compartment.py 3compartment [--rtol 1e-8] [--tol 1e-3] \\
        [--controller cvode|auto|classic] [--switch-stops auto|off]

Exit status 0 when every component passes, 1 otherwise. Produces the rows of
docs/VALIDATION_vbdf_4models.md.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('model', nargs='?', default='3compartment')
    ap.add_argument('--rtol', type=float, default=None,
                    help='vbdf_rtol (default: the driver default)')
    ap.add_argument('--tol', type=float, default=1e-3)
    ap.add_argument('--controller', default=None)
    ap.add_argument('--switch-stops', default=None)
    a = ap.parse_args()

    fair = os.environ.get('FAIR_DIR')
    if not fair or not os.path.exists(os.path.join(fair, 'problems.py')):
        sys.exit('set FAIR_DIR to the fair harness (benchmarks/fair with problems.py, results_v4/)')
    sys.path.insert(0, fair)
    import problems as P
    P.pin_threads()
    from libcuflynx.param_id import aadc_backend as AB

    pa = P.aadc_pid(a.model, os.environ.get('WP_WORK', '/tmp/wp_fair'))
    p0 = P.eval_point(a.model, np.array(
        [float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
         for v in pa.param_init], float))
    names = P.param_names(pa)
    ref = json.load(open(os.path.join(fair, 'results_v4', a.model, 'reference.json')))
    if not np.allclose(p0, ref['p0'], rtol=1e-12):
        sys.exit(f'evaluation point {p0} is not the reference point {ref["p0"]}')
    gref = np.asarray(ref['grad'], float)
    spread = np.asarray(ref.get('grad_rel_spread', np.zeros_like(gref)), float)

    si = pa.sim_helper.solver_info
    si['gradient_strategy'] = 'vbdf'
    if a.rtol is not None:
        si['vbdf_rtol'] = a.rtol
    if a.controller:
        si['vbdf_controller'] = a.controller
    if a.switch_stops:
        si['vbdf_switch_stops'] = a.switch_stops
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        AB.cost_and_grad(pa, p0)                       # records the kernels
        t = time.perf_counter()
        cost, grad = AB.cost_and_grad(pa, p0)
        t = time.perf_counter() - t
    ci = pa._aadc_vbdf

    print(f"\n[{a.model}] n_p={len(p0)} rtol={AB._resolve_vbdf_rtol(si):g} controller={ci['controller']} "
          f"switch_stops={ci['switch_stops']} branches={int(ci['f'].jacobian_branch_count)} "
          f"forward_jacobian={ci['f'].forward_jacobian_available()} time={t:.2f}s")
    print(f"cost  vbdf={cost:.10g}  ref={ref['cost']:.10g}  "
          f"rel {abs(cost - ref['cost']) / abs(ref['cost']):.1e}")
    print(f"  {'component':24s} {'vbdf':>13s} {'ref':>13s} {'p*dJ/dp':>9s} {'rel':>8s} "
          f"{'ref spread':>10s} {'bar':>8s}")
    ok = True
    for i in range(len(p0)):
        rel = abs(grad[i] - gref[i]) / abs(gref[i])
        bar = max(a.tol, 5 * spread[i])
        ok &= rel <= bar
        print(f"  {names[i][:24]:24s} {grad[i]:13.6g} {gref[i]:13.6g} {p0[i] * gref[i]:9.3g} "
              f"{rel:8.1e} {spread[i]:10.1e} {bar:8.1e} {'' if rel <= bar else ' FAIL'}")
    for w in {str(w.message)[:160] for w in rec if 'aadc_ode' in str(w.message)}:
        print('  warning:', w)
    print(f"-> {'PASS' if ok else 'FAIL'} (every component within max({a.tol:g}, 5 x ref spread))")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
