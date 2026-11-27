"""Matched-accuracy validation of the new gradient_strategy='vbdf' driver on the
3compartment aadc_python model, vs the converged CVODES reference.json. The adaptive
vbdf adjoint is checked against the converged reference gradient (a naive finite
difference is invalid for an adaptive solver -- it differentiates a re-gridded
discrete map).

Run (internal; needs the fair harness + an aadc-ode 0.15 build + a licensed aadc):
  FAIR=<repo>/benchmarks/fair             # problems.py, fair_core.py, results_v4/
  export LD_LIBRARY_PATH=$(python -c 'import aadc_ng,os;print(os.path.dirname(aadc_ng.__file__))')
  export PYTHONPATH=<aadc-ode-0.15>/packaging/aadc_ode
  export WP_WORK=/tmp/wp_fair
  python scripts/verify_vbdf_3compartment.py 3compartment

Produces the table quoted in docs/aadc-ode-0.15-vbdf-driver.md."""
import os, sys, json, importlib.util as ilu
import numpy as np

MODEL = sys.argv[1] if len(sys.argv) > 1 else '3compartment'
WORK = os.environ.get('WP_WORK', '/tmp/wp_fair')
FAIR = os.environ.get('FAIR_DIR', '/home/evgeny/projects/finbar2/repo/benchmarks/fair')
sys.path.insert(0, FAIR)
import problems as P
P.pin_threads()
# This branch's edited backend. When run against a NEWER installed libcuflynx whose
# PrimitiveParsers dropped the legacy-alias table, inject a harmless shim first; the
# vbdf path never reads it. (In a normal install of THIS branch the import is plain.)
import libcuflynx.parsers.PrimitiveParsers as PP
if not hasattr(PP, 'AADC_LEGACY_METHOD_ALIASES'):
    PP.AADC_LEGACY_METHOD_ALIASES = {}
if not hasattr(PP, 'AADC_TAPE_CONSISTENT_METHODS'):
    PP.AADC_TAPE_CONSISTENT_METHODS = ('semi_implicit', 'semi_implicit_signed', 'rk4')
_backend = os.environ.get('AADC_BACKEND_PATH')
if _backend:
    _spec = ilu.spec_from_file_location("aadc_backend_vbdf", _backend)
    AB = ilu.module_from_spec(_spec); _spec.loader.exec_module(AB)
else:
    from libcuflynx.param_id import aadc_backend as AB

pa = P.aadc_pid(MODEL, WORK)
p0 = np.array([float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
               for v in pa.param_init], float)
names = P.param_names(pa)
ref = json.load(open(os.path.join(FAIR, 'results_v4', MODEL, 'reference.json')))
cref = ref['cost']; gref = np.asarray(ref['grad'], float)
gspread = np.asarray(ref.get('grad_rel_spread', np.zeros_like(gref)), float)
meaningful = np.abs(gref) > np.maximum(10 * gspread, 1e-6 * np.max(np.abs(gref)))

pa.sim_helper.solver_info['gradient_strategy'] = 'vbdf'
pa.sim_helper.solver_info['vbdf_rtol'] = 1e-6
c_v, g_v = AB.cost_and_grad(pa, p0)
ci = pa._aadc_vbdf

print(f"\n[{MODEL}] n_p={len(p0)} controller={ci['controller']} switch_stops={ci['switch_stops']} "
      f"branch={int(ci['f'].jacobian_branch_count)}  (fjac active: {ci['f'].forward_jacobian_available()})")
print(f"cost  vbdf={c_v:.8g} (rel {abs(c_v-cref)/abs(cref):.1e})   ref={cref:.8g}")
print("\n gradient (meaningful components) vs converged CVODES reference:")
print(f"  {'component':24s} {'vbdf':>13s} {'rel':>8s} | {'ref':>12s}")
for i in np.where(meaningful)[0]:
    rv = abs(g_v[i] - gref[i]) / (abs(gref[i]) + 1e-30)
    print(f"  {names[i][:24]:24s} {g_v[i]:13.5g} {rv:8.1e} | {gref[i]:12.5g}")
mv = max(abs(g_v[i]-gref[i])/(abs(gref[i])+1e-30) for i in np.where(meaningful)[0])
print(f"\nvbdf adjoint vs converged reference: max meaningful rel-err = {mv:.2e}  "
      f"-> {'PASS' if mv < 0.05 else 'CHECK'}")
