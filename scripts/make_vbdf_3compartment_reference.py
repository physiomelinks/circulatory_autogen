"""Generate the converged reference that tests/test_vbdf_driver.py checks the vbdf gradient of
3compartment against (tests/data/references/vbdf_3compartment_reference.json).

The setup is the test's own: the 3compartment model built by the test's builder
(``_build_3compartment_pid``) from the shipped parameters, params_for_id and obs data, over the
time window below. The reference is independent of AADC and aadc-ode: the same model generated
as ``casadi_python`` and integrated by CVODES (through CasADi) at tight tolerances, with the
pipeline's own cost (``get_cost_from_params``: time grid, operations, weights, denominator), and
the gradient as a central finite difference of that cost. It is computed at two tolerances and
two FD steps; the spread over those four is stored per component as the reference's own
uncertainty.

    python scripts/make_vbdf_3compartment_reference.py            # ~1 min, one core

Re-run it whenever the setup in this file, the 3compartment resources or the pipeline's cost
change; the test refuses a fixture whose p0 differs from the model it builds.
"""
import argparse
import datetime
import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
FIXTURE = os.path.join(REPO, 'tests', 'data', 'references', 'vbdf_3compartment_reference.json')

# The setup the test builds. One beat of transient (pre_time) then one scored beat (T = 1 s).
SETUP = dict(pre_time=1.0, sim_time=1.0, dt=0.01)
RTOLS = (1e-10, 1e-11)       # the reference is the last; the spread covers both
ATOL_FACTOR = 1e-6           # abstol = rtol * 1e-6 (the states are volumes ~1e-4 m3)
FD_RELS = (1e-4, 1e-5)       # the reference is the first; the spread covers both


def cvodes_pid(tmp, T, rtol):
    """The test's 3compartment setup as a casadi_python model on CVODES at ``rtol``."""
    return T._build_3compartment_pid(
        tmp, os.path.join(REPO, 'resources'), model_type='casadi_python',
        solver='casadi_integrator',
        solver_info={'method': 'cvodes', 'rtol': rtol, 'atol': rtol * ATOL_FACTOR, 'jit': False},
        **SETUP)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=FIXTURE)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, 'tests'))
    import test_vbdf_driver as T

    t0 = time.time()
    rows, names, p0 = [], None, None
    for rtol in RTOLS:
        pid = cvodes_pid(pathlib.Path(tempfile.mkdtemp(prefix='vbdf3cref_')), T, rtol)
        if p0 is None:
            p0 = T._p_vector(pid)
            names = [n[0] if isinstance(n, (list, tuple)) else n
                     for n in pid.param_id_info['param_names']]
        cost = float(pid.get_cost_from_params(p0))
        fd = {}
        for rel in FD_RELS:
            g = np.zeros(len(p0))
            for i in range(len(p0)):
                h = rel * abs(p0[i])
                up = p0.copy(); up[i] += h
                dn = p0.copy(); dn[i] -= h
                g[i] = (float(pid.get_cost_from_params(up))
                        - float(pid.get_cost_from_params(dn))) / (2 * h)
            fd[repr(rel)] = g.tolist()
            print(f'rtol {rtol:g} fd {rel:g}: {g}', flush=True)
        rows.append(dict(rtol=rtol, atol=rtol * ATOL_FACTOR, cost=cost, fd=fd))
        print(f'rtol {rtol:g}: cost {cost!r}  ({time.time() - t0:.0f} s)', flush=True)

    ref = rows[-1]
    grad = np.asarray(ref['fd'][repr(FD_RELS[0])])
    all_g = np.array([r['fd'][repr(rel)] for r in rows for rel in FD_RELS])
    spread = np.max(np.abs(all_g - grad), axis=0) / np.abs(grad)
    out = dict(
        model='3compartment', setup=SETUP, param_names=names, p0=p0.tolist(),
        cost=ref['cost'], grad=grad.tolist(), grad_rel_spread=spread.tolist(),
        cost_rel_spread=abs(rows[0]['cost'] - ref['cost']) / abs(ref['cost']),
        method=(f'pipeline cost (get_cost_from_params) of the casadi_python model on CVODES, '
                f'abstol = rtol*{ATOL_FACTOR:g}; gradient = central FD; reference = '
                f'rtol {RTOLS[-1]:g}, FD rel {FD_RELS[0]:g}; spread over rtol {list(RTOLS)} x '
                f'FD rel {list(FD_RELS)}'),
        rows=rows, generated=datetime.date.today().isoformat(),
        generator='scripts/make_vbdf_3compartment_reference.py',
        seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', a.out, 'grad', grad, 'spread', spread)


if __name__ == '__main__':
    main()
