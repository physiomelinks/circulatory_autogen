'''
Checks every discretiser and solver pair passes: its error against a known solution falls at the
expected order as the grid is refined.

* :func:`residual` substitutes a candidate exact solution into a definition's equations, so a
  reference solution is itself checked before it checks a solver.
* :func:`convergence_study` runs a solve at a series of grid spacings and returns the errors and
  the observed orders between successive spacings.
'''

import numpy as np
import sympy as sp

from libcuflynx.pde.definition import T


def residual(pde, exact, domain, membrane_outputs=None):
    '''``{field: lhs - rhs}`` simplified, with each field replaced by ``exact[field]`` (a SymPy
    expression in the coordinates and ``t``), the parameters by their values on ``domain``, and each
    membrane output by ``membrane_outputs[name]`` (its closed form in the fields). All zero
    when ``exact`` solves the equations.'''
    values = {pde.symbols[k]: v for k, v in pde.domain_parameters(domain).items()}
    fields = {pde.function(f): exact[f] for f in pde.fields}
    outputs = {pde.symbols[k]: v for k, v in (membrane_outputs or {}).items()}
    out = {}
    for f in pde.fields:
        lhs = pde.time_coefficients[f] * sp.Derivative(pde.function(f), T)
        expr = (lhs - pde.rhs[f]).subs(outputs).subs(fields).doit().subs(values)
        out[f] = sp.simplify(expr)
    return out


def boundary_residual(pde, exact):
    '''``{(domain, boundary, field): residual}`` of each boundary condition with each field
    replaced by ``exact[field]`` (in the coordinates and t), on that boundary; all zero when
    ``exact`` meets them.'''
    out = {}
    for bc in pde.boundary_conditions:
        values = {pde.symbols[k]: v for k, v in pde.domain_parameters(bc.domain).items()}
        mesh = pde.domain(bc.domain).mesh
        axis, upper = mesh.boundaries[bc.boundary]
        x = pde.coordinates[axis]
        u = exact[bc.field]
        if bc.type == 'neumann':
            u = sp.diff(u, x) * (1 if upper else -1)
        at = (mesh.upper if upper else mesh.lower)[axis]
        out[(bc.domain, bc.boundary, bc.field)] = sp.simplify(
            (u.subs(x, at) - bc.value).subs(values))
    return out


def observed_orders(spacings, errors):
    '''The order of convergence between each pair of successive (spacing, error):
    log(e1 / e2) / log(h1 / h2).'''
    h, e = np.asarray(spacings, float), np.asarray(errors, float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def convergence_study(solve, error, spacings):
    '''Run ``solve(h)`` at each spacing ``h`` and measure ``error(h, solution)``. Returns
    ``(errors, orders)``, ``orders`` from :func:`observed_orders`.'''
    errors = [error(h, solve(h)) for h in spacings]
    return np.array(errors), observed_orders(spacings, errors)
