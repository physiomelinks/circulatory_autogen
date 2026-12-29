import numpy as np
import math
import os,sys

from yaml import warnings
import libcellml
import libcuflynx.utilities.libcellml_helper_funcs as cellml
import libcuflynx.utilities.libcellml_utilities as libcellml_utils
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
from libcuflynx.utilities.parameter_names import hoisted_names
import re
import pint
import numdifftools as nd
import scipy.stats.qmc as qmc
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import pandas as pd

class Normalise_class:
    def __init__(self, param_mins, param_maxs, mod_first_variables=0, modVal = 1.0):
        self.param_mins = param_mins
        self.param_maxs = param_maxs
        self.mod_first_variables=mod_first_variables
        self.modVal = modVal

    def normalise(self, x):
        xDim = len(x.shape)
        if xDim == 1:
            y = (x - self.param_mins)/(self.param_maxs - self.param_mins)
        elif xDim == 2:
            y = (x - self.param_mins.reshape(-1, 1))/(self.param_maxs.reshape(-1, 1) - self.param_mins.reshape(-1, 1))
        elif xDim == 3:
            y = ((x.reshape(x.shape[0], -1) - self.param_mins.reshape(-1, 1)) /
                 (self.param_maxs.reshape(-1, 1) - self.param_mins.reshape(-1, 1))).reshape(x.shape[0], x.shape[1],
                                                                                            x.shape[2])
        else:
            raise ValueError(f'normalising not set up for xDim = {xDim}')

        return y

    def unnormalise(self, x):
        xDim = len(x.shape)
        if xDim == 1:
            y = x * (self.param_maxs - self.param_mins) + self.param_mins
        elif xDim == 2:
            y = x * (self.param_maxs.reshape(-1, 1) - self.param_mins.reshape(-1, 1)) + self.param_mins.reshape(-1, 1)
        elif xDim == 3:
            y = (x.reshape(x.shape[0], -1)*(self.param_maxs.reshape(-1, 1) - self.param_mins.reshape(-1, 1)) +
                 self.param_mins.reshape(-1, 1)).reshape(x.shape[0], x.shape[1], x.shape[2])
        else:
            raise ValueError(f'normalising not set up for xDim = {xDim}')
        return y


def obj_to_string(obj, extra='    '):
    return str(obj.__class__) + '\n' + '\n'.join(
        (extra + (str(item) + ' = ' +
                  (obj_to_string(obj.__dict__[item], extra + '    ') if hasattr(obj.__dict__[item], '__dict__') else str(
                      obj.__dict__[item])))
         for item in sorted(obj.__dict__)))

def bin_resample(data, freq_1, freq_ds):

    new_len = len(freq_ds)
    new_data = np.zeros((new_len))
    new_count = 0 
    this_count = 0 
    addup = 0 
    for II in range(0, len(freq_1)):
        
        dist_behind = np.abs(freq_1[II] - freq_ds[new_count])
        dist_infront = np.abs(freq_1[II] - freq_ds[new_count+1])
        if dist_behind < dist_infront:
            addup += data[II]
            this_count += 1
        else:
            if new_count == 0:
                # overwrite with 0th entry of data
                # this ignores some data points directly after 0 frequency
                new_data[0] = data[0]
            else:
                new_data[new_count] = addup / this_count
            addup = data[II]
            this_count = 1 
            new_count += 1

        if new_count == len(freq_ds) - 1:
            # add all remaining data points to this new datapoint and average
            new_data[new_count] = np.sum(data[II+1:]) / len(data[II+1:])
            break

    return new_data

def get_size(obj, seen=None):
    """Recursively finds size of objects"""
    size = sys.getsizeof(obj)
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    # Important mark as seen *before* entering recursion to gracefully handle
    # self-referential objects
    seen.add(obj_id)
    if isinstance(obj, dict):
        size += sum([get_size(v, seen) for v in obj.values()])
        size += sum([get_size(k, seen) for k in obj.keys()])
    elif hasattr(obj, '__dict__'):
        size += get_size(obj.__dict__, seen)
    elif hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray)):
        size += sum([get_size(i, seen) for i in obj])
    return size

_UNIT_REGISTRY = None


def unit_registry():
    """The process's pint UnitRegistry, built on first use (building one takes about a
    second). Shared: do not define units on it."""
    global _UNIT_REGISTRY
    if _UNIT_REGISTRY is None:
        _UNIT_REGISTRY = pint.UnitRegistry()
    return _UNIT_REGISTRY


class UnitConverter:
    def __init__(self):
        self.ureg = unit_registry()
        self.abbreviations = {
            'cm': 'centimeter',
            'mm': 'millimeter',
            'm': 'meter',
            'g': 'gram',
            'kg': 'kilogram',
            's': 'second',
            'ms': 'millisecond',
            'mol': 'mole',
            'L': 'liter',
            'J': 'joule',
            'N': 'newton',
            'A': 'ampere',
            'V': 'volt',
            'Hz': 'hertz',
            'W': 'watt',
            'dim': 'dimensionless'
        }
        self.compound_aliases = {
            'Js': 'joule*second',
            'Vs': 'volt*second',
            'As': 'ampere*second',
            'Ns': 'newton*second',
            'milliJs': 'millijoule*second',
        }

    def expand_compound_unit(self, token):
        # First, check for compound alias with exponent, e.g., Js2
        match = re.match(r'([A-Za-z]+)(\d+)$', token)
        if match and match.group(1) in self.compound_aliases:
            base = match.group(1)
            exponent = match.group(2)
            # Expand the compound alias, then apply exponent to the last unit
            expanded = self.compound_aliases[base]
            # Split expanded into its units (e.g., 'joule*second')
            units = expanded.split('*')
            # Apply exponent to the last unit
            units[-1] = f"{units[-1]}**{exponent}"
            return '*'.join(units)
        # If it's a plain compound alias
        if token in self.compound_aliases:
            return self.compound_aliases[token]
        # Otherwise, expand as before
        units = re.findall(r'[a-zA-Z]+(?:[a-zA-Z])?(?:\d*)', token)
        expanded_parts = []
        for u in units:
            match = re.match(r'([a-zA-Z]+)(\d*)$', u)
            if not match:
                raise ValueError(f"Could not parse unit token: {u}")
            base, exponent = match.groups()
            base_expanded = self.abbreviations.get(base, base)
            if exponent:
                expanded_parts.append(f"{base_expanded}**{exponent}")
            else:
                expanded_parts.append(base_expanded)
        return "*".join(expanded_parts)

    def parse_unit_string(self, unit_str):
        unit_str = unit_str.strip()
        if unit_str in ('', '1'):
            return 'dimensionless'
        if not re.fullmatch(r'[A-Za-z_]\w*', unit_str, re.ASCII):
            raise ValueError(
                f"'{unit_str}' is not a CellML unit name (letters, digits and underscores, not "
                f"starting with a digit); write a ratio with '_per_', e.g. 'm_per_s' for m/s, and "
                f"'dimensionless' for a quantity with no unit")
        parts = unit_str.split('_per_')
        if len(parts) == 2:
            numerator = self.expand_compound_unit(parts[0])
            denominator = self.expand_compound_unit(parts[1])
            return f"{numerator} / {denominator}"
        else:
            return self.expand_compound_unit(unit_str)

    def get_scale_factor(self, from_unit_str, to_unit_str):
        """The factor ``f`` with ``value_in_to_unit = f * value_in_from_unit``.

        Raises AffineUnitsError when the conversion also needs an offset (e.g. kelvin and
        celsius), and ValueError when the units cannot be parsed or are incompatible.
        """
        affine = AffineUnitsError(
            f"Converting {from_unit_str} to {to_unit_str} needs an offset as well as a scale "
            f"factor; couplings between affine units (such as kelvin and celsius) are not "
            f"supported. Use the same units on both sides.")
        if from_unit_str.strip() == to_unit_str.strip():
            return 1.0
        try:
            from_unit = self.ureg(self.parse_unit_string(from_unit_str))
            to_unit = self.ureg(self.parse_unit_string(to_unit_str))
            offset = self.ureg.Quantity(0, from_unit.units).to(to_unit.units).magnitude
            factor = (1 * from_unit).to(to_unit).magnitude
        except pint.OffsetUnitCalculusError:
            raise affine from None
        except pint.DimensionalityError as e:
            raise ValueError(f"Incompatible units: {e}")
        except Exception as e:
            raise ValueError(f"Failed to parse or convert units: {e}")
        if offset != 0:
            raise affine
        return factor


class AffineUnitsError(ValueError):
    """Two units whose conversion needs an offset (e.g. kelvin and celsius)."""

def change_parameter_values_and_save(cellml_file, parameter_names, parameter_values, output_file):
    """
    Load a CellML model, change initial values of specified variables,
    then serialize and save the updated model.

    Args:
      cellml_file: Path to the .cellml file to modify.
      parameter_names: List of variable names to change.
      parameter_values: Corresponding list of new initial values.
      output_file: Optional; where to write the new model. Overwrites original if None.
    """

    if len(parameter_names) != len(parameter_values):
        raise ValueError("Names and values lists must have equal length.")

    # Parse the model
    # parse the model in non-strict mode to allow non CellML 2.0 models
    model = cellml.parse_model(os.path.join(cellml_file), False)
    # resolve imports, in non-strict mode
    importer = cellml.resolve_imports(model, os.path.dirname(cellml_file), False)
    # need a flattened model for analysing
    flat_model = cellml.flatten_model(model, importer)
    model_string = cellml.print_model(flat_model)

    # Update variables
    for name, new_val in zip(parameter_names, parameter_values):
        module, name = os.path.split(name)
        found = False
        for comp_index in range(flat_model.componentCount()):
            comp = flat_model.component(comp_index)
            if comp.name() == 'parameters':
                name_mod = name + '_' + module
            elif comp.name() == 'parameters_global':
                name_mod = name
                pass
            elif comp.name() == module:
                name_mod = name
                pass
            else:
                continue

            if comp.hasVariable(name_mod):
                var = comp.variable(name_mod)
                if var.initialValue() == '':
                    # print(f"Variable '{name_mod}' does not have an initial value in this module, probably defined in another module, such as parameters.")
                    pass
                else:
                    var.setInitialValue(str(new_val))
                    found = True
            # print(comp.variableCount())
            # print([comp.variable(i).name() for i in range(comp.variableCount())])
        if not found:
            # A model hoisted by another generator (HOISTED_PARAMETER_CONVENTIONS): the first
            # name that exists with an initial value is the parameter.
            for hoisted in hoisted_names(module, name):
                comp_name, var_name = hoisted.split('/', 1)
                comp = flat_model.component(comp_name)
                if comp is not None and comp.hasVariable(var_name):
                    var = comp.variable(var_name)
                    if var.initialValue() != '':
                        var.setInitialValue(str(new_val))
                        found = True
                        break
        if not found:
            print(f"Parameter '{name}' not found in any component.")

    # Serialize updated model
    printer = libcellml.Printer()
    new_content = printer.printModel(flat_model)

    # Save to file
    target = output_file 
    with open(target, 'w', encoding='utf-8') as f:
        f.write(new_content)

def calculate_hessian(param_id, AD=False, method="parabola_fit"):    
    """
    Calculate the Hessian matrix of the cost function at the best parameter values.

    Args:
      param_id: An instance of the parameter identification class with a get_cost_from_params method and best_param_vals attribute.
      AD: If True, use automatic differentiation to compute the Hessian.
      method: The method to use for computing the Hessian if AD is False. Options are "numdofftools", "parabola_fit", or "finite_difference".

    Returns:
      Hessian matrix as a 2D numpy array.
    """
    if param_id.best_param_vals is None:
        raise ValueError("Best parameter values must be set in param_id before calculating Hessian.")
    
    # TODO The below is not correct yet. Finbar to fix.

    best_params = param_id.best_param_vals
    n_params = len(best_params)
    hessian = np.zeros((n_params, n_params))
    epsilon = 1e-7  # Small perturbation for finite difference

    # calculate hessian of the lnlikelihood with finite differences
    if method == 'numdifftools_finite_diff':
        hessian = nd.Hessian(param_id.get_lnlikelihood_lnprior_from_params)(best_params)
    elif method == 'parabola_fit':
        hessian = fit_curvature(param_id).hessian
    elif method == 'AD':
        raise NotImplementedError("Automatic differentiation not implemented yet.")
    else:

        print(f"Unknown method '{method}' for Hessian calculation. Defaulting to finite difference.")
        hessian = hessian_fd(param_id.get_lnlikelihood_lnprior_from_params, best_params, eps=epsilon)
    
    return hessian

        
def hessian_fd(f, theta, eps=1e-6):
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    H = np.zeros((n, n))
    
    # Relative step sizes
    h = eps * np.minimum(np.abs(theta), 1.0)
    
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n); ej = np.zeros(n)
            ei[i] = h[i]; ej[j] = h[j]
            
            fpp = f(theta + ei + ej)
            fpm = f(theta + ei - ej)
            fmp = f(theta - ei + ej)
            fmm = f(theta - ei - ej)
            
            H[i, j] = (fpp - fpm - fmp + fmm) / (4 * h[i] * h[j])
            H[j, i] = H[i, j]
    print(h)
    return H

def hessian_gauss_newton(residual, theta, eps=1e-6):
    """
    Calculate the Gauss-Newton approximation of the Hessian matrix.

    Args:
      residuals: Function that returns residuals given parameters.
      theta: Parameter values at which to compute the Hessian.
      eps: Small perturbation for finite difference.
    Returns:
      Hessian matrix as a 2D numpy array.
    """
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    m = len(residual(theta))
    J = np.zeros((m, n))
    
    # Relative step sizes
    h = eps * np.maximum(np.abs(theta), 1.0)
    
    for j in range(n):
        ej = np.zeros(n)
        ej[j] = h[j]
        
        r_plus = residual(theta + ej)
        r_minus = residual(theta - ej)
        
        J[:, j] = (r_plus - r_minus) / (2 * h[j])
    
    H_gn = J.T @ J
    return H_gn

def get_default_inp_data_dict(file_prefix, input_param_file, resources_dir):
    """Build the default configuration dict (equivalent to ``user_inputs.yaml``).

    This is the starting point for driving the pipeline from Python: it returns a
    config dict pre-populated with the defaults, which you then mutate in code
    (e.g. ``inp["sim_time"] = 2``) before passing to the generate/simulate/
    calibrate stages.

    Args:
        file_prefix: Model name prefix; ties together the ``{prefix}_*`` resource
            files in ``resources_dir``.
        input_param_file: Name of the parameters file (``<prefix>_parameters.json``).
        resources_dir: Directory holding the input resources.

    Returns:
        dict: The configuration dict with default values filled in.
    """
    inp_data_dict = {}
    inp_data_dict['file_prefix'] = file_prefix
    inp_data_dict['input_param_file'] = input_param_file
    inp_data_dict['resources_dir'] = str(resources_dir)
    
    yaml_parser = YamlFileParser()
    inp_data_dict = yaml_parser.parse_user_inputs_file(inp_data_dict, obs_path_needed=False, do_generation_with_fit_parameters=False)
    return inp_data_dict

#: fixed, so that a repeated Laplace approximation gives the same covariance
LATIN_HYPERCUBE_SEED = 0


def latin_hypercube_sample_and_evaluate(fun, center, radius, n_samples, param_norm_obj=None,
                                        half_width=None):
    """
        Generate Latin Hypercube samples around a center point, run the function, and return samples and results.
        The samples are the same on every call with the same arguments (fixed seed).
        The range for each parameter is set as:
            scan_min = center[i] - radius * center[i]
            scan_max = center[i] + radius * center[i]
        unless ``half_width`` is given, in which case an absolute per-parameter half-width is used:
            scan_min = center[i] - half_width[i]
            scan_max = center[i] + half_width[i]
        (used to sample a fixed fraction of each parameter's *range* rather than of its value, so a
        wide magnitude range does not make the box collapse for the large-magnitude parameters).
        Args:
            fun: Callable that takes a parameter vector and returns a scalar result.
            center (np.ndarray): Center point for sampling.
            radius (float): Fractional range for each parameter (param_range_factor).
            n_samples (int): Number of samples.
            param_norm_obj (optional): If provided, used to clip samples to parameter bounds.
            half_width (optional): Absolute per-parameter half-width; overrides ``radius``.
        Returns:
            samples (np.ndarray), results (np.ndarray)
    """
    center = np.asarray(center)
    n_params = center.shape[0]
    if half_width is not None:
        half_width = np.asarray(half_width, dtype=float)
        scan_mins = center - half_width
        scan_maxs = center + half_width
    else:
        scan_mins = center - radius * center
        scan_maxs = center + radius * center

    sampler = qmc.LatinHypercube(d=n_params, seed=LATIN_HYPERCUBE_SEED)
    lhs_unit = sampler.random(n=n_samples)
    samples = scan_mins + lhs_unit * (scan_maxs - scan_mins)

    # Optionally clip to parameter bounds if param_norm_obj is present
    if param_norm_obj is not None:
        param_mins = np.asarray(param_norm_obj.unnormalise(np.zeros(n_params)))
        param_maxs = np.asarray(param_norm_obj.unnormalise(np.ones(n_params)))
        samples = np.clip(samples, param_mins, param_maxs)
    results = []
    for i, p in enumerate(samples):
        res = fun(p)
        print(f"Sample {i+1}/{n_samples}: params={p}, result={res}")
        results.append(res)
    results = np.array(results)
    
    return samples, results

def _param_fit_scale(param_id, best_params):
    """Per-parameter scale for the Hessian polynomial fit: the allowed range (max - min) when the
    param-id engine exposes bounds, else the magnitude of the best-fit value. Always strictly
    positive (zero ranges/values fall back to 1) so it can divide the sample coordinates."""
    scale = None
    info = getattr(param_id, 'param_id_info', None)
    if isinstance(info, dict) and 'param_mins' in info and 'param_maxs' in info:
        scale = np.abs(np.asarray(info['param_maxs'], dtype=float)
                       - np.asarray(info['param_mins'], dtype=float))
    if scale is None:
        scale = np.abs(np.asarray(best_params, dtype=float))
    scale = np.asarray(scale, dtype=float)
    scale[~(scale > 0)] = 1.0
    return scale


class CurvatureFit:
    """The curvature of the log-posterior at the best fit, with the fit's own error.

    ``fitted`` is the Hessian in coordinates ``z = (params - best) / scale`` and ``error(u)`` the
    error of the curvature ``u^T fitted u`` along a direction ``u``.

    A parameter's marginal precision (one over its variance) is the precision ``-fitted`` along
    the direction ``u`` in which the other parameters follow it to their best values, so its
    error is ``error(u)``. The parameter is ``identified`` when its marginal precision exceeds
    ``margin`` times that error. When the precision is not positive definite, the variances come
    from the identified parameters alone, and one is identified only if leaving out the others
    changes its marginal precision by less than ``tolerance``: otherwise its variance depends on
    what the fit cannot tell.
    """

    def __init__(self, fitted, error, scale, margin, tolerance=0.1):
        self.scale = scale
        self.hessian = fitted / np.outer(scale, scale)
        self._precision, self._error = -fitted, error
        everything = np.arange(len(scale))
        full, errors = self._marginal(everything)
        ratio = full / errors
        kept = np.flatnonzero(ratio > margin)
        self._block = everything if self._is_positive(everything) else None
        while len(kept) and self._block is None:
            if not self._is_positive(kept):  # leave out the parameter most on the worst direction
                kept = np.delete(kept, np.argmax(np.abs(self._eigen(kept)[1][:, 0])))
                continue
            alone, errors = self._marginal(kept)
            good = ((np.abs(alone - full[kept]) <= tolerance * alone)
                    & (alone > margin * errors))
            if good.all():
                ratio[kept] = alone / errors
                self._block = kept
            kept = kept[good]
        self.identified = np.isin(np.arange(len(scale)), kept)
        self._certainty = float(ratio[kept].min()) if len(kept) else 0.0

    def _is_positive(self, kept):
        """Whether the precision of ``kept`` is positive definite, beyond roundoff."""
        values = self._eigen(kept)[0]
        return bool(values[0] > 1e-12 * values[-1])

    def _eigen(self, kept):
        """Eigenvalues and vectors of the precision of ``kept``, with a unit diagonal."""
        block = self._precision[np.ix_(kept, kept)]
        unit = np.sqrt(np.abs(np.diag(block)))
        unit[unit == 0] = 1.0
        return np.linalg.eigh(block / np.outer(unit, unit))

    def principal_directions(self):
        """The principal directions of the precision, as columns whose largest entry is 1. A
        parameter is scaled by its sd, or by its range when that is less, so that one the data
        hardly constrain does not dominate every direction."""
        unit = np.sqrt(np.maximum(np.abs(np.diag(self._precision)), 1.0))
        directions = np.linalg.eigh(self._precision / np.outer(unit, unit))[1] / unit[:, None]
        return directions / np.abs(directions).max(axis=0)

    def _inverse(self, kept):
        block = self._precision[np.ix_(kept, kept)]
        unit = np.sqrt(np.abs(np.diag(block)))
        unit[unit == 0] = 1.0
        return np.linalg.pinv(block / np.outer(unit, unit), rcond=1e-14) / np.outer(unit, unit)

    def _marginal(self, kept):
        """The marginal precision of each parameter of ``kept``, with the others of ``kept`` free,
        and its error."""
        precision, errors = np.full(len(kept), -np.inf), np.ones(len(kept))
        for i, column in enumerate(self._inverse(kept).T):
            if column[i] != 0:
                u = np.zeros(len(self.scale))
                u[kept] = column / column[i]
                precision[i] = u @ self._precision @ u
                errors[i] = max(self._error(u), np.finfo(float).tiny)
        return precision, errors

    def quality(self):
        """Sorts fits: more parameters identified, then the least certain of them more certain."""
        return int(self.identified.sum()), self._certainty

    def covariance(self):
        """``(covariance, unidentified)``: the covariance of the identified parameters, and the
        indices of the others, whose rows and columns are NaN."""
        kept = np.flatnonzero(self.identified)
        covariance = np.full(self._precision.shape, np.nan)
        if len(kept):
            at = np.searchsorted(self._block, kept)
            covariance[np.ix_(kept, kept)] = (self._inverse(self._block)[np.ix_(at, at)]
                                              * np.outer(self.scale[kept], self.scale[kept]))
        return covariance, [int(i) for i in np.flatnonzero(~self.identified)]


def fit_curvature(param_id):
    """The ``CurvatureFit`` at ``param_id.best_param_vals``.

    The first fit is a quadratic fitted to a Latin hypercube within 2% of each parameter's range,
    with the standard error of its coefficients. Sampling and fitting are in coordinates
    normalised by the range: the parameters span a wide magnitude range (3compartment
    ~1e-9..1e8), and a raw-space fit would be pure roundoff (#293). Samples are clipped to the
    bounds, outside which the uniform prior is -inf.

    When that does not identify every parameter, 2% may be too wide or too narrow for the
    posterior, so the curvature is measured by central differences (``_CentralDifferences``),
    along the parameters and then, if some are still not identified, along the principal
    directions of that result, where a narrow ridge is resolved. The fit that identifies the most
    is returned.
    """
    best = np.asarray(param_id.best_param_vals, dtype=float)
    n_params = len(best)
    scale = _param_fit_scale(param_id, best)
    norm = getattr(param_id, 'param_norm_obj', None)
    log_posterior = param_id.get_lnlikelihood_lnprior_from_params

    samples, values = latin_hypercube_sample_and_evaluate(
        log_posterior, best, radius=None, half_width=0.02 * scale, param_norm_obj=norm,
        n_samples=max(30, 2 * (1 + n_params + n_params * (n_params + 1) // 2)))
    fitted, error = _fit_quadratic((samples - best) / scale, values)
    result = CurvatureFit(fitted, error, scale, margin=5)
    if result.identified.all():
        return result
    print('The curvature of the cost does not identify every parameter: measuring it by central '
          'differences around the best fit.')
    lower, upper = np.full(n_params, -np.inf), np.full(n_params, np.inf)
    if norm is not None:
        lower = (norm.unnormalise(np.zeros(n_params)) - best) / scale
        upper = (norm.unnormalise(np.ones(n_params)) - best) / scale
    differences = _CentralDifferences(lambda z: log_posterior(best + scale * z), lower, upper)
    basis = np.eye(n_params)
    for _ in range(2):
        fitted, error = differences.hessian(basis)
        if not np.all(np.isfinite(fitted)):
            break
        refit = CurvatureFit(fitted, error, scale, margin=3)
        result = max(result, refit, key=CurvatureFit.quality)
        if refit.identified.all():
            break
        basis = refit.principal_directions()
    return result


class _CentralDifferences:
    """The Hessian of ``function(z)`` at ``z = 0`` by central differences, and its error.

    The step along each direction is the one that lowers the function by about ``DROP`` (more
    when its noise is large), at most ``MAX_STEP``. The differences are taken at that step and at
    twice it: the two are extrapolated to a zero step, and their change is the error, with the
    noise's share. A curvature that comes only from higher-order terms grows with the step, so
    its error is as large as itself. Near a bound the centre is moved inwards, by as much as the
    points need.
    """

    DROP, MAX_STEP, MIN_STEP = 0.01, 0.1, 1e-7

    def __init__(self, function, lower, upper):
        # just inside the bounds, so that roundoff leaves no point outside them
        self._function, self._lower, self._upper = function, lower + 1e-9, upper - 1e-9
        self._values = {}
        self._noise = self._measure_noise()
        self._drop = min(max(self.DROP, 100 * self._noise), 0.5)

    def _at(self, z):
        key = tuple(z)
        if key not in self._values:
            self._values[key] = float(self._function(z))
        return self._values[key]

    def _centre(self, reach):
        """The point nearest 0 with ``reach`` to each bound (midway when there is no room)."""
        low, high = self._lower + reach, self._upper - reach
        middle = np.where(low > high, 0.5 * (low + high), 0.0)
        return np.where(low > high, middle, np.clip(0.0, low, np.maximum(low, high)))

    def _second_difference(self, move):
        centre = self._centre(np.abs(move))
        return self._at(centre + move) + self._at(centre - move) - 2 * self._at(centre)

    def _measure_noise(self):
        """The standard deviation of the noise of ``function``, from steps too small for its
        curvature to show."""
        n = len(self._lower)
        moves = 1e-7 * np.random.default_rng(0).uniform(0.5, 1, (3, n))
        second = np.array([self._second_difference(move) for move in moves])
        roundoff = 4 * np.finfo(float).eps * abs(self._at(np.zeros(n)))
        return max(float(np.sqrt(np.mean(second ** 2) / 6)), roundoff)

    def _step(self, direction):
        step = 0.01
        for _ in range(8):
            drop = 0.5 * abs(self._second_difference(step * direction))
            if self._drop / 3 < drop < 3 * self._drop:
                break
            factor = np.sqrt(self._drop / drop) if drop > 0 else 10
            new = np.clip(step * np.clip(factor, 0.1, 10) if np.isfinite(factor) else step / 10,
                          self.MIN_STEP, self.MAX_STEP)
            if new == step:
                break
            step = new
        return step

    def _curvatures(self, moves):
        """``M`` with ``M[i, j] = moves[i]^T H moves[j]``."""
        n = len(moves)
        curvatures = np.diag([self._second_difference(move) for move in moves])
        for i in range(n):
            for j in range(i):
                both = self._second_difference(moves[i] + moves[j])
                curvatures[i, j] = curvatures[j, i] = 0.5 * (both - curvatures[i, i]
                                                             - curvatures[j, j])
        return curvatures

    def hessian(self, basis):
        """``(hessian, error)`` from differences along the columns of ``basis``; ``error(u)`` is
        the error of ``u^T hessian u``."""
        moves = np.array([self._step(v) * v for v in basis.T])
        near, far = self._curvatures(moves), self._curvatures(2 * moves) / 4
        # the leading error grows with the square of the step when the centre stays at 0
        reach = 4 * np.abs(moves).max(axis=0)
        centred = np.all(self._centre(reach) == 0)
        extrapolated = (4 * near - far) / 3 if centred else near
        to_moves = np.linalg.inv(moves.T)

        def error(u):
            w = to_moves @ u
            noise = 3 * self._noise * (w @ w)
            return float(abs(w @ (near - far) @ w) + noise)

        return to_moves.T @ extrapolated @ to_moves, error


def _fit_quadratic(samples, values):
    """Least-squares fit of a quadratic to ``(samples, values)``: ``(hessian, error)``, where
    ``error(u)`` is the standard error of ``u^T hessian u`` from the fit's residual."""
    n_params = samples.shape[1]
    X = PolynomialFeatures(degree=2).fit_transform(samples)  # 1, x_i, then x_i x_j for i <= j
    model = LinearRegression(fit_intercept=False).fit(X, np.ravel(values))
    rows, columns = np.triu_indices(n_params)
    hessian = np.zeros((n_params, n_params))
    hessian[rows, columns] = model.coef_[-len(rows):]
    hessian = hessian + hessian.T
    roundoff = 4 * np.finfo(float).eps * float(np.max(np.abs(values)))

    def error(u):
        dof = len(X) - X.shape[1]
        if dof <= 0:
            return np.inf
        residual = np.ravel(values) - X @ model.coef_
        # u^T hessian u = gradient . coefficients
        gradient = np.zeros(X.shape[1])
        gradient[-len(rows):] = 2 * u[rows] * u[columns]
        spread = np.linalg.pinv(X).T @ gradient
        # the residual of an exact fit is less than the roundoff of the values
        noise = max(np.sqrt(residual @ residual / dof), roundoff)
        return float(noise * np.sqrt(spread @ spread))

    return hessian, error


def extract_hessian_from_samples(samples, losses, plot_dir=None, scale=None, center=None):
    """
    Fits a 2nd degree polynomial to (samples, losses)
    and returns the reconstructed Hessian matrix.

    When ``scale`` (and optionally ``center``) are given, the fit is done in normalised
    coordinates ``z = (sample - center) / scale`` -- keeping the design matrix well-conditioned for
    parameters spanning a wide magnitude range -- and the recovered Hessian is transformed back to
    the raw parameter space via ``H[i,j] = H_z[i,j] / (scale_i * scale_j)`` (the second derivative
    is unaffected by the centre shift). Issue #293.
    """
    samples = np.asarray(samples, dtype=float)
    if scale is not None:
        scale = np.asarray(scale, dtype=float)
        centre = np.asarray(center, dtype=float) if center is not None else np.zeros(samples.shape[1])
        samples = (samples - centre) / scale

    hessian, _ = _fit_quadratic(samples, losses)

    # Transform the Hessian from the normalised fit coordinates back to raw parameter space:
    # d2L/dp_i dp_j = (d2L/dz_i dz_j) * (dz_i/dp_i)(dz_j/dp_j) = H_z[i,j] / (scale_i scale_j).
    if scale is not None:
        hessian = hessian / np.outer(scale, scale)

    return hessian



