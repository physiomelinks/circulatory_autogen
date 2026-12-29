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
        # Sample AND fit in range-normalised parameter coordinates. The parameters span a wide
        # magnitude range (3compartment ~1e-9..1e8), which breaks the raw-space fit two ways:
        #   * a step of 0.1% of each parameter's *value* is a wildly different -- and, for the
        #     large-magnitude parameters, vanishingly small -- fraction of its allowed range, so
        #     the cost barely moves and the recovered curvature is dominated by solver noise;
        #   * a raw-space degree-2 design matrix has columns spanning ~1e32 (E_lvA^2 vs C^2), so
        #     the least-squares solve is pure round-off.
        # Both give an indefinite Hessian with non-positive diagonal even for identifiable
        # parameters. Sampling a fixed fraction of each parameter's *range* (so every coordinate
        # moves comparably and resolvably) and fitting in those normalised coordinates fixes both;
        # the Hessian is transformed straight back to raw parameter space. Issue #293.
        scale = _param_fit_scale(param_id, best_params)
        # Clip samples to the parameter bounds: outside them the uniform prior is -inf, which would
        # poison the quadratic fit if a best-fit parameter sits within the sampling half-width of a
        # bound.
        samples, losses = latin_hypercube_sample_and_evaluate(
            param_id.get_lnlikelihood_lnprior_from_params, best_params, radius=0.001,
            n_samples=30, half_width=0.02 * scale,
            param_norm_obj=getattr(param_id, 'param_norm_obj', None))
        hessian = extract_hessian_from_samples(samples, losses, param_id.output_dir,
                                               scale=scale, center=best_params)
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

def latin_hypercube_sample_and_evaluate(fun, center, radius, n_samples, param_norm_obj=None,
                                        half_width=None):
    """
        Generate Latin Hypercube samples around a center point, run the function, and return samples and results.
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

    sampler = qmc.LatinHypercube(d=n_params)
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

    # # Save samples and losses to CSV
    # df = pd.DataFrame(samples, columns=[f"x{i}" for i in range(samples.shape[1])])
    # df["loss"] = losses
    # if plot_dir is not None:
    #     os.makedirs(plot_dir, exist_ok=True)
    #     csv_path = os.path.join(plot_dir, "samples_and_losses.csv")
    # else:
    #     csv_path = "samples_and_losses.csv"
    # df.to_csv(csv_path, index=False)

    # 1. Prepare Polynomial Features (degree=2)
    # This generates [1, x1, x2, x1^2, x1*x2, x2^2]
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(samples)
    
    # 2. Fit the linear regression: Loss = Coefs * X_poly
    model = LinearRegression(fit_intercept=False)
    model.fit(X_poly, losses.ravel())
    coeffs = model.coef_
    
    # 3. Map coefficients back to a Hessian Matrix
    n_params = samples.shape[1]
    hessian = np.zeros((n_params, n_params))
    
    # Get the feature names to map coefficients correctly
    feature_names = poly.get_feature_names_out()
    
    # Map the coefficients back to the Hessian matrix
    for val, name in zip(coeffs, feature_names):
        # Quadratic terms (e.g., 'x0^2')
        if '^2' in name:
            idx = int(name.split('x')[1].split('^')[0])
            hessian[idx, idx] = val * 2  # Factor of 2 from Taylor Expansion
        
        # Interaction terms (e.g., 'x0 x1')
        elif ' ' in name:
            parts = name.split(' ')
            idx1 = int(parts[0].replace('x', ''))
            idx2 = int(parts[1].replace('x', ''))
            hessian[idx1, idx2] = val
            hessian[idx2, idx1] = val # Maintain symmetry

    # Transform the Hessian from the normalised fit coordinates back to raw parameter space:
    # d2L/dp_i dp_j = (d2L/dz_i dz_j) * (dz_i/dp_i)(dz_j/dp_j) = H_z[i,j] / (scale_i scale_j).
    if scale is not None:
        hessian = hessian / np.outer(scale, scale)

    return hessian



