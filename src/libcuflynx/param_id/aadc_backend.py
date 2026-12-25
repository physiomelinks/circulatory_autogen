"""AADC (Matlogica) tape-based cost and gradient for the param-id classes.

The AADC backend records the forward integration on a tape and replays it, so the cost has
to be re-implemented on that tape rather than reusing the generic cost-assembly path -- both
the cost and its gradient then come out of one tape evaluation and cannot drift apart. That
is why this module, unlike casadi_backend and fsa_backend, calls no generic method of the
param-id object at all: it needs only ``pid.sim_helper`` and the raw obs/protocol/param
dicts.

``cost_and_grad(pid, param_vals)`` takes the param-id object as its first argument. Nothing
here imports ``param_id.paramID``; the module imports standalone.

AADC is optional third-party proprietary software. It is imported lazily inside
``cost_on_tape`` (i.e. only once a tape is actually being recorded), exactly as before the
extraction -- hoisting it to module scope would change when ImportError surfaces on a
machine without AADC.
"""
import warnings

import numpy as np

# The methods whose forward integration the tape can record step-for-step. Defined in
# parsers.PrimitiveParsers alongside SOLVER_SCHEMA['ad_suitable_methods'], which is derived from
# it, so the advertised menu and the check enforced here cannot drift.
from libcuflynx.parsers.PrimitiveParsers import AADC_TAPE_CONSISTENT_METHODS as TAPE_CONSISTENT_METHODS
from libcuflynx.protocol_runners.derived_series import refuse_derived_operands
from libcuflynx.solver_wrappers.param_grouping import as_name_list
from libcuflynx.solver_wrappers.computed_states import recompute_computed_constants
BDF_NEWTON_METHOD = 'bdf_newton'
SEMI_IMPLICIT_SIGNED_METHOD = 'semi_implicit_signed'
GRADIENT_STRATEGIES = ('tape', 'kernel', 'vbdf')
DEFAULT_GRADIENT_STRATEGY = 'tape'


def _vbdf_available():
    """True when the installed aadc-ode is new enough for the variable-order BDF
    driver (``_cost_and_grad_vbdf``): aadc-ode >= 0.15 exposes ``vbdf`` (with the
    ``controller`` / ``switch_stops`` options the switching models need) and the
    ``VbdfIntegrator`` with ``adjoint_multi``. Older aadc-ode (the 0.6.x line the
    'kernel' strategy targets) has neither, so a config asking for 'vbdf' there
    falls back to 'kernel' rather than crashing a calibration mid-run."""
    try:
        import aadc_ode
    except Exception:
        return False
    vbdf = getattr(aadc_ode, 'vbdf', None)
    if vbdf is None or not hasattr(vbdf, 'make_options') or not hasattr(vbdf, 'nominal_scale'):
        return False
    _c = getattr(aadc_ode, '_aadcode', None)
    VI = getattr(_c, 'VbdfIntegrator', None)
    if VI is None or not hasattr(VI, 'adjoint_multi'):
        return False
    # controller / switch_stops are the switching-model options (aadc-ode >= 0.15);
    # refuse to advertise vbdf on a build that predates them.
    try:
        o = vbdf.make_options(controller='cvode', switch_stops='auto')
        return o.controller == 'cvode' and o.switch_stops == 'auto'
    except Exception:
        return False


def resolve_gradient_strategy(method, solver_info):
    """Resolve a configured method to ``(semi_implicit_signed, strategy)``.

    Returns ``None`` for any method that is not ``semi_implicit_signed``, so the caller can fall
    through to the other gradient paths.
    """
    if method != SEMI_IMPLICIT_SIGNED_METHOD:
        return None

    strategy = (solver_info or {}).get('gradient_strategy') or DEFAULT_GRADIENT_STRATEGY
    if strategy not in GRADIENT_STRATEGIES:
        raise ValueError(
            f"solver_info['gradient_strategy'] must be one of {list(GRADIENT_STRATEGIES)}, got "
            f"{strategy!r}. It selects how '{SEMI_IMPLICIT_SIGNED_METHOD}' evaluates its "
            f"gradient; the integration is the same either way.")
    return SEMI_IMPLICIT_SIGNED_METHOD, strategy


def refuse_grouped_entries(param_id_info, allow_grouped=False):
    """Raise for a params_for_id entry the AADC gradient cannot differentiate.

    The tape marks one input per entry, so a grouped row (one value shared by several
    parameters) or a modifier (``modifies``) would get the gradient of its first member only,
    and a modifier's members would be set to theta itself rather than through its function
    (#391; support is #372). ``allow_grouped`` is set for gradient_strategy 'vbdf', which
    differentiates every target of a grouped row; modifiers are refused on every path.
    """
    grouped = [] if allow_grouped else [
        names for names in param_id_info["param_names"]
        if isinstance(names, (list, tuple)) and len(names) > 1]
    modifiers = [mod["name"] for mod in param_id_info.get("modifiers") or []]
    if not grouped and not modifiers:
        return
    what = []
    if modifiers:
        what.append(f"modifier entries {modifiers}")
    if grouped:
        what.append(f"grouped rows {[list(g) for g in grouped]}")
    vbdf_hint = ("" if modifiers else
                 ". For grouped rows, solver_info method 'semi_implicit_signed' with "
                 "gradient_strategy 'vbdf' (aadc-ode >= 0.15) differentiates every target")
    raise NotImplementedError(
        f"the AADC gradient (model_type aadc_python with do_ad) does not support "
        f"{' or '.join(what)} in params_for_id yet. Use model_type casadi_python or cellml with "
        f"CVODE_myokit, whose gradients support them, or set do_ad: false{vbdf_hint}.")


def _has_grouped_rows(param_id_info):
    return any(isinstance(names, (list, tuple)) and len(names) > 1
               for names in param_id_info["param_names"])


def refuse_multi_segment_protocol(protocol_info):
    """Raise for a protocol the AADC gradient cannot represent.

    Every AADC gradient path -- the standard tape, ``bdf_newton`` and both strategies of
    ``semi_implicit_signed`` -- integrates one straight-line segment and scores it against the
    experiment-0 / sub-experiment-0 observables and weights. A protocol with several cost
    experiments or sub-experiments resets the state and changes parameters per segment, so
    using the first segment would silently differentiate (and, under do_ad, minimise) a different
    cost. A prediction/validation-only experiment is not part of the cost and does not count.
    Support is #258.
    """
    if not protocol_info:
        return
    num_experiments = protocol_info.get("num_experiments", 1)
    num_sub_per_exp = list(protocol_info.get("num_sub_per_exp", [1]))
    from libcuflynx.parsers.PrimitiveParsers import cost_experiment_idxs
    if cost_experiment_idxs(protocol_info) == [0] and num_sub_per_exp[0] == 1:
        return
    if num_experiments > 1 or any(n > 1 for n in num_sub_per_exp):
        raise NotImplementedError(
            f'the AADC gradient cannot represent a protocol with {num_experiments} '
            f'experiment(s) and sub-experiment counts {list(num_sub_per_exp)}: every AADC '
            f'gradient method integrates a single straight-line segment. Use a '
            f'single-experiment obs_data, or turn off do_ad.')


def prepare_first_segment(sim_helper, protocol_info, id_param_names=None, id_param_vals=None):
    """Put the helper at the start of the segment the AADC gradient integrates (#267).

    Every AADC gradient path reads the horizon (``pre_steps``/``n_steps``), the initial state
    (``states``) and the constants straight off the helper, so they have to be the ones the
    forward cost uses. The forward path sets them per experiment (ProtocolExecutor: reset_states,
    update_times, then the first sub-experiment's params_to_change); the gradient used whatever
    the helper last held -- after an offline warm-up that was the warm-up's horizon (130 steps
    instead of 500 on Lotka-Volterra with offline_pre_time 1.3 s and sim_time 5 s), and after a
    forward run the defaults without params_to_change. Same steps as ProtocolExecutor, for the
    one cost experiment's first segment; a protocol without times (hand-built) is left alone.
    A null params_to_change value is the model's value, or the calibrated one in
    ``id_param_vals``.
    """
    if not protocol_info or not protocol_info.get('sim_times') or \
            protocol_info.get('pre_times') is None:
        return
    from libcuflynx.parsers.PrimitiveParsers import cost_experiment_idxs
    exp_idx = (cost_experiment_idxs(protocol_info) or [0])[0]
    sim_helper.reset_states()
    sim_helper.update_times(sim_helper.dt, 0.0, float(protocol_info['sim_times'][exp_idx][0]),
                            float(protocol_info['pre_times'][exp_idx]))
    params_to_change = protocol_info.get('params_to_change') or {}
    if params_to_change:
        from libcuflynx.protocol_runners.protocol_executor import (
            model_values, null_keys, protocol_values)
        nulls = model_values(sim_helper, null_keys(params_to_change), id_param_names,
                             id_param_vals)
        sim_helper.set_param_vals(list(params_to_change.keys()),
                                  protocol_values(params_to_change, exp_idx, 0, nulls),
                                  change_states=True)


def cost_and_grad(pid, param_vals):
    """Compute J(p) and ∇J(p) via AADC.

    For tape-consistent methods (rk4, semi_implicit, etc.): records the entire
    ODE integration + cost on an AADC tape and gets the gradient via one reverse pass.

    For bdf_newton: uses Newton forward solve with VFJ Jacobian + accumulated IFT
    sensitivity. No full tape — just a small kernel for compute_rates, replayed per step.
    This is the AADC analogue of CasADi's symbolic BDF with rootfinder + IFT.
    """
    # gradient_strategy 'vbdf' differentiates every target of a grouped row; every other path
    # takes one AD input per row. The solver_info is read only when there is a group to allow.
    allow_grouped = False
    if _has_grouped_rows(pid.param_id_info):
        signed = resolve_gradient_strategy(
            pid.sim_helper.solver_info.get('method', 'adaptive_rk45'), pid.sim_helper.solver_info)
        allow_grouped = signed is not None and signed[1] == 'vbdf' and _vbdf_available()
    refuse_grouped_entries(pid.param_id_info, allow_grouped=allow_grouped)
    # Before the method dispatch, so bdf_newton and semi_implicit_signed refuse too: they read
    # only the first segment's observables and weights (#258).
    refuse_multi_segment_protocol(getattr(pid, 'protocol_info', None))
    # The tape computes its own cost and operands, so it never sees a derived series.
    refuse_derived_operands(pid, "AADC (model_type aadc_python with do_ad)", rejects_too=True)
    # Common setup: resolve param names and set values
    param_names_raw = pid.param_id_info["param_names"]
    param_names = []
    for pn in param_names_raw:
        if isinstance(pn, (list, tuple)):
            param_names.append(pn[0])
        else:
            param_names.append(pn)

    pid.sim_helper.set_param_vals(param_names_raw, param_vals)
    prepare_first_segment(pid.sim_helper, getattr(pid, 'protocol_info', None), param_names_raw,
                          param_vals)
    pid.sim_helper._ad_param_names = list(param_names)

    ad_indices = []
    for pname in param_names:
        kind, idx = pid.sim_helper._resolve_name(pname)
        if kind == "var":
            ad_indices.append(idx)
        elif kind == "state":
            raise ValueError(f"Param '{pname}' resolves to a state, not a variable.")
        else:
            raise ValueError(f"Param '{pname}' not found by name resolver.")
    pid.sim_helper._ad_param_var_indices = ad_indices

    method = pid.sim_helper.solver_info.get('method', 'adaptive_rk45')
    signed = resolve_gradient_strategy(method, pid.sim_helper.solver_info)
    if method == BDF_NEWTON_METHOD:
        return _cost_and_grad_bdf_newton(pid, param_vals)
    # One method, two execution strategies. The legacy names carried the strategy in the method
    # itself; they still select it, so old configs keep working (issue #346).
    if signed is not None:
        strategy = signed[1]
        if strategy == 'vbdf':
            # The variable-order BDF driver (aadc-ode >= 0.15). If the installed
            # aadc-ode is older, drop to 'kernel' with a warning rather than fail
            # a running calibration: 'kernel' is the previous aadc-ode path and
            # computes the same quantity, just slower and with a frozen Jacobian.
            if _vbdf_available():
                return _cost_and_grad_vbdf(pid, param_vals)
            # Loud, not silent: the user explicitly asked for 'vbdf' and is NOT getting it.
            # Falling back quietly would hand back the fixed-step frozen-diagonal 'kernel'
            # gradient the whole strategy exists to replace, with no sign anything changed
            # (review finding I1). Name the requested strategy, the exact requirement, and
            # what is actually running instead.
            _installed = None
            try:
                import aadc_ode as _ao
                _installed = getattr(_ao, '__version__', None)
            except Exception:
                _installed = 'not installed'
            warnings.warn(
                "gradient_strategy='vbdf' is NOT available with the installed aadc-ode "
                f"(version {_installed}); it needs aadc-ode >= 0.15 (the adaptive variable-order "
                "BDF with the controller/switch_stops options). Falling back to "
                "gradient_strategy='kernel' -- the previous fixed-step, frozen-diagonal path, "
                "whose cost sits at a fixed offset and whose gradient is biased. Install "
                "aadc-ode >= 0.15 to get the vbdf driver.",
                stacklevel=2)
            return _cost_and_grad_bdf_kernel(pid, param_vals)
        if strategy == 'kernel':
            return _cost_and_grad_bdf_kernel(pid, param_vals)
        return _cost_and_grad_bdf_tape(pid, param_vals)
    if method not in TAPE_CONSISTENT_METHODS:
        raise ValueError(
            f"solver method '{method}' cannot be recorded on an AADC tape, so the forward "
            f"solve and the gradient would integrate different systems. With do_ad, use one "
            f"of {list(TAPE_CONSISTENT_METHODS)} or '{BDF_NEWTON_METHOD}' (for stiff models).")

    # Build cost function that works with idouble on tape.
    # Receives: final state (list of idouble), params (list of idouble),
    # and optionally the full trajectory (list of lists of idouble).
    obs_info = pid.obs_info
    sim_helper = pid.sim_helper
    operation_funcs = pid.operation_funcs_dict
    cost_funcs = pid.cost_funcs_dict
    cost_types = pid.cost_type

    num_experiments = pid.protocol_info["num_experiments"] if pid.protocol_info else 1
    num_sub_per_exp = pid.protocol_info["num_sub_per_exp"] if pid.protocol_info else [1]

    # The tape cost (cost_on_tape below) reproduces observables whose operand is a state or an
    # algebraic variable (recomputed on the tape from the states), as a constant with operation
    # max/min/mean/max_minus_min or a final value, or as a series. Any other observable would
    # drop out of the tape cost, making its gradient that of a different function than the one
    # being minimised, so it is refused below.
    def _operand_is_tapeable(op):
        """Check if an operand can be represented on the AADC tape.

        Returns True for states (directly on tape) and algebraic variables
        (computable from states via compute_variables on tape).
        """
        kind, _ = pid.sim_helper._resolve_name(op)
        return kind in ('state', 'var')

    supported_const_ops = (None, 'max', 'min', 'mean', 'max_minus_min')
    operand_names_o = pid.obs_info.get("operands", []) if pid.obs_info else []
    operations_o = pid.obs_info.get("operations", []) if pid.obs_info else []
    data_types_o = pid.obs_info.get("data_types", []) if pid.obs_info else []

    # Collect which algebraic variable indices are needed on tape
    needed_var_indices = set()
    for jj in range(len(operand_names_o)):
        op = operand_names_o[jj][0] if isinstance(operand_names_o[jj], (list, tuple)) \
            else operand_names_o[jj]
        kind, idx = pid.sim_helper._resolve_name(op)
        if kind == 'var':
            needed_var_indices.add(idx)
    needed_var_indices = sorted(needed_var_indices)
    # Store on sim_helper so the tape recording can use it
    pid.sim_helper._needed_var_indices = needed_var_indices

    untaped = []
    for jj in range(len(operand_names_o)):
        op = operand_names_o[jj][0] if isinstance(operand_names_o[jj], (list, tuple)) \
            else operand_names_o[jj]
        dtype = data_types_o[jj] if jj < len(data_types_o) else 'constant'
        oper = operations_o[jj] if jj < len(operations_o) else None
        if dtype == 'constant':
            if not _operand_is_tapeable(op) or oper not in supported_const_ops:
                untaped.append(f"{op} (op={oper})")
        elif dtype == 'series':
            if not _operand_is_tapeable(op):
                untaped.append(f"{op} (series)")
        else:
            untaped.append(f"{op} (data_type={dtype})")
    if untaped:
        raise NotImplementedError(
            f"AADC is not usable with this observable set: {len(untaped)} of "
            f"{len(operand_names_o)} observable(s) cannot be represented on the AADC tape: "
            f"{untaped}. Supported: state or algebraic-variable operands with "
            f"max/min/mean/max_minus_min operations (or series).")

    weighted_obs_denominator = 0
    if pid._num_weighted_obs_by_exp_sub is not None:
        for exp_idx in range(num_experiments):
            for sub_idx in range(num_sub_per_exp[exp_idx]):
                weighted_obs_denominator += pid._num_weighted_obs_by_exp_sub[exp_idx][sub_idx]

    def cost_on_tape(states_idouble, params_idouble, trajectory=None, var_trajectory=None):
        import aadc as _aadc
        from libcuflynx.param_id.math_backend import make_math_backend
        mb = make_math_backend("aadc")

        cost = _aadc.idouble(0.0)
        if obs_info is None:
            return cost

        def _cost_scale(obs_idx):
            """The constant in front of the normalised squared residual, for the cost type
            configured on this observable.

            The tape re-implements the cost by hand, so it has to reproduce the *configured*
            cost function exactly -- if it does not, the gradient is the gradient of some
            other function than the one being minimised. gaussian_MLE is
            ``0.5 * mean(((x - mu)/std)^2 * w)`` and MSE is twice that. The hand-rolled form
            below was missing the 0.5, which made every tape cost exactly 2x the real one.
            """
            name = cost_types[obs_idx] if obs_idx < len(cost_types) else 'gaussian_MLE'
            if name == 'gaussian_MLE':
                return 0.5
            if name == 'MSE':
                return 1.0
            raise NotImplementedError(
                f"cost_type '{name}' cannot be recorded on an AADC tape yet; the tape cost "
                f"would not match the cost the optimiser minimises. Use gaussian_MLE or MSE, "
                f"or turn off do_ad.")

        gt_const = obs_info.get("ground_truth_const", [])
        std_const = obs_info.get("std_const_vec", [])
        operations = obs_info.get("operations", [])
        operand_names = obs_info.get("operands", [])
        data_types = obs_info.get("data_types", [])
        weights_const = pid.protocol_info["scaled_weight_const_from_exp_sub"][0][0] \
            if pid.protocol_info else np.ones(len(gt_const))

        # Helper: resolve operand name to state index. _resolve_name is authoritative --
        # see _operand_is_state for why the leaf-name fallback that used to live here was
        # removed (it could bind the tape to a same-leaf state in an unrelated component,
        # consistently in both cost and gradient, so nothing downstream could detect it).
        def _resolve_obs_idx(op_name):
            """Resolve operand to (source, index) where source is 'state' or 'var'.

            For states: index into states array.
            For vars: index into the var_trajectory (position in needed_var_indices).
            """
            kind, resolved_idx = sim_helper._resolve_name(op_name)
            if kind == "state":
                return ('state', resolved_idx)
            if kind == "var" and resolved_idx in needed_var_indices:
                return ('var', needed_var_indices.index(resolved_idx))
            return (None, None)

        gt_series = obs_info.get("ground_truth_series", [])
        std_series = obs_info.get("std_series_vec", [])
        obs_dts = obs_info.get("obs_dt", [])
        sim_dt = float(sim_helper.dt)
        weights_series = pid.protocol_info["scaled_weight_series_from_exp_sub"][0][0] \
            if pid.protocol_info and "scaled_weight_series_from_exp_sub" in pid.protocol_info \
            else np.ones(len(gt_series)) if gt_series else np.array([])

        const_idx = 0
        series_idx = 0
        for jj in range(len(operand_names)):
            op_name = operand_names[jj][0] if isinstance(operand_names[jj], (list, tuple)) else operand_names[jj]
            operation = operations[jj]
            source, si = _resolve_obs_idx(op_name)

            if data_types[jj] == 'constant':
                if const_idx >= len(gt_const) or source is None:
                    const_idx += 1
                    continue

                # Apply operation to trajectory
                if trajectory is not None and operation in ('max', 'min', 'mean', 'max_minus_min'):
                    if source == 'state':
                        series_vals = [trajectory[t][si] for t in range(len(trajectory))]
                    elif source == 'var' and var_trajectory is not None:
                        series_vals = [var_trajectory[t][si] for t in range(len(var_trajectory))]
                    else:
                        const_idx += 1
                        continue
                    if operation == 'max':
                        obs_val = mb.max(series_vals)
                    elif operation == 'min':
                        obs_val = mb.min(series_vals)
                    elif operation == 'mean':
                        obs_val = mb.mean(series_vals)
                    elif operation == 'max_minus_min':
                        obs_val = mb.max(series_vals) - mb.min(series_vals)
                else:
                    if source == 'state':
                        obs_val = states_idouble[si]
                    elif source == 'var' and var_trajectory is not None and len(var_trajectory) > 0:
                        obs_val = var_trajectory[-1][si]  # final value
                    else:
                        const_idx += 1
                        continue

                if float(weights_const[jj]) == 0.0:
                    const_idx += 1              # not scored; its value may be NaN
                    continue
                gt_val = _aadc.idouble(float(gt_const[const_idx]))
                std_val = _aadc.idouble(float(std_const[const_idx]))
                # weights are indexed by data_item row (jj), not the per-type counter (#349)
                w = _aadc.idouble(float(weights_const[jj]))
                diff = (obs_val - gt_val) / std_val
                cost = cost + diff * diff * w * _aadc.idouble(_cost_scale(jj))
                const_idx += 1

            elif data_types[jj] == 'series':
                # Series: compare trajectory at each time point
                if trajectory is None or source is None:
                    series_idx += 1
                    continue
                if series_idx >= len(gt_series):
                    series_idx += 1
                    continue

                gt_s = gt_series[series_idx]
                # std may be one value for the whole series or one per sample
                std_raw = np.asarray(std_series[series_idx], dtype=float) \
                    if series_idx < len(std_series) else np.asarray(1.0)
                if std_raw.ndim == 0:
                    std_raw = np.full(len(gt_s), float(std_raw))
                w_s = float(weights_series[jj])   # by data_item row (#349)

                if w_s > 0 and gt_s is not None:
                    # trajectory[k] is the state at time k*dt, and ground-truth sample k is
                    # at k*obs_dt. Those grids only coincide when dt == obs_dt, so line the
                    # simulated series up with the observation times by linear interpolation
                    # -- the weights depend only on the two grids, never on the parameters,
                    # so this stays on tape and stays differentiable. Indexing
                    # trajectory[t_idx] directly (as this did) silently compared the
                    # simulation against the wrong times whenever dt != obs_dt.
                    obs_dt_s = float(obs_dts[series_idx]) if series_idx < len(obs_dts) \
                        else sim_dt
                    n_traj = len(trajectory)
                    n_pts = 0
                    terms = []
                    traj_src = trajectory if source == 'state' else var_trajectory
                    if traj_src is None:
                        series_idx += 1
                        continue
                    for k in range(len(gt_s)):
                        pos = k * obs_dt_s / sim_dt
                        lower = int(np.floor(pos))
                        if lower >= n_traj - 1:
                            if lower == n_traj - 1 and abs(pos - lower) < 1e-9:
                                sim_val = traj_src[lower][si]
                            else:
                                break  # past the end of the simulation: no data to compare
                        else:
                            frac = pos - lower
                            sim_val = (traj_src[lower][si] * _aadc.idouble(1.0 - frac)
                                       + traj_src[lower + 1][si] * _aadc.idouble(frac))
                        terms.append((sim_val, float(gt_s[k]), float(std_raw[k])))
                        n_pts += 1

                    for sim_val, gt_val_k, std_k in terms:
                        diff = (sim_val - _aadc.idouble(gt_val_k)) / _aadc.idouble(std_k)
                        cost = cost + diff * diff * _aadc.idouble(
                            _cost_scale(jj) * w_s / n_pts)

                series_idx += 1

        # get_cost_obs_and_pred_from_params divides the summed sub-costs by the total
        # number of weighted observable slots, so the tape must do the same or its cost is
        # a constant multiple of the real one -- and a constant multiple of the cost has a
        # constant multiple of the gradient, which is exactly as wrong for a line search.
        # (This was the factor of 2 in the measured AD/FD = [2, 2, 2, 2].)
        if weighted_obs_denominator > 0:
            cost = cost / _aadc.idouble(float(weighted_obs_denominator))

        return cost

    # Run forward + reverse on AADC tape. Both the cost and the gradient come out of the
    # same evaluation, so get_cost_aadc and get_jac_cost_aadc cannot drift apart.
    return pid.sim_helper.compute_cost_and_gradient_tape(cost_on_tape)


def _row_weights_and_denominator(pid, n_items):
    """Constant-observable weights indexed by data_item ROW, and the weighted-observable count
    get_cost_obs_and_pred_from_params divides by.

    The pipeline builds the weight vectors full length over all data_items (zeros on the rows
    of the other type) and the cost_type list per data_item, so both are read with the row
    index jj -- reading them by a per-type counter picks up another row's entry whenever the
    types are interleaved (#349)."""
    weights = pid.protocol_info["scaled_weight_const_from_exp_sub"][0][0] \
        if pid.protocol_info and "scaled_weight_const_from_exp_sub" in pid.protocol_info \
        else np.ones(n_items)
    denom = None
    _nwb = getattr(pid, '_num_weighted_obs_by_exp_sub', None)
    if _nwb is not None:
        try:
            denom = float(_nwb[0][0])
        except Exception:
            denom = None
    if not denom:
        denom = float(sum(1 for w in weights if w != 0)) or 1.0
    return weights, denom


def _refuse_non_constant(path, operand_names, data_types):
    """These paths score constant observables only; a series (or frequency) item would drop
    out of their cost while the pipeline's cost keeps it, so refuse instead of silently
    differentiating a different function."""
    bad = [f"{operand_names[jj][0] if isinstance(operand_names[jj], (list, tuple)) else operand_names[jj]}"
           f" (data_type={data_types[jj]})"
           for jj in range(len(operand_names))
           if (data_types[jj] if jj < len(data_types) else 'constant') != 'constant']
    if bad:
        raise NotImplementedError(
            f"{path} scores constant observables only and cannot represent {bad}. Use "
            f"gradient_strategy='vbdf' (series supported) or a constant-only observable set.")


def _cost_and_grad_bdf_newton(pid, param_vals):
    """BDF Newton gradient via accumulated IFT sensitivity.

    Forward: Newton implicit Euler with VFJ Jacobian (Python compute_rates,
    AADC adjoint for df/dy). Gradient: forward sensitivity S = dx/dp
    accumulated per step via IFT: S_{n+1} = (I - dt*J)^{-1} * (S_n + dt*df/dp).
    Uses the same LU factorization as Newton → no extra ill-conditioning.

    Verified: AD/FD = 1.000 on 3compartment (27 states, 4 params, 22000 steps).
    """
    import aadc
    from scipy.linalg import lu_factor, lu_solve

    sim_helper = pid.sim_helper
    n = sim_helper.STATE_COUNT
    dt = sim_helper.dt
    total_steps = sim_helper.pre_steps + sim_helper.n_steps
    pre_steps = sim_helper.pre_steps

    # Set parameter values
    param_names_raw = pid.param_id_info["param_names"]
    param_names = []
    for pn in param_names_raw:
        param_names.append(pn[0] if isinstance(pn, (list, tuple)) else pn)

    variables_all = list(sim_helper._numeric_variables_all)
    for ci, idx in enumerate(sim_helper.constant_indices):
        variables_all[idx] = sim_helper.variables[ci]

    ad_indices = sim_helper._ad_param_var_indices
    n_p = len(ad_indices)
    for i, idx in enumerate(ad_indices):
        variables_all[idx] = float(param_vals[i])
    p_vals = [float(param_vals[i]) for i in range(n_p)]

    # Build VFJ kernel if needed
    sim_helper._integrate_bdf_newton(sim_helper.states, variables_all, 0, dt)  # init VFJ

    vfj = sim_helper._bdf_vfj
    vfj.set_params(np.array(p_vals))
    rhs_f = sim_helper._bdf_rhs_f
    a_p = sim_helper._bdf_a_p
    a_x = sim_helper._bdf_a_x
    r_r = sim_helper._bdf_r_r
    workers = sim_helper._aad_workers

    # Sub-stepping
    max_step = float(sim_helper.solver_info.get('max_step', 0.001))
    n_sub = max(1, int(np.ceil(dt / max_step)))
    idt = dt / n_sub
    max_newton = 4
    newton_tol = 1e-10

    zeta_indices = [i for i, info in enumerate(sim_helper.model.STATE_INFO)
                    if 'zeta' in info.get('name', '').lower()]

    # Forward + accumulated sensitivity
    x = np.array(sim_helper.states[:n], dtype=float)
    S = np.zeros((n, n_p))  # accumulated dx/dp

    # Initialize S for parameters that set a state's initial value: the helper's own link
    # (init_state_index, read from the model), the one set_param_vals applies to the forward.
    for k in range(n_p):
        s_idx = sim_helper.init_state_index(ad_indices[k]) \
            if hasattr(sim_helper, 'init_state_index') else None
        if s_idx is not None:
            S[s_idx, k] = 1.0

    traj_sim = []
    S_history = []  # sensitivity at each sim trajectory point

    # Pre-build inputs template
    inputs_template = {a_p[k]: p_vals[k] for k in range(n_p)}
    request_dfdp = {r: a_p for r in r_r}
    need_sensitivity = True  # compute sensitivity from the start (warmup affects steady state)
    eye_n = np.eye(n)
    x_prev = None  # for BDF2
    S_prev = None  # sensitivity at step n-1 (for BDF2)

    for step in range(total_steps):

        for sub in range(n_sub):
            y = x.copy()
            lu_piv = None
            use_bdf2 = x_prev is not None

            for nit in range(max_newton):
                rates_arr = vfj.func(y)
                if use_bdf2:
                    F = y - (4.0/3.0) * x + (1.0/3.0) * x_prev - (2.0/3.0) * idt * rates_arr
                    jac_coeff = 2.0 / 3.0
                else:
                    F = y - x - idt * rates_arr
                    jac_coeff = 1.0
                if np.max(np.abs(F)) < newton_tol:
                    break
                J_rhs = vfj.jac(y)
                J_g = eye_n - jac_coeff * idt * J_rhs
                try:
                    lu_piv = lu_factor(J_g)
                    dy = lu_solve(lu_piv, -F)
                except np.linalg.LinAlgError:
                    break
                y += dy

            # IFT sensitivity: S_{n+1} = (I - c*idt*J)^{-1} * (rhs_S)
            if need_sensitivity and lu_piv is not None:
                inputs = dict(inputs_template)
                for i in range(n):
                    inputs[a_x[i]] = float(y[i])
                res_eval = aadc.evaluate(rhs_f, request_dfdp, inputs, workers)
                dfdp = np.zeros((n, n_p))
                for i in range(n):
                    for k in range(n_p):
                        dfdp[i, k] = float(np.asarray(res_eval[1][r_r[i]][a_p[k]]).flat[0])
                if use_bdf2 and S_prev is not None:
                    # BDF2: S_{n+1} = (I - (2/3)*idt*J)^{-1} * ((4/3)*S_n - (1/3)*S_{n-1} + (2/3)*idt*df/dp)
                    rhs_S = (4.0/3.0) * S - (1.0/3.0) * S_prev + jac_coeff * idt * dfdp
                else:
                    # Implicit Euler: S_{n+1} = (I - idt*J)^{-1} * (S_n + idt*df/dp)
                    rhs_S = S + jac_coeff * idt * dfdp
                S_new = np.zeros_like(S)
                for k in range(n_p):
                    S_new[:, k] = lu_solve(lu_piv, rhs_S[:, k])
                S_prev = S.copy()
                S = S_new

            for z in zeta_indices:
                y[z] = max(0.0, min(1.0, y[z]))
            x_prev = x.copy()
            x = y.copy()

        if step >= pre_steps:
            traj_sim.append(x.copy())
            S_history.append(S.copy())

    # Store trajectory and compute algebraic variables
    sim_helper.state_traj = np.array(traj_sim).T
    sim_helper._compute_var_traj(traj_sim, variables_all)
    # var_traj: (n_vars, n_sim_steps) — algebraic variables at each sim point
    var_traj = sim_helper.var_traj if hasattr(sim_helper, 'var_traj') else None
    sim_helper._has_run = True

    # S_history: (n_sim_steps, n_states, n_params) — sensitivity at each sim point
    S_history = np.array(S_history)  # already collected above
    n_sim = len(traj_sim)

    # Cost computed directly from stored trajectory (avoid re-running sim)
    # Matches the cost function in cost_on_tape / get_cost_obs_and_pred_from_params
    cost = 0.0

    # Gradient via chain rule through observables
    # cost = sum_obs w_obs * ((obs_val - gt) / std)^2
    # dcost/dp = sum_obs w_obs * 2*(obs_val - gt)/std^2 * d(obs_val)/dp
    # d(obs_val)/dp depends on operation (mean/max/min/max_minus_min)
    obs_info = pid.obs_info
    if obs_info is None:
        return cost, np.zeros(n_p)

    gt_const = obs_info.get("ground_truth_const", [])
    std_const = obs_info.get("std_const_vec", [])
    operations = obs_info.get("operations", [])
    operand_names = obs_info.get("operands", [])
    data_types = obs_info.get("data_types", [])
    cost_types = pid.cost_type if hasattr(pid, 'cost_type') else ['gaussian_MLE'] * len(gt_const)
    _refuse_non_constant("method 'bdf_newton'", operand_names, data_types)
    weights, weighted_obs_denom = _row_weights_and_denominator(pid, len(operand_names))

    grad = np.zeros(n_p)
    const_idx = 0
    traj_arr = sim_helper.state_traj  # (n_states, n_sim)

    for jj in range(len(operand_names)):
        if data_types[jj] != 'constant':
            continue
        op_name = operand_names[jj][0] if isinstance(operand_names[jj], (list, tuple)) else operand_names[jj]
        operation = operations[jj]
        kind, si = sim_helper._resolve_name(op_name)

        if const_idx >= len(gt_const) or kind is None or float(weights[jj]) == 0.0:
            const_idx += 1
            continue

        gt = float(gt_const[const_idx])
        std = float(std_const[const_idx])
        w = float(weights[jj])
        scale = 0.5 if (jj < len(cost_types) and cost_types[jj] == 'gaussian_MLE') else 1.0

        if kind == 'var' and si is not None and var_traj is not None:
            # Algebraic variable: du/dp = (du/dx)*S + du/dp_direct
            series = var_traj[si, :]
            var_raw_idx = sim_helper.var_name_to_idx[op_name]
            S_series = np.zeros((len(traj_sim), n_p))
            h_fd = 1e-7
            for ti in range(len(traj_sim)):
                st = traj_sim[ti]
                # Reference: u at (st, p)
                rates0 = [0.0] * n
                v0 = list(variables_all)
                sim_helper.model.compute_rates(0.0, st, rates0, v0)
                try:
                    sim_helper.model.compute_variables(0.0, st, rates0, v0)
                except AttributeError:
                    pass
                u0 = v0[var_raw_idx]
                # du/dx via FD over states
                du_dx = np.zeros(n)
                for j in range(n):
                    st_p = list(st)
                    st_p[j] += h_fd
                    rates_p = [0.0] * n
                    v_p = list(variables_all)
                    sim_helper.model.compute_rates(0.0, st_p, rates_p, v_p)
                    try:
                        sim_helper.model.compute_variables(0.0, st_p, rates_p, v_p)
                    except AttributeError:
                        pass
                    du_dx[j] = (v_p[var_raw_idx] - u0) / h_fd
                # du/dp_direct via FD over params (relative step)
                du_dp_direct = np.zeros(n_p)
                for k in range(n_p):
                    p_val = variables_all[ad_indices[k]]
                    dp = h_fd * max(abs(p_val), 1e-15)
                    v_pk = list(variables_all)
                    v_pk[ad_indices[k]] = p_val + dp
                    recompute_computed_constants(sim_helper.model, v_pk)
                    rates_pk = [0.0] * n
                    sim_helper.model.compute_rates(0.0, st, rates_pk, v_pk)
                    try:
                        sim_helper.model.compute_variables(0.0, st, rates_pk, v_pk)
                    except AttributeError:
                        pass
                    du_dp_direct[k] = (v_pk[var_raw_idx] - u0) / dp
                # Full sensitivity: du/dp = du/dx @ S + du/dp_direct
                S_series[ti, :] = du_dx @ S_history[ti, :, :] + du_dp_direct

        elif kind == 'state' and si is not None:
            series = traj_arr[si, :]
            S_series = S_history[:, si, :]
        else:
            const_idx += 1
            continue

        if operation == 'mean':
            obs_val = np.mean(series)
            dobs_dp = np.mean(S_series, axis=0)  # (n_p,)
        elif operation == 'max':
            k_max = np.argmax(series)
            obs_val = series[k_max]
            dobs_dp = S_series[k_max, :]
        elif operation == 'min':
            k_min = np.argmin(series)
            obs_val = series[k_min]
            dobs_dp = S_series[k_min, :]
        elif operation == 'max_minus_min':
            k_max = np.argmax(series)
            k_min = np.argmin(series)
            obs_val = series[k_max] - series[k_min]
            dobs_dp = S_series[k_max, :] - S_series[k_min, :]
        else:
            obs_val = series[-1]
            dobs_dp = S_series[-1, :]

        # Cost contribution
        residual = (obs_val - gt) / std
        cost += scale * residual * residual * w / weighted_obs_denom

        # dcost/dp for this observable
        dcost_dobs = scale * 2.0 * (obs_val - gt) / (std * std) * w / weighted_obs_denom
        grad += dcost_dobs * dobs_dp

        const_idx += 1

    return cost, grad


# ---- Tape-based semi-implicit BDF ----
# Recorded tapes by the content of what they record (the run, the constants and the cost), so
# a tape is replayed only for the study it was recorded for. In memory only: the AADC
# functions object cannot be pickled. The oldest is dropped past _TAPE_CACHE_SIZE.
_tape_cache = {}
_TAPE_CACHE_SIZE = 8


def _cost_and_grad_bdf_tape(pid, param_vals):
    """Cost and gradient via full-tape semi-implicit BDF.

    Records the ENTIRE integration + cost on one AADC tape (first call only).
    Subsequent calls replay the tape with new parameter values — no Python loop.

    Semi-implicit: x_{n+1} = x_n + dt * f(x_n) / (1 - dt * diag(J))
    Diagonal Jacobian via FD on tape. ~0.97% error vs Newton BDF at dt=0.001.

    Verified: AD/FD = 1.0000 on 3compartment (27 states, 4 params).
    Evaluate: ~2.2s for 22000 steps (vs 46s Python IFT, vs 2s CasADi).
    """
    import aadc

    sim_helper = pid.sim_helper
    n = sim_helper.STATE_COUNT
    model = sim_helper.model
    dt = sim_helper.dt
    total_steps = sim_helper.pre_steps + sim_helper.n_steps
    pre_steps = sim_helper.pre_steps
    n_sim = sim_helper.n_steps

    param_names_raw = pid.param_id_info["param_names"]
    param_names = [pn[0] if isinstance(pn, (list, tuple)) else pn for pn in param_names_raw]

    variables_all = list(sim_helper._numeric_variables_all)
    for ci, idx in enumerate(sim_helper.constant_indices):
        variables_all[idx] = sim_helper.variables[ci]

    ad_indices = sim_helper._ad_param_var_indices
    n_p = len(ad_indices)
    max_step = float(sim_helper.solver_info.get('max_step', 0.001))
    n_sub = max(1, int(np.ceil(dt / max_step)))
    idt = dt / n_sub
    total_subs = total_steps * n_sub

    # Observable info
    obs_info = pid.obs_info
    if obs_info is None:
        return 0.0, np.zeros(n_p)

    gt_const = obs_info.get("ground_truth_const", [])
    std_const = obs_info.get("std_const_vec", [])
    operations = obs_info.get("operations", [])
    operand_names = obs_info.get("operands", [])
    data_types = obs_info.get("data_types", [])
    cost_types = pid.cost_type if hasattr(pid, 'cost_type') else ['gaussian_MLE'] * len(gt_const)
    _refuse_non_constant("gradient_strategy 'tape' of method 'semi_implicit_signed'",
                         operand_names, data_types)
    weights, weighted_obs_denom = _row_weights_and_denominator(pid, len(operand_names))

    # Resolve observables: which state/var indices to track
    # kind='state': read from x[si] directly
    # kind='var': read from id_v[var_raw_idx] after compute_variables
    obs_list = []  # (kind, idx, op_name, operation, gt, std, w, scale)
    const_idx = 0
    for jj in range(len(operand_names)):
        if data_types[jj] != 'constant':
            continue
        if const_idx >= len(gt_const) or float(weights[jj]) == 0.0:
            const_idx += 1
            continue
        op_name = operand_names[jj][0] if isinstance(operand_names[jj], (list, tuple)) else operand_names[jj]
        operation = operations[jj]
        kind, si = sim_helper._resolve_name(op_name)
        gt = float(gt_const[const_idx])
        std = float(std_const[const_idx])
        w = float(weights[jj])
        scale = 0.5 if (jj < len(cost_types) and cost_types[jj] == 'gaussian_MLE') else 1.0
        if kind in ('state', 'var') and si is not None:
            var_raw_idx = sim_helper.var_name_to_idx.get(op_name) if kind == 'var' else None
            obs_list.append((kind, si, var_raw_idx, operation, gt, std, w, scale))
        const_idx += 1
    needs_compute_variables = any(k == 'var' for k, *_ in obs_list)

    from libcuflynx.param_id.casadi_backend import content_hash
    cache_key = content_hash([
        getattr(sim_helper, 'model_path', '') or '', float(dt), max_step, pre_steps, n_sim,
        list(ad_indices), np.asarray(variables_all, dtype=float), obs_list,
        weighted_obs_denom, needs_compute_variables])
    cached = _tape_cache.get(cache_key)
    if cached is not None:
        funcs = cached['funcs']
        p_args = cached['p_args']
        x_args = cached['x_args']
        cost_res = cached['cost_res']

    if cached is None:
        # Record tape
        funcs = aadc.Functions()
        funcs.start_recording()

        x = [aadc.idouble(float(sim_helper.states[i])) for i in range(n)]
        x_args = [x[i].mark_as_input() for i in range(n)]

        id_v = [aadc.idouble(float(v) if v == v else 0.0) for v in variables_all]
        p_args = []
        for k in range(n_p):
            id_v[ad_indices[k]] = aadc.idouble(float(param_vals[k]))
            p_args.append(id_v[ad_indices[k]].mark_as_input())
        # computed constants as functions of the calibrated ones, and every state initialised
        # from a calibrated constant seeded from its input (else both gradients are zero)
        recompute_computed_constants(model, id_v)
        for k in range(n_p):
            s_idx = sim_helper.init_state_index(ad_indices[k]) \
                if hasattr(sim_helper, 'init_state_index') else None
            if s_idx is not None:
                x[s_idx] = id_v[ad_indices[k]]

        h_fd = aadc.idouble(1e-7)

        # Initialize sim-time accumulators for observables
        obs_accum = {}
        for kind, si, var_raw_idx, op, gt, std, w, scale in obs_list:
            key = (kind, si, op)
            if key not in obs_accum:
                if op == 'mean':
                    obs_accum[key] = {'sum': aadc.idouble(0.0), 'count': 0}
                elif op == 'max':
                    obs_accum[key] = {'val': None}
                elif op == 'min':
                    obs_accum[key] = {'val': None}
                elif op == 'max_minus_min':
                    obs_accum[key] = {'max_val': None, 'min_val': None}

        jac_lag = int(sim_helper.solver_info.get('jac_lag', 10))
        diag_J = [aadc.idouble(0.0)] * n
        sub_counter = 0
        sim_step_counter = 0
        for step in range(total_steps):
            for sub in range(n_sub):
                # the time of this sub-step, as the forward twin _integrate_semi_implicit_signed
                # passes it (#359); a constant on the tape, like dt
                t_sub = aadc.idouble(step * dt + sub * idt)
                rates = [aadc.idouble(0.0)] * n
                model.compute_rates(t_sub, x, rates, list(id_v))

                # Diagonal Jacobian via FD (every jac_lag sub-steps)
                if sub_counter % jac_lag == 0:
                    for i in range(n):
                        x_pert = list(x)
                        x_pert[i] = x[i] + h_fd
                        r_pert = [aadc.idouble(0.0)] * n
                        model.compute_rates(t_sub, x_pert, r_pert, list(id_v))
                        ri = rates[i] if isinstance(rates[i], aadc.idouble) else aadc.idouble(float(rates[i]))
                        rpi = r_pert[i] if isinstance(r_pert[i], aadc.idouble) else aadc.idouble(float(r_pert[i]))
                        diag_J[i] = (rpi - ri) / h_fd
                sub_counter += 1

                for i in range(n):
                    ri = rates[i] if isinstance(rates[i], aadc.idouble) else aadc.idouble(float(rates[i]))
                    x[i] = x[i] + aadc.idouble(idt) * ri / (aadc.idouble(1.0) - aadc.idouble(idt) * diag_J[i])

            # Accumulate observables during sim_time
            if step >= pre_steps:
                sim_step_counter += 1
                # Compute algebraic variables if needed
                if needs_compute_variables:
                    t_end = aadc.idouble((step + 1) * dt)
                    rates_cv = [aadc.idouble(0.0)] * n
                    id_v_cv = list(id_v)
                    model.compute_rates(t_end, x, rates_cv, id_v_cv)
                    try:
                        model.compute_variables(t_end, x, rates_cv, id_v_cv)
                    except AttributeError:
                        pass

                for kind, si, var_raw_idx, op, gt, std, w, scale in obs_list:
                    key = (kind, si, op)
                    if kind == 'state':
                        xi = x[si]
                    else:  # var
                        xi = id_v_cv[var_raw_idx]
                        if not isinstance(xi, aadc.idouble):
                            xi = aadc.idouble(float(xi))
                    if op == 'mean':
                        obs_accum[key]['sum'] = obs_accum[key]['sum'] + xi
                        obs_accum[key]['count'] += 1
                    elif op == 'max':
                        if obs_accum[key]['val'] is None:
                            obs_accum[key]['val'] = xi
                        else:
                            obs_accum[key]['val'] = aadc.iif(xi > obs_accum[key]['val'], xi, obs_accum[key]['val'])
                    elif op == 'min':
                        if obs_accum[key]['val'] is None:
                            obs_accum[key]['val'] = xi
                        else:
                            obs_accum[key]['val'] = aadc.iif(xi < obs_accum[key]['val'], xi, obs_accum[key]['val'])
                    elif op == 'max_minus_min':
                        if obs_accum[key]['max_val'] is None:
                            obs_accum[key]['max_val'] = xi
                            obs_accum[key]['min_val'] = xi
                        else:
                            obs_accum[key]['max_val'] = aadc.iif(xi > obs_accum[key]['max_val'], xi, obs_accum[key]['max_val'])
                            obs_accum[key]['min_val'] = aadc.iif(xi < obs_accum[key]['min_val'], xi, obs_accum[key]['min_val'])

        # Compute cost on tape
        tape_cost = aadc.idouble(0.0)
        for kind, si, var_raw_idx, op, gt, std, w, scale in obs_list:
            key = (kind, si, op)
            if op == 'mean':
                obs_val = obs_accum[key]['sum'] / aadc.idouble(float(obs_accum[key]['count']))
            elif op == 'max':
                obs_val = obs_accum[key]['val']
            elif op == 'min':
                obs_val = obs_accum[key]['val']
            elif op == 'max_minus_min':
                obs_val = obs_accum[key]['max_val'] - obs_accum[key]['min_val']
            else:
                continue
            if obs_val is None:
                continue
            residual = (obs_val - aadc.idouble(gt)) / aadc.idouble(std)
            tape_cost = tape_cost + aadc.idouble(scale * w / weighted_obs_denom) * residual * residual

        cost_res = tape_cost.mark_as_output()
        funcs.stop_recording()

        tape_data = {
            'funcs': funcs, 'p_args': p_args, 'x_args': x_args,
            'cost_res': cost_res,
        }
        while len(_tape_cache) >= _TAPE_CACHE_SIZE:
            _tape_cache.pop(next(iter(_tape_cache)))
        _tape_cache[cache_key] = tape_data

    # Evaluate
    workers = aadc.ThreadPool(1)
    inputs = {x_args[i]: np.array([float(sim_helper.states[i])]) for i in range(n)}
    for k in range(n_p):
        inputs[p_args[k]] = np.array([float(param_vals[k])])
    request = {cost_res: p_args}

    res = aadc.evaluate(funcs, request, inputs, workers)
    cost_val = float(np.asarray(res[0][cost_res]).flat[0])
    grad = np.zeros(n_p)
    for k in range(n_p):
        grad[k] = float(np.asarray(res[1][cost_res][p_args[k]]).flat[0])

    return cost_val, grad


# Operations the kernel strategy re-implements on the tape, for a constant observable.
KERNEL_OPERATIONS = ('mean', 'max', 'min', 'max_minus_min')


def _cost_and_grad_bdf_kernel(pid, param_vals):
    """Cost and gradient via aadc-ode kernel replay (fastest method for stiff ODE).

    Records compute_rates ONCE as aadc_ode.Kernel, then:
      - bdf_solve for pre-steps (C++ loop, no trajectory)
      - call_kernel loop for sim-steps (trajectory accumulation on tape)
      - cost assembled on tape, gradient via one reverse pass

    Observables: constant data items with operation mean/max/min/max_minus_min, on a state or
    an algebraic variable. An algebraic variable is recomputed on the tape from the states at
    each sampled point (compute_rates + compute_variables, as the tape strategy does). Any
    other observable raises NotImplementedError rather than dropping out of the cost.

    solver_info read here: max_step and jac_lag. ``newton_iters`` does not apply: aadc-ode's
    bdf_solve and the sim-phase loop are the semi-implicit signed scheme, which has no Newton
    iterations, so a non-zero value warns that it is ignored.

    Needs ``pip install "libcuflynx[aadc]"`` (aadc and aadc-ode). Without aadc-ode it warns and
    returns the tape strategy's result, which integrates the same scheme.

    Verified (q_lv_us, mean(q_lv) cost, 3compartment 27 states): AD/FD = 0.991 at 1000 sub-steps,
    0.995 at 2000, 0.998 at 5000 (the <~1% gap is the frozen-Jacobian-diagonal preconditioner, whose
    param-dependence is intentionally dropped from the gradient; it shrinks as the step grid refines).
    """
    sim_helper = pid.sim_helper
    if sim_helper.solver_info.get('newton_iters'):
        warnings.warn(
            f"solver_info newton_iters={sim_helper.solver_info['newton_iters']!r} is ignored: "
            f"'{SEMI_IMPLICIT_SIGNED_METHOD}' is a semi-implicit scheme with no Newton "
            f"iterations, for both gradient strategies. Use method '{BDF_NEWTON_METHOD}' for "
            f"a Newton-corrected BDF.", stacklevel=3)
    try:
        import aadc_ode
    except ImportError as exc:
        warnings.warn(
            f"gradient_strategy 'kernel' needs the aadc-ode package ({exc}); falling back to "
            f"gradient_strategy 'tape', which integrates the same scheme with a slower "
            f"gradient. Install it with: pip install \"libcuflynx[aadc]\"", stacklevel=3)
        return _cost_and_grad_bdf_tape(pid, param_vals)
    import aadc

    model = sim_helper.model
    n = sim_helper.STATE_COUNT
    dt = sim_helper.dt
    total_steps = sim_helper.pre_steps + sim_helper.n_steps
    pre_steps = sim_helper.pre_steps

    max_step = float(sim_helper.solver_info.get('max_step', 0.001))
    n_sub = max(1, int(np.ceil(dt / max_step)))
    idt = dt / n_sub
    jac_lag = int(sim_helper.solver_info.get('jac_lag', 10))

    ad_indices = sim_helper._ad_param_var_indices
    n_p = len(ad_indices)

    variables_all = list(sim_helper._numeric_variables_all)
    for ci, idx in enumerate(sim_helper.constant_indices):
        variables_all[idx] = sim_helper.variables[ci]
    for i, idx in enumerate(ad_indices):
        variables_all[idx] = float(param_vals[i])

    # ---- Build observable info ----
    obs_info = pid.obs_info
    if obs_info is None:
        return 0.0, np.zeros(n_p)

    gt_const = obs_info.get("ground_truth_const", [])
    std_const = obs_info.get("std_const_vec", [])
    operations = obs_info.get("operations", [])
    operand_names = obs_info.get("operands", [])
    data_types = obs_info.get("data_types", [])
    cost_types = pid.cost_type if hasattr(pid, 'cost_type') else ['gaussian_MLE'] * len(gt_const)
    weights, weighted_obs_denom = _row_weights_and_denominator(pid, len(operand_names))

    # (kind, idx, operation, gt, std, weight): idx is a state index for kind 'state' and an
    # index into the variables list for kind 'var'.
    obs_list = []
    unsupported = []
    const_idx = 0
    for jj in range(len(operand_names)):
        op_name = operand_names[jj][0] if isinstance(operand_names[jj], (list, tuple)) else operand_names[jj]
        operation = operations[jj]
        if data_types[jj] != 'constant':
            unsupported.append(f"{op_name} (data_type={data_types[jj]})")
            continue
        if const_idx >= len(gt_const) or float(weights[jj]) == 0.0:
            const_idx += 1
            continue
        kind, si = sim_helper._resolve_name(op_name)
        if kind not in ('state', 'var') or si is None or operation not in KERNEL_OPERATIONS:
            unsupported.append(f"{op_name} (op={operation})")
            const_idx += 1
            continue
        gt = float(gt_const[const_idx])
        std = float(std_const[const_idx])
        w = float(weights[jj])
        scale = 0.5 if (jj < len(cost_types) and cost_types[jj] == 'gaussian_MLE') else 1.0
        obs_list.append((kind, si, operation, gt, std, w * scale / weighted_obs_denom))
        const_idx += 1
    if unsupported:
        raise NotImplementedError(
            f"gradient_strategy 'kernel' cannot represent {len(unsupported)} of "
            f"{len(operand_names)} observable(s) on the tape: {unsupported}. Supported: "
            f"constant observables on a state or algebraic variable with operation "
            f"{'/'.join(KERNEL_OPERATIONS)}.")
    needs_variables = any(obs[0] == 'var' for obs in obs_list)
    if needs_variables and not hasattr(model, 'compute_variables'):
        raise NotImplementedError(
            "gradient_strategy 'kernel' needs the model's compute_variables to put an "
            "algebraic-variable observable on the tape, and this model has none.")

    from libcuflynx.solver_wrappers.aadc_python_solver_helper import refuse_time_dependent_rates
    refuse_time_dependent_rates(sim_helper, variables_all, "gradient_strategy 'kernel'")

    # ---- Record compute_rates as Kernel: once, and again when what it bakes in changed ----
    # Every variable but the AD parameters is a float constant on the kernel, so a kernel kept
    # across a change of one (a params_to_change value, another parameter subset) would replay
    # the old values (#265).
    from libcuflynx.solver_wrappers.aadc_python_solver_helper import recording_key
    kernel_key = recording_key(variables_all, ad_indices, n)
    if getattr(pid, '_aadc_ode_kernel', None) is None or \
            getattr(pid, '_aadc_ode_kernel_key', None) != kernel_key:
        kernel = aadc_ode.Kernel()
        k_states, k_params = kernel.begin(n_states=n, n_params=n_p)
        vars_k = list(variables_all)
        for i, idx in enumerate(ad_indices):
            vars_k[idx] = k_params[i]
        recompute_computed_constants(model, vars_k)   # R_v = 0.01 / C on the kernel
        rates_k = [aadc.idouble(0.0)] * n
        model.compute_rates(0.0, list(k_states), rates_k, vars_k)
        kernel.end(rates_k)
        pid._aadc_ode_kernel = kernel
        pid._aadc_ode_kernel_key = kernel_key
    kernel = pid._aadc_ode_kernel

    # ---- Record tape: bdf_solve pre-steps + call_kernel sim-steps ----
    param_values = [float(param_vals[i]) for i in range(n_p)]

    f = aadc.Functions()
    f.start_recording()
    y0 = [aadc.idouble(float(sim_helper.states[i])) for i in range(n)]
    y0_args = [v.mark_as_input() for v in y0]
    p_tape = [aadc.idouble(param_values[i]) for i in range(n_p)]
    p_args = [v.mark_as_input() for v in p_tape]
    # a state initialised from a calibrated constant starts from that constant's input
    for k, idx in enumerate(ad_indices):
        s_idx = sim_helper.init_state_index(idx) if hasattr(sim_helper, 'init_state_index') \
            else None
        if s_idx is not None:
            y0[s_idx] = p_tape[k]

    if needs_variables:
        id_v = [aadc.idouble(float(v) if v == v else 0.0) for v in variables_all]
        for k, idx in enumerate(ad_indices):
            id_v[idx] = p_tape[k]
        recompute_computed_constants(model, id_v)

    def sample(x):
        """Each observable's operand at the current state, as tape values."""
        if needs_variables:
            rates_cv = [aadc.idouble(0.0)] * n
            vars_cv = list(id_v)
            model.compute_rates(aadc.idouble(0.0), x, rates_cv, vars_cv)
            model.compute_variables(aadc.idouble(0.0), x, rates_cv, vars_cv)
        vals = []
        for kind, idx, *_ in obs_list:
            v = x[idx] if kind == 'state' else vars_cv[idx]
            vals.append(v if isinstance(v, aadc.idouble) else aadc.idouble(float(v)))
        return vals

    # Phase 1: bdf_solve for pre-steps (C++ loop, fast)
    sim_steps = total_steps - pre_steps
    pre_sub = pre_steps * n_sub
    if pre_sub > 0:
        x = aadc_ode.bdf_solve(kernel, y0, params=p_tape, dt=idt,
                               n_steps=pre_sub, jac_lag=jac_lag)
    else:
        x = list(y0)

    # Phase 2: call_kernel loop for sim-steps (trajectory on tape). Every observable is
    # sampled at the start of the phase and after every sub-step.
    sim_sub = sim_steps * n_sub
    accum = []
    for (_, _, operation, *_), v in zip(obs_list, sample(x)):
        accum.append([v, v] if operation == 'max_minus_min' else [v])

    for step in range(sim_sub):
        rates = aadc_ode.call_kernel(kernel, x, p_tape)
        if step % jac_lag == 0:
            jd = kernel.jacobian_diagonal([float(xi) for xi in x], param_values)
        for i in range(n):
            x[i] = x[i] + aadc.idouble(idt) * rates[i] / (
                aadc.idouble(1.0) - aadc.idouble(idt * jd[i]))

        for (_, _, operation, *_), acc, v in zip(obs_list, accum, sample(x)):
            if operation == 'mean':
                acc[0] = acc[0] + v
            elif operation == 'max':
                acc[0] = aadc.iif(v > acc[0], v, acc[0])
            elif operation == 'min':
                acc[0] = aadc.iif(v < acc[0], v, acc[0])
            else:  # max_minus_min: [running max, running min]
                acc[0] = aadc.iif(v > acc[0], v, acc[0])
                acc[1] = aadc.iif(v < acc[1], v, acc[1])

    # Assemble cost on tape
    count = float(sim_sub + 1)
    cost_tape = aadc.idouble(0.0)
    for (_, _, operation, gt, std, w), acc in zip(obs_list, accum):
        if operation == 'mean':
            val = acc[0] / aadc.idouble(count)
        elif operation == 'max_minus_min':
            val = acc[0] - acc[1]
        else:
            val = acc[0]
        diff = val - aadc.idouble(gt)
        cost_tape = cost_tape + aadc.idouble(w) * diff * diff / (
            aadc.idouble(std * std) if std > 0 else aadc.idouble(1.0))

    out = cost_tape.mark_as_output()
    f.stop_recording()

    # ---- Evaluate: forward + reverse ----
    ws = f.create_workspace()
    for i, a in enumerate(y0_args):
        ws.set_val(a, float(sim_helper.states[i]))
    for i, a in enumerate(p_args):
        ws.set_val(a, param_values[i])
    ws.forward()
    cost = ws.val(out)
    ws.set_diff(out, 1.0)
    ws.reverse()
    grad = np.array([ws.diff(a) for a in p_args])
    return float(cost), grad


# ---------------------------------------------------------------------------
# Variable-order BDF driver (aadc-ode >= 0.15).
#
# This replaces the fixed-step, frozen-diagonal-Jacobian kernel loop of
# ``_cost_and_grad_bdf_kernel`` with aadc-ode's ``VbdfIntegrator``: an adaptive,
# variable-ORDER (1-5) BDF with a full (sparse, coloured, or -- on aadc-ng
# >= 2.27 -- forward-mode) Newton Jacobian and a discrete adjoint over the
# accepted (step, order) sequence. The error controller picks the internal steps;
# ``dt``/``n_steps`` only fix the OUTPUT grid the cost is sampled on. Two
# differences from the kernel path that matter for a calibration:
#
#   * The cost is a matched-accuracy quantity. The kernel path's semi-implicit
#     step with a frozen diagonal Jacobian is first order even on the smooth part
#     of a trajectory, so its cost sat a fixed distance from a converged solve
#     (the summer "0.01 % vs CasADi" was agreement at a shared coarse step, not
#     error against a converged reference). Here the step is chosen to meet
#     ``rtol``, so the cost converges to the reference as ``rtol`` tightens.
#   * The gradient is the discrete adjoint of that computed solution -- no dropped
#     Jacobian-diagonal parameter dependence (the old "<1 % AD/FD gap", issue of
#     the frozen preconditioner). It is not the exact derivative of the continuous
#     problem: at a switch it carries no explicit switch-time (saltation) term, so
#     its error vs a converged reference is measured, and shrinks with ``rtol``
#     (docs/aadc-ode-0.15-vbdf-driver.md). The model's own non-smoothness
#     (max/argmax kinks -- see control_parasymp) remains.
#
# Switching models (valves, a heart clock: ``kernel.jacobian_branch_count > 0``)
# are integrated with ``controller='cvode'`` -- the CVODES-style step/order
# controller with a Newton convergence test, which keeps the adaptive step from
# chattering at a valve -- stepping THROUGH the switches (``switch_stops='off'``).
# Located switch stops (``vbdf_switch_stops: auto``) freeze the crossing times in
# the adjoint and measured worse. Smooth models use 'cvode' too: 'classic' measured no
# faster there. ``solver_info['vbdf_controller']`` ('cvode'|'auto'|'classic') overrides it.
#
# Computed constants are recomputed on the kernel tape from the calibrated
# parameters (``compute_computed_constants``), so a parameter that feeds a
# computed constant (e.g. 3compartment ``R_v = 0.01 / C``) gets its gradient --
# the kernel/tape paths read a stale constant fixed at init. ``*_init``
# parameters that set a state's initial value likewise get their gradient,
# through the initial-state seed of the adjoint.
# ---------------------------------------------------------------------------

# 'cvode' for every model, switching or smooth: see _resolve_vbdf_controller.
DEFAULT_VBDF_CONTROLLER = 'cvode'


def _resolve_vbdf_controller(solver_info, branch_count):
    """(controller, switch_stops) for the vbdf solve.

    'cvode' (the default): the CVODES-style step/order controller with a Newton convergence
    test, for every model. 'auto' picks 'cvode' for a switching rhs (at least one branch in
    the recorded Jacobian) and 'classic' for a smooth one; 'classic' forces the plain one.
    Measured time to a given cost / gradient accuracy against CVODES on four models
    (docs/aadc-ode-0.15-vbdf-driver.md, "Defaults"): on the smooth model (Teusink) the two
    are within about +-20 % cell by cell with no systematic winner; on the switching ones
    'classic' takes 0.9-1.8x (3compartment), 1.2-2x (control_parasymp) and up to ~40x the
    time of 'cvode' (simple_physiological, where it misses the tighter gradient targets), so
    'cvode' is the default everywhere.

    switch_stops defaults to 'off' for both: the solve steps THROUGH the switches. With
    'auto' the located crossing times enter the adjoint as frozen grid nodes, so the
    switch-time (saltation) term is missing; measured against converged references
    (docs/aadc-ode-0.15-vbdf-driver.md) that costs gradient accuracy -- 3compartment
    E_lv_A 3.4e-3 vs 4.6e-5 at rtol 1e-8 -- and the stops bought no speed on the
    circulation models. ``vbdf_switch_stops: auto`` opts back in.
    """
    choice = (solver_info or {}).get('vbdf_controller') or DEFAULT_VBDF_CONTROLLER
    if choice not in ('auto', 'classic', 'cvode'):
        raise ValueError(
            f"solver_info['vbdf_controller'] must be 'auto', 'classic' or 'cvode', "
            f"got {choice!r}.")
    if choice == 'auto':
        controller = 'cvode' if branch_count > 0 else 'classic'
    else:
        controller = choice
    switch_stops = (solver_info or {}).get('vbdf_switch_stops') or 'off'
    if switch_stops not in ('auto', 'off'):
        raise ValueError(
            f"solver_info['vbdf_switch_stops'] must be 'auto' or 'off', got {switch_stops!r}.")
    return controller, switch_stops


# Default error-control tolerance. 1e-8, not 1e-6: measured against converged CVODES references
# (docs/VALIDATION_vbdf_4models.md) 1e-6 leaves gradient components up to ~3e-3 off on the
# switching models; 1e-8 brings every component of all four benchmark models to within 1e-4
# (the references' own uncertainty) for ~1-1.6x the time.
DEFAULT_VBDF_RTOL = 1e-8


# Floor of the per-state error scale (passed to aadc-ode's vbdf.nominal_scale as floor_rel),
# relative to the largest state magnitude. aadc-ode's default, 1e-12, gives a state that stays
# ~1e-7 (a small compliance volume next to a 1e7 state) an absolute error weight ~1e-5 x 1e-12
# times rtol: below the round-off of the coupled Newton solve, so Newton fails over and over
# and the step collapses -- control_parasymp took ~460k steps and ~260 s per cost+gradient
# (24k Newton failures in its first 0.4 s). Measured over 1e-12..1e-3 and unscaled on the four
# benchmark models (docs/aadc-ode-0.15-vbdf-driver.md): 1e-9 is the most accurate setting that
# removes the collapse (control_parasymp 11.5k steps, 2.4 s), and changes nothing measurable on
# Teusink / 3compartment / simple_physiological at the default rtol.
DEFAULT_VBDF_SCALE_FLOOR = 1e-9


def _resolve_vbdf_scale_floor(solver_info):
    return float((solver_info or {}).get('vbdf_scale_floor', DEFAULT_VBDF_SCALE_FLOOR))


# How the vbdf driver differentiates the computed solution: 'adjoint' (one reverse walk,
# adjoint_multi; cost independent of the number of calibrated values) or 'tangent' (forward
# sensitivities, VbdfIntegrator.tangent; one direction per calibrated value). Both give the
# derivative of the same discrete solution, equal to round-off.
# Default 'adjoint'. Measured with aadc-ode 0.15.0 (controller 'cvode', stops off; time to a
# given cost / gradient accuracy against converged references, docs/aadc-ode-0.15-vbdf-driver.md
# "Defaults"): the tangent is ~10 % faster on the smallest model (Teusink, 14 states) but
# 1.0-1.4x the adjoint's time on 3compartment and 2-6x on simple_physiological and
# control_parasymp, where it loses to CVODES -- with only 4-5 parameters; the adjoint's cost
# does not grow with the parameter count.
VBDF_GRADIENTS = ('adjoint', 'tangent')
DEFAULT_VBDF_GRADIENT = 'adjoint'


def _resolve_vbdf_gradient(solver_info):
    mode = (solver_info or {}).get('vbdf_gradient') or DEFAULT_VBDF_GRADIENT
    if mode not in VBDF_GRADIENTS:
        raise ValueError(
            f"solver_info['vbdf_gradient'] must be one of {list(VBDF_GRADIENTS)}, got {mode!r}.")
    return mode


def _resolve_vbdf_rtol(solver_info):
    si = solver_info or {}
    return float(si.get('vbdf_rtol', si.get('rtol', DEFAULT_VBDF_RTOL)))


def _cost_and_grad_vbdf(pid, param_vals):
    """Cost and gradient via aadc-ode ``VbdfIntegrator`` (adaptive variable-order
    BDF, discrete adjoint of the computed solution). aadc-ode >= 0.15; selected by
    ``solver_info['gradient_strategy'] = 'vbdf'`` on ``semi_implicit_signed``.

    Dependencies: ``pip install aadc aadc-ode`` (aadc-ode >= 0.15). The caller
    (``cost_and_grad``) has already checked ``_vbdf_available()``.
    """
    import aadc
    import aadc_ode

    sim_helper = pid.sim_helper
    n = sim_helper.STATE_COUNT
    model = sim_helper.model
    dt = float(sim_helper.dt)
    pre_steps = sim_helper.pre_steps
    n_steps = sim_helper.n_steps
    total_steps = pre_steps + n_steps

    param_names_raw = pid.param_id_info["param_names"]
    n_p = len(param_names_raw)
    p_values = [float(param_vals[i]) for i in range(n_p)]

    # ---- Every target of every calibrated row. A grouped row (several targets, one value)
    # drives ALL its targets, so each target is a kernel input fed by the row's one kernel
    # parameter and dJ/dp of the row is the sum over its targets. (Reading only target[0] --
    # as _ad_param_var_indices does -- differentiates one vessel of the group: on
    # simple_physiological's two-sided leg/arm/head resistances that halved the gradient.)
    ad_groups = []    # param index -> [variable indices it sets]
    init_state = {}   # param index -> [state indices it seeds] (the *_init links)
    for k, name_or_list in enumerate(param_names_raw):
        idxs = []
        for target in as_name_list(name_or_list):
            kind, idx = sim_helper._resolve_name(target)
            if kind != 'var':
                raise ValueError(
                    f"gradient_strategy='vbdf': parameter target '{target}' resolves to "
                    f"{kind or 'nothing'}, not a model variable.")
            idxs.append(idx)
            # A parameter may set a variable (into the rates) AND a state's initial value;
            # the latter's gradient flows through the adjoint's initial-state seed. The link is
            # the helper's own (init_state_index), so it is exactly the one set_param_vals
            # applies to the forward solve.
            si = sim_helper.init_state_index(idx) if hasattr(sim_helper, 'init_state_index') \
                else None
            if si is not None:
                init_state.setdefault(k, []).append(si)
        ad_groups.append(idxs)

    variables_all = list(sim_helper._numeric_variables_all)
    for ci, idx in enumerate(sim_helper.constant_indices):
        variables_all[idx] = sim_helper.variables[ci]

    def _x0(pv):
        x = np.array([float(s) for s in sim_helper.states[:n]], float)
        for kk, sis in init_state.items():
            for si in sis:
                x[si] = pv[kk]
        return x

    # ---- Observables: the constant observables, their operand (state or
    # algebraic var) and reduction. Refuse anything the sampled-operand cost
    # cannot reproduce, rather than silently minimise a different function.
    obs_info = pid.obs_info
    if obs_info is None:
        return 0.0, np.zeros(n_p)

    # Single straight-line integration only. The cost below reads the flat exp-0/sub-0
    # obs arrays and weights (scaled_weight_const_from_exp_sub[0][0]); a protocol with
    # several experiments / sub-experiments resets the state and changes parameters per
    # sub-experiment, so using the first would differentiate the wrong thing silently.
    # Refuse, matching the tape path's guard (review finding I5).
    num_experiments = pid.protocol_info.get("num_experiments", 1) if pid.protocol_info else 1
    num_sub_per_exp = pid.protocol_info.get("num_sub_per_exp", [1]) if pid.protocol_info else [1]
    if num_experiments > 1 or any(n > 1 for n in num_sub_per_exp):
        raise NotImplementedError(
            f"gradient_strategy='vbdf' records a single straight-line integration and cannot "
            f"represent a protocol with {num_experiments} experiment(s) and sub-experiment "
            f"counts {list(num_sub_per_exp)}. Use a single-experiment obs_data, or a different "
            f"gradient strategy.")

    gt_const = obs_info.get("ground_truth_const", [])
    std_const = obs_info.get("std_const_vec", [])
    operations = obs_info.get("operations", [])
    operand_names = obs_info.get("operands", [])
    data_types = obs_info.get("data_types", [])
    gt_series = obs_info.get("ground_truth_series", [])
    std_series = obs_info.get("std_series_vec", [])
    obs_dts = obs_info.get("obs_dt", [])
    cost_types = pid.cost_type if hasattr(pid, 'cost_type') and pid.cost_type is not None \
        else ['gaussian_MLE'] * (len(gt_const) + len(gt_series))
    # The weight vectors are indexed by data_item ROW (jj), not by the per-type counter: the
    # pipeline builds each one full length over all data_items and zeroes the rows of the
    # other type (cost_calc, #349). Reading them by const_idx / series_idx agreed only while
    # the items of a type happened to lead the list.
    n_items = len(operand_names)
    weights = pid.protocol_info["scaled_weight_const_from_exp_sub"][0][0] \
        if pid.protocol_info and "scaled_weight_const_from_exp_sub" in pid.protocol_info \
        else np.ones(n_items)
    weights_series = pid.protocol_info["scaled_weight_series_from_exp_sub"][0][0] \
        if pid.protocol_info and "scaled_weight_series_from_exp_sub" in pid.protocol_info \
        else np.ones(n_items)

    # Authoritative weighted-observable denominator: the count get_cost_obs_and_pred_from_params
    # divides by, over EVERY weighted slot -- constants AND series. The tape path uses the same
    # (pid._num_weighted_obs_by_exp_sub); matching it is what keeps the vbdf cost a faithful copy
    # of the minimised cost (a constant factor on the cost is a constant factor on the gradient).
    # Fall back to the constant-only count when the param-id object does not expose it.
    weighted_obs_denom = None
    _nwb = getattr(pid, '_num_weighted_obs_by_exp_sub', None)
    if _nwb is not None:
        try:
            weighted_obs_denom = float(_nwb[0][0])
        except Exception:
            weighted_obs_denom = None
    if not weighted_obs_denom:
        weighted_obs_denom = float(sum(1 for jj in range(n_items)
                                       if (weights[jj] if data_types[jj] == 'constant'
                                           else weights_series[jj]) != 0)) or 1.0

    def _cost_scale_for(idx):
        """0.5 for gaussian_MLE, 1.0 for MSE, None otherwise. Indexed by the observable's
        position jj (cost_type is per-observable), exactly as the tape path's _cost_scale."""
        name = cost_types[idx] if idx < len(cost_types) else 'gaussian_MLE'
        return {'gaussian_MLE': 0.5, 'MSE': 1.0}.get(name)

    supported_ops = (None, 'mean', 'max', 'min', 'max_minus_min')
    # distinct operands (keyed by (kind, idx)) -> column in the operand kernel g
    operand_cols = {}
    operand_spec = []   # per column: (kind, resolved_idx, raw_name)
    obs_list = []       # per constant observable: (col, operation, gt, std, w, scale)
    series_list = []    # per series observable: (col, gt_array, std_array, w, scale, obs_dt)
    const_idx = 0
    series_idx = 0
    unsupported = []

    def _operand_col(kind, si, op_name):
        key = (kind, si)
        if key not in operand_cols:
            operand_cols[key] = len(operand_spec)
            operand_spec.append((kind, si, op_name))
        return operand_cols[key]

    for jj in range(len(operand_names)):
        dtype = data_types[jj] if jj < len(data_types) else 'constant'
        op_name = operand_names[jj][0] if isinstance(operand_names[jj], (list, tuple)) \
            else operand_names[jj]
        operation = operations[jj] if jj < len(operations) else None
        kind, si = sim_helper._resolve_name(op_name)
        scale = _cost_scale_for(jj)

        if dtype == 'constant':
            if const_idx >= len(gt_const):
                const_idx += 1
                continue
            if kind not in ('state', 'var') or si is None or operation not in supported_ops:
                unsupported.append(f"{op_name} (op={operation}, kind={kind})")
                const_idx += 1
                continue
            if scale is None:
                unsupported.append(f"{op_name} (cost_type={cost_types[jj]})")
                const_idx += 1
                continue
            col = _operand_col(kind, si, op_name)
            obs_list.append((col, operation, float(gt_const[const_idx]),
                             float(std_const[const_idx]), float(weights[jj]), scale))
            const_idx += 1

        elif dtype == 'series':
            # A series observable scores the whole sampled trajectory against a target
            # series, point by point -- no reduction. The operand is sampled into g exactly
            # like a constant operand; the per-point residual and its exact adjoint seed are
            # built below, after the forward solve.
            if series_idx >= len(gt_series):
                series_idx += 1
                continue
            if kind not in ('state', 'var') or si is None:
                unsupported.append(f"{op_name} (series, kind={kind})")
                series_idx += 1
                continue
            if scale is None:
                unsupported.append(f"{op_name} (series, cost_type={cost_types[jj]})")
                series_idx += 1
                continue
            gt_s = np.asarray(gt_series[series_idx], dtype=float)
            std_raw = np.asarray(std_series[series_idx], dtype=float) \
                if series_idx < len(std_series) else np.asarray(1.0)
            if std_raw.ndim == 0:
                std_raw = np.full(len(gt_s), float(std_raw))
            w_s = float(weights_series[jj])
            obs_dt_s = float(obs_dts[series_idx]) if series_idx < len(obs_dts) else dt
            col = _operand_col(kind, si, op_name)
            series_list.append((col, gt_s, std_raw, w_s, scale, obs_dt_s))
            series_idx += 1

        else:
            unsupported.append(f"{op_name} (data_type={dtype})")

    if unsupported:
        raise NotImplementedError(
            f"gradient_strategy='vbdf' cannot represent {len(unsupported)} observable(s): "
            f"{unsupported}. Supported: state or algebraic-variable operands as a constant "
            f"(mean/max/min/max_minus_min or final value) or as a series, with gaussian_MLE/MSE "
            f"cost. Use a different observable set or gradient_strategy.")
    if not obs_list and not series_list:
        return 0.0, np.zeros(n_p)
    needs_vars = any(kind == 'var' for kind, _, _ in operand_spec)

    # The kernels are recorded at t = 0 and have no time input (#359).
    from libcuflynx.solver_wrappers.aadc_python_solver_helper import (
        recording_key, refuse_time_dependent_rates)
    refuse_time_dependent_rates(sim_helper, variables_all, "gradient_strategy 'vbdf'")

    # ---- Record rates kernel f and operand kernel g once, cached on pid, and again when what
    # they bake in changed. The calibrated parameters enter as kernel params, and the computed
    # constants are recomputed on the tape from them, so param -> computed-constant -> rhs
    # derivatives flow. Every other variable (a params_to_change value, a constant moved by
    # set_param_vals, a parameter not calibrated in this run) is a float on the kernels, so a
    # kernel kept across a change of one would integrate the old model (#265): the key is
    # those values, the AD set and the operands.
    kernel_key = recording_key(variables_all, [i for g in ad_groups for i in g], n,
                               [list(map(str, spec)) for spec in operand_spec])
    cache = getattr(pid, '_aadc_vbdf', None)
    if cache is None or cache.get('key') != kernel_key:
        def _vars_tape(k_params):
            v = list(variables_all)
            for i, idxs in enumerate(ad_groups):
                for idx in idxs:
                    v[idx] = k_params[i]
            if hasattr(model, 'compute_computed_constants'):
                try:
                    model.compute_computed_constants(v)
                except TypeError:
                    model.compute_computed_constants(aadc.idouble(0.0), v)
            return v

        x0_num = [float(s) for s in _x0(p_values)]

        f_kernel = aadc_ode.Kernel()
        xs, ps = f_kernel.begin(n_states=n, n_params=n_p, y0=x0_num, p0=list(p_values))
        v = _vars_tape(ps)
        r = [aadc.idouble(0.0)] * n
        model.compute_rates(aadc.idouble(0.0), list(xs), r, v)
        zero = 0.0 * ps[0] if n_p > 0 else aadc.idouble(0.0)
        f_kernel.end([ri if isinstance(ri, aadc.idouble) else zero + float(ri) for ri in r])
        f_kernel.compile()

        g_kernel = aadc_ode.Kernel()
        xs2, ps2 = g_kernel.begin(n_states=n, n_params=n_p, y0=x0_num, p0=list(p_values))
        v2 = _vars_tape(ps2)
        r2 = [aadc.idouble(0.0)] * n
        model.compute_rates(aadc.idouble(0.0), list(xs2), r2, v2)
        if needs_vars:
            try:
                model.compute_variables(aadc.idouble(0.0), list(xs2), r2, v2)
            except AttributeError:
                pass
        zero2 = 0.0 * ps2[0] if n_p > 0 else aadc.idouble(0.0)
        outs = []
        for kind, si, _ in operand_spec:
            o = xs2[si] if kind == 'state' else v2[si]
            outs.append(o if isinstance(o, aadc.idouble) else zero2 + float(o))
        g_kernel.end(outs)
        g_kernel.compile()

        controller, switch_stops = _resolve_vbdf_controller(
            sim_helper.solver_info, int(f_kernel.jacobian_branch_count))
        cache = dict(n_p=n_p, ad_groups=[list(g) for g in ad_groups], key=kernel_key,
                     operand_spec=list(operand_spec), f=f_kernel, g=g_kernel,
                     controller=controller, switch_stops=switch_stops, scale=None)
        pid._aadc_vbdf = cache

    f_kernel, g_kernel = cache['f'], cache['g']
    controller, switch_stops = cache['controller'], cache['switch_stops']

    # Per-state nominal magnitude scale (so the error test means the same for a
    # large pressure and a small volume; essential on the switching models where
    # an unscaled test collapses to h_min at the valves). Computed once.
    scale_floor = _resolve_vbdf_scale_floor(sim_helper.solver_info)
    if cache.get('scale') is None or cache.get('scale_floor') != scale_floor:
        try:
            cache['scale'] = list(aadc_ode.vbdf.nominal_scale(
                f_kernel, _x0(p_values).tolist(), list(p_values), dt, total_steps,
                rtol=1e-4, switch_stops='auto', floor_rel=scale_floor))
        except Exception as e:
            warnings.warn(f"gradient_strategy='vbdf': the per-state scale pre-run failed ({e}); "
                          f"integrating with aadc-ode's relative error weights instead.")
            cache['scale'] = None
        cache['scale_floor'] = scale_floor
    scale = cache['scale']

    rtol = _resolve_vbdf_rtol(sim_helper.solver_info)
    # The Jacobian provider is not chosen here: aadc-ode 0.15 uses its ForwardJacobian
    # (forward-mode, core >= 2.27) automatically for every Kernel-driven solver and has no
    # VbdfOptions.jacobian field.
    sample_steps = [pre_steps + j for j in range(n_steps + 1)]
    opt_kw = dict(dt=dt, n_steps=total_steps, sample_steps=sample_steps, rtol=rtol,
                  scale=scale, controller=controller)
    if switch_stops not in (None, 'off'):
        opt_kw['switch_stops'] = switch_stops
    options = aadc_ode.vbdf.make_options(**opt_kw)

    # The library's diagnostics (VbdfWarning: an unconverged replay row, an h_min floor, an
    # under-resolved sensitivity, ...) are passed through untouched -- they are the only
    # signal that a forward or a gradient is not to be trusted. Python's default filter
    # shows each once per call site, so a calibration loop is not flooded.
    it = aadc_ode._aadcode.VbdfIntegrator(f_kernel, g_kernel)
    it.forward(_x0(p_values).tolist(), list(p_values), options)

    S = np.asarray(it.samples(), float)        # [n_samples, n_operands]
    n_samples = S.shape[0]

    # ---- Cost and the per-sample seed dcost/dS, reproducing the CA cost exactly
    # (gaussian_MLE => 0.5 * ((obs-gt)/std)^2 * w / weighted_obs_denom, summed).
    cost = 0.0
    seed = np.zeros_like(S)
    for col, operation, gt, std, w, scale_c in obs_list:
        series = S[:, col]
        if operation == 'mean':
            obs_val = float(series.mean())
        elif operation == 'max':
            k_ex = int(np.argmax(series)); obs_val = float(series[k_ex])
        elif operation == 'min':
            k_ex = int(np.argmin(series)); obs_val = float(series[k_ex])
        elif operation == 'max_minus_min':
            k_hi = int(np.argmax(series)); k_lo = int(np.argmin(series))
            obs_val = float(series[k_hi] - series[k_lo])
        else:  # final value
            obs_val = float(series[-1])
        resid = (obs_val - gt) / std
        cost += scale_c * resid * resid * w / weighted_obs_denom
        factor = scale_c * 2.0 * (obs_val - gt) / (std * std) * w / weighted_obs_denom
        if operation == 'mean':
            seed[:, col] += factor / n_samples
        elif operation in ('max', 'min'):
            seed[k_ex, col] += factor
        elif operation == 'max_minus_min':
            seed[k_hi, col] += factor
            seed[k_lo, col] -= factor
        else:
            seed[-1, col] += factor

    # ---- Series observables: score the sampled trajectory against the target series point
    # by point, aligning the simulation grid (dt) to the observation grid (obs_dt) by linear
    # interpolation -- the SAME on-grid interpolation the tape path uses, so cost and seed
    # match get_cost_obs_and_pred_from_params. The interpolation weights depend only on the
    # two grids (never on the parameters), so seeding the two bracketing samples with the
    # interpolation weights makes the adjoint seed exact.
    for col, gt_s, std_s, w_s, scale_c, obs_dt_s in series_list:
        if w_s <= 0:
            continue
        terms = []   # (lower, frac, sim_val, gt_k, std_k)
        for k in range(len(gt_s)):
            pos = k * obs_dt_s / dt
            lower = int(np.floor(pos))
            if lower >= n_samples - 1:
                if lower == n_samples - 1 and abs(pos - lower) < 1e-9:
                    sim_val = float(S[lower, col]); frac = 0.0
                else:
                    break  # past the end of the simulation: no sample to compare
            else:
                frac = pos - lower
                sim_val = float(S[lower, col]) * (1.0 - frac) + float(S[lower + 1, col]) * frac
            std_k = float(std_s[k]) if k < len(std_s) else 1.0
            terms.append((lower, frac, sim_val, float(gt_s[k]), std_k))
        n_pts = len(terms)
        if n_pts == 0:
            continue
        for lower, frac, sim_val, gt_k, std_k in terms:
            resid = (sim_val - gt_k) / std_k
            cost += scale_c * resid * resid * w_s / n_pts / weighted_obs_denom
            factor = scale_c * 2.0 * (sim_val - gt_k) / (std_k * std_k) \
                * w_s / n_pts / weighted_obs_denom
            seed[lower, col] += factor * (1.0 - frac)
            if frac != 0.0:
                seed[lower + 1, col] += factor * frac

    if _resolve_vbdf_gradient(sim_helper.solver_info) == 'tangent':
        # Forward sensitivities along one direction per calibrated value: d(y0, p)/d theta_k
        # is e_k in p plus the states it initialises (*_init). dcost/dtheta = seed . dS/dtheta.
        seeds = np.zeros((n_p, n + n_p))
        for k in range(n_p):
            seeds[k, n + k] = 1.0
            for si in init_state.get(k, []):
                seeds[k, si] = 1.0
        J = np.asarray(it.tangent(np.ascontiguousarray(seeds)), float)   # [samples, operands, k]
        return float(cost), np.einsum('so,sok->k', seed, J)

    # One multi-seed reverse walk: dcost/dy0 and dcost/dp of the discrete map.
    dy0, dp = it.adjoint_multi(seed[None])
    grad = np.asarray(dp[0], float).copy()
    xb0 = np.asarray(dy0[0], float)
    for kk, sis in init_state.items():       # add the initial-state links (*_init)
        for si in sis:
            grad[kk] += xb0[si]
    return float(cost), grad
