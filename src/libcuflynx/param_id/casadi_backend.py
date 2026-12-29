"""CasADi symbolic cost / gradient / observable evaluation for the param-id classes.

Every public function takes the param-id object as its first argument (``pid``), and reads
and writes state directly on it -- ``pid.cost_symb``, ``pid.cost_func`` and friends stay
instance attributes exactly as they were when this code lived in ``paramID.py``. Nothing
here imports ``param_id.paramID``: the dependency runs one way only, and the module is
importable on its own. This mirrors ``param_id.plot_outputs``, which is likewise called
with a param-id handle rather than importing the class.

``ParamID`` keeps thin delegating methods (``get_cost_ca``, ``get_jac_cost_ca``,
``get_obs_ca``, ``build_casadi_functions``) so external callers -- ``plot_outputs.py``, the
test-suite stubs that implement the same duck-typed contract -- are unaffected.

Generic methods this module calls back into on ``pid``:
  - ``get_cost_and_obs_from_params(param_vals, do_ad=True)``
  - ``get_obs_output_dict(obs_item, get_all_series, is_symbolic=True)``

CasADi is optional. The import is guarded here the same way ``param_id.math_backend`` and
``solver_wrappers`` guard theirs, so importing this module never fails; ``require_casadi()``
raises only once a CasADi path is actually taken.
"""
import contextlib
import hashlib

import numpy as np

from libcuflynx.protocol_runners.derived_series import refuse_symbolic_rejects

try:
    import casadi as ca
except ImportError:
    ca = None


#: Kept as a module constant so the solver factory and the run scripts can say the same thing
#: (#435). CasADi is an optional extra because it is 221 MB -- by far the largest thing in the
#: dependency set after autoemulate's torch -- and nothing but the casadi_python model type and
#: the symbolic-AD gradient path ever touches it.
CASADI_MISSING_MESSAGE = (
    "CasADi is required for symbolic or casadi_python workflows but is not installed. "
    'Install it with `pip install "libcuflynx[casadi]"` (it adds about 221 MB).')


def require_casadi():
    if ca is None:
        raise ImportError(CASADI_MISSING_MESSAGE)


def as_casadi_column(x):
    """Column vector, for either a numeric array or a casadi symbolic."""
    require_casadi()
    if isinstance(x, (np.ndarray, list, tuple)):
        return ca.DM(np.asarray(x, dtype=float).reshape(-1, 1))
    return ca.reshape(x, x.numel(), 1)


def content_hash(obj):
    """Stable content digest of nested lists/dicts/arrays, for cache keys.

    Not repr(): numpy truncates the repr of an array past ~1000 elements
    ('array([0, 1, 2, ..., 9997, 9998, 9999])'), so two different long observation series --
    exactly the thing this is used to distinguish -- can share a repr. Hash the raw bytes
    instead, tagging dtype and shape so arrays that differ only in those still separate.
    """
    digest = hashlib.blake2b(digest_size=16)

    def update(value):
        if isinstance(value, np.ndarray):
            digest.update(b'\x01' + str(value.dtype).encode() + str(value.shape).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, (list, tuple)):
            digest.update(b'\x02')
            for item in value:
                update(item)
            digest.update(b'\x03')
        elif isinstance(value, dict):
            digest.update(b'\x04')
            for key in sorted(value, key=repr):
                update(key)
                update(value[key])
            digest.update(b'\x05')
        else:
            digest.update(b'\x06' + repr(value).encode())

    update(obj)
    return digest.hexdigest()


from libcuflynx.parsers.PrimitiveParsers import (expand_modifier_param_vals,
                                      modifier_weights_by_index, param_entry_labels)
from libcuflynx.protocol_runners.offline_warm_up import warm_up_inputs
from libcuflynx.solver_wrappers.param_grouping import pair_names_with_values


def functions_cache_key(pid, param_names, get_all_series):
    """Signature of everything the CasADi symbolic graph is built from, so that the graph can
    be built once and re-evaluated at new parameter values.

    The free parameters enter the graph symbolically, so the key deliberately does NOT
    include their numeric values. Everything else does, because get_cost_and_obs_from_params
    bakes it into the SX graph as literal constants: the ground truth, the standard
    deviations, the per-experiment/sub weights, the cost type, the params_to_change
    protocol values and traces, the derived series, and the offline warm-up. Those are all
    reachable through public setters (set_ground_truth_data, set_obs_info,
    set_protocol_info) and by direct mutation of obs_info, so without them in the key a flow
    that re-points the data --
    `set_ground_truth_data(A); run(); set_ground_truth_data(B); run()`, a staged
    re-calibration, MCMC after calibration --
    would hit the cache and silently keep optimising against the *previous* data while
    reporting a plausible converged cost. Hashing them here rather than clearing the key in
    each setter also covers in-place mutation, which no setter can intercept.
    """
    pnames = tuple(n[0] if isinstance(n, (list, tuple)) else n for n in param_names)
    proto = pid.protocol_info or {}
    # A python derivation's outputs that params_to_change sets or changes, or that a derived
    # series' operation_kwargs read, are numbers in the graph (``_frozen_variables_symb``,
    # ``DerivedSeries._kwarg``), so there the values of its calibrated inputs are in the key.
    derived_from = None
    runtime = getattr(pid.sim_helper, 'python_derivations', None)
    if runtime is not None and (runtime.changed_by(proto.get('params_to_change') or {})
                                or _series_read_outputs(proto.get('derived_series'), runtime)):
        derived_from = tuple(
            float(value) for name, value in zip(flatten_entries(pid.param_id_info)[0],
                                                pid.sim_helper.variables_subset)
            if runtime.key(name) in runtime.inputs)
    obs = pid.obs_info or {}
    data_sig = content_hash([
        obs.get('ground_truth_const'), obs.get('ground_truth_series'),
        obs.get('std_const_vec'), obs.get('std_series_vec'),
        obs.get('obs_dt'), obs.get('operands'), obs.get('operations'),
        obs.get('data_types'), obs.get('cost_type'), pid.cost_type,
        proto.get('scaled_weight_const_from_exp_sub'),
        proto.get('scaled_weight_series_from_exp_sub'),
        proto.get('params_to_change'), proto.get('protocol_traces'),
        proto.get('derived_series'),
        # a warm-up makes the graph start from the states, not from the constants they are
        # computed from: one added or taken away by set_protocol_info rebuilds it
        warm_up_inputs(proto),
    ])
    return (pnames, bool(get_all_series), float(pid.dt),
            repr(proto.get('sim_times')), repr(proto.get('pre_times')),
            repr(pid.solver_info.get('method') if pid.solver_info else None),
            data_sig, derived_from)


def _series_read_outputs(derived_series, runtime):
    """Whether an ``operation_kwargs`` value of ``derived_series`` names an output of a python
    derivation of ``runtime``."""
    def names(value):
        return [n for v in value for n in names(v)] if isinstance(value, list) else (
            [value] if isinstance(value, str) else [])
    return any(runtime.key(name) in runtime.outputs for entry in derived_series or ()
               for name in names(list((entry.get('operation_kwargs') or {}).values())))


#: casadi_integrator methods differentiated by forward sensitivities (CVODES/IDAS FSA, one
#: sensitivity per parameter) rather than reverse mode. Their reverse mode is the SUNDIALS
#: adjoint, whose backward solve fails with CV_TOO_MUCH_WORK on the valve switches of the
#: cardiovascular models (3compartment, stiff or not) where forward sensitivities match finite
#: differences.
FORWARD_SENSITIVITY_METHODS = ('cvodes', 'idas')


def _jit_in_graph(pid):
    """True when the symbolic (AD) integrator of ``pid.sim_helper`` is jit-compiled."""
    from libcuflynx.solver_wrappers.casadi_python_solver_helper import jit_supports_ad
    build = getattr(pid.sim_helper, '_build_integrator_opts', None)
    return bool(jit_supports_ad() and build is not None and build().get('jit', False))


def _jit_scope(pid):
    from libcuflynx.solver_wrappers.casadi_python_solver_helper import _jit_build
    return _jit_build(_jit_in_graph(pid))


def _call_jit(pid, func, *args):
    """``func(*args)``, serialised and cleaned up like a jit build: the first call of a gradient
    Function compiles its sensitivity functions."""
    with _jit_scope(pid):
        return func(*args)


def jacobian(pid, expr, arg):
    """d(expr)/d(arg), (expr.numel() x arg.numel()), by forward sensitivities on the SUNDIALS
    methods (FORWARD_SENSITIVITY_METHODS) and by ca.jacobian otherwise."""
    method = getattr(pid.sim_helper, 'solve_ivp_method', None)
    if method not in FORWARD_SENSITIVITY_METHODS:
        return ca.jacobian(expr, arg)
    n = arg.numel()
    eye = ca.DM.eye(n)
    seeds = [[eye[:, i]] for i in range(n)]
    # With a jit integrator (CasADi >= 3.8) ca.forward compiles the sensitivity functions.
    with _jit_scope(pid):
        sens = ca.forward([ca.reshape(expr, -1, 1)], [arg], seeds)
    return ca.horzcat(*[s[0] for s in sens])


def flatten_entries(param_id_info):
    """``(flat_member_names, per_entry_[(offset, weight), ...])`` for the params_for_id entries.

    One calibrated variable (theta) may govern several model constants: a grouped row shares
    one value across its members, a scale modifier applies ``theta * baseline_i``. The CasADi
    graph carries one SX symbol per *model constant*, so the jacobian is taken over every
    member and folded back per entry with ``d p_i/d theta`` -- the same affine weights the
    Myokit/FSA arm uses (``modifier_weights_by_index``: 1.0 for a shared-value group, the
    probed coefficient for a modifier). Both backends therefore answer the same question.
    """
    weights = modifier_weights_by_index(param_id_info)
    flat, entries = [], []
    for j, names in enumerate(param_id_info["param_names"]):
        members = list(names) if isinstance(names, (list, tuple)) else [names]
        w = weights.get(j)
        entry = []
        for i, member in enumerate(members):
            entry.append((len(flat), 1.0 if w is None else float(w[i])))
            flat.append(member)
        entries.append(entry)
    return flat, entries


def fold_entry_rows(matrix, entry_map, n_entries):
    """Fold a per-member jacobian (rows or columns indexed by member) into per-entry values.

    ``matrix`` is indexed ``[..., member]``; returns the same array with the last axis
    replaced by one column per calibrated variable, each the weighted sum over its members.
    """
    matrix = np.asarray(matrix, dtype=float)
    out = np.zeros(matrix.shape[:-1] + (n_entries,), dtype=float)
    for j, members in enumerate(entry_map):
        for offset, weight in members:
            out[..., j] += weight * matrix[..., offset]
    return out


def build_functions(pid, param_names, param_vals=None, get_all_series=False):
    """Build (or reuse) the cost, observable and gradient functions, and set the numeric point
    they are evaluated at. The functions hold the graph, so the solver helper is left in
    numeric mode: a run after this returns numbers."""
    require_casadi()
    refuse_symbolic_rejects(getattr(pid, 'protocol_info', None))
    try:
        _build_functions(pid, param_names, param_vals, get_all_series)
    finally:
        pid.sim_helper._do_ad = False


def _build_functions(pid, param_names, param_vals, get_all_series):
    # Flat member names + expanded values: a modifier's theta becomes fn(theta, baseline_i)
    # per target, exactly as the numeric protocol run does (expand_modifier_param_vals), so
    # the symbolic evaluation point and the simulated one are the same point.
    flat_names, entry_map = flatten_entries(pid.param_id_info)
    pid._casadi_entry_map = entry_map
    flat_vals = None
    if param_vals is not None:
        expanded = expand_modifier_param_vals(pid.param_id_info, param_vals)
        # a grouped row's one shared value goes to each of its members
        flat_vals = [value for names, entry in zip(pid.param_id_info["param_names"], expanded)
                     for _, value in pair_names_with_values(names, entry, 'params_for_id')]
    # Always refresh the numeric evaluation point (parameter values + init-seeded states).
    pid.sim_helper._create_param_subset(flat_names, flat_vals)

    # Build the symbolic graph once per structure. On a symbolic BDF / semi_implicit_euler
    # solve the graph is a mapaccum of thousands of rootfinder steps, and ca.gradient unrolls
    # sensitivities across all of them -- rebuilding it on every get_cost_ca / get_jac_cost_ca
    # call (twice per optimiser iteration) is what made long-run stiff multi-start impractical.
    cache_key = functions_cache_key(pid, param_names, get_all_series)
    if getattr(pid, '_casadi_functions_cache_key_val', None) == cache_key:
        return

    pid.cost_symb, pid.obs_dict_symb = pid.get_cost_and_obs_from_params(param_vals, do_ad=True)

    obs_outputs = []
    obs_meta = []

    for i, obs_item in enumerate(pid.obs_dict_symb):
        if obs_item is None:
            # a segment the cost does not simulate (a prediction/validation-only experiment)
            continue
        output_dict = pid.get_obs_output_dict(obs_item, get_all_series, is_symbolic=True)
        if get_all_series:
            obs_dict_item, obs_series_array_all = output_dict
            pid.obs_series_array_all_vec = ca.vertcat(*obs_series_array_all)
        else:
            obs_dict_item = output_dict

        for key in ['const', 'series', 'amp', 'phase']:
            val = obs_dict_item[key]

            if val is None:
                continue

            if isinstance(val, list):
                # series/amp/phase come back as a list with one entry per data item of
                # that type, each entry being a whole trace. Flatten each entry into the
                # obs vector but record the individual sizes, so get_obs can rebuild
                # the list of traces that the numpy path (and the plotting) expects.
                entry_sizes = []
                for entry in val:
                    entry_col = as_casadi_column(entry)
                    obs_outputs.append(entry_col)
                    entry_sizes.append(entry_col.size1())
                obs_meta.append((key, i, entry_sizes))
            else:
                obs_outputs.append(val)
                obs_meta.append((key, i, val.size1()))

    # the graph's own symbols: a numeric run in between gives the helper new ones
    pid._casadi_graph_symbols = (pid.sim_helper.states_symb, pid.sim_helper.variables_symb,
                                 pid.sim_helper.variables_symb_subset)
    pid.obs_vec = ca.vertcat(*obs_outputs)
    pid.obs_meta = obs_meta

    # d(cost)/d(member) for every model constant; folded to d(cost)/d(theta) per calibrated
    # variable after evaluation (fold_entry_rows). The weights are constants, so folding the
    # numbers is identical to substituting theta symbolically and differentiating -- and it
    # keeps one code path for ungrouped rows, groups and modifiers.
    pid.jac_cost_symb = jacobian(pid, pid.cost_symb, pid.sim_helper.variables_symb_subset).T

    pid.cost_func = ca.Function('cost_func', [pid.sim_helper.states_symb, pid.sim_helper.variables_symb], [pid.cost_symb])

    if get_all_series:
        pid.obs_func = ca.Function('obs_func', [pid.sim_helper.states_symb, pid.sim_helper.variables_symb], [pid.obs_vec, pid.obs_series_array_all_vec])
    else:
        pid.obs_func = ca.Function('obs_func', [pid.sim_helper.states_symb, pid.sim_helper.variables_symb], [pid.obs_vec])

    pid.jac_cost_func = ca.Function('jac_cost_func', [pid.sim_helper.states_symb, pid.sim_helper.variables_symb], [pid.jac_cost_symb])

    pid._casadi_functions_cache_key_val = functions_cache_key(pid, param_names, get_all_series)
    # The graph is evaluated at the helper's values: the protocol run that built it left each
    # params_to_change key at its last sub-experiment's value, and a calibrated key symbolic
    # where it is null must be at its calibrated value.
    pid.sim_helper._create_param_subset(flat_names, flat_vals)


@contextlib.contextmanager
def _evaluating(pid):
    """Evaluate the graph at the helper's values, then reset_and_clear the helper, as a numeric
    run does: build_functions sets the evaluation point into it, which a later run or offline
    warm-up would otherwise start from."""
    try:
        yield
    finally:
        pid.sim_helper.reset_and_clear()


def get_jac_cost(pid, param_vals):
    with _evaluating(pid):
        return _get_jac_cost(pid, param_vals)


def _get_jac_cost(pid, param_vals):
    param_names = pid.param_id_info["param_names"]
    build_functions(pid, param_names, param_vals)
    per_member = np.array(_call_jit(
        pid, pid.jac_cost_func, pid.sim_helper.states, pid.sim_helper.variables)).flatten()
    # sum_i (dJ/dp_i) * dp_i/dtheta -- a no-op for ungrouped rows (one member, weight 1).
    return fold_entry_rows(per_member, pid._casadi_entry_map,
                           len(pid.param_id_info["param_names"]))


def get_cost(pid, param_vals):
    with _evaluating(pid):
        build_functions(pid, pid.param_id_info["param_names"], param_vals)
        return pid.cost_func(pid.sim_helper.states, pid.sim_helper.variables)


def get_observable_sensitivities(pid, param_vals):
    """See :func:`_get_observable_sensitivities`."""
    with _evaluating(pid):
        return _get_observable_sensitivities(pid, param_vals)


def _get_observable_sensitivities(pid, param_vals):
    """d(observable feature)/d(param) for the scalar (const) observables, via the exact CasADi
    jacobian of the symbolic observable vector w.r.t. the parameters.

    Returns ``{observable_label: {param_name: d(feature)/d(param)}}`` (see
    ``ParamID._observable_label``). This is the CasADi arm of
    ``ParamID.get_observable_sensitivities`` -- the backend-agnostic local-sensitivity
    accessor -- and mirrors how get_jac_cost differentiates the cost, but for each observable
    output instead of the aggregated cost.
    """
    import casadi as ca
    param_names = pid.param_id_info["param_names"]
    # One column per calibrated variable, keyed by entry label -- a grouped or modifier entry
    # reports d(feature)/d(theta) summed over its members, matching the Myokit FSA arm.
    flat_names = param_entry_labels(pid.param_id_info)
    build_functions(pid, param_names, param_vals)

    # jacobian of the flattened observable vector w.r.t. the differentiated parameter subset.
    states_symb, variables_symb, subset_symb = pid._casadi_graph_symbols
    jac_func = ca.Function('obs_jac_func', [states_symb, variables_symb],
                           [jacobian(pid, pid.obs_vec, subset_symb)])
    jac = np.array(_call_jit(pid, jac_func, pid.sim_helper.states, pid.sim_helper.variables))  # [rows x members]
    jac = fold_entry_rows(jac, pid._casadi_entry_map, len(flat_names))  # [rows x entries]

    # Each segment (sub-experiment, flat over the experiments) has its own 'const' block in
    # obs_vec, with a row for every scalar observable in const-index order. An observable's row
    # is the one in the block of the segment it was measured in.
    obs_info = pid.obs_info
    first_segment = np.concatenate([[0], np.cumsum(pid.protocol_info["num_sub_per_exp"])])
    out = {}
    idx = 0
    for key, segment, size in pid.obs_meta:
        if key == 'const':
            for k, obs_idx in enumerate(obs_info["const_idx_to_obs_idx"]):
                if segment == (first_segment[int(obs_info["experiment_idxs"][obs_idx])]
                               + int(obs_info["subexperiment_idxs"][obs_idx])):
                    out[pid._observable_label(obs_idx)] = {
                        name: float(jac[idx + k, j]) for j, name in enumerate(flat_names)}
        idx += sum(size) if isinstance(size, list) else size
    return out


def get_obs(pid, param_vals, get_all_series=False):
    """The observables at ``param_vals`` from the graph (with every series if
    ``get_all_series``), in the form the numeric protocol run returns."""
    with _evaluating(pid):
        return _get_obs(pid, param_vals, get_all_series)


def _get_obs(pid, param_vals, get_all_series=False):
    param_names = pid.param_id_info["param_names"]
    build_functions(pid, param_names, param_vals, get_all_series)
    obs_val = pid.obs_func(pid.sim_helper.states, pid.sim_helper.variables)

    if get_all_series:
        obs_dict, obs_series_array_all = obs_val
        series_np = np.array(obs_series_array_all)

        obs_series_array_all_formatted = [
            [series_np[i, :] for i in range(series_np.shape[0])]
        ]
    else:
        obs_dict = obs_val
    obs_dict = np.array(obs_dict).flatten()

    obs = []

    num_items = len(pid.obs_dict_symb)
    for _ in range(num_items):
        obs.append({
            'const': None,
            'series': None,
            'amp': None,
            'phase': None,
        })

    idx = 0
    for key, i, size in pid.obs_meta:
        if isinstance(size, list):
            # a list of sizes means one trace per data item of this type
            traces = []
            for trace_size in size:
                traces.append(obs_dict[idx:idx+trace_size])
                idx += trace_size
            obs[i][key] = traces
            continue

        obs[i][key] = obs_dict[idx:idx+size]

        idx += size

    if get_all_series:
        return obs, obs_series_array_all_formatted
    else:
        return obs
