"""
protocol_executor.py — shared core protocol simulation loop.

ProtocolExecutor owns the multi-experiment / multi-subexperiment loop that is
common to ProtocolRunner, ParamID, and sobol_SA.  It accepts any
SimulationHelper (myokit, libopencor, python) that has already been constructed by
the caller.

For standalone use (without a pre-built SimulationHelper) use ProtocolRunner
from libcuflynx.protocol_runners.protocol_runner instead.
"""

import numpy as np

from libcuflynx.protocol_runners.offline_warm_up import apply_offline_pre_time, warm_up_inputs
from libcuflynx.errors import CAInputError
from libcuflynx.solver_wrappers.param_grouping import pair_names_with_values


def null_keys(params_to_change):
    """The params_to_change keys given null (the model's value) in any sub-experiment."""
    return [k for k, rows in (params_to_change or {}).items()
            if any(v is None for row in rows for v in row)]


def variable_of(sim_helper, name):
    """The model variable ``name`` stands for, the same for every name ``sim_helper`` takes for it
    (``global/G``, ``parameters_global/G``); ``name`` itself when it cannot tell."""
    resolve = getattr(sim_helper, '_resolve_name', None)
    found = resolve(name) if resolve is not None else (None, None)
    return name if found[0] is None else found


def values_by_variable(sim_helper, id_param_names, id_param_vals):
    """{:func:`variable_of` each calibrated parameter: its value}."""
    return {variable_of(sim_helper, name): v
            for names, val in zip(id_param_names, id_param_vals)
            for name, v in pair_names_with_values(names, val, 'params_to_change null')}


def model_values(sim_helper, keys, id_param_names=None, id_param_vals=None):
    """{key: the value null stands for}: the calibrated value of a key whose parameter
    ``id_param_names`` has, by any of its names; None for a parameter a python derivation sets,
    which ``set_param_vals`` then takes from the derivation; else the model's value as loaded,
    whatever a protocol or set_param_vals has since written to ``sim_helper``."""
    vals = dict(zip(keys, sim_helper.get_default_param_vals(list(keys))))
    runtime = getattr(sim_helper, 'python_derivations', None)
    if runtime is not None:
        vals.update((k, None) for k in keys if runtime.key(k) in runtime.outputs)
    if id_param_names is not None and id_param_vals is not None:
        calibrated = values_by_variable(sim_helper, id_param_names, id_param_vals)
        for k in keys:
            vals[k] = calibrated.get(variable_of(sim_helper, k), vals[k])
    return vals


def calibrated_states(sim_helper, id_param_names, id_param_vals, keys):
    """The calibrated entries (names, values) that name only states, none of them among
    ``keys``. Set in the same call as params_to_change, they keep their calibrated start
    whatever constant the protocol sets."""
    if id_param_names is None or id_param_vals is None:
        return [], []
    resolve = getattr(sim_helper, '_resolve_name', None)
    if resolve is None:
        return [], []
    taken = {variable_of(sim_helper, k) for k in keys}
    names, vals = [], []
    for entry, val in zip(id_param_names, id_param_vals):
        for name, v in pair_names_with_values(entry, val, 'calibrated states'):
            found = resolve(name)
            if found[0] == 'state' and found not in taken:
                names.append(name)
                vals.append(v)
    return names, vals


#: null_values' value for a key not to set: the state starts at its initial value.
FROM_INITIAL_VALUE = object()


def derivation_outputs(sim_helper):
    """The names ``sim_helper`` takes for every parameter a python derivation sets."""
    runtime = getattr(sim_helper, 'python_derivations', None)
    return [] if runtime is None else [runtime.helper_names[o] for o in sorted(runtime.outputs)]


def states_set_by_the_run(sim_helper, keys, params_to_change, exp_idx, id_param_names=None):
    """The state keys among ``keys`` (given null) whose initial value the run sets: one uses a
    calibrated parameter, a value params_to_change gives in experiment ``exp_idx``'s first
    sub-experiment, or a python derivation's output (``sim_helper.states_initialised_by``).
    null on such a state is the start the run gives it, as with no null line
    (``FROM_INITIAL_VALUE``); null on any other state is its value as loaded."""
    initialised_by = getattr(sim_helper, 'states_initialised_by', None)
    if initialised_by is None:
        return set()
    calibrated = [name for entry in (id_param_names or [])
                  for name in (entry if isinstance(entry, (list, tuple)) else [entry])]
    given = [k for k, rows in params_to_change.items() if rows[exp_idx][0] is not None]
    derived = derivation_outputs(sim_helper)
    moved = initialised_by([n for n in calibrated + given + derived
                            if not _is_state(variable_of(sim_helper, n))])
    moved -= {variable_of(sim_helper, n) for n in calibrated + derived}
    return {k for k in keys if variable_of(sim_helper, k) in moved}


def _is_state(variable):
    return isinstance(variable, tuple) and variable[0] == 'state'


def refuse_nulls_without_value(sim_helper, keys, params_to_change, exp_idx, id_param_names=None,
                               id_param_vals=None):
    """Raise CAInputError for each of ``keys`` (given null, the model's value) whose value in the
    CellML uses a variable with no value (``sim_helper.unset_inputs_of``) that neither a
    calibrated parameter in ``id_param_names`` nor a python derivation gives one: null would
    run it as 0. A variable used only in the initial values of states calibrated or given a
    value in experiment ``exp_idx`` is not used. Returns the state keys whose initial value uses
    such variables only when they are calibrated or a python derivation sets them: those start
    at their initial value (``FROM_INITIAL_VALUE``), not at the one as loaded."""
    unset_inputs_of = getattr(sim_helper, 'unset_inputs_of', None)
    if unset_inputs_of is None:
        return set()
    calibrated = (values_by_variable(sim_helper, id_param_names, id_param_vals)
                  if id_param_names is not None and id_param_vals is not None else {})
    calibrated.update(dict.fromkeys(
        variable_of(sim_helper, n) for n in derivation_outputs(sim_helper)))
    given = [variable_of(sim_helper, k) for k, rows in params_to_change.items()
             if rows[exp_idx][0] is not None] + list(calibrated)
    set_states = [v[1] for v in given if _is_state(v)]
    runtime = getattr(sim_helper, 'python_derivations', None)
    missing, from_states, from_initial_value = [], [], set()
    for k in keys:
        if variable_of(sim_helper, k) in calibrated or (
                runtime is not None and runtime.key(k) in runtime.outputs):
            continue
        unset = unset_inputs_of(k, set_states)
        if not unset:
            continue
        if variable_of(sim_helper, k)[0] != 'state':
            missing.append(k)
        elif all(variable_of(sim_helper, q) in calibrated for q in unset):
            from_initial_value.add(k)
        else:
            from_states.append(f'{k} (its initial value uses {", ".join(unset)})')
    if missing:
        raise CAInputError(
            f'params_to_change gives null (the model\'s value) to {", ".join(missing)}, but the '
            'CellML model gives it no value (no initial_value and no equation). Give it an '
            'initial_value or an equation in the CellML, or a number or a trace in '
            'params_to_change; it would run as 0.')
    if from_states:
        raise CAInputError(
            f'params_to_change gives null (the model\'s value) to the state '
            f'{", ".join(from_states)}, and the CellML model gives no value (no initial_value '
            'and no equation) to a variable its initial value uses. Give that variable an '
            'initial_value or an equation in the CellML, or calibrate it, or give the state a '
            'number in params_to_change; it would start at 0.')
    return from_initial_value


def null_values_of(sim_helper, params_to_change, exp_idx, id_param_names=None,
                   id_param_vals=None):
    """{key given null: the value null stands for in experiment ``exp_idx``}, ``FROM_INITIAL_VALUE``
    for a state the run starts itself (:func:`refuse_nulls_without_value`,
    :func:`states_set_by_the_run`)."""
    nulls = null_keys(params_to_change)
    if not nulls:
        return {}
    from_initial_value = refuse_nulls_without_value(
        sim_helper, nulls, params_to_change, exp_idx, id_param_names, id_param_vals)
    from_initial_value |= states_set_by_the_run(
        sim_helper, nulls, params_to_change, exp_idx, id_param_names)
    values = model_values(sim_helper, nulls, id_param_names, id_param_vals)
    values.update(dict.fromkeys(from_initial_value, FROM_INITIAL_VALUE))
    return values


def protocol_settings(params_to_change, exp_idx, sub_idx, null_values):
    """(names, values) to set in one sub-experiment, leaving out the states that start
    ``FROM_INITIAL_VALUE``."""
    pairs = [(k, v) for k, v in zip(params_to_change, protocol_values(
        params_to_change, exp_idx, sub_idx, null_values)) if v is not FROM_INITIAL_VALUE]
    return [k for k, _ in pairs], [v for _, v in pairs]


def protocol_values(params_to_change, exp_idx, sub_idx, null_values):
    """Each params_to_change key's value in one sub-experiment, null replaced by
    ``null_values[key]``."""
    vals = []
    for k, rows in params_to_change.items():
        v = rows[exp_idx][sub_idx]
        vals.append(null_values[k] if v is None else v)
    return vals


class ProtocolExecutor:
    """
    Core multi-experiment / multi-subexperiment protocol simulation loop.

    Parameters
    ----------
    sim_helper : SimulationHelper
        Any solver-wrapper instance (myokit, libopencor, python, casadi).
        The caller retains ownership; ProtocolExecutor does not close it.
    apply_offline_pre_time : bool, default False
        Apply the protocol's ``offline_pre_time`` in run_protocol. False for a caller that has
        applied it to ``sim_helper`` itself (calibration, sensitivity analysis). True also
        starts each run_protocol from the model file's values, not those an earlier one set.
    """

    def __init__(self, sim_helper, apply_offline_pre_time=False):
        self.sim_helper = sim_helper
        self._applies_offline_pre_time = apply_offline_pre_time
        self._warmed_up_for = None  # what the warm-up in sim_helper depended on
        self._written_names = {}    # an ordered set of the parameters earlier runs wrote
        # {(exp_idx, sub_idx): the times of the samples the last run_protocol returned for that
        # sub-experiment, from its start}: solvers differ in where they put them (#1136)
        self.segment_times = {}

    def _offline_pre_time(self, protocol_info, id_param_names):
        """Apply ``protocol_info``'s offline_pre_time, as calibration does: one warm-up at the
        model file's values, whose end state every later run starts from, whatever values that
        run has. It runs again when the warm-up time or an input's first value differs, or when
        ``sim_helper`` no longer holds the end state (binding other traces drops it)."""
        warm_up_for = warm_up_inputs(protocol_info)
        # without a warm-up, always clear one: a refused protocol leaves the earlier end state
        new = (warm_up_for is None or self._warmed_up_for != warm_up_for
               or not self.sim_helper.has_offline_default_state())
        if new:
            self._warmed_up_for = None  # until the warm-up has succeeded
        apply_offline_pre_time(self.sim_helper, protocol_info,
                               {'param_names': id_param_names or []}, warm_up=new)
        self._warmed_up_for = warm_up_for

    def undo_earlier_runs(self):
        """Put the constants earlier runs wrote back at the model file's values, and drop the
        states they set. Call it before ``set_protocol_info``, which on Myokit rebuilds the
        simulation from the values it finds; run_protocol calls it too. A name the solver cannot
        set was refused, so nothing was written."""
        if not self._written_names:
            return
        constants = {}
        # an external model has no _resolve_name, and its parameters are never states
        resolve = getattr(self.sim_helper, '_resolve_name', lambda name: ('var', name))
        for name in self._written_names:
            if resolve(name)[0] != 'state':
                try:
                    constants.update(model_values(self.sim_helper, [name]))
                except (KeyError, ValueError):
                    pass
        self.sim_helper.set_param_vals(list(constants), list(constants.values()))
        self.sim_helper.reset_and_clear()
        self._written_names = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _end_experiment(self, reset):
        """Reset the helper after an experiment, or without a reset (do_ad keeps the symbolic
        traces the gradient needs) forget only the states the experiment set, so they reach no
        other experiment and no later evaluation."""
        if reset:
            self.sim_helper.reset_and_clear()
        elif hasattr(self.sim_helper, 'clear_state_overrides'):
            self.sim_helper.clear_state_overrides()

    def run_protocol(self, protocol_info,
                     id_param_names=None, id_param_vals=None,
                     result_variables=None,
                     extra_result_variables=None,
                     exp_indices=None,
                     continue_on_failure=False,
                     reset_after_experiment=True,
                     all_results_as_dict=False):
        """
        Run the multi-experiment / multi-subexperiment protocol loop.

        Parameters
        ----------
        protocol_info : dict
            Must contain:
              - 'sim_times'       list[list[float]]  — sim duration per (exp, sub)
              - 'pre_times'       list[float]        — pre-simulation time per exp
              - 'params_to_change' dict              — {param_name: [[val_exp0_sub0, ...], ...]}
            May contain 'offline_pre_time' (float); see ``apply_offline_pre_time`` above.
            May also contain pre-computed keys added by process_protocol_and_weights:
              - 'num_experiments'  int
              - 'num_sub_per_exp'  list[int]
            Both are derived from sim_times when absent.
        id_param_names : list, optional
            Parameter names set once before each experiment (e.g. ID candidates).
        id_param_vals : list, optional
            Values matching id_param_names.
        result_variables : list, optional
            Variables to retrieve per sub-experiment via get_results().
            ``None`` → collect all variables via get_all_results(flatten=True), or
            get_all_results_dict() when ``all_results_as_dict`` is True.
        extra_result_variables : list, optional
            A second variable set collected in the same pass (e.g. pred_names).
        exp_indices : iterable, optional
            Only run these experiment indices.  Other slots in the output
            will be absent from results_by_sub / extra_by_sub, and None in
            t_by_exp.
        continue_on_failure : bool, default False
            If True, record None for failed sub-experiments and continue
            rather than returning early.  If False (default), return
            immediately on the first simulation failure.
        reset_after_experiment : bool, default True
            If True (default), call sim_helper.reset_and_clear() after the
            final sub-experiment of each experiment.  Pass False for AD
            (automatic differentiation) mode where the solver state must be
            preserved across experiments.
        all_results_as_dict : bool, default False
            With ``result_variables=None``, store each sub-experiment's
            get_all_results_dict() (every variable by name) instead of a flat list.

        Returns
        -------
        success : bool
            False only when a simulation failed AND continue_on_failure is False.
        results_by_sub : dict
            Mapping ``(exp_idx, sub_idx)`` → result of get_results() or
            get_all_results(flatten=True).  None for failed sub-experiments
            when continue_on_failure is True.
        extra_by_sub : dict
            Same structure for extra_result_variables.  Empty dict when
            extra_result_variables is None.
        t_by_exp : list[np.ndarray | None]
            Concatenated, pre_time-shifted time vector per experiment index.
            None for skipped or failed experiments.
        """
        sim_times = protocol_info['sim_times']
        pre_times = protocol_info['pre_times']
        params_to_change = protocol_info.get('params_to_change', {})

        num_experiments = protocol_info.get('num_experiments', len(sim_times))
        num_sub_per_exp = protocol_info.get(
            'num_sub_per_exp',
            [len(sim_times[i]) for i in range(num_experiments)],
        )

        run_set = (
            set(range(num_experiments))
            if exp_indices is None
            else set(exp_indices)
        )

        if self._applies_offline_pre_time:
            self.undo_earlier_runs()
            self._offline_pre_time(protocol_info, id_param_names)
            for names in [*(id_param_names or []), list(params_to_change or {})]:
                self._written_names.update(dict.fromkeys(
                    names if isinstance(names, (list, tuple)) else [names]))

        results_by_sub = {}
        extra_by_sub = {}
        self.segment_times = {}
        t_by_exp = [None] * num_experiments
        nulls = null_keys(params_to_change)
        # A backend that differentiates the run (CasADi) keeps a calibrated key symbolic in a
        # sub-experiment where it is null; elsewhere its params_to_change value is a number.
        note_nulls = getattr(self.sim_helper, 'set_protocol_model_value_keys', None)

        for exp_idx in range(num_experiments):
            if exp_idx not in run_set:
                continue

            null_values = null_values_of(self.sim_helper, params_to_change, exp_idx,
                                         id_param_names, id_param_vals)
            if id_param_names is not None and id_param_vals is not None:
                self.sim_helper.set_param_vals(id_param_names, id_param_vals)
            self.sim_helper.reset_states()

            current_time = 0
            t_vec = None

            for sub_idx in range(num_sub_per_exp[exp_idx]):
                sim_time = sim_times[exp_idx][sub_idx]

                if sub_idx == 0:
                    self.sim_helper.update_times(
                        self.sim_helper.dt, 0.0, sim_time, pre_times[exp_idx]
                    )
                    current_time += pre_times[exp_idx]
                else:
                    self.sim_helper.update_times(
                        self.sim_helper.dt, current_time, sim_time, 0.0
                    )

                if params_to_change:
                    # change_states re-derives every state initial value from the model. That is
                    # right for the first sub-experiment (reset_states() above has just put the
                    # states at their initial values anyway, so a state-init parameter here must
                    # take effect), but for every later sub-experiment it would throw away the
                    # state the previous one evolved into and break continuity -- so the flag is
                    # off there. A params_to_change entry naming a state directly is therefore
                    # only honoured in the first sub-experiment and raises after that.
                    # null is the model's value: the calibrated value when the key is calibrated.
                    names, vals = protocol_settings(params_to_change, exp_idx, sub_idx,
                                                    null_values)
                    if sub_idx == 0:
                        state_names, state_vals = calibrated_states(
                            self.sim_helper, id_param_names, id_param_vals, params_to_change)
                        names += state_names
                        vals += state_vals
                    self.sim_helper.set_param_vals(names, vals, change_states=(sub_idx == 0))
                    if note_nulls is not None:
                        note_nulls({k for k in nulls
                                    if params_to_change[k][exp_idx][sub_idx] is None})

                success = self.sim_helper.run()
                is_last_sub = (sub_idx == num_sub_per_exp[exp_idx] - 1)

                if success:
                    current_time += sim_time

                    if result_variables is None and all_results_as_dict:
                        results_by_sub[(exp_idx, sub_idx)] = (
                            self.sim_helper.get_all_results_dict()
                        )
                    elif result_variables is None:
                        results_by_sub[(exp_idx, sub_idx)] = (
                            self.sim_helper.get_all_results(flatten=True)
                        )
                    else:
                        results_by_sub[(exp_idx, sub_idx)] = (
                            self.sim_helper.get_results(result_variables)
                        )

                    if extra_result_variables is not None:
                        extra_by_sub[(exp_idx, sub_idx)] = (
                            self.sim_helper.get_results(extra_result_variables)
                        )

                    # Accumulate time vector (concatenate sub-experiment segments)
                    t_seg = np.array(self.sim_helper.tSim)
                    self.segment_times[(exp_idx, sub_idx)] = t_seg - t_seg[0]
                    if t_vec is None:
                        t_vec = t_seg
                    else:
                        t_vec = np.concatenate([t_vec, t_seg[1:]])

                    if is_last_sub:
                        self._end_experiment(reset_after_experiment)

                else:
                    if is_last_sub:
                        self._end_experiment(reset_after_experiment)

                    if continue_on_failure:
                        results_by_sub[(exp_idx, sub_idx)] = None
                        if extra_result_variables is not None:
                            extra_by_sub[(exp_idx, sub_idx)] = None
                    else:
                        return False, results_by_sub, extra_by_sub, t_by_exp

            if t_vec is not None:
                t_by_exp[exp_idx] = t_vec - pre_times[exp_idx]

        return True, results_by_sub, extra_by_sub, t_by_exp

    def run_experiment_all_outputs(self, protocol_info, exp_idx,
                                   id_param_names=None, id_param_vals=None):
        """Every variable of one experiment over all its sub-experiments, by name.

        Each sub-experiment's series are joined in order, the point a sub-experiment shares
        with the previous one's end kept once (as ``t_by_exp`` does). A value that is not a
        series of that sub-experiment's length (a constant) is the first sub-experiment's.
        ``environment.time`` is the experiment's time after its warm-up (``t_by_exp``).

        Returns:
            dict of name -> np.ndarray, or None if a simulation failed.
        """
        ok, by_sub, _, t_by_exp = self.run_protocol(
            protocol_info, id_param_names=id_param_names, id_param_vals=id_param_vals,
            exp_indices=[exp_idx], all_results_as_dict=True)
        if not ok:
            return None
        num_sub = protocol_info.get('num_sub_per_exp',
                                    [len(s) for s in protocol_info['sim_times']])[exp_idx]
        merged = {}
        seg_len = {}
        for sub_idx in range(num_sub):
            seg = by_sub[(exp_idx, sub_idx)]
            # the segment's length: the one most of its series share
            lengths = [np.size(v) for v in seg.values() if np.ndim(v) == 1]
            n = max(set(lengths), key=lengths.count) if lengths else 0
            for name, val in seg.items():
                val = np.asarray(val)
                if name not in merged:
                    merged[name] = val
                    seg_len[name] = val.ndim == 1 and val.size == n
                elif seg_len[name] and val.ndim == 1 and val.size == n:
                    merged[name] = np.concatenate([merged[name], val[1:]])
        merged['environment.time'] = np.asarray(t_by_exp[exp_idx])
        return merged
