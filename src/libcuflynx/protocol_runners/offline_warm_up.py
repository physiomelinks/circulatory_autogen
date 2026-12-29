"""A protocol's ``offline_pre_time``: the warm-up run once, before every experiment."""

from libcuflynx.utilities.protocol_shapes import traced_parameter_names

OFFLINE_PRE_TIME_INIT_STATE_ERROR = (
    "varying initial state (quantity) requires doing it from the actual initial state, so "
    "offline_pre_time can't be used. Add its time to each of pre_times instead: every evaluation "
    "then starts from the calibrated value. If offline_pre_time is essential, calibrate a "
    "constant that the model's equations use and that starts no state, e.g. rather than the "
    "initial LV volume, a total volume from which an equation computes one compartment's volume "
    "at every time."
)


def _starts_set_by(name, sim_helper):
    """How calibration parameter ``name`` sets where states start: one line per parameter it
    starts them through (itself, and each output of a python derivation that reads it), e.g.
    ``tank/b starts tank/x: tank/x(0) = tank/x0, tank/x0 = 2.0*tank/b``. Empty when it starts no
    state. A helper with no model to read (``state_start_equations`` gives nothing) knows only a
    name ending in ``_init``."""
    resolve = getattr(sim_helper, '_resolve_name', None)
    equations_of = getattr(sim_helper, 'state_start_equations', None)
    derivations = getattr(sim_helper, 'python_derivations', None)
    try:
        if resolve is not None and resolve(name)[0] == 'state':
            return [f"{name} is a state: it sets that state's start"]
    except Exception:  # a name the helper does not have, which set_param_vals refuses
        pass
    sources = {name: f"{name} starts "}
    if derivations is not None:
        for key in sorted(derivations.downstream([name])):
            output = derivations.helper_names[key]
            sources[output] = f"{name} sets {output} by a python derivation, which starts "
    lines = []
    for source, says in sources.items():
        starts = equations_of(source) if equations_of is not None else {}
        if starts:
            lines.append(says + "; ".join(
                f"{state}: " + ", ".join(f"{left} = {right}" for left, right in equations)
                for state, equations in starts.items()))
    if not lines and str(name).split('/')[-1].endswith('_init'):
        lines.append(f"{name} is taken as a start from its name (it ends in _init); no state it "
                     "starts could be read from this model")
    return lines


def params_that_set_initial_states(param_id_info, sim_helper):
    """``{calibration parameter: lines saying which states it starts and how}`` for each one that
    affects where a state starts.

    These are incompatible with an offline warm-up: it runs once, at the model file's values, and
    every evaluation restarts from its end state, so the start does not follow the parameter. One
    that only starts a state then has no effect at all (3compartment: q_lv_init's response to a
    25% perturbation drops from 8.49% to 0.0000%); one that also enters a rate keeps only that
    part of its effect. ``null`` in params_to_change exempts neither, and each member of a grouped
    or modified parameter is checked.

    Read from the model whatever the names (``state_start_equations``); CVODE_libopencor,
    emulators and external models go by the name only.
    """
    found = {}
    for entry in (param_id_info or {}).get('param_names') or []:
        for name in entry if isinstance(entry, (list, tuple)) else [entry]:
            lines = _starts_set_by(name, sim_helper)
            if lines:
                found[str(name)] = lines
    return found


def warm_up_inputs(protocol_info):
    """What the end state of ``protocol_info``'s warm-up depends on besides the model: its
    ``offline_pre_time`` and the first value of each traced input, which the warm-up holds (a
    trace's first value, a number, or None for the model's value). An input given only numbers
    is not held, so it is left out. None without a warm-up."""
    offline_pre_time = float((protocol_info or {}).get('offline_pre_time') or 0)
    if offline_pre_time <= 0:
        return None
    traces = protocol_info.get('protocol_traces') or {}
    first = {name: protocol_info['params_to_change'][name][0][0]
             for name in traced_parameter_names(protocol_info)}
    return offline_pre_time, {
        name: traces[value]['values'][0] if isinstance(value, str) and value in traces else value
        for name, value in first.items()}


def apply_offline_pre_time(sim_helper, protocol_info, param_id_info, warm_up=True):
    """Apply the protocol's ``offline_pre_time``: refuse calibration parameters that affect
    where a state starts (OFFLINE_PRE_TIME_INIT_STATE_ERROR), then run the warm-up once.

    The one place this happens, so every route applies it the same way: the constructors, the
    setters that change the protocol or the parameters afterwards (``warm_up=False`` when only
    the parameters changed: the guard is rechecked, the warm-up is not rerun), and Sobol SA.
    Call it after ``sim_helper.set_protocol_info``: that binds the traced inputs, which the
    warm-up holds at their first value.

    The warm-up runs ONCE and its end state is the initial condition of every evaluation's
    pre_time + sim_time -- the speed-up offline_pre_time exists for. It is only sound because
    of the guard: for every remaining parameter the frozen state is a constant with respect to
    the parameters being fitted, so its sensitivity is zero and FSA/AD accumulate d/dp correctly
    across the per-evaluation pre_time (issue #269). pre_time still runs per evaluation and must
    be long enough for the trial parameters to re-settle from the warm start (issue #328).
    """
    offline_pre_time = (protocol_info or {}).get('offline_pre_time')
    if offline_pre_time is None or float(offline_pre_time) <= 0:
        # a protocol without one, set after a protocol with one: back to the initial values
        clear = getattr(sim_helper, 'clear_offline_default_state', None)
        if warm_up and clear is not None:
            clear()
        return
    offenders = params_that_set_initial_states(param_id_info, sim_helper)
    if offenders:
        raise ValueError(
            OFFLINE_PRE_TIME_INIT_STATE_ERROR + " Offending calibration parameter(s):\n"
            + "\n".join(f"  - {line}" for lines in offenders.values() for line in lines))
    if warm_up:
        sim_helper.run_offline_pre_and_set_default_state(float(offline_pre_time))
