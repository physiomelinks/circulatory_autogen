"""A protocol's ``offline_pre_time``: the warm-up run once, before every experiment."""

from libcuflynx.utilities.protocol_shapes import traced_parameter_names

OFFLINE_PRE_TIME_INIT_STATE_ERROR = (
    "varying initial state (quantity) requires doing it from the actual initial state, so "
    "offline_pre_time can't be used. If offline_pre_time is essential, calibrate a constant that "
    "the model's equations also use, e.g. rather than the initial LV volume, a total volume from "
    "which an equation computes one compartment's volume at every time."
)


def params_that_set_initial_states(param_id_info, sim_helper, protocol_info=None):
    """Calibration parameters that set a state's initial value.

    These are incompatible with an offline warm-up: the offline pass freezes one state and
    every evaluation restarts from it, so a parameter whose only role is to initialise a state
    never enters the simulation at all. Its gradient is then exactly zero and it is silently
    unrecoverable -- measured on 3compartment, q_lv_init's response to a 25% perturbation
    drops from 8.49% to 0.0000% once an offline warm-up is used.

    Detected by a name that resolves to a state, a name ending in ``_init``, or the helper's
    ``starts_states_only``, which reads from the model that a constant, whatever its name, starts
    a state and enters nothing else. A constant that also enters a rate is accepted: it still
    acts through the rate. So is one that ``params_to_change`` lists as null in an experiment's
    first sub-experiment: that experiment starts the state at the calibrated value, not at the
    warm-up's end. CVODE_libopencor, emulators and external models go by the name only.
    """
    param_names = (param_id_info or {}).get('param_names') or []
    resolve = getattr(sim_helper, '_resolve_name', None)
    starts_only = getattr(sim_helper, 'starts_states_only', None)
    null_starts = [key for key, rows in ((protocol_info or {}).get('params_to_change') or {}).items()
                   if any(row[0] is None for row in rows)]

    def restarts_its_state(name):
        return (bool(null_starts) and None not in (resolve, starts_only) and starts_only(name)
                and resolve(name) in [resolve(key) for key in null_starts])

    def sets_a_state(name):
        if str(name).split('/')[-1].endswith('_init'):
            return not restarts_its_state(name)
        try:
            return resolve is not None and resolve(name)[0] == 'state'
        except Exception:
            return False

    offenders = []
    for name_or_list in param_names:
        names = name_or_list if isinstance(name_or_list, (list, tuple)) else [name_or_list]
        found = [name for name in names if sets_a_state(name)]
        # a grouped value still acts through any member that enters a rate
        if (not found and None not in (resolve, starts_only)
                and all(starts_only(name) for name in names)
                and not any(restarts_its_state(name) for name in names)):
            found = names
        offenders.extend(str(name) for name in found)
    return offenders


def describe_offenders(offenders, sim_helper):
    """One line per offending parameter: the states it starts and the equation of each start,
    e.g. ``tank/b starts tank/x: tank/x(0) = tank/x0, tank/x0 = 2.0*tank/b``."""
    resolve = getattr(sim_helper, '_resolve_name', None)
    equations_of = getattr(sim_helper, 'state_start_equations', None)
    lines = []
    for name in offenders:
        try:
            is_state = resolve is not None and resolve(name)[0] == 'state'
        except Exception:
            is_state = False
        starts = equations_of(name) if equations_of is not None and not is_state else {}
        if is_state:
            lines.append(f"{name} is a state: it sets that state's start")
        elif starts:
            lines.append(f"{name} starts " + "; ".join(
                f"{state}: " + ", ".join(f"{left} = {right}" for left, right in equations)
                for state, equations in starts.items()))
        else:
            lines.append(f"{name} is taken as a start from its name (it ends in _init); this "
                         "model type cannot show which state it starts")
    return "\n".join(f"  - {line}" for line in lines)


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
    """Apply the protocol's ``offline_pre_time``: refuse calibration parameters that set a
    state's initial value (OFFLINE_PRE_TIME_INIT_STATE_ERROR), then run the warm-up once.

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
    offenders = params_that_set_initial_states(param_id_info, sim_helper, protocol_info)
    if offenders:
        raise ValueError(
            OFFLINE_PRE_TIME_INIT_STATE_ERROR
            + " Offending calibration parameter(s):\n" + describe_offenders(offenders, sim_helper))
    if warm_up:
        sim_helper.run_offline_pre_and_set_default_state(float(offline_pre_time))
