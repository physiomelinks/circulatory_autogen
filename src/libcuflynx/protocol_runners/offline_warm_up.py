"""A protocol's ``offline_pre_time``: the warm-up run once, before every experiment."""

from libcuflynx.utilities.protocol_shapes import traced_parameter_names

OFFLINE_PRE_TIME_INIT_STATE_ERROR = (
    "varying initial state (quantity) requires doing it from the actual initial state, so "
    "offline_pre_time can't be used. Reformulate to calibrate wrt a constant parameter rather "
    "than a initial state if offline_pre_time is essential. e.g. rather than setting initial LV "
    "volume, set the total volume and calculate the intial LV volume from that."
)


def params_that_set_initial_states(param_id_info, sim_helper):
    """Calibration parameters that set a state's initial value.

    These are incompatible with an offline warm-up: the offline pass freezes one state and
    every evaluation restarts from it, so a parameter whose only role is to initialise a state
    never enters the simulation at all. Its gradient is then exactly zero and it is silently
    unrecoverable -- measured on 3compartment, q_lv_init's response to a 25% perturbation
    drops from 8.49% to 0.0000% once an offline warm-up is used.

    Detected two ways: a name that resolves to a state directly, and the ``<state>_init``
    naming convention that ties a constant to a state's initial value (the convention the
    python/CasADi/AADC backends already key on).
    """
    offenders = []
    param_names = (param_id_info or {}).get('param_names') or []
    resolve = getattr(sim_helper, '_resolve_name', None)
    for name_or_list in param_names:
        names = name_or_list if isinstance(name_or_list, (list, tuple)) else [name_or_list]
        for name in names:
            var_part = str(name).split('/')[-1]
            if var_part.endswith('_init'):
                offenders.append(str(name))
                continue
            if resolve is not None:
                try:
                    if resolve(name)[0] == 'state':
                        offenders.append(str(name))
                except Exception:
                    pass
    return offenders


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
    Call it after ``sim_helper.set_protocol_info``: that binds the traced inputs the warm-up
    holds at their first value, and the rebuild it does would discard the warm-up's state.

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
            OFFLINE_PRE_TIME_INIT_STATE_ERROR
            + f" Offending calibration parameter(s): {', '.join(offenders)}.")
    if warm_up:
        sim_helper.run_offline_pre_and_set_default_state(float(offline_pre_time))
