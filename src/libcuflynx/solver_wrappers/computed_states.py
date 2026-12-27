"""States whose initial value libCellML computes from constants.

A CellML model can initialise a state from another variable (``V = V_init`` with
``V_init = f(constants)``). libCellML then sets that state inside ``compute_computed_constants``
rather than in ``initialise_variables``. The generated function writes such states into its optional
``states`` argument (absent for models that have none).
"""
import inspect
import math


def computed_initial_states(model, variables):
    """``{state index: value}`` of the states ``model.compute_computed_constants`` sets from ``variables``.

    ``variables`` is read and, as always, has its computed constants written. The states array
    starts as NaN (``create_states_array``), so the entries that change are exactly the ones set.
    """
    if "states" not in inspect.signature(model.compute_computed_constants).parameters:
        model.compute_computed_constants(variables)
        return {}
    states = model.create_states_array()
    model.compute_computed_constants(variables, states)
    return {i: v for i, v in enumerate(states) if not (isinstance(v, float) and math.isnan(v))}


class _VarRef(float):
    """A constant's value that remembers which variable it was read from."""
    __slots__ = ("var_idx",)

    def __new__(cls, value, var_idx):
        obj = float.__new__(cls, value)
        obj.var_idx = var_idx
        return obj


class _TaggingVariables(list):
    """A variables array whose reads return ``_VarRef``s, so an assignment ``state = var``
    in ``initialise_variables`` can be traced back to the variable."""

    def __getitem__(self, idx):
        val = list.__getitem__(self, idx)
        if isinstance(idx, int) and isinstance(val, float):
            return _VarRef(val, idx)
        return val


def initial_value_links(model):
    """``{state index: variable index}`` for every state whose initial value IS a variable.

    Read from the model, not from names: ``initialise_variables`` is run on an array whose
    reads are tagged, and a state assigned the tagged value of a variable (``state.x =
    var.x_start``) is linked to it. A state initialised by any arithmetic on variables, or by a
    literal, is not a plain link and is not reported (those are ``computed_initial_states``).
    This holds whatever the variables are called. One variable may initialise several states.
    """
    states = model.create_states_array()
    rates = model.create_states_array()
    variables = _TaggingVariables(model.create_variables_array())
    model.initialise_variables(states, rates, variables)
    return {s_idx: val.var_idx for s_idx, val in enumerate(states) if isinstance(val, _VarRef)}


def differs(a, b):
    """Whether two values differ, NaN equal to NaN."""
    return not (a == b or (a != a and b != b))


def perturbed(values, indices):
    """A copy of ``values`` with each of ``indices`` moved to a value it does not have."""
    out = [float(v) for v in values]
    for i in indices:
        out[i] = out[i] * 1.5 + 1.0
    return out


def states_moved_by(model, variables, var_idxs):
    """The state indices whose start ``set_param_vals`` changes when the constants ``var_idxs``
    change: the states initialised to one of them, and those ``compute_computed_constants``
    computes from them (``x0 = a*b``, an initial value that is a computed constant).

    Found by running the model's own initialisation on a copy of ``variables`` and on a copy
    with ``var_idxs`` moved, so it follows exactly what the backend computes.
    """
    var_idxs = set(var_idxs)
    if not var_idxs:
        return set()
    base, moved = perturbed(variables, ()), perturbed(variables, var_idxs)
    base_states = computed_initial_states(model, base)
    moved_states = computed_initial_states(model, moved)
    changed = {i for i, (a, b) in enumerate(zip(base, moved)) if differs(a, b)}
    return ({s for s, v in initial_value_links(model).items() if v in changed}
            | {s for s in base_states.keys() | moved_states.keys()
               if differs(base_states.get(s), moved_states.get(s))})


def recompute_computed_constants(model, variables):
    """Re-evaluate the model's computed constants into ``variables`` in place.

    For a tape recording: with the calibrated constants already replaced by tape inputs, this
    puts ``R_v = 0.01 / C`` (and the like) on the tape as a function of them, so a parameter
    that acts only through a computed constant gets its derivative instead of reading a
    recorded number. States libCellML computes from constants are written to a scratch array.
    """
    fn = getattr(model, "compute_computed_constants", None)
    if fn is None:
        return variables
    if "states" in inspect.signature(fn).parameters:
        fn(variables, model.create_states_array())
    else:
        fn(variables)
    return variables
