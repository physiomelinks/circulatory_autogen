"""States whose initial value libCellML computes from constants.

A CellML model can initialise a state from another variable (``V = V_init`` with
``V_init = f(constants)``). libCellML then sets that state inside ``compute_computed_constants``
rather than in ``initialise_variables``. The generated function writes such states into its optional
``states`` argument (absent for models that have none).
"""
import inspect
import math
import re


class _Reads:
    """Which variables each value written by a generated function is computed from. Python
    evaluates the right-hand side of an assignment first, so the variables read since the last
    write are the ones the next write uses."""

    def __init__(self):
        self.pending = set()
        self.sources = {}  # variable index -> every variable it is computed from

    def take(self):
        used = set(self.pending)
        for idx in self.pending:
            used |= self.sources.get(idx, set())
        self.pending.clear()
        return used


class _TracedVariables(list):
    def __init__(self, values, reads):
        super().__init__(values)
        self._reads = reads

    def __getitem__(self, idx):
        self._reads.pending.add(idx)
        return list.__getitem__(self, idx)

    def __setitem__(self, idx, val):
        self._reads.sources[idx] = self._reads.take()
        list.__setitem__(self, idx, val)


class _TracedStates(list):
    def __init__(self, values, reads):
        super().__init__(values)
        self._reads = reads
        self.sources = {}

    def __setitem__(self, idx, val):
        self.sources[idx] = self._reads.take()
        list.__setitem__(self, idx, val)


def computed_initial_states(model, variables, changed=None):
    """``{state index: value}`` of the states ``model.compute_computed_constants`` sets from ``variables``.

    ``variables`` is read and, as always, has its computed constants written. The states array
    starts as NaN (``create_states_array``), so the entries that change are exactly the ones set.
    With ``changed`` (variable indices), only the states computed from one of those.
    """
    if "states" not in inspect.signature(model.compute_computed_constants).parameters:
        model.compute_computed_constants(variables)
        return {}
    states = model.create_states_array()
    if changed is not None:
        reads = _Reads()
        traced, states = _TracedVariables(variables, reads), _TracedStates(states, reads)
        model.compute_computed_constants(traced, states)
        for idx in reads.sources:
            variables[idx] = list.__getitem__(traced, idx)
        changed = set(changed)
        return {i: list.__getitem__(states, i) for i, used in states.sources.items()
                if used & changed}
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


def starts_states_only(model, var_idx):
    """Whether constant ``var_idx`` starts a state, directly or through computed constants, and
    enters nothing else: no rate and no algebraic variable."""
    reads = _Reads()
    variables = _TracedVariables(model.create_variables_array(), reads)
    states = _TracedStates(model.create_states_array(), reads)
    model.initialise_variables(states, model.create_states_array(), variables)
    reads.pending.clear()
    if "states" in inspect.signature(model.compute_computed_constants).parameters:
        model.compute_computed_constants(variables, states)
    else:
        model.compute_computed_constants(variables)
    if not any(var_idx in used for used in states.sources.values()):
        return False
    # From the source, not a run: a branch of a conditional may read it later. Generated code
    # reads variables[3] or, through its VarView, var.<name>.
    source = inspect.getsource(model.compute_rates) + inspect.getsource(model.compute_variables)
    read = {int(i) for i in re.findall(r"\bvariables\[(\d+)\]", source)}
    names = getattr(model, "VARIABLE_ATTR_TO_INDEX", {})
    read |= {names[name] for name in re.findall(r"\bvar\.(\w+)", source)}
    return not any(idx == var_idx or var_idx in reads.sources.get(idx, ()) for idx in read)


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
