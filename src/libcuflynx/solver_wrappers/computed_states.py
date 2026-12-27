"""States whose initial value libCellML computes from constants.

A CellML model can initialise a state from another variable (``V = V_init`` with
``V_init = f(constants)``). libCellML then sets that state inside ``compute_computed_constants``
rather than in ``initialise_variables``. The generated function writes such states into its optional
``states`` argument (absent for models that have none).
"""
import ast
import inspect
import math
import textwrap
import weakref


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


def python_model_graph(model):
    """The dependency graph (:func:`states_moved`) of a generated Python model, read from the
    source of its ``initialise_variables`` and ``compute_computed_constants``: each statement
    ``state.X = expr`` (or ``states[i] = expr``) starts a state from the variables ``expr``
    reads, each ``var.X = expr`` in ``compute_computed_constants`` computes a variable. The
    generated functions are straight-line assignments. Cached per model."""
    graph = _PYTHON_GRAPHS.get(model)
    if graph is None:
        graph = _PYTHON_GRAPHS[model] = _read_python_graph(model)
    return graph


_PYTHON_GRAPHS = weakref.WeakKeyDictionary()


def _read_python_graph(model):
    attr_index = {'var': getattr(model, 'VARIABLE_ATTR_TO_INDEX', {}),
                  'state': getattr(model, 'STATE_ATTR_TO_INDEX', {})}

    def ref(node):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id in attr_index and node.attr in attr_index[node.value.id]):
            return node.value.id, attr_index[node.value.id][node.attr]
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in ('variables', 'states')):
            index = node.slice.value if isinstance(node.slice, ast.Index) else node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, int):
                return 'var' if node.value.id == 'variables' else 'state', index.value
        return None

    starts, computed = {}, {}
    for fn_name in ('initialise_variables', 'compute_computed_constants'):
        fn = getattr(model, fn_name, None)
        if fn is None:
            continue
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = ref(node.targets[0])
            if target is None:
                continue
            reads = {r[1] for r in map(ref, ast.walk(node.value)) if r is not None and r[0] == 'var'}
            if target[0] == 'state':
                starts[target[1]] = reads
            elif fn_name == 'compute_computed_constants':
                computed[target[1]] = reads
    return starts, computed


def analyser_graph(analysed_model, key):
    """The dependency graph (:func:`states_moved`) of a libCellML AnalyserModel, with each
    analyser variable named ``key(analyser_variable)``: a state starts from the variable its
    initial value names, a computed constant reads the variables of its equation, and every
    unknown of a system of nonlinear equations reads every variable of the system."""
    import libcellml as lc
    eq_type = lc.AnalyserEquation.Type

    def key_of(variable):
        av = analysed_model.analyserVariable(variable)
        return None if av is None else key(av)

    def reads(ast_node, out):
        if ast_node is None:
            return out
        if ast_node.type() == lc.AnalyserEquationAst.Type.CI:
            k = key_of(ast_node.variable())
            if k is not None:
                out.add(k)
        reads(ast_node.leftChild(), out)
        reads(ast_node.rightChild(), out)
        return out

    starts = {}
    for av in _items(analysed_model, 'state'):
        variable = av.initialisingVariable()
        initial = variable.initialValue() if variable is not None else ''
        source = variable.parent().variable(initial) if initial else None
        k = key_of(source) if source is not None else None
        starts[key(av)] = set() if k is None else {k}
    computed = {}
    for eq in _items(analysed_model, 'analyserEquation'):
        if eq.type() == eq_type.COMPUTED_CONSTANT:
            system = [eq]
        elif eq.type() == eq_type.NLA:
            system = [eq] + _items(eq, 'nlaSibling')
        else:
            continue
        system_reads = set()
        for member in system:
            reads(member.ast(), system_reads)
        for unknown in _items(eq, 'computedConstant') + _items(eq, 'algebraicVariable'):
            computed[key(unknown)] = system_reads - {key(unknown)}
    return starts, computed


def _items(obj, kind):
    """A libCellML object's list of ``kind`` (``state`` gives ``obj.state(i)`` for each ``i``
    below ``obj.stateCount()``): the SWIG lists it returns are not iterable."""
    return [getattr(obj, kind)(i) for i in range(getattr(obj, kind + 'Count')())]


def states_moved(graph, given, cut=()):
    """The states whose start changes when the variables ``given`` change.

    ``graph`` is ``(starts, computed)``: ``starts`` maps each state to the variables its initial
    value reads, ``computed`` each computed variable to the variables it is computed from. A
    variable moves when it is given, or when it is computed, not in ``cut`` (a computed
    constant held at a value of its own), and reads a variable that moves. "Moves" is read
    from the equations, not from values: ``x0 = a*b`` moves with ``a`` even while ``b`` is 0.
    """
    starts, computed = graph
    readers = {}
    for var, var_reads in computed.items():
        for r in var_reads:
            readers.setdefault(r, []).append(var)
    moving, pending = set(given), list(given)
    while pending:
        for reader in readers.get(pending.pop(), ()):
            if reader not in moving and reader not in cut:
                moving.add(reader)
                pending.append(reader)
    return {s for s, s_reads in starts.items() if s_reads & moving}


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
