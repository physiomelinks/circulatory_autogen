'''
The ``cellml`` method of a derivation: a CellML 2.0 derivation model evaluated once with
libCellML.

The model is parsed, its imports resolved and flattened, validated and analysed; any issue is an
error, so a unit inconsistency in an equation (which the analyser reports) refuses the model.
Only an algebraic model whose outputs are computed constants is accepted: an implicit equation
needs the ``python`` method. libCellML's Python code is generated, the input constants are set
(converted from their source's units to the model variable's), the computed constants are
computed once, and the outputs are read and converted to the output parameters' units.

Every constant of the model is an input, except the derivation's ``fixed_constants``: named
constants (such as the gas constant ``R``) that keep the initial value the CellML file gives them.
'''

import math
import os

import libcellml as lc

from libcuflynx.utilities.libcellml_helper_funcs import (generate_implementation_code,
                                                         get_analysed_model)


class DerivationModelError(ValueError):
    '''A derivation model that cannot be evaluated: it does not parse, validate or analyse, its
    units do not match its inputs or outputs, or it does not name a symbol.'''


def _issues(logger):
    return [logger.issue(i).description() for i in range(logger.issueCount())]


def _refuse(path, step, issues):
    raise DerivationModelError(f'{path}: {step} found {len(issues)} issue(s):\n'
                               + '\n'.join(f'  - {d}' for d in issues))


def load_derivation_model(path):
    '''The flattened, validated and analysed CellML model at ``path``:
    ``(model, analysed_model)``. DerivationModelError on any parser, importer, validator or
    analyser issue, or for a model that is not algebraic.'''
    with open(path, encoding='utf-8') as f:
        text = f.read()
    parser = lc.Parser(False)
    model = parser.parseModel(text)
    if parser.errorCount():
        _refuse(path, 'parsing', _issues(parser))
    if model.hasUnresolvedImports():
        importer = lc.Importer(False)
        importer.resolveImports(model, os.path.dirname(os.path.abspath(path)))
        if importer.errorCount() or model.hasUnresolvedImports():
            _refuse(path, 'resolving imports', _issues(importer) or ['unresolved imports'])
        model = importer.flattenModel(model)
    validator = lc.Validator()
    validator.validateModel(model)
    if validator.issueCount():
        _refuse(path, 'validation', _issues(validator))
    analyser = lc.Analyser()
    analyser.analyseModel(model)
    # warnings too: the analyser reports units that do not match in an equation as a warning
    if analyser.issueCount():
        _refuse(path, 'analysis', _issues(analyser))
    analysed = get_analysed_model(analyser)
    if analysed.type() != lc.AnalyserModel.Type.ALGEBRAIC:
        raise DerivationModelError(
            f'{path}: a derivation model is algebraic, its outputs computed from constants; '
            f'libCellML analyses this one as {lc.AnalyserModel.typeAsString(analysed.type())}. '
            f'An implicit equation needs the python method.')
    return model, analysed


def _units(model, name):
    '''libCellML Units for ``name``: the model's, or a standard unit.'''
    units = model.units(name)
    if units is None:
        units = lc.Units(f'derivation_{name}')
        units.addUnit(name)
    return units


def units_factor(model, to_units, from_units):
    '''The factor converting a value in ``from_units`` to ``to_units`` (units the model defines,
    or standard units). DerivationModelError when they are not of one dimension.'''
    if to_units == from_units:
        return 1.0
    a, b = _units(model, to_units), _units(model, from_units)
    if not lc.Units.compatible(a, b):
        raise DerivationModelError(
            f"'{from_units}' and '{to_units}' are not units of one dimension (or the "
            f"derivation model does not define one of them).")
    return lc.Units.scalingFactor(a, b)


def _index(info, symbol):
    found = [i for i, entry in enumerate(info) if entry['name'] == symbol]
    if len(found) > 1:
        components = sorted(info[i]['component'] for i in found)
        raise DerivationModelError(f"'{symbol}' is a variable of several components "
                                   f"({', '.join(components)}); name each symbol once.")
    return found[0] if found else None


def _generated(path):
    '''The model at ``path`` and its generated Python, initialised: ``(model, namespace,
    constants, computed, algebraic)``.'''
    model, analysed = load_derivation_model(path)
    profile = lc.GeneratorProfile(lc.GeneratorProfile.Profile.PYTHON)
    code = generate_implementation_code(lc.Generator(), analysed, profile)
    namespace = {}
    exec(compile(code, f'{path} (generated)', 'exec'), namespace)
    constants = namespace['create_constants_array']()
    computed = namespace['create_computed_constants_array']()
    algebraic = namespace['create_algebraic_variables_array']()
    namespace['initialise_arrays'](constants, computed, algebraic)
    return model, namespace, constants, computed, algebraic


def _equivalents(variable):
    '''``variable`` and every variable connected to it, directly or not.'''
    found, todo = [], [variable]
    while todo:
        v = todo.pop()
        if not any(v is f or (v.name() == f.name() and v.parent().name() == f.parent().name())
                   for f in found):
            found.append(v)
            todo.extend(v.equivalentVariable(i) for i in range(v.equivalentVariableCount()))
    return found


def model_values(path, wanted):
    '''``{name: (value, units)}`` of each parameter of ``wanted`` (``{name: [(component,
    variable), ...]}``, the places it may be in) that the flat CellML model at ``path`` (an ODE
    model too) holds as a constant or a computed constant, at the model's values: the first place
    the model has, in that variable's units. A name the model has nowhere, or holds as a state or
    an algebraic variable, is left out. Myokit evaluates the model, which needs no use of time.'''
    import warnings
    import myokit.formats
    with open(path, encoding='utf-8') as f:
        model = lc.Parser(False).parseModel(f.read())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        evaluated = myokit.formats.importer('cellml').model(path)
    values = {}
    for name, places in wanted.items():
        found = [model.component(c, True).variable(v) for c, v in places
                 if model.component(c, True) is not None
                 and model.component(c, True).variable(v) is not None]
        # myokit keeps one variable of each connected set
        held = [(v, evaluated.get(f'{v.parent().name()}.{v.name()}'))
                for v in (_equivalents(found[0]) if found else [])
                if evaluated.has_component(v.parent().name())
                and evaluated.get(v.parent().name()).has_variable(v.name())]
        if held and held[0][1].is_constant():
            values[name] = (float(held[0][1].eval()), held[0][0].units().name())
    return values


def _fixed(path, namespace, constants, fixed_constants, inputs):
    '''``{name: (value, units)}`` of ``fixed_constants``, each a constant of the model and not
    an input; its value is the CellML file's initial value.'''
    constant_info = namespace['CONSTANT_INFO']
    fixed = {}
    for name in fixed_constants:
        if name in inputs:
            raise DerivationModelError(f"{path}: '{name}' is both an input and a fixed constant; "
                                       f"name it in one.")
        i = _index(constant_info, name)
        if i is None:
            where = ('a computed constant' if _index(namespace['COMPUTED_CONSTANT_INFO'], name)
                     is not None else 'not a variable')
            raise DerivationModelError(f"{path}: fixed constant '{name}' is {where} of the "
                                       f"model; a fixed constant is a constant (with an initial "
                                       f"value).")
        fixed[name] = (float(constants[i]), constant_info[i]['units'])
    return fixed


def fixed_constant_values(path, fixed_constants, inputs=()):
    '''``{name: (value, units)}``: the initial value and units the derivation model at ``path``
    gives each of ``fixed_constants``. DerivationModelError for a name that is not a constant of
    the model, or that is also one of ``inputs``.'''
    _, namespace, constants, _, _ = _generated(path)
    return _fixed(path, namespace, constants, fixed_constants, inputs)


def evaluate_cellml(path, inputs, output_units, fixed_constants=()):
    '''Evaluate the derivation model at ``path``.

    ``inputs``: ``{symbol: (value, units)}``, each a constant of the model; the value is
    converted to the variable's units. ``output_units``: ``{symbol: units}`` of the outputs,
    each a computed constant of the model; ``None`` takes the variable's units, and is replaced
    in ``output_units`` by their name.
    ``fixed_constants``: names of the other constants, which keep their initial value from the
    CellML file (:func:`fixed_constant_values`); every constant is an input or one of these.
    Returns ``{symbol: value}`` in ``output_units``.
    '''
    model, namespace, constants, computed, algebraic = _generated(path)
    constant_info = namespace['CONSTANT_INFO']
    computed_info = namespace['COMPUTED_CONSTANT_INFO']
    _fixed(path, namespace, constants, fixed_constants, inputs)

    for symbol, (value, units) in inputs.items():
        i = _index(constant_info, symbol)
        if i is None:
            where = ('a computed constant' if _index(computed_info, symbol) is not None
                     else 'not a variable')
            raise DerivationModelError(f"{path}: input '{symbol}' is {where} of the model; an "
                                       f"input is a constant (with an initial value).")
        to_units = constant_info[i]['units']
        try:
            factor = units_factor(model, to_units, units)
        except DerivationModelError as e:
            raise DerivationModelError(f"{path}: input '{symbol}' is in '{units}' and the "
                                       f"model's '{symbol}' in '{to_units}': {e}") from None
        constants[i] = float(value) * factor

    # a constant's initial value is a placeholder unless the derivation names it fixed
    missing = [entry['name'] for entry in constant_info
               if entry['name'] not in inputs and entry['name'] not in fixed_constants]
    if missing:
        raise DerivationModelError(
            f"{path}: input(s) {', '.join(repr(m) for m in missing)} of the model are not given; "
            f"name each constant of the model in the derivation's inputs, or, for a constant "
            f"whose initial value in the CellML file is its value (such as a physical "
            f"constant), in its fixed_constants.")

    try:
        namespace['compute_computed_constants'](constants, computed, algebraic)
    except ArithmeticError as e:
        given = ', '.join(f'{s} = {v} {u}' for s, (v, u) in inputs.items())
        raise DerivationModelError(f'{path}: evaluating the model failed ({e}) with {given}.') \
            from None

    results = {}
    for symbol, units in output_units.items():
        i = _index(computed_info, symbol)
        if i is None:
            where = ('a constant' if _index(constant_info, symbol) is not None
                     else 'not a variable')
            raise DerivationModelError(f"{path}: output '{symbol}' is {where} of the model; an "
                                       f"output is computed from the inputs.")
        from_units = computed_info[i]['units']
        try:
            factor = 1.0 if units is None else units_factor(model, units, from_units)
        except DerivationModelError as e:
            raise DerivationModelError(f"{path}: output '{symbol}' is in '{from_units}' and its "
                                       f"parameter in '{units}': {e}") from None
        results[symbol] = float(computed[i]) * factor
        if units is None:
            output_units[symbol] = from_units
        if not math.isfinite(results[symbol]):
            raise DerivationModelError(f"{path}: output '{symbol}' is {results[symbol]}.")
    return results
