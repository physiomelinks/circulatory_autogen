import ast
import os
import pathlib
import re
import warnings

import pytest

from libcuflynx.parsers.PrimitiveParsers import (
    UserInputsError,
    YamlFileParser,
    refuse_removed_user_inputs,
    step_from_dt_solver,
    validate_solver_info,
    PARAM_ID_METHODS,
    valid_param_id_methods,
    param_id_method_options,
    get_solver_info_default,
    SOLVER_SCHEMA,
    SOLVER_INFO_FIELDS,
    SOLVER_INFO_ALIASES,
    solver_info_fields,
    gradient_sources,
    ANALYSIS_OPTIONS,
    analysis_options,
    uq_options,
    _SOLVER_INTEGRATOR_KEYS,
)

# The descriptor shape shared by optimiser_options, solver_info fields, and analysis options.
_DESCRIPTOR_TYPES = {'int', 'float', 'bool', 'str', 'dict', 'enum', 'list'}


def _assert_descriptors_well_formed(context, options, valid_types=_DESCRIPTOR_TYPES):
    """Every option/field descriptor must carry the fields a settings UI relies on."""
    assert isinstance(options, list) and options, f'{context}: must be a non-empty list'
    seen = set()
    for opt in options:
        key = opt.get('name')
        assert key and key not in seen, f'{context}: missing/duplicate name {key!r}'
        seen.add(key)
        assert opt.get('type') in valid_types, f'{context}.{key}: bad type {opt.get("type")!r}'
        assert isinstance(opt.get('required'), bool), f'{context}.{key}: required must be bool'
        assert 'default' in opt, f'{context}.{key}: needs a default (None if none)'
        assert opt.get('description'), f'{context}.{key}: needs a description'
        if opt['type'] == 'enum':
            assert opt.get('default') in opt.get('choices', []), \
                f'{context}.{key}: enum default not in choices'
    return seen


def test_param_id_methods_schema_matches_dispatch():
    """PARAM_ID_METHODS is the discoverable list of calibration methods surfaced to downstream
    tools (e.g. the CUFLynx settings UI), so it must stay in sync with the param_id_method
    dispatch in ParamID.run(). If a method is added/removed there, update this set."""
    assert set(PARAM_ID_METHODS.keys()) == {
        'genetic_algorithm', 'CMA-ES', 'bayesian', 'sp_minimize', 'multi_start_sp_minimize'
    }
    for name, meta in PARAM_ID_METHODS.items():
        assert meta.get('label') and meta.get('description')
        assert isinstance(meta.get('gradient_based'), bool)
    # aliases are surfaced by valid_param_id_methods (the dispatch accepts CMAES / cmaes for CMA-ES)
    assert set(valid_param_id_methods()) >= set(PARAM_ID_METHODS.keys()) | {'CMAES', 'cmaes'}


def test_param_id_method_options_are_well_formed():
    """Every method exposes its optimiser_options settings so a tool can auto-populate a settings
    form. Each option descriptor must carry the fields the UI relies on, with consistent types."""
    for name, meta in PARAM_ID_METHODS.items():
        _assert_descriptors_well_formed(name, meta.get('options'))
    # aliases resolve to the same options as their canonical method
    assert param_id_method_options('CMAES') == param_id_method_options('CMA-ES')
    assert param_id_method_options('not_a_method') == []


def test_param_id_method_options_match_optimiser_reads():
    """The advertised options must be the ones the optimiser classes actually read from
    optimiser_options -- otherwise a tool would offer settings that do nothing (or omit real
    ones). Guards against PARAM_ID_METHODS drifting from optimisers.py."""
    # Every method also reads OUTPUT_OPTIONS, through ParamID.save_all_outputs_per_experiment.
    output = {'save_all_outputs', 'all_outputs_variables'}

    def names(method):
        return {opt['name'] for opt in param_id_method_options(method)} - output

    for method in PARAM_ID_METHODS:
        assert output <= {opt['name'] for opt in param_id_method_options(method)}, method

    # Keys each optimiser reads from optimiser_options (see param_id/optimisers.py).
    # `seed` joined the two population methods with #344: unseeded, the number of evaluations a
    # search needs is a fresh draw per run, so even two runs of the same configuration at the
    # same rank count are not comparable. Both read it through Optimiser._seed_rng.
    assert names('genetic_algorithm') == {'num_calls_to_function', 'cost_convergence',
                                          'max_patience', 'num_elite', 'num_survivors',
                                          'num_mutations_per_survivor', 'num_cross_breed',
                                          'objective_function', 'use_relative_cost_tolerance',
                                          'relative_cost_tolerance', 'seed'}
    assert names('CMA-ES') == {'num_calls_to_function', 'cost_convergence',
                               'max_patience', 'seed'}
    assert names('bayesian') == {'num_calls_to_function'}
    assert names('sp_minimize') == {'cost_convergence'}
    assert names('multi_start_sp_minimize') == {
        'num_starts', 'start_sampling', 'include_init_point', 'seed', 'fd_step',
        'no_new_starts_on_convergence', 'convergence_cluster_tol_frac', 'cost_convergence'}
    # multi-start is a superset of sp_minimize's gradient-descent settings
    assert names('sp_minimize') <= names('multi_start_sp_minimize')


def test_the_ga_stopping_rules_are_listed_together():
    """Option order is form order in a front-end that renders this schema, so it is part of the
    contract rather than incidental. The relative-tolerance pair is the same decision as
    cost_convergence and max_patience -- when to stop -- and belongs with them, not parked past
    the population sizes where a reader takes it for something unrelated."""
    order = [opt['name'] for opt in param_id_method_options('genetic_algorithm')]
    stopping = ['cost_convergence', 'max_patience',
                'use_relative_cost_tolerance', 'relative_cost_tolerance']
    first = order.index(stopping[0])
    assert order[first:first + len(stopping)] == stopping
    # and the switch comes before the value it gates, which reads backwards otherwise
    assert order.index('use_relative_cost_tolerance') < order.index('relative_cost_tolerance')


@pytest.mark.parametrize('solver', sorted(SOLVER_INFO_FIELDS))
def test_every_solver_lists_its_step_limits_before_its_tolerances(solver):
    """Field order is form order, so a user switching solvers finds the settings where they
    were: step limits first, then the tolerances, in every solver."""
    steps = {'MaximumStep', 'MaximumNumberOfSteps', 'max_step', 'max_step_size', 'max_num_steps'}
    tolerances = {'rtol', 'atol', 'reltol', 'abstol'}
    order = [f['name'] for f in SOLVER_INFO_FIELDS[solver]]
    step_at = [i for i, n in enumerate(order) if n in steps]
    tol_at = [i for i, n in enumerate(order) if n in tolerances]
    if step_at and tol_at:
        assert max(step_at) < min(tol_at), order


@pytest.mark.parametrize('solver', sorted(SOLVER_INFO_FIELDS))
def test_no_solver_lists_one_setting_twice(solver):
    """A settings form shows each field, so two names for one setting is two inputs with one
    meaning (casadi_integrator listed reltol and its alias rtol). Aliases are accepted, not
    listed."""
    names = {f['name'] for f in SOLVER_INFO_FIELDS[solver]}
    for pair in ({'rtol', 'reltol'}, {'atol', 'abstol'}):
        assert not pair <= names, (solver, pair)
    for alias, field in SOLVER_INFO_ALIASES.get(solver, {}).items():
        assert alias not in names and field in names, (solver, alias, field)


def test_casadi_still_accepts_the_rtol_atol_aliases():
    validate_solver_info('casadi_integrator', {'method': 'cvodes', 'rtol': 1e-6, 'atol': 1e-9})
    validate_solver_info('casadi_integrator', {'method': 'cvodes', 'reltol': 1e-6, 'abstol': 1e-9})


def test_solver_info_fields_schema_well_formed():
    """SOLVER_INFO_FIELDS lets a tool auto-populate the solver settings form; every solver that
    can be selected must have a well-formed field list, and it must be exposed on SOLVER_SCHEMA."""
    for solver, fields in SOLVER_INFO_FIELDS.items():
        _assert_descriptors_well_formed(solver, fields)
    # every solver offered by SOLVER_SCHEMA has a solver_info field list
    all_solvers = {s for solvers in SOLVER_SCHEMA['solvers_by_model_type'].values() for s in solvers}
    assert all_solvers <= set(SOLVER_INFO_FIELDS), \
        f'solvers without solver_info fields: {all_solvers - set(SOLVER_INFO_FIELDS)}'
    assert SOLVER_SCHEMA['solver_info_fields_by_solver'] is SOLVER_INFO_FIELDS
    assert solver_info_fields('CVODE_myokit') and solver_info_fields('not_a_solver') == []


def test_solver_integrator_keys_derived_from_schema():
    """_SOLVER_INTEGRATOR_KEYS (used by validate_solver_info) is derived from SOLVER_INFO_FIELDS,
    so the accepted keys and the advertised settings cannot drift. Locks the exact key sets that
    validation enforces today -- if a field is added to the schema, update these sets too."""
    for solver, fields in SOLVER_INFO_FIELDS.items():
        assert _SOLVER_INTEGRATOR_KEYS[solver] == (
            {f['name'] for f in fields} | set(SOLVER_INFO_ALIASES.get(solver, {})))
    cvode = {'MaximumStep', 'MaximumNumberOfSteps', 'rtol', 'atol'}
    assert _SOLVER_INTEGRATOR_KEYS['CVODE_libopencor'] == cvode
    # CVODE_myokit is deliberately not in that family: myokit.Simulation exposes only
    # set_max_step_size / set_min_step_size / set_tolerance, so myokit_helper never reads
    # MaximumNumberOfSteps and advertising it would render a dead control downstream.
    assert _SOLVER_INTEGRATOR_KEYS['CVODE_myokit'] == {'MaximumStep', 'rtol', 'atol'}
    assert _SOLVER_INTEGRATOR_KEYS['solve_ivp'] == {
        'rtol', 'atol', 'max_step', 'vectorized', 'dense_output', 'jac'}
    assert _SOLVER_INTEGRATOR_KEYS['casadi_integrator'] == {
        'reltol', 'abstol', 'rtol', 'atol', 'max_num_steps', 'max_step_size', 'max_step',
        'options', 'jit', 'compiler', 'jit_options'}
    # 'max_step' comes with the stiff BDF methods (bdf_newton / semi_implicit_signed).
    # 'gradient_strategy' selects tape vs kernel vs vbdf for semi_implicit_signed (issue #346).
    # The vbdf_* keys are read only by the vbdf strategy (aadc-ode >= 0.15); added with it.
    assert _SOLVER_INTEGRATOR_KEYS['aadc_semi_implicit'] == {
        'tol', 'threads', 'max_step', 'gradient_strategy', 'jac_lag',
        'vbdf_controller', 'vbdf_switch_stops', 'vbdf_rtol', 'vbdf_scale_floor',
        'vbdf_gradient'}


def test_schema_settings_are_actually_read_by_the_code():
    """Every setting the schemas advertise must be read somewhere in src/.

    The schemas are CUFLynx's contract -- it builds its settings forms by reading them -- so a
    setting no code consumes becomes a control the user can change with no effect and no way to
    tell. The sibling tests above cannot catch that: _SOLVER_INTEGRATOR_KEYS is *derived from*
    SOLVER_INFO_FIELDS, so they compare the schema against a copy of itself. A phantom
    'gradient_method' on aadc_semi_implicit passed them for precisely that reason (AD vs FD is
    chosen by the do_ad flag, and the AD backend follows from model_type -- nothing ever read
    it). Check the schema against the source instead.

    The search is deliberately repo-wide rather than per-solver-file, because a setting is not
    always consumed by its own helper. PrimitiveParsers.py is excluded because that is where the
    schema declares the names in the first place.

    This is the weak, repo-wide half of the check; the per-solver half is
    test_each_solver_setting_is_read_by_that_solvers_consumer below (issue #330).
    """
    src_dir = pathlib.Path(__file__).resolve().parent.parent / 'src'
    corpus = '\n'.join(
        path.read_text(errors='ignore')
        for path in src_dir.rglob('*.py')
        if path.name != 'PrimitiveParsers.py'
    )

    def never_read(names):
        return [n for n in names if f'"{n}"' not in corpus and f"'{n}'" not in corpus]

    unread_solver = {
        solver: never_read([f['name'] for f in fields])
        for solver, fields in SOLVER_INFO_FIELDS.items()
    }
    unread_solver = {k: v for k, v in unread_solver.items() if v}
    assert not unread_solver, (
        f'solver_info settings advertised to CUFLynx but read nowhere in src/: {unread_solver}. '
        'Either wire the setting up or remove it from SOLVER_INFO_FIELDS.')

    unread_method = {
        method: never_read([o['name'] for o in spec.get('options', [])])
        for method, spec in PARAM_ID_METHODS.items()
    }
    unread_method = {k: v for k, v in unread_method.items() if v}
    assert not unread_method, (
        f'optimiser options advertised to CUFLynx but read nowhere in src/: {unread_method}. '
        'Either wire the option up or remove it from PARAM_ID_METHODS.')


# ---------------------------------------------------------------------------
# Per-solver, consumption-aware schema check (issue #330)
# ---------------------------------------------------------------------------
# A setting must be read by *its own* solver's backend, not merely appear somewhere in src/:
# protocol_runner.py relays every key into get_simulation_helper's solver_info whether or not the
# backend does anything with it, so a repo-wide substring search counts a pass-through as a read.
#
# The solver -> backend-module mapping below is DERIVED from the factory's own dispatch
# (`_DISPATCH`, the function get_simulation_helper calls to build the backend)
# rather than hand-written. A hand-maintained map is the very failure mode this check exists to
# prevent: it drifts silently, and a solver whose entry went stale gets checked against the wrong
# file -- or, if its entry is simply missing, is not checked at all.

_SRC_DIR = pathlib.Path(__file__).resolve().parent.parent / 'src'
_RELAY_FILES = ('libcuflynx/protocol_runners/protocol_runner.py',
                'libcuflynx/parsers/PrimitiveParsers.py')

# Genuine cross-module consumers, listed explicitly because they are not reachable from the
# factory's dispatch. Keep this list short and justified -- every entry is a hole in the
# derivation.
_EXTRA_CONSUMERS = {
    # AADC's settings are split: the integrator knobs are read by the helper the factory returns,
    # but the gradient knobs (jac_lag, gradient_strategy) are read by the tape/kernel gradient
    # paths, which the forward-solve helper never touches.
    'aadc_semi_implicit': ['libcuflynx/param_id/aadc_backend.py'],
}

# The cpp solvers have two consumers, both outside the solver-keyed dispatch (the factory picks
# CppSimulationHelper by model_type): the cpp branch of script_generate_with_new_architecture, which
# hands solver_info to the C++ generator (generators/cpp) to bake into the emitted code, and
# cpp_helper, which applies the step keys through the C interface when CA runs the model. The
# fields are checked against these files exactly as a helper module would be.
_GENERATED_CODE_CONSUMERS = {
    solver: ['libcuflynx/scripts/script_generate_with_new_architecture.py',
             'libcuflynx/generators/cpp/generator.py',
             'libcuflynx/solver_wrappers/cpp_helper.py']
    for solver in SOLVER_SCHEMA['solvers_by_model_type']['cpp']
}


def _import_aliases(tree):
    """{local alias: src-relative module path} for `from x.y import Z as Alias` imports."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for name in node.names:
                if name.asname:
                    aliases[name.asname] = node.module.replace('.', '/') + '.py'
    return aliases


def _local_string_lists(func):
    """{var: [strings]} for `name = ['a', 'b']` assignments inside `func`.

    The dispatch tests membership against these (`solver in casadi_solvers`), so resolving them
    is what lets the derivation see solvers that are not compared to a literal.
    """
    out = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            values = [e.value for e in node.value.elts
                      if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if values and len(values) == len(node.value.elts):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        out[target.id] = values
    return out


_DISPATCH = '_simulation_helper'


def _derive_solver_consumers():
    """Read solver -> backend module out of the factory's if/elif dispatch (`_DISPATCH`)."""
    factory_path = _SRC_DIR / 'libcuflynx' / 'solver_wrappers' / '__init__.py'
    tree = ast.parse(factory_path.read_text())
    aliases = _import_aliases(tree)
    func = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == _DISPATCH)
    string_lists = _local_string_lists(func)

    def solvers_matched_by(test):
        """The solver names a branch condition selects (`== 'x'` or `in some_list`)."""
        names = []
        for node in ast.walk(test):
            if not isinstance(node, ast.Compare):
                continue
            if not (isinstance(node.left, ast.Name) and node.left.id == 'solver'):
                continue
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, ast.Eq) and isinstance(comparator, ast.Constant):
                    names.append(comparator.value)
                elif isinstance(op, ast.In):
                    if isinstance(comparator, ast.Name):
                        names.extend(string_lists.get(comparator.id, []))
                    elif isinstance(comparator, (ast.List, ast.Tuple)):
                        names.extend(e.value for e in comparator.elts
                                     if isinstance(e, ast.Constant))
        return names

    def modules_returned_by(body):
        """The helper modules a branch constructs and returns."""
        modules = []
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Call) \
                        and isinstance(node.value.func, ast.Name) \
                        and node.value.func.id in aliases:
                    modules.append(aliases[node.value.func.id])
        return modules

    consumers = {}

    def walk_chain(statements):
        for stmt in statements:
            if isinstance(stmt, ast.If):
                modules = modules_returned_by(stmt.body)
                for solver in solvers_matched_by(stmt.test):
                    for module in modules:
                        consumers.setdefault(solver, [])
                        if module not in consumers[solver]:
                            consumers[solver].append(module)
                walk_chain(stmt.orelse)  # the elif chain

    walk_chain(func.body)
    return consumers


def _setting_names_read(source):
    """String constants used as a *setting name* in `source`, via the AST rather than a substring
    search.

    A substring search over the file text counts a name that only appears in a docstring, a
    comment or an error message -- myokit_helper's own docstring lists 'Key supported solver_info
    keys', which would vouch for a key nothing reads. Only these positions count:

      solver_info['x'] / opts['x'] = ...     subscript
      solver_info.get('x') / .pop('x')       lookup
      'x' in solver_info                     membership
      key == 'x'                             the translating forwarders (rtol -> RelativeTolerance)
      [... 'x' ...] / {'x': default}         key allow-lists and default blocks

    Comments and docstrings are not any of these, so they stop counting as evidence.
    """
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            names.add(node.slice.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ('get', 'pop') and node.args \
                and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            names.add(node.args[0].value)
        elif isinstance(node, ast.Compare):
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(node.left, ast.Constant) \
                        and isinstance(node.left.value, str):
                    names.add(node.left.value)
                elif isinstance(op, ast.Eq):
                    for side in (node.left, comparator):
                        if isinstance(side, ast.Constant) and isinstance(side.value, str):
                            names.add(side.value)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    names.add(key.value)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for element in node.elts:
                if isinstance(element, ast.Constant) and isinstance(element.value, str):
                    names.add(element.value)
    return names


def _consumers_by_solver():
    """The full solver -> consumer-module map: derived, plus the two documented additions."""
    consumers = {solver: list(modules)
                 for solver, modules in _derive_solver_consumers().items()}
    for solver, extra in _EXTRA_CONSUMERS.items():
        consumers.setdefault(solver, []).extend(extra)
    for solver, modules in _GENERATED_CODE_CONSUMERS.items():
        consumers.setdefault(solver, []).extend(modules)
    return consumers


@pytest.mark.unit
def test_solver_consumer_map_is_derived_from_the_factory_dispatch():
    """Guard on the derivation itself.

    If the factory's dispatch (`_DISPATCH`) is restructured so the AST walk stops recognising its dispatch, the
    map silently empties and every per-solver check below passes vacuously. Pin that the
    derivation still finds each solver the factory really dispatches, and that it resolves to the
    backend that solver actually uses.
    """
    derived = _derive_solver_consumers()
    assert derived, ('the dispatch in ' + _DISPATCH + ' could not be read; '
                     'test_each_solver_setting_is_read_by_that_solvers_consumer would pass '
                     'vacuously')
    # Spot-check the two shapes the dispatch uses: `solver == 'x'` and `solver in some_list`.
    assert derived['CVODE_myokit'] == ['libcuflynx/solver_wrappers/myokit_helper.py']
    assert derived['CVODE_libopencor'] == ['libcuflynx/solver_wrappers/libopencor_helper.py']
    assert derived['casadi_integrator'] == ['libcuflynx/solver_wrappers/casadi_python_solver_helper.py']
    # solve_ivp is dispatched via a list rather than an equality.
    assert derived['solve_ivp'] == ['libcuflynx/solver_wrappers/python_solver_helper.py']
    for solver, modules in derived.items():
        assert solver in SOLVER_INFO_FIELDS, (
            _DISPATCH + ' dispatches solver ' + solver + ' but SOLVER_INFO_FIELDS does '
            'not declare its settings, so a front-end cannot build its form')
        for module in modules:
            assert (_SRC_DIR / module).exists(), module


@pytest.mark.unit
def test_every_advertised_solver_has_a_consumer_to_check_against():
    """No solver may sit outside the check.

    Before #330 the cpp solvers were exempt, which is how they came to advertise MaximumStep,
    rtol and atol that the generated C++ never reads. An unmapped solver is not a small gap: it
    is a solver whose entire settings form is unverified.
    """
    unmapped = sorted(set(SOLVER_INFO_FIELDS) - set(_consumers_by_solver()))
    assert not unmapped, (
        'solvers advertising settings with no consumer to check them against: ' + str(unmapped)
        + '. Add the backend to the factory\'s dispatch, ' + _DISPATCH + ' (preferred, since the map is derived from '
        'it), or record the consumer in _EXTRA_CONSUMERS / _GENERATED_CODE_CONSUMERS with a '
        'comment saying why the derivation cannot see it.')


@pytest.mark.unit
def test_each_solver_setting_is_read_by_that_solvers_consumer():
    """Per-solver, consumption-aware version of the repo-wide check above (issue #330).

    A solver_info setting is CUFLynx's contract: it renders a control for it. If the backend that
    owns the solver never reads the key, the user gets a control that silently does nothing --
    and the repo-wide check cannot see that, because it only asks whether the *name* appears
    anywhere in src/, and every key appears in the relay in protocol_runner.py. That is how
    CVODE_myokit came to advertise MaximumNumberOfSteps (myokit.Simulation exposes only
    set_max_step_size / set_min_step_size / set_tolerance) and how the cpp solvers came to
    advertise MaximumStep/rtol/atol (the emitted C++ hardcodes its tolerances and steps at
    dt_solver).

    CVODE_libopencor maps each key to a SolverCvode property through a table, so its evidence is
    that table and its default block rather than four separate lookups. That is still a read of
    the name in code, which is what _setting_names_read requires.
    """
    phantom = {}
    for solver, consumers in _consumers_by_solver().items():
        read = set()
        for rel in consumers:
            path = _SRC_DIR / rel
            assert path.exists(), 'consumer file missing for ' + solver + ': ' + rel
            read |= _setting_names_read(path.read_text(errors='ignore'))
        missing = [f['name'] for f in SOLVER_INFO_FIELDS[solver] if f['name'] not in read]
        if missing:
            phantom[solver] = missing

    assert not phantom, (
        'solver_info settings advertised to CUFLynx that their own backend never reads: '
        + str(phantom) + '. CUFLynx renders a control for each, so an unread one is a knob the '
        'user can turn with no effect and no way to tell. Either wire it up in the consumer, or '
        'drop it from SOLVER_INFO_FIELDS.')


@pytest.mark.unit
def test_the_relay_does_not_count_as_reading_a_setting():
    """Guard on the guard: if a relay ever became a mapped consumer, the per-solver check above
    would silently degrade back into the repo-wide one it replaced.

    protocol_runner.py setdefault()s every key into the solver_info it forwards, so it mentions
    all of them while consuming none.
    """
    for relay in _RELAY_FILES:
        for solver, consumers in _consumers_by_solver().items():
            assert relay not in consumers, (
                relay + ' relays solver_info wholesale and must never be treated as a consumer '
                '(mapped for ' + solver + ')')


@pytest.mark.unit
def test_a_setting_named_only_in_prose_does_not_count_as_read():
    """The second gap #330 records: the old check was a substring search over the file text, so a
    key mentioned in a docstring, a comment or an error message vouched for itself."""
    prose_only = '''
"""MaximumNumberOfSteps is supported by this backend."""
# MaximumStep is also mentioned here
def run(solver_info):
    raise ValueError("set rtol to fix this")
'''
    assert _setting_names_read(prose_only) == set()

    genuinely_read = '''
def run(solver_info):
    a = solver_info["MaximumStep"]
    b = solver_info.get("rtol")
    if "atol" in solver_info:
        pass
    return a, b
'''
    assert {'MaximumStep', 'rtol', 'atol'} <= _setting_names_read(genuinely_read)


def test_analysis_options_schema_well_formed():
    """The non-calibration analysis modes (sensitivity, UQ, identifiability) expose their option
    blocks the same way, so a tool can auto-populate their settings forms too."""
    assert set(ANALYSIS_OPTIONS) == {'sensitivity_analysis', 'uq', 'identifiability_analysis',
                                     'emulation', 'param_reduction'}
    for mode, meta in ANALYSIS_OPTIONS.items():
        assert meta.get('label') and meta.get('enable_flag') and meta.get('options_key')
        _assert_descriptors_well_formed(mode, meta.get('options'))
    # option names the analysis code actually reads (sensitivityAnalysis.py / paramID.py / IA)
    def names(mode):
        return {o['name'] for o in analysis_options(mode)}
    # gradient_method and fd_rel_step are read by run_local_sensitivity for method
    # 'local' (#338): which arm differentiates, and the finite-difference step.
    # include_prediction_items adds the prediction items with an operation as extra outputs;
    # read by sobol_SA (and, through it, the local method).
    assert names('sensitivity_analysis') == {
        'method', 'sample_type', 'num_samples', 'gradient_method', 'fd_rel_step',
        'include_prediction_items', 'jacobian_points', 'jacobian_location', 'jacobian_scheme',
        'jacobian_step', 'jacobian_check_steps'}
    # 'uq', not 'mcmc': MCMC is one UQ method, and 'method' is the seam the others are added at.
    assert names('uq') == {'method', 'library', 'num_steps', 'num_walkers', 'burn_in',
                           'num_tune', 'pymc_method', 'chain_save_every', 'num_samples',
                           'posterior_predictive', 'posterior_predictive_samples'}
    assert ANALYSIS_OPTIONS['uq']['options_key'] == 'UQ_options'
    # num_points / range_factor / optimiser_options are the profile_likelihood settings.
    assert names('identifiability_analysis') == {'method', 'gradient_source', 'sub_method',
                                                 'num_points', 'range_factor',
                                                 'optimiser_options'}
    # num_stages and the three per-stage lists describe a design drawn in several
    # stages, so that a later one can place its points using the features the earlier
    # ones returned. num_stages 1 is the single-stage design and the other three are
    # then unused.
    # model_serialiser is an escape hatch rather than a knob: joblib cannot pickle
    # every fitted emulator, and the failure lands after the training simulations
    # have been paid for (#468).
    # tuning_metric chooses what the fit is *selected on* -- R2, autoemulate's own
    # default, or the cost the emulator exists to drive. classifier_n_iter tunes the
    # classifier halves of a two_phase_/multi_phase_ emulator, which previously had no
    # search at all while the regression halves each got n_iter draws.
    assert names('emulation') == {
        'emulator_dir', 'model_serialiser', 'models', 'num_train_samples', 'reuse_samples',
        'sample_type', 'num_stages', 'frac_per_stage', 'method_per_stage', 'weight_per_stage',
        'log_scale_params', 'random_seed', 'test_fraction', 'n_splits', 'n_iter',
        'classifier_n_iter', 'tuning_metric', 'min_r2', 'out_of_bounds', 'fd_rel_step',
        'include_prediction_items'}
    # read by ParamReduction.from_options, which takes its names and defaults from here
    # (tests/test_parameter_reduction.py checks each is read by a method); the two paths say
    # which Sobol run to read and where the reduced params_for_id goes.
    assert names('param_reduction') == {
        'method', 'n_params', 'index_type', 'criterion', 'threshold', 'min_mode_std',
        'variance_fraction', 'min_index', 'redundancy_check', 'redundancy_statistic',
        'redundancy_converged_only', 'redundancy_convergence_tol', 'parameters', 'reason',
        'sensitivity_dir',
        'output_dir'}
    assert ANALYSIS_OPTIONS['param_reduction']['options_key'] == 'param_reduction_options'
    assert analysis_options('not_a_mode') == []
    # the enabling flags match the documented user_inputs feature flags
    assert {m['enable_flag'] for m in ANALYSIS_OPTIONS.values()} == {
        'do_sensitivity', 'do_uq', 'do_ia', 'do_emulation', 'do_param_reduction'}
    # Emulation alone carries a second flag, because it has a train step and a use step:
    # do_emulation fits the surrogate, use_emulator makes the analyses evaluate it (#333).
    assert ANALYSIS_OPTIONS['emulation']['use_flag'] == 'use_emulator'
    assert {m.get('use_flag') for m in ANALYSIS_OPTIONS.values()} == {None, 'use_emulator'}
    # An emulator is one kind of surrogate: a front end shows it as 'Emulator' under the
    # heading 'Surrogate'. No other mode has a group, and the keys keep the emulator's name.
    emulation = ANALYSIS_OPTIONS['emulation']
    assert (emulation['label'], emulation['group'], emulation['group_label']) == (
        'Emulator', 'surrogate', 'Surrogate')
    assert emulation['options_key'] == 'emulator_settings'
    assert {m.get('group') for m in ANALYSIS_OPTIONS.values()} == {None, 'surrogate'}


def _option(mode, name):
    return next(o for o in analysis_options(mode) if o['name'] == name)


def test_reuse_samples_is_a_tickbox_that_says_what_it_does_not_do():
    """The setting that refits saved samples instead of re-running the simulations.

    A bool descriptor is what makes CUFLynx render a tickbox, so the type is load-bearing
    rather than cosmetic. The description has to carry the other half of the story too: it
    reuses a *previous* design, so num_train_samples/sample_type/log_scale_params stop
    applying, and there has to be a previous training run to reuse. A user who reads only the
    label would otherwise expect a fresh design of num_train_samples points.
    """
    opt = _option('emulation', 'reuse_samples')
    assert opt['type'] == 'bool', 'a bool is what a settings form renders as a tickbox'
    assert opt['default'] is False, 'reuse must be opted into; a run defaults to simulating'
    assert opt['required'] is False
    description = opt['description']
    assert 'num_train_samples' in description and 'sample_type' in description, \
        'the description must say which design settings stop applying'
    assert 'reuse_samples false' in description or 'reuse_samples: false' in description, \
        'the description must name the way out: a first run without it'

    # ... and the trainer actually reads it, so the tickbox is not decoration.
    trainer_src = (pathlib.Path(__file__).resolve().parents[1] / 'src' / 'libcuflynx' / 'emulators'
                   / 'emulator_trainer.py').read_text(encoding='utf-8')
    assert "'reuse_samples'" in trainer_src


def _without_docstrings(source):
    """``source`` with every docstring blanked, so a scan reads code and not prose about it.

    Documentation naturally quotes the very expression it is documenting -- writing out
    ``UQ_options['cost_type']`` to explain how that key is treated does not make the module
    read it. Left in, such a sentence is indistinguishable from a real access and reports a
    setting as read that nothing reads.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = getattr(node, 'body', None)
        if not body:
            continue
        doc = body[0]
        if not (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)
                and isinstance(doc.value.value, str)):
            continue
        for i in range(doc.lineno - 1, doc.end_lineno):
            lines[i] = '\n'
    return ''.join(lines)


def test_every_uq_option_the_code_reads_is_advertised():
    """A UQ setting CA reads but does not declare cannot be reached from a front-end at all.

    CUFLynx builds its UQ form from ANALYSIS_OPTIONS['uq'] and hardcodes nothing, so an option
    missing here is an option nobody can set: it stays at whatever default the ``.get()`` call
    carries, silently. That is how the pyMC backend shipped selectable but unconfigurable --
    ``library: pymc`` was advertised while ``num_tune`` and ``pymc_method``, the only two
    settings that backend adds, were not.

    Scanning the source rather than restating a list is the point. The name set above is
    hand-maintained, so it agrees with whatever it was last edited to say; this reads what the
    code actually asks ``UQ_options`` for, and so fails when a read is added without a
    descriptor, which is the direction the mistake goes in.
    """
    src_dir = pathlib.Path(__file__).resolve().parent.parent / 'src'
    # UQ_options['x'], UQ_options.get('x'), self.UQ_options.get("x", default)
    pattern = re.compile(r"""UQ_options(?:\.get\(|\[)\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]""")
    read = set()
    for path in src_dir.rglob('*.py'):
        read.update(pattern.findall(_without_docstrings(path.read_text(encoding='utf-8'))))

    advertised = {o['name'] for o in analysis_options('uq')}
    assert read, 'found no UQ_options reads at all -- the pattern has stopped matching'
    assert read <= advertised, (
        f'UQ_options read by the code but not declared in ANALYSIS_OPTIONS["uq"]: '
        f'{sorted(read - advertised)}')


def test_every_ia_option_the_code_reads_is_advertised():
    """As for UQ_options: an ia_options key read but not declared cannot be set from CUFLynx."""
    src_dir = pathlib.Path(__file__).resolve().parent.parent / 'src'
    pattern = re.compile(r"""ia_options(?:\.get\(|\[)\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]""")
    read = set()
    for path in src_dir.rglob('*.py'):
        read.update(pattern.findall(_without_docstrings(path.read_text(encoding='utf-8'))))

    advertised = {o['name'] for o in analysis_options('identifiability_analysis')}
    assert {'num_points', 'range_factor', 'optimiser_options'} <= read, \
        'the profile likelihood settings are no longer read where this scan looks'
    assert read <= advertised, (
        f'ia_options read by the code but not declared in '
        f'ANALYSIS_OPTIONS["identifiability_analysis"]: {sorted(read - advertised)}')


def test_uq_options_are_filtered_by_sampler_library():
    """A settings form should offer what the chosen sampler actually reads, and nothing else.

    ``num_tune`` and ``pymc_method`` are pyMC's alone. Offering them under emcee is not a
    cosmetic wart: the user sets a tuning count that nothing reads and an algorithm that will
    not run, and has no way to tell those from the settings that do apply.
    """
    everything = {o['name'] for o in analysis_options('uq')}
    pymc_only = {'num_tune', 'pymc_method'}

    assert {o['name'] for o in uq_options('pymc')} == everything
    assert {o['name'] for o in uq_options('emcee')} == everything - pymc_only
    # No library named at all is "show me the schema", not "show me nothing".
    assert {o['name'] for o in uq_options()} == everything


def test_an_unknown_sampler_library_still_gets_the_shared_options():
    """A front-end newer than the CA it is pointed at (or older) must degrade to the settings
    that are certainly right, rather than to an empty form with no way to configure a run."""
    assert {o['name'] for o in uq_options('zeus')} == \
        {o['name'] for o in analysis_options('uq')} - {'num_tune', 'pymc_method'}


def test_library_specific_uq_options_are_read_only_in_that_librarys_arm():
    """The annotation has to match the dispatch, or the form hides a setting that matters.

    Restating "num_tune and pymc_method are pyMC's" in the test would only agree with itself.
    This reads ``_build_sampler``, which is where the choice is actually made, and requires that
    an option marked for one library is read inside that library's branch and not before it --
    so moving a read out of the pyMC arm without dropping the annotation fails here.
    """
    import inspect

    from libcuflynx.param_id.paramID import MCMC

    source = inspect.getsource(MCMC._build_sampler)
    before_pymc, marker, pymc_arm = source.partition("if library == 'pymc'")
    assert marker, "_build_sampler no longer dispatches on library == 'pymc'"

    annotated = [o for o in analysis_options('uq') if o.get('libraries')]
    assert annotated, 'no UQ option is annotated with the libraries that read it'
    for opt in annotated:
        assert opt['libraries'] == ['pymc'], (
            f"{opt['name']}: this test only knows how to check the pyMC arm; extend it "
            'alongside a new library-specific option')
        assert opt['name'] in pymc_arm, (
            f"{opt['name']} is advertised as pyMC-only but _build_sampler's pyMC arm never "
            'reads it')
        assert opt['name'] not in before_pymc, (
            f"{opt['name']} is advertised as pyMC-only but is read before the pyMC arm, so "
            'another backend reads it too and the form must offer it there')


def _method_markers(mode):
    """{option name: its `methods` marker} for the marked options of a mode."""
    return {o['name']: o['methods'] for o in analysis_options(mode) if 'methods' in o}


def test_methods_markers_name_methods_of_their_mode():
    """A `methods` marker says which values of the mode's `method` option read the option, so
    a form shows it for those only. A marker naming no real method would hide the option for
    good."""
    marked_modes = set()
    for mode in ANALYSIS_OPTIONS:
        by_name = {o['name']: o for o in analysis_options(mode)}
        markers = _method_markers(mode)
        if not markers:
            continue
        marked_modes.add(mode)
        choices = by_name['method']['choices']
        assert 'methods' not in by_name['method'], f'{mode}: method itself cannot be marked'
        for name, methods in markers.items():
            assert isinstance(methods, list) and methods, f'{mode}.{name}: an empty marker'
            assert set(methods) <= set(choices), (
                f'{mode}.{name}: methods {methods} are not all in {choices}')
            assert len(set(methods)) == len(methods), f'{mode}.{name}: a method named twice'
    assert marked_modes == {'sensitivity_analysis', 'uq', 'param_reduction',
                            'identifiability_analysis'}


def test_analysis_options_are_filtered_by_method():
    """analysis_options(mode, method) is what a form for that method shows."""
    def names(mode, method=None):
        return {o['name'] for o in analysis_options(mode, method)}

    local = names('sensitivity_analysis', 'local')
    assert {'method', 'gradient_method', 'fd_rel_step', 'include_prediction_items'} <= local
    assert not local & {'sample_type', 'num_samples', 'jacobian_points'}
    sobol = names('sensitivity_analysis', 'sobol')
    assert {'method', 'sample_type', 'num_samples', 'jacobian_points',
            'include_prediction_items'} <= sobol
    assert not sobol & {'gradient_method', 'fd_rel_step'}
    assert local | sobol == names('sensitivity_analysis')

    profile = names('identifiability_analysis', 'profile_likelihood')
    assert {'num_points', 'range_factor', 'optimiser_options'} <= profile
    assert not profile & {'gradient_source', 'sub_method'}
    # a method the schema does not know gets the options every method reads
    assert names('sensitivity_analysis', 'unknown') == local & sobol


def test_sa_methods_markers_match_what_each_method_reads():
    """The markers against the code: an option marked for "local" is read in
    run_local_sensitivity and one marked for "sobol" is not; the "sobol" options are the
    sampling settings and the local Jacobian's (sobolSA.JACOBIAN_DEFAULTS)."""
    import inspect

    from libcuflynx.sensitivity_analysis import sobolSA
    from libcuflynx.sensitivity_analysis.sensitivityAnalysis import SensitivityAnalysis

    markers = _method_markers('sensitivity_analysis')
    local_source = _without_docstrings(inspect.getsource(SensitivityAnalysis))
    sobol_source = _without_docstrings(inspect.getsource(sobolSA))
    local = {name for name, methods in markers.items() if methods == ['local']}
    sobol = {name for name, methods in markers.items() if methods == ['sobol']}
    assert local | sobol == set(markers)
    assert local == {'gradient_method', 'fd_rel_step'}
    for name in local:
        assert f"'{name}'" in local_source, f'{name} is not read by the local method'
        assert f"'{name}'" not in sobol_source, f'{name} is also read by the Sobol engine'
    assert sobol == {'sample_type', 'num_samples'} | set(sobolSA.JACOBIAN_DEFAULTS)
    for name in sobol:
        assert f"'{name}'" in sobol_source, f'{name} is not read by the Sobol engine'
        assert f"'{name}'" not in local_source, f'{name} is also read by the local method'


def test_ia_methods_markers_match_what_each_method_reads():
    """Profile likelihood reads its options in profile_likelihood_options; the Laplace
    approximation reads its own in run_laplace_approximation."""
    import inspect

    from libcuflynx.identifiabilty_analysis import ProfileLikelihood as profile_module
    from libcuflynx.identifiabilty_analysis.identifiabilityAnalysis import \
        IdentifiabilityAnalysis

    markers = _method_markers('identifiability_analysis')
    profile_source = _without_docstrings(inspect.getsource(profile_module))
    laplace_source = _without_docstrings(
        inspect.getsource(IdentifiabilityAnalysis.run_laplace_approximation))
    pattern = re.compile(r"""ia_options(?:\.get\(|\[)\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]""")
    profile_reads = set(pattern.findall(profile_source))
    laplace_reads = set(pattern.findall(laplace_source))
    assert profile_reads and laplace_reads, 'the ia_options reads are not where this looks'
    assert not profile_reads & laplace_reads
    assert markers == {**{name: ['profile_likelihood'] for name in profile_reads},
                       **{name: ['Laplace'] for name in laplace_reads}}


def test_uq_methods_markers_match_what_mcmc_reads():
    """Every UQ option marked for "mcmc" is read by the MCMC class."""
    import inspect

    from libcuflynx.param_id.paramID import MCMC

    source = _without_docstrings(inspect.getsource(MCMC))
    markers = _method_markers('uq')
    assert markers
    for name, methods in markers.items():
        if methods == ['mcmc']:
            assert f"'{name}'" in source, f'{name} is marked for mcmc but MCMC never reads it'


def test_param_reduction_methods_markers_match_each_reductions_options():
    """Each reduction's OPTIONS is what from_options accepts for it; the markers say the same,
    so a form offers a method exactly the options that method accepts."""
    from libcuflynx.sensitivity_analysis.parameter_reduction import PATH_OPTIONS, REDUCTIONS

    markers = _method_markers('param_reduction')
    choices = next(o for o in analysis_options('param_reduction')
                   if o['name'] == 'method')['choices']
    assert set(choices) == set(REDUCTIONS)
    for opt in analysis_options('param_reduction'):
        name = opt['name']
        if name == 'method' or name in PATH_OPTIONS:
            assert name not in markers, f'{name} is read by every reduction'
            continue
        accepting = [method for method in choices if name in REDUCTIONS[method].OPTIONS]
        assert accepting, f'{name}: no reduction accepts it'
        if len(accepting) == len(choices):
            assert name not in markers, f'{name}: every reduction accepts it; no marker'
        else:
            assert markers.get(name) == accepting, (
                f'{name}: accepted by {accepting}, marked {markers.get(name)}')
        for method in choices:
            assert (name in {o['name'] for o in analysis_options('param_reduction', method)}) \
                == (name in REDUCTIONS[method].OPTIONS)


def test_closed_set_analysis_options_are_enums_with_choices():
    """Every option whose consumer dispatches on a fixed set of values must be declared
    'enum' with those values in 'choices' -- not a free 'str'.

    The schema is what front-ends build their settings forms from, so a free string
    becomes a text box for what is really a menu: the user can type something that
    only fails once the run is under way, and a GUI cannot offer a dropdown without
    hardcoding the list (which then drifts from CA).

    Choices are pinned to the dispatch sites, so adding a branch there without
    updating the schema fails here:
      * sample_type -> sobolSA._generate_samples (raises ValueError otherwise)
      * sub_method  -> utility_funcs.calculate_hessian
      * method      -> sensitivityAnalysis / identifiabilityAnalysis
    """
    expected = {
        ('sensitivity_analysis', 'method'): ['sobol', 'local'],
        ('sensitivity_analysis', 'sample_type'): ['saltelli', 'sobol'],
        ('identifiability_analysis', 'method'): ['Laplace', 'profile_likelihood'],
        ('identifiability_analysis', 'gradient_source'): ['FD', 'AD', 'FSA'],
        # sub_method's 'AD' branch in calculate_hessian raises NotImplementedError, so it is
        # deliberately absent from sub_method's choices -- AD is now reached via gradient_source
        # instead (the Fisher-information path), not the calculate_hessian sub_method.
        ('identifiability_analysis', 'sub_method'): ['parabola_fit', 'numdifftools_finite_diff'],
        # Only what is implemented may be offered: a menu entry a front-end can select but CA
        # cannot run is the same defect as a setting nothing reads. Extend these as the SMC /
        # surrogate methods and the pyMC backend land.
        ('uq', 'method'): ['mcmc', 'laplace'],
        # 'zeus' is still accepted by _build_sampler for backwards compatibility but is
        # deliberately not advertised: it is not a CA dependency and there is no extra that
        # installs it, so offering it in a menu would be a control that fails for most users.
        ('uq', 'library'): ['emcee', 'pymc'],
        # -> PyMCSampler.__init__, which raises on anything else.
        ('uq', 'pymc_method'): ['mcmc', 'smc'],
        # -> EmulatorTrainer.design (raises ValueError otherwise)
        ('emulation', 'sample_type'): ['sobol', 'latin_hypercube', 'random'],
        # -> EmulatorBundle.check_bounds. 'error' is the default deliberately: outside its
        # training box an emulator extrapolates with no error estimate at all.
        ('emulation', 'out_of_bounds'): ['error', 'warn', 'clip'],
    }
    for (mode, name), choices in expected.items():
        opt = _option(mode, name)
        assert opt['type'] == 'enum', f'{mode}.{name} should be enum, got {opt["type"]!r}'
        assert opt['choices'] == choices, f'{mode}.{name} choices drifted from the dispatch'
        assert opt['default'] in opt['choices'], f'{mode}.{name} default not selectable'


def test_sample_type_choices_match_sobolsa_dispatch():
    """Guards the pairing directly: each declared sample_type must be a branch in
    sobol_SA.generate_samples, and an unknown one must still raise.

    Reads the source rather than importing sobolSA, which pulls in SALib/mpi4py and
    would make a pure schema test depend on the analysis stack being installed.
    """
    import re
    from pathlib import Path

    src_file = (Path(__file__).resolve().parents[1] / 'src' / 'libcuflynx'
                / 'sensitivity_analysis' / 'sobolSA.py')
    src = src_file.read_text()
    body = src[src.index('def generate_samples'):]
    body = body[:body.index('\n    def ', 1)]  # just this method

    for choice in _option('sensitivity_analysis', 'sample_type')['choices']:
        assert re.search(rf'sample_type"?\'?\]?\s*==\s*[\'"]{choice}[\'"]', body), \
            f'sample_type {choice!r} is offered but generate_samples does not dispatch on it'
    assert 'raise ValueError' in body, 'generate_samples should still reject an unknown sample_type'


def test_cost_func_metadata_discovers_builtins():
    """The obs-data editor discovers valid cost_type values + flags at runtime (costs are a
    user-extensible registry, not a static schema)."""
    from libcuflynx.funcs.cost_funcs_user import cost_func_metadata
    meta = cost_func_metadata()
    # built-in costs are all present
    assert {'gaussian_MLE', 'MSE', 'AE', 'multimodal_gaussian', 'additive', 'norm_additive'} \
        <= set(meta)
    for name, flags in meta.items():
        assert set(flags) == {'is_MLE', 'is_combiner', 'differentiable'}
        assert all(isinstance(v, bool) for v in flags.values())
    assert meta['gaussian_MLE']['is_MLE'] and meta['gaussian_MLE']['differentiable']
    assert meta['additive']['is_combiner']
    assert not meta['MSE']['is_MLE']


def test_cost_registry_excludes_organisational_accessors():
    """The organisational helpers in cost_funcs_user (register/build/get accessors and the
    cost_func_metadata accessor) must not be registered as selectable cost functions -- otherwise
    a bogus 'cost_func_metadata' cost shows up and even self-references in its own output (#259)."""
    from libcuflynx.funcs.cost_funcs_user import get_cost_funcs_dict_for_mode, cost_func_metadata
    costs = get_cost_funcs_dict_for_mode("numpy")
    for accessor in ('cost_func_metadata', 'get_cost_funcs_dict_for_mode',
                     'build_cost_funcs_dict', 'register_cost_funcs'):
        assert accessor not in costs, f'{accessor} should not be a registered cost function'
    # the real costs are still there
    assert {'gaussian_MLE', 'MSE', 'AE'} <= set(costs)
    # and the metadata accessor no longer lists itself
    assert 'cost_func_metadata' not in cost_func_metadata()


def test_statically_defaulted_options_advertise_their_default():
    """If the code substitutes a fixed value when an option is absent, that value belongs in the
    schema's `default` -- a `None` default renders as a blank required field in front-ends even
    though CA supplies the value at run time (#277). Pins the options with a known static default;
    genuinely-required options (GA's num_calls_to_function, which raises if absent) stay None."""
    def opt(options, name):
        return next(o for o in options if o['name'] == name)

    num_samples = opt(analysis_options('sensitivity_analysis'), 'num_samples')
    assert num_samples['default'] == 32 and num_samples['required'] is False

    # bayesian falls back to a 10000-call budget; CMA-ES already advertised the same default.
    for method in ('bayesian', 'CMA-ES'):
        ncalls = opt(param_id_method_options(method), 'num_calls_to_function')
        assert ncalls['default'] == 10000 and ncalls['required'] is False

    # the genetic algorithm has no fallback (it raises if the key is missing), so None/required
    # is the correct, honest descriptor -- do not give it a phantom default.
    ga = opt(param_id_method_options('genetic_algorithm'), 'num_calls_to_function')
    assert ga['default'] is None and ga['required'] is True

    # The GA population settings DO have a fallback the code substitutes, so the schema must
    # advertise it (a front-end pre-fills these). GeneticAlgorithmOptimiser._population_sizes
    # reads these very values, so schema and code cannot drift.
    ga_opts = param_id_method_options('genetic_algorithm')
    for name, expected in (('num_elite', 12), ('num_survivors', 48),
                           ('num_mutations_per_survivor', 12), ('num_cross_breed', 120)):
        descriptor = opt(ga_opts, name)
        assert descriptor['default'] == expected and descriptor['required'] is False, name


def test_ga_population_debug_defaults_advertised_and_match_the_optimiser():
    """DEBUG substitutes a quick-run population, so each GA population option advertises it as
    `debug_default` (#313) -- otherwise a tool can't show/pass the DEBUG values without hardcoding
    them. The advertised values must equal what GeneticAlgorithmOptimiser derives (and runs) under
    DEBUG, so schema and code cannot drift."""
    from libcuflynx.param_id.optimisers import GeneticAlgorithmOptimiser

    def opt(options, name):
        return next(o for o in options if o['name'] == name)

    ga_opts = param_id_method_options('genetic_algorithm')
    for name, expected in (('num_elite', 4), ('num_survivors', 6),
                           ('num_mutations_per_survivor', 2), ('num_cross_breed', 10)):
        assert opt(ga_opts, name)['debug_default'] == expected, name

    # the optimiser derives its DEBUG population from these very descriptors
    derived = GeneticAlgorithmOptimiser._debug_population()
    for name in GeneticAlgorithmOptimiser._POPULATION_KEYS:
        assert derived[name] == opt(ga_opts, name)['debug_default'], name

    # debug_default is confined to the GA population knobs; no other advertised option carries one
    for method, meta in PARAM_ID_METHODS.items():
        for o in meta['options']:
            if 'debug_default' in o:
                assert method == 'genetic_algorithm' and o['name'] in \
                    GeneticAlgorithmOptimiser._POPULATION_KEYS, (method, o['name'])


def test_casadi_integrator_rejects_maximum_step_keys():
    with pytest.raises(ValueError, match="MaximumStep"):
        validate_solver_info('casadi_integrator', {
            'solver': 'casadi_integrator',
            'method': 'cvodes',
            'MaximumStep': 0.001,
        })

    with pytest.raises(ValueError, match="MaximumNumberOfSteps"):
        validate_solver_info('casadi_integrator', {
            'solver': 'casadi_integrator',
            'method': 'cvodes',
            'MaximumNumberOfSteps': 5000,
        })


def test_casadi_integrator_accepts_cvodes_options():
    validate_solver_info('casadi_integrator', {
        'solver': 'casadi_integrator',
        'method': 'cvodes',
        'max_step_size': 0.0001,
        'max_num_steps': 50000,
        'reltol': 1e-8,
        'abstol': 1e-10,
    })


def test_casadi_integrator_accepts_bdf_max_step():
    """The symbolic bdf method reads solver_info['max_step'] (internal sub-step cap), distinct
    from max_step_size. It must validate -- previously it was rejected as an unsupported key."""
    validate_solver_info('casadi_integrator', {
        'solver': 'casadi_integrator',
        'method': 'bdf',
        'max_step': 0.0005,
        'max_step_size': 0.001,
    })
    assert any(f['name'] == 'max_step' for f in solver_info_fields('casadi_integrator'))


def test_cellml_solver_accepts_maximum_step_keys():
    validate_solver_info('CVODE_myokit', {
        'solver': 'CVODE_myokit',
        'method': 'CVODE',
        'MaximumStep': 0.001,
    })
    validate_solver_info('CVODE_libopencor', {
        'solver': 'CVODE_libopencor',
        'method': 'CVODE',
        'MaximumStep': 0.001,
        'MaximumNumberOfSteps': 5000,
    })


def test_cpp_rk4_accepts_maximum_number_of_steps():
    """MaximumNumberOfSteps is the one integrator key the cpp path really forwards: the generate
    script reads it and the C++ generator emits it as CVODE's mxsteps."""
    validate_solver_info('RK4', {
        'solver': 'RK4',
        'method': 'RK4',
        'dt_solver': 1e-4,
        'MaximumNumberOfSteps': 5000,
    })


@pytest.mark.parametrize('solver', SOLVER_SCHEMA['solvers_by_model_type']['cpp'])
def test_cpp_solvers_accept_the_step_settings_ca_applies_when_it_runs_the_model(solver):
    """MaximumStep bounds each step (the explicit solvers' step, CVODE's maximum step) and
    pre_time_MaximumStep the warm-up's when CA runs the model through its C interface
    (cpp_helper); an unknown step key is still refused."""
    validate_solver_info(solver, {'solver': solver, 'MaximumStep': 1e-4,
                                  'pre_time_MaximumStep': 1e-2})
    with pytest.raises(ValueError, match='max_step'):
        validate_solver_info(solver, {'solver': solver, 'max_step': 1e-4})


def test_cpp_helper_defaults_are_the_declared_cpp_defaults():
    """A front-end seeds a solve from the declared defaults; cpp_helper must apply the same ones
    when the user sets none, and default both step keys (to dt_solver, then MaximumStep)."""
    from libcuflynx.solver_wrappers.cpp_helper import DEFAULTS
    for solver in SOLVER_SCHEMA['solvers_by_model_type']['cpp']:
        declared = {f['name']: f['default'] for f in SOLVER_INFO_FIELDS[solver]}
        assert {k: declared[k] for k in DEFAULTS} == DEFAULTS
        assert declared['MaximumStep'] is None and declared['pre_time_MaximumStep'] is None


@pytest.mark.parametrize('solver', SOLVER_SCHEMA['solvers_by_model_type']['cpp'])
def test_cpp_solvers_accept_tolerances_now_that_the_generator_emits_them(solver):
    """rtol/atol were removed in #330 because the emitted C++ hardcoded its tolerances; #398
    wired them through, so they are a real setting again."""
    validate_solver_info(solver, {
        'solver': solver,
        'dt_solver': 1e-4,
        'MaximumNumberOfSteps': 5000,
        'rtol': 1e-8,
        'atol': 1e-10,
    })


def test_solve_ivp_rejects_maximum_step_keys():
    with pytest.raises(ValueError, match="MaximumStep"):
        validate_solver_info('solve_ivp', {
            'solver': 'solve_ivp',
            'method': 'BDF',
            'MaximumStep': 0.001,
        })


def test_myokit_default_solver_info_needs_no_migration():
    """CA's own cellml default must validate for myokit, not just libopencor --
    otherwise the default config would be rejected by its own validator."""
    from libcuflynx.parsers.PrimitiveParsers import _solver_info_default_for

    defaults = _solver_info_default_for('cellml', 'CVODE_myokit')
    assert 'MaximumNumberOfSteps' not in defaults
    assert defaults['MaximumStep'] == 0.001
    validate_solver_info('CVODE_myokit', defaults)

    # libopencor keeps it: it is a real setting there.
    libopencor = _solver_info_default_for('cellml', 'CVODE_libopencor')
    assert libopencor['MaximumNumberOfSteps'] == 5000
    validate_solver_info('CVODE_libopencor', libopencor)


def test_default_model_type_solver_and_gradient_are_readable_from_the_schema():
    """The defaults a front-end (CUFLynx) reads rather than hardcodes: cellml on CVODE_myokit,
    do_ad off, and per model the gradient to pre-select -- Myokit FSA for cellml + CVODE_myokit,
    CasADi AD for casadi_python (cvodes, its default method, included)."""
    from libcuflynx.parsers.PrimitiveParsers import (DEFAULT_DO_AD, DEFAULT_MODEL_TYPE,
                                                     default_gradient_source)
    assert DEFAULT_MODEL_TYPE == SOLVER_SCHEMA['default_model_type'] == 'cellml'
    assert SOLVER_SCHEMA['default_solver_by_model_type'][DEFAULT_MODEL_TYPE] == 'CVODE_myokit'
    assert DEFAULT_DO_AD is False and SOLVER_SCHEMA['default_do_ad'] is False
    assert SOLVER_SCHEMA['default_method_by_solver']['casadi_integrator'] == 'cvodes'
    assert default_gradient_source() == 'FSA'
    assert default_gradient_source('casadi_python') == 'AD'
    assert default_gradient_source('casadi_python', 'casadi_integrator', 'cvodes') == 'AD'
    assert default_gradient_source('python') == 'FD'
    assert default_gradient_source('cellml', 'CVODE_libopencor') == 'FD'
    assert default_gradient_source('casadi_python', use_emulator=True) == 'FD'
    # Exactly one default per menu.
    for mt, sv in [('casadi_python', 'casadi_integrator'), ('cellml', 'CVODE_myokit'),
                   ('cellml', 'CVODE_libopencor'), ('python', 'solve_ivp')]:
        assert sum(src['default'] for src in gradient_sources(mt, sv)) == 1, (mt, sv)


@pytest.mark.unit
def test_the_default_calibration_method_is_cma_es_and_readable_from_the_schema():
    """A front end reads the default method from the schema; it must be a method that exists."""
    from libcuflynx.parsers.PrimitiveParsers import DEFAULT_PARAM_ID_METHOD, PARAM_ID_METHODS
    assert DEFAULT_PARAM_ID_METHOD == SOLVER_SCHEMA['default_param_id_method'] == 'CMA-ES'
    assert DEFAULT_PARAM_ID_METHOD in PARAM_ID_METHODS
    # run_pipeline.py is generated standalone code, so it spells the default out
    import inspect
    from libcuflynx.scripts import generate_pipeline_script
    assert (f'cfg.get("param_id_method", "{DEFAULT_PARAM_ID_METHOD}")'
            in inspect.getsource(generate_pipeline_script))


@pytest.mark.unit
def test_user_inputs_naming_no_param_id_method_calibrate_with_cma_es(base_user_inputs):
    from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
    config = dict(base_user_inputs)
    config.pop('param_id_method', None)
    parsed = YamlFileParser().parse_user_inputs_file(config, obs_path_needed=False)
    assert parsed['param_id_method'] == 'CMA-ES'
    config['param_id_method'] = 'genetic_algorithm'
    parsed = YamlFileParser().parse_user_inputs_file(config, obs_path_needed=False)
    assert parsed['param_id_method'] == 'genetic_algorithm'


@pytest.mark.parametrize("given,expected", [
    ({}, 'cellml'),
    ({'solver': 'CVODE_myokit'}, 'cellml'),
    ({'solver': 'CVODE'}, 'cellml'),
    ({'solver_info': {'solver': 'solve_ivp'}}, 'python'),
    ({'solver': 'casadi_integrator'}, 'casadi_python'),
])
def test_model_type_defaults_from_the_named_solver(given, expected):
    """With no model_type, the named solver picks it (`solver: casadi_integrator` alone is a
    casadi_python run); with neither, the default model_type."""
    from libcuflynx.parsers.PrimitiveParsers import default_model_type_for
    assert default_model_type_for(given) == expected


def test_sa_method_choices_each_have_a_dispatch_handler():
    """Every sensitivity_analysis 'method' choice in the schema must have a matching
    run_<method>_sensitivity handler on SensitivityAnalysis, and the run dispatcher must derive
    its valid set from the schema (not a hardcoded list). This locks the schema <-> dispatch
    correspondence the run message now relies on, so adding a method to the schema without a
    handler (or vice versa) fails here."""
    from libcuflynx.sensitivity_analysis.sensitivityAnalysis import SensitivityAnalysis, sa_method_choices

    choices = sa_method_choices()
    assert choices, "no sensitivity_analysis method choices found in the schema"
    # sa_method_choices reads straight from the schema accessor.
    assert choices == _option('sensitivity_analysis', 'method')['choices']
    for method in choices:
        assert hasattr(SensitivityAnalysis, f'run_{method}_sensitivity'), (
            f"schema advertises sa method {method!r} but SensitivityAnalysis has no "
            f"run_{method}_sensitivity handler")


def test_gradient_sources_well_formed_and_match_get_gradient_dispatch():
    """gradient_sources(model_type, solver) must advertise exactly the sources CA can actually
    produce, keyed to the top-level do_ad flag, so a front-end can build a gradient menu without
    hand-mirroring CA's rules. Pinned to ParamID.get_gradient's dispatch: the AD-capable
    model types are AD_GRADIENT_MODEL_TYPES, and cellml+CVODE_myokit gets FSA.
    """
    from libcuflynx.param_id.optimisers import AD_GRADIENT_MODEL_TYPES

    _REQUIRED_KEYS = {'value', 'label', 'do_ad', 'requires_all_differentiable', 'description',
                      'default'}

    def _check_shape(srcs):
        assert srcs, 'at least finite differences must always be offered'
        for s in srcs:
            assert set(s) == _REQUIRED_KEYS, s
            assert s['value'] in {'FD', 'AD', 'FSA'}
            assert isinstance(s['do_ad'], bool)
            assert isinstance(s['requires_all_differentiable'], bool)
        # Finite differences is always present, and is the only do_ad=False source.
        fd = [s for s in srcs if s['value'] == 'FD']
        assert len(fd) == 1 and fd[0]['do_ad'] is False
        assert [s for s in srcs if not s['do_ad']] == fd
        # Only CasADi AD needs all-differentiable.
        for s in srcs:
            assert s['requires_all_differentiable'] == (
                s['value'] == 'AD' and 'CasADi' in s['label'])

    # Every AD-capable model type offers an AD source with do_ad=True (matching get_gradient).
    for mt in AD_GRADIENT_MODEL_TYPES:
        srcs = gradient_sources(mt)
        _check_shape(srcs)
        ad = [s for s in srcs if s['value'] == 'AD']
        assert len(ad) == 1 and ad[0]['do_ad'] is True, mt

    # cellml gets the Myokit CVODES FSA source only with the Myokit solver.
    myokit = gradient_sources('cellml', 'CVODE_myokit')
    _check_shape(myokit)
    fsa = [s for s in myokit if s['value'] == 'FSA']
    assert len(fsa) == 1 and fsa[0]['do_ad'] is True

    # No analytic source for cellml under a non-FSA solver, or for non-AD model types.
    for mt, sv in [('cellml', 'CVODE_libopencor'), ('python', 'solve_ivp'), ('cpp', 'RK4')]:
        srcs = gradient_sources(mt, sv)
        _check_shape(srcs)
        assert [s['value'] for s in srcs] == ['FD'], (mt, sv)


def test_per_integrator_ad_fsa_and_default_method_schema():
    """ad_suitable_methods / fsa_suitable_methods / default_method_by_solver let a front-end gate
    its Gradient menu on the selected integrator (issue #298). Lock their shape and, crucially,
    that every casadi_integrator method is AD-suitable (cvodes/idas by forward sensitivities) and
    that the referenced methods actually exist in the schema."""
    ad = SOLVER_SCHEMA['ad_suitable_methods']
    fsa = SOLVER_SCHEMA['fsa_suitable_methods']
    default_method = SOLVER_SCHEMA['default_method_by_solver']

    casadi_methods = SOLVER_SCHEMA['methods_by_solver']['casadi_integrator']
    assert ad['casadi_integrator'] == casadi_methods

    # fsa_suitable methods exist in the schema for their solver.
    for solver, methods in fsa.items():
        assert solver in SOLVER_SCHEMA['methods_by_solver'], solver
        assert set(methods) <= set(SOLVER_SCHEMA['methods_by_solver'][solver]), (solver, methods)
    assert fsa['CVODE_myokit'] == ['CVODE']

    # a default method must be one of that solver's methods, and AD-suitable where AD applies.
    for solver, m in default_method.items():
        assert m in SOLVER_SCHEMA['methods_by_solver'][solver], (solver, m)
    assert default_method['casadi_integrator'] == 'cvodes'
    assert default_method['casadi_integrator'] in ad['casadi_integrator']


def test_gradient_sources_gates_analytic_source_on_integrator_method():
    """gradient_sources(..., method=...) drops the analytic source when the selected integrator
    cannot produce it -- AADC AD for a method the tape cannot record, FSA for a non-CVODE
    method -- and keeps it otherwise. This is the per-integrator gate downstream tools apply."""
    # CasADi AD: offered for every casadi_integrator method.
    for m in SOLVER_SCHEMA['methods_by_solver']['casadi_integrator']:
        assert 'AD' in [s['value'] for s in gradient_sources('casadi_python', method=m)], m
    # method=None (or an unknown method) leaves AD offered.
    assert 'AD' in [s['value'] for s in gradient_sources('casadi_python')]
    assert 'AD' in [s['value'] for s in gradient_sources('casadi_python', method='not_a_method')]

    # Myokit FSA: offered for the CVODE method (the only, and FSA-suitable, method).
    assert 'FSA' in [s['value'] for s in
                     gradient_sources('cellml', 'CVODE_myokit', method='CVODE')]
    assert 'FSA' in [s['value'] for s in gradient_sources('cellml', 'CVODE_myokit')]

    # AADC AD has no per-integrator gate (its tape method is independent of this menu).
    assert 'AD' in [s['value'] for s in gradient_sources('aadc_python', method='semi_implicit')]


@pytest.mark.unit
def test_aadc_ad_suitable_methods_match_what_the_tape_enforces():
    """The advertised AD-suitable AADC methods must be exactly those aadc_backend accepts.

    Before issue #336 the schema had no aadc_semi_implicit entry at all, so a tool reading it
    could not tell which methods the tape can record -- and since methods_by_solver lists
    'adaptive_rk45' first, a front-end defaulting to "first offered" picked the one method AD can
    never use, failing only once a calibration had started.
    """
    from libcuflynx.parsers.PrimitiveParsers import AADC_TAPE_CONSISTENT_METHODS

    all_methods = SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit']
    advertised = SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit']

    # Derived from AADC_AD_METHODS -- the tape-replayable methods PLUS the stiff BDF methods,
    # which reach a gradient by their own dispatch rather than the standard tape. Asserting
    # against AADC_TAPE_CONSISTENT_METHODS alone would exclude the BDF methods, which is exactly
    # the gap this replaced.
    from libcuflynx.parsers.PrimitiveParsers import AADC_AD_METHODS
    assert advertised == [m for m in all_methods if m in AADC_AD_METHODS]
    assert set(AADC_TAPE_CONSISTENT_METHODS) <= set(advertised)
    assert set(advertised) <= set(all_methods), (advertised, all_methods)
    # the adaptive integrator is the one that must NOT be advertised
    assert 'adaptive_rk45' in all_methods and 'adaptive_rk45' not in advertised

    # and the runtime check enforces precisely this set
    from libcuflynx.param_id.aadc_backend import TAPE_CONSISTENT_METHODS
    assert tuple(TAPE_CONSISTENT_METHODS) == tuple(AADC_TAPE_CONSISTENT_METHODS)


@pytest.mark.unit
def test_aadc_default_method_is_ad_suitable():
    """A default the AD path cannot use is a poor default for a tape-gradient backend."""
    default = SOLVER_SCHEMA['default_method_by_solver']['aadc_semi_implicit']
    assert default in SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit'], default
    assert default in SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit'], default


@pytest.mark.unit
def test_gradient_sources_gates_aadc_ad_on_a_tape_consistent_method():
    """AD must not be offered for an AADC method the tape cannot record."""
    from libcuflynx.parsers.PrimitiveParsers import gradient_sources

    def values(method):
        return [s['value'] for s in gradient_sources('aadc_python', 'aadc_semi_implicit',
                                                     method=method)]

    # the adaptive integrator: FD only, no AD
    assert values('adaptive_rk45') == ['FD']
    # every tape-consistent method still offers AD
    for m in SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit']:
        assert 'AD' in values(m), m
    # unspecified or unknown method leaves AD offered, matching the casadi branch
    assert 'AD' in values(None)
    assert 'AD' in values('some_unknown_method')


@pytest.mark.unit
def test_aadc_bdf_methods_are_advertised_as_ad_suitable():
    """The stiff BDF methods are AD-capable and must be advertised as such.

    They do not go through the standard replay tape: aadc_backend.cost_and_grad dispatches each
    to its own gradient implementation *before* the AADC_TAPE_CONSISTENT_METHODS check, so they
    are AD-capable without being members of that tuple. Deriving ad_suitable_methods from the
    tuple alone left a tool refusing AD for exactly the stiff-model methods, which is the
    combination the BDF work exists to enable.
    """
    from libcuflynx.parsers.PrimitiveParsers import (
        AADC_AD_METHODS, AADC_BDF_AD_METHODS, AADC_TAPE_CONSISTENT_METHODS)
    import inspect
    from libcuflynx.param_id import aadc_backend

    advertised = SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit']
    all_methods = SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit']

    # both routes to a gradient are advertised, and nothing else is invented
    assert AADC_AD_METHODS == AADC_TAPE_CONSISTENT_METHODS + AADC_BDF_AD_METHODS
    assert advertised == [m for m in all_methods if m in AADC_AD_METHODS]
    for m in AADC_BDF_AD_METHODS:
        assert m in advertised, f"{m} has a gradient implementation but is not advertised"
    # the adaptive integrator still must not be offered
    assert 'adaptive_rk45' not in advertised

    # each advertised BDF method really is dispatched to its own gradient path: the signed
    # scheme through the strategy resolver, anything else by name in cost_and_grad itself
    src = inspect.getsource(aadc_backend.cost_and_grad)
    for m in AADC_BDF_AD_METHODS:
        routed = aadc_backend.resolve_gradient_strategy(m, {}) is not None
        named = m.upper() + "_METHOD" in src or repr(m) in src
        assert routed or named, (
            f"{m} is advertised as AD-suitable but cost_and_grad does not dispatch it")


@pytest.mark.unit
def test_forward_methods_are_exactly_what_the_aadc_dispatch_can_integrate():
    """methods_by_solver is a superset: not every method can run a plain forward solve.

    A GUI building a "run a simulation" menu from methods_by_solver can offer a method that
    cannot solve -- issue #346, where picking one broke every interactive simulation. This key
    lists only what run() dispatches, and the loop below checks that claim against the source.
    forward_methods_by_solver is the list to build that menu from.
    """
    import inspect
    from libcuflynx.parsers.PrimitiveParsers import AADC_FORWARD_METHODS
    from libcuflynx.solver_wrappers import aadc_python_solver_helper as helper

    advertised = SOLVER_SCHEMA['forward_methods_by_solver']['aadc_semi_implicit']
    assert advertised == list(AADC_FORWARD_METHODS)
    assert set(advertised) <= set(SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit'])
    # semi_implicit_signed was the one method with a gradient but no forward branch, so a
    # calibration using it could not simulate its own best fit. It has one now.
    assert 'semi_implicit_signed' in advertised

    # every advertised forward method really has a branch in run()
    run_src = inspect.getsource(helper.SimulationHelper.run)
    for method in AADC_FORWARD_METHODS:
        assert repr(method) in run_src or f"'{method}'" in run_src, (
            f"{method} is advertised as forward-capable but run() does not dispatch it")


@pytest.mark.unit
def test_the_unknown_method_error_lists_what_the_dispatch_accepts():
    """The hand-written list had gone stale, omitting implicit_newton and bdf_newton.

    That cost real debugging time downstream: the stale text matched an older checkout exactly,
    so a genuine finding looked like a local environment problem (issue #346).
    """
    import inspect
    from libcuflynx.solver_wrappers import aadc_python_solver_helper as helper

    src = inspect.getsource(helper.SimulationHelper.run)
    assert "AADC_FORWARD_METHODS" in src, "error text should be derived, not hand-written"


@pytest.mark.unit
def test_semi_implicit_signed_replaces_the_two_bdf_gradient_names():
    """bdf_tape and bdf_kernel were one integrator with two execution strategies.

    Both step x += dt*f/(1 - dt*diag J); they differ only in where the loop runs (an AADC tape,
    or a C++ kernel replay that falls back to the tape). Advertising them as separate integrators
    made a GUI offer two 'methods' that no forward solve accepts.
    """
    from libcuflynx.parsers.PrimitiveParsers import AADC_BDF_AD_METHODS

    methods = SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit']
    assert 'semi_implicit_signed' in methods
    for gone in ('bdf_tape', 'bdf_kernel'):
        assert gone not in methods, f"{gone} is a gradient strategy, not a method"
    # still AD-capable, by its own gradient path
    assert 'semi_implicit_signed' in AADC_BDF_AD_METHODS
    assert 'semi_implicit_signed' in SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit']

    strategy = [f for f in SOLVER_INFO_FIELDS['aadc_semi_implicit']
                if f['name'] == 'gradient_strategy']
    # 'vbdf' (aadc-ode >= 0.15 adaptive variable-order BDF) is the third strategy of the
    # same scheme -- still a strategy, not a method (bdf_tape/bdf_kernel stay out of methods).
    assert strategy and strategy[0]['choices'] == ['tape', 'kernel', 'vbdf']


@pytest.mark.unit
def test_the_aadc_default_method_can_actually_integrate():
    """A default has to produce a number before it is AD-friendly.

    'rk4' was chosen in #336 for tape-consistency without checking it could integrate: on
    3compartment it raises OverflowError at dt 1e-3, 1e-4 and 1e-5, while implicit_newton lands
    within 2% of CVODE_myokit (issue #346).
    """
    from libcuflynx.parsers.PrimitiveParsers import AADC_FORWARD_METHODS

    default = SOLVER_SCHEMA['default_method_by_solver']['aadc_semi_implicit']
    assert default in AADC_FORWARD_METHODS, "the default must be forward-solvable"
    assert default in SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit']
    assert default != 'rk4', "rk4 cannot integrate a stiff model; see issue #346"


@pytest.mark.unit
def test_stiff_suitable_methods_are_real_methods_and_exclude_the_measured_failures():
    """Which integrators can be trusted on a stiff model.

    Measured on 3compartment against CVODE_myokit (issue #346): rk4 overflows at three step
    sizes, adaptive_rk45 does not return, implicit_euler_ift completes but is 84% low, while
    semi_implicit (+6.7%) and implicit_newton (-1.9%) are usable.

    implicit_euler_ift is the entry worth defending: it is excluded *despite* completing,
    because returning a smooth trace that is wrong by a factor of six is worse than raising --
    and it remains in ad_suitable_methods, so a gradient calibration would use it silently.
    """
    stiff = SOLVER_SCHEMA['stiff_suitable_methods']

    # every entry must be a method that solver actually offers
    for solver, methods in stiff.items():
        known = SOLVER_SCHEMA['methods_by_solver'].get(solver)
        assert known is not None, f"{solver} is not in methods_by_solver"
        for m in methods:
            assert m in known, f"{solver}: {m!r} is not one of its methods"

    # and every solver must have an entry, so a consumer can tell "assessed, nothing qualifies"
    # (an empty list) from "not in the table at all" -- a missing key would otherwise read as
    # "no stiff-safe method" and silently hide the solver from a stiff-model menu
    assert set(stiff) == set(SOLVER_SCHEMA['methods_by_solver']), (
        "every solver needs a stiff_suitable_methods entry, empty if nothing qualifies")

    aadc = stiff['aadc_semi_implicit']
    assert aadc == ['semi_implicit', 'semi_implicit_signed', 'implicit_newton']
    for excluded in ('rk4', 'adaptive_rk45', 'implicit_euler_ift'):
        assert excluded not in aadc, f"{excluded} is not usable on a stiff model; see issue #346"

    # explicit solve_ivp methods must not be advertised as stiff-capable
    for excluded in ('RK45', 'RK23', 'DOP853', 'forward_euler'):
        assert excluded not in stiff['solve_ivp']
    # nor CasADi's explicit rk
    assert 'rk' not in stiff['casadi_integrator']


@pytest.mark.unit
def test_every_default_method_is_stiff_suitable_where_the_solver_has_a_stiff_set():
    """A default lands on whatever a user gets without choosing, and the models this framework
    generates are stiff -- so the default must be one of the trustworthy ones."""
    stiff = SOLVER_SCHEMA['stiff_suitable_methods']
    for solver, default in SOLVER_SCHEMA['default_method_by_solver'].items():
        if solver in stiff:
            assert default in stiff[solver], (
                f"default for {solver} is {default!r}, which is not stiff-suitable")


# --------------------------------------------------------- Myokit CVODES tolerance mapping
#
# Myokit's signature is set_tolerance(abs_tol, rel_tol) -- absolute FIRST, the reverse of the
# rtol-then-atol order CA's schema lists. The helper passed them positionally in schema order,
# so each reached the other argument. A symmetric pair cannot catch that, so every test here
# uses asymmetric values and asserts which value reached which keyword.


class _RecordingSimulation:
    """Stands in for myokit.Simulation; records what reached set_tolerance."""

    def __init__(self):
        self.tolerance_calls = []

    def set_tolerance(self, abs_tol=1e-6, rel_tol=1e-4):
        self.tolerance_calls.append({'abs_tol': abs_tol, 'rel_tol': rel_tol})


def _apply(solver_info, fsa_enabled=False):
    from libcuflynx.solver_wrappers.myokit_helper import apply_cvodes_tolerances
    sim = _RecordingSimulation()
    effective = apply_cvodes_tolerances(sim, solver_info, fsa_enabled)
    return sim.tolerance_calls, effective


@pytest.mark.unit
def test_asymmetric_tolerances_reach_the_right_myokit_arguments():
    """rtol must arrive as rel_tol and atol as abs_tol. Swapped, this call would apply
    abs 1e-4 / rel 1e-6 -- measured bit-identical to Myokit's own defaults on 3compartment,
    which is how the swap stayed invisible."""
    calls, effective = _apply({'rtol': 1e-4, 'atol': 1e-6})
    assert calls == [{'abs_tol': 1e-6, 'rel_tol': 1e-4}]
    assert effective == (1e-6, 1e-4)


@pytest.mark.unit
def test_no_tolerances_means_cas_own_defaults_are_applied():
    """With neither set (and no FSA), CA's declared defaults are applied -- abs stays at the
    1e-8 floor previous users ran at (so existing models do not start failing), rel relaxes
    to 1e-6. Declared and effective are the same thing, whichever front door the run came
    through."""
    calls, effective = _apply({})
    assert calls == [{'abs_tol': 1e-8, 'rel_tol': 1e-6}]
    assert effective == (1e-8, 1e-6)


@pytest.mark.unit
def test_fsa_tightens_to_1e8_when_the_user_set_none():
    """CVODES sensitivities are only as accurate as the state solve; the default tolerance's
    noise floor swamps small sensitivities."""
    calls, effective = _apply({}, fsa_enabled=True)
    assert calls == [{'abs_tol': 1e-8, 'rel_tol': 1e-8}]
    assert effective == (1e-8, 1e-8)


@pytest.mark.unit
def test_explicit_tolerances_win_over_the_fsa_tightening():
    calls, _ = _apply({'rtol': 1e-5, 'atol': 1e-7}, fsa_enabled=True)
    assert calls == [{'abs_tol': 1e-7, 'rel_tol': 1e-5}]


@pytest.mark.unit
def test_a_partial_setting_fills_the_partner_with_cas_default():
    """set_tolerance takes both values, so setting only one needs a partner: CA's declared
    default for the other, the same value the schema advertises."""
    assert _apply({'rtol': 1e-5})[0] == [{'abs_tol': 1e-8, 'rel_tol': 1e-5}]
    assert _apply({'atol': 1e-9})[0] == [{'abs_tol': 1e-9, 'rel_tol': 1e-6}]


@pytest.mark.unit
def test_a_failed_solve_names_the_stability_knobs_and_their_values():
    """A failed solve must tell the user which numbers to turn: the effective MaximumStep,
    atol and rtol, and that decreasing them may help stability."""
    from libcuflynx.solver_wrappers.myokit_helper import stability_hint
    hint = stability_hint({'MaximumStep': 0.001}, (1e-8, 1e-6))
    assert 'MaximumStep is 0.001' in hint
    assert 'atol is 1e-08' in hint
    assert 'rtol is 1e-06' in hint
    assert 'decreasing these' in hint and 'stability' in hint


@pytest.mark.unit
def test_the_stability_hint_reports_an_unset_maximum_step_honestly():
    """No MaximumStep in solver_info means the integrator step is unbounded -- say so, rather
    than inventing a number the user never set."""
    from libcuflynx.solver_wrappers.myokit_helper import stability_hint
    hint = stability_hint({}, (1e-8, 1e-6))
    assert 'MaximumStep is unset (unbounded)' in hint


@pytest.mark.unit
def test_myokit_set_tolerance_still_takes_abs_and_rel_keywords():
    """The keyword call is the whole fix; a Myokit rename must break loudly here, not revert
    the helper to positional guessing."""
    myokit = pytest.importorskip('myokit')
    import inspect
    params = inspect.signature(myokit.Simulation.set_tolerance).parameters
    assert 'abs_tol' in params and 'rel_tol' in params


@pytest.mark.unit
def test_cvode_myokit_schema_declares_cas_defaults():
    """Front-ends seed interactive solves from these declared defaults (they deliberately do
    not restate them), so the declaration is the one place the default is decided -- and it
    must equal what the helper applies when the user sets neither, or declared and effective
    drift apart. abs keeps the 1e-8 floor previous users ran at; rel relaxes to 1e-6."""
    from libcuflynx.solver_wrappers.myokit_helper import CA_DEFAULT_ABS_TOL, CA_DEFAULT_REL_TOL
    fields = {f['name']: f for f in solver_info_fields('CVODE_myokit')}
    assert fields['rtol']['default'] == CA_DEFAULT_REL_TOL == 1e-6
    assert fields['atol']['default'] == CA_DEFAULT_ABS_TOL == 1e-8


# ---------------------------------------------------------------------------
# Removed configuration keys and values are refused with what to write instead
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('inp, replacement', [
    ({'ga_options': {}}, 'optimiser_options'),
    ({'debug_ga_options': {}}, 'debug_optimiser_options'),
    ({'mcmc_options': {}}, 'UQ_options'),
    ({'debug_mcmc_options': {}}, 'debug_UQ_options'),
    ({'do_mcmc': True}, 'do_uq'),
    ({'model_type': 'cellml_only'}, "'cellml'"),
    ({'model_type': 'aadc_python', 'solver_info': {'method': 'bdf_tape'}},
     'gradient_strategy: tape'),
    ({'model_type': 'aadc_python', 'solver_info': {'method': 'bdf_kernel'}},
     'gradient_strategy: kernel'),
])
def test_a_removed_user_inputs_form_is_refused_naming_its_replacement(inp, replacement):
    with pytest.raises(ValueError, match=replacement):
        refuse_removed_user_inputs(inp)


@pytest.mark.unit
def test_current_user_inputs_forms_are_not_refused():
    refuse_removed_user_inputs({'model_type': 'cpp', 'solver': 'CVODE', 'do_uq': True,
                                'UQ_options': {}, 'optimiser_options': {}})
    refuse_removed_user_inputs({'model_type': 'cellml', 'solver': 'CVODE'})
    refuse_removed_user_inputs({'model_type': 'aadc_python',
                                'solver_info': {'method': 'semi_implicit_signed'}})


@pytest.mark.unit
def test_the_parser_refuses_a_removed_form(base_user_inputs, tmp_path):
    inp = dict(base_user_inputs, ga_options={'num_calls_to_function': 10},
               generated_models_dir=str(tmp_path / 'generated'))
    with pytest.raises(ValueError, match='optimiser_options'):
        YamlFileParser().parse_user_inputs_file(
            inp, obs_path_needed=False, do_generation_with_fit_parameters=False)


@pytest.mark.unit
@pytest.mark.parametrize('solver, key, hint', [
    ('solve_ivp', 'MaximumStep', 'max_step'),
    ('solve_ivp', 'MaximumNumberOfSteps', 'no step-count limit'),
    ('casadi_integrator', 'MaximumStep', 'max_step_size'),
    ('casadi_integrator', 'MaximumNumberOfSteps', 'max_num_steps'),
    ('CVODE_myokit', 'MaximumNumberOfSteps', 'MaximumStep'),
])
def test_a_key_of_another_solver_is_refused_with_a_hint_and_the_solvers_fields(
        solver, key, hint):
    with pytest.raises(ValueError) as exc:
        validate_solver_info(solver, {'solver': solver, key: 1})
    msg = str(exc.value)
    assert key in msg and hint in msg
    for field in _SOLVER_INTEGRATOR_KEYS[solver]:
        assert field in msg, f'the message should list {solver}\'s own field {field}'


@pytest.mark.unit
def test_the_parser_refuses_a_key_of_another_solver():
    with pytest.raises(UserInputsError, match='use max_step instead of MaximumStep'):
        YamlFileParser().parse_user_inputs_file({
            'file_prefix': '3compartment',
            'input_param_file': '3compartment_parameters.json',
            'model_type': 'python',
            'solver': 'solve_ivp',
            'solver_info': {'MaximumStep': 0.0001, 'method': 'BDF'},
            'dt': 0.01, 'pre_time': 0.0, 'sim_time': 1.0,
        }, obs_path_needed=False)


@pytest.mark.unit
@pytest.mark.parametrize('solver', ['CVODE', 'RK4', 'explEul', 'Heun', 'midpoint'])
def test_a_cpp_config_with_dt_solver_parses(solver, tmp_path):
    """Every solver the C++ generator emits passes validation, with itself as the method."""
    parsed = YamlFileParser().parse_user_inputs_file({
        'file_prefix': '3compartment',
        'input_param_file': '3compartment_parameters.json',
        'model_type': 'cpp',
        'solver': solver,
        'solver_info': {'dt_solver': 1e-4},
        'generated_models_dir': str(tmp_path),
    }, obs_path_needed=False, do_generation_with_fit_parameters=False)
    assert parsed['solver_info']['dt_solver'] == 1e-4
    assert parsed['solver_info']['solver'] == solver
    assert parsed['solver_info']['method'] == solver
    assert 'MaximumStep' not in parsed['solver_info']


@pytest.mark.unit
def test_a_cpp_config_with_petsc_is_refused_at_validation(tmp_path):
    """The C++ generator has no PETSC solver, so validation refuses it rather than generation."""
    with pytest.raises(UserInputsError, match='Invalid solver: PETSC'):
        YamlFileParser().parse_user_inputs_file({
            'file_prefix': '3compartment',
            'input_param_file': '3compartment_parameters.json',
            'model_type': 'cpp',
            'solver': 'PETSC',
            'solver_info': {'dt_solver': 1e-4},
            'generated_models_dir': str(tmp_path),
        }, obs_path_needed=False, do_generation_with_fit_parameters=False)


@pytest.mark.unit
def test_the_cpp_solvers_validated_are_the_ones_the_generator_emits():
    from libcuflynx.generators.cpp.generator import SUPPORTED_SOLVERS
    assert tuple(SOLVER_SCHEMA['solvers_by_model_type']['cpp']) == SUPPORTED_SOLVERS


@pytest.mark.unit
def test_the_solver_names_user_inputs_yaml_offers_are_ones_the_parser_accepts():
    """user_inputs.yaml's solver comment named `RK4_cpp`, which the parser refuses (issue #774)."""
    yaml_path = pathlib.Path(__file__).resolve().parents[1] / 'user_run_files' / 'user_inputs.yaml'
    line = next(l for l in yaml_path.read_text().splitlines()
                if l.startswith('# solver options are:'))
    known = {s for solvers in SOLVER_SCHEMA['solvers_by_model_type'].values() for s in solvers}
    model_types = set(SOLVER_SCHEMA['solvers_by_model_type'])
    named = set(re.findall(r'\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b', line)) - model_types
    assert named and named <= known, f'not a solver: {sorted(named - known)}'
    for solver in SOLVER_SCHEMA['solvers_by_model_type']['cpp']:
        assert re.search(rf'\b{solver}\b', line), f'{solver} missing from the comment'


@pytest.mark.unit
def test_dt_solver_seeds_the_solvers_own_step_key_only_when_unset():
    assert step_from_dt_solver('solve_ivp', {'dt_solver': 0.01}) == {
        'dt_solver': 0.01, 'max_step': 0.01}
    assert step_from_dt_solver('casadi_integrator', {'dt_solver': 0.01}) == {
        'dt_solver': 0.01, 'max_step_size': 0.01}
    assert step_from_dt_solver('solve_ivp', {'dt_solver': 0.01, 'max_step': 0.002}) == {
        'dt_solver': 0.01, 'max_step': 0.002}
    assert step_from_dt_solver('CVODE_myokit', {'dt_solver': 0.01}) == {'dt_solver': 0.01}


@pytest.mark.unit
@pytest.mark.parametrize('module, name', [
    ('libcuflynx.param_id.paramID', 'OpencorParamID'),
    ('libcuflynx.param_id.paramID', 'OpencorMCMC'),
    ('libcuflynx.param_id.paramID', 'TAPE_CONSISTENT_AADC_METHODS'),
    ('libcuflynx.param_id.paramID', '_resolve_UQ_options'),
    ('libcuflynx.parsers.PrimitiveParsers', 'PARAM_MODIFIER_OPERATIONS'),
    ('libcuflynx.parsers.PrimitiveParsers', 'DEFAULT_PARAM_MODIFIER_OPERATION'),
    ('libcuflynx.parsers.PrimitiveParsers', 'param_modifier_operations'),
    ('libcuflynx.parsers.PrimitiveParsers', 'MODEL_TYPE_ALIASES'),
    ('libcuflynx.parsers.PrimitiveParsers', 'AADC_LEGACY_METHOD_ALIASES'),
    ('libcuflynx.parsers.PrimitiveParsers', 'migrate_legacy_solver_info_keys'),
])
def test_a_removed_python_name_is_gone(module, name):
    import importlib
    assert not hasattr(importlib.import_module(module), name)


@pytest.mark.unit
def test_the_uq_entry_points_take_UQ_options_only():
    import inspect
    from libcuflynx.param_id import paramID
    for fn in (paramID.CVS0DParamID.__init__, paramID.CVS0DParamID.run_UQ,
               paramID.MCMC.__init__, paramID.MCMC.from_param_id, paramID.MCMC_plotter.__init__):
        assert 'mcmc_options' not in inspect.signature(fn).parameters, fn
    assert not hasattr(paramID.CVS0DParamID, 'run_mcmc')


@pytest.mark.unit
def test_a_config_that_names_no_solver_gets_one_a_pip_install_can_provide():
    """`cellml` must default to CVODE_myokit, which a plain `pip install libcuflynx` provides
    (CVODE_libopencor needs an extra and Python 3.12 or later).

    Three reads must agree: the schema, the solver_info default, and the implicit
    fallback in `parse_user_inputs_file`.
    """
    assert SOLVER_SCHEMA['default_solver_by_model_type']['cellml'] == 'CVODE_myokit'
    assert get_solver_info_default('cellml')['solver'] == 'CVODE_myokit'
    assert 'CVODE_libopencor' in SOLVER_SCHEMA['solvers_by_model_type']['cellml']
    assert 'CVODE_opencor' not in SOLVER_SCHEMA['solvers_by_model_type']['cellml']


@pytest.mark.unit
def test_the_defaulted_solver_comes_from_the_schema_for_every_model_type():
    """One source for "which solver if you name none", not a ladder beside the schema.

    SOLVER_SCHEMA is what CUFLynx and every other consumer reads, so a second copy in
    parse_user_inputs_file is a second answer waiting to disagree -- and it had. The
    ladder defaulted `casadi_python` to 'cvodes', which is a *method* of the
    casadi_integrator solver rather than a solver; `get_simulation_helper` accepts only
    'casadi_integrator' for that model type. Nothing caught it because a defaulted solver
    skips the validation the explicit path goes through.
    """
    defaults = SOLVER_SCHEMA['default_solver_by_model_type']

    # Every model type has one, and it is a solver that model type actually offers.
    for model_type, solvers in SOLVER_SCHEMA['solvers_by_model_type'].items():
        assert model_type in defaults, f'{model_type} has no default solver'
        assert defaults[model_type] in solvers, (
            f'{model_type} defaults to {defaults[model_type]!r}, which is not one of its '
            f'solvers {solvers} -- a method name here is the mistake to look for')



# ---------------------------------------------------------------------------
# `solver: CVODE` for a cellml model is read as CVODE_myokit
# ---------------------------------------------------------------------------
def _cvode_inputs(tmp_path, model_type='cellml', solver_info=None, top_level=True):
    import shutil
    resources = tmp_path / 'resources'
    resources.mkdir(exist_ok=True)
    for suffix in ('_module_array.csv', '_parameters.json'):
        shutil.copy(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'tests', 'test_inputs', 'resources',
                                 '3compartment' + suffix), resources)
    inp = {'file_prefix': '3compartment', 'input_param_file': '3compartment_parameters.json',
           'model_type': model_type, 'resources_dir': str(resources),
           'generated_models_dir': str(tmp_path / 'generated'),
           'dt': 0.01, 'pre_time': 0.0, 'sim_time': 1.0}
    if top_level:
        inp['solver'] = 'CVODE'
    if solver_info is not None:
        inp['solver_info'] = solver_info
    return inp


@pytest.mark.unit
@pytest.mark.parametrize('top_level, solver_info', [
    (True, None),
    (False, {'solver': 'CVODE', 'MaximumStep': 0.001}),
    (True, {'solver': 'CVODE'}),
])
def test_cvode_for_a_cellml_model_runs_as_cvode_myokit(tmp_path, capsys, top_level,
                                                       solver_info):
    parsed = YamlFileParser().parse_user_inputs_file(
        _cvode_inputs(tmp_path, solver_info=solver_info, top_level=top_level),
        obs_path_needed=False, do_generation_with_fit_parameters=False)
    assert parsed['solver_info']['solver'] == 'CVODE_myokit'
    assert parsed['solver_info']['method'] == 'CVODE'
    out = capsys.readouterr().out
    assert out.count('solver CVODE for a cellml model: using CVODE_myokit') == 1


@pytest.mark.unit
def test_the_solver_info_error_names_the_cvode_shorthand(tmp_path):
    with pytest.raises(UserInputsError) as exc:
        YamlFileParser().parse_user_inputs_file(
            _cvode_inputs(tmp_path, solver_info={'solver': 'CVODE', 'dt_solver': 1e-4,
                                                 'MaximumNumberOfSteps': 100,
                                                 'not_a_key': 1}),
            obs_path_needed=False, do_generation_with_fit_parameters=False)
    out = str(exc.value)
    assert "not supported by solver 'CVODE_myokit'" in out
    assert "solver 'CVODE' was read as 'CVODE_myokit' for this cellml model" in out


@pytest.mark.unit
def test_the_dated_user_inputs_keep_cvode(tmp_path):
    import yaml
    from datetime import date
    inp = _cvode_inputs(tmp_path, solver_info={'solver': 'CVODE'})
    inp['param_id_output_dir'] = str(tmp_path / 'out')
    YamlFileParser().parse_user_inputs_file(inp, obs_path_needed=False,
                                            do_generation_with_fit_parameters=False)
    dated = (tmp_path / 'out' / 'inputs' / 'user_inputs'
             / f"user_inputs_{date.today().strftime('%y%m%d')}.yaml")
    saved = yaml.safe_load(dated.read_text())
    assert saved['solver_info']['solver'] == 'CVODE'
    assert not any(key.startswith('_') for key in saved)


@pytest.mark.unit
def test_cvode_for_a_cpp_model_is_unchanged(tmp_path, capsys):
    parsed = YamlFileParser().parse_user_inputs_file(
        _cvode_inputs(tmp_path, model_type='cpp', solver_info={'dt_solver': 1e-4}),
        obs_path_needed=False, do_generation_with_fit_parameters=False)
    assert parsed['solver_info']['solver'] == 'CVODE'
    assert 'using CVODE_myokit' not in capsys.readouterr().out
    assert 'CVODE' in SOLVER_SCHEMA['solvers_by_model_type']['cpp']
    assert SOLVER_SCHEMA['solver_aliases_by_model_type'] == {'cellml': {'CVODE': 'CVODE_myokit'}}


@pytest.mark.unit
@pytest.mark.parametrize('model_type, solver, method', [
    ('aadc_python', 'aadc_semi_implicit', 'implicit_newton'),
    ('casadi_python', 'casadi_integrator', 'cvodes'),
    # not in default_method_by_solver, not a CellML/CVODE solver: the generic fallback
    ('python', 'solve_ivp', 'RK45'),
])
def test_a_solver_with_no_method_gets_its_default(base_user_inputs, tmp_path,
                                                  model_type, solver, method):
    """The parser fills solver_info['method'] from default_method_by_solver, else RK45."""
    inp = dict(base_user_inputs, model_type=model_type,
               generated_models_dir=str(tmp_path / 'generated'))
    inp.pop('solver', None)
    inp['solver_info'] = {'solver': solver}
    out = YamlFileParser().parse_user_inputs_file(
        inp, obs_path_needed=False, do_generation_with_fit_parameters=False)
    assert out['solver_info']['method'] == method
