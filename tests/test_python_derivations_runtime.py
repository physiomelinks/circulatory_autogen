'''Python derivations evaluated at run time (libcuflynx.derivations.runtime): generation lists
them beside the model, the simulation helper runs them whenever a parameter they read is set,
and the gradient of a parameter they read is taken by finite differences.'''

import copy
import json
import os
import re
import shutil
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from test_embedded_derivations import MMHG, PREFIX, _config, _generate, _resources
from libcuflynx.utilities.mpi_utils import launcher_environment

Q_US = 0.00245  # systemic_T/q_us in resources/3compartment_parameters.json
MAP = 93.0      # the MAP input item of test_embedded_derivations
# systemic_T/C_T = k q_us / MAP, k a fixed constant of the derivation
DERIVATIONS = {'derivations': [
    {'name': 'C_T',
     'inputs': {'q': {'parameter': 'systemic_T/q_us'}, 'P': {'input_item': 'MAP'}},
     'fixed_constants': [{'name': 'k', 'value': 0.5, 'units': 'dimensionless',
                          'origin': 'set_by_hand', 'reason': 'for the test'}],
     'outputs': {'C': 'systemic_T/C_T'},
     'python': 'derivations/capacitance.py:capacitance'}]}


def _c_t(k=0.5, q=Q_US, p=MAP):
    return k * q / (p * MMHG)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('python_derivations')
    resources, obs_path = _resources(tmp_path, DERIVATIONS)
    return _generate(_config(resources, obs_path, tmp_path / 'generated'))


@pytest.mark.integration
def test_generation_lists_the_python_derivations_beside_the_model(generated):
    with open(os.path.join(generated, f'{PREFIX}_parameters.json')) as f:
        parameters = json.load(f)
    own = parameters['derivation_C_T']
    assert own['k']['value'] == 0.5 and own['k']['units'] == 'dimensionless'
    assert own['P']['value'] == MAP and own['P']['units'] == 'mmHg'
    with open(os.path.join(generated, f'{PREFIX}_python_derivations.json')) as f:
        (entry,) = json.load(f)['derivations']
    assert entry['inputs'] == {'q': 'systemic_T/q_us', 'P': 'derivation_C_T/P',
                               'k': 'derivation_C_T/k'}
    assert entry['outputs'] == {'C': 'systemic_T/C_T'}
    assert entry['units'] == {'q': 'm3', 'P': 'mmHg', 'k': 'dimensionless', 'C': 'm6_per_J'}
    file = entry['python'].split(':')[0]
    assert os.path.isfile(os.path.join(generated, file))
    # the host's derivations file is regenerated with the copy
    with open(os.path.join(generated, f'{PREFIX}_derivations.json')) as f:
        assert json.load(f)['derivations'][0]['python'] == entry['python']
    # the derivation's own parameters are model constants, its output a parameter
    cellml = open(os.path.join(generated, PREFIX + '_parameters.cellml')).read()
    assert 'k_derivation_C_T' in cellml and 'P_derivation_C_T' in cellml
    assert 'C_T_systemic_T' in cellml


@pytest.mark.integration
@pytest.mark.parametrize('solver', [
    'CVODE_myokit', pytest.param('CVODE_libopencor', marks=pytest.mark.need_libopencor)])
def test_the_simulation_helper_runs_the_derivation_when_an_input_is_set(generated, solver):
    from libcuflynx.solver_wrappers import _simulation_helper, get_simulation_helper
    path = os.path.join(generated, PREFIX + '.cellml')
    helper = get_simulation_helper(path, solver, model_type='cellml', dt=0.01,
                                   sim_time=0.5)
    assert helper.python_derivations is not None
    # the same model without its python derivations, its C_T set by hand
    plain = _simulation_helper(path, solver, 'cellml', 0.01, 0.5, None, 0.0,
                               False, None, None, None)

    def pressure(h):
        h.reset_states()  # reset_and_clear would put the values just set back (#1096)
        h.run()
        return np.asarray(h.get_results([['systemic_T/u']]), dtype=float).ravel()

    def same(c_t):
        plain.set_param_vals(['systemic_T/C_T'], [c_t])
        expected = pressure(plain)
        assert np.allclose(pressure(helper), expected, rtol=1e-8, atol=0)
        return expected

    # the derivation runs once from the start: C_T is no longer the parameters file's 1e-7
    first = same(_c_t())
    plain.set_param_vals(['systemic_T/C_T'], [1e-7])
    assert not np.allclose(pressure(plain), first, rtol=1e-6, atol=0)
    helper.set_param_vals(['derivation_C_T/k'], [0.25])
    plain.set_param_vals(['derivation_C_T/k'], [0.25])
    same(_c_t(k=0.25))
    helper.set_param_vals([['systemic_T/q_us']], [[2 * Q_US]])
    plain.set_param_vals([['systemic_T/q_us']], [[2 * Q_US]])
    same(_c_t(k=0.25, q=2 * Q_US))
    # a parameter it does not read leaves C_T as set
    helper.set_param_vals(['systemic_T/C_T'], [3e-8])
    helper.set_param_vals(['systemic_T/R_T'], [2e8])
    plain.set_param_vals(['systemic_T/R_T'], [2e8])
    same(3e-8)


def _runtime(tmp_path, entries):
    from libcuflynx.derivations.runtime import PythonDerivations
    (tmp_path / 'f.py').write_text(
        'def double(inputs, units):\n    return {"y": 2 * inputs["x"]}\n')
    path = tmp_path / 'm_python_derivations.json'
    path.write_text(json.dumps({'derivations': entries}))
    runtime = PythonDerivations(str(path))
    runtime.values = {name: 1.0 for name in runtime.inputs | runtime.outputs}
    return runtime


@pytest.mark.unit
def test_an_update_runs_only_the_derivations_downstream_of_what_was_set(tmp_path):
    def entry(name, x, y):
        return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
                'units': {'x': 'm', 'y': 'm'}}
    # v/a -> v/b -> c (a global), and v/d -> v/e beside them
    runtime = _runtime(tmp_path, [entry('one', 'v/a', 'v/b'), entry('two', 'v/b', 'c'),
                                  entry('three', 'v/d', 'v/e')])
    assert runtime.update(['v/a'], [3.0]) == (['v/b', 'global/c'], [6.0, 12.0])
    # setting the value it has runs nothing
    assert runtime.update(['v/a'], [3.0]) == ([], [])
    # by the model's name too
    assert runtime.update(['b_v'], [1.0]) == (['global/c'], [2.0])
    assert runtime.update([['v/d', 'v/z']], [[5.0, 5.0]]) == (['v/e'], [10.0])
    assert runtime.update(['v/z'], [1.0]) == ([], [])
    # a symbol (a CasADi parameter) is not a number: nothing is run
    assert runtime.update(['v/a'], [object()]) == ([], [])


@pytest.mark.unit
def test_a_derivation_returning_other_outputs_is_refused(tmp_path):
    from libcuflynx.derivations.python_method import DerivationFunctionError
    runtime = _runtime(tmp_path, [{'name': 'one', 'python': 'f.py:double',
                                   'inputs': {'x': 'v/a'}, 'outputs': {'z': 'v/b'},
                                   'units': {'x': 'm', 'z': 'm'}}])
    with pytest.raises(DerivationFunctionError, match="its outputs are \\['z'\\]"):
        runtime.update(['v/a'], [2.0])


@pytest.mark.unit
def test_the_gradient_of_what_a_python_derivation_reads_is_taken_by_finite_differences():
    from libcuflynx.param_id.paramID import ParamID
    runtime = SimpleNamespace(inputs={'k_derivation_C_T'},
                              key={'derivation_C_T/k': 'k_derivation_C_T'}.get)
    stub = SimpleNamespace(
        param_id_info={'param_names': [['derivation_C_T/k'], ['systemic_T/R_T']],
                       'param_mins': [0.0, 0.0], 'param_maxs': [1.0, 1e9]},
        sim_helper=SimpleNamespace(python_derivations=runtime),
        _use_time_setting=lambda name, default: default,
        get_cost=lambda p: 3.0 * p[0] ** 2 + 7.0 * p[1])
    grad = ParamID._python_derivation_gradient(stub, np.array([0.5, 1e8]),
                                                      np.array([99.0, 7.0]))
    assert grad[0] == pytest.approx(3.0, rel=1e-4)
    assert grad[1] == 7.0  # the backend's
    stub.sim_helper.python_derivations = None
    assert list(ParamID._python_derivation_gradient(
        stub, np.array([0.5, 1e8]), np.array([99.0, 7.0]))) == [99.0, 7.0]


@pytest.mark.unit
def test_a_python_fixed_constant_takes_the_parameters_files_value(tmp_path):
    from libcuflynx.derivations import evaluate_derivations, load_derivations
    resources, obs_path = _resources(tmp_path, DERIVATIONS)
    with open(resources / f'{PREFIX}_parameters.json') as f:
        doc = json.load(f)
    derivations = load_derivations(str(resources / f'{PREFIX}_derivations.json'))
    (result,) = evaluate_derivations(derivations, doc, obs_path)
    assert result.fixed_constants['k']['value'] == 0.5
    assert result.outputs['C']['value'] == pytest.approx(_c_t(), rel=1e-12)
    doc['derivation_C_T'] = {'k': {'value': 0.25, 'units': 'dimensionless'}}
    (result,) = evaluate_derivations(derivations, doc, obs_path)
    assert result.fixed_constants['k']['value'] == 0.25
    assert result.outputs['C']['value'] == pytest.approx(_c_t(k=0.25), rel=1e-12)


# systemic_T/C_T as in DERIVATIONS, with P the mean of the series input_item P_trace
SERIES = {'derivations': [dict(
    DERIVATIONS['derivations'][0], inputs={'q': {'parameter': 'systemic_T/q_us'},
                                           'P_trace': {'input_item': 'P_trace'}},
    python='derivations/capacitance.py:capacitance_from_trace')]}
P_TRACE = {'data_item_name': 'P_trace', 'data_type': 'series', 'value': [80.0, 93.0, 106.0],
           'obs_dt': 0.1, 'unit': 'mmHg', 'data_reference': 'A'}


@pytest.mark.integration
def test_a_series_input_reaches_the_derivation_on_every_call_and_never_runs_it(tmp_path):
    from libcuflynx.solver_wrappers import get_simulation_helper
    resources, obs_path = _resources(tmp_path, SERIES)
    doc = json.loads(open(obs_path).read())
    doc['input_items'].append(P_TRACE)
    with open(obs_path, 'w') as f:
        json.dump(doc, f)
    generated = _generate(_config(resources, obs_path, tmp_path / 'generated'))

    # the series is not a parameter: its data is in the runtime file
    with open(os.path.join(generated, f'{PREFIX}_parameters.json')) as f:
        assert set(json.load(f)['derivation_C_T']) == {'k'}
    with open(os.path.join(generated, f'{PREFIX}_python_derivations.json')) as f:
        (entry,) = json.load(f)['derivations']
    assert entry['inputs'] == {'q': 'systemic_T/q_us', 'k': 'derivation_C_T/k'}
    assert entry['series'] == {'P_trace': {'t': pytest.approx([0.0, 0.1, 0.2]),
                                           'value': [80.0, 93.0, 106.0]}}
    assert entry['units']['P_trace'] == 'mmHg'

    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)
    calls = helper.python_derivations.entries[0]['function'].__globals__['CALLS']
    # it ran once, from the start: C_T is the series' mean pressure's
    assert calls == [pytest.approx([0.0, 0.1, 0.2])]
    values = helper.python_derivations.values  # what it set, by model name
    assert values['C_T_systemic_T'] == pytest.approx(_c_t(), rel=1e-12)
    # a parameter it does not read never runs it; a parameter input does
    helper.set_param_vals(['systemic_T/R_T'], [2e8])
    assert len(calls) == 1
    # nor does setting a parameter input to the value it has
    helper.set_param_vals(['systemic_T/q_us', 'derivation_C_T/k'], [Q_US, 0.5])
    assert len(calls) == 1
    helper.set_param_vals(['systemic_T/q_us'], [2 * Q_US])
    assert len(calls) == 2
    assert values['C_T_systemic_T'] == pytest.approx(_c_t(q=2 * Q_US), rel=1e-12)


@pytest.mark.integration
def test_an_output_kept_as_calibrated_is_returned_but_not_set(tmp_path):
    from libcuflynx.solver_wrappers import get_simulation_helper
    two = {'derivations': [dict(DERIVATIONS['derivations'][0],
                                outputs={'C': 'systemic_T/C_T', 'R': 'systemic_T/R_T'},
                                python='derivations/capacitance.py:capacitance_and_resistance')]}
    resources, obs_path = _resources(tmp_path, two)
    parameters = resources / f'{PREFIX}_parameters.json'
    doc = json.loads(parameters.read_text())
    doc['systemic_T']['R_T']['origin'] = 'calibrated'
    parameters.write_text(json.dumps(doc))
    generated = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    with open(os.path.join(generated, f'{PREFIX}_python_derivations.json')) as f:
        (entry,) = json.load(f)['derivations']
    assert entry['outputs'] == {'C': 'systemic_T/C_T'} and entry['kept_outputs'] == ['R']
    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)
    # the function returns R too; only C is set, and R keeps its calibrated value
    names, values = helper.python_derivations.update(['systemic_T/q_us'], [2 * Q_US])
    assert names == ['systemic_T/C_T'] and values == [pytest.approx(_c_t(q=2 * Q_US))]
    assert float(np.ravel(helper.get_init_param_vals(['systemic_T/R_T']))[0]) == 1.1e8


@pytest.mark.unit
@pytest.mark.parametrize('returned, refused', [
    ('{"y": 1.0, "z": 2.0}', False), ('{"y": 1.0}', False),
    ('{"z": 2.0}', True), ('{"y": 1.0, "w": 2.0}', True)])
def test_a_kept_output_may_be_returned_and_nothing_else(tmp_path, returned, refused):
    from libcuflynx.derivations.python_method import DerivationFunctionError
    from libcuflynx.derivations.runtime import PythonDerivations
    (tmp_path / 'f.py').write_text(f'def two(inputs, units):\n    return {returned}\n')
    path = tmp_path / 'k_python_derivations.json'
    path.write_text(json.dumps({'derivations': [
        {'name': 'one', 'python': 'f.py:two', 'inputs': {'x': 'v/a'}, 'outputs': {'y': 'v/b'},
         'kept_outputs': ['z'], 'units': {'x': 'm', 'y': 'm', 'z': 'm'}}]}))
    runtime = PythonDerivations(str(path))
    runtime.values = {name: 1.0 for name in runtime.inputs | runtime.outputs}
    if refused:
        with pytest.raises(DerivationFunctionError, match=r"its outputs are \['y', 'z'\]"):
            runtime.update(['v/a'], [2.0])
    else:
        assert runtime.update(['v/a'], [2.0]) == (['v/b'], [1.0])


@pytest.mark.unit
def test_evaluate_gives_every_output_at_a_point_and_changes_nothing(tmp_path):
    def entry(name, x, y):
        return {'name': name, 'python': 'f.py:double', 'inputs': {'x': x}, 'outputs': {'y': y},
                'units': {'x': 'm', 'y': 'm3'}}
    runtime = _runtime(tmp_path, [entry('one', 'v/a', 'v/b'), entry('two', 'v/b', 'c')])
    assert runtime.evaluate(['v/a'], [3.0]) == {'v/b': 6.0, 'global/c': 12.0}
    # every derivation runs, from the values last set when none is given
    assert runtime.evaluate([], []) == {'v/b': 2.0, 'global/c': 4.0}
    # an output given a value keeps it, and what reads it gets it, as in a run; with an input
    # of its derivation given too, the run derives it
    assert runtime.evaluate(['v/b'], [5.0]) == {'v/b': 5.0, 'global/c': 10.0}
    assert runtime.evaluate([['v/b', 'v/a']], [[5.0, 3.0]]) == {'v/b': 6.0, 'global/c': 12.0}
    assert runtime.values == {'a_v': 1.0, 'b_v': 1.0, 'c': 1.0}
    assert runtime.output_units == {'b_v': 'm3', 'c': 'm3'}


@pytest.mark.integration
def test_a_calibration_of_a_derived_parameter_starts_at_the_derived_value(generated):
    '''The helper starts with the derivation's C_T, so a calibration of C_T starts there, not
    at the parameters file's 1e-7; a start outside the entry's bounds is clipped to them.'''
    from libcuflynx.param_id.paramID import ParamID
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(os.path.join(generated, PREFIX + '.cellml'), 'CVODE_myokit',
                                   model_type='cellml_only', dt=0.01, sim_time=0.5)
    assert helper.python_derivations.start['C_T_systemic_T'] == pytest.approx(_c_t())

    def start(low, high):
        engine = SimpleNamespace(sim_helper=helper, param_id_info={
            'param_names': [['systemic_T/C_T'], 'systemic_T/R_T'],
            'param_mins': [low, 1e7], 'param_maxs': [high, 1e9]})
        return ParamID._derived_start(engine, np.array([1e-7, 1.1e8]))

    assert start(0.0, 1.0) == pytest.approx([_c_t(), 1.1e8])
    assert start(2 * _c_t(), 1.0)[0] == pytest.approx(2 * _c_t())


@pytest.mark.unit
def test_derived_values_leave_the_prediction_best_fit_alone(tmp_path):
    '''The best fit the predictions and plots read (``CVS0DParamID._best_fit``) still loads the
    run's ``best_param_vals.npy`` from ``output_dir``; ``derived_values`` reads its own.'''
    from libcuflynx.param_id.paramID import CVS0DParamID
    np.save(tmp_path / 'best_param_vals.npy', np.array([2.0, 3.0]))
    param_id = CVS0DParamID.__new__(CVS0DParamID)
    param_id.mcmc_instead = False
    param_id.param_id = SimpleNamespace(best_param_vals=None)
    param_id.output_dir = str(tmp_path)
    param_id.calibration_output_dir = str(tmp_path / 'elsewhere')
    assert param_id._best_fit() == pytest.approx([2.0, 3.0])


SOLVERS = {'cellml': 'CVODE_myokit', 'python': 'solve_ivp', 'casadi_python': 'casadi_integrator',
           'aadc_python': 'aadc_semi_implicit'}


@pytest.fixture(scope='module')
def generated_python(tmp_path_factory):
    '''The model with C_T from a python derivation, generated as Python, CasADi and AADC
    code.'''
    folders = {}
    for model_type in ('python', 'casadi_python', 'aadc_python'):
        tmp_path = tmp_path_factory.mktemp(model_type)
        resources, obs_path = _resources(tmp_path, DERIVATIONS)
        folders[model_type] = _generate(dict(_config(resources, obs_path, tmp_path / 'generated'),
                                             model_type=model_type, solver=SOLVERS[model_type]))
    return folders


def _initial_value(path, name):
    text = open(path).read()
    tag = next(t for t in re.findall(r'<variable\b[^>]*>', text)
               if f'name="{name}"' in t and 'initial_value' in t)
    return float(re.search(r'initial_value="([^"]*)"', tag).group(1))


@pytest.mark.integration
def test_the_generated_model_holds_the_derived_values(generated):
    for name in (f'{PREFIX}_parameters.cellml', f'{PREFIX}_flat.cellml'):
        assert _initial_value(os.path.join(generated, name),
                              'C_T_systemic_T') == pytest.approx(_c_t(), rel=1e-12)


@pytest.mark.integration
def test_the_mark_is_not_a_parameter_and_only_a_model_with_python_derivations_has_it(
        generated, tmp_path):
    from libcuflynx.derivations.embed import RUNTIME_MARK
    from libcuflynx.derivations.runtime import marked_derivations, python_derivation_files
    for name in (f'{PREFIX}.cellml', f'{PREFIX}_flat.cellml'):
        assert marked_derivations(os.path.join(generated, name)) == ['C_T']
    for name in (f'{PREFIX}_parameters.cellml', f'{PREFIX}_parameters.json'):
        assert RUNTIME_MARK not in open(os.path.join(generated, name)).read()
    resources, obs_path = _resources(tmp_path)
    (resources / f'{PREFIX}_derivations.json').unlink()
    plain = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    for name in (f'{PREFIX}.cellml', f'{PREFIX}_flat.cellml'):
        path = os.path.join(plain, name)
        assert RUNTIME_MARK not in open(path).read()
        assert python_derivation_files(path) == []


@pytest.mark.integration
@pytest.mark.parametrize('name', [f'{PREFIX}.cellml', f'{PREFIX}_flat.cellml'])
def test_a_model_without_its_python_derivations_file_is_refused(generated, tmp_path, name):
    from libcuflynx.errors import CAInputError
    from libcuflynx.solver_wrappers import get_simulation_helper
    folder = str(tmp_path / 'copy')
    shutil.copytree(generated, folder)
    path = os.path.join(folder, name)

    def helper():
        return get_simulation_helper(path, 'CVODE_myokit', model_type='cellml', dt=0.01,
                                     sim_time=0.1)

    assert helper().python_derivations.start['C_T_systemic_T'] == pytest.approx(_c_t())
    function = os.path.join(folder, 'derivations', 'C_T', 'capacitance.py')
    os.rename(function, function + '.away')
    with pytest.raises(CAInputError, match="derivation 'C_T' runs .*capacitance.py, which is "
                                           "missing"):
        helper()
    os.rename(function + '.away', function)
    os.remove(os.path.join(folder, f'{PREFIX}_python_derivations.json'))
    with pytest.raises(CAInputError, match=rf'python derivations \(C_T\).*'
                                           rf'{PREFIX}_python_derivations.json .*missing'):
        helper()


@pytest.mark.integration
@pytest.mark.parametrize('model_type', ['python', 'casadi_python', 'aadc_python'])
def test_a_generated_python_model_names_its_python_derivations(generated_python, tmp_path,
                                                               model_type):
    from libcuflynx.derivations.runtime import python_derivation_files
    from libcuflynx.errors import CAInputError
    path = os.path.join(generated_python[model_type], PREFIX + '.py')
    assert [os.path.basename(f) for f in python_derivation_files(path)] == \
        [f'{PREFIX}_python_derivations.json', 'capacitance.py']
    alone = str(tmp_path / (PREFIX + '.py'))
    shutil.copyfile(path, alone)
    with pytest.raises(CAInputError, match=r'(?i)python derivations \(C_T\)'):
        python_derivation_files(alone)


@pytest.mark.integration
def test_a_copied_model_runs_with_the_files_listed_for_it(generated, tmp_path):
    from libcuflynx.derivations.runtime import copy_python_derivations, python_derivation_files
    from libcuflynx.solver_wrappers import get_simulation_helper
    source = os.path.join(generated, f'{PREFIX}_flat.cellml')
    assert [os.path.relpath(f, generated) for f in python_derivation_files(source)] == \
        [f'{PREFIX}_python_derivations.json', os.path.join('derivations', 'C_T', 'capacitance.py')]
    target = str(tmp_path / 'uploaded.cellml')
    shutil.copyfile(source, target)
    assert copy_python_derivations(source, target) == python_derivation_files(target)
    helper = get_simulation_helper(target, 'CVODE_myokit', model_type='cellml', dt=0.01,
                                   sim_time=0.1)
    helper.set_param_vals(['derivation_C_T/k'], [0.25])
    assert helper.python_derivations.values['C_T_systemic_T'] == pytest.approx(_c_t(k=0.25))
    # a model without python derivations copied over it leaves none
    (tmp_path / 'other.cellml').write_text('<model/>')
    assert copy_python_derivations(str(tmp_path / 'other.cellml'), target) == []
    assert not os.path.isfile(tmp_path / 'uploaded_python_derivations.json')


@pytest.mark.unit
def test_a_function_outside_the_models_folder_is_not_listed_for_copying(tmp_path):
    from libcuflynx.derivations.runtime import python_derivation_files
    from libcuflynx.errors import CAInputError
    folder = tmp_path / 'model'
    folder.mkdir()
    (tmp_path / 'f.py').write_text('def double(inputs, units):\n    return {}\n')
    (folder / 'm_python_derivations.json').write_text(json.dumps({'derivations': [
        {'name': 'one', 'python': '../f.py:double', 'inputs': {'x': 'v/a'},
         'outputs': {'y': 'v/b'}, 'units': {'x': 'm', 'y': 'm'}}]}))
    with pytest.raises(CAInputError, match="not in the model's folder"):
        python_derivation_files(str(folder / 'm.cellml'))


@pytest.mark.integration
def test_a_calibrated_model_holds_the_derived_values_and_runs_by_itself(generated, tmp_path):
    from libcuflynx.derivations.runtime import marked_derivations
    from libcuflynx.param_id.calibrated_model import write_calibrated_model
    from libcuflynx.solver_wrappers import get_simulation_helper
    info = {'param_names': [['derivation_C_T/k']]}
    source, out = os.path.join(generated, PREFIX + '.cellml'), str(tmp_path / 'c.cellml')
    write_calibrated_model(source, info, [0.25], out, derived={'systemic_T/C_T': _c_t(k=0.25)})
    assert marked_derivations(out) == []
    assert _initial_value(out, 'C_T_systemic_T') == pytest.approx(_c_t(k=0.25), rel=1e-12)
    helper = get_simulation_helper(out, 'CVODE_myokit', model_type='cellml', dt=0.01, sim_time=0.1)
    assert helper.run()
    # derivations that were not evaluated at the fit are still named
    with pytest.warns(UserWarning, match='runs only with their file'):
        write_calibrated_model(source, info, [0.25], out)
    assert marked_derivations(out) == ['C_T']


@pytest.mark.integration
@pytest.mark.parametrize('with_files', [True, False])
def test_an_omex_archive_brings_the_files_of_its_models_python_derivations(generated, tmp_path,
                                                                           with_files):
    from libcuflynx.derivations.runtime import python_derivation_files
    from libcuflynx.errors import CAInputError
    from libcuflynx.parsers.OMEXParsers import OMEXArchiveParser
    source = os.path.join(generated, f'{PREFIX}_flat.cellml')
    archive = tmp_path / 'm.omex'
    with zipfile.ZipFile(archive, 'w') as z:
        z.write(source, 'model/m.cellml')
        z.writestr('model/simulation.json', '{}')
        z.writestr('model/m.sedml', '<sedML xmlns="http://sed-ml.org/sed-ml/level1/version3"/>')
        if with_files:
            files = python_derivation_files(source)
            z.write(files[0], 'model/m_python_derivations.json')
            z.write(files[1], 'model/' + os.path.relpath(files[1], generated))
    # another model's file, left by an earlier extraction under the same name
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'case_python_derivations.json').write_text('{"derivations": []}')
    model = OMEXArchiveParser(str(archive)).extract_model(str(out), 'case')
    if with_files:
        assert [os.path.relpath(f, out) for f in python_derivation_files(model)] == \
            ['case_python_derivations.json', os.path.join('derivations', 'C_T', 'capacitance.py')]
    else:
        with pytest.raises(CAInputError, match='case_python_derivations.json .*missing'):
            python_derivation_files(model)


def _omex(path, source, member):
    with zipfile.ZipFile(path, 'w') as z:
        z.write(source, member)
        z.writestr('model/simulation.json', '{}')
        z.writestr('model/m.sedml', '<sedML xmlns="http://sed-ml.org/sed-ml/level1/version4">'
                   f'<listOfModels><model id="m" source="{member}"/></listOfModels></sedML>')
    return str(path)


@pytest.mark.integration
def test_an_omex_model_outside_the_archive_takes_no_files_from_the_disk(generated, tmp_path,
                                                                        monkeypatch):
    # the model's member is ../../m.cellml, and derivation files of an m are on the disk
    # where that would be, seen from the folder the archive is unpacked in.
    import tempfile

    from libcuflynx.derivations.runtime import copy_python_derivations
    from libcuflynx.parsers.OMEXParsers import OMEXArchiveParser
    source = os.path.join(generated, f'{PREFIX}_flat.cellml')
    unpacked = tmp_path / 'a' / 'tmp'
    unpacked.mkdir(parents=True)
    copy_python_derivations(source, str(tmp_path / 'a' / 'm.cellml'))
    monkeypatch.setattr(tempfile, 'tempdir', str(unpacked))
    out = tmp_path / 'out'
    OMEXArchiveParser(_omex(tmp_path / 'm.omex', source, '../../m.cellml')).extract_model(
        str(out), 'case')
    assert not [f for f in os.listdir(out) if not f.endswith('.cellml')]


@pytest.mark.integration
def test_an_omex_archive_leaves_the_files_of_the_model_beside_it(generated, tmp_path):
    from libcuflynx.derivations.runtime import copy_python_derivations, python_derivation_files
    from libcuflynx.parsers.OMEXParsers import OMEXArchiveParser
    source = os.path.join(generated, f'{PREFIX}_flat.cellml')
    beside = str(tmp_path / 'y.cellml')
    shutil.copy(source, beside)
    files = copy_python_derivations(source, beside)
    OMEXArchiveParser(_omex(tmp_path / 'm.omex', source, 'model/m.cellml')).extract_model(
        str(tmp_path), 'y_flat')
    assert python_derivation_files(beside) == files


@pytest.mark.integration
def test_a_derivation_reading_a_computed_variable_is_told_to_be_a_module(tmp_path):
    from libcuflynx.errors import CAInputError
    derivations = copy.deepcopy(DERIVATIONS)
    derivations['derivations'][0]['inputs']['q'] = {'parameter': 'systemic_T/u'}
    resources, obs_path = _resources(tmp_path, derivations)
    with pytest.raises((CAInputError, SystemExit), match='write the equations as a module'):
        _generate(_config(resources, obs_path, tmp_path / 'generated'))


@pytest.mark.unit
def test_python_files_lists_the_modules_beside_a_function_that_it_imports(tmp_path):
    from libcuflynx.derivations.python_method import python_files
    (tmp_path / 'f.py').write_text('import os, sys\nimport numpy as np\nimport hlp\n'
                                   'def f(inputs, units):\n    from pkg.sub import g\n')
    (tmp_path / 'hlp.py').write_text('from deep import x\n')
    (tmp_path / 'deep.py').write_text('x = 1\n')
    (tmp_path / 'pkg' / 'inner').mkdir(parents=True)
    for name in ('__init__.py', 'sub.py', os.path.join('inner', 'more.py')):
        (tmp_path / 'pkg' / name).write_text('')
    (tmp_path / 'unused.py').write_text('')
    (tmp_path / 'broken.py').write_text('import hlp\ndef (')
    assert [os.path.relpath(f, tmp_path) for f in python_files(str(tmp_path / 'f.py'))] == [
        'f.py', 'hlp.py', os.path.join('pkg', '__init__.py'),
        os.path.join('pkg', 'inner', 'more.py'), os.path.join('pkg', 'sub.py'), 'deep.py']
    assert python_files(str(tmp_path / 'broken.py')) == [str(tmp_path / 'broken.py')]


@pytest.mark.unit
def test_python_files_takes_the_helper_python_would_import(tmp_path):
    '''A package with __init__.py before a module of its name, a module before a folder without
    one (a namespace package), as Python's import chooses.'''
    from libcuflynx.derivations.python_method import python_files
    (tmp_path / 'f.py').write_text('import both, mod_first, ns\n')
    for name in ('both', 'mod_first', 'ns'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'part.py').write_text('')
    (tmp_path / 'both' / '__init__.py').write_text('')
    (tmp_path / 'both.py').write_text('')
    (tmp_path / 'mod_first.py').write_text('')
    assert [os.path.relpath(f, tmp_path) for f in python_files(str(tmp_path / 'f.py'))] == [
        'f.py', os.path.join('both', '__init__.py'), os.path.join('both', 'part.py'),
        'mod_first.py', os.path.join('ns', 'part.py')]


HELPED = '''import ca1060_share
from ca1060_units import MMHG


def capacitance(inputs, units):
    return {"C": ca1060_share.k(inputs) * inputs["q"] / (inputs["P"] * MMHG)}
'''


@pytest.mark.integration
def test_a_copied_model_takes_the_modules_its_function_imports(tmp_path):
    '''#1060: a function that imports a helper beside it runs in a copy of the model whose
    original folder is gone.'''
    import sys
    from libcuflynx.derivations.runtime import copy_python_derivations
    from libcuflynx.solver_wrappers import get_simulation_helper
    resources, obs_path = _resources(tmp_path, {'derivations': [
        dict(DERIVATIONS['derivations'][0], python='derivations/helped.py:capacitance')]})
    (resources / 'derivations' / 'helped.py').write_text(HELPED)
    (resources / 'derivations' / 'ca1060_share.py').write_text(
        'def k(inputs):\n    return inputs["k"]\n')
    (resources / 'derivations' / 'ca1060_units').mkdir()
    (resources / 'derivations' / 'ca1060_units' / '__init__.py').write_text('MMHG = 133.32\n')
    generated = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    target = tmp_path / 'elsewhere' / 'uploaded.cellml'
    target.parent.mkdir()
    shutil.copyfile(os.path.join(generated, f'{PREFIX}_flat.cellml'), target)
    copies = copy_python_derivations(os.path.join(generated, f'{PREFIX}_flat.cellml'), target)
    assert sorted(os.path.relpath(f, target.parent) for f in copies[1:]) == [
        os.path.join('derivations', 'C_T', name) for name in
        ('ca1060_share.py', os.path.join('ca1060_units', '__init__.py'), 'helped.py')]
    shutil.rmtree(resources)
    shutil.rmtree(tmp_path / 'generated')
    for name in ('ca1060_share', 'ca1060_units'):
        sys.modules.pop(name, None)
    helper = get_simulation_helper(str(target), 'CVODE_myokit', model_type='cellml', dt=0.01,
                                   sim_time=0.1)
    helper.set_param_vals(['derivation_C_T/k'], [0.25])
    assert helper.python_derivations.values['C_T_systemic_T'] == pytest.approx(_c_t(k=0.25))
    # editing a module the function imports makes the steps that use the model stale
    from libcuflynx.calibration_workflow.runner import cellml_digest
    before = cellml_digest(str(target))
    with open(os.path.join(target.parent, 'derivations', 'C_T', 'ca1060_share.py'), 'a') as f:
        f.write('# edited\n')
    assert cellml_digest(str(target)) != before


def _two_helpers(tmp_path, where, path_line):
    '''Two derivation files a/f.py and b/f.py, each importing its own hlp_1180 (at the top, or
    inside the function); a's gives 2 k, b's 3 k.'''
    head = 'import os, sys\nsys.path.insert(0, os.path.dirname(__file__))\n' if path_line else ''
    body = {'top': ('import hlp_1180\n', ''), 'call': ('', '    import hlp_1180\n')}[where]
    files = {}
    for folder, factor in (('a', 2), ('b', 3)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'hlp_1180.py').write_text(f'def g(k):\n    return {factor} * k\n')
        (tmp_path / folder / 'f.py').write_text(
            head + body[0] + 'def f(inputs, units):\n' + body[1]
            + '    return {"y": hlp_1180.g(inputs["k"])}\n')
        files[folder] = str(tmp_path / folder / 'f.py')
    return files


@pytest.mark.unit
@pytest.mark.parametrize('path_line', [False, True], ids=['plain', 'sys_path_line'])
@pytest.mark.parametrize('where', ['top', 'call'])
def test_each_derivation_file_runs_its_own_helper(tmp_path, where, path_line):
    '''#1060: two derivation files' helpers of one name never share a module, whichever loads
    first, for an import at the top or at call time, with or without the file's own sys.path
    line; loading leaves sys.path and sys.modules as they were.'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    files = _two_helpers(tmp_path, where, path_line)
    path = list(sys.path)
    for order in (('a', 'b'), ('b', 'a')):
        funcs = {x: derivation_function(f'{os.path.basename(files[x])}:f',
                                        os.path.dirname(files[x])) for x in order}
        for _ in range(2):
            assert funcs['a']({'k': 1.0}, {}) == {'y': 2.0}
            assert funcs['b']({'k': 1.0}, {}) == {'y': 3.0}
    assert 'hlp_1180' not in sys.modules
    if not path_line:
        assert sys.path == path
    sys.path[:] = path


@pytest.mark.unit
def test_an_edited_helper_is_read_again_when_the_file_loads(tmp_path):
    from libcuflynx.derivations.python_method import derivation_function
    files = _two_helpers(tmp_path, 'top', False)
    assert derivation_function('f.py:f', str(tmp_path / 'a'))({'k': 1.0}, {}) == {'y': 2.0}
    (tmp_path / 'a' / 'hlp_1180.py').write_text('def g(k):\n    return 5 * k\n')
    assert derivation_function('f.py:f', str(tmp_path / 'a'))({'k': 1.0}, {}) == {'y': 5.0}
    assert files


@pytest.mark.unit
def test_a_helper_named_as_an_installed_module_is_refused(tmp_path):
    from libcuflynx.derivations.python_method import DerivationFunctionError, derivation_function
    (tmp_path / 'f.py').write_text('import colorsys\ndef f(inputs, units):\n    return {}\n')
    (tmp_path / 'colorsys.py').write_text('')
    with pytest.raises(DerivationFunctionError, match="colorsys.py, whose name 'colorsys' is also"):
        derivation_function('f.py:f', str(tmp_path))


@pytest.mark.unit
@pytest.mark.parametrize('encoding, prefix', [
    ('utf-8-sig', ''), ('latin-1', '# -*- coding: latin-1 -*-\n# Größe\n')])
def test_python_files_reads_a_file_in_its_declared_encoding(tmp_path, encoding, prefix):
    from libcuflynx.derivations.python_method import python_files
    (tmp_path / 'f.py').write_bytes((prefix + 'import hlp\n').encode(encoding))
    (tmp_path / 'hlp.py').write_text('')
    assert [os.path.basename(f) for f in python_files(str(tmp_path / 'f.py'))] == ['f.py', 'hlp.py']


@pytest.mark.unit
def test_python_files_takes_a_packages_data_files(tmp_path):
    from libcuflynx.derivations.python_method import python_files
    (tmp_path / 'f.py').write_text('import pkg\n')
    (tmp_path / 'pkg' / '__pycache__').mkdir(parents=True)
    for name in ('__init__.py', 'one.txt', os.path.join('__pycache__', 'x.pyc')):
        (tmp_path / 'pkg' / name).write_text('')
    assert [os.path.relpath(f, tmp_path) for f in python_files(str(tmp_path / 'f.py'))] == [
        'f.py', os.path.join('pkg', '__init__.py'), os.path.join('pkg', 'one.txt')]


@pytest.mark.unit
def test_a_copy_runs_its_own_helper_in_a_fresh_process(tmp_path):
    '''The copy of b/ under a/'s folder name: a fresh process loading both gets each its own.'''
    import subprocess
    import sys
    files = _two_helpers(tmp_path, 'call', False)
    shutil.copytree(tmp_path / 'b', tmp_path / 'copy')
    (tmp_path / 'copy' / 'hlp_1180.py').write_text('def g(k):\n    return 7 * k\n')
    script = ('import sys\nfrom libcuflynx.derivations.python_method import derivation_function\n'
              'for d in sys.argv[1:]:\n'
              '    print(derivation_function("f.py:f", d)({"k": 1.0}, {})["y"])\n')
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
    out = subprocess.run([sys.executable, '-c', script, os.path.dirname(files['b']),
                          str(tmp_path / 'copy'), os.path.dirname(files['b'])],
                         capture_output=True, text=True,
                         env=dict(launcher_environment(os.environ), PYTHONPATH=src),
                         check=True).stdout
    assert out.split() == ['3.0', '7.0', '3.0']


@pytest.mark.integration
@pytest.mark.parametrize('case', ['unchanged', 'renamed', 'source in the copy'])
def test_generating_again_keeps_every_file_in_the_copies_folder(tmp_path, case):
    '''#1060: generation deletes nothing: a user's files in a copied helper package, and the
    copies of a renamed derivation (also when it runs from them), stay.'''
    resources, obs_path = _resources(tmp_path, {'derivations': [
        dict(DERIVATIONS['derivations'][0], python='derivations/helped.py:capacitance')]})
    folder = resources / 'derivations'
    (folder / 'helped.py').write_text(HELPED)
    (folder / 'ca1060_share').mkdir()
    (folder / 'ca1060_share' / '__init__.py').write_text(
        'def k(inputs):\n    return inputs["k"]\n')
    (folder / 'ca1060_units.py').write_text('MMHG = 133.32\n')
    config = _config(resources, obs_path, tmp_path / 'generated')
    copies = os.path.join(_generate(config), 'derivations')
    package = os.path.join(copies, 'C_T', 'ca1060_share')
    os.makedirs(os.path.join(package, 'sub'))
    for name in ('my_notes.txt', 'my_extra.py', os.path.join('sub', 'table.csv')):
        open(os.path.join(package, name), 'w').close()
    if case != 'unchanged':
        path = next(resources.glob('*derivations.json'))
        doc = json.loads(path.read_text())
        doc['derivations'][0]['name'] = 'C_T2'
        if case == 'source in the copy':
            doc['derivations'][0]['python'] = os.path.relpath(
                os.path.join(copies, 'C_T', 'helped.py'), str(resources)) + ':capacitance'
        path.write_text(json.dumps(doc))
    listed = lambda: {os.path.relpath(os.path.join(r, f), copies)
                      for r, _, names in os.walk(copies) for f in names}
    before = listed()
    _generate(config)
    assert before <= listed()


@pytest.mark.integration
def test_a_leftover_copy_that_would_take_a_helpers_place_is_refused(tmp_path):
    '''#1060: a helper package that became a module leaves the old package in the copies, which
    the copy would import instead: generating again stops, naming it.'''
    resources, obs_path = _resources(tmp_path, {'derivations': [
        dict(DERIVATIONS['derivations'][0], python='derivations/helped.py:capacitance')]})
    folder = resources / 'derivations'
    (folder / 'helped.py').write_text(HELPED)
    (folder / 'ca1060_share').mkdir()
    (folder / 'ca1060_share' / '__init__.py').write_text(
        'def k(inputs):\n    return 10 * inputs["k"]\n')
    (folder / 'ca1060_units.py').write_text('MMHG = 133.32\n')
    config = _config(resources, obs_path, tmp_path / 'generated')
    generated = _generate(config)
    shutil.rmtree(folder / 'ca1060_share')
    (folder / 'ca1060_share.py').write_text('def k(inputs):\n    return inputs["k"]\n')
    leftover = os.path.join(generated, 'derivations', 'C_T', 'ca1060_share')
    from libcuflynx.derivations.python_method import DerivationFunctionError
    with pytest.raises(DerivationFunctionError,
                       match=re.escape(leftover) + ' is left over.*remove it'):
        _generate(config)


OFF_PATH = '''import os, sys
d = os.path.dirname(os.path.abspath(__file__))
if d not in sys.path:
    sys.path.insert(0, d)
import hlp_1180p
sys.path.remove(d)


def f(inputs, units):
    if d in sys.path:
        sys.path.remove(d)
    import hlp_1180p
    if inputs["k"] < 0:
        raise ValueError("negative k")
    return {"y": hlp_1180p.g(inputs["k"])}
'''


@pytest.mark.unit
def test_sys_path_and_modules_come_back_whatever_the_file_did(tmp_path):
    '''#1060: a file that takes its folder off sys.path itself, at its top and in its function,
    runs; after loading, a call, and a call that raises, sys.path is as it was and another module
    of the helper's name is back.'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    (tmp_path / 'f.py').write_text(OFF_PATH)
    (tmp_path / 'hlp_1180p.py').write_text('def g(k):\n    return 3 * k\n')
    path, other = list(sys.path), SimpleNamespace()
    sys.modules['hlp_1180p'] = other
    try:
        func = derivation_function('f.py:f', str(tmp_path))
        assert sys.path == path and sys.modules['hlp_1180p'] is other
        assert func({'k': 2.0}, {})['y'] == 6.0
        assert sys.path == path and sys.modules['hlp_1180p'] is other
        with pytest.raises(ValueError, match='negative k'):
            func({'k': -1.0}, {})
        assert sys.path == path and sys.modules['hlp_1180p'] is other
    finally:
        sys.modules.pop('hlp_1180p', None)


@pytest.mark.unit
def test_threads_calling_two_files_same_named_helpers_keep_them_apart(tmp_path):
    '''#1060: two files whose same-named helper is imported inside the function, called from
    several threads at once, each run their own helper, and still do after.'''
    import threading
    from libcuflynx.derivations.python_method import derivation_function
    funcs = {}
    for value in (1, 2):
        folder = tmp_path / str(value)
        folder.mkdir()
        (folder / 'f.py').write_text(
            'import time\n\n\ndef f(inputs, units):\n    import hlp_1180t\n'
            '    time.sleep(0.0005)\n    import hlp_1180t as again\n'
            '    return {"y": hlp_1180t.V + 10 * again.V}\n')
        (folder / 'hlp_1180t.py').write_text(f'V = {value}\n')
        funcs[value] = derivation_function('f.py:f', str(folder))
    wrong = []

    def run(value):
        for _ in range(40):
            y = funcs[value]({'k': 1.0}, {})['y']
            if y != 11 * value:
                wrong.append((value, y))
    threads = [threading.Thread(target=run, args=(1 + i % 2,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong, wrong[:5]
    assert [funcs[v]({'k': 1.0}, {})['y'] for v in (1, 2)] == [11, 22]


@pytest.mark.integration
def test_a_leftover_in_a_copys_folder_is_refused_before_copying(tmp_path):
    '''#1060: a model copied again into the same folder (a workflow step run again) after its
    helper package became a module stops, naming the old package, and copies nothing.'''
    from libcuflynx.derivations.python_method import DerivationFunctionError
    from libcuflynx.derivations.runtime import copy_python_derivations
    resources, obs_path = _resources(tmp_path, {'derivations': [
        dict(DERIVATIONS['derivations'][0], python='derivations/helped.py:capacitance')]})
    folder = resources / 'derivations'
    (folder / 'helped.py').write_text(HELPED)
    (folder / 'ca1060_share').mkdir()
    (folder / 'ca1060_share' / '__init__.py').write_text(
        'def k(inputs):\n    return 10 * inputs["k"]\n')
    (folder / 'ca1060_units.py').write_text('MMHG = 133.32\n')
    config = _config(resources, obs_path, tmp_path / 'generated')
    model = os.path.join(_generate(config), f'{PREFIX}_flat.cellml')
    out = tmp_path / 'out'
    out.mkdir()
    copy_python_derivations(model, str(out / 'fit.cellml'))
    shutil.rmtree(folder / 'ca1060_share')
    shutil.rmtree(os.path.join(os.path.dirname(model), 'derivations', 'C_T', 'ca1060_share'))
    (folder / 'ca1060_share.py').write_text('def k(inputs):\n    return inputs["k"]\n')
    _generate(config)
    before = sorted(str(p) for p in out.rglob('*'))
    leftover = os.path.join(str(out), 'derivations', 'C_T', 'ca1060_share')
    with pytest.raises(DerivationFunctionError,
                       match=re.escape(leftover) + ' is left over.*remove it'):
        copy_python_derivations(model, str(out / 'fit.cellml'))
    assert sorted(str(p) for p in out.rglob('*')) == before


@pytest.mark.unit
def test_a_plain_folder_named_as_an_installed_module_is_not_a_helper(tmp_path):
    '''#1060: Python takes a folder without __init__.py only when no module of its name is
    installed, so ``numpy/`` holding a data file beside ``import numpy`` is neither refused nor
    copied, in the original or in a copy's folder.'''
    from libcuflynx.derivations.python_method import (check_copied_helpers,
                                                      derivation_function, python_files)
    for where in ('m', 'copy'):
        (tmp_path / where / 'numpy').mkdir(parents=True)
        (tmp_path / where / 'numpy' / 'out.csv').write_text('1\n')
    (tmp_path / 'm' / 'd.py').write_text(
        'import numpy as np\n\n\ndef f(inputs, units):\n    return {"y": float(np.sum([1, 2]))}\n')
    files = python_files(str(tmp_path / 'm' / 'd.py'))
    assert files == [str(tmp_path / 'm' / 'd.py')]
    assert derivation_function('d.py:f', str(tmp_path / 'm'))({}, {})['y'] == 3.0
    check_copied_helpers(files, str(tmp_path / 'copy'))


@pytest.mark.unit
@pytest.mark.parametrize('helper', ['colorsys.py', 'colorsys/__init__.py'])
def test_a_module_or_package_named_as_an_installed_module_is_refused(tmp_path, helper):
    from libcuflynx.derivations.python_method import DerivationFunctionError, derivation_function
    (tmp_path / helper).parent.mkdir(exist_ok=True)
    (tmp_path / helper).write_text('X = 1\n')
    (tmp_path / 'd.py').write_text('import colorsys\n\n\ndef f(inputs, units):\n'
                                   '    return {"y": colorsys.X}\n')
    with pytest.raises(DerivationFunctionError, match="whose name 'colorsys' is also"):
        derivation_function('d.py:f', str(tmp_path))


@pytest.mark.unit
@pytest.mark.parametrize('helper', [False, True], ids=['no_helper', 'helper'])
@pytest.mark.parametrize('where', ['lib_beside', 'elsewhere'])
def test_a_folder_the_file_adds_to_sys_path_is_there_on_every_call(tmp_path, where, helper):
    '''#1180: a file that puts a folder on sys.path at its top and imports from it inside its
    function runs, with or without helpers; the folder is not left on sys.path for others.'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    shared = tmp_path / 'f' / 'lib' if where == 'lib_beside' else tmp_path / 'shared'
    shared.mkdir(parents=True)
    (tmp_path / 'f').mkdir(exist_ok=True)
    name = f'shared_1180_{where}_{helper}'
    (shared / f'{name}.py').write_text('def g(k):\n    return 7 * k\n')
    head = (f'import sys\nsys.path.insert(0, {str(shared)!r})\n'
            + ('import hlp_1180s\n' if helper else ''))
    (tmp_path / 'f' / 'hlp_1180s.py').write_text('X = 1\n')
    (tmp_path / 'f' / 'f.py').write_text(
        head + f'def f(inputs, units):\n    import {name}\n    return {{"y": {name}.g(inputs["k"])}}\n')
    path = list(sys.path)
    try:
        func = derivation_function('f.py:f', str(tmp_path / 'f'))
        assert sys.path == path
        for _ in range(2):
            assert func({'k': 1.0}, {}) == {'y': 7.0}
            assert sys.path == path
    finally:
        sys.modules.pop(name, None)
        sys.path[:] = path



@pytest.mark.unit
@pytest.mark.parametrize('imp', ['top', 'call'])
@pytest.mark.parametrize('how', ['insert_1', 'insert_0_already_behind'])
def test_a_folder_the_file_adds_keeps_its_place_on_sys_path(tmp_path, how, imp):
    '''#1180: a folder the file puts on sys.path keeps the place it put it on every call, ahead
    of another folder on sys.path with a module of the same name: ``insert(1, X)``, and
    ``insert(0, X)`` with X already on sys.path behind that folder.'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    lib, other, own = tmp_path / 'lib', tmp_path / 'other', tmp_path / 'f'
    name = f'shadow_1180_{how}_{imp}'
    for folder, value in ((lib, 7), (other, 70)):
        folder.mkdir()
        (folder / f'{name}.py').write_text(f'V = {value}\n')
    own.mkdir()
    index = 1 if how == 'insert_1' else 0
    top = f'import sys\nsys.path.insert({index}, {str(lib)!r})\n' + (
        f'import {name}\n' if imp == 'top' else '')
    body = '' if imp == 'top' else f'    import {name}\n'
    (own / 'f.py').write_text(top + f'def f(inputs, units):\n{body}    return {{"y": float({name}.V)}}\n')
    path = list(sys.path)
    try:
        sys.path.insert(0, str(other))
        if how != 'insert_1':
            sys.path.append(str(lib))
        before = list(sys.path)
        func = derivation_function('f.py:f', str(own))
        for _ in range(2):
            sys.modules.pop(name, None)
            assert func({}, {}) == {'y': 7.0}
            assert sys.path == before
    finally:
        sys.modules.pop(name, None)
        sys.path[:] = path


@pytest.mark.unit
def test_a_file_called_from_another_files_function_keeps_none_of_its_path(tmp_path):
    '''#1180: a file whose function changes sys.path, called from another file's function, keeps
    sys.path as it left it without the folders the calling file's scope put there: called alone
    after, the caller's folder (first on sys.path for its calls, as it has a helper) is not on
    sys.path.'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    outer, inner, lib = tmp_path / 'outer', tmp_path / 'inner', tmp_path / 'lib'
    for folder in (outer, inner, lib):
        folder.mkdir()
    for folder, helper in ((outer, 'hlp_1180o'), (inner, 'hlp_1180n')):
        (folder / f'{helper}.py').write_text('X = 1\n')
    (inner / 'i.py').write_text(
        f'import sys\nimport hlp_1180n\n\n\ndef f(inputs, units):\n'
        f'    if {str(lib)!r} not in sys.path:\n        sys.path.insert(0, {str(lib)!r})\n'
        f'    return {{"y": float({str(outer)!r} in sys.path)}}\n')
    (outer / 'o.py').write_text('import hlp_1180o\n\n\ndef f(inputs, units):\n'
                                '    return inputs["inner"]({}, units)\n')
    path = list(sys.path)
    try:
        inner_f = derivation_function('i.py:f', str(inner))
        assert derivation_function('o.py:f', str(outer))({'inner': inner_f}, {}) == {'y': 1.0}
        assert inner_f({}, {}) == {'y': 0.0}
        assert sys.path == path
    finally:
        sys.path[:] = path


@pytest.mark.unit
def test_a_function_that_adds_to_sys_path_on_each_call_does_not_grow_it(tmp_path):
    '''#1180: a function of a file with a helper that runs ``sys.path.insert(0, X)`` on each call
    sees sys.path the same length on every call (it kept a duplicate a call, slowing each one).'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    lib, own = tmp_path / 'lib', tmp_path / 'f'
    lib.mkdir(), own.mkdir()
    (own / 'hlp_1180g.py').write_text('X = 1\n')
    (own / 'f.py').write_text(f'import sys\nimport hlp_1180g\n\n\ndef f(inputs, units):\n'
                              f'    sys.path.insert(0, {str(lib)!r})\n'
                              f'    return {{"y": float(len(sys.path))}}\n')
    path = list(sys.path)
    try:
        func = derivation_function('f.py:f', str(own))
        lengths = [func({}, {})['y'] for _ in range(20)]
        assert len(set(lengths[1:])) == 1 and sys.path == path
    finally:
        sys.path[:] = path


@pytest.mark.unit
def test_a_file_loaded_by_another_keeps_the_folder_both_add(tmp_path):
    '''#1180: file A adds a folder and loads file B at its top, B adding the same folder; B's
    function, importing from it inside the function, runs called directly after.'''
    import sys
    from libcuflynx.derivations.python_method import derivation_function
    lib, a, b = tmp_path / 'lib', tmp_path / 'a', tmp_path / 'b'
    for folder in (lib, a, b):
        folder.mkdir()
    (lib / 'shared_1180n.py').write_text('def g(k):\n    return 7 * k\n')
    add = f'import sys\nsys.path.insert(0, {str(lib)!r})\n'
    (b / 'b.py').write_text(add + 'def f(inputs, units):\n    import shared_1180n\n'
                                  '    return {"y": shared_1180n.g(inputs["k"])}\n')
    (a / 'a.py').write_text(
        'from libcuflynx.derivations.python_method import derivation_function\n' + add
        + f'B = derivation_function("b.py:f", {str(b)!r})\n\n\n'
        'def f(inputs, units):\n    return B(inputs, units)\n')
    path = list(sys.path)
    try:
        func_a = derivation_function('a.py:f', str(a))
        assert func_a({'k': 1.0}, {}) == {'y': 7.0}
        func_b = getattr(func_a, '__wrapped__', func_a).__globals__['B']
        sys.modules.pop('shared_1180n', None)
        assert func_b({'k': 1.0}, {}) == {'y': 7.0}
        assert sys.path == path
    finally:
        sys.modules.pop('shared_1180n', None)
        sys.path[:] = path

def _copy_function(files, copy):
    '''Copy a function's files (python_files) into the folder ``copy``, as generation does,
    after checking the copy.'''
    from libcuflynx.derivations.python_method import check_copied_helpers
    check_copied_helpers(files, str(copy))
    for f in files:
        target = os.path.join(copy, os.path.relpath(f, os.path.dirname(files[0])))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(f, target)


INNER = {  # case: (files before, files after, the leftover the copy keeps, or None)
    'sub_pkg_to_mod': ({'m/__init__.py': 'def g(k):\n    return 10 * k\n'},
                       {'m.py': 'def g(k):\n    return k\n'}, 'm'),
    'deep': ({'a/__init__.py': '', 'a/m/__init__.py': 'def g(k):\n    return 10 * k\n'},
             {'a/__init__.py': '', 'a/m.py': 'def g(k):\n    return k\n'}, os.path.join('a', 'm')),
    'optional_gone': ({'fast.py': 'def g(k):\n    return 10 * k\n'}, {}, 'fast.py'),
    'mod_to_sub_pkg': ({'m.py': 'def g(k):\n    return 10 * k\n'},
                       {'m/__init__.py': 'def g(k):\n    return k\n'}, None),
}
INIT = {'sub_pkg_to_mod': 'from .m import g\n', 'deep': 'from .a.m import g\n',
        'mod_to_sub_pkg': 'from .m import g\n',
        'optional_gone': 'try:\n    from .fast import g\nexcept ImportError:\n'
                         '    def g(k):\n        return k\n'}


@pytest.mark.unit
@pytest.mark.parametrize('case', INNER)
def test_a_leftover_inside_a_helper_package_is_refused(tmp_path, case):
    '''#1180: a module inside a helper package that changed kind (package to module), or was
    deleted, leaves its old copy, which the copy would import: copying again stops, naming it.
    A change the copy imports right (module to package) gives the new value.'''
    import sys
    from libcuflynx.derivations.python_method import (DerivationFunctionError, derivation_function,
                                                      python_files)
    source, copy = tmp_path / 'src', tmp_path / 'copy'
    before, after, leftover = INNER[case]
    for files in (before, after):
        if source.exists():
            shutil.rmtree(source)
        (source / 'hlp_1180i').mkdir(parents=True)
        (source / 'f.py').write_text('import hlp_1180i\n\n\ndef f(inputs, units):\n'
                                     '    return {"y": hlp_1180i.g(inputs["k"])}\n')
        (source / 'hlp_1180i' / '__init__.py').write_text(INIT[case])
        for rel, text in files.items():
            (source / 'hlp_1180i' / rel).parent.mkdir(parents=True, exist_ok=True)
            (source / 'hlp_1180i' / rel).write_text(text)
        if files is before:
            _copy_function(python_files(str(source / 'f.py')), copy)
    assert derivation_function('f.py:f', str(source))({'k': 1.0}, {}) == {'y': 1.0}
    if leftover is None:
        _copy_function(python_files(str(source / 'f.py')), copy)
        assert derivation_function('f.py:f', str(copy))({'k': 1.0}, {}) == {'y': 1.0}
    else:
        with pytest.raises(DerivationFunctionError, match=re.escape(
                os.path.join(str(copy), 'hlp_1180i', leftover)) + ' is left over.*remove it'):
            _copy_function(python_files(str(source / 'f.py')), copy)
    assert not any(n.startswith('hlp_1180i') for n in sys.modules)


@pytest.mark.unit
def test_a_refused_derivation_copy_leaves_every_copy_as_it_was(tmp_path):
    '''#1180: with two python derivations, a leftover in the second's copy stops generation
    before the first's copy is written.'''
    from libcuflynx.derivations.embed import EmbeddingPlan
    from libcuflynx.derivations.python_method import DerivationFunctionError, python_files
    plans = []
    for n in 'ab':
        (tmp_path / 'src' / n).mkdir(parents=True)
        (tmp_path / 'src' / n / 'f.py').write_text('import hlp_1180w\n# new\n')
        (tmp_path / 'src' / n / 'hlp_1180w.py').write_text('V = 2\n')
        (tmp_path / 'gen' / 'derivations' / n).mkdir(parents=True)
        (tmp_path / 'gen' / 'derivations' / n / 'f.py').write_text('import hlp_1180w\n# old\n')
        plans.append(SimpleNamespace(
            derivation=SimpleNamespace(files=lambda n=n: python_files(str(tmp_path / 'src' / n / 'f.py'))),
            folder=n, entry=None,
            runtime_entry=lambda n=n: {'name': n, 'python': f'derivations/{n}/f.py:f'}))
    (tmp_path / 'gen' / 'derivations' / 'b' / 'hlp_1180w').mkdir()
    (tmp_path / 'gen' / 'derivations' / 'b' / 'hlp_1180w' / '__init__.py').write_text('V = 1\n')
    with pytest.raises(DerivationFunctionError, match='left over'):
        EmbeddingPlan.write_generated(SimpleNamespace(embedded=[], python=plans),
                                      str(tmp_path / 'gen'), 'm')
    assert (tmp_path / 'gen' / 'derivations' / 'a' / 'f.py').read_text().endswith('# old\n')
    assert not (tmp_path / 'gen' / 'derivations' / 'a' / 'hlp_1180w.py').exists()
