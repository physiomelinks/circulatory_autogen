"""A calibration workflow of a CellML model with python derivations, and every copy the package
makes of such a model, run the derivations (#1055).

The toy model's x obeys dx/dt = 1 - x/tau with x(0) = 1; ``f.py`` gives tau = k q (q = 2), and the
file itself stores tau = 2. The obs_data's mean of x over 1 s is the one of k = 3.
"""
import json
import os
import shutil

import numpy as np
import pytest

from derivation_toy import BACKENDS, DIMENSIONLESS, toy_model
from libcuflynx.calibration_workflow import (load_workflow, pack_workflow,
                                             run_calibration_workflow)
from libcuflynx.calibration_workflow.generate import generate_cellml
from libcuflynx.calibration_workflow.spec import CellMLModel
from libcuflynx.derivations.runtime import derived_model_values, python_derivation_files
from libcuflynx.protocol_runners import ProtocolRunner

pytestmark = [pytest.mark.integration, pytest.mark.solver]

MODEL_TYPES = {'cellml': 'myokit', 'python': 'solve_ivp', 'casadi_python': 'casadi'}


def x_end(tau):
    return tau + (1 - tau) * np.exp(-1 / tau)


X_MEAN = 6 - 5 * 6 * (1 - np.exp(-1 / 6))   # tau = 6


def run(path, backend='myokit', **values):
    """x after 1 s of the model at ``path``, its parameters set to ``values`` (``drv__k=3``)."""
    solver, model_type, solver_info = BACKENDS[backend]
    runner = ProtocolRunner(str(path), solver=solver, model_type=model_type, inp_data_dict={
        'dt': 0.01, 'solver_info': {'solver': solver, **solver_info}})
    names = [name.replace('__', '/') for name in values]
    _, results, _ = runner.run_protocols(
        protocol_info={'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}},
        id_param_names=[[n] for n in names] or None, id_param_vals=list(values.values()) or None,
        result_variables=[['cell/x']])
    return float(np.ravel(np.asarray(results[0][0], dtype=float))[-1])


def write(path, document):
    with open(path, 'w') as f:
        json.dump(document, f)
    return str(path)


@pytest.fixture
def model(tmp_path):
    folder = tmp_path / 'model'
    folder.mkdir()
    return toy_model(folder, 'myokit', coupled=False)


@pytest.fixture
def workflow(model):
    """The workflow file: ``fit`` calibrates k."""
    folder = os.path.dirname(model)
    write(os.path.join(folder, 'obs.json'), {
        'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}},
        'data_items': [{'data_item_name': 'x_mean', 'data_type': 'constant', 'operation': 'mean',
                        'operands': ['cell/x'], 'unit': DIMENSIONLESS, 'weight': 1.0,
                        'value': X_MEAN, 'std': 0.1, 'experiment_idx': 0, 'subexperiment_idx': 0,
                        'plot_type': 'horizontal'}]})
    write(os.path.join(folder, 'params.json'), {'version': 1, 'params': [
        {'targets': ['drv/k'], 'min': 0.5, 'max': 10.0, 'name_for_plotting': 'k'}]})
    target = {'cellml_model_path': 'toy.cellml'}
    return write(os.path.join(folder, 'workflow.json'), {
        'schema_version': 1, 'workflow_name': 'toy', 'target': target,
        'settings': {'dt': 0.01, 'param_id_method': 'CMA-ES', 'solver_info': {'MaximumStep': 0.01},
                     'optimiser_options': {'num_calls_to_function': 150, 'max_patience': 40,
                                           'seed': 1, 'cost_type': 'gaussian_MLE'}},
        'steps': [{'id': 'fit', 'model': target, 'obs_data': 'obs.json',
                   'params_for_id': 'params.json'}]})


def fitted_k(result):
    k, = [r['value'] for r in result['merged_parameters'] if r.get('origin') != 'derived']
    return k


def add_step(workflow, **step):
    with open(workflow) as f:
        raw = json.load(f)
    raw['steps'].append(step)
    write(workflow, raw)


def test_a_workflow_its_pack_and_its_stored_inputs_run_the_derivations(workflow, tmp_path):
    out = str(tmp_path / 'out')
    result = run_calibration_workflow(workflow, output_dir=out, write_calibrated=True)
    assert fitted_k(result) == pytest.approx(3.0, rel=1e-2)
    # the target with the fitted values, and the calibrated CellML, run at tau = k q
    for path in (result['target_model']['model_path'], result['calibrated_model_file']):
        assert run(path) == pytest.approx(x_end(6.0), rel=1e-2)
        assert run(path, drv__k=2.0) == pytest.approx(x_end(4.0), rel=1e-3)
    # each copy of the inputs runs without the folder they came from
    packed = pack_workflow(workflow, str(tmp_path / 'pack'))['workflow']
    stored, = [os.path.join(folder, name) for folder, _, names in os.walk(
        os.path.join(out, 'inputs', 'workflows')) for name in names if 'workflow' in name]
    shutil.move(os.path.dirname(workflow), str(tmp_path / 'moved'))
    for i, copy in enumerate((packed, stored)):
        again = run_calibration_workflow(copy, output_dir=str(tmp_path / f'again{i}'))
        assert fitted_k(again) == pytest.approx(fitted_k(result), rel=1e-9)


def test_a_sensitivity_step_runs_the_derivations(workflow, tmp_path):
    with open(workflow) as f:
        raw = json.load(f)
    raw['steps'][0].update(kind='sensitivity', settings={
        'sa_options': {'method': 'local', 'sample_type': 'local'}})
    result = run_calibration_workflow(write(workflow, raw), output_dir=str(tmp_path / 'out'))
    assert result['complete']
    with open(tmp_path / 'out' / 'fit' / 'sensitivity' / 'local_sensitivity_signed.csv') as f:
        value = float(f.read().split(',')[-1])
    assert value == pytest.approx(0.2, rel=0.05)   # k acts only through the derivation


@pytest.mark.parametrize('model_type', MODEL_TYPES)
def test_every_model_type_runs_the_derivations(model, tmp_path, model_type):
    if model_type == 'casadi_python':
        pytest.importorskip('casadi')
    generated = generate_cellml(CellMLModel(model, None), str(tmp_path / 'gen'), 'step', [
        {'variable_name': 'drv/k', 'value': '3.0', 'units': DIMENSIONLESS,
         'data_reference': 'a test'}], model_type)
    assert run(generated['model_path'], MODEL_TYPES[model_type]) == pytest.approx(
        x_end(6.0), rel=1e-3)


@pytest.mark.parametrize('origin, tau', [(None, 5.0), ('set_by_hand', 5.0), ('derived', 2.0)])
def test_a_value_a_step_calibrated_or_set_is_not_derived_again(model, tmp_path, origin, tau):
    """tau is the derivation's output: only a value it derived itself is derived again."""
    row = {'variable_name': 'cell/tau', 'value': '5.0', 'units': DIMENSIONLESS,
           'data_reference': 'a test', **({'origin': origin} if origin else {})}
    generated = generate_cellml(CellMLModel(model, None), str(tmp_path / 'gen'), 'step', [row])
    assert run(generated['model_path']) == pytest.approx(x_end(tau), rel=1e-3)


def test_a_set_step_of_a_derived_parameter_reaches_the_target(workflow, tmp_path):
    add_step(workflow, id='hand', kind='set', set=[
        {'parameter': 'cell/tau', 'value': 5.0, 'reason': 'a test'}])
    result = run_calibration_workflow(workflow, output_dir=str(tmp_path / 'out'),
                                      write_calibrated=True)
    for path in (result['target_model']['model_path'], result['calibrated_model_file']):
        assert run(path) == pytest.approx(x_end(5.0), rel=1e-3)


def test_a_derived_value_listed_for_the_target_is_the_targets(workflow, tmp_path):
    """The second step fits x_init with k at the model's 1, so its own tau is 2; the target has
    the first step's k."""
    folder = os.path.dirname(workflow)
    with open(os.path.join(folder, 'params.json')) as f:
        params = json.load(f)
    params['params'][0].update(targets=['cell/x_init'], name_for_plotting='x0')
    write(os.path.join(folder, 'params_x0.json'), params)
    add_step(workflow, id='fit_x0', model={'cellml_model_path': 'toy.cellml'},
             obs_data='obs.json', params_for_id='params_x0.json')
    result = run_calibration_workflow(workflow, output_dir=str(tmp_path / 'out'),
                                      write_calibrated=True)
    merged = {r['host_name']: r['value'] for r in result['merged_parameters']}
    assert merged['drv/k'] == pytest.approx(3.0, rel=1e-2)
    assert merged['cell/tau'] == pytest.approx(2 * merged['drv/k'], rel=1e-9)
    for path in (result['target_model']['parameters_path'], result['calibrated_parameters_file']):
        with open(path) as f:
            assert json.load(f)['cell']['tau']['value'] == pytest.approx(merged['cell/tau'])


def test_an_edited_function_makes_the_steps_stale(model):
    from libcuflynx.calibration_workflow.runner import cellml_digest
    before = cellml_digest(model)
    with open(os.path.join(os.path.dirname(model), 'f.py'), 'a') as f:
        f.write('\n# edited\n')
    assert cellml_digest(model) != before


def test_a_stored_model_and_a_pipeline_bundle_have_the_derivations(model, tmp_path):
    from libcuflynx.scripts.generate_pipeline_script import write_pipeline_bundle
    from libcuflynx.utilities.cuflynx_study import store_input
    work, bundle = tmp_path / 'work', tmp_path / 'bundle'
    work.mkdir()
    written = write_pipeline_bundle({'file_prefix': 'study', 'model_path': model,
                                     'model_type': 'python'}, str(bundle))
    folder = 'generated_models/study/'
    assert {folder + 'toy_python_derivations.json', folder + 'study_python_derivations.json',
            folder + 'f.py'} <= set(written)
    stored = str(work / store_input(str(work), 'model', model))
    for copy in (stored, str(bundle / folder / 'toy.cellml')):
        assert len(python_derivation_files(copy)) == 2
        assert run(copy, drv__k=3.0) == pytest.approx(x_end(6.0), rel=1e-3)


@pytest.mark.parametrize('hoisted, k, q, tau', [(False, 'drv/k', 'drv/q', 'cell/tau'), (
    True, 'parameters/k_drv', 'parameters/q_drv', 'parameters/tau_cell')])
def test_derived_model_values_takes_the_names_of_the_model(tmp_path, hoisted, k, q, tau):
    path = toy_model(tmp_path, 'myokit', coupled=False, hoisted=hoisted)
    values = {k: 3.0, q: 2.0, tau: 2.0}
    assert derived_model_values(path, values) == {tau: 6.0}
    assert derived_model_values(path, values, keep=[tau]) == {}
    assert derived_model_values(path, {k: 3.0, tau: 2.0}) == {}


K_AND_TAU = [{'targets': ['drv/k'], 'min': 0.5, 'max': 10.0, 'name_for_plotting': 'k'},
             {'targets': ['cell/tau'], 'min': 0.5, 'max': 20.0, 'name_for_plotting': 'tau'}]
K_SCALE = {'name': 'k_scale', 'modifies': ['drv/k'], 'modifier': 'scale', 'min': 0.1,
           'max': 10.0, 'name_for_plotting': 'k_scale'}


@pytest.mark.parametrize('route', ['files', 'set_params_for_id'])
@pytest.mark.parametrize('entries, refused', [
    (K_AND_TAU, True), ([K_SCALE, K_AND_TAU[1]], True),
    (K_AND_TAU[:1], False), (K_AND_TAU[1:], False)], ids=['k+tau', 'k modifier+tau', 'k', 'tau'])
def test_a_calibration_of_a_derivations_input_and_its_output_is_refused(workflow, tmp_path,
                                                                         entries, refused, route):
    """tau = k q: calibrating k and tau together is refused at setup (#1082), as the
    derivation would set tau from k on every run; either one alone is calibrated. The same
    holds when the engine is built first and params_for_id is given afterwards (the API route)."""
    from libcuflynx.errors import CAInputError
    from libcuflynx.param_id.paramID import CVS0DParamID
    folder = os.path.dirname(workflow)
    params = write(os.path.join(folder, 'both.json'), {'version': 1, 'params': entries})
    obs = os.path.join(folder, 'obs.json')
    files = route == 'files'

    def setup():
        engine = CVS0DParamID(os.path.join(folder, 'toy.cellml'), 'cellml', 'CMA-ES', False,
                              'toy', params_for_id_path=params if files else None,
                              param_id_obs_path=obs if files else None, dt=0.01,
                              sim_time=None if files else 1.0, pre_time=None if files else 0.0,
                              solver_info={'solver': 'CVODE_myokit', 'MaximumStep': 0.01},
                              param_id_output_dir=str(tmp_path / 'out'), resources_dir=folder)
        if not files:
            with open(obs) as f:
                engine.set_ground_truth_data(json.load(f))
            engine.set_params_for_id({'version': 1, 'params': entries})
        return engine

    if refused:
        with pytest.raises(CAInputError, match=r'cell/tau \(set by a python derivation from '
                                               r'drv/k\)'):
            setup()
    else:
        engine = setup()
        assert engine.param_id_info['param_names']
        cost = engine.param_id.get_cost_from_params(np.ones(len(entries)))
        assert np.isfinite(np.ravel(cost)[0])


def sobol_step(workflow, entries):
    """The workflow's step made a Sobol sensitivity analysis of ``entries``."""
    folder = os.path.dirname(workflow)
    write(os.path.join(folder, 'sampled.json'), {'version': 1, 'params': entries})
    with open(workflow) as f:
        raw = json.load(f)
    raw['steps'][0].update(kind='sensitivity', params_for_id='sampled.json', settings={
        'sa_options': {'method': 'sobol', 'sample_type': 'saltelli', 'num_samples': 8}})
    return write(workflow, raw)


def test_a_sobol_step_of_a_derivations_input_and_its_output_is_refused(workflow, tmp_path):
    """tau = k q: a Sobol step sampling k and tau together is refused before its design is
    written, as a calibration is, since tau's indices would read 0 (#1088)."""
    from libcuflynx.calibration_workflow.runner import WorkflowStepError
    out = tmp_path / 'out'
    with pytest.raises(WorkflowStepError, match=r'step "fit": the sensitivity analysis '
                       r'configuration was refused: .*cell/tau \(set by a python derivation '
                       r'from drv/k\)'):
        run_calibration_workflow(sobol_step(workflow, K_AND_TAU), output_dir=str(out))
    assert not list(out.rglob('progress.json'))


@pytest.mark.parametrize('entries', [K_AND_TAU[:1], K_AND_TAU[1:]], ids=['k', 'tau'])
def test_a_sobol_step_of_a_derivations_input_or_its_output_runs(workflow, tmp_path, entries):
    result = run_calibration_workflow(sobol_step(workflow, entries),
                                      output_dir=str(tmp_path / 'out'))
    assert result['complete']


def test_params_for_id_given_to_a_built_sobol_analysis_is_refused(workflow, tmp_path):
    """The API route: params_for_id given once the helper is built is refused the same way."""
    from libcuflynx.errors import CAInputError
    from libcuflynx.sensitivity_analysis.sobolSA import sobol_SA
    folder = os.path.dirname(workflow)
    sa = sobol_SA(os.path.join(folder, 'toy.cellml'), ['cell/x'],
                  {'solver': 'CVODE_myokit', 'MaximumStep': 0.01},
                  {'method': 'sobol', 'sample_type': 'saltelli', 'num_samples': 8}, 0.01,
                  str(tmp_path / 'sa'), param_id_path=os.path.join(folder, 'obs.json'),
                  params_for_id_path=os.path.join(folder, 'params.json'),
                  sim_time=1.0, pre_time=0.0, model_type='cellml')
    assert sa.sim_helper is not None
    with pytest.raises(CAInputError, match=r'cell/tau \(set by a python derivation from drv/k\)'):
        sa.set_params_for_id({'version': 1, 'params': K_AND_TAU})


def _sobol_of(workflow, tmp_path, entries, tag, offline_pre_time=None):
    """A sobol_SA of the toy model sampling ``entries``, its helper not built yet."""
    from libcuflynx.sensitivity_analysis.sobolSA import sobol_SA
    folder = os.path.dirname(workflow)
    with open(os.path.join(folder, 'obs.json')) as f:
        obs = json.load(f)
    if offline_pre_time is not None:
        obs['protocol_info']['offline_pre_time'] = offline_pre_time
    obs_path = write(os.path.join(folder, f'obs_{tag}.json'), obs)
    params_path = write(os.path.join(folder, f'params_{tag}.json'),
                        {'version': 1, 'params': entries})
    return sobol_SA(os.path.join(folder, 'toy.cellml'), ['cell/x'],
                    {'solver': 'CVODE_myokit', 'MaximumStep': 0.01},
                    {'method': 'sobol', 'sample_type': 'saltelli', 'num_samples': 8}, 0.01,
                    str(tmp_path / f'sa_{tag}'), param_id_path=obs_path,
                    params_for_id_path=params_path, sim_time=1.0, pre_time=0.0,
                    model_type='cellml')


REFUSED = r'cell/tau \(set by a python derivation from drv/k\)'


def test_a_refused_sobol_run_is_refused_again(workflow, tmp_path):
    """A second run() after a refused first one is refused too, rather than running on the
    helper the first one left unchecked (tau's indices would read 0)."""
    from libcuflynx.errors import CAInputError
    sa = _sobol_of(workflow, tmp_path, K_AND_TAU, 'twice')
    for _ in range(2):
        with pytest.raises(CAInputError, match=REFUSED):
            sa.run()


def test_a_run_after_a_refused_params_for_id_is_refused(workflow, tmp_path):
    """An analysis that has run, given k and tau, refuses them; a run() after that is refused
    too, rather than sampling them."""
    from libcuflynx.errors import CAInputError
    sa = _sobol_of(workflow, tmp_path, K_AND_TAU[:1], 'again')
    sa.run()
    with pytest.raises(CAInputError, match=REFUSED):
        sa.set_params_for_id({'version': 1, 'params': K_AND_TAU})
    with pytest.raises(CAInputError, match=REFUSED):
        sa.run()


def test_valid_parameters_after_a_refused_run_warm_up_as_a_fresh_analysis(workflow, tmp_path):
    """After a refused first run(), parameters that are allowed give the indices a fresh
    analysis gives: the helper is built again, with its offline warm-up."""
    from libcuflynx.errors import CAInputError
    sa = _sobol_of(workflow, tmp_path, K_AND_TAU, 'refused', offline_pre_time=2.0)
    with pytest.raises(CAInputError, match=REFUSED):
        sa.run()
    sa.set_params_for_id({'version': 1, 'params': K_AND_TAU[:1]})
    got = sa.run()
    fresh = _sobol_of(workflow, tmp_path, K_AND_TAU[:1], 'fresh', offline_pre_time=2.0).run()
    for g, f in zip(got[:2], fresh[:2]):
        np.testing.assert_allclose(np.asarray(g, float), np.asarray(f, float), rtol=1e-9)
