"""
The ``estimate_distribution`` step: distributions over many cells, estimated from the cells'
obs_data, filled into a template and scored against by the steps that name it as
``obs_data_from``.

On ``chain_analysed`` of the workflow test library: ``cells`` estimates A's observable over four
cells, ``fit_a`` calibrates p of A against it.
"""

import copy
import json
import os

import numpy as np
import pytest

from libcuflynx.calibration_workflow import (WorkflowError, plan_workflow, resolve_workflow,
                                             run_calibration_workflow, workflow_model)
from libcuflynx.calibration_workflow.builder import WorkflowBuilder
from libcuflynx.calibration_workflow.estimate_distribution import (COST_TYPE,
                                                                   estimate_distributions)
from libcuflynx.calibration_workflow.pack import pack_workflow
from libcuflynx.calibration_workflow.runner import workflow_status
from libcuflynx.calibration_workflow.spec import parse_workflow
from libcuflynx.emulators.cost_metric import build_metric
from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.funcs import distribution_families as families
from libcuflynx.reporting.methods import workflow_methods_latex
from libcuflynx.reporting.provenance import provenance_graph
from libcuflynx.schemas import OBS_DATA_SCHEMA
from libcuflynx.schemas.validation import validate
from libcuflynx.utilities import run_folders

CURRENT = 'soma/I_in'
#: three cells, given about 10 and 50 pA (sweeps 1 and 5); cell_c is silent at 50 pA
COUNTS = {('cell_a', 1): 0, ('cell_b', 1): 2, ('cell_c', 1): 1,
          ('cell_a', 5): 4, ('cell_b', 5): 7, ('cell_c', 5): 0}
PEAKS = {('cell_a', 5): 30.0, ('cell_b', 5): 36.0, ('cell_c', 5): 100.0}


def _item(name, operation, unit, experiment, **keys):
    return {'data_item_name': name, 'data_type': 'constant', 'operands': ['time', 'soma/V'],
            'unit': unit, 'operation': operation, 'experiment_idx': experiment, **keys}


def _cells():
    '''What CUFLynx's Extract writes: an experiment per sweep, its current a recorded trace.'''
    recordings = list(COUNTS)
    traces = {f'I{i}': {'t': [0.0, 0.1, 0.2], 'values': [0.0, a, a]} for i, a in
              enumerate({1: 0.0101, 5: 0.0512}[sweep] for _, sweep in recordings)}
    items = [_item(f'{cell}_sw{sweep}_count', 'count', 'dimensionless', i,
                   value=COUNTS[cell, sweep], std=1.0)
             for i, (cell, sweep) in enumerate(recordings)]
    items += [_item(f'{cell}_sw{sweep}_peak', 'peak', 'milliV', recordings.index((cell, sweep)),
                    value=value, std=1.0) for (cell, sweep), value in PEAKS.items()]
    return {'protocol_info': {
        'pre_times': [1.0] * len(recordings), 'sim_times': [[0.2]] * len(recordings),
        'params_to_change': {CURRENT: [[f'I{i}'] for i in range(len(recordings))]},
        'protocol_traces': traces,
        'experiment_ids': [f'{cell}_sw{sweep}' for cell, sweep in recordings]},
        'data_items': items}


def _template():
    '''The declared protocol: a 0 pA period, then 10 or 50 pA.'''
    def open_item(name, operation, unit, experiment, sub=1, **keys):
        return _item(name, operation, unit, experiment, subexperiment_idx=sub, weight=1.0,
                     cost_type=COST_TYPE, prob_dist_params=None, **keys)
    return {'protocol_info': {'pre_times': [1.0, 1.0], 'sim_times': [[5.0, 0.5], [1.0, 0.5]],
                              'params_to_change': {CURRENT: [[0.0, 0.01], [0.0, 0.05]]}},
            'data_items': [open_item('spontaneous', 'count', 'dimensionless', 0, sub=0),
                           open_item('n_10', 'count', 'dimensionless', 0),
                           open_item('n_50', 'count', 'dimensionless', 1),
                           open_item('peak_50', 'peak', 'milliV', 1,
                                     cost_kwargs={'absent_at': 50.0}),
                           _item('partial', 'partial', 'dimensionless', 1, value=0.0, std=1.0)]}


def _options(**features):
    return {'match': {'parameter': CURRENT, 'tolerance': 0.002},
            'features': {'spontaneous': {'no_data': 'the recordings have no 5 s at rest'},
                         'n_10': {'family': 'count'}, 'n_50': {'family': 'poisson'},
                         'peak_50': {'family': 'gaussian', 'within_sd': 4.0}, **features}}


def test_each_feature_is_estimated_from_the_cells_given_its_current():
    template = _template()
    before = copy.deepcopy(template)
    obs, report = estimate_distributions(_cells(), template, _options())
    assert template == before
    validate(OBS_DATA_SCHEMA, obs, source='estimated', what='obs_data')
    items = {i['data_item_name']: i for i in obs['data_items']}
    assert items['n_50']['prob_dist_params'] == {'family': 'poisson',
                                                 'mean': pytest.approx(11 / 3)}
    assert items['n_10']['prob_dist_params'] == families.estimate('negative_binomial', [0, 2, 1])
    # the silent cell has no spike peak
    assert items['peak_50']['prob_dist_params'] == {
        'family': 'gaussian', 'mean': 33.0, 'sd': pytest.approx(np.hypot(np.sqrt(18), 4.0))}
    assert report['peak_50']['absent'] == ['cell_c'] and report['peak_50']['n_cells'] == 2
    assert [c['value'] for c in report['n_10']['cells']] == [0, 2, 1]
    assert report['n_50']['input'] == {'parameter': CURRENT, 'model': 0.05,
                                       'cells_min': 0.0512, 'cells_max': 0.0512}
    assert set(report['n_10']['leave_one_out']) == set(families.COUNT_FAMILIES)
    # what is not estimated keeps its place, so another line's file has the same items
    assert items['spontaneous']['weight'] == 0 and 'no 5 s' in report['spontaneous']['no_data']
    assert items['partial'] == template['data_items'][-1]
    assert obs['protocol_info'] == template['protocol_info']


def test_a_rate_histogram_is_estimated_from_rates_and_scores_a_count():
    cells = _cells()
    cells['data_items'] = [_item(f'{c}_rate', 'rate', 'hertz', i, value=v, std=1.0)
                           for i, (c, v) in enumerate(zip('abc', (0.0, 0.5, 3.0)))]
    obs, _ = estimate_distributions(cells, _template(), _options(spontaneous={
        'family': 'rate_histogram', 'operation': 'rate', 'experiments': 'all',
        'edges_hz': [0, 1, 4], 'pseudocount': 0}, **{
            name: {'no_data': 'x'} for name in ('n_10', 'n_50', 'peak_50')}))
    params = obs['data_items'][0]['prob_dist_params']
    assert params['window_s'] == 5.0      # the length of the sub-experiment the model counts in
    assert params['p_silent'] == pytest.approx(1 / 3)
    assert [b[2] for b in params['bins']] == pytest.approx([1 / 3, 1 / 3])


def test_a_gaussian_averages_a_cells_sweeps_and_a_count_does_not():
    everything = {'experiments': 'all'}
    _, report = estimate_distributions(
        _cells(), _template(), _options(n_10={'family': 'gaussian', **everything}))
    assert [c['value'] for c in report['n_10']['cells']] == [2.0, 4.5, 0.5]
    with pytest.raises(ValueError, match='has 2 counts'):
        estimate_distributions(_cells(), _template(),
                               _options(n_10={'family': 'count', **everything}))


@pytest.mark.parametrize('change, message', [
    ({'n_10': {'family': 'count', 'operation': 'nothing'}}, 'no cell has an item'),
    ({'n_10': {'family': 'count', 'experiments': ['*_sw9']}}, 'no cell has an item'),
    ({'other': {'family': 'count'}}, 'not items to estimate'),
    ({'n_10': {'family': 'count', 'min_sd': 1.0}}, '"min_sd" is for a gaussian'),
    ({'n_10': {'family': 'rate_histogram'}}, 'edges_hz')])
def test_a_feature_that_cannot_be_estimated_is_named(change, message):
    with pytest.raises(ValueError, match=message):
        estimate_distributions(_cells(), _template(), _options(**change))


def test_every_open_item_needs_a_feature_and_every_cell_a_name():
    options = _options()
    del options['features']['n_50']
    with pytest.raises(ValueError, match="'n_50'"):
        estimate_distributions(_cells(), _template(), options)
    cells = _cells()
    del cells['protocol_info']['experiment_ids']
    with pytest.raises(ValueError, match='experiment_ids'):
        estimate_distributions(cells, _template(), _options())


@pytest.mark.parametrize('item, value', [('cell_a_sw5_count', [1, 2]), ('cell_a_sw5_count', '4'),
                                         ('cell_a_sw5_peak', float('nan')),
                                         ('cell_a_sw5_peak', float('inf'))])
def test_a_value_that_is_not_one_finite_number_is_refused_not_taken_as_absent(item, value):
    cells = _cells()
    next(i for i in cells['data_items'] if i['data_item_name'] == item)['value'] = value
    with pytest.raises(ValueError, match=f'"{item}" has the value .* not one finite number'):
        estimate_distributions(cells, _template(), _options())


def test_every_experiment_of_the_cells_needs_an_id():
    cells = _cells()
    del cells['protocol_info']['experiment_ids'][3:]
    with pytest.raises(ValueError, match='6 experiments .* 3 protocol_info.experiment_ids'):
        estimate_distributions(cells, _template(), _options())


@pytest.mark.parametrize('operation, unit', [('count', 'dimensionless'), ('peak', 'milliV')])
def test_a_rate_histogram_takes_only_rates(operation, unit):
    with pytest.raises(ValueError, match=f'is in {unit}, and a rate_histogram'):
        estimate_distributions(_cells(), _template(), _options(n_50={
            'family': 'rate_histogram', 'operation': operation, 'edges_hz': [1, 10, 150]}))


def test_an_emulator_weights_a_gaussian_by_its_sd():
    class Pid:
        obs_info = {'std_const_vec': np.array([np.nan, 2.0]),
                    'weight_const_vec': np.array([1.0, 1.0]),
                    'const_idx_to_obs_idx': [0, 1],
                    'ground_truth_prob_dist_params': [
                        {'family': 'gaussian', 'mean': 1.0, 'sd': 4.0}, None]}
    metric, fell_back = build_metric(Pid(), {'span': [8.0, 8.0]})
    assert not fell_back
    assert np.asarray(metric.weights).reshape(-1) == pytest.approx([2.0, 4.0])


# ------------------------------------------------------------------ in a workflow

VALUES = (2.8, 3.0, 3.1, 3.5)


@pytest.fixture
def study(tmp_path):
    '''chain_analysed's ``fit_a`` alone, on the distribution ``cells`` estimates.'''
    library = build_workflow_library(str(tmp_path / 'library'))
    path = library['chain_analysed']
    base = os.path.dirname(path)
    with open(path) as f:
        raw = json.load(f)
    fit = next(s for s in raw['steps'] if s['id'] == 'fit_a')
    with open(os.path.join(base, fit.pop('obs_data'))) as f:
        template = json.load(f)
    item = template['data_items'][0]
    del template['data_items'][1:]
    cells = {'protocol_info': {'pre_times': [0.0] * 4, 'sim_times': [[1.0]] * 4,
                               'experiment_ids': [f'c{i}_sw0' for i in range(4)]},
             'data_items': [{**item, 'data_item_name': f'c{i}', 'experiment_idx': i,
                             'value': v, 'std': 1.0} for i, v in enumerate(VALUES)]}
    for key in ('value', 'std', 'cost_type'):
        item.pop(key, None)
    item.update(cost_type=COST_TYPE, prob_dist_params=None)
    for name, document in (('cells', cells), ('template', template)):
        with open(os.path.join(base, f'{name}.json'), 'w') as f:
            json.dump(document, f)
    fit['obs_data_from'] = 'cells'
    raw['steps'] = [{'id': 'cells', 'kind': 'estimate_distribution', 'obs_data': 'cells.json',
                     'template': 'template.json', 'estimate_distribution': {
                         'features': {item['data_item_name']: {'family': 'gaussian'}}}}, fit]
    path = os.path.join(base, 'estimated.json')
    with open(path, 'w') as f:
        json.dump(raw, f)
    return {'path': path, 'raw': raw, 'base': base, 'feature': item['data_item_name']}


def _parse(study, **changes):
    raw = copy.deepcopy(study['raw'])
    for step in raw['steps']:
        for key, value in changes.get(step['id'], {}).items():
            step.pop(key, None)
            if value is not None:
                step[key] = value
    return parse_workflow(raw, path=study['path'])


@pytest.mark.parametrize('changes, message', [
    ({'fit_a': {'obs_data': 'template.json'}}, 'obs_data'),
    ({'fit_a': {'obs_data_from': 'fit_a'}}, 'fit_a'),
    ({'cells': {'template': None}}, 'template'),
    ({'cells': {'params_for_id': 'x.json'}}, 'reads its obs_data and template'),
    ({'cells': {'estimate_distribution': {'features': {'nothing': {'family': 'count'}}}}},
     'not items to estimate'),
    ({'cells': {'obs_data': 'missing.json'}}, 'does not exist')])
def test_a_step_written_wrongly_is_refused(study, changes, message):
    with pytest.raises(WorkflowError, match=message):
        resolve_workflow(_parse(study, **changes))


@pytest.mark.integration
def test_a_calibration_is_scored_against_the_estimated_distribution(study, tmp_path):
    plan = {s['id']: s for s in plan_workflow(study['path'])['steps']}
    assert plan['fit_a']['obs_data_from'] == 'cells'
    assert plan['cells']['template'].endswith('template.json')

    out = str(tmp_path / 'run')
    result = run_calibration_workflow(study['path'], output_dir=out)
    assert result['complete'] and result['order'] == ['cells', 'fit_a']
    # a rerun may clear the step's folder even when the step was stopped before its result
    assert os.path.isfile(os.path.join(out, 'cells', run_folders.MARKER))
    with open(os.path.join(out, 'cells', 'step_result.json')) as f:
        cells = json.load(f)
    assert cells['distributions'][study['feature']]['distribution']['mean'] == \
        pytest.approx(np.mean(VALUES))
    assert os.path.getsize(cells['figure']) and os.path.isfile(cells['report'])
    # A's observable is 2 p^2
    merged = {r['parameterisation_name']: r['value'] for r in result['merged_parameters']}
    assert merged['A/p'] == pytest.approx(np.sqrt(np.mean(VALUES) / 2), rel=1e-4)

    graph = provenance_graph(out)
    assert any(e['from'] == 'cells' and e['to'] == 'fit_a' for e in graph['edges'])
    assert 'gaussian (4 cells)' in workflow_methods_latex(study['path'], run_dir=out)

    # another cell's value makes the step out of date
    path = os.path.join(study['base'], 'cells.json')
    with open(path) as f:
        document = json.load(f)
    document['data_items'][0]['value'] = 9.0
    with open(path, 'w') as f:
        json.dump(document, f)
    assert workflow_status(study['path'], out)['steps']['cells']['stale']


@pytest.mark.integration
def test_the_methods_show_what_a_step_is_scored_against(study, tmp_path):
    raw = copy.deepcopy(study['raw'])
    raw['steps'][0]['estimate_distribution']['features']['not_recorded'] = {
        'no_data': 'not in these recordings'}
    path = os.path.join(study['base'], 'template.json')
    with open(path) as f:
        template = json.load(f)
    template['data_items'].append({**template['data_items'][0],
                                   'data_item_name': 'not_recorded'})
    for name, document in (('template', template), ('with_no_data', raw)):
        with open(os.path.join(study['base'], f'{name}.json'), 'w') as f:
            json.dump(document, f)
    workflow = os.path.join(study['base'], 'with_no_data.json')

    def shown(text):
        '''``{item: (observed, weight)}`` of fit_a's observables table.'''
        rows = [line.split(' & ') for line in text.splitlines() if line.count(' & ') == 4]
        return {row[0].replace('\\', ''): (row[2], row[3]) for row in rows}

    before = workflow_methods_latex(workflow)
    assert shown(before)[study['feature']] == ('estimated in step cells', '1')
    assert shown(before)['not_recorded'] == ('--', '0')

    out = str(tmp_path / 'run')
    run_calibration_workflow(workflow, output_dir=out)
    after = workflow_methods_latex(workflow, run_dir=out)
    observed, weight = shown(after)[study['feature']]
    with open(os.path.join(out, 'cells', 'step_result.json')) as f:
        estimated = json.load(f)['distributions'][study['feature']]['distribution']
    assert estimated['mean'] == pytest.approx(np.mean(VALUES))
    assert str(estimated['mean']) in observed and str(estimated['sd']) in observed
    assert weight == '1'
    assert shown(after)['not_recorded'] == ('--', '0')
    for text in (before, after):
        assert 'against the distributions estimated in step cells' in text
        assert 'against the observations in' not in text


@pytest.mark.integration
@pytest.mark.parametrize('view', ['fit_a', 'target'])
def test_a_view_before_the_estimate_has_run_waits_for_it(study, tmp_path, view):
    # the step calibrates the target, so the target's view shows its obs_data too
    raw = {**study['raw'], 'target': study['raw']['steps'][1]['model']}
    path = os.path.join(study['base'], 'on_target.json')
    with open(path, 'w') as f:
        json.dump(raw, f)
    found = workflow_model(path, view, output_dir=str(tmp_path / 'run'),
                           work_dir=str(tmp_path / 'view'), validate=False)
    assert os.path.isfile(found['model_path'])
    assert 'cells' in found['waiting_for']
    assert found['obs_data_path'] is None


def test_the_builder_writes_the_step_and_a_pack_carries_its_files(study, tmp_path):
    wf = WorkflowBuilder.load(study['path'])
    assert wf.steps[:2] == ['cells', 'fit_a']
    with open(os.path.join(study['base'], 'template.json')) as f:
        template = json.load(f)
    wf.add_estimate_distribution('cells', obs_data=os.path.join(study['base'], 'cells.json'),
                                 template=template,
                                 features={study['feature']: {'family': 'gaussian'}})
    wf.write()
    pack_dir = str(tmp_path / 'pack')
    pack_workflow(study['path'], pack_dir)
    packed = [os.path.join(d, f) for d, _, names in os.walk(pack_dir) for f in names]
    assert {'cells.json', 'template.json'} <= {os.path.basename(p) for p in packed}
