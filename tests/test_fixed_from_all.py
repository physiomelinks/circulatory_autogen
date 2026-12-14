"""
``"fixed_from": "all"``: a step given the values of every calibration, set and combine step listed
before it whose values reach the target (#849).

On ``chain_rest`` of the workflow test library: ``fit_a`` calibrates p of A, and ``rest``
calibrates q of C in the chain with p fixed from ``fit_a``.
"""

import json
import os

import numpy as np
import pytest

from libcuflynx.calibration_workflow import (WorkflowBuilder, WorkflowError, plan_workflow,
                                             run_calibration_workflow)
from libcuflynx.calibration_workflow.spec import parse_workflow
from libcuflynx.external_testing.workflow_library import Y_A, build_workflow_library
from libcuflynx.reporting.methods import workflow_methods_latex
from libcuflynx.reporting.provenance import provenance_graph


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _raw(library, steps):
    return dict(_read_json(library['chain_rest']), steps=list(steps))


def _write(library, raw):
    with open(library['chain_rest'], 'w') as f:
        json.dump(raw, f, indent=1)
    return library['chain_rest']


def _steps(library):
    '''fit_a and rest of chain_rest, and two copies of fit_a combined by ``best``, a point set
    step ``hand``, and a ``later`` calibration listed after rest.'''
    fit_a, rest = _read_json(library['chain_rest'])['steps']
    hand = {'id': 'hand', 'kind': 'set', 'point': True, 'set': [
        {'parameter': 'mod__A/p', 'value': float(np.sqrt(Y_A / 2)), 'reason': 'a start'}]}
    best = {'id': 'best', 'kind': 'combine', 'combine_from': ['fit_a', 'again'],
            'combine': {'method': 'mean'}}
    return fit_a, dict(fit_a, id='again'), best, hand, dict(rest, fixed_from='all'), \
        dict(rest, id='later', fixed_from=['rest'])


@pytest.mark.unit
def test_all_names_every_earlier_step_whose_values_reach_the_target(library):
    """Not the point step, not the inputs of the combine step (its values reach the target in
    place of theirs), not a step listed after."""
    workflow = parse_workflow(_raw(library, _steps(library)), path=library['chain_rest'])
    rest = workflow.step('rest')
    assert rest.fixed_from == ['best']
    assert rest.depends_on == ['best']
    assert rest.sources()['fixed_from'] == ['best']


@pytest.mark.unit
def test_all_lists_the_steps_in_workflow_order(library):
    fit_a, again, _, hand, rest, _ = _steps(library)
    workflow = parse_workflow(_raw(library, [fit_a, dict(hand, point=False), again, rest]),
                              path=library['chain_rest'])
    assert workflow.step('rest').fixed_from == ['fit_a', 'hand', 'again']


@pytest.mark.unit
def test_all_with_no_earlier_step_is_refused(library):
    fit_a, _, _, hand, rest, _ = _steps(library)
    with pytest.raises(WorkflowError, match='"fixed_from": "all" names every calibration'):
        parse_workflow(_raw(library, [hand, rest, fit_a]), path=library['chain_rest'])


@pytest.mark.unit
def test_a_string_other_than_all_is_refused(library):
    fit_a, _, _, _, rest, _ = _steps(library)
    with pytest.raises(WorkflowError, match='fixed_from'):
        parse_workflow(_raw(library, [fit_a, dict(rest, fixed_from='fit_a')]),
                       path=library['chain_rest'])


@pytest.mark.unit
def test_all_fixes_what_the_list_it_names_fixes(library, tmp_path):
    """The run, the plan, the workflow view (provenance graph) and the methods report give
    rest fit_a's value, as ``["fit_a"]`` does."""
    fit_a, _, _, _, rest, _ = _steps(library)
    path = _write(library, _raw(library, [fit_a, rest]))
    out = str(tmp_path / 'out')
    run_calibration_workflow(path, output_dir=out)
    fixed = _read_json(os.path.join(out, 'rest', 'step_result.json'))['fixed']
    assert [(f['model_name'], f['from_step']) for f in fixed] == [('p_mod__A', 'fit_a')]
    plan = {s['id']: s for s in plan_workflow(path)['steps']}
    assert [f['from_step'] for f in plan['rest']['fixed_from']] == ['fit_a']

    edges = {(e['from'], e['to']): e for e in provenance_graph(out)['edges']}
    assert edges[('fit_a', 'rest')]['label'] == 'fixed'
    assert ('a', 'rest') not in edges and ('l', 'rest') not in edges

    latex = workflow_methods_latex(path, run_dir=out)
    assert 'fit\\_a' in latex and 'were fixed' in latex


@pytest.mark.unit
def test_the_builder_writes_all(library):
    wf = WorkflowBuilder.load(library['chain_rest'])
    fit_a, _, _, _, rest, _ = _steps(library)
    wf.add_step(**dict(rest, id='whole'))
    assert wf.to_dict()['steps'][-1]['fixed_from'] == 'all'
    assert parse_workflow(wf.to_dict(), path=library['chain_rest']).step('whole').fixed_from \
        == ['fit_a', 'rest']
