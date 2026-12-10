"""A workflow plan's ``overwritten_by`` and ``value_differences`` (calibration_workflow.overwrites).

The fixture library is libcuflynx.external_testing.workflow_library's ``chain_rest``: ``fit_a``
calibrates A's p on its own, ``rest`` calibrates C's q in the chain, whose own value of A/p is 1.
"""
import json
import warnings

import pytest

from libcuflynx.calibration_workflow import plan_workflow
from libcuflynx.external_testing.workflow_library import build_workflow_library


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _plan(library, steps):
    '''The plan of chain_rest with ``steps`` (given ``fit_a`` and ``rest`` as chain_rest has
    them), and the messages of the warnings it gave.'''
    with open(library['chain_rest']) as f:
        raw = json.load(f)
    fit_a, rest = raw['steps']
    raw['steps'] = steps(fit_a, {k: v for k, v in rest.items() if k != 'fixed_from'})
    with open(library['chain_rest'], 'w') as f:
        json.dump(raw, f)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        plan = plan_workflow(library['chain_rest'])
    return plan, [str(w.message) for w in caught]


def _set(step_id, value):
    return {'id': step_id, 'kind': 'set',
            'set': [{'parameter': 'mod__A/p', 'value': value, 'reason': 'measured'}]}


def _overwritten(plan):
    return {s['id']: s['overwritten_by'] for s in plan['steps'] if s['overwritten_by']}


@pytest.mark.unit
def test_a_fixed_value_is_neither_overwritten_nor_different(library):
    plan, messages = _plan(library, lambda fit_a, rest: [fit_a, dict(rest, fixed_from=['fit_a'])])
    assert _overwritten(plan) == {}
    assert plan['value_differences'] == []
    assert messages == []


@pytest.mark.unit
def test_a_later_step_that_takes_from_a_set_step_overwrites_it(library):
    plan, _ = _plan(library, lambda fit_a, rest: [
        _set('hand', 1.5), dict(fit_a, start_from='hand'), dict(rest, fixed_from=['fit_a'])])
    assert _overwritten(plan) == {
        'hand': [{'name': 'p_mod__A', 'label': 'A/p', 'by': ['fit_a']}]}
    assert plan['value_differences'] == []


@pytest.mark.unit
def test_of_two_unrelated_set_steps_the_later_overwrites(library):
    plan, _ = _plan(library, lambda fit_a, rest: [
        _set('h1', 1.5), _set('h2', 2.0), dict(rest, fixed_from=['h2'])])
    assert _overwritten(plan) == {'h1': [{'name': 'p_mod__A', 'label': 'A/p', 'by': ['h2']}]}


@pytest.mark.unit
def test_a_later_step_running_with_its_own_value_of_a_calibrated_one_is_a_difference(library):
    plan, messages = _plan(library, lambda fit_a, rest: [fit_a, dict(rest, start_from='fit_a')])
    assert plan['value_differences'] == [{
        'name': 'p_mod__A', 'label': 'A/p',
        'steps': [{'step': 'fit_a', 'value': None}, {'step': 'rest', 'value': 1.0}]}]
    assert any('"A/p" calibrated in "fit_a", 1 in "rest"' in m for m in messages)


@pytest.mark.unit
def test_a_set_value_and_a_later_models_own_value_are_a_difference(library):
    plan, messages = _plan(library, lambda fit_a, rest: [_set('hand', 1.5),
                                                         dict(rest, start_from='hand')])
    assert plan['value_differences'] == [{
        'name': 'p_mod__A', 'label': 'A/p',
        'steps': [{'step': 'hand', 'value': 1.5}, {'step': 'rest', 'value': 1.0}]}]
    assert any('"A/p" 1.5 in "hand", 1 in "rest"' in m for m in messages)


@pytest.mark.unit
def test_a_value_replaced_between_two_steps_is_not_compared_across_them(library):
    plan, _ = _plan(library, lambda fit_a, rest: [
        _set('hand', 1.5), dict(fit_a, start_from='hand'), dict(rest, start_from='fit_a')])
    assert plan['value_differences'] == [{
        'name': 'p_mod__A', 'label': 'A/p',
        'steps': [{'step': 'fit_a', 'value': None}, {'step': 'rest', 'value': 1.0}]}]


@pytest.mark.unit
def test_parallel_steps_may_differ(library):
    plan, messages = _plan(library, lambda fit_a, rest: [fit_a, rest])
    assert plan['value_differences'] == []
    assert messages == []
