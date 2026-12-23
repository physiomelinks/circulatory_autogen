"""
A shared fit step: one fit of two or more parts, each a model with its own obs_data and
params_for_id, with target values tied to one parameter (#876, Q-0484).

On ``twin_split`` of the workflow test library, its two calibration steps made the parts of one
shared fit step ``both``: ``fit_a`` calibrates p of A (y = 2 p^2 = Y_A, so p = 2) and ``fit_b``
p of B (y = 3 p^2 = Y_B, so p = 3), each to a 1 % std. Tied, one p
minimises the sum of their squared errors: p^2 = u with (2u - Y_A)/STD_A and (3u - Y_B)/STD_B.
"""

import json
import os
import shutil

import numpy as np
import pytest

from libcuflynx.calibration_workflow import (WorkflowBuilder, WorkflowError, plan_workflow,
                                             resolve_workflow, run_calibration_workflow)
from libcuflynx.calibration_workflow.shared_fit import Entry, shared_fit_vector
from libcuflynx.calibration_workflow.runner import shared_fit_part_view, workflow_model, workflow_status
from libcuflynx.param_id.run_history import read_run_history
from libcuflynx.calibration_workflow.spec import parse_workflow
from libcuflynx.external_testing.workflow_library import (STD_A, STD_B, Y_A, Y_B,
                                                          build_workflow_library)
from libcuflynx.param_id.shared_fit_cost import SharedFitCost
from libcuflynx.reporting.methods import workflow_methods_latex
from libcuflynx.reporting.provenance import provenance_graph
from libcuflynx.schemas import CALIBRATION_WORKFLOW_SCHEMA, load_schema


def _tied_p():
    '''The p that minimises both errors at once: least squares in u = p^2.'''
    a, b = 2 / STD_A, 3 / STD_B
    u = (a * Y_A / STD_A + b * Y_B / STD_B) / (a * a + b * b)
    return float(np.sqrt(u))


@pytest.fixture
def library(tmp_path):
    return build_workflow_library(str(tmp_path / 'library'))


def _raw(library, *steps):
    """twin_split with ``steps`` in place of its own two calibration steps."""
    with open(library['twin_split']) as f:
        raw = json.load(f)
    raw['steps'] = list(steps)
    return raw


def _parts(library):
    """twin_split's calibration steps, fit_a and fit_b, as parts."""
    with open(library['twin_split']) as f:
        return json.load(f)['steps']


def _shared_fit(library, tie=(('A/p', 'B/p'),), **more):
    return dict({'id': 'both', 'kind': 'shared_fit', 'parts': _parts(library),
                 'tie': [list(group) for group in tie]}, **more)


def _write(library, raw):
    with open(library['twin_split'], 'w') as f:
        json.dump(raw, f, indent=1)
    return library['twin_split']


# --------------------------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_the_schema_has_the_shared_fit_step():
    schema = load_schema(CALIBRATION_WORKFLOW_SCHEMA)['$defs']
    step = schema['step']['properties']
    assert 'shared_fit' in step['kind']['enum']
    assert step['parts']['minItems'] == 2
    assert step['parts']['items'] == {'$ref': '#/$defs/shared_fit_part'}
    assert schema['shared_fit_part']['required'] == ['id', 'model', 'obs_data', 'params_for_id']
    assert step['tie']['items']['minItems'] == 2


@pytest.mark.unit
def test_a_shared_fit_step_is_one_step_with_its_parts_inline(library):
    raw = _raw(library, {'id': 'guess', 'kind': 'set', 'set': [
        {'parameter': 'C/q', 'value': 2.0, 'reason': 'a guess'}]},
        _shared_fit(library, fixed_from=['guess'], settings={'param_id_method': 'CMA-ES'}))
    raw['steps'][1]['parts'][1]['settings'] = {'optimiser_options': {'max_eval': 7}}
    workflow = parse_workflow(raw, path=library['twin_split'])
    both = workflow.step('both')
    assert (both.kind, both.model, both.tie) == ('shared_fit', None, [['A/p', 'B/p']])
    assert [(p.id, p.part_id, p.part_of, p.file_name) for p in both.parts] == [
        ('both/fit_a', 'fit_a', 'both', 'fit_a'), ('both/fit_b', 'fit_b', 'both', 'fit_b')]
    # no part runs as a step
    assert [s.id for s in workflow.topological_order()] == ['guess', 'both']
    assert workflow.step('both/fit_b') is both.parts[1]
    # each part takes the shared fit's fixed_from, and its settings under the part's own
    assert [p.fixed_from for p in both.parts] == [['guess'], ['guess']]
    assert workflow.step_settings(both.parts[1])['param_id_method'] == 'CMA-ES'
    assert workflow.step_settings(both.parts[1])['optimiser_options']['max_eval'] == 7


def _parts_where(library, edit):
    parts = _parts(library)
    edit(parts)
    return parts


@pytest.mark.unit
@pytest.mark.parametrize('edit, match', [
    (lambda parts: parts.pop(), r'is too short'),
    (lambda parts: parts[1].update(id='fit_a'), r'two of its "parts" have the id \[.fit_a.\]'),
    (lambda parts: parts[1].update(id='a/b'), r"'a/b' is not in the form"),
    (lambda parts: parts[1].pop('obs_data'), "'obs_data' is a required property"),
    (lambda parts: parts[1].update(store_distribution=True), 'store_distribution'),
])
def test_a_shared_fit_part_that_cannot_be_read_is_refused(library, edit, match):
    step = dict(_shared_fit(library), parts=_parts_where(library, edit))
    with pytest.raises(WorkflowError, match=match):
        parse_workflow(_raw(library, step), path=library['twin_split'])


@pytest.mark.unit
def test_a_shared_fit_step_that_cannot_be_read_is_refused(library):
    for step, match in [
            (_shared_fit(library, tie=[['A/p']]), r"\['A/p'\] is too short"),
            (_shared_fit(library, tie=[['A/p', 'B/p'], ['B/p', 'C/q']]), 'more than one tie'),
            (_shared_fit(library, model={'select': ['A']}), 'model'),
            ({'id': 'both', 'kind': 'shared_fit', 'tie': [['A/p', 'B/p']]}, 'parts')]:
        with pytest.raises(WorkflowError, match=match):
            parse_workflow(_raw(library, step), path=library['twin_split'])


@pytest.mark.unit
def test_a_tie_names_values_its_parts_calibrate(library):
    workflow = parse_workflow(_raw(library, _shared_fit(library, tie=[['A/p', 'C/q']])),
                              path=library['twin_split'])
    with pytest.raises(WorkflowError, match=r"ties \['C/q'\], which none of"):
        resolve_workflow(workflow)


@pytest.mark.unit
def test_parts_calibrating_one_target_value_do_not_clash(library):
    '''Two calibrations of one target value clash; as two parts of a shared fit step they are
    one value of one fit.'''
    fit_a, fit_b = _parts(library)
    fit_b = dict(fit_b, **{k: fit_a[k] for k in ('model', 'obs_data', 'params_for_id')})
    with pytest.raises(WorkflowError, match='do not take from each other'):
        resolve_workflow(parse_workflow(_raw(library, fit_a, fit_b), path=library['twin_split']),
                         target_overlap='error')
    step = dict(_shared_fit(library, tie=()), parts=[fit_a, fit_b])
    resolve_workflow(parse_workflow(_raw(library, step), path=library['twin_split']),
                     target_overlap='error')


# --------------------------------------------------------------------------------------------
# the shared fit vector and its cost
# --------------------------------------------------------------------------------------------

def _entry(part, label, names, low, high, start):
    return Entry(part=part, label=label, names=[set(n) for n in names], min=low, max=high,
                 start=start)


@pytest.mark.unit
def test_tied_entries_and_shared_values_are_one_slot():
    a = [_entry('a', 'k', [{'X/k'}], 0.0, 1.0, 0.2),
         _entry('a', 'K', [{'X/K_o'}, {'X/K_i'}], 1.0, 10.0, 2.0)]
    b = [_entry('b', 'K', [{'Y/K_i'}], 2.0, 20.0, 4.0),
         _entry('b', 'k', [{'X/k'}], 0.5, 2.0, 1.0),
         _entry('b', 'z', [{'Y/z'}], -1.0, 1.0, 0.0)]
    vector = shared_fit_vector([a, b], [['X/K_i', 'Y/K_i']], 'shared fit step "j"')
    # X/k is calibrated by both parts: one value, so one slot, without a tie
    assert vector.slots == [[0, 1], [1, 0, 2]]
    assert vector.mins.tolist() == [0.5, 2.0, -1.0]
    assert vector.maxs.tolist() == [1.0, 10.0, 1.0]
    assert vector.starts.tolist() == [0.6, 3.0, 0.0]
    assert vector.tied == [0, 1]


@pytest.mark.unit
def test_entries_tied_with_no_common_bounds_are_refused():
    a = [_entry('a', 'k', [{'X/k'}], 0.0, 1.0, 0.5)]
    b = [_entry('b', 'k', [{'Y/k'}], 2.0, 3.0, 2.5)]
    with pytest.raises(WorkflowError, match='bounds do not overlap'):
        shared_fit_vector([a, b], [['X/k', 'Y/k']], 'shared fit step "j"')


class _Part:
    '''A param_id whose cost is sum((x - centre)^2) over its own entries, mean over n
    observables.'''

    def __init__(self, centre, n):
        self.centre, self.n = np.asarray(centre, dtype=float), n
        self.param_id_info = {'param_names': [[str(i)] for i in range(len(centre))]}

    def _total_weighted_obs_denominator(self):
        return self.n

    def get_cost_from_params(self, x):
        return float(np.sum((np.asarray(x) - self.centre) ** 2))

    get_cost = get_cost_from_params

    def get_gradient(self, x):
        return 2 * (np.asarray(x) - self.centre)


@pytest.mark.unit
def test_the_shared_fit_cost_is_the_mean_over_every_observable():
    one, two = _Part([1.0, 5.0], n=1), _Part([3.0], n=3)
    cost = SharedFitCost([one, two], [[0, 1], [0]], [0.0, 0.0])
    x = np.array([2.0, 5.0])
    assert cost.part_vals(x, 0).tolist() == [2.0, 5.0]
    assert cost.part_costs(x) == [1.0, 1.0]
    assert cost.get_cost_from_params(x) == pytest.approx((1 * 1.0 + 3 * 1.0) / 4)
    # the tied slot's gradient collects both parts': (1 * 2(2-1) + 3 * 2(2-3)) / 4
    assert cost.get_gradient(x).tolist() == pytest.approx([-1.0, 0.0])


class _BayesPart(_Part):
    '''A _Part with a normal prior per entry (mean, std) inside [lo, hi], and
    lnlikelihood = -cost * n.'''

    def __init__(self, centre, n, priors, lo=-10.0, hi=10.0):
        super().__init__(centre, n)
        self.priors, self.lo, self.hi = priors, lo, hi

    def prior_spec(self, j):
        return ('normal', tuple(self.priors[j]))

    def lnprior_term(self, j, value):
        if not self.lo <= value <= self.hi:
            return -np.inf
        mean, std = self.priors[j]
        return -0.5 * ((value - mean) / std) ** 2

    def joint_lnprior(self, x):
        return 0.0

    def get_lnlikelihood_from_params(self, x):
        return -self.get_cost_from_params(x) * self.n


@pytest.mark.unit
def test_the_joint_posterior_sums_the_likelihoods_and_counts_a_tied_prior_once():
    one = _BayesPart([1.0, 5.0], n=1, priors=[(0.0, 2.0), (4.0, 1.0)])
    two = _BayesPart([3.0], n=3, priors=[(0.0, 2.0)], hi=2.5)
    cost = SharedFitCost([one, two], [[0, 1], [0]], [0.0, 0.0])
    x = np.array([2.0, 5.0])
    lnlike = -(1.0 * 1) - (1.0 * 3)
    lnprior = -0.5 * (2.0 / 2.0) ** 2 - 0.5 * (1.0 / 1.0) ** 2   # the tied slot once
    assert cost.get_lnlikelihood_from_params(x) == pytest.approx(lnlike)
    assert cost.get_lnlikelihood_lnprior_from_params(x) == pytest.approx(lnlike + lnprior)
    # inside one part's bounds but not the other's: outside the tied slot's
    assert cost.get_lnlikelihood_lnprior_from_params(np.array([2.6, 5.0])) == -np.inf

    other = _BayesPart([3.0], n=3, priors=[(1.0, 2.0)])
    with pytest.raises(ValueError, match='different priors'):
        SharedFitCost([one, other], [[0, 1], [0]], [0.0, 0.0]).get_lnprior_from_params(x)


# --------------------------------------------------------------------------------------------
# a run
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_the_methods_flowchart_draws_a_shared_fit_step_with_its_method_and_target_values(library):
    '''Before it runs, the target counts the values its parts calibrate, and the step's box names
    its optimiser.'''
    path = _write(library, _raw(library, _shared_fit(library)))
    tex = workflow_methods_latex(path)
    picture = tex[tex.index(r'\begin{tikzpicture}'):tex.index(r'\end{tikzpicture}')]
    assert '2 calibrated values' in picture
    assert 'CMA-ES' in picture


@pytest.mark.integration
def test_a_tied_value_is_fitted_to_both_parts_data_in_one_fit_and_reaches_the_target(library,
                                                                                      tmp_path):
    obs_b = _parts(library)[1]['obs_data']
    path, out = _write(library, _raw(library, _shared_fit(library))), str(tmp_path / 'out')
    plan = plan_workflow(path)
    (entry,) = plan['steps']
    assert entry['id'] == 'both'
    assert [p['id'] for p in entry['parts']] == ['fit_a', 'fit_b']
    assert entry['tie'] == [['A/p', 'B/p']]
    assert sorted(c['target_parameterisation_name'] for c in entry['calibrates']) == [
        'A/p', 'B/p']

    result = run_calibration_workflow(path, output_dir=out)
    assert result['order'] == ['both']
    assert sorted(os.listdir(out)).count('fit_a') == 0
    assert sorted(os.listdir(os.path.join(out, 'both', 'parts'))) == ['fit_a', 'fit_b']
    with open(os.path.join(out, 'both', 'step_result.json')) as f:
        both = json.load(f)
    values = {r['target_parameterisation_name']: r['value'] for r in both['calibrated']}
    assert values['A/p'] == values['B/p'] == pytest.approx(_tied_p(), rel=1e-3)
    assert {r['joined_from'] for r in both['calibrated']} == {'fit_a', 'fit_b'}
    assert both['tied'] == [['fit_a: mod/p', 'fit_b: mod/p']]
    for part in ('fit_a', 'fit_b'):
        record = both['parts'][part]
        # the fit starts at the parts' model values (p = 1), not at a fit of the part alone
        # (whose cost would be below the tied fit's)
        assert record['start_cost'] > record['best_cost']
        assert os.path.dirname(record['param_id_output_dir']) == os.path.join(
            out, 'both', 'parts', part, 'param_id')
        assert os.path.isfile(os.path.join(record['param_id_output_dir'],
                                           'best_param_vals.npy'))

    merged = {r['parameterisation_name']: r for r in result['merged_parameters']}
    assert {merged[n]['from_step'] for n in ('A/p', 'B/p')} == {'both'}
    assert merged['A/p']['value'] == merged['B/p']['value']

    graph = provenance_graph(out)
    steps = [n for n in graph['nodes'] if n['id'] in ('both', 'fit_a', 'fit_b')]
    assert [n['id'] for n in steps] == ['both']
    assert 'fits fit_a, fit_b in one fit' in steps[0]['lines']
    assert 'fits parts fit\\_a and fit\\_b in one fit' in workflow_methods_latex(
        path, run_dir=out)

    status = workflow_status(path, out)['steps']
    assert list(status) == ['both'] and not status['both']['stale']
    with open(os.path.join(os.path.dirname(path), obs_b), 'a') as f:
        f.write('\n')
    assert workflow_status(path, out)['steps']['both']['stale']


@pytest.mark.integration
def test_a_part_of_a_shared_fit_step_is_viewed_with_the_shared_fit_and_its_history(library,
                                                                                tmp_path):
    path, out = _write(library, _raw(library, _shared_fit(library))), str(tmp_path / 'out')
    run_calibration_workflow(path, output_dir=out)
    with open(os.path.join(out, 'both', 'step_result.json')) as f:
        both = json.load(f)
    tied = next(r['value'] for r in both['calibrated'] if r['target_parameterisation_name'] == 'B/p')

    view = workflow_model(path, shared_fit_part_view('both', 'fit_b'), output_dir=out,
                          work_dir=str(tmp_path / 'views'))
    assert (view['kind'], view['step_id']) == ('step', 'both/fit_b')
    assert [(c['value'], c['from_step']) for c in view['calibrated']] == [(tied, 'both')]
    assert view['param_id_output_dir'] == both['parts']['fit_b']['param_id_output_dir']
    assert view['shared_fit'] == {'step': 'both', 'part': 'fit_b', 'best_cost': both['best_cost'],
                                  'start_cost': both['parts']['fit_b']['start_cost'],
                                  'param_id_output_dir': both['param_id_output_dir']}
    with open(view['parameters_path']) as f:
        assert repr(tied) in f.read()

    # the shared fit history reads as a calibration's, and each part carries its cost
    shared_fit = read_run_history(both['param_id_output_dir'])
    assert shared_fit['cost_history'] and len(shared_fit['param_labels']) == 1
    assert read_run_history(view['param_id_output_dir'])['cost_history'] == \
        shared_fit['cost_history']

    with pytest.raises(WorkflowError, match='view one of its parts'):
        workflow_model(path, 'both', output_dir=out, work_dir=str(tmp_path / 'views'))
    with pytest.raises(WorkflowError, match='view one of its parts'):
        workflow_model(path, 'both/missing', output_dir=out, work_dir=str(tmp_path / 'views'))


@pytest.mark.integration
def test_untied_parts_keep_their_own_answers(library, tmp_path):
    path, out = _write(library, _raw(library, _shared_fit(library, tie=()))), str(tmp_path / 'out')
    run_calibration_workflow(path, output_dir=out)
    with open(os.path.join(out, 'both', 'step_result.json')) as f:
        both = json.load(f)
    values = {r['target_parameterisation_name']: r['value'] for r in both['calibrated']}
    assert values == {'A/p': pytest.approx(2.0, rel=1e-3), 'B/p': pytest.approx(3.0, rel=1e-3)}
    assert both['tied'] == []


@pytest.mark.unit
def test_the_builder_adds_a_shared_fit_step_with_its_parts_inline(library):
    wf = WorkflowBuilder.load(library['twin_split'])
    fit_a, fit_b = _parts(library)
    for id in ('fit_a', 'fit_b'):
        wf.remove_step(id)
    here = os.path.dirname(library['twin_split'])
    given = [dict(part, **{k: os.path.join(here, part[k]) for k in ('obs_data', 'params_for_id')})
             for part in (fit_a, fit_b)]
    with open(given[1]['obs_data']) as f:
        obs_b = json.load(f)
    part_b = dict(given[1], obs_data=obs_b, settings={'optimiser_options': {'max_eval': 7}})
    part_b.pop('model')
    assert wf.add_shared_fit('both', [given[0], part_b], tie=[['A/p', 'B/p']],
                             settings={'param_id_method': 'CMA-ES'}) == 'both'
    written = wf.to_dict()['steps'][-1]
    assert written == {
        'id': 'both', 'kind': 'shared_fit', 'settings': {'param_id_method': 'CMA-ES'},
        'parts': [fit_a, {'id': 'fit_b', 'model': written['parts'][1]['model'],
                          'obs_data': 'data/both_fit_b_obs_data.json',
                          'params_for_id': fit_b['params_for_id'],
                          'settings': {'optimiser_options': {'max_eval': 7}}}],
        'tie': [['A/p', 'B/p']]}
    # a part names no model: the target
    assert written['parts'][1]['model'] == wf.to_dict()['target']
    wf.write()
    with open(os.path.join(wf.directory, 'data', 'both_fit_b_obs_data.json')) as f:
        assert json.load(f) == obs_b
    assert WorkflowBuilder.load(wf.path).to_dict() == wf.to_dict()
    with pytest.raises(WorkflowError):
        wf.add_shared_fit('one', given[:1])
    with pytest.raises(WorkflowError, match="'b/c' is not in the form"):
        wf.add_shared_fit('two', [given[0], dict(given[1], id='b/c')])


@pytest.mark.integration
def test_a_shared_fit_step_samples_its_parts_posterior_under_mcmc(library, tmp_path, monkeypatch):
    '''The shared fit step's cost, on its parts' MCMC likelihoods (obs_data weights flattened, as
    each part's own MCMC has them), is the sum of the parts' log posteriors with the tied p's
    uniform prior once, and emcee sampling it centres on the tied p.'''
    emcee = pytest.importorskip('emcee')
    import libcuflynx.param_id.shared_fit_cost as shared_fit_cost
    from libcuflynx.param_id.paramID import MCMC

    built = []

    class Recorded(shared_fit_cost.SharedFitCost):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(shared_fit_cost, 'SharedFitCost', Recorded)
    path, out = _write(library, _raw(library, _shared_fit(library))), str(tmp_path / 'out')
    run_calibration_workflow(path, output_dir=out)
    (fit,) = built
    parts = [MCMC.from_param_id(part, UQ_options={'num_steps': 1, 'num_walkers': 2})
             for part in fit.parts]
    posterior = SharedFitCost(parts, fit.slots, fit.param_init)

    for p in (_tied_p(), 0.99 * _tied_p(), 2.2):
        x = np.array([p])
        separate = [part.get_lnlikelihood_lnprior_from_params(posterior.part_vals(x, i))
                    for i, part in enumerate(parts)]
        assert posterior.get_lnlikelihood_lnprior_from_params(x) == pytest.approx(sum(separate))
        assert posterior.get_lnprior_from_params(x) == 0.0    # uniform, inside the bounds

    np.random.seed(0)
    walkers = _tied_p() * (1 + 1e-3 * np.random.randn(8, 1))
    sampler = emcee.EnsembleSampler(8, 1, posterior.get_lnlikelihood_lnprior_from_params)
    sampler.run_mcmc(walkers, 300)
    samples = sampler.get_chain(discard=100, flat=True)[:, 0]
    assert np.all(np.isfinite(sampler.get_log_prob()))
    assert samples.mean() == pytest.approx(_tied_p(), abs=3 * samples.std())
    assert samples.std() < 0.01 * _tied_p()



def _shared_fit_uq(**more):
    return dict({'id': 'both_uq', 'kind': 'uq', 'result_from': 'both',
                 'settings': {'UQ_options': {'num_steps': 300, 'num_walkers': 4,
                                             'burn_in': 0.5,
                                             'posterior_predictive': False}}}, **more)


@pytest.mark.unit
def test_a_uq_step_on_a_shared_fit_step_names_no_model(library):
    workflow = parse_workflow(_raw(library, _shared_fit(library), _shared_fit_uq()), path=library['twin_split'])
    uq = workflow.step('both_uq')
    assert (uq.kind, uq.model, uq.obs_data, uq.result_from) == ('uq', None, None, 'both')
    assert [s.id for s in workflow.topological_order()][-1] == 'both_uq'


@pytest.mark.unit
@pytest.mark.parametrize('step, match', [
    (_shared_fit_uq(result_from='guess'), 'with no model samples a shared fit step'),
    ({'id': 'both_uq', 'kind': 'uq', 'settings': {'UQ_options': {}}},
     'with no model samples a shared fit step'),
    (_shared_fit_uq(obs_data='x.json'), 'samples the shared fit step "both" on its parts'),
    (_shared_fit_uq(fixed_from=['guess']), 'samples the shared fit step "both" on its parts'),
])
def test_a_uq_step_with_no_model_is_refused_unless_on_a_shared_fit_step(library, step, match):
    guess = {'id': 'guess', 'kind': 'set', 'set': [
        {'parameter': 'C/q', 'value': 2.0, 'reason': 'a guess'}]}
    with pytest.raises(WorkflowError, match=match):
        parse_workflow(_raw(library, guess, _shared_fit(library), step),
                       path=library['twin_split'])


@pytest.mark.integration
def test_a_uq_step_samples_a_shared_fit_steps_posterior(library, tmp_path):
    '''A uq step whose result_from is the shared fit step samples the joint posterior of its parts
    from the shared fit (MCMC) and stores it under the tied target value: centred on the tied p,
    with the shared fit step's names and bounds, and as wide as the Gaussian posterior of the
    summed likelihoods, 1/sqrt(sum over parts of (dy/dp / std)^2): averaging the parts'
    likelihoods would make it sqrt(2) wider, counting each twice sqrt(2) narrower.'''
    pytest.importorskip('emcee')
    from libcuflynx.calibration_workflow.distributions import StoredDistribution
    uq = _shared_fit_uq()
    uq['settings']['UQ_options'].update(num_steps=1000, num_walkers=8)
    raw = _raw(library, _shared_fit(library), uq)
    raw.setdefault('settings', {})['operation_funcs_external_path'] = 'my_ops.py'
    path = _write(library, raw)
    with open(os.path.join(os.path.dirname(path), 'my_ops.py'), 'w') as f:
        f.write('def my_op(x):\n    return x\n')
    out = str(tmp_path / 'out')
    np.random.seed(0)
    run_calibration_workflow(path, output_dir=out)
    with open(os.path.join(out, 'both_uq', 'step_result.json')) as f:
        result = json.load(f)
    with open(os.path.join(out, 'both', 'step_result.json')) as f:
        both = json.load(f)
    assert result['method'] == 'mcmc' and result['at_source'] == 'both'
    assert result['at'] == pytest.approx(both['best_fit'])
    stored = StoredDistribution.load(result['distribution_dir'])
    assert len(stored.parameters) == 1
    samples = stored.samples[:, 0]
    assert samples.mean() == pytest.approx(_tied_p(), abs=3 * samples.std())
    p = _tied_p()
    width = ((2 * 2 * p / STD_A) ** 2 + (3 * 2 * p / STD_B) ** 2) ** -0.5   # y = 2p^2, 3p^2
    assert samples.std() == pytest.approx(width, rel=0.12)
    assert os.path.isfile(os.path.join(result['uq_output_dir'], 'mcmc_chain.npy'))

    # restarted, the chain goes on from its last step, also in a copy of the study, which reads
    # nothing of the original (#1001): it is gone
    chain_path = os.path.join(result['uq_output_dir'], 'mcmc_chain.npy')
    first = np.load(chain_path)
    copy = str(tmp_path / 'copy')
    for name in ('library', 'out'):
        shutil.copytree(str(tmp_path / name), os.path.join(copy, name))
        shutil.rmtree(str(tmp_path / name))
    path, out, chain_path = (os.path.join(copy, os.path.relpath(p, str(tmp_path)))
                             for p in (path, out, chain_path))
    with open(path) as f:
        raw = json.load(f)
    raw['steps'][-1]['settings']['UQ_options'].update(num_steps=1004, restart=True)
    with open(path, 'w') as f:
        json.dump(raw, f)
    run_calibration_workflow(path, output_dir=out, from_step='both_uq')
    chain = np.load(chain_path)
    assert len(chain) == 1004
    np.testing.assert_array_equal(chain[:1000], first)


@pytest.mark.integration
def test_a_uq_step_samples_a_shared_fit_whose_study_was_moved(tmp_path):
    '''After the folder of a workflow and its results is moved, a uq step on its shared fit
    runs alone, on the parts' files in the new folder (#1001).'''
    pytest.importorskip('emcee')
    study = tmp_path / 'study'
    library = build_workflow_library(str(study / 'library'))
    uq = _shared_fit_uq()
    uq['settings']['UQ_options'].update(num_steps=20)
    path = _write(library, _raw(library, _shared_fit(library), uq))
    run_calibration_workflow(path, output_dir=str(study / 'out'), only='both')
    moved = tmp_path / 'moved'
    os.rename(study, moved)
    run_calibration_workflow(str(moved / os.path.relpath(path, study)),
                             output_dir=str(moved / 'out'), from_step='both_uq')
    with open(moved / 'out' / 'both_uq' / 'step_result.json') as f:
        text = f.read()
    assert json.loads(text)['status'] == 'done'
    assert str(study) not in text


@pytest.mark.unit
def test_the_builder_adds_a_uq_step_on_a_shared_fit_step(library):
    wf = WorkflowBuilder.load(library['twin_split'])
    for id in ('fit_a', 'fit_b'):
        wf.remove_step(id)
    here = os.path.dirname(library['twin_split'])
    wf.add_shared_fit('both', [
        dict(part, **{k: os.path.join(here, part[k]) for k in ('obs_data', 'params_for_id')})
        for part in _parts(library)], tie=[['A/p', 'B/p']])
    wf.add_uq('both_uq', result_from='both', uq_options={'num_steps': 10})
    assert wf.to_dict()['steps'][-1] == {
        'id': 'both_uq', 'kind': 'uq', 'result_from': 'both',
        'settings': {'UQ_options': {'num_steps': 10}}}
