"""UQ_options restart, start_from and start_width, on an analytic posterior (no model)."""
import glob
import json
import os
import shutil

import numpy as np
import pytest

import libcuflynx.param_id.paramID as paramID
from libcuflynx.errors import CAInputError
from libcuflynx.param_id.paramID import MCMC


class _Norm:
    def normalise(self, vals):
        return np.asarray(vals, dtype=float)

    unnormalise = normalise


class _Engine(MCMC):
    def __init__(self, output_dir, names=('m/a', 'm/b'), best=None, **options):
        self.UQ_options = {'library': 'emcee', 'num_walkers': 8, 'num_steps': 20, **options}
        self.num_params = len(names)
        self.param_norm_obj = _Norm()
        self.best_param_vals = best
        self.param_id_info = {'param_names': [[n] for n in names]}
        self.output_dir = str(output_dir)
        self.starts = []

    def get_lnlikelihood_lnprior_from_params(self, param_vals):
        vals = np.asarray(param_vals)
        if np.any((vals < 0) | (vals > 1)):
            return -np.inf
        return -0.5 * float(np.sum(((vals - 0.5) / 0.1) ** 2))

    def _sample(self, initial_state, **kwargs):
        self.starts.append(np.array(initial_state))
        return super()._sample(initial_state, **kwargs)

    def save_mcmc_statistics(self, flat_samples):
        self.stats = flat_samples


def _run(monkeypatch, *args, **kwargs):
    engine = _Engine(*args, **kwargs)
    monkeypatch.setattr(paramID, 'mcmc_object', engine, raising=False)
    engine.run()
    return engine, np.load(engine.mcmc_chain_path())


def test_a_restart_continues_the_saved_chain_to_num_steps(monkeypatch, tmp_path):
    _, first = _run(monkeypatch, tmp_path)
    engine, whole = _run(monkeypatch, tmp_path, num_steps=50, restart=True, chain_save_every=7)

    assert first.shape == (20, 8, 2) and whole.shape == (50, 8, 2)
    np.testing.assert_array_equal(whole[:20], first)
    np.testing.assert_array_equal(engine.starts[0], first[-1])
    assert np.any(whole[20:] != first[-1]), 'the chain moves on after the restart'
    np.testing.assert_array_equal(engine.stats, whole[25:].reshape(-1, 2),
                                  err_msg='burn_in counts from the start of the whole chain')


def test_a_checkpoint_after_a_restart_holds_the_earlier_steps(monkeypatch, tmp_path):
    """A second kill, before the restarted run ends, must not lose the first run's steps."""
    _, first = _run(monkeypatch, tmp_path)
    saved = []
    save = paramID.save_chain_atomically
    monkeypatch.setattr(paramID, 'save_chain_atomically',
                        lambda path, samples: (saved.append(len(samples)), save(path, samples)))
    _run(monkeypatch, tmp_path, num_steps=30, restart=True, chain_save_every=4)
    assert saved == [24, 28, 30]


def test_restarting_a_finished_chain_samples_nothing(monkeypatch, tmp_path):
    _, first = _run(monkeypatch, tmp_path)
    engine, again = _run(monkeypatch, tmp_path, restart=True)
    np.testing.assert_array_equal(again, first)
    assert engine.starts == [] and engine.stats.shape == (80, 2)


def test_without_restart_a_new_chain_replaces_the_saved_one(monkeypatch, tmp_path):
    _, first = _run(monkeypatch, tmp_path)
    _, second = _run(monkeypatch, tmp_path)
    assert second.shape == first.shape and np.any(second != first)


@pytest.mark.parametrize('change, message', [
    (dict(names=('m/b', 'm/a')), 'sampled'),
    (dict(num_walkers=10), 'walkers'),
    (dict(library='pymc'), 'cannot continue'),
    (dict(library='zeus'), 'cannot continue'),
])
def test_a_restart_refuses_a_chain_of_another_run(monkeypatch, tmp_path, change, message):
    _run(monkeypatch, tmp_path)
    with pytest.raises(CAInputError, match=message):
        _run(monkeypatch, tmp_path, num_steps=50, restart=True, **change)


def test_a_new_run_killed_before_it_saves_leaves_the_saved_chain_its_parameters(monkeypatch,
                                                                               tmp_path):
    _, chain = _run(monkeypatch, tmp_path)
    with monkeypatch.context() as patch:
        def killed(self, params):
            raise KeyboardInterrupt
        patch.setattr(_Engine, 'get_lnlikelihood_lnprior_from_params', killed)
        with pytest.raises(KeyboardInterrupt):
            _run(monkeypatch, tmp_path, names=('m/b', 'm/a'))
    with pytest.raises(CAInputError, match='sampled'):
        _run(monkeypatch, tmp_path, num_steps=50, restart=True, names=('m/b', 'm/a'))
    _, continued = _run(monkeypatch, tmp_path, num_steps=50, restart=True)
    np.testing.assert_array_equal(continued[:20], chain)


def test_a_chain_never_has_the_names_of_another_run_beside_it(monkeypatch, tmp_path):
    """Killed while its first chain is saved, a run of other parameters leaves no chain."""
    _run(monkeypatch, tmp_path)
    with monkeypatch.context() as patch:
        def killed(path, samples):
            raise KeyboardInterrupt
        patch.setattr(paramID, 'save_chain_atomically', killed)
        with pytest.raises(KeyboardInterrupt):
            _run(monkeypatch, tmp_path, names=('m/b', 'm/a'))
    with pytest.raises(CAInputError, match='no chain to continue'):
        _run(monkeypatch, tmp_path, num_steps=50, restart=True, names=('m/b', 'm/a'))


def test_a_restart_refuses_a_missing_chain_and_one_outside_the_bounds(monkeypatch, tmp_path):
    with pytest.raises(CAInputError, match='no chain to continue'):
        _run(monkeypatch, tmp_path, restart=True)
    _, chain = _run(monkeypatch, tmp_path)
    np.save(tmp_path / 'mcmc_chain.npy', chain + 1)
    with pytest.raises(CAInputError, match='outside the bounds'):
        _run(monkeypatch, tmp_path, num_steps=50, restart=True)


@pytest.mark.parametrize('as_folder', [True, False])
def test_the_walkers_start_around_a_saved_best_fit(tmp_path, as_folder):
    fit = tmp_path / 'fit'
    fit.mkdir()
    np.save(fit / 'best_param_vals.npy', [0.3, 0.7])
    (fit / 'param_names.csv').write_text('m/a\nm/b\n')
    path = fit if as_folder else fit / 'best_param_vals.npy'
    start = _Engine(tmp_path, best=np.array([0.9, 0.9]), num_walkers=400, start_width=0.02,
                    start_from=str(path))._starting_positions(1)
    np.testing.assert_allclose(start.mean(axis=0), [0.3, 0.7], atol=0.005)
    np.testing.assert_allclose(start.std(axis=0), 0.02, rtol=0.2)


def test_a_saved_fit_of_other_parameters_is_refused(tmp_path):
    np.save(tmp_path / 'best_param_vals.npy', [0.3, 0.7])
    (tmp_path / 'param_names.csv').write_text('m/b\nm/a\n')
    with pytest.raises(CAInputError, match='the fit in'):
        _Engine(tmp_path, start_from=str(tmp_path))._starting_positions(1)
    with pytest.raises(CAInputError, match='no saved best fit'):
        _Engine(tmp_path, start_from=str(tmp_path / 'other'))._starting_positions(1)


@pytest.mark.parametrize('num_procs, width', [(1, 0.01), (4, 0.1)])
def test_the_default_width_is_unchanged(tmp_path, num_procs, width):
    engine = _Engine(tmp_path, best=np.array([0.5, 0.5]), num_walkers=2000)
    np.testing.assert_allclose(engine._starting_positions(num_procs).std(axis=0), width, rtol=0.1)


@pytest.mark.parametrize('width', [0, -0.1, 2, 'wide'])
def test_a_width_outside_its_range_is_refused(tmp_path, width):
    with pytest.raises(CAInputError, match='start_width'):
        _Engine(tmp_path, start_width=width)._starting_positions(1)


def test_an_error_on_rank_0_is_raised_on_every_rank(tmp_path):
    """A worker that went on to wait in the pool would hang the run."""
    class Comm:
        def __init__(self, rank):
            self.rank = rank

        def Get_rank(self):
            return self.rank

        def Get_size(self):
            return 2

        def bcast(self, obj, root=0):
            return obj if self.rank == 0 else (None, CAInputError('from rank 0'))

    for rank in (0, 1):
        with pytest.raises(CAInputError):
            _Engine(tmp_path, restart=True)._start(Comm(rank))


def test_the_chain_parameters_are_written_beside_the_chain(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path)
    with open(os.path.join(tmp_path, paramID.MCMC_CHAIN_PARAMS_FILE)) as f:
        assert json.load(f) == [['m/a'], ['m/b']]


# --- in a calibration workflow ----------------------------------------------------------------

def _workflow(tmp_path, monkeypatch, uq_options, std=0.05, fail=False, **step):
    """Run a one-step uq workflow on the heat1d example into ``tmp_path/out``; its chain."""
    from libcuflynx.calibration_workflow import run_calibration_workflow
    example = os.path.join(os.path.dirname(__file__), '..', 'funcs_user', 'example_model_external')
    folder = tmp_path / 'wf'
    folder.mkdir(exist_ok=True)
    for name in ('heat1d_model.py', 'heat1d_params_for_id.json'):
        shutil.copy(os.path.join(example, name), folder / name)
    with open(os.path.join(example, 'heat1d_obs_data.json')) as f:
        obs = json.load(f)
    for item in obs['data_items']:
        item.update(std=std, cost_type='gaussian_MLE')
    (folder / 'obs.json').write_text(json.dumps(obs))
    with open(os.path.join(example, 'heat1d_calibration_workflow.json')) as f:
        shipped = json.load(f)
    fit = next(s for s in shipped['steps'] if s.get('model'))
    raw = {key: value for key, value in shipped.items() if key != 'steps'}
    raw['steps'] = [dict({'id': 'uq', 'kind': 'uq', 'model': fit['model'], 'obs_data': 'obs.json',
                          'params_for_id': 'heat1d_params_for_id.json',
                          'settings': {'dt': 0.01, 'UQ_options': dict(
                              {'num_walkers': 6, 'posterior_predictive': False}, **uq_options)}},
                         **step)]
    path = folder / 'workflow.json'
    path.write_text(json.dumps(raw))
    out = tmp_path / 'out'
    with monkeypatch.context() as patch:
        if fail:
            def stop(self):
                raise RuntimeError('stopped')
            patch.setattr(paramID.MCMC, 'run', stop)
        run_calibration_workflow(str(path), output_dir=str(out))
    found = glob.glob(str(out / 'uq' / 'uq' / '**' / 'mcmc_chain.npy'), recursive=True)
    assert len(found) == 1 and not (out / 'uq.chain').exists()
    return np.load(found[0])


def test_a_uq_step_continues_its_chain(tmp_path, monkeypatch):
    """The step empties its directory when it runs again; the chain is kept through that, also
    when the step stops before it samples."""
    first = _workflow(tmp_path, monkeypatch, {'num_steps': 6})
    with pytest.raises(Exception, match='stopped'):
        _workflow(tmp_path, monkeypatch, {'num_steps': 10, 'restart': True}, fail=True)
    chain = _workflow(tmp_path, monkeypatch, {'num_steps': 10, 'restart': True})
    assert chain.shape == (10,) + first.shape[1:]
    np.testing.assert_array_equal(chain[:6], first)


def test_a_uq_step_refuses_to_continue_the_chain_of_another_posterior(tmp_path, monkeypatch):
    first = _workflow(tmp_path, monkeypatch, {'num_steps': 6})
    with pytest.raises(Exception, match='sampled with other obs_data'):
        _workflow(tmp_path, monkeypatch, {'num_steps': 10, 'restart': True}, std=0.1)
    # kept, so the workflow that sampled it can still go on
    chain = _workflow(tmp_path, monkeypatch, {'num_steps': 10, 'restart': True})
    np.testing.assert_array_equal(chain[:6], first)
    # and gone once a new chain is started
    assert len(_workflow(tmp_path, monkeypatch, {'num_steps': 4}, std=0.1)) == 4


#: heat/k and heat/u_D of the heat1d example, inside their bounds
START = np.array([0.5, 0.0])


def _start_fit(folder, values):
    folder.mkdir(exist_ok=True)
    np.save(folder / 'best_param_vals.npy', values)


@pytest.mark.parametrize('as_folder', [True, False])
def test_a_uq_step_is_stale_when_the_fit_it_starts_from_changes(tmp_path, monkeypatch, as_folder):
    from libcuflynx.calibration_workflow import workflow_status
    fit = tmp_path / 'fit'
    _start_fit(fit, START)
    path = fit if as_folder else fit / 'best_param_vals.npy'
    _workflow(tmp_path, monkeypatch, {'num_steps': 4, 'start_from': str(path)})

    def stale():
        return workflow_status(str(tmp_path / 'wf' / 'workflow.json'),
                               output_dir=str(tmp_path / 'out'))['steps']['uq']['stale']
    assert not stale()
    _start_fit(fit, START + 0.01)
    assert stale()


def test_a_relative_start_from_is_from_the_workflow_files_folder(tmp_path, monkeypatch):
    """Whatever the current folder is; the builder reads and writes it so too, and a packed
    workflow holds the fit, so its results are those of the workflow it was packed from."""
    from libcuflynx.calibration_workflow import WorkflowBuilder, pack_workflow, workflow_status
    fit = tmp_path / 'fit'
    _start_fit(fit, START)
    (fit / 'param_names.csv').write_text('heat/k\nheat/u_D\n')
    (fit / 'other.txt').write_text('not needed')
    (tmp_path / 'elsewhere').mkdir()
    monkeypatch.chdir(tmp_path / 'elsewhere')
    _workflow(tmp_path, monkeypatch, {'num_steps': 4, 'start_from': '../fit'})

    source = str(tmp_path / 'wf' / 'workflow.json')
    out = str(tmp_path / 'out')
    assert not workflow_status(source, output_dir=out)['steps']['uq']['stale']
    built = WorkflowBuilder.load(source)
    assert built.to_dict()['steps'][0]['settings']['UQ_options']['start_from'] == '../fit'

    pack = tmp_path / 'packed' / 'deep'
    packed = pack_workflow(source, str(pack))['workflow']
    with open(packed) as f:
        start_from = json.load(f)['steps'][0]['settings']['UQ_options']['start_from']
    assert start_from == os.path.join('settings', 'start_from', '1', 'best_param_vals.npy')
    np.testing.assert_array_equal(np.load(pack / start_from), START)
    assert sorted(os.listdir(pack / 'settings' / 'start_from' / '1')) == [
        'best_param_vals.npy', 'param_names.csv']
    shutil.rmtree(fit)
    assert not workflow_status(packed, output_dir=out)['steps']['uq']['stale']


def test_a_uq_step_that_gains_a_start_from_is_stale(tmp_path, monkeypatch):
    from libcuflynx.calibration_workflow import workflow_status
    _start_fit(tmp_path / 'fit', START)
    _workflow(tmp_path, monkeypatch, {'num_steps': 4})
    path = tmp_path / 'wf' / 'workflow.json'
    raw = json.loads(path.read_text())
    raw['steps'][0]['settings']['UQ_options']['start_from'] = '../fit'
    path.write_text(json.dumps(raw))
    assert workflow_status(str(path), output_dir=str(tmp_path / 'out'))['steps']['uq']['stale']


def test_a_uq_step_continues_its_chain_when_the_fit_it_started_from_changed(tmp_path, monkeypatch):
    fit = tmp_path / 'fit'
    _start_fit(fit, START)
    first = _workflow(tmp_path, monkeypatch, {'num_steps': 6, 'start_from': str(fit)})
    _start_fit(fit, START + 0.01)
    chain = _workflow(tmp_path, monkeypatch,
                      {'num_steps': 10, 'start_from': str(fit), 'restart': True})
    assert len(chain) == 10
    np.testing.assert_array_equal(chain[:6], first)


def test_a_uq_step_continues_its_chain_after_the_study_moved(tmp_path, monkeypatch):
    """Its files are compared by their contents, not by where they are."""
    def run(root, **options):
        return _workflow(root, monkeypatch, {}, settings={
            'dt': 0.01, 'operation_funcs_external_path': 'my_ops.py',
            'UQ_options': {'num_walkers': 6, 'posterior_predictive': False, **options}})

    (tmp_path / 'a' / 'wf').mkdir(parents=True)
    (tmp_path / 'a' / 'wf' / 'my_ops.py').write_text('def my_op(x):\n    return x\n')
    first = run(tmp_path / 'a', num_steps=6)
    shutil.move(tmp_path / 'a', tmp_path / 'b')
    chain = run(tmp_path / 'b', num_steps=10, restart=True)
    assert len(chain) == 10
    np.testing.assert_array_equal(chain[:6], first)

    (tmp_path / 'b' / 'wf' / 'my_ops.py').write_text('def my_op(x):\n    return 2 * x\n')
    with pytest.raises(Exception, match='sampled with other operation_funcs'):
        run(tmp_path / 'b', num_steps=12, restart=True)


def test_a_uq_step_with_no_chain_cannot_restart(tmp_path, monkeypatch):
    with pytest.raises(Exception, match='no saved chain'):
        _workflow(tmp_path, monkeypatch, {'num_steps': 6, 'restart': True})


def test_a_calibration_step_cannot_restart_its_chain(tmp_path, monkeypatch):
    with pytest.raises(Exception, match='calibrates again before it samples'):
        _workflow(tmp_path, monkeypatch, {'num_steps': 6, 'restart': True}, kind='calibration',
                  store_distribution=True)
