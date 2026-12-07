"""The check, before a chained emulator is trained, that its emulator_ranges cover the
values in the obs_data files in resources_dir (libcuflynx.emulators.obs_coverage)."""

import json
import os
from types import SimpleNamespace

import pytest

from libcuflynx.emulators.obs_coverage import (check_obs_data_coverage, coverage_report,
                                               obs_data_files)
from libcuflynx.errors import CAInputError

from test_subexperiment_samples import Q, _doc, _infos

# the steps protocol: baseline, step, baseline, step, baseline; emulator_ranges give
# baseline a pre_times range 1-3 and step sim_times 0.5-3.5 and q 0-6


def _ranges():
    return _doc()['protocol_info']['emulator_ranges']


def _write(directory, name, doc):
    path = os.path.join(directory, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(doc, f)
    return path


def _pi(doc):
    return doc['protocol_info']


@pytest.mark.unit
def test_values_inside_the_ranges_pass(tmp_path):
    doc = _doc()
    _pi(doc)['sim_times'][0][1] = 3.5            # a range's ends are inside it
    _pi(doc)['params_to_change'][Q][0][3] = 0.0
    _pi(doc)['pre_times'] = [1.0]
    _write(tmp_path / 'res', 'a/obs.json', doc)
    checked, failed, skipped = coverage_report(_ranges(), str(tmp_path / 'res'))
    assert len(checked) == 1 and failed == {} and skipped == []
    check_obs_data_coverage(_ranges(), str(tmp_path / 'res'))


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda d: _pi(d)['sim_times'][0].__setitem__(3, 4.0),
     r"\[0\]\[3\] step: sim_times 4.0 outside 0.5-3.5"),
    (lambda d: _pi(d)['params_to_change'][Q][0].__setitem__(1, 7.0),
     r"\[0\]\[1\] step: benchmark/q 7.0 outside 0.0-6.0"),
    (lambda d: _pi(d).__setitem__('pre_times', [5.0]),
     r"experiment 0: pre_time 5.0 outside 1.0-3.0"),
])
def test_a_value_outside_the_ranges_is_refused(tmp_path, change, message):
    doc = _doc()
    change(doc)
    _write(tmp_path / 'res', 'sub/obs_bad.json', doc)
    _write(tmp_path / 'res', 'obs_good.json', _doc())
    with pytest.raises(CAInputError, match=r'1 of the 2 obs_data file\(s\)') as error:
        check_obs_data_coverage(_ranges(), str(tmp_path / 'res'))
    assert 'sub/obs_bad.json' in str(error.value) and 'obs_good.json' not in str(error.value)
    assert 'check_obs_data_coverage: false' in str(error.value)
    with pytest.raises(CAInputError, match=message):
        check_obs_data_coverage(_ranges(), str(tmp_path / 'res'))


@pytest.mark.unit
def test_only_ranged_values_are_checked(tmp_path):
    """Values without a range, and types without ranges (another emulator's), are not
    looked at; every experiment is, whether a data_item reads it or not."""
    doc = _doc()
    pi = _pi(doc)
    pi['sim_times'][0][0] = 50.0                        # baseline has no sim_times range
    pi['params_to_change'][Q][0][2] = 9.0               # ... nor a q range
    pi['subexperiment_types'][0][4] = 'ramp'            # another emulator's type
    pi['sim_times'][0][4] = 99.0
    pi['params_to_change']['benchmark/p'] = [[9.0] * 5]
    _write(tmp_path, 'obs.json', doc)
    assert coverage_report(_ranges(), str(tmp_path))[1] == {}

    pi['pre_times'] = pi['pre_times'] * 2
    pi['sim_times'].append([1.0, 9.0, 1.0, 1.0, 1.0])  # an experiment no data_item reads
    pi['subexperiment_types'].append(['baseline', 'step', 'baseline', 'step', 'baseline'])
    pi['params_to_change'] = {k: v * 2 for k, v in pi['params_to_change'].items()}
    _write(tmp_path, 'obs.json', doc)
    assert coverage_report(_ranges(), str(tmp_path))[1][os.path.join(str(tmp_path), 'obs.json')] \
        == ['[1][1] step: sim_times 9.0 outside 0.5-3.5']


@pytest.mark.unit
def test_files_without_ranged_types_and_the_training_file_are_skipped(tmp_path):
    untyped = _doc()
    del _pi(untyped)['subexperiment_types'], _pi(untyped)['emulator_ranges']
    _pi(untyped)['sim_times'][0][1] = 99.0
    other = _doc()
    _pi(other)['subexperiment_types'] = [['rest', 'ramp', 'rest', 'ramp', 'rest']]
    _pi(other)['sim_times'][0][1] = 99.0
    training = _doc()
    _pi(training)['sim_times'][0][1] = 99.0       # the training file's own values are drawn over
    _write(tmp_path, 'untyped_obs.json', untyped)
    _write(tmp_path, 'other_obs.json', other)
    train_path = _write(tmp_path, 'training_obs.json', training)
    _write(tmp_path, 'model_parameters.json', {'aorta': {'C': 1.0}})
    with open(tmp_path / 'broken.json', 'w') as f:
        f.write('{not json')
    assert [os.path.basename(p) for p, _ in obs_data_files(str(tmp_path), [train_path])] == \
        ['other_obs.json', 'untyped_obs.json']
    checked, failed, skipped = coverage_report(_ranges(), str(tmp_path), [train_path])
    assert checked == [] and failed == {} and len(skipped) == 2
    check_obs_data_coverage(_ranges(), str(tmp_path), exclude=[train_path])
    check_obs_data_coverage(_ranges(), str(tmp_path / 'missing'))      # no folder, no check


class _StateHelper:
    def get_state_names(self):
        return ['benchmark/x', 'benchmark/y']

    def get_state_values(self):
        return [0.0, 0.0]


def _trainer(tmp_path, settings, obs_data_dir):
    obs_info, protocol_info = _infos(_doc(), tmp_path)
    pid = SimpleNamespace(sim_helper=_StateHelper(), obs_info=obs_info,
                          protocol_info=protocol_info)
    return SimpleNamespace(pid=pid, settings=settings, comm=None, rank=0,
                           _setting=lambda name, default: settings.get(name, default),
                           output_directory=lambda: str(tmp_path / 'emulator'),
                           obs_data_dir=obs_data_dir, training_obs_path=None)


@pytest.mark.unit
def test_training_refuses_before_any_simulation(tmp_path, monkeypatch):
    from libcuflynx.emulators import chained_emulator

    def no_training(*args, **kwargs):
        raise AssertionError('training simulated before the obs_data check')

    monkeypatch.setattr(chained_emulator, 'collect_training_set', no_training)
    bad = _doc()
    _pi(bad)['sim_times'][0][3] = 10.0
    _write(tmp_path / 'res', 'obs.json', bad)
    with pytest.raises(CAInputError, match=r'sim_times 10.0 outside 0.5-3.5'):
        chained_emulator.train_chained(_trainer(tmp_path, {}, str(tmp_path / 'res')))
    # turned off, training goes on to simulate
    trainer = _trainer(tmp_path, {'check_obs_data_coverage': False}, str(tmp_path / 'res'))
    trainer.num_train_samples, trainer.num_procs = 4, 1
    trainer.design, trainer.progress = (lambda n: None), None
    with pytest.raises(AssertionError, match='training simulated'):
        chained_emulator.train_chained(trainer)
