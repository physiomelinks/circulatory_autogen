"""A run's times come from its obs_data's protocol_info, not from user_inputs (#597)."""
import json
import os

import pytest
import yaml

from libcuflynx.errors import CAInputError
from libcuflynx.parsers import PrimitiveParsers
from libcuflynx.parsers.PrimitiveParsers import (
    UserInputsError, YamlFileParser, protocol_times, refuse_unknown_user_inputs_keys,
    user_inputs_as_written)
from libcuflynx.scripts import init_script
from libcuflynx.upgrade import main as upgrade_main, upgrade_user_inputs

pytestmark = pytest.mark.unit


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The cuflynx-init starter as the user directory and the current directory."""
    init_script.write_starter(tmp_path)
    monkeypatch.setenv('CUFLYNX_USER_DIR', str(tmp_path))
    monkeypatch.setattr(PrimitiveParsers, 'user_inputs_dir', str(tmp_path / 'user_run_files'))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _yaml(study):
    return study / 'user_run_files' / 'user_inputs.yaml'


def _obs(study):
    return study / 'resources' / '3compartment_obs_data.json'


def _set_protocol(path, pre_times, sim_times, data_items=None):
    doc = json.loads(path.read_text())
    doc['protocol_info'].update(pre_times=pre_times, sim_times=sim_times,
                                params_to_change={})
    if data_items is not None:
        doc['data_items'] = data_items
    path.write_text(json.dumps(doc))


def test_a_run_takes_its_times_from_its_obs_data(study):
    _set_protocol(_obs(study), [7.0, 1.0], [[3.0, 4.0], [5.0]])
    parsed = YamlFileParser().parse_user_inputs_file(None, obs_path_needed=True)
    assert (parsed['pre_time'], parsed['sim_time']) == (7.0, 3.0)


@pytest.mark.parametrize('key', ['pre_time', 'sim_time'])
def test_a_user_inputs_file_that_sets_a_time_is_refused(study, key):
    path = _yaml(study)
    path.write_text(path.read_text() + f'{key}: 2\n')
    with pytest.raises(UserInputsError, match=f'{key}.*cuflynx-upgrade user-inputs'):
        YamlFileParser().parse_user_inputs_file(None, obs_path_needed=True)
    with pytest.raises(UserInputsError, match='cuflynx-upgrade user-inputs'):
        refuse_unknown_user_inputs_keys({key: 2}, 'given.yaml')


def test_times_set_in_code_win_over_the_obs_data(study):
    obs = str(_obs(study))
    assert protocol_times({'param_id_obs_path': obs}) == (20.0, 2.0)
    assert protocol_times({'param_id_obs_path': obs, 'sim_time': 9.0}) == (20.0, 9.0)
    assert protocol_times({'param_id_obs_path': obs, 'pre_time': 1.0, 'sim_time': 9.0}) == \
        (1.0, 9.0)
    assert protocol_times({'obs_data_dict': {'protocol_info': {
        'pre_times': [4.0], 'sim_times': [[6.0]]}}}) == (4.0, 6.0)
    assert protocol_times({}) == (0.0, None)
    broken = study / 'broken_obs_data.json'
    broken.write_text('')
    assert protocol_times({'param_id_obs_path': str(broken)}) == (0.0, None)


def test_a_plain_simulation_obs_data_may_have_no_data_items(study):
    _set_protocol(_obs(study), [1.0], [[2.0]], data_items=[])
    parsed_obs = PrimitiveParsers.ObsAndParamDataParser().parse_obs_data_json(
        param_id_obs_path=str(_obs(study)))
    assert parsed_obs['protocol_info']['sim_times'] == [[2.0]]
    parsed = YamlFileParser().parse_user_inputs_file(None, obs_path_needed=True)
    assert (parsed['pre_time'], parsed['sim_time']) == (1.0, 2.0)


def test_the_dated_archive_leaves_the_times_out(study):
    parsed = YamlFileParser().parse_user_inputs_file(None, obs_path_needed=True)
    written = user_inputs_as_written(parsed)
    assert 'pre_time' not in written and 'sim_time' not in written
    assert written['dt'] == parsed['dt']


def test_a_simulation_with_no_times_says_to_name_an_obs_data():
    from libcuflynx.solver_wrappers import get_simulation_helper_from_inp_data_dict
    with pytest.raises(CAInputError, match='param_id_obs_path'):
        get_simulation_helper_from_inp_data_dict({'sim_time': None, 'pre_time': 0.0})


def _older_yaml(study, pre, sim):
    path = _yaml(study)
    path.write_text(path.read_text() + f'# the times\npre_time: {pre}\nsim_time: {sim}\n')
    return path


def test_upgrade_moves_the_times_into_an_obs_data_without_a_protocol(study):
    obs = _obs(study)
    doc = json.loads(obs.read_text())
    del doc['protocol_info']
    obs.write_text(json.dumps(doc))
    path = _older_yaml(study, 5, 1.5)

    assert upgrade_main(['user-inputs', str(path)]) == 0

    text = path.read_text()
    assert '# the times\n' in text, 'comments are kept'
    inputs = yaml.safe_load(text)
    assert 'pre_time' not in inputs and 'sim_time' not in inputs
    protocol = json.loads(obs.read_text())['protocol_info']
    assert (protocol['pre_times'], protocol['sim_times']) == ([5.0], [[1.5]])
    parsed = YamlFileParser().parse_user_inputs_file(None, obs_path_needed=True)
    assert (parsed['pre_time'], parsed['sim_time']) == (5.0, 1.5)


def test_upgrade_keeps_an_obs_data_protocol_and_warns_when_it_differs(study, capsys):
    before = _obs(study).read_text()
    path = _older_yaml(study, 5, 1.5)
    assert upgrade_user_inputs(str(path)) == ['pre_time and sim_time removed']
    assert 'WARNING' in capsys.readouterr().out
    assert _obs(study).read_text() == before
    assert upgrade_user_inputs(str(path)) == [], 'a converted file is left as it is'


def test_upgrade_of_matching_times_does_not_warn(study, capsys):
    path = _older_yaml(study, 20, 2)
    upgrade_user_inputs(str(path))
    assert 'WARNING' not in capsys.readouterr().out


def test_upgrade_without_an_obs_data_stops(study):
    path = _yaml(study)
    inputs = yaml.safe_load(path.read_text())
    inputs.pop('param_id_obs_path')
    inputs['sim_time'] = 2
    path.write_text(yaml.safe_dump(inputs))
    with pytest.raises(CAInputError, match='names no obs_data'):
        upgrade_user_inputs(str(path))
    assert yaml.safe_load(path.read_text())['sim_time'] == 2, 'the file is left as it was'
