'''A downloaded release is read once per process; a library the user edits is read every time
(#854).'''

import json
import os

import pytest

from libcuflynx.utilities import library_download as ld
from libcuflynx.utilities import module_library as ml


def _library(root):
    '''A one-module library folder under ``root``.'''
    folder = root / 'modules' / 'pump'
    folder.mkdir(parents=True)
    config = folder / 'pump_modules_config.json'
    config.write_text(json.dumps([{'module_type': 'pump', 'module_subtype': 'v1',
                                   'component_file': 'pump_modules.cellml',
                                   'component_type': 'pump'}]))
    return root / 'modules', config


@pytest.fixture
def counted(monkeypatch, tmp_path):
    '''``(cache root, counts)``: the download cache moved under ``tmp_path``, and how often
    a directory is walked and a config parsed.'''
    cache = tmp_path / 'cache'
    monkeypatch.setenv('CUFLYNX_CACHE_DIR', str(cache))
    monkeypatch.setattr(ml, '_RELEASE_READS', {})
    counts = {'walks': 0, 'parses': 0}
    walk, read = ml.os.walk, ml._read_config_entries

    def counting_walk(*args, **kwargs):
        counts['walks'] += 1
        return walk(*args, **kwargs)

    def counting_read(path):
        counts['parses'] += 1
        return read(path)

    monkeypatch.setattr(ml.os, 'walk', counting_walk)
    monkeypatch.setattr(ml, '_read_config_entries', counting_read)
    return cache / ld.CACHE_FOLDER, counts


def test_a_downloaded_release_is_read_once(counted):
    releases, counts = counted
    library, config = _library(releases / ('0' * 64))
    for _ in range(3):
        assert ml._list_library(str(library), ml._is_library_config_json) == [str(config)]
        assert [e['module_type'] for e in ml._config_entries(str(config))] == ['pump']
    assert counts == {'walks': 1, 'parses': 1}


def test_a_library_the_user_edits_is_read_every_time(counted, tmp_path):
    _, counts = counted
    library, config = _library(tmp_path / 'mine')
    assert ml._list_library(str(library), ml._is_library_config_json) == [str(config)]
    extra = library / 'valve'
    extra.mkdir()
    (extra / 'valve_modules_config.json').write_text('[]')
    assert len(ml._list_library(str(library), ml._is_library_config_json)) == 2
    ml._config_entries(str(config))
    ml._config_entries(str(config))
    assert counts == {'walks': 2, 'parses': 2}


def test_only_the_download_cache_counts_as_a_release(counted, tmp_path):
    releases, _ = counted
    assert ml._in_download_cache(str(releases / ('0' * 64) / 'modules'))
    assert not ml._in_download_cache(str(tmp_path / 'mine'))
    assert not ml._in_download_cache(os.path.dirname(str(releases)))
