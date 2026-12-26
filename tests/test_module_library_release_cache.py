'''A downloaded release is read, and its paths resolved, once per process; a library the user
edits is read every time (#854, #1112).'''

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
    monkeypatch.setattr(ml, '_RELEASE_REALPATHS', {})
    monkeypatch.setattr(ml, '_CACHE_ROOTS', {})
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


@pytest.mark.parametrize('n_modules', [2, 20])
def test_a_second_module_sources_resolves_no_release_path_again(counted, monkeypatch, tmp_path,
                                                                n_modules):
    releases, _ = counted
    release = releases / ('0' * 64) / 'modules'
    for i in range(n_modules):
        folder = release / f'pump{i}'
        folder.mkdir(parents=True)
        (folder / f'pump{i}_modules.cellml').write_text('<model/>')
        (folder / f'pump{i}_modules_config.json').write_text(json.dumps(
            [{'module_type': f'pump{i}', 'module_subtype': 'v1',
              'component_file': f'pump{i}_modules.cellml', 'component_type': 'pump'}]))
    monkeypatch.setenv('CUFLYNX_USER_DIR', str(tmp_path / 'user'))
    monkeypatch.setattr(ld, 'pinned_library_dir', lambda optional=False: str(release))
    first = ml.ModuleSources({})
    calls = []
    realpath = ml.os.path.realpath

    def counting_realpath(path, *args, **kwargs):
        calls.append(path)
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(ml.os.path, 'realpath', counting_realpath)
    second = ml.ModuleSources({})
    assert second.config_files == first.config_files and len(first.config_files) == n_modules
    assert [c for c in calls if str(releases) in str(c)] == []
