"""Module libraries downloaded as release archives (``libcuflynx.utilities.library_download``):
the sha256 check, the cache, refused archives, ``module_library_dirs`` releases in user inputs
and calibration workflows, and ``cuflynx-modules``.

Archives are served from ``file://`` URLs, so no test needs a network.
"""
import hashlib
import io
import json
import os
import pathlib
import re
import tarfile
import warnings
import zipfile

import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.utilities import library_download as ld

from test_external_module_library import _config, _write_module, _write_resources


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    path = tmp_path / 'cache'
    monkeypatch.setenv(ld.CACHE_ENV, str(path))
    return path


def _tar(path, files, top='physiome-modules-v2026.12.0', extra=None):
    '''A release archive like physiome-modules': ``files`` ({relative path: bytes}) under one
    top directory, with physiome_modules_release.json listing their sha256.'''
    release = {'schema_version': 1, 'tag': 'v2026.12.0',
               'sha256': {p: hashlib.sha256(b).hexdigest() for p, b in files.items()}}
    members = dict(files, **{ld.RELEASE_FILE: json.dumps(release).encode()})
    with tarfile.open(path, 'w:gz') as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(f'{top}/{name}')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info in extra or []:
            tar.addfile(info, io.BytesIO(b''))
    return path


def _release(path):
    data = pathlib.Path(path).read_bytes()
    return {'url': pathlib.Path(path).as_uri(), 'sha256': hashlib.sha256(data).hexdigest()}


def _library_archive(tmp_path):
    '''A release archive of one decay module, as tests/test_external_module_library writes it.'''
    src = tmp_path / 'library_src'
    _write_module(str(src / 'modules'), 'decay', 'decay', 'decay_type')
    files = {p.relative_to(src).as_posix(): p.read_bytes() for p in src.rglob('*') if p.is_file()}
    return _tar(tmp_path / 'library.tar.gz', files)


def test_fetch_checks_unpacks_and_caches(tmp_path, cache, monkeypatch):
    release = _release(_library_archive(tmp_path))
    assert not ld.is_downloaded(release)
    modules = ld.library_dir(release)
    # short, for Windows' 259 characters: no archive top directory, 12 digits of the sha256
    assert modules == os.path.join(cache, 'lib', release['sha256'][:12], 'modules')
    assert os.path.isfile(os.path.join(modules, 'decay', 'decay_modules_config.json'))
    assert os.path.isfile(os.path.join(cache, 'lib', release['sha256'][:12], ld.RELEASE_FILE))
    assert ld.is_downloaded(release)
    # nothing left from the download beside the release
    assert os.listdir(os.path.join(cache, 'lib')) == [release['sha256'][:12]]

    def no_network(url, dest):
        raise AssertionError('a cached release was downloaded again')
    monkeypatch.setattr(ld, '_download', no_network)
    assert ld.library_dir(dict(release, sha256=release['sha256'].upper())) == modules


def test_wrong_sha256_is_refused_and_nothing_cached(tmp_path, cache):
    release = dict(_release(_library_archive(tmp_path)), sha256='0' * 64)
    with pytest.raises(CAInputError, match='does not match'):
        ld.library_dir(release)
    assert os.listdir(os.path.join(cache, 'lib')) == []


@pytest.mark.skipif(os.name == 'nt' or (hasattr(os, 'geteuid') and os.geteuid() == 0),
                    reason='needs a folder this user cannot write')
def test_an_unwritable_cache_moves_to_a_private_folder_for_the_process(tmp_path, monkeypatch):
    """A read-only home (#1125): the download goes to a folder only this user can open, removed
    at exit, with a warning naming CUFLYNX_CACHE_DIR; later downloads in the process go there too."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv(ld.CACHE_ENV, str(home / '.cache'))
    monkeypatch.setattr(ld, '_PRIVATE_CACHE', [])
    removed = []
    monkeypatch.setattr(ld.atexit, 'register', lambda f, *a: removed.append(a[0]))
    monkeypatch.setenv('TMPDIR', str(tmp_path / 'tmp'))
    (tmp_path / 'tmp').mkdir()
    monkeypatch.setattr(ld.tempfile, 'tempdir', None)
    home.chmod(0o555)
    try:
        with pytest.warns(UserWarning, match=f'cannot write the module library cache.*{ld.CACHE_ENV}'):
            modules = ld.library_dir(_release(_library_archive(tmp_path)))
    finally:
        home.chmod(0o755)
    assert os.path.isfile(os.path.join(modules, 'decay', 'decay_modules_config.json'))
    private = removed[0]
    assert os.path.dirname(private) == str(tmp_path / 'tmp') and modules.startswith(private + os.sep)
    assert os.stat(private).st_mode & 0o777 == 0o700
    assert ld.cache_dir() == os.path.join(private, 'lib')
    assert not os.path.exists(home / '.cache')
    # a second release in the same process: no new folder, no second warning
    other = tmp_path / 'other'
    other.mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert ld.library_dir(_release(_library_archive(other))).startswith(private + os.sep)
    assert removed == [private]


def test_a_file_that_does_not_match_the_release_file_is_refused(tmp_path):
    path = tmp_path / 'tampered.tar.gz'
    _tar(path, {'modules/a.json': b'[]'})
    with tarfile.open(path) as tar:   # rewrite with a.json changed, the release file kept
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    with tarfile.open(path, 'w:gz') as tar:
        for name, data in members.items():
            data = b'[1]' if name.endswith('a.json') else data
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with pytest.raises(CAInputError, match='modules/a.json is missing or does not match'):
        ld.fetch(_release(path))


@pytest.mark.parametrize('name, kind', [('../outside.json', tarfile.REGTYPE),
                                        ('/abs.json', tarfile.REGTYPE),
                                        ('top/link', tarfile.SYMTYPE)])
def test_unsafe_members_are_refused(tmp_path, name, kind):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = '/etc/passwd' if kind == tarfile.SYMTYPE else ''
    path = _tar(tmp_path / 'bad.tar.gz', {'modules/a.json': b'[]'}, extra=[info])
    with pytest.raises(CAInputError, match='outside its folder|link or special file'):
        ld.fetch(_release(path))
    assert not (tmp_path / 'outside.json').exists()


def test_zip_archives(tmp_path):
    path = tmp_path / 'library.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('lib/modules/a/a_modules_config.json', '[]')
    root = ld.fetch(_release(path))
    assert os.path.isfile(os.path.join(ld.modules_dir(root), 'a', 'a_modules_config.json'))
    assert ld.modules_dir(root) == os.path.join(root, 'modules')    # the top 'lib' left out


@pytest.mark.parametrize('bad', [{'url': 'x'}, {'url': 'x', 'sha256': 'abc'},
                                 {'url': 'x', 'sha256': '0' * 64, 'other': 1}])
def test_malformed_releases_are_refused(bad):
    with pytest.raises(CAInputError):
        ld.check_release(bad)


def test_status(tmp_path):
    release = _release(_library_archive(tmp_path))
    assert ld.library_status(release) == {'source': release['url'], 'kind': 'release',
                                          'downloaded': False, 'path': None}
    assert ld.library_status(release)['downloaded'] is False
    ld.fetch(release)
    assert ld.library_status(release)['downloaded'] is True
    assert ld.library_status('nope', str(tmp_path)) == {
        'source': 'nope', 'kind': 'dir', 'downloaded': False, 'path': str(tmp_path / 'nope')}


def test_the_pin_file_is_shipped_and_read():
    pin = ld.read_pin()
    assert set(pin) >= {'repository', 'tag', 'url', 'sha256'}
    release = ld.pinned_release()
    if pin['tag'] is None:
        assert release is None
    else:
        assert re.fullmatch(r'v\d{4}\.\d{2}\.\d+', pin['tag']), 'physiome-modules tags are vYYYY.MM.N'
        assert release['url'] == (f'https://github.com/{pin["repository"]}/releases/download/'
                                  f'{pin["tag"]}/physiome-modules-{pin["tag"]}.tar.gz')
        assert len(release['sha256']) == 64


def _pin(monkeypatch, release):
    '''Pins ``release`` (None: no release pinned) in place of module_library_pin.json.'''
    monkeypatch.setattr(ld, 'pinned_release', lambda: release)


def test_the_pinned_release_is_always_a_source(tmp_path, monkeypatch):
    from libcuflynx.utilities.module_library import ModuleSources
    release = _release(_library_archive(tmp_path))
    _pin(monkeypatch, release)
    sources = ModuleSources({})
    assert any(p.endswith('decay_modules_config.json') for p in sources.config_files)
    assert ld.is_downloaded(release)
    # and beside a library of the user's own
    mine = tmp_path / 'mine'
    _write_module(str(mine), 'other', 'other', 'other_type')
    sources = ModuleSources({'module_library_dirs': [str(mine)]})
    names = [os.path.basename(p) for p in sources.config_files]
    assert 'decay_modules_config.json' in names and 'other_modules_config.json' in names


def test_with_nothing_pinned_a_library_is_required(monkeypatch):
    from libcuflynx.utilities.module_library import ModuleSources
    _pin(monkeypatch, None)
    with pytest.raises(CAInputError, match='module_library_dirs'):
        ModuleSources({})


def _unreachable_release(tmp_path):
    '''A pinned release whose archive cannot be downloaded, as with no network.'''
    return {'url': (tmp_path / 'offline' / 'library.tar.gz').as_uri(), 'sha256': '0' * 64}


def test_offline_a_library_given_goes_on_without_the_pinned_release(tmp_path, monkeypatch):
    '''No network and an empty cache: a library of the user's own is enough, with a warning.'''
    from libcuflynx.utilities.module_library import ModuleSources
    _pin(monkeypatch, _unreachable_release(tmp_path))
    mine = tmp_path / 'mine'
    flat = _write_module(str(mine), 'decay', 'decay', 'decay_type')
    # a library is read recursively, an external_modules_dir flat
    for inp, given in (({'module_library_dirs': [str(mine)]}, str(mine)),
                       ({'external_modules_dir': flat}, flat)):
        with pytest.warns(ld.PinnedLibraryUnavailableWarning, match='could not download'):
            sources = ModuleSources(inp)
        assert any(p.endswith('decay_modules_config.json') for p in sources.config_files)
        assert sources.library_dirs == [given]


def test_offline_with_no_library_given_the_download_error_stands(tmp_path, monkeypatch):
    from libcuflynx.utilities.module_library import ModuleSources
    _pin(monkeypatch, _unreachable_release(tmp_path))
    with pytest.raises(ld.LibraryDownloadError, match='could not download'):
        ModuleSources({})


def test_a_corrupt_pinned_release_is_refused_even_beside_a_library(tmp_path, monkeypatch):
    '''Only a failed download is passed over; an archive that fails its sha256 is still an error.'''
    from libcuflynx.utilities.module_library import ModuleSources
    release = dict(_release(_library_archive(tmp_path)), sha256='0' * 64)
    _pin(monkeypatch, release)
    mine = tmp_path / 'mine'
    _write_module(str(mine), 'decay', 'decay', 'decay_type')
    with pytest.raises(CAInputError, match='does not match'):
        ModuleSources({'module_library_dirs': [str(mine)]})


def test_offline_a_study_records_only_the_libraries_given(tmp_path, monkeypatch):
    from libcuflynx.utilities.cuflynx_study import _study_level
    array, params = tmp_path / 'm_module_array.json', tmp_path / 'm_parameters.json'
    array.write_text('[]')
    params.write_text('{}')
    inp = {'file_prefix': 'm', 'vessels_csv_abs_path': str(array),
           'parameters_csv_abs_path': str(params), 'module_library_dirs': ['mine']}
    _pin(monkeypatch, _unreachable_release(tmp_path))
    with pytest.warns(ld.PinnedLibraryUnavailableWarning):
        system = _study_level(inp, str(tmp_path))['system']
    assert system['module_library_dirs'] == ['mine']


def test_a_study_records_the_pinned_release_among_its_libraries(tmp_path, monkeypatch):
    '''A study's system block says where the modules came from, so its working dir regenerates
    the model: the libraries listed, then the pinned release.'''
    from libcuflynx.utilities.cuflynx_study import _study_level
    array, params = tmp_path / 'm_module_array.json', tmp_path / 'm_parameters.json'
    array.write_text('[]')
    params.write_text('{}')
    inp = {'file_prefix': 'm', 'vessels_csv_abs_path': str(array),
           'parameters_csv_abs_path': str(params)}
    release = _release(_library_archive(tmp_path))
    _pin(monkeypatch, release)
    system = _study_level(dict(inp, module_library_dirs=['mine']), str(tmp_path))['system']
    assert 'use_builtin_modules' not in system
    assert system['module_library_dirs'] == ['mine', ld.library_dir(release)]


def test_a_library_listed_takes_precedence_over_the_pinned_release(tmp_path, monkeypatch):
    from libcuflynx.utilities.module_library import ModuleShadowWarning, ModuleSources
    _pin(monkeypatch, _release(_library_archive(tmp_path)))
    mine = tmp_path / 'mine'
    _write_module(str(mine), 'decay', 'decay', 'decay_type')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sources = ModuleSources({'module_library_dirs': [str(mine)]})
    # the release's copy is identical, so it is left out without a warning
    assert not [w for w in caught if isinstance(w.message, ModuleShadowWarning)]
    decay = [p for p in sources.config_files if p.endswith('decay_modules_config.json')]
    kept = [p for p in decay
            if not any(e[0] == p for e in sources.excluded_entries)]
    assert kept == [p for p in decay if p.startswith(str(mine))]


@pytest.mark.integration
def test_a_model_generates_from_a_downloaded_library(tmp_path):
    """A release in user inputs' module_library_dirs is downloaded and generated from."""
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    release = _release(_library_archive(tmp_path))
    _write_resources(str(tmp_path / 'resources'), 'lib_decay', 'decay')
    config = _config(tmp_path, 'lib_decay', release)
    assert generate_with_new_architecture(False, config)
    modules = (tmp_path / 'generated_models' / 'lib_decay' / 'lib_decay_modules.cellml')
    assert '<component name="decay_type"' in modules.read_text()
    assert ld.is_downloaded(release)


def test_a_workflow_reads_its_modules_from_a_release(tmp_path):
    """A release in a calibration workflow's module_library_dirs passes the schema and is
    read as the downloaded modules folder."""
    from libcuflynx.calibration_workflow.spec import parse_workflow
    from libcuflynx.external_testing.workflow_library import build_workflow_library
    library = build_workflow_library(str(tmp_path / 'library'))
    src = pathlib.Path(library['modules'])
    files = {('modules/' + p.relative_to(src).as_posix()): p.read_bytes()
             for p in src.rglob('*') if p.is_file()}
    release = _release(_tar(tmp_path / 'workflow_library.tar.gz', files))
    with open(library['chain_rest']) as f:
        raw = json.load(f)
    raw['module_library_dirs'] = [release]
    workflow = parse_workflow(raw, path=library['chain_rest'])
    assert workflow.module_library_dirs == [ld.library_dir(release, download=False)]
    raw['module_library_dirs'] = [{'url': release['url']}]
    with pytest.raises(ValueError, match='sha256'):
        parse_workflow(raw, path=library['chain_rest'])


def test_cli_fetch_and_status(tmp_path, capsys):
    from libcuflynx.scripts.modules_script import main
    release = _release(_library_archive(tmp_path))
    config = tmp_path / 'user_inputs.yaml'
    config.write_text(f"module_library_dirs:\n  - mods\n  - {{url: '{release['url']}', "
                      f"sha256: '{release['sha256']}'}}\n")
    assert main(['status', '--config', str(config)]) == 0
    out = capsys.readouterr().out
    assert 'mods: missing' in out and f"{release['url']}: not downloaded" in out
    assert main(['fetch', '--config', str(config)]) == 0
    assert f"{release['url']}: downloaded (" in capsys.readouterr().out
    assert main(['fetch', '--url', release['url']]) == 2
    assert '--url and --sha256 go together' in capsys.readouterr().err


@pytest.mark.skipif(not os.environ.get('CUFLYNX_DEFAULT_CACHE_CHECK'),
                    reason='downloads the pinned release into the user cache: set '
                           'CUFLYNX_DEFAULT_CACHE_CHECK=1 (the Windows CI job does, with long '
                           'paths off as on a default Windows install)')
def test_the_pinned_release_unpacks_and_reads_in_the_default_cache(monkeypatch):
    '''The pinned release downloads into the platform's user cache and every file in it opens,
    so its paths fit the platform's limits (on Windows, 259 characters without long paths).'''
    from libcuflynx.utilities.module_library import ModuleSources
    monkeypatch.delenv(ld.CACHE_ENV)
    sources = ModuleSources({})
    pinned = ld.pinned_library_dir()
    files = [os.path.join(d, f) for d, _, names in os.walk(pinned) for f in names]
    longest = max(files, key=len)
    print(f'{len(files)} files; longest path {len(longest)} characters: {longest}')
    for path in files:
        with open(path, 'rb'):
            pass
    assert any(p.startswith(pinned) for p in sources.config_files)


def test_the_download_folder_is_no_longer_than_the_release_folder(tmp_path, cache, monkeypatch):
    '''A release is unpacked beside its final folder, so that path must be no longer either.'''
    release = _release(_library_archive(tmp_path))
    seen = []
    unpack = ld._unpack
    monkeypatch.setattr(ld, '_unpack', lambda archive, dest, url: (seen.append(dest),
                                                                    unpack(archive, dest, url)))
    root = ld.fetch(release)
    assert len(seen[0]) <= len(root)


@pytest.mark.parametrize('names, stripped', [
    (['top/', 'top/a.txt', 'top/m/b.txt'], [None, 'a.txt', 'm/b.txt']),
    (['top/a.txt', 'other/b.txt'], ['top/a.txt', 'other/b.txt']),   # two tops: kept
    (['a.txt'], ['a.txt']),                                        # no top directory
])
def test_the_archive_top_directory_is_left_out(names, stripped):
    assert ld._strip_top(names) == stripped
