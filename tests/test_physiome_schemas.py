"""The module config, module array and parameters schemas are a pinned physiome_schemas version
(libcuflynx.schemas.PHYSIOME_SCHEMAS): copies in src/libcuflynx/schemas/physiome_schemas/.

The copies are checked against a physiome_schemas checkout at the pinned commit, found from
``PHYSIOME_SCHEMAS_DIR`` (CI checks the pinned tag out there) or a ``physiome_schemas``
checkout beside this repository or its main checkout. Without one that test skips, unless
``CUFLYNX_REQUIRE_PHYSIOME_SCHEMAS`` is set (CI sets it), when it fails.
"""

import json
import os
import pathlib
import re
import subprocess

import pytest

from _module_library import REPO_ROOT, _main_checkout
from libcuflynx.schemas import (PHYSIOME_SCHEMA_NAMES, PHYSIOME_SCHEMAS, PHYSIOME_SCHEMAS_DIR,
                                load_schema, schema_file, source_schemas_dir)
from libcuflynx.schemas import pin_physiome_schemas

ENV_DIR = 'PHYSIOME_SCHEMAS_DIR'
ENV_REQUIRE = 'CUFLYNX_REQUIRE_PHYSIOME_SCHEMAS'
VENDORED = REPO_ROOT / 'src' / 'libcuflynx' / 'schemas' / PHYSIOME_SCHEMAS_DIR


def _git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


def _checkout_or_skip():
    if os.environ.get(ENV_DIR):
        looked = [pathlib.Path(os.environ[ENV_DIR])]
    else:
        main = _main_checkout()
        looked = [REPO_ROOT.parent / 'physiome_schemas']
        if main is not None:
            looked.append(main.parent / 'physiome_schemas')
    for path in looked:
        if (path / 'schemas').is_dir():
            return path
    message = (f'no physiome_schemas checkout (looked in {", ".join(map(str, looked))}). Set '
               f'{ENV_DIR} to one that has commit {PHYSIOME_SCHEMAS["commit"]}.')
    if os.environ.get(ENV_REQUIRE):
        pytest.fail(message + f' {ENV_REQUIRE} is set, so this is a failure, not a skip.')
    pytest.skip(message)


@pytest.mark.unit
def test_the_pin_is_a_tag_and_a_commit():
    assert set(PHYSIOME_SCHEMAS) == {'tag', 'commit'}
    assert re.fullmatch(r'v\d+\.\d+\.\d+', PHYSIOME_SCHEMAS['tag'])
    assert re.fullmatch(r'[0-9a-f]{40}', PHYSIOME_SCHEMAS['commit'])
    with open(VENDORED / 'pin.json', encoding='utf-8') as f:
        assert json.load(f) == PHYSIOME_SCHEMAS


@pytest.mark.unit
@pytest.mark.parametrize('name', PHYSIOME_SCHEMA_NAMES)
def test_the_physiome_schemas_are_read_from_the_pinned_copies(name):
    assert pathlib.Path(str(schema_file(name))).resolve() == VENDORED / name
    assert load_schema(name)['$id'] == \
        f'https://github.com/physiomelinks/physiome_schemas/schemas/{name}'
    assert not (VENDORED.parent / name).exists(), 'a second copy outside physiome_schemas/'


@pytest.mark.unit
def test_the_copies_are_the_pinned_commit():
    checkout = _checkout_or_skip()
    commit = PHYSIOME_SCHEMAS['commit']
    try:
        tagged = _git(checkout, 'rev-parse', PHYSIOME_SCHEMAS['tag'] + '^{commit}').strip()
        names = _git(checkout, 'ls-tree', '--name-only', commit, 'schemas/').split()
    except subprocess.CalledProcessError as exc:
        pytest.fail(f'{checkout} lacks the pinned tag or commit: {exc.stderr}')
    assert tagged == commit, f'{PHYSIOME_SCHEMAS["tag"]} is {tagged}, the pin says {commit}'
    assert sorted(os.path.basename(n) for n in names) == \
        sorted(p.name for p in VENDORED.glob('*.schema.json'))
    for name in names:
        pinned = _git(checkout, 'show', f'{commit}:{name}')
        assert (VENDORED / os.path.basename(name)).read_text(encoding='utf-8') == pinned, (
            f'{name} differs from physiome_schemas {PHYSIOME_SCHEMAS["tag"]}: change it there '
            f'by PR, then pin the new version (python -m libcuflynx.schemas.pin_physiome_schemas)')


def _fake_physiome_schemas(path, schemas, tag='v9.1.0'):
    (path / 'schemas').mkdir(parents=True)
    for name, document in schemas.items():
        (path / 'schemas' / name).write_text(json.dumps(document), encoding='utf-8')
    for args in (['init', '-q'], ['add', '.'],
                 ['-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'v'],
                 *([['tag', tag]] if tag else [])):
        _git(path, *args)
    return _git(path, 'rev-parse', 'HEAD').strip()


@pytest.mark.unit
def test_pin_copies_the_checkouts_schemas_and_records_its_tag(tmp_path):
    commit = _fake_physiome_schemas(tmp_path / 'ps', {'module_config.schema.json': {'a': 1},
                                                      'new.schema.json': {'b': 2}})
    target = tmp_path / 'vendored'
    target.mkdir()
    (target / 'dropped.schema.json').write_text('{}', encoding='utf-8')
    assert pin_physiome_schemas.pin(tmp_path / 'ps', target) == \
        {'tag': 'v9.1.0', 'commit': commit}
    assert sorted(p.name for p in target.iterdir()) == \
        ['module_config.schema.json', 'new.schema.json', 'pin.json']
    assert json.loads((target / 'pin.json').read_text()) == {'tag': 'v9.1.0', 'commit': commit}


@pytest.mark.unit
def test_pin_refuses_an_untagged_or_changed_checkout(tmp_path):
    _fake_physiome_schemas(tmp_path / 'ps', {'a.schema.json': {}}, tag=None)
    with pytest.raises(pin_physiome_schemas.PinError, match='has no v\\* tag'):
        pin_physiome_schemas.checkout_version(tmp_path / 'ps')
    _git(tmp_path / 'ps', 'tag', 'v1.0.0')
    (tmp_path / 'ps' / 'schemas' / 'a.schema.json').write_text('{"x": 1}', encoding='utf-8')
    with pytest.raises(pin_physiome_schemas.PinError, match='uncommitted'):
        pin_physiome_schemas.checkout_version(tmp_path / 'ps')
    with pytest.raises(pin_physiome_schemas.PinError, match='no schemas/'):
        pin_physiome_schemas.checkout_version(tmp_path)


@pytest.mark.unit
def test_the_command_pins_into_the_source_checkout(monkeypatch, tmp_path, capsys):
    _fake_physiome_schemas(tmp_path / 'ps', {'a.schema.json': {}})
    monkeypatch.setattr(pin_physiome_schemas, 'source_schemas_dir', lambda: str(tmp_path))
    assert pin_physiome_schemas.main([str(tmp_path / 'ps')]) == 0
    assert (tmp_path / PHYSIOME_SCHEMAS_DIR / 'a.schema.json').exists()
    assert 'pinned physiome_schemas v9.1.0' in capsys.readouterr().out
    monkeypatch.setattr(pin_physiome_schemas, 'source_schemas_dir', lambda: None)
    assert pin_physiome_schemas.main([str(tmp_path / 'ps')]) == 2
    assert pathlib.Path(source_schemas_dir()).resolve() == VENDORED.parent
