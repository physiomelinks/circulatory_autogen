'''``cuflynx-upgrade module-names``: the plain renames of a module library's renames.json.'''
import json

import pandas as pd
import pytest

from libcuflynx import upgrade
from libcuflynx.errors import CAInputError
from libcuflynx.junction_upgrade import BY
from libcuflynx.module_name_upgrade import plain_renames, upgrade_module_names

ENTRIES = [
    {'from': ['BVC_GI', 'nn'], 'to': ['BVC_GI', 'Argus_v01']},
    {'from': ['old_vessel', 'vp'], 'to': ['vessel', 'vp']},
    {'from': ['Min_junction', 'vp_simple'], 'to': ['arterial_simple', 'vp'], 'by': BY,
     'variables': {'v_in_sum': 'v_in'}},
]
RECORDS = [
    {'name': 'gi', 'module_type': 'BVC_GI', 'module_subtype': 'nn', 'inp_instances': ['a'],
     'out_instances': ['J']},
    {'name': 'J', 'module_type': 'Min_junction', 'module_subtype': 'vp_simple',
     'inp_instances': ['gi'], 'out_instances': ['a']},
    {'name': 'a', 'module_type': 'old_vessel', 'module_subtype': 'vp', 'inp_instances': ['J'],
     'out_instances': ['gi']},
]


@pytest.fixture
def library(tmp_path):
    lib = tmp_path / 'modules'
    lib.mkdir()
    (lib / 'renames.json').write_text(json.dumps({'schema_version': 1, 'renames': ENTRIES}))
    return str(lib)


@pytest.fixture
def array(tmp_path):
    path = tmp_path / 'm_module_array.json'
    path.write_text(json.dumps(RECORDS))
    return path


def _types(path):
    return [(r['module_type'], r['module_subtype']) for r in json.loads(path.read_text())]


@pytest.mark.unit
def test_plain_renames_retype_and_junctions_are_left_to_their_command(library, array, capsys):
    changes = upgrade_module_names(str(array), [library])
    assert changes == ['gi: BVC_GI nn -> BVC_GI Argus_v01', 'a: old_vessel vp -> vessel vp']
    assert _types(array) == [('BVC_GI', 'Argus_v01'), ('Min_junction', 'vp_simple'),
                             ('vessel', 'vp')]
    assert [r['name'] for r in json.loads(array.read_text())] == ['gi', 'J', 'a']
    assert f'J: Min_junction vp_simple is converted by {BY}' in capsys.readouterr().out
    assert upgrade_module_names(str(array), [library]) == []   # converted once


@pytest.mark.unit
def test_dry_run_writes_nothing(library, array):
    before = array.read_text()
    assert upgrade_module_names(str(array), [library], dry_run=True)
    assert array.read_text() == before


@pytest.mark.unit
def test_a_csv_array_keeps_its_columns(library, tmp_path):
    path = tmp_path / 'm_module_array.csv'
    pd.DataFrame([{**r, 'inp_instances': ' '.join(r['inp_instances']),
                   'out_instances': ' '.join(r['out_instances'])} for r in RECORDS]).to_csv(
        path, index=False)
    columns = list(pd.read_csv(path).columns)
    upgrade_module_names(str(path), [library])
    df = pd.read_csv(path)
    assert list(df.columns) == columns
    assert list(df['module_subtype']) == ['Argus_v01', 'vp_simple', 'vp']
    assert list(df['inp_instances']) == ['a', 'gi', 'J']


@pytest.mark.unit
def test_the_first_library_wins(library, array, tmp_path):
    first = tmp_path / 'first'
    first.mkdir()
    (first / 'renames.json').write_text(json.dumps(
        {'schema_version': 1, 'renames': [{'from': ['BVC_GI', 'nn'], 'to': ['BVC_GI', 'v02']}]}))
    assert plain_renames([str(first), library])[('BVC_GI', 'nn')] == ('BVC_GI', 'v02')


@pytest.mark.unit
def test_a_library_without_renames_is_refused(tmp_path, array):
    with pytest.raises(CAInputError, match='No renames'):
        upgrade_module_names(str(array), [str(tmp_path)])


@pytest.mark.unit
def test_command_line(library, array, capsys):
    assert upgrade.main(['module-names', str(array), '--module-library-dir', library]) == 0
    out = capsys.readouterr().out
    assert 'gi: BVC_GI nn -> BVC_GI Argus_v01' in out
    assert '1 of 1 file(s) changed.' in out


@pytest.mark.unit
def test_command_line_reads_the_library_from_the_environment(library, array, monkeypatch):
    monkeypatch.setenv('CUFLYNX_MODULE_LIBRARY', library)
    assert upgrade.main(['module-names', str(array)]) == 0
    assert _types(array)[0] == ('BVC_GI', 'Argus_v01')


@pytest.mark.unit
def test_an_unknown_version_names_the_command():
    from libcuflynx.parsers.PrimitiveParsers import JSONFileParser
    vessels = pd.DataFrame([{'name': 'gi', 'module_type': 'BVC_GI', 'module_subtype': 'nn'}])
    modules = pd.DataFrame([{'module_type': 'BVC_GI', 'module_subtype': 'Argus_v01', 'x': 1}])
    with pytest.raises(CAInputError, match='cuflynx-upgrade module-names'):
        JSONFileParser().append_module_config_info_to_vessel_df(vessels, modules)
