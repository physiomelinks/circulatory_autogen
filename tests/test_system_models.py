"""A module library's system models copied into a resources directory
(``utilities/system_models.py``, ``cuflynx-modules system-model``)."""
import json

import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.scripts import modules_script
from libcuflynx.utilities.system_models import copy_system_model


@pytest.fixture
def library(tmp_path):
    """A library holding system model ``m`` (with params_for_id, no obs_data) and ``bare``."""
    root = tmp_path / 'library'
    for name, extra in (('m', ['m_params_for_id.json']), ('bare', [])):
        model = root / 'system_models' / 'cat' / name
        (model / 'parameterisations' / 'default').mkdir(parents=True)
        (model / f'{name}_module_array.json').write_text('[]')
        (model / 'parameterisations' / 'default' / 'default_parameters.json').write_text(
            json.dumps({'v': {'x': {'value': 1.0}}}))
        for file in extra:
            (model / file).write_text('{}')
    return root


@pytest.mark.unit
def test_a_system_model_is_copied_under_the_names_libcuflynx_reads(library, tmp_path):
    into = tmp_path / 'resources'
    written = copy_system_model('m', str(into), str(library))
    assert sorted(p.name for p in into.iterdir()) == [
        'm_module_array.json', 'm_parameters.json', 'm_params_for_id.json']
    assert sorted(written) == sorted(str(p) for p in into.iterdir())
    assert json.loads((into / 'm_parameters.json').read_text()) == {'v': {'x': {'value': 1.0}}}


@pytest.mark.unit
def test_an_unknown_system_model_names_those_there_are(library, tmp_path):
    with pytest.raises(CAInputError, match="no system model 'nope'; it has: bare, m"):
        copy_system_model('nope', str(tmp_path / 'resources'), str(library))


@pytest.mark.unit
def test_nothing_is_written_when_a_file_is_there_unless_forced(library, tmp_path):
    into = tmp_path / 'resources'
    into.mkdir()
    (into / 'm_parameters.json').write_text('mine')
    with pytest.raises(FileExistsError, match='m_parameters.json'):
        copy_system_model('m', str(into), str(library))
    assert sorted(p.name for p in into.iterdir()) == ['m_parameters.json']
    copy_system_model('m', str(into), str(library), force=True)
    assert (into / 'm_parameters.json').read_text() != 'mine'


@pytest.mark.unit
def test_the_command_copies_a_system_model(library, tmp_path, capsys):
    into = tmp_path / 'resources'
    args = ['system-model', 'bare', '--into', str(into), '--library-dir', str(library)]
    assert modules_script.main(args) == 0
    assert sorted(p.name for p in into.iterdir()) == ['bare_module_array.json',
                                                      'bare_parameters.json']
    assert modules_script.main(args) == 1
    assert '--force' in capsys.readouterr().err
    assert modules_script.main(args + ['--force']) == 0
    assert modules_script.main(['system-model', 'nope', '--into', str(into),
                                '--library-dir', str(library)]) == 2
    with pytest.raises(SystemExit):
        modules_script.main(['system-model'])
