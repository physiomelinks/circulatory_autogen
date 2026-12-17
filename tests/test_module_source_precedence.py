"""A (module_type, module_subtype) that several module sources define comes from the most specific one
(utilities/module_library.py): external_modules_dir, then module_library_dirs in order, then
the pinned physiome-modules release, then module_config_user. The others' config entries and
CellML are left out, a ModuleShadowWarning lists the competition, and a type defined twice
within one source is an error.

The copies here are of the pinned release's Lotka_Volterra module, with a marker comment
inside the component so the generated model shows whose CellML it got.
"""
import glob
import json
import logging
import os
import shutil
import warnings

import pytest

import _module_library as module_library
from libcuflynx.errors import CAInputError
from libcuflynx.utilities.module_library import ModuleShadowWarning, ModuleSources

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOURCES_DIR = os.path.join(REPO_ROOT, 'tests', 'test_inputs', 'resources')
KEY = ('Lotka_Volterra', 'Lotka1925_v01')
VERSION = os.path.join('benchmarks', 'Lotka_Volterra', 'versions', 'Lotka1925_v01')
CELLML = 'Lotka_Volterra_Lotka1925_v01_modules.cellml'


def _pinned(name):
    from libcuflynx.utilities.library_download import pinned_library_dir
    return os.path.join(pinned_library_dir(), VERSION, name)


def _pinned_config():
    return _pinned('Lotka_Volterra_Lotka1925_v01_modules_config.json')


def _copy(directory, marker, config_name='Lotka_Volterra_modules_config.json', subtype=None):
    '''A copy of the pinned Lotka_Volterra module (and its units) in ``directory``, marked
    ``marker``; ``subtype`` renames its version.'''
    os.makedirs(directory, exist_ok=True)
    with open(_pinned(CELLML)) as f:
        cellml = f.read()
    opening = '<component name="Lotka_Volterra">'
    assert opening in cellml
    with open(os.path.join(directory, CELLML), 'w') as f:
        f.write(cellml.replace(opening, f'{opening}\n        <!-- {marker} -->', 1))
    for units in glob.glob(_pinned('*_units.cellml')):
        shutil.copy(units, directory)
    with open(_pinned_config()) as f:
        entries = json.load(f)
    if subtype:
        entries = [dict(entry, module_subtype=subtype) for entry in entries]
    with open(os.path.join(directory, config_name), 'w') as f:
        json.dump(entries, f)
    return os.path.join(directory, config_name)


def _sources(only=False, **inputs):
    '''ModuleSources of ``inputs`` and the ModuleShadowWarnings it gave; ``only`` leaves the
    pinned release out.'''
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sources = module_library.module_sources(**inputs) if only else ModuleSources(inputs)
    shadows = [w.message for w in caught if isinstance(w.message, ModuleShadowWarning)]
    return sources, shadows


@pytest.mark.unit
def test_a_library_s_copy_of_a_pinned_module_wins_with_a_warning(tmp_path):
    library = str(tmp_path / 'library')
    config = _copy(os.path.join(library, 'lv'), 'library')
    sources, shadows = _sources(module_library_dirs=[library])
    (shadow,) = shadows
    assert shadow.shadowed[KEY] == (config, [_pinned_config()])
    assert 'Lotka_Volterra/Lotka1925_v01' in str(shadow) and 'module_library_dirs[0]' in str(shadow)
    assert sources.component_registry()[KEY]['config_path'] == config
    assert (_pinned_config(), KEY) in sources.excluded_entries


@pytest.mark.unit
def test_without_competition_nothing_is_left_out_or_warned_about(tmp_path):
    sources, shadows = _sources()
    assert not shadows and not sources.excluded_entries
    library = str(tmp_path / 'library')
    _copy(os.path.join(library, 'lv'), 'library', subtype='library_v01')
    sources, shadows = _sources(module_library_dirs=[library])
    assert not shadows and not sources.excluded_entries


@pytest.mark.unit
def test_the_first_listed_library_wins_and_external_modules_beat_libraries(tmp_path):
    first, second = str(tmp_path / 'first'), str(tmp_path / 'second')
    first_config = _copy(os.path.join(first, 'lv'), 'first')
    second_config = _copy(os.path.join(second, 'lv'), 'second')
    sources, (shadow,) = _sources(module_library_dirs=[first, second])
    assert shadow.shadowed[KEY] == (first_config, [second_config, _pinned_config()])

    external = str(tmp_path / 'external')
    external_config = _copy(external, 'external')
    sources, (shadow,) = _sources(module_library_dirs=[first, second],
                                  external_modules_dir=external)
    winner, losers = shadow.shadowed[KEY]
    assert winner == external_config
    assert set(losers) == {first_config, second_config, _pinned_config()}


@pytest.mark.unit
def test_several_external_modules_dirs_rank_in_the_order_listed(tmp_path):
    """external_modules_dir may list several directories (#520): a type in two of them is a
    choice, taken from the first listed, not a duplicate within one source; and any external
    directory beats the libraries."""
    first, second, library = (str(tmp_path / n) for n in ('first', 'second', 'library'))
    first_config = _copy(first, 'first')
    second_config = _copy(second, 'second')
    library_config = _copy(os.path.join(library, 'lv'), 'library')
    sources, (shadow,) = _sources(external_modules_dir=[first, second],
                                  module_library_dirs=[library])
    assert shadow.shadowed[KEY] == (first_config, [second_config, library_config,
                                                   _pinned_config()])
    assert 'external_modules_dir[0]' in str(shadow)
    assert sources.component_registry()[KEY]['config_path'] == first_config


@pytest.mark.unit
def test_a_file_reached_through_several_sources_is_read_once(tmp_path):
    """A directory listed twice, one inside another (a workflow's `modules` and the working dir
    holding it, CUFLynx #457), or an external directory also listed as a library: each file is
    one definition, read from the most specific source, with no error and no shadowing."""
    library = str(tmp_path / 'work')
    config = _copy(os.path.join(library, 'modules', 'lv'), 'work')
    for inputs in ({'module_library_dirs': [library, library]},
                   {'module_library_dirs': [os.path.join(library, 'modules'), library]},
                   {'module_library_dirs': [library, os.path.join(library, 'modules')]},
                   {'module_library_dirs': [library],
                    'external_modules_dir': os.path.join(library, 'modules', 'lv')}):
        sources, shadows = _sources(only=True, **inputs)
        assert not shadows, inputs
        assert sources.config_files == [config], inputs
        assert len(sources.cellml_files) == 1, inputs
        assert sources.component_registry()[KEY]['config_path'] == config, inputs


@pytest.mark.unit
def test_a_type_defined_twice_within_one_source_is_an_error(tmp_path):
    library = str(tmp_path / 'library')
    _copy(os.path.join(library, 'a'), 'a')
    _copy(os.path.join(library, 'b'), 'b')
    with pytest.raises(ValueError, match=r"defined 2 times in module_library_dirs\[0\]"):
        _sources(module_library_dirs=[library])


@pytest.mark.unit
@pytest.mark.parametrize('value', [True, False, None])
def test_use_builtin_modules_is_refused_naming_the_module_library(value):
    with pytest.raises(CAInputError, match='use_builtin_modules is no longer needed: delete the line.*'
                                           'physiome-modules.*nothing left for the flag'):
        ModuleSources({'use_builtin_modules': value})


@pytest.mark.unit
def test_a_user_inputs_file_with_use_builtin_modules_is_told_to_delete_the_line():
    from libcuflynx.parsers.PrimitiveParsers import refuse_unknown_user_inputs_keys
    with pytest.raises(CAInputError, match='my_inputs.yaml: use_builtin_modules is no longer '
                                           'needed: delete the line'):
        refuse_unknown_user_inputs_keys({'file_prefix': 'm', 'use_builtin_modules': True},
                                        'my_inputs.yaml')


@pytest.mark.unit
def test_with_no_pinned_release_a_module_library_is_needed(tmp_path):
    with pytest.raises(CAInputError, match='module_library_dirs'):
        module_library.module_sources()
    library = str(tmp_path / 'library')
    config = _copy(os.path.join(library, 'lv'), 'library')
    assert module_library.module_sources(module_library_dirs=[library]).config_files == [config]


@pytest.mark.unit
def test_the_user_dir_s_module_config_user_is_read_beside_the_pinned_release(tmp_path,
                                                                           monkeypatch):
    monkeypatch.setenv('CUFLYNX_USER_DIR', str(tmp_path))
    config = _copy(str(tmp_path / 'module_config_user'), 'user', subtype='user_v01')
    sources, shadows = _sources()
    assert not shadows
    assert sources.component_registry()[('Lotka_Volterra', 'user_v01')]['config_path'] == config
    assert KEY in sources.component_registry()
    # the pinned release is more specific than module_config_user
    _copy(str(tmp_path / 'module_config_user'), 'user', config_name='copy_modules_config.json')
    _, (shadow,) = _sources()
    assert shadow.shadowed[KEY][0] == _pinned_config()


@pytest.mark.integration
def test_generation_uses_the_winning_source_s_module_once(tmp_path):
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    prefix = 'Lotka_Volterra'
    resources = tmp_path / 'resources'
    os.makedirs(resources)
    for suffix in ('_module_array.csv', '_parameters.json'):
        shutil.copy(os.path.join(RESOURCES_DIR, prefix + suffix), resources)
    library = str(tmp_path / 'library')
    _copy(os.path.join(library, 'lv'), 'from the library')

    def generate(name, **extra):
        out = tmp_path / name
        config = dict({'file_prefix': prefix, 'input_param_file': f'{prefix}_parameters.json',
                       'model_type': 'cellml', 'solver': 'CVODE_myokit',
                       'resources_dir': str(resources), 'generated_models_dir': str(out),
                       'DEBUG': False}, **extra)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            assert generate_with_new_architecture(False, config), name
        with open(out / prefix / f'{prefix}_modules.cellml') as f:
            return f.read(), [w for w in caught if isinstance(w.message, ModuleShadowWarning)]

    pinned_only, shadows = generate('pinned')
    assert not shadows
    with_library, shadows = generate('library', module_library_dirs=[library])
    # one warning (load_model's; the generator does not repeat it), the library's component,
    # written once
    assert len(shadows) == 1
    assert 'from the library' in with_library
    assert with_library.count('<component name="Lotka_Volterra">') == 1
    assert with_library.replace('\n        <!-- from the library -->', '') == pinned_only


@pytest.mark.integration
def test_a_component_name_two_sources_use_for_different_modules_comes_from_the_module_s_file(
        tmp_path):
    # the library defines another Lotka_Volterra version on a component of the pinned one's
    # name; a model of that version gets the library's component alone
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    prefix = 'Lotka_Volterra'
    resources = tmp_path / 'resources'
    os.makedirs(resources)
    shutil.copy(os.path.join(RESOURCES_DIR, f'{prefix}_parameters.json'), resources)
    with open(os.path.join(RESOURCES_DIR, f'{prefix}_module_array.csv')) as f:
        array = f.read()
    (subtype,) = {line.split(',')[1] for line in array.splitlines()[1:]}
    with open(resources / f'{prefix}_module_array.csv', 'w') as f:
        f.write(array.replace(f',{subtype},', ',library_v01,'))
    library = str(tmp_path / 'library')
    _copy(os.path.join(library, 'lv'), 'from the library', subtype='library_v01')
    out = tmp_path / 'generated'
    assert generate_with_new_architecture(False, {
        'file_prefix': prefix, 'input_param_file': f'{prefix}_parameters.json',
        'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': str(resources),
        'generated_models_dir': str(out), 'DEBUG': False, 'module_library_dirs': [library]})
    with open(out / prefix / f'{prefix}_modules.cellml') as f:
        modules = f.read()
    assert modules.count('<component name="Lotka_Volterra">') == 1
    assert 'from the library' in modules


@pytest.mark.unit
def test_an_identical_copy_of_a_pinned_module_is_used_without_a_warning(tmp_path, caplog):
    library = str(tmp_path / 'library')
    shutil.copytree(os.path.dirname(_pinned_config()), library)
    config = os.path.join(library, os.path.basename(_pinned_config()))
    with caplog.at_level(logging.DEBUG, logger='libcuflynx.utilities.module_library'):
        sources, shadows = _sources(module_library_dirs=[library])
    assert not shadows
    assert sources.component_registry()[KEY]['config_path'] == config
    assert (_pinned_config(), KEY) in sources.excluded_entries
    assert 'Lotka_Volterra/Lotka1925_v01' in caplog.text


@pytest.mark.unit
def test_many_shadowed_types_give_a_one_line_warning(tmp_path, caplog):
    """A library shadowing many types (a physiome-modules checkout over the pinned release)
    gives one short line, counted by winning source; the debug log and ``shadowed`` keep all."""
    first, second = str(tmp_path / 'first'), str(tmp_path / 'second')
    _copy(first, 'first')
    _copy(second, 'second')
    subtypes = [f'v{i:02d}' for i in range(40)]
    for directory in (first, second):
        config = os.path.join(directory, 'Lotka_Volterra_modules_config.json')
        with open(config) as f:
            (entry,) = json.load(f)
        with open(config, 'w') as f:
            json.dump([dict(entry, module_subtype=s) for s in subtypes], f)
    with caplog.at_level(logging.DEBUG, logger='libcuflynx.utilities.module_library'):
        _, (shadow,) = _sources(only=True, module_library_dirs=[first, second])
    message = str(shadow)
    assert '\n' not in message and len(message) < 400, message
    assert '40 module type(s)' in message and '40 from module_library_dirs[0]' in message
    assert len(shadow.shadowed) == 40
    assert caplog.text.count('Lotka_Volterra/v') == 40
