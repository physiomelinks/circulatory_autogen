"""
Tests for ``module_library_dirs`` and ``external_modules_dir``: generating models from a
per-module-directory library (laid out like physiome-modules) or a flat directory of modules,
beside the pinned physiome-modules release.
"""
import os
import textwrap

import numpy as np
import pytest

from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.errors import CAInputError
from libcuflynx.utilities.module_library import ModuleSources, collect_units

from _module_library import module_sources

DECAY_CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="modules" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
    <component name="{component_type}">
        <variable name="t" public_interface="in" units="second"/>
        <variable name="x_init" public_interface="in" units="dimensionless"/>
        <variable name="k" public_interface="in" units="lib_test_per_second"/>
        <variable initial_value="x_init" name="x" public_interface="out" units="dimensionless"/>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
                <eq/>
                <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
                <apply><minus/><apply><times/><ci>k</ci><ci>x</ci></apply></apply>
            </apply>
        </math>
    </component>
</model>
"""

DECAY_CONFIG = """\
[
  {{
    "module_type": "{module_type}",
    "module_subtype": "nn",
    "module_format": "cellml",
    "component_file": "{name}_modules.cellml",
    "component_type": "{component_type}",
    "entrance_ports": [],
    "exit_ports": [],
    "general_ports": [],
    "variables_and_units": [
      ["x_init", "dimensionless", "access", "constant"],
      ["k", "lib_test_per_second", "access", "constant"],
      ["x", "dimensionless", "access", "variable"]
    ]
  }}
]
"""

UNITS_CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="Units" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
    <units name="lib_test_per_second">
        <unit exponent="{exponent}" units="second"/>
    </units>
</model>
"""


def _write_module(library_dir, name, module_type, component_type, units_exponent='-1'):
    module_dir = os.path.join(library_dir, name)
    os.makedirs(module_dir, exist_ok=True)
    with open(os.path.join(module_dir, f'{name}_modules.cellml'), 'w') as f:
        f.write(DECAY_CELLML.format(component_type=component_type))
    with open(os.path.join(module_dir, f'{name}_modules_config.json'), 'w') as f:
        f.write(DECAY_CONFIG.format(module_type=module_type, name=name, component_type=component_type))
    with open(os.path.join(module_dir, f'{name}_units.cellml'), 'w') as f:
        f.write(UNITS_CELLML.format(exponent=units_exponent))
    # Non-config JSON next to a module must not be read as a module config.
    with open(os.path.join(module_dir, f'{name}_obs_data.json'), 'w') as f:
        f.write('{"data_items": []}')
    return module_dir


def _write_resources(resources_dir, prefix, module_type, k=0.5, x_init=2.0):
    os.makedirs(resources_dir, exist_ok=True)
    with open(os.path.join(resources_dir, f'{prefix}_module_array.csv'), 'w') as f:
        f.write(textwrap.dedent(f"""\
            name,module_subtype,module_type,inp_instances,out_instances
            decay,nn,{module_type},,
            """))
    from _parameters import write_parameters
    write_parameters(os.path.join(resources_dir, f'{prefix}_parameters.json'),
                     textwrap.dedent(f"""\
                         variable_name,units,value,data_reference
                         decay/x_init,dimensionless,{x_init},test
                         decay/k,lib_test_per_second,{k},test
                         """))


def _config(tmp_path, prefix, library_dir):
    config = {
        'file_prefix': prefix,
        'input_param_file': f'{prefix}_parameters.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'resources_dir': str(tmp_path / 'resources'),
        'generated_models_dir': str(tmp_path / 'generated_models'),
        'module_library_dirs': [library_dir],
        'DEBUG': False,
    }
    return config


@pytest.mark.integration
def test_module_library_dir(tmp_path):
    """A model is generated from a module in module_library_dirs, and its units come from the
    module's own units file."""
    library_dir = str(tmp_path / 'library')
    _write_module(library_dir, 'decay', 'decay', 'decay_type')
    _write_resources(str(tmp_path / 'resources'), 'lib_decay', 'decay')

    config = _config(tmp_path, 'lib_decay', library_dir)
    assert generate_with_new_architecture(False, config)

    generated_dir = tmp_path / 'generated_models' / 'lib_decay'
    modules_text = (generated_dir / 'lib_decay_modules.cellml').read_text()
    assert '<component name="decay_type"' in modules_text
    units_text = (generated_dir / 'lib_decay_units.cellml').read_text()
    assert 'lib_test_per_second' in units_text

    # The library model runs and matches x = x_init * exp(-k t).
    helper = get_simulation_helper(model_path=str(generated_dir / 'lib_decay.cellml'),
                                   solver='CVODE_myokit', model_type='cellml',
                                   dt=0.01, sim_time=2.0, pre_time=0.0)
    helper.run()
    x = np.asarray(helper.get_results([['decay/x']], flatten=True)).ravel()
    t = np.asarray(helper.get_time())
    np.testing.assert_allclose(x, 2.0 * np.exp(-0.5 * t), rtol=1e-4)


def test_module_sources_library_recursive(tmp_path):
    library_dir = str(tmp_path / 'library')
    _write_module(library_dir, 'decay', 'decay', 'decay_type')
    sources = module_sources(external_modules_dir=None, module_library_dirs=library_dir)
    assert [os.path.basename(p) for p in sources.cellml_files] == ['decay_modules.cellml']
    assert [os.path.basename(p) for p in sources.config_files] == ['decay_modules_config.json']
    assert [os.path.basename(p) for p in sources.units_files] == ['decay_units.cellml']
    assert os.path.isfile(sources.base_script)


def test_identical_units_in_several_files_written_once(tmp_path):
    library_dir = str(tmp_path / 'library')
    a = _write_module(library_dir, 'a', 'a', 'a_type')
    b = _write_module(library_dir, 'b', 'b', 'b_type')
    units = collect_units([os.path.join(a, 'a_units.cellml'), os.path.join(b, 'b_units.cellml')])
    assert [name for name, _ in units] == ['lib_test_per_second']


def test_units_written_with_different_number_formats_are_the_same(tmp_path):
    '''``-1`` and ``-1.0`` are one exponent (the fermenter benchmark's volt_per_sec and the
    pinned library's), so the unit is written once, not refused.'''
    library_dir = str(tmp_path / 'library')
    a = _write_module(library_dir, 'a', 'a', 'a_type', units_exponent='-1')
    b = _write_module(library_dir, 'b', 'b', 'b_type', units_exponent='-1.0')
    units = collect_units([os.path.join(a, 'a_units.cellml'), os.path.join(b, 'b_units.cellml')])
    assert [name for name, _ in units] == ['lib_test_per_second']


def test_a_default_exponent_written_or_left_out_is_the_same():
    from libcuflynx.utilities.module_library import _canonical_units
    written = '<units name="u"><unit units="volt" exponent="1" multiplier="1.0"/></units>'
    left_out = '<units name="u"><unit units="volt"/></units>'
    assert _canonical_units(written) == _canonical_units(left_out)
    assert _canonical_units('<units name="L"><unit units="meter" prefix="deci" exponent="3"/></units>') \
        == _canonical_units('<units name="L"><unit units="metre" prefix="deci" exponent="3.0"/></units>')
    assert _canonical_units(written) != _canonical_units(
        '<units name="u"><unit units="volt" multiplier="1000"/></units>')


def test_conflicting_units_raise(tmp_path):
    library_dir = str(tmp_path / 'library')
    a = _write_module(library_dir, 'a', 'a', 'a_type', units_exponent='-1')
    b = _write_module(library_dir, 'b', 'b', 'b_type', units_exponent='-2')
    with pytest.raises(ValueError, match='lib_test_per_second'):
        collect_units([os.path.join(a, 'a_units.cellml'), os.path.join(b, 'b_units.cellml')])


def _units_file(path, *blocks):
    path.write_text('<model name="u" xmlns="http://www.cellml.org/cellml/1.1#">'
                    + ''.join(blocks) + '</model>')
    return str(path)


PICO_PER_S = ('<units name="pL_per_s"><unit units="litre" prefix="pico"/>'
              '<unit units="second" exponent="-1"/></units>')


def test_a_unit_spelled_two_ways_is_written_once_as_first_defined(tmp_path):
    '''``pico`` ``litre`` per second and a file's own ``pL`` per second are one unit (#906).'''
    a = _units_file(tmp_path / 'a_units.cellml', PICO_PER_S)
    b = _units_file(tmp_path / 'b_units.cellml',
                    '<units name="pL"><unit units="liter" prefix="-12"/></units>',
                    '<units name="pL_per_s"><unit units="pL"/><unit units="second" exponent="-1"/></units>')
    assert collect_units([a, b]) == [('pL_per_s', PICO_PER_S),
                                     ('pL', '<units name="pL"><unit units="liter" prefix="-12"/></units>')]


@pytest.mark.parametrize('other', [
    '<units name="pL_per_s"><unit units="litre" prefix="nano"/><unit units="second" exponent="-1"/></units>',
    '<units name="pL_per_s"><unit units="litre" prefix="pico"/><unit units="metre" exponent="-1"/></units>',
    '<units name="pL_per_s"><unit units="nL"/><unit units="second" exponent="-1"/></units>',
])
def test_a_unit_spelled_two_ways_as_different_units_or_unresolved_raises(tmp_path, other):
    a = _units_file(tmp_path / 'a_units.cellml', PICO_PER_S)
    b = _units_file(tmp_path / 'b_units.cellml', other)
    with pytest.raises(ValueError, match='pL_per_s'):
        collect_units([a, b])


@pytest.mark.parametrize('celsius', [
    '<unit units="celsius"/>',
    '<unit units="celsius" prefix="milli"/>',
    '<unit units="joule"/><unit units="celsius" exponent="-1"/>',
])
@pytest.mark.parametrize('other', ['<units name="T"><unit units="kelvin"/></units>', ''])
def test_units_made_from_celsius_are_refused(tmp_path, celsius, other):
    """CellML 2.0 has no celsius (#1196), and it is never taken as kelvin (#911)."""
    a = _units_file(tmp_path / 'a_units.cellml', other)
    b = _units_file(tmp_path / 'b_units.cellml', f'<units name="T">{celsius}</units>')
    with pytest.raises(CAInputError, match=r'units "T" in .*b_units\.cellml uses celsius.*Use kelvin'):
        collect_units([a, b])


def test_a_file_may_define_its_own_celsius(tmp_path):
    a = _units_file(tmp_path / 'a_units.cellml', '<units name="celsius"><unit units="kelvin"/></units>')
    b = _units_file(tmp_path / 'b_units.cellml',
                    '<units name="mC"><unit units="celsius" prefix="milli"/></units>')
    assert [name for name, _ in collect_units([a, b])] == ['celsius', 'mC']


def _decay_with_celsius(tmp_path, extra):
    """The config of a decay model whose component also holds ``extra``, and its modules file."""
    library_dir = str(tmp_path / 'library')
    modules = os.path.join(_write_module(library_dir, 'decay', 'decay', 'decay_type'),
                           'decay_modules.cellml')
    with open(modules) as f:
        text = f.read()
    with open(modules, 'w') as f:
        f.write(text.replace('</component>', f'{extra}</component>', 1))
    _write_resources(str(tmp_path / 'resources'), 'lib_celsius', 'decay')
    return _config(tmp_path, 'lib_celsius', library_dir), modules


@pytest.mark.integration
def test_a_module_variable_in_celsius_is_refused(tmp_path):
    config, modules = _decay_with_celsius(
        tmp_path, '<variable name="T" units="celsius" initial_value="1"/>')
    with pytest.raises(CAInputError) as error:
        generate_with_new_architecture(False, config)
    assert f'component "decay_type" in {modules} uses celsius' in str(error.value)
    assert 'Use kelvin' in str(error.value)


@pytest.mark.integration
@pytest.mark.parametrize('extra', [
    '<!-- was units="celsius" -->',
    '<units name="celsius"><unit units="kelvin"/></units>'
    '<variable name="T" units="celsius" initial_value="2"/>',
], ids=['in a comment', 'defined in the component'])
def test_celsius_that_generates_is_not_refused(tmp_path, extra):
    config, _ = _decay_with_celsius(tmp_path, extra)
    assert generate_with_new_architecture(False, config)


def test_missing_library_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ModuleSources({'external_modules_dir': None, 'module_library_dirs': [str(tmp_path / 'nope')]})


@pytest.mark.integration
def test_user_units_in_external_modules_dir(tmp_path):
    """A ``user_units.cellml`` in a flat external_modules_dir supplies the units of the
    modules next to it (issue #603)."""
    library_dir = str(tmp_path / 'library')
    module_dir = _write_module(library_dir, 'decay', 'decay', 'decay_type')
    external_dir = tmp_path / 'external_modules'
    external_dir.mkdir()
    for name in ('decay_modules.cellml', 'decay_modules_config.json'):
        os.replace(os.path.join(module_dir, name), external_dir / name)
    os.replace(os.path.join(module_dir, 'decay_units.cellml'), external_dir / 'user_units.cellml')
    _write_resources(str(tmp_path / 'resources'), 'ext_decay', 'decay')

    config = _config(tmp_path, 'ext_decay', None)
    del config['module_library_dirs']
    config['external_modules_dir'] = str(external_dir)
    assert generate_with_new_architecture(False, config)

    generated_dir = tmp_path / 'generated_models' / 'ext_decay'
    assert 'lib_test_per_second' in (generated_dir / 'ext_decay_units.cellml').read_text()
    helper = get_simulation_helper(model_path=str(generated_dir / 'ext_decay.cellml'),
                                   solver='CVODE_myokit', model_type='cellml',
                                   dt=0.01, sim_time=2.0, pre_time=0.0)
    helper.run()
    x = np.asarray(helper.get_results([['decay/x']], flatten=True)).ravel()
    t = np.asarray(helper.get_time())
    np.testing.assert_allclose(x, 2.0 * np.exp(-0.5 * t), rtol=1e-4)


def _write_version_renames(directory, entries):
    import json
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'version_renames.json'), 'w') as f:
        json.dump(entries, f)


@pytest.mark.unit
def test_a_renamed_version_names_its_replacement(tmp_path):
    """A module array naming a version the library's version_renames.json renamed (here twice)
    raises CAInputError naming the version it is now and the reasons."""
    from libcuflynx.errors import CAInputError
    library_dir = str(tmp_path / 'library')
    _write_module(library_dir, 'decay', 'decay', 'decay_type')
    _write_version_renames(library_dir, [
        {'from': ['old_decay', 'nn'], 'to': ['decay', 'v0'], 'reason': 'folded into decay'},
        {'from': ['decay', 'v0'], 'to': ['decay', 'nn'], 'reason': 'version renamed'}])
    _write_resources(str(tmp_path / 'resources'), 'renamed', 'old_decay')
    with pytest.raises(CAInputError, match=r'module_type = old_decay and module_subtype = nn was '
                       r'renamed \(folded into decay; then version renamed\): it is now '
                       r'module_type = decay and module_subtype = nn'):
        generate_with_new_architecture(False, _config(tmp_path, 'renamed', library_dir))

    # a version no file renames keeps the plain not-found error
    _write_resources(str(tmp_path / 'resources'), 'renamed', 'missing_decay')
    with pytest.raises(CAInputError, match="module_subtype = nn doesn't exist"):
        generate_with_new_architecture(False, _config(tmp_path, 'renamed', library_dir))


@pytest.mark.unit
def test_version_renames_of_a_checkout_and_of_its_modules_folder(tmp_path):
    from libcuflynx.utilities.module_library import version_renames
    checkout, modules = tmp_path / 'checkout', tmp_path / 'release'
    _write_version_renames(str(checkout / 'modules'), [{'from': ['a', 'nn'], 'to': ['a', 'v01']}])
    _write_version_renames(str(modules), [{'from': ['a', 'nn'], 'to': ['a', 'v02']},
                                          {'from': ['b', 'nn'], 'to': ['c', 'v01']}])
    renames = version_renames([str(checkout), str(modules)])
    assert {k: tuple(e['to']) for k, e in renames.items()} == {('a', 'nn'): ('a', 'v01'),
                                                               ('b', 'nn'): ('c', 'v01')}
    assert version_renames([str(tmp_path / 'empty')]) == {}
