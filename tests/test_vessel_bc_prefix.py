"""
The first two letters of a ``module_subtype`` (``module_subtype``) are a vessel BC pair (``vv``,
``vp``, ``pv``, ``pp``) only for vessel modules. Any other module may have any module_subtype,
e.g. ``lv_test``, ``rv``, ``SN_soma`` or ``cardiomyocyte``, without an ``nn`` prefix.

Before, every connection whose sides did not start with ``nn`` had its BC letters checked,
so a non-vessel named ``lv_...`` (ends in ``v``) feeding one not starting with ``p`` stopped
generation, and a non-vessel neighbour of an Nout junction lost its connection.
"""
import textwrap

import numpy as np
import pandas as pd
import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.generators.CVSCellMLGenerator import CVS0DCellMLGenerator
from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.utilities.vessel_bc import has_vessel_ports, is_vessel_bc, is_vessel_module

VESSEL_PORTS = {
    'entrance_ports': [{'port_type': 'vessel_port', 'variables': ['v_in', 'u']}],
    'exit_ports': [{'port_type': 'vessel_port', 'variables': ['v', 'u_out']}],
    'general_ports': [],
}
MICRO_PORTS = {
    'entrance_ports': [{'port_type': 'flow_port', 'variables': ['v_in']},
                       {'port_type': 'pressure_port', 'variables': ['u']}],
    'exit_ports': [{'port_type': 'flow_port', 'variables': ['v']},
                   {'port_type': 'pressure_port', 'variables': ['u_out']}],
    'general_ports': [],
}
SIGNAL_PORTS = {
    'entrance_ports': [{'port_type': 'signal_port', 'variables': ['s_in']}],
    'exit_ports': [{'port_type': 'signal_port', 'variables': ['s']}],
    'general_ports': [],
}


# ---------------------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize('bc', ['vv', 'vp', 'pv', 'pp', 'vp_nonlinear', 'pv_micro'])
def test_vessel_bc_prefixes(bc):
    assert is_vessel_bc(bc)


@pytest.mark.parametrize('bc', ['nn', 'nn_constant', 'lv_test', 'rv', 'SN_soma', 'cardiomyocyte',
                                'Up_ctrl', 'ventilated', 'v', 'p', '', None])
def test_non_vessel_bc_prefixes(bc):
    assert not is_vessel_bc(bc)


def test_vessel_module_needs_vessel_ports():
    assert is_vessel_module({'module_subtype': 'vp', **VESSEL_PORTS})
    assert is_vessel_module({'module_subtype': 'pv_micro', **MICRO_PORTS})
    # a BC-like name on a module without vessel ports is not a vessel
    assert not is_vessel_module({'module_subtype': 'pp_cell', **SIGNAL_PORTS})
    # nn modules with a vessel_port (the constant BCs) stay non-vessels
    assert not is_vessel_module({'module_subtype': 'nn_constant', **VESSEL_PORTS})
    assert not is_vessel_module({'module_subtype': 'lv_test', **VESSEL_PORTS})
    # without port info (the raw module array) the prefix decides
    assert has_vessel_ports({'module_subtype': 'vp'}) is None
    assert is_vessel_module({'module_subtype': 'vp'})
    assert not is_vessel_module({'module_subtype': 'lv'})
    # pandas rows and itertuples() rows work too
    df = pd.DataFrame([{'name': 'a', 'module_subtype': 'vp', **VESSEL_PORTS},
                       {'name': 'b', 'module_subtype': 'lv_test', **SIGNAL_PORTS}])
    assert [is_vessel_module(row) for _, row in df.iterrows()] == [True, False]
    assert [is_vessel_module(row) for row in df.itertuples()] == [True, False]


# ---------------------------------------------------------------------------------------
# the connection check
# ---------------------------------------------------------------------------------------

_check = CVS0DCellMLGenerator._CVS0DCellMLGenerator__check_input_output_modules


def _pair_df(main_bc, main_ports, out_bc, out_ports):
    return pd.DataFrame([
        {'name': 'a', 'module_subtype': main_bc, 'component_type': 'a_type', 'module_type': 'a_type',
         'inp_instances': [], 'out_instances': ['b'], **main_ports},
        {'name': 'b', 'module_subtype': out_bc, 'component_type': 'b_type', 'module_type': 'b_type',
         'inp_instances': ['a'], 'out_instances': [], **out_ports},
    ])


def _run_check(df):
    a, b = df.iloc[0], df.iloc[1]
    _check(None, df, 'a', 'b', a.module_subtype, b.module_subtype, a.component_type, b.component_type)


@pytest.mark.parametrize('main_bc, out_bc', [('vv', 'vp'), ('vp', 'pv'), ('pv_micro', 'vv_micro')])
def test_mismatched_vessel_pair_still_fails(main_bc, out_bc):
    ports = MICRO_PORTS if main_bc.endswith('micro') else VESSEL_PORTS
    with pytest.raises(CAInputError, match='output BC is'):
        _run_check(_pair_df(main_bc, ports, out_bc, ports))


@pytest.mark.parametrize('main_bc, out_bc', [('vv', 'pv'), ('vp', 'vv'), ('pv', 'pp')])
def test_matched_vessel_pair_passes(main_bc, out_bc):
    _run_check(_pair_df(main_bc, VESSEL_PORTS, out_bc, VESSEL_PORTS))


@pytest.mark.parametrize('main, out', [
    (('vv', VESSEL_PORTS), ('lv_test', SIGNAL_PORTS)),       # vessel -> non-vessel
    (('lv_test', SIGNAL_PORTS), ('rv_test', SIGNAL_PORTS)),  # non-vessel -> non-vessel
    (('Up_ctrl', SIGNAL_PORTS), ('vp', VESSEL_PORTS)),       # non-vessel -> vessel
    (('vv', VESSEL_PORTS), ('pp_cell', SIGNAL_PORTS)),       # BC-like name, no vessel ports
    (('vv', VESSEL_PORTS), ('nn', VESSEL_PORTS)),            # nn unchanged
    (('nn_constant', VESSEL_PORTS), ('vv', VESSEL_PORTS)),
])
def test_non_vessel_neighbour_skips_bc_check(main, out):
    _run_check(_pair_df(main[0], main[1], out[0], out[1]))


# ---------------------------------------------------------------------------------------
# generation with non-vessel modules of arbitrary names
# ---------------------------------------------------------------------------------------

SOURCE_CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="modules" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
    <component name="bc_test_source">
        <variable name="t" public_interface="in" units="second"/>
        <variable name="s_init" public_interface="in" units="dimensionless"/>
        <variable name="k" public_interface="in" units="bc_test_per_second"/>
        <variable initial_value="s_init" name="s" public_interface="out" units="dimensionless"/>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><eq/>
                <apply><diff/><bvar><ci>t</ci></bvar><ci>s</ci></apply>
                <apply><minus/><apply><times/><ci>k</ci><ci>s</ci></apply></apply>
            </apply>
        </math>
    </component>
</model>
"""

SINK_CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="modules" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
    <component name="bc_test_sink">
        <variable name="t" public_interface="in" units="second"/>
        <variable name="s_in" public_interface="in" units="dimensionless"/>
        <variable name="gain" public_interface="in" units="dimensionless"/>
        <variable name="y" public_interface="out" units="dimensionless"/>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><eq/><ci>y</ci><apply><times/><ci>gain</ci><ci>s_in</ci></apply></apply>
        </math>
    </component>
</model>
"""

UNITS_CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="Units" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
    <units name="bc_test_per_second">
        <unit exponent="-1" units="second"/>
    </units>
</model>
"""


def _config_entry(module_type, bc_type, file_stem, component_type, entrance, exit_, variables):
    import json
    return json.dumps([{
        'module_type': module_type, 'module_subtype': bc_type, 'module_format': 'cellml',
        'component_file': f'{file_stem}_modules.cellml', 'component_type': component_type,
        'entrance_ports': entrance, 'exit_ports': exit_, 'general_ports': [],
        'variables_and_units': variables,
    }], indent=2)


def _write_library_module(library_dir, dir_name, cellml, config):
    module_dir = library_dir / dir_name
    module_dir.mkdir(parents=True, exist_ok=True)
    (module_dir / f'{dir_name}_modules.cellml').write_text(cellml)
    (module_dir / f'{dir_name}_modules_config.json').write_text(config)
    (module_dir / f'{dir_name}_units.cellml').write_text(UNITS_CELLML)


def _write_source_and_sink(library_dir, source_bc, sink_bc):
    _write_library_module(library_dir, 'bc_test_source', SOURCE_CELLML, _config_entry(
        'bc_test_source', source_bc, 'bc_test_source', 'bc_test_source', [],
        [{'port_type': 'signal_port', 'variables': ['s']}],
        [['s_init', 'dimensionless', 'access', 'constant'],
         ['k', 'bc_test_per_second', 'access', 'constant'],
         ['s', 'dimensionless', 'access', 'variable']]))
    _write_library_module(library_dir, 'bc_test_sink', SINK_CELLML, _config_entry(
        'bc_test_sink', sink_bc, 'bc_test_sink', 'bc_test_sink',
        [{'port_type': 'signal_port', 'variables': ['s_in']}], [],
        [['gain', 'dimensionless', 'access', 'constant'],
         ['s_in', 'dimensionless', 'access', 'variable'],
         ['y', 'dimensionless', 'access', 'variable']]))


def _generate(tmp_path, prefix, module_array, parameters, library_dir):
    resources_dir = tmp_path / 'resources'
    resources_dir.mkdir(parents=True, exist_ok=True)
    (resources_dir / f'{prefix}_module_array.csv').write_text(textwrap.dedent(module_array))
    from _parameters import write_parameters
    write_parameters(resources_dir / f'{prefix}_parameters.json', textwrap.dedent(parameters))
    config = {
        'file_prefix': prefix,
        'input_param_file': f'{prefix}_parameters.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'resources_dir': str(resources_dir),
        'generated_models_dir': str(tmp_path / 'generated_models'),
        'module_library_dirs': [str(library_dir)],
        'DEBUG': False,
    }
    assert generate_with_new_architecture(False, config)
    return tmp_path / 'generated_models' / prefix


def _run(model_path, variables, sim_time=1.0):
    helper = get_simulation_helper(model_path=str(model_path), solver='CVODE_myokit',
                                   model_type='cellml', dt=0.01, sim_time=sim_time,
                                   pre_time=0.0)
    helper.run()
    results = helper.get_results([[v] for v in variables], flatten=True)
    return np.asarray(helper.get_time()), {v: np.asarray(r).ravel()
                                           for v, r in zip(variables, results)}


@pytest.mark.integration
@pytest.mark.parametrize('source_bc, sink_bc', [
    ('lv_test', 'rv_test'),           # 'lv' ends in v, 'rv' does not start with p
    ('Up_ctrl', 'lv_test'),           # 'Up' ends in p, 'lv' does not start with v
    ('SN_soma_v01', 'cardiomyocyte_v01'),
])
def test_non_vessel_modules_with_arbitrary_names_connect_and_generate(tmp_path, source_bc, sink_bc):
    library_dir = tmp_path / 'library'
    _write_source_and_sink(library_dir, source_bc, sink_bc)
    generated_dir = _generate(
        tmp_path, 'bc_names',
        f"""\
        name,module_subtype,module_type,inp_instances,out_instances
        src,{source_bc},bc_test_source,,snk
        snk,{sink_bc},bc_test_sink,src,
        """,
        """\
        variable_name,units,value,data_reference
        src/s_init,dimensionless,2.0,test
        src/k,bc_test_per_second,0.5,test
        snk/gain,dimensionless,3.0,test
        """,
        library_dir)

    model_text = (generated_dir / 'bc_names.cellml').read_text()
    assert '<map_components component_1="src_module" component_2="snk_module"/>' in model_text
    t, res = _run(generated_dir / 'bc_names.cellml', ['snk/y'], sim_time=2.0)
    np.testing.assert_allclose(res['snk/y'], 3.0 * 2.0 * np.exp(-0.5 * t), rtol=1e-4)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.usefixtures('skip_generated_model_checks')
def test_renaming_junction_non_vessel_neighbours_changes_nothing(tmp_path):
    """generic_junction_test_open_loop has a K_tube (material_prop_visco_const, module_subtype
    Olufsen2000_v01) next to every Nout_junction. Giving those K_tubes the version name
    ``lv_test`` instead generates the same model: they are still not taken into the junction
    nodes nor checked as vessel BCs."""
    import glob
    import json
    import os
    import re
    from libcuflynx.utilities.library_download import pinned_library_dir

    config_file, = glob.glob(os.path.join(
        pinned_library_dir(), '**', 'material_prop_visco_const_Olufsen2000_v01_modules_config.json'),
        recursive=True)
    entry, = json.load(open(config_file))
    entry.pop('default_parameterisation', None)
    cellml = open(os.path.join(os.path.dirname(config_file), entry['component_file'])).read()
    component = re.search(r'<component name="material_prop_visco_const_type".*?</component>',
                          cellml, re.S).group(0)
    component = component.replace('"material_prop_visco_const_type"', '"K_tube_lv_test_type"', 1)
    library_dir = tmp_path / 'library'
    module_dir = library_dir / 'K_tube_lv_test'
    module_dir.mkdir(parents=True)
    (module_dir / 'K_tube_lv_test_modules.cellml').write_text(
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        '<model name="modules" xmlns="http://www.cellml.org/cellml/1.1#" '
        'xmlns:cellml="http://www.cellml.org/cellml/1.1#">\n' + component + '\n</model>\n')
    entry = dict(entry, module_subtype='lv_test', component_type='K_tube_lv_test_type',
                 component_file='K_tube_lv_test_modules.cellml')
    (module_dir / 'K_tube_lv_test_modules_config.json').write_text(json.dumps([entry]))

    resources = os.path.join(os.path.dirname(__file__), '..', 'tests', 'test_inputs', 'resources')
    module_array = open(os.path.join(resources, 'generic_junction_test_open_loop_module_array.csv')).read()
    parameters = open(os.path.join(resources, 'generic_junction_test_open_loop_parameters.json')).read()
    renamed = re.sub(r'^(K_tube_\w+),Olufsen2000_v01,material_prop_visco_const,',
                     r'\1,lv_test,material_prop_visco_const,', module_array, flags=re.M)
    assert renamed.count(',lv_test,') > 50

    # the pinned library, beside library_dir
    original_dir = _generate(tmp_path / 'original', 'gj', module_array, parameters, library_dir)
    renamed_dir = _generate(tmp_path / 'renamed', 'gj', renamed, parameters, library_dir)
    original = (original_dir / 'gj.cellml').read_text()
    renamed_model = (renamed_dir / 'gj.cellml').read_text()
    assert original == renamed_model.replace('K_tube_lv_test_type', 'material_prop_visco_const_type')
