"""A module-array connection that names port_types couples only those types
(``{"name": ..., "port_types": [...]}`` in inp_instances / out_instances; physiome_schemas
module_array). Either side may name them; both must agree. A type it leaves out is not coupled
by that connection, and its ports are not counted in the order a module's inputs take its ports
of that type (generators/port_order.py)."""
import json
import re

import numpy as np
import pytest

from libcuflynx.errors import CAInputError
from libcuflynx.generators.port_order import couples, neighbour_port_index
from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.utilities.config_schemas import (dump_vessel_records, normalise_vessel_records,
                                                 share_connection_port_types,
                                                 vessel_records_to_frame,
                                                 vessel_records_to_string_frame)
from _parameters import write_parameters

# src sends d (drive) and l (level); sink takes two drive inputs and one level input:
# dx/dt = d_1 + 10 d_2 + 100 l_in
MODULES_CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="modules" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
    <component name="src_type">
        <variable name="d" public_interface="out" units="per_s"/>
        <variable name="l" public_interface="out" units="per_s"/>
    </component>
    <component name="sink_type">
        <variable name="t" public_interface="in" units="second"/>
        <variable name="d_1" public_interface="in" units="per_s"/>
        <variable name="d_2" public_interface="in" units="per_s"/>
        <variable name="l_in" public_interface="in" units="per_s"/>
        <variable initial_value="0" name="x" public_interface="out" units="dimensionless"/>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><eq/>
                <apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
                <apply><plus/>
                    <ci>d_1</ci>
                    <apply><times/><cn cellml:units="dimensionless">10</cn><ci>d_2</ci></apply>
                    <apply><times/><cn cellml:units="dimensionless">100</cn><ci>l_in</ci></apply>
                </apply>
            </apply>
        </math>
    </component>
</model>
"""


def _port(port_type, variable):
    return {'port_type': port_type, 'variables': [variable]}


MODULES_CONFIG = [
    {'module_type': 'src', 'module_subtype': 'nn', 'module_format': 'cellml',
     'component_file': 'pt_modules.cellml', 'component_type': 'src_type',
     'entrance_ports': [], 'exit_ports': [_port('drive', 'd'), _port('level', 'l')],
     'general_ports': [],
     'variables_and_units': [['d', 'per_s', 'access', 'constant'],
                             ['l', 'per_s', 'access', 'constant']]},
    {'module_type': 'sink', 'module_subtype': 'nn', 'module_format': 'cellml',
     'component_file': 'pt_modules.cellml', 'component_type': 'sink_type',
     'entrance_ports': [_port('drive', 'd_1'), _port('drive', 'd_2'), _port('level', 'l_in')],
     'exit_ports': [], 'general_ports': [],
     'variables_and_units': [['d_1', 'per_s', 'access', 'boundary_condition'],
                             ['d_2', 'per_s', 'access', 'boundary_condition'],
                             ['l_in', 'per_s', 'access', 'boundary_condition'],
                             ['x', 'dimensionless', 'access', 'variable']]},
]

# a: d = 1, l = 2; b: d = 3, l = 4; the sink's unconnected d_2 = 5
PARAMETERS = [{'variable_name': name, 'units': 'per_s', 'value': value, 'data_reference': 'test'}
              for name, value in (('a/d', 1.0), ('a/l', 2.0), ('b/d', 3.0), ('b/l', 4.0),
                                  ('s/d_2', 5.0))]


def _rec(name, module_type, inp=(), out=()):
    return {'name': name, 'module_type': module_type, 'module_subtype': 'nn',
            'inp_instances': list(inp), 'out_instances': list(out)}


def _generate(tmp_path, records):
    modules = tmp_path / 'external_modules'
    modules.mkdir(exist_ok=True)
    (modules / 'pt_modules.cellml').write_text(MODULES_CELLML)
    (modules / 'pt_modules_config.json').write_text(json.dumps(MODULES_CONFIG))
    resources = tmp_path / 'resources'
    resources.mkdir(exist_ok=True)
    (resources / 'pt_module_array.json').write_text(json.dumps(records))
    write_parameters(resources / 'pt_parameters.json', PARAMETERS)
    config = {'file_prefix': 'pt', 'input_param_file': 'pt_parameters.json',
              'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': str(resources),
              'generated_models_dir': str(tmp_path / 'generated'),
              'external_modules_dir': str(modules), 'DEBUG': False}
    ok = generate_with_new_architecture(False, config)
    return ok, tmp_path / 'generated' / 'pt' / 'pt.cellml'


def _mappings(cellml_text):
    """{(component_1, component_2): {(variable_1, variable_2), ...}}."""
    out = {}
    for block in re.findall(r'<connection>(.*?)</connection>', cellml_text, re.S):
        comps = re.search(r'component_1="([^"]+)"\s+component_2="([^"]+)"', block).groups()
        out.setdefault(comps, set()).update(
            re.findall(r'variable_1="([^"]+)"\s+variable_2="([^"]+)"', block))
    return out


def _mapped(mappings, comp_a, var_a, comp_b, var_b):
    return ((var_a, var_b) in mappings.get((comp_a, comp_b), set()) or
            (var_b, var_a) in mappings.get((comp_b, comp_a), set()))


# the sink names, for each input, the one type it couples: a gives only its level and b only
# its drive, so b takes the first drive port although a is listed first
SPLIT = [_rec('a', 'src', out=['s']), _rec('b', 'src', out=['s']),
         _rec('s', 'sink', inp=[{'name': 'a', 'port_types': ['level']},
                                {'name': 'b', 'port_types': ['drive']}])]


@pytest.mark.integration
def test_a_connection_couples_only_the_port_types_it_names(tmp_path):
    ok, model = _generate(tmp_path, SPLIT)
    assert ok
    mappings = _mappings(model.read_text())
    assert _mapped(mappings, 'a_module', 'l', 's_module', 'l_in')
    assert _mapped(mappings, 'b_module', 'd', 's_module', 'd_1')
    assert not _mapped(mappings, 'a_module', 'd', 's_module', 'd_1')
    # no neighbour sets d_2: it comes from the parameters
    assert _mapped(mappings, 'parameters', 'd_2_s', 's_module', 'd_2')
    helper = get_simulation_helper(model_path=str(model), solver='CVODE_myokit',
                                   model_type='cellml', dt=0.1, sim_time=1.0, pre_time=0.0)
    helper.run()
    x = np.asarray(helper.get_results([['s/x']], flatten=True)[0]).ravel()
    # d_1 = b's d (3), d_2 the parameter (5), l_in = a's l (2)
    assert x[-1] - x[0] == pytest.approx(3 + 10 * 5 + 100 * 2, rel=1e-6)


@pytest.mark.integration
def test_without_port_types_both_types_couple(tmp_path):
    """The same array listing a by name: a couples its drive too, taking d_1, so b's drive
    takes d_2, and b's level finds the sink's one level port taken."""
    records = [_rec('a', 'src', out=['s']), _rec('b', 'src', out=['s']),
               _rec('s', 'sink', inp=['a', {'name': 'b', 'port_types': ['drive']}])]
    ok, model = _generate(tmp_path, records)
    mappings = _mappings(model.read_text())
    assert _mapped(mappings, 'a_module', 'd', 's_module', 'd_1')
    assert _mapped(mappings, 'a_module', 'l', 's_module', 'l_in')
    assert _mapped(mappings, 'b_module', 'd', 's_module', 'd_2')


@pytest.mark.integration
def test_the_two_sides_must_name_the_same_port_types(tmp_path):
    records = [_rec('a', 'src', out=[{'name': 's', 'port_types': ['drive']}]),
               _rec('b', 'src', out=['s']), SPLIT[2]]
    with pytest.raises(CAInputError, match=r"from \"a\" to \"s\" names port_types \['drive'\] "
                                           r"in \"a\"'s out_instances but \['level'\]"):
        _generate(tmp_path, records)


@pytest.mark.integration
def test_a_port_type_the_modules_do_not_share_is_refused(tmp_path):
    records = [_rec('a', 'src', out=['s']), _rec('b', 'src', out=['s']),
               _rec('s', 'sink', inp=[{'name': 'a', 'port_types': ['level']},
                                      {'name': 'b', 'port_types': ['vessel_port']}])]
    with pytest.raises(CAInputError, match=r"names port_types \['vessel_port'\].*"
                                           r"share only \['drive', 'level'\]"):
        _generate(tmp_path, records)


@pytest.mark.unit
def test_records_keep_names_and_carry_port_types_beside_them():
    records = normalise_vessel_records(SPLIT)
    assert records[2]['inp_instances'] == ['a', 'b']
    assert records[2]['inp_port_types'] == {'a': ['level'], 'b': ['drive']}
    assert 'out_port_types' not in records[0]
    shared = share_connection_port_types(records)
    assert shared[0]['out_port_types'] == {'s': ['level']}
    assert shared[1]['out_port_types'] == {'s': ['drive']}
    assert 'out_port_types' not in records[0]  # not modified
    frame = vessel_records_to_frame(shared)
    assert frame.at[2, 'inp_port_types'] == {'a': ['level'], 'b': ['drive']}
    assert frame.at[0, 'inp_port_types'] == {}
    assert 'inp_port_types' not in vessel_records_to_string_frame(shared).columns
    # written back as the connection objects
    assert json.loads(dump_vessel_records(records))[2]['inp_instances'] == SPLIT[2]['inp_instances']


@pytest.mark.unit
@pytest.mark.parametrize('entry, message', [
    ({'name': 'a', 'port_types': []}, 'non-empty list'),
    ({'name': 'a b'}, 'needs a "name"'),
    ({'port_types': ['drive']}, 'needs a "name"'),
])
def test_bad_connection_objects(entry, message):
    with pytest.raises(ValueError, match=message):
        normalise_vessel_records([_rec('s', 'sink', inp=[entry])])


@pytest.mark.unit
def test_port_types_is_not_a_record_key():
    record = dict(_rec('s', 'sink'), inp_port_types={'a': ['drive']})
    with pytest.raises(ValueError, match='is not a module-array key'):
        normalise_vessel_records([record])


@pytest.mark.unit
def test_a_neighbour_that_does_not_couple_a_type_is_not_counted():
    ports = [_port('vessel_port', 'v_1'), _port('vessel_port', 'v_2')]
    facing = {'q': ['vessel_port', 'control'], 'p': ['vessel_port']}.get
    only_control = {'q': ['control']}
    assert neighbour_port_index(ports, ['q', 'p'], 'p', 'vessel_port', facing) == 1
    assert neighbour_port_index(ports, ['q', 'p'], 'p', 'vessel_port', facing, only_control) == 0
    assert neighbour_port_index(ports, ['q', 'p'], 'q', 'vessel_port', facing, only_control) is None
    assert couples(only_control, 'q', 'control') and not couples(only_control, 'q', 'vessel_port')
    assert couples(only_control, 'p', 'vessel_port') and couples(float('nan'), 'q', 'x')
