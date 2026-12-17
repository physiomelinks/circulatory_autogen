'''Derivations of a module library's parameterisations, embedded in the models that use them.

A parameterisation may have ``<name>_derivations.json`` beside its parameters file, naming its
parameters as the parameterisation does: a supermodule's ``g/amp`` (``global/X`` or a plain name
for a global), a component module's own ``amp``. Each instance that uses the parameterisation
gets its own copy of every ``cellml`` derivation, the component ``<instance>__derivation_<name>``,
whose own parameters are ``<instance>/derivation_<name>/<symbol>`` in the model's parameters file
(derivations/embed.py).

The library here: ``flow_src`` (component) has the default parameterisation ``src``, with
derivations ``mean = frac * CO`` (CO an obs_data input item) and ``omega = ratio * amp``; the
supermodule ``flowpair`` has ``g/omega = ratio * g/amp`` in its default parameterisation.
'''

import copy
import json
import os
import shutil

import pytest

from _supermodules import write_supermodules
from test_config_schemas import _prescribed_params, _write_library, modules_config
from test_json_module_arrays import FLOWPAIR, _rec, _write_array, _write_instances

from libcuflynx.derivations.embed import DerivationsSource
from libcuflynx.errors import CAInputError
from libcuflynx.scripts.script_generate_with_new_architecture import \
    generate_with_new_architecture
from libcuflynx.utilities import parameters_file

HERE = os.path.dirname(os.path.abspath(__file__))
FLOW_SHARE = os.path.join(HERE, 'test_inputs', 'embedded_derivations', 'flow_share.cellml')
PREFIX = 'libder'
CO = 1e-4

OMEGA_CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="omega_from_amp">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <component name="derivation">
    <variable name="a" units="dimensionless" initial_value="0"/>
    <variable name="ratio" units="per_s" initial_value="1"/>
    <variable name="omega" units="per_s"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>omega</ci><apply><times/><ci>ratio</ci><ci>a</ci></apply></apply>
    </math>
  </component>
</model>
'''


def _omega(amp):
    return {'name': 'omega', 'inputs': {'a': {'parameter': amp}},
            'fixed_constants': ['ratio'],
            'outputs': {'omega': amp.replace('amp', 'omega')}, 'cellml': 'omega.cellml'}


SRC_DERIVATIONS = [
    {'name': 'mean', 'inputs': {'CO': {'input_item': 'CO'}},
     'fixed_constants': ['frac'],
     'outputs': {'Q': 'mean'}, 'cellml': 'flow_share.cellml'},
    _omega('amp'),
]


def _add_derivations(parameterisation_dir, derivations, own):
    '''Give the parameterisation in ``parameterisation_dir`` the ``derivations`` and its
    derivations' own parameters ``own`` (``{derivation: {symbol: parameter}}``).'''
    name = os.path.basename(parameterisation_dir)
    shutil.copy(FLOW_SHARE, parameterisation_dir)
    with open(os.path.join(parameterisation_dir, 'omega.cellml'), 'w') as f:
        f.write(OMEGA_CELLML)
    with open(os.path.join(parameterisation_dir, f'{name}_derivations.json'), 'w') as f:
        json.dump({'derivations': derivations}, f)
    path = os.path.join(parameterisation_dir, f'{name}_parameters.json')
    doc = (parameters_file.read_parameters_file(path, kind=parameters_file.MODULE)
           if os.path.isfile(path) else parameters_file.new_document())
    for derivation, symbols in own.items():
        for symbol, parameter in symbols.items():
            parameters_file.set_leaf(doc, ['derivation_' + derivation, symbol], parameter)
    parameters_file.write_parameters_file(path, doc)


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    root = tmp_path_factory.mktemp('derivation_library')
    config = modules_config()
    flow_src = next(e for e in config if e['module_type'] == 'flow_src')
    flow_src['default_parameterisation'] = 'src'
    _write_library(root, {'schema_test_modules_config.json': config})
    src = root / 'parameterisations' / 'src'
    src.mkdir(parents=True)
    _add_derivations(str(src), SRC_DERIVATIONS,
                     {'mean': {'frac': {'value': 0.5, 'units': 'dimensionless',
                                        'data_reference': 'src parameterisation'}},
                      'omega': {'ratio': {'value': 2.0, 'units': 'per_s',
                                          'data_reference': 'src parameterisation'}}})
    write_supermodules(str(root), [dict(copy.deepcopy(FLOWPAIR), default_parameterisation='pair')],
                       'super_modules_config.json')
    _add_derivations(str(root / 'parameterisations' / 'pair'), [_omega('g/amp')],
                     {'omega': {'ratio': {'value': 4.0, 'units': 'per_s',
                                          'data_reference': 'flowpair parameterisation'}}})
    return str(root)


def _records():
    '''Two flowpair instances, each fed by its own source and read by its own reader.'''
    return [
        _rec('src_a', 'flow_src', out=['p1']),
        _rec('src_b', 'flow_src', out=['p2']),
        _rec('p1', 'flowpair', subtype='supermodule',
             per_submodule_inputs={'coll': ['src_a']}, per_submodule_outputs={'g': ['rd_a']}),
        _rec('p2', 'flowpair', subtype='supermodule',
             per_submodule_inputs={'coll': ['src_b']}, per_submodule_outputs={'g': ['rd_b']}),
        _rec('rd_a', 'reader', inp=['p1']),
        _rec('rd_b', 'reader', inp=['p2']),
    ]


HOST_PARAMS = _prescribed_params('src_a', 1.0e-5, 0.5, 6.0) + \
    _prescribed_params('src_b', 2.0e-5, 0.3, 4.0)


def _generate_with(tmp_path, library, leaves=None, obs=True):
    '''Generate the model of ``_records`` with ``HOST_PARAMS`` and the model-file ``leaves``
    (``{name: parameter}``, set over the instances' values); returns the generated folder.'''
    resources = tmp_path / 'resources'
    resources.mkdir(parents=True)
    _write_instances(_write_array(str(resources), PREFIX, _records(), 'json'), library)
    path = str(resources / f'{PREFIX}_parameters.json')
    doc = (parameters_file.read_parameters_file(path) if os.path.isfile(path)
           else parameters_file.new_document())
    for name, units, value in HOST_PARAMS:
        parameters_file.set_leaf(doc, name.split('/'), {'value': value, 'units': units,
                                                        'data_reference': 'test'})
    for name, parameter in (leaves or {}).items():
        parameters_file.set_leaf(doc, name.split('/'), parameter)
    parameters_file.write_parameters_file(path, doc)
    config = {'file_prefix': PREFIX, 'input_param_file': f'{PREFIX}_parameters.json',
              'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': str(resources),
              'generated_models_dir': str(tmp_path / 'generated'),
              'external_modules_dir': library, 'DEBUG': False}
    if obs:
        obs_path = resources / f'{PREFIX}_obs_data.json'
        obs_path.write_text(json.dumps({
            'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0]], 'params_to_change': {}},
            'data_items': [],
            'input_items': [{'data_item_name': 'CO', 'value': CO, 'std': 1e-5,
                             'unit': 'm3_per_s', 'data_reference': 'A'}]}))
        config['param_id_obs_path'] = str(obs_path)
    assert generate_with_new_architecture(False, config)
    return str(tmp_path / 'generated' / PREFIX)


def _values(model_dir, names):
    import myokit.formats.cellml as mc
    model = mc.CellMLImporter().model(os.path.join(model_dir, PREFIX + '_flat.cellml'))
    return {name: model.get(name).eval() for name in names}


def _parameters(model_dir):
    with open(os.path.join(model_dir, f'{PREFIX}_parameters.json')) as f:
        return json.load(f)


@pytest.mark.integration
def test_each_instance_gets_its_own_copy_of_its_parameterisations_derivations(tmp_path, library):
    model_dir = _generate_with(tmp_path, library)
    with open(os.path.join(model_dir, PREFIX + '.cellml')) as f:
        text = f.read()
    for component in ('p1__derivation_omega', 'p2__derivation_omega', 'src_a__derivation_mean',
                      'src_b__derivation_omega'):
        assert f'<component name="{component}">' in text
    values = _values(model_dir, ['p1__derivation_omega.omega', 'p2__derivation_omega.omega',
                                 'src_a__derivation_omega.omega', 'src_b__derivation_omega.omega',
                                 'src_a__derivation_mean.Q'])
    # the template's g/amp 0.25 times the flowpair parameterisation's ratio 4
    assert values['p1__derivation_omega.omega'] == pytest.approx(1.0, rel=1e-12)
    assert values['p2__derivation_omega.omega'] == pytest.approx(1.0, rel=1e-12)
    # a component module's own amp, the host's, times the src parameterisation's ratio 2
    assert values['src_a__derivation_omega.omega'] == pytest.approx(2 * 0.5, rel=1e-12)
    assert values['src_b__derivation_omega.omega'] == pytest.approx(2 * 0.3, rel=1e-12)
    # an input item from the obs_data, times the parameterisation's frac (not the CellML's 0.8)
    assert values['src_a__derivation_mean.Q'] == pytest.approx(0.5 * CO, rel=1e-12)

    doc = _parameters(model_dir)
    assert 'omega' not in doc['p1']['g'] and 'mean' not in doc['src_a']
    ratio = doc['p1']['derivation_omega']['ratio']
    assert ratio['value'] == pytest.approx(4.0) and ratio['units'] == 'per_s'
    assert ratio['data_reference'] == 'flowpair parameterisation'
    measured = doc['src_a']['derivation_mean']['CO']
    assert measured['value'] == pytest.approx(CO) and measured['origin'] == 'measured'
    # the library's derivations are read from the library again on regeneration
    assert not os.path.exists(os.path.join(model_dir, f'{PREFIX}_derivations.json'))

    # the model's parameters file got the instances' template, not the derivations' own values
    host = parameters_file.read_parameters_file(
        str(tmp_path / 'resources' / f'{PREFIX}_parameters.json'))
    assert 'amp' in host['p1']['g'] and 'derivation_omega' not in host['p1']


@pytest.mark.integration
def test_the_model_file_sets_one_instances_derivation_parameters(tmp_path, library):
    model_dir = _generate_with(tmp_path, library, leaves={
        'p2/derivation_omega/ratio': {'value': 10.0, 'units': 'per_s', 'data_reference': 'test'},
        'p2/g/amp': {'value': 0.5, 'units': 'dimensionless', 'data_reference': 'test'}})
    values = _values(model_dir, ['p1__derivation_omega.omega', 'p2__derivation_omega.omega'])
    assert values['p1__derivation_omega.omega'] == pytest.approx(1.0, rel=1e-12)
    assert values['p2__derivation_omega.omega'] == pytest.approx(5.0, rel=1e-12)


@pytest.mark.integration
def test_a_set_by_hand_or_calibrated_output_keeps_its_value(tmp_path, library):
    model_dir = _generate_with(tmp_path, library, leaves={
        'p1/g/omega': {'value': 9.0, 'units': 'per_s', 'data_reference': 'test',
                       'origin': 'set_by_hand', 'reason': 'for the test'},
        'p2/g/omega': {'value': 8.0, 'units': 'per_s', 'data_reference': 'test',
                       'origin': 'calibrated'}})
    with open(os.path.join(model_dir, PREFIX + '.cellml')) as f:
        text = f.read()
    assert 'p1__derivation_omega' not in text and 'p2__derivation_omega' not in text
    doc = _parameters(model_dir)
    assert doc['p1']['g']['omega']['value'] == pytest.approx(9.0)
    assert doc['p2']['g']['omega']['value'] == pytest.approx(8.0)


@pytest.mark.integration
def test_an_input_item_needs_the_obs_data(tmp_path, library):
    with pytest.raises(CAInputError, match='src_a/derivation_mean/CO'):
        _generate_with(tmp_path, library, obs=False)


@pytest.mark.parametrize('ref, expected', [
    ('amp', 'src_a/amp'),
    ('global/T', 'global/T'),
    ('T', 'global/T'),  # a global constant of the module
])
def test_a_component_parameterisation_names_its_own_variables(ref, expected):
    source = DerivationsSource('x_derivations.json', ('src_a',), module_globals=frozenset({'T'}))
    assert source.host_ref(ref, 'here') == expected


def test_a_component_parameterisation_cannot_name_another_instance():
    source = DerivationsSource('x_derivations.json', ('src_a',))
    with pytest.raises(CAInputError, match="names its own variables"):
        source.host_ref('src_b/amp', 'here')


@pytest.mark.parametrize('ref, expected', [
    ('g/amp', 'p1/g/amp'),
    ('some_global', 'global/some_global'),
    ('global/some_global', 'global/some_global'),
])
def test_a_supermodule_parameterisation_names_its_submodules(ref, expected):
    source = DerivationsSource('x_derivations.json', ('p1',), supermodule=True)
    assert source.host_ref(ref, 'here') == expected


@pytest.mark.unit
def test_derived_outputs_names_each_instances_derivation_unless_its_value_is_kept(tmp_path,
                                                                                 library):
    from libcuflynx.derivations.embed import derived_outputs
    from libcuflynx.utilities.parameter_names import model_name
    path = str(tmp_path / f'{PREFIX}_parameters.json')
    doc = parameters_file.new_document()
    parameters_file.set_leaf(doc, ['p1', 'g', 'omega'], {
        'value': 9.0, 'units': 'per_s', 'origin': 'set_by_hand', 'reason': 'for the test'})
    parameters_file.write_parameters_file(path, doc)
    pair = os.path.join(library, 'parameterisations', 'pair', 'pair_derivations.json')
    src = os.path.join(library, 'parameterisations', 'src', 'src_derivations.json')
    sources = [DerivationsSource(pair, ('p1',), supermodule=True),
               DerivationsSource(pair, ('p2',), supermodule=True),
               DerivationsSource(src, ('src_a',))]
    assert derived_outputs(path, sources) == {
        model_name('p2/g/omega'): 'p2/omega', model_name('src_a/mean'): 'src_a/mean',
        model_name('src_a/omega'): 'src_a/omega'}
    assert derived_outputs(path) == {}
