'''``cuflynx-upgrade heart`` (libcuflynx.heart_upgrade).

The unit tests run on a small library written here: a flat heart ``heart flat_a`` (older name
``heart_old flat_a``) whose split is the supermodule ``heart split_a`` of two chambers ``a`` and
``b`` and a valve ``v``, its ``renames.json`` ``heart_parameters``, and the modules around it. The
last test uses the real module library: the fixture model ``tests/test_inputs/flat_heart`` is
generated as it is and after the upgrade, and the two must give the same pressures and volumes.
'''
import json
import os
import shutil

import numpy as np
import pytest

from libcuflynx import upgrade
from libcuflynx.errors import CAInputError
from libcuflynx.heart_upgrade import KEY, upgrade_heart

FIXTURES = os.path.join(os.path.dirname(__file__), 'test_inputs', 'flat_heart')


def _vessel(variables):
    return {'port_type': 'vessel_port', 'variables': variables}


def _config(module_type, version, entrance=(), exit_=(), variables=(), **extra):
    return [dict({'module_type': module_type, 'module_subtype': version,
                  'component_file': 'm.cellml', 'component_type': f'{module_type}_{version}',
                  'entrance_ports': list(entrance), 'exit_ports': list(exit_),
                  'variables_and_units': [[v, 'u', 'access', 'global_constant'] for v in variables]},
                 **extra)]


SPEC = {
    'version': 1,
    'heart_versions': [
        {'from': ['heart', 'flat_a'], 'to': ['heart', 'split_a'],
         'add_instances': [{'name': 'shunt', 'module_type': 'res', 'module_subtype': 'pp',
                            'from_submodule': 'a', 'to_submodule': 'b'}]},
        {'from': ['heart', 'flat_lvprop'], 'to': ['heart', 'split_a']},
        {'from': ['heart', 'flat_linked'], 'to': ['heart', 'split_a'],
         'parameterisation': 'linked'}],
    'parameters': [
        {'old': 'E_a', 'new': [{'submodule': 'a', 'param': 'E', 'factor': 1.0}]},
        {'old': 'T_x', 'new': [{'submodule': 'a', 'param': 'T', 'factor': 1.0},
                               {'submodule': 'b', 'param': 'T', 'factor': 1.0}]},
        {'old': 'K_v', 'new': [{'submodule': 'v', 'param': 'K', 'factor': 2.0}]},
        {'old': 'R_S', 'new': [{'instance': 'shunt', 'param': 'R', 'factor': 1.0}]}],
    'derived': [{'old': 'E_a', 'new': [{'submodule': 'b', 'param': 'E', 'factor': 0.5}],
                 'heart_versions': [['heart', 'flat_lvprop'], ['heart', 'flat_linked']],
                 'formula': 'E_b = 0.5 * E_a'}],
    'outputs': [{'old': 'u_a', 'new': {'submodule': 'a', 'variable': 'u'}},
                {'old': 'u_b', 'new': {'submodule': 'b', 'variable': 'u'}},
                {'old': 'v_v', 'new': {'submodule': 'v', 'variable': 'v'}},
                {'old': 'q_all', 'new': None, 'reason': 'sum of the chambers'}],
}
FLAT_PORTS = dict(entrance=[_vessel(['v_in_a', 'u_a']), _vessel(['v_in_b', 'u_b']),
                            {'port_type': 'delta_port_b', 'variables': ['D_b']},
                            {'port_type': 'ext_port', 'variables': ['u_ext']}],
                  exit_=[_vessel(['v_v', 'u_out']),
                         {'port_type': 'volume_port', 'variables': ['q_all']}],
                  variables=['E_a', 'T_x', 'K_v', 'R_S', 'rho'])
CHAMBER = _config('chamber', 'c1', [_vessel(['v_in', 'u']), {'port_type': 'delta_port',
                                                             'variables': ['D']},
                                    {'port_type': 'ext_port', 'variables': ['u_ext']}],
                  [_vessel(['v_out', 'u']), {'port_type': 'volume_port', 'variables': ['q']}],
                  ['E', 'T'])
CONFIGS = {
    'heart_flat_a': _config('heart', 'flat_a', **FLAT_PORTS),
    'heart_flat_lvprop': _config('heart', 'flat_lvprop', **FLAT_PORTS),
    'heart_flat_linked': _config('heart', 'flat_linked', **FLAT_PORTS),
    'heart_flat_b': _config('heart', 'flat_b', **FLAT_PORTS),
    'chamber_c1': CHAMBER,
    'valve_v1': _config('valve', 'v1', [_vessel(['v', 'u_in'])], [_vessel(['v', 'u_out'])], ['K']),
    'src_s': _config('src', 's', exit_=[_vessel(['v', 'u'])], variables=['rho']),
    'sink_s': _config('sink', 's', entrance=[_vessel(['v', 'u'])]),
    # ctl s couples to the flat heart only; the library's name for it, ctl s2, to a chamber too
    'ctl_s': _config('ctl', 's', exit_=[{'port_type': 'delta_port_b', 'variables': ['D']}]),
    'ctl_s2': _config('ctl', 's2', exit_=[{'port_type': 'delta_port_b', 'variables': ['D']},
                                          {'port_type': 'delta_port', 'variables': ['D']}]),
    'vsum_s': _config('vsum', 's', entrance=[{'port_type': 'volume_port', 'variables': ['q'],
                                              'multi_port': 'True'}]),
    'res_pp': _config('res', 'pp', [_vessel(['v', 'u_in'])], [_vessel(['v', 'u_out'])], ['R']),
}
SPLIT = [{'module_type': 'heart', 'module_subtype': 'split_a', 'module_format': 'supermodule',
          'default_parameterisation': 'default',
          'submodule_versions': [{'module_type': 'chamber', 'module_subtype': 'c1'},
                                 {'module_type': 'valve', 'module_subtype': 'v1'}]}]
SPLIT_ARRAY = [
    {'name': 'a', 'module_type': 'chamber', 'module_subtype': 'c1', 'inp_instances': [],
     'out_instances': ['v']},
    {'name': 'v', 'module_type': 'valve', 'module_subtype': 'v1', 'inp_instances': ['a'],
     'out_instances': ['b']},
    {'name': 'b', 'module_type': 'chamber', 'module_subtype': 'c1', 'inp_instances': ['v'],
     'out_instances': []}]
SPLIT_DEFAULT = {'schema_version': 1,
                 'a': {'E': {'value': 1, 'units': 'u', 'data_reference': 'template'}},
                 'b': {'E': {'value': 2, 'units': 'u', 'data_reference': 'template'}},
                 'v': {'K': {'value': 3, 'units': 'u', 'data_reference': 'template'}}}

# the parameterisation whose derivations set b/E from a/E in the model
SPLIT_LINKED = {'schema_version': 1,
                'a': {'E': {'value': 1, 'units': 'u', 'data_reference': 'linked'}},
                'b': {'E': {'value': 0.5, 'units': 'u', 'data_reference': 'derived from a/E',
                            'origin': 'derived', 'derivation': 'b_E'}},
                'v': {'K': {'value': 3, 'units': 'u', 'data_reference': 'linked'}},
                'derivation_b_E': {'ratio': {'value': 0.5, 'units': 'dimensionless',
                                             'data_reference': 'linked'}}}

RATIO_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="ratio">
  <component name="derivation">
    <variable name="E_in" units="dimensionless" initial_value="1"/>
    <variable name="ratio" units="dimensionless" initial_value="1"/>
    <variable name="E" units="dimensionless"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>E</ci><apply><times/><ci>ratio</ci><ci>E_in</ci></apply></apply>
    </math>
  </component>
</model>
"""


def _leaf(value):
    return {'value': value, 'units': 'u', 'data_reference': 'flat'}


@pytest.fixture
def library(tmp_path):
    lib = tmp_path / 'modules'
    lib.mkdir()
    (lib / 'renames.json').write_text(json.dumps({
        'schema_version': 1, KEY: SPEC,
        'renames': [{'from': ['heart_old', 'flat_a'], 'to': ['heart', 'flat_a']},
                    {'from': ['ctl', 's'], 'to': ['ctl', 's2']}]}))
    for name, config in CONFIGS.items():
        (lib / f'{name}_modules_config.json').write_text(json.dumps(config))
    split = lib / 'split'
    (split / 'parameterisations' / 'default').mkdir(parents=True)
    (split / 'heart_split_a_modules_config.json').write_text(json.dumps(SPLIT))
    (split / 'heart_split_a_module_array.json').write_text(json.dumps(SPLIT_ARRAY))
    (split / 'parameterisations' / 'default' / 'default_parameters.json').write_text(
        json.dumps(SPLIT_DEFAULT))
    (split / 'parameterisations' / 'linked').mkdir()
    (split / 'parameterisations' / 'linked' / 'linked_parameters.json').write_text(
        json.dumps(SPLIT_LINKED))
    (split / 'parameterisations' / 'linked' / 'linked_derivations.json').write_text(json.dumps(
        {'derivations': [{'name': 'b_E', 'inputs': {'E_in': {'parameter': 'a/E'}},
                          'fixed_constants': ['ratio'], 'outputs': {'E': 'b/E'},
                          'cellml': 'ratio.cellml'}]}))
    (split / 'parameterisations' / 'linked' / 'ratio.cellml').write_text(RATIO_CELLML)
    return str(lib)


def _model(tmp_path, heart=('heart', 'flat_a'), csv=False):
    '''A model: src1, src2 -> heart (a), ctl -> heart, heart -> sink and vsum.'''
    d = tmp_path / 'model'
    d.mkdir()
    records = [
        {'name': 'src1', 'module_type': 'src', 'module_subtype': 's', 'inp_instances': [],
         'out_instances': ['heart']},
        {'name': 'src2', 'module_type': 'src', 'module_subtype': 's', 'inp_instances': [],
         'out_instances': ['heart']},
        {'name': 'ctl', 'module_type': 'ctl', 'module_subtype': 's', 'inp_instances': [],
         'out_instances': ['heart']},
        {'name': 'heart', 'module_type': heart[0], 'module_subtype': heart[1],
         'inp_instances': ['src1', 'src2', 'ctl'], 'out_instances': ['sink', 'vsum']},
        {'name': 'sink', 'module_type': 'sink', 'module_subtype': 's', 'inp_instances': ['heart'],
         'out_instances': []},
        {'name': 'vsum', 'module_type': 'vsum', 'module_subtype': 's', 'inp_instances': ['heart'],
         'out_instances': []}]
    if csv:
        lines = ['name,module_type,module_subtype,inp_instances,out_instances']
        lines += [','.join([r['name'], r['module_type'], r['module_subtype'],
                            ' '.join(r['inp_instances']), ' '.join(r['out_instances'])])
                  for r in records]
        (d / 'm_module_array.csv').write_text('\n'.join(lines) + '\n')
    else:
        (d / 'm_module_array.json').write_text(json.dumps(records))
    (d / 'm_parameters.json').write_text(json.dumps({
        'schema_version': 1,
        'global': {'E_a': _leaf(10), 'T_x': _leaf(0.3), 'K_v': _leaf(4), 'R_S': _leaf(7),
                   'rho': _leaf(1050)},
        'heart': {'u_ext': _leaf(0)}}))
    (d / 'm_obs_data.json').write_text(json.dumps({
        'protocol_info': {'pre_times': [1], 'sim_times': [[1]],
                          'params_to_change': {'global/T_x': [[0.4]]}},
        'data_items': [{'data_item_name': 'p', 'operation': 'mean', 'operands': ['heart/u_a'],
                        'data_type': 'constant', 'value': 1, 'std': 1}]}))
    (d / 'm_params_for_id.json').write_text(json.dumps({'version': 1, 'params': [
        {'targets': ['global/E_a'], 'min': 1, 'max': 20},
        {'targets': ['K_v'], 'min': 1, 'max': 5},
        {'targets': ['src1/R'], 'min': 1, 'max': 5}]}))
    return d


def _load(path):
    with open(path) as f:
        return json.load(f)


def _heart(d):
    return next(r for r in _load(d / 'm_module_array.json') if r['name'] == 'heart')


@pytest.mark.unit
def test_hosts_go_to_the_submodules_behind_their_ports(library, tmp_path):
    d = _model(tmp_path)
    upgrade_heart(str(d / 'm_module_array.json'), [library])
    records = _load(d / 'm_module_array.json')
    heart = _heart(d)
    assert (heart['module_type'], heart['module_subtype']) == ('heart', 'split_a')
    assert 'inp_instances' not in heart and 'out_instances' not in heart
    # u_a names a, u_b names b, delta_port_b ends in b's name, v_v names the valve, and the
    # volume port goes to every chamber; the added shunt runs from a to b
    assert heart['per_submodule_inputs'] == {'a': ['src1'], 'b': ['src2', 'ctl', 'shunt']}
    assert heart['per_submodule_outputs'] == {'a': ['vsum', 'shunt'], 'v': ['sink'],
                                              'b': ['vsum']}
    # ctl takes the library's name, whose ports chamber b takes
    assert next(r for r in records if r['name'] == 'ctl')['module_subtype'] == 's2'
    shunt = records[[r['name'] for r in records].index('heart') + 1]
    assert shunt == {'name': 'shunt', 'module_type': 'res', 'module_subtype': 'pp',
                     'inp_instances': ['heart'], 'out_instances': ['heart']}


@pytest.mark.unit
def test_a_neighbour_that_does_not_couple_to_its_submodule_is_refused(library, tmp_path):
    path = os.path.join(library, 'renames.json')
    doc = _load(path)
    doc['renames'].pop()
    with open(path, 'w') as f:
        json.dump(doc, f)
    d = _model(tmp_path)
    with pytest.raises(CAInputError, match=r'"ctl" \(ctl s\) has no port that "b"'):
        upgrade_heart(str(d / 'm_module_array.json'), [library])


@pytest.mark.unit
def test_values_move_into_the_submodules(library, tmp_path):
    d = _model(tmp_path)
    upgrade_heart(str(d / 'm_module_array.json'), [library])
    doc = _load(d / 'm_parameters.json')
    heart = doc['heart']
    assert heart['a']['E']['value'] == 10 and heart['a']['E']['data_reference'] == 'flat'
    assert heart['a']['T']['value'] == heart['b']['T']['value'] == 0.3
    assert heart['b']['E'] == {'value': 2, 'units': 'u', 'data_reference': 'template'}
    assert heart['v']['K']['value'] == 8.0                          # factor 2
    assert doc['shunt']['R']['value'] == 7
    # moved values leave global unless another module reads them (src reads rho)
    assert set(doc['global']) == {'rho'}


@pytest.mark.unit
def test_derived_values_are_set_for_their_flat_version(library, tmp_path):
    d = _model(tmp_path, heart=('heart', 'flat_lvprop'))
    # its E_a also sets b/E, at a different factor: a calibration of it is refused
    with pytest.raises(CAInputError, match='different factors.*"scale" modifier'):
        upgrade_heart(str(d / 'm_module_array.json'), [library])
    assert _load(d / 'm_module_array.json')[3]['module_subtype'] == 'flat_lvprop'   # untouched
    # what the refusal advises: a scale modifier, which takes both at their own factors
    pfi = _load(d / 'm_params_for_id.json')
    pfi['params'][0] = {'name': 'E_scale', 'modifies': ['global/E_a'], 'modifier': 'scale',
                        'min': 0.5, 'max': 2}
    (d / 'm_params_for_id.json').write_text(json.dumps(pfi))
    upgrade_heart(str(d / 'm_module_array.json'), [library])
    heart = _load(d / 'm_parameters.json')['heart']
    assert heart['a']['E']['value'] == 10 and heart['b']['E']['value'] == 5.0
    scale = _load(d / 'm_params_for_id.json')['params'][0]
    assert scale['modifies'] == ['heart/a/E', 'heart/b/E'] and (scale['min'], scale['max']) == (0.5, 2)


@pytest.mark.unit
def test_a_flat_version_with_a_parameterisation_takes_its_derivations(library, tmp_path):
    # flat_linked's entry names the parameterisation "linked", whose derivation sets b/E from
    # a/E in the model: the upgrade names it and moves E_a to a/E only, so E_a's calibration
    # is kept, not refused for taking two factors
    d = _model(tmp_path, heart=('heart', 'flat_linked'))
    upgrade_heart(str(d / 'm_module_array.json'), [library])
    assert _heart(d)['parameterisation'] == 'linked'
    heart = _load(d / 'm_parameters.json')['heart']
    assert heart['a']['E']['value'] == 10
    assert heart['b']['E'] == SPLIT_LINKED['b']['E']           # the derivation's, not 0.5 * 10
    assert heart['v']['K']['value'] == 8.0
    assert 'derivation_b_E' not in heart
    assert _load(d / 'm_params_for_id.json')['params'][0]['targets'] == ['heart/a/E']


@pytest.mark.unit
def test_obs_data_and_params_for_id_names_move(library, tmp_path):
    d = _model(tmp_path)
    upgrade_heart(str(d / 'm_module_array.json'), [library])
    obs = _load(d / 'm_obs_data.json')
    assert obs['data_items'][0]['operands'] == ['heart/a/u']
    assert obs['protocol_info']['params_to_change'] == {'heart/a/T': [[0.4]],
                                                         'heart/b/T': [[0.4]]}
    params = _load(d / 'm_params_for_id.json')['params']
    assert params[0]['targets'] == ['heart/a/E'] and (params[0]['min'], params[0]['max']) == (1, 20)
    assert params[1]['targets'] == ['heart/v/K'] and (params[1]['min'], params[1]['max']) == (2, 10)
    assert params[2]['targets'] == ['src1/R']


@pytest.mark.unit
def test_an_output_with_no_counterpart_is_refused(library, tmp_path):
    d = _model(tmp_path)
    obs = _load(d / 'm_obs_data.json')
    obs['data_items'][0]['operands'] = ['heart/q_all']
    (d / 'm_obs_data.json').write_text(json.dumps(obs))
    with pytest.raises(CAInputError, match='heart/q_all has no counterpart.*sum of the chambers'):
        upgrade_heart(str(d / 'm_module_array.json'), [library])
    assert _heart(d)['module_subtype'] == 'flat_a'        # nothing written


@pytest.mark.unit
def test_an_older_type_name_and_a_csv_array(library, tmp_path):
    d = _model(tmp_path, heart=('heart_old', 'flat_a'), csv=True)
    upgrade_heart(str(d / 'm_module_array.csv'), [library])
    assert not (d / 'm_module_array.csv').exists()
    assert _heart(d)['module_subtype'] == 'split_a'


@pytest.mark.unit
def test_a_flat_heart_with_no_split_is_refused(library, tmp_path):
    d = _model(tmp_path, heart=('heart', 'flat_b'))
    with pytest.raises(CAInputError, match='flat_b, a flat heart with no supermodule version'):
        upgrade_heart(str(d / 'm_module_array.json'), [library])


@pytest.mark.unit
def test_a_model_without_a_flat_heart_is_left_alone(library, tmp_path):
    d = _model(tmp_path)
    upgrade_heart(str(d / 'm_module_array.json'), [library])
    before = (d / 'm_parameters.json').read_text()
    assert upgrade_heart(str(d / 'm_module_array.json'), [library]) == []
    assert (d / 'm_parameters.json').read_text() == before


@pytest.mark.unit
def test_dry_run_writes_nothing(library, tmp_path):
    d = _model(tmp_path)
    before = {p.name: p.read_text() for p in d.iterdir()}
    assert upgrade_heart(str(d / 'm_module_array.json'), [library], dry_run=True)
    assert {p.name: p.read_text() for p in d.iterdir()} == before


@pytest.mark.unit
def test_an_unknown_version_of_heart_parameters_is_refused(library, tmp_path):
    path = os.path.join(library, 'renames.json')
    doc = _load(path)
    doc[KEY]['version'] = 2
    with open(path, 'w') as f:
        json.dump(doc, f)
    with pytest.raises(CAInputError, match='version 2; this libcuflynx reads version 1'):
        upgrade_heart(str(_model(tmp_path) / 'm_module_array.json'), [library])


@pytest.mark.unit
def test_command_line(library, tmp_path, capsys):
    d = _model(tmp_path)
    assert upgrade.main(['heart', str(d / 'm_module_array.json'),
                         '--module-library-dir', library]) == 0
    out = capsys.readouterr().out
    assert 'heart: heart flat_a -> heart split_a, with shunt' in out
    assert '1 of 1 file(s) changed.' in out


# ------------------------------------------------------------------------- the real library

def _simulate(resources, library_dir, out_dir, names):
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from libcuflynx.solver_wrappers import get_simulation_helper
    config = {'file_prefix': 'flat_heart', 'input_param_file': 'flat_heart_parameters.json',
              'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': str(resources),
              'generated_models_dir': str(out_dir), 'DEBUG': False,
              'module_library_dirs': [library_dir], 'use_builtin_modules': False}
    assert generate_with_new_architecture(False, config)
    helper = get_simulation_helper(
        model_path=os.path.join(str(out_dir), 'flat_heart', 'flat_heart.cellml'),
        solver='CVODE_myokit', model_type='cellml', dt=0.001, sim_time=1.0,
        solver_info={'rtol': 1e-10, 'atol': 1e-14, 'MaximumStep': 1e-4}, pre_time=4.0)
    helper.run()
    return np.asarray(helper.get_results(names, flatten=True), dtype=float)


# vp_LVprop has no control inputs and computes ra, rv and la's elastances from lv's
NOT_IN_LVPROP = {'global': ['T_min', 'E_ra_A', 'E_ra_B', 'E_rv_A', 'E_rv_B', 'E_la_A', 'E_la_B',
                            'v_ref_trv', 'v_ref_puv', 'v_ref_miv', 'v_ref_aov'],
                 'heart': ['Delta_T', 'Delta_E_rv', 'Delta_E_lv', 'u_intraThor']}


def _as_lvprop(model):
    """The fixture model with a vp_LVprop heart."""
    records = _load(model / 'flat_heart_module_array.json')
    next(r for r in records if r['name'] == 'heart')['module_subtype'] = 'vp_LVprop'
    (model / 'flat_heart_module_array.json').write_text(json.dumps(records))
    doc = _load(model / 'flat_heart_parameters.json')
    for entry, names in NOT_IN_LVPROP.items():
        for name in names:
            doc[entry].pop(name)
    (model / 'flat_heart_parameters.json').write_text(json.dumps(doc))


@pytest.mark.integration
@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('version', ['vp_wCont_nonstiff', 'vp_LVprop'])
def test_upgraded_model_is_the_same_model(tmp_path, version):
    from _module_library import modules_dir_or_skip
    library_dir = str(modules_dir_or_skip())
    renames = os.path.join(library_dir, 'renames.json')
    if not os.path.exists(renames) or KEY not in _load(renames):
        pytest.skip(f'the module library has no "{KEY}" in renames.json yet')
    entry = next(v for v in _load(renames)[KEY]['heart_versions']
                 if v['from'] == ['heart', version])
    if version == 'vp_LVprop' and 'parameterisation' not in entry:
        pytest.skip('the module library\'s vp_LVprop entry names no parameterisation yet')
    model = tmp_path / 'flat_heart'
    shutil.copytree(FIXTURES, model)
    if version == 'vp_LVprop':
        _as_lvprop(model)
    flat = ['heart/u_lv', 'heart/q_lv', 'heart/u_la', 'heart/q_ra', 'heart/v_aov']
    split = ['heart/lv/u', 'heart/lv/q', 'heart/la/u', 'heart/ra/q', 'heart/aov/v']
    original = _simulate(model, library_dir, tmp_path / 'original', flat)
    upgrade_heart(str(model / 'flat_heart_module_array.json'), [library_dir])
    if 'parameterisation' in entry:
        # lv's elastances are calibrated alone: the parameterisation's derivations move the others
        heart = next(r for r in _load(model / 'flat_heart_module_array.json')
                     if r['name'] == 'heart')
        assert heart['parameterisation'] == entry['parameterisation']
        targets = [p['targets'] for p in _load(model / 'flat_heart_params_for_id.json')['params']]
        assert ['heart/lv/E_A'] in targets and ['heart/lv/E_B'] in targets
    assert _load(model / 'flat_heart_obs_data.json')['data_items'][0]['operands'] == ['heart/lv/q']
    upgraded = _simulate(model, library_dir, tmp_path / 'upgraded', split)
    for name, a, b in zip(split, original, upgraded):
        assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 1e-4, name
