'''CellML derivations embedded in a generated model (libcuflynx.derivations.embed).'''

import json
import os
import shutil

import pytest

from libcuflynx.errors import CAInputError

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
INPUTS = os.path.join(HERE, 'test_inputs', 'embedded_derivations')
PREFIX = '3compartment'
MMHG = 133.32  # as the module library defines mmHg

# systemic_T/R_T from the mean arterial and central venous pressures and the bed's flow, which
# a second derivation calculates from the cardiac output (a chain); the global T from the heart
# rate. CO is 6 L/min, of which the fixed share 0.8 goes through the bed.
DERIVATIONS = {'derivations': [
    {'name': 'R_T',
     'inputs': {'MAP': {'input_item': 'MAP'}, 'CVP': {'input_item': 'CVP'},
                'Q': {'parameter': 'systemic_T/Q_T0'}},
     'outputs': {'R': 'systemic_T/R_T'},
     'cellml': 'derivations/terminal_resistance.cellml'},
    {'name': 'Q_T0',
     'inputs': {'CO': {'input_item': 'CO'}},
     'fixed_constants': [{'name': 'frac', 'data_reference': 'assumed', 'origin': 'set_by_hand',
                          'reason': 'share of the cardiac output'}],
     'outputs': {'Q': 'systemic_T/Q_T0'},
     'cellml': 'derivations/flow_share.cellml'},
    {'name': 'T',
     'inputs': {'HR': {'input_item': 'HR'}},
     'outputs': {'T': 'global/T'},
     'cellml': 'derivations/heart_period.cellml'},
]}
INPUT_ITEMS = [
    {'data_item_name': 'MAP', 'value': 93.0, 'std': 5.0, 'unit': 'mmHg', 'data_reference': 'A'},
    {'data_item_name': 'CVP', 'value': 5.0, 'std': 1.0, 'unit': 'mmHg', 'data_reference': 'A'},
    {'data_item_name': 'CO', 'value': 1e-4, 'std': 1e-5, 'unit': 'm3_per_s',
     'data_reference': 'A'},
    {'data_item_name': 'HR', 'value': 75.0, 'std': 5.0, 'unit': 'per_minute',
     'data_reference': 'A'},
]
R_T = (93.0 - 5.0) * MMHG / (0.8 * 1e-4)
T = 60.0 / 75.0


def _resources(tmp_path, derivations=DERIVATIONS, obs=True):
    resources = tmp_path / 'resources'
    (resources / 'derivations').mkdir(parents=True)
    for suffix in ('_module_array.csv', '_parameters.json', '_obs_data.json'):
        shutil.copy(os.path.join(REPO, 'tests', 'test_inputs', 'resources', PREFIX + suffix), resources)
    for name in os.listdir(INPUTS):
        shutil.copy(os.path.join(INPUTS, name), resources / 'derivations')
    (resources / f'{PREFIX}_derivations.json').write_text(json.dumps(derivations))
    obs_path = resources / f'{PREFIX}_obs_data.json'
    doc = json.loads(obs_path.read_text())
    doc['input_items'] = INPUT_ITEMS
    obs_path.write_text(json.dumps(doc))
    return resources, (str(obs_path) if obs else None)


def _config(resources, obs_path, out_dir, input_param_file=None):
    config = {'file_prefix': PREFIX, 'model_type': 'cellml', 'solver': 'CVODE_myokit',
              'input_param_file': input_param_file or f'{PREFIX}_parameters.json',
              'resources_dir': str(resources), 'generated_models_dir': str(out_dir),
              'DEBUG': False}
    if obs_path:
        config['param_id_obs_path'] = obs_path
    return config


def _generate(config):
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    assert generate_with_new_architecture(False, config)
    return os.path.join(config['generated_models_dir'], PREFIX)


def _values(model_dir, names):
    '''The values Myokit gives the model variables ``names`` (component.variable). Myokit names
    connected variables by their source: a module's derived parameter by the derivation's
    output, a parameter by ``parameters.<name>``.'''
    import myokit.formats.cellml as mc
    model = mc.CellMLImporter().model(os.path.join(model_dir, PREFIX + '_flat.cellml'))
    return {name: model.get(name).eval() for name in names}


def _parameters(model_dir):
    with open(os.path.join(model_dir, f'{PREFIX}_parameters.json')) as f:
        return json.load(f)


@pytest.mark.integration
def test_embedded_derivations_set_their_parameters_in_the_model(tmp_path):
    resources, obs_path = _resources(tmp_path)
    model_dir = _generate(_config(resources, obs_path, tmp_path / 'generated'))

    with open(os.path.join(model_dir, PREFIX + '.cellml')) as f:
        text = f.read()
    for name in ('R_T', 'Q_T0', 'T'):
        assert f'<component name="derivation_{name}">' in text
    assert ('<map_components component_1="derivation_R_T" component_2="systemic_T_module"/>\n'
            '   <map_variables variable_1="R" variable_2="R_T"/>') in text
    assert ('<map_components component_1="derivation_T" component_2="heart_module"/>\n'
            '   <map_variables variable_1="T" variable_2="T"/>') in text
    values = _values(model_dir, ['derivation_R_T.R', 'derivation_T.T', 'derivation_Q_T0.Q'])
    assert values['derivation_R_T.R'] == pytest.approx(R_T, rel=1e-12)
    assert values['derivation_T.T'] == pytest.approx(T, rel=1e-12)
    assert values['derivation_Q_T0.Q'] == pytest.approx(0.8e-4, rel=1e-12)

    # the outputs are no longer parameters; the derivations' own parameters are, with their
    # provenance, the obs_data values converted to the CellML variables' units
    doc = _parameters(model_dir)
    assert 'R_T' not in doc['systemic_T'] and 'T' not in doc['global']
    assert 'Q_T0' not in doc['systemic_T']
    assert doc['derivation_R_T']['MAP']['value'] == pytest.approx(93.0 * MMHG)
    assert doc['derivation_R_T']['MAP']['units'] == 'Pa'
    assert doc['derivation_R_T']['MAP']['origin'] == 'measured'
    assert doc['derivation_R_T']['CVP']['value'] == pytest.approx(5.0 * MMHG)
    assert doc['derivation_Q_T0']['frac']['value'] == pytest.approx(0.8)
    assert doc['derivation_Q_T0']['frac']['origin'] == 'set_by_hand'
    assert doc['derivation_Q_T0']['frac']['data_reference'] == 'assumed'
    assert doc['derivation_T']['HR']['value'] == pytest.approx(75.0 / 60)  # in per_second

    # the generated folder regenerates the same model from its own files, with no obs_data
    with open(os.path.join(model_dir, f'{PREFIX}_derivations.json')) as f:
        generated = json.load(f)
    assert [d['cellml'] for d in generated['derivations']] == [
        'derivations/Q_T0/flow_share.cellml', 'derivations/R_T/terminal_resistance.cellml',
        'derivations/T/heart_period.cellml']
    again = tmp_path / 'again'
    shutil.copytree(model_dir, again / 'resources')
    shutil.copy(os.path.join(resources, f'{PREFIX}_module_array.csv'), again / 'resources')
    regenerated = _generate(_config(again / 'resources', None, again / 'generated'))
    assert _parameters(regenerated) == doc
    assert _values(regenerated, ['derivation_R_T.R'])['derivation_R_T.R'] == \
        pytest.approx(R_T, rel=1e-12)


@pytest.mark.integration
def test_an_edited_derivation_parameter_changes_the_derived_one(tmp_path):
    resources, obs_path = _resources(tmp_path)
    path = resources / f'{PREFIX}_parameters.json'
    doc = json.loads(path.read_text())
    doc['derivation_Q_T0'] = {'frac': {'value': 0.5, 'units': 'dimensionless',
                                       'data_reference': 'edited'}}
    path.write_text(json.dumps(doc))
    model_dir = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    assert _values(model_dir, ['derivation_R_T.R'])['derivation_R_T.R'] == \
        pytest.approx((93.0 - 5.0) * MMHG / (0.5 * 1e-4), rel=1e-12)
    assert _parameters(model_dir)['derivation_Q_T0']['frac']['data_reference'] == 'edited'


@pytest.mark.integration
@pytest.mark.parametrize('origin', ['calibrated', 'set_by_hand'])
def test_a_calibrated_or_set_by_hand_output_stays_a_parameter(tmp_path, origin):
    resources, obs_path = _resources(tmp_path)
    path = resources / f'{PREFIX}_parameters.json'
    doc = json.loads(path.read_text())
    doc['systemic_T']['R_T'].update(value=2e8, origin=origin, reason='for the test')
    path.write_text(json.dumps(doc))
    model_dir = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    assert _values(model_dir, ['parameters.R_T_systemic_T'])['parameters.R_T_systemic_T'] == 2e8
    assert 'derivation_R_T' not in open(os.path.join(model_dir, PREFIX + '.cellml')).read()
    generated = _parameters(model_dir)
    assert generated['systemic_T']['R_T']['origin'] == origin
    assert 'derivation_R_T' not in generated
    with open(os.path.join(model_dir, f'{PREFIX}_derivations.json')) as f:
        assert [d['name'] for d in json.load(f)['derivations']] == ['Q_T0', 'T']


@pytest.mark.unit
def test_an_obs_input_needs_the_obs_data_or_a_parameter(tmp_path):
    from libcuflynx.derivations.embed import plan_embedding
    resources, _ = _resources(tmp_path)
    with pytest.raises(CAInputError, match='derivation_Q_T0/CO'):
        plan_embedding(str(resources / f'{PREFIX}_parameters.json'), None)


@pytest.mark.unit
def test_units_a_derivation_defines_unlike_the_model_are_refused(tmp_path):
    from libcuflynx.derivations.embed import plan_embedding, units_blocks
    resources, obs_path = _resources(tmp_path)
    plan = plan_embedding(str(resources / f'{PREFIX}_parameters.json'), obs_path)
    existing = [('mmHg', '<units name="mmHg"><unit units="pascal" multiplier="100"/></units>')]
    with pytest.raises(CAInputError, match="units 'mmHg'"):
        units_blocks(plan, existing)
    same = [('m3_per_s', '<units name="m3_per_s"><unit units="metre" exponent="3"/>'
                         '<unit units="second" exponent="-1"/></units>')]
    names = [name for name, _ in units_blocks(plan, same)]
    assert 'm3_per_s' not in names and {'mmHg', 'per_minute', 'per_second', 'J_s_per_m6'} <= set(names)


PERIOD_SHARE = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="period_share">
  <component name="derivation">
    <variable name="T" units="second" initial_value="0"/>
    <variable name="frac" units="dimensionless" initial_value="0.25"/>
    <variable name="T_part" units="second"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>T_part</ci><apply><times/><ci>frac</ci><ci>T</ci></apply></apply>
    </math>
  </component>
</model>
"""


@pytest.mark.integration
@pytest.mark.parametrize('written', ['global/T', 'T'])
def test_a_derivation_reads_a_modules_global_written_either_way(tmp_path, written):
    """A model's own derivation input naming a global constant a module uses, written
    ``global/X`` or ``X``, reads its value from the parameters file (#949)."""
    derivations = {'derivations': [
        {'name': 'T_ac', 'inputs': {'T': {'parameter': written}},
         'fixed_constants': ['frac'], 'outputs': {'T_part': 'global/T_ac'},
         'cellml': 'derivations/period_share.cellml'}]}
    resources, obs_path = _resources(tmp_path, derivations)
    (resources / 'derivations' / 'period_share.cellml').write_text(PERIOD_SHARE)
    path = resources / f'{PREFIX}_parameters.json'
    doc = json.loads(path.read_text())
    doc['global']['T']['value'] = 0.8
    path.write_text(json.dumps(doc))
    model_dir = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    assert _values(model_dir, ['derivation_T_ac.T_part'])['derivation_T_ac.T_part'] == \
        pytest.approx(0.25 * 0.8, rel=1e-12)


def _period_share(tmp_path, written, rows):
    """Generate the model whose derivation T_ac reads ``written`` as T, with ``rows``
    ({path: row}) added to the parameters file; the value Myokit gives T_ac."""
    derivations = {'derivations': [
        {'name': 'T_ac', 'inputs': {'T': {'parameter': written}},
         'fixed_constants': ['frac'], 'outputs': {'T_part': 'global/T_ac'},
         'cellml': 'derivations/period_share.cellml'}]}
    resources, obs_path = _resources(tmp_path, derivations)
    (resources / 'derivations' / 'period_share.cellml').write_text(PERIOD_SHARE)
    path = resources / f'{PREFIX}_parameters.json'
    doc = json.loads(path.read_text())
    for row_path, row in rows.items():
        vessel, variable = row_path.split('/')
        doc[vessel][variable] = row
    path.write_text(json.dumps(doc))
    model_dir = _generate(_config(resources, obs_path, tmp_path / 'generated'))
    return _values(model_dir, ['derivation_T_ac.T_part'])['derivation_T_ac.T_part']


@pytest.mark.integration
@pytest.mark.parametrize('written', ['global/T_own', 'T_own'])
def test_a_global_only_a_derivation_reads_has_its_files_value(tmp_path, written):
    """A global no module uses, read by a derivation, gets the parameters file's value."""
    row = {'value': 0.6, 'units': 'second', 'data_reference': 'test'}
    assert _period_share(tmp_path, written, {'global/T_own': row}) == \
        pytest.approx(0.25 * 0.6, rel=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize('written', ['global/T_none', 'T_none', 'heart/T_none'])
def test_a_derivation_input_the_parameters_file_lacks_is_refused(tmp_path, written):
    """A derivation input naming a parameter the parameters file does not hold is an error,
    not an unset value (#949)."""
    with pytest.raises(CAInputError, match='T_none'):
        _period_share(tmp_path, written, {})
