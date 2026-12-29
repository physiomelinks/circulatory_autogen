"""Parameter derivations (libcuflynx.derivations, cuflynx-derive) and obs_data input_items.

The toy (tests/test_inputs/derivations): ``Q_T0 = CO * frac`` by a Python function, then
``R_T0 = (MAP - CVP) / Q_T0`` by a CellML model in Pa, with MAP a data_item and CVP an
input_item in mmHg, so the chain, the unit conversion and both input kinds are exercised.
"""
import copy
import json
import os
import shutil
import warnings

import numpy as np
import pytest

from libcuflynx.derivations import (DerivationError, DerivationFunctionError,
                                    DerivationModelError, check_derivations, derivation_files,
                                    derivations_file_for, evaluate_cellml, evaluate_derivations,
                                    load_derivation_model, load_derivations, order_derivations,
                                    parameters_file_for, read_parameters, unresolved_inputs)
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser
from libcuflynx.schemas import DERIVATIONS_SCHEMA, OBS_DATA_SCHEMA
from libcuflynx.schemas.validation import problems
from libcuflynx.scripts.derive_script import main as derive_main
from libcuflynx.utilities.obs_data_helpers import ObsDataCreator

TOY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_inputs', 'derivations')
MMHG = 133.322
Q = 1e-4 * 0.8
R = (93.0 - 5.0) * MMHG / Q


def _read(path):
    with open(path) as f:
        return json.load(f)


def _write(path, doc):
    with open(path, 'w') as f:
        json.dump(doc, f, indent=1)


@pytest.fixture
def toy(tmp_path):
    """A copy of the toy, whose files a test may change."""
    root = tmp_path / 'toy'
    shutil.copytree(TOY, str(root))
    return {'dir': str(root), 'derivations': str(root / 'toy_derivations.json'),
            'obs': str(root / 'toy_obs_data.json'),
            'parameters': str(root / 'toy_parameters.json'),
            'cellml': str(root / 'derivations' / 'systemic_resistance.cellml')}


def _evaluate(toy, derivations=None, obs=None):
    derivations = load_derivations(derivations or toy['derivations'])
    doc = read_parameters(toy['parameters'])
    return evaluate_derivations(derivations, doc, obs or toy['obs']), doc


def _values(results):
    return {out['parameter']: out['value'] for r in results for out in r.outputs.values()}


def _parse_obs(doc):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ObsAndParamDataParser().parse_obs_data_json(obs_data_dict=copy.deepcopy(doc))


# ----------------------------------------------------------------------------------- input_items

@pytest.mark.unit
def test_input_items_are_parsed_and_returned_beside_the_data_items():
    doc = _read(os.path.join(TOY, 'toy_obs_data.json'))
    parsed = _parse_obs(doc)
    assert set(parsed['input_items']) == {'CVP_toy', 'CO_toy'}
    cvp = parsed['input_items']['CVP_toy']
    assert (cvp['value'], cvp['std'], cvp['unit'], cvp['data_reference']) == \
        (5.0, 1.0, 'mmHg', 'Toy2026')
    assert cvp['species'] is None
    assert parsed['gt_df']['data_item_name'].tolist() == ['MAP']


@pytest.mark.unit
def test_input_items_change_nothing_a_calibration_reads(tmp_path):
    doc = _read(os.path.join(TOY, 'toy_obs_data.json'))
    without = copy.deepcopy(doc)
    del without['input_items']
    parser = ObsAndParamDataParser()
    a, b = _parse_obs(doc), _parse_obs(without)
    assert a['gt_df'].equals(b['gt_df'])
    assert a['prediction_info'] == b['prediction_info']
    assert a['protocol_info'] == b['protocol_info']
    assert b['input_items'] == {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        info_a = parser.process_obs_info(a["gt_df"], str(tmp_path), 0.01)
        info_b = parser.process_obs_info(b["gt_df"], str(tmp_path), 0.01)
    assert info_a.keys() == info_b.keys()
    for key in info_a:
        assert repr(info_a[key]) == repr(info_b[key]), key


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda d: d['input_items'][0].update(data_item_name='MAP'),
     r"Duplicate 'data_item_name'.*'MAP' x2 \(in data_items, input_items\)"),
    (lambda d: d['input_items'].append(dict(d['input_items'][0])), 'CVP_toy'),
    (lambda d: d['input_items'][0].update(operands=['a/b']), "'operands' was unexpected"),
    (lambda d: d['input_items'][0].pop('unit'), "'unit' is a required property"),
    (lambda d: d['input_items'][0].update(source='Smith 2001'),
     'Not accepted in an input item: name where the number comes from in data_reference'),
    # a series input item: a list with obs_dt, or t_path and value_path, not both
    (lambda d: d['input_items'][0].update(value=[1.0, 2.0]), 'A constant'),
    (lambda d: d['input_items'][0].update(data_type='series'), 'A constant'),
    (lambda d: d['input_items'][0].update(data_type='series', value=[1.0, 2.0]),
     "'obs_dt' is a required property"),
    (lambda d: d['input_items'][0].update(data_type='series', value=[1.0], obs_dt=0.1,
                                          t_path='t.npy', value_path='v.npy'), 'A constant'),
    (lambda d: d['input_items'][0].update(obs_dt=0.1), 'A constant'),
])
def test_an_input_item_the_parser_refuses(change, message):
    doc = _read(os.path.join(TOY, 'toy_obs_data.json'))
    change(doc)
    with pytest.raises(ValueError, match=message):
        _parse_obs(doc)


@pytest.mark.unit
def test_a_data_items_source_is_read_as_its_data_reference_by_the_derivations_too(toy):
    from libcuflynx.derivations import load_obs_items
    obs = _read(toy['obs'])
    obs['data_items'][0]['source'] = 'Smith2020'
    with pytest.warns(UserWarning, match="1 item\\(s\\) use 'source'"):
        items = load_obs_items(obs)
    assert items['data_item']['MAP']['data_reference'] == 'Smith2020'
    assert 'source' not in items['data_item']['MAP']
    assert 'source' not in items['input_item']['CVP_toy']
    _write(toy['obs'], obs)
    with pytest.warns(UserWarning):
        results, _ = _evaluate(toy)
    assert {r.derivation.name: r for r in results}['R_T0'].inputs['MAP']['data_reference'] \
        == 'Smith2020'


@pytest.mark.unit
def test_obs_data_creator_adds_input_items():
    obs = ObsDataCreator()
    obs.add_protocol_info([0.0], [[1.0]], {})
    obs.add_input_item({'data_item_name': 'CVP', 'value': 5.0, 'unit': 'mmHg', 'std': 1.0,
                        'data_reference': 'toy'})
    with pytest.raises(ValueError, match='already used'):
        obs.add_input_item({'data_item_name': 'CVP', 'value': 6.0, 'unit': 'mmHg'})
    with pytest.raises(ValueError, match='not input item keys'):
        obs.add_input_item({'data_item_name': 'x', 'value': 1.0, 'unit': 'm', 'weight': 2})
    doc = obs.get_obs_data_dict()
    assert problems(OBS_DATA_SCHEMA, doc) == []
    assert _parse_obs(doc)['input_items']['CVP']['value'] == 5.0


@pytest.mark.unit
def test_an_input_item_with_source_is_refused_naming_data_reference(toy):
    """An input item names its reference in data_reference only: source is refused by the
    schema, by parse_input_items (a document the schema never saw) and by ObsDataCreator."""
    from libcuflynx.derivations import load_obs_items
    from libcuflynx.utilities.obs_data_helpers import parse_input_items
    obs = _read(toy['obs'])
    obs['input_items'][0]['source'] = 'Smith 2001'
    with pytest.raises(ValueError, match="input_items\\[0\\] \\('CVP_toy'\\)\\.source.*\\n.*Not accepted in an "
                                         "input item: name where the number comes from in "
                                         "data_reference"):
        load_obs_items(obs)
    with pytest.raises(ValueError, match="input_items\\[0\\] \\('CVP_toy'\\) has 'source'.*"
                                         "in 'data_reference'"):
        parse_input_items(obs)
    with pytest.raises(ValueError, match="has 'source'.*in 'data_reference'"):
        ObsDataCreator().add_input_item({'data_item_name': 'x', 'value': 1.0, 'unit': 'm',
                                         'source': 'Smith 2001'})


# -------------------------------------------------------------------------------- the file

@pytest.mark.unit
def test_the_files_beside_each_other_are_named_from_one_another():
    assert derivations_file_for('/a/BVC_parameters.json') == '/a/BVC_derivations.json'
    assert parameters_file_for('/a/BVC_derivations.json') == '/a/BVC_parameters.json'


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda d: d['derivations'][0].update(python='f.py:f'), 'is valid under each of'),
    (lambda d: d['derivations'][0].pop('cellml'), "'cellml' is a required property"),
    (lambda d: d['derivations'][0]['inputs']['MAP'].update(input_item='MAP'),
     'has too many properties'),
    (lambda d: d['derivations'][0]['inputs']['MAP'].update(model='x'), "'model' was unexpected"),
    (lambda d: d['derivations'][0].update(outputs={}), 'should be non-empty'),
    # a python derivation's constant has a value and units; a cellml one's does not
    (lambda d: d['derivations'][1].update(fixed_constants=['k']), "'k' is not of type 'object'"),
    (lambda d: d['derivations'][1].update(fixed_constants=[{'name': 'k', 'value': 1.0, 'origin': 'set_by_hand'}]),
     "'units' is a required property"),
    (lambda d: d['derivations'][0].update(
        fixed_constants=[{'name': 'k', 'value': 1.0, 'units': 'dimensionless',
                          'origin': 'set_by_hand', 'reason': 'r'}]),
     'this combination of keys is not allowed'),
    (lambda d: d['derivations'][0].update(fixed_constants=['k', 'k']), 'has non-unique elements'),
])
def test_a_derivations_file_the_schema_refuses(toy, change, message):
    doc = _read(toy['derivations'])
    change(doc)
    found = problems(DERIVATIONS_SCHEMA, doc)
    assert found and any(message in str(p) for p in found), found
    with pytest.raises(ValueError):
        load_derivations(doc, toy['dir'])


@pytest.mark.unit
def test_a_derivation_name_given_twice_is_refused(toy):
    doc = _read(toy['derivations'])
    doc['derivations'][1]['name'] = 'R_T0'
    with pytest.raises(DerivationError, match="'R_T0' is given twice"):
        load_derivations(doc, toy['dir'])


@pytest.mark.unit
def test_the_files_a_derivations_file_reads(toy):
    assert derivation_files(toy['derivations']) == [
        toy['cellml'], os.path.join(toy['dir'], 'derivations', 'derivation_funcs.py')]


# -------------------------------------------------------------------------------- evaluation

@pytest.mark.unit
def test_the_toy_derives_its_parameters_and_its_cache_is_current(toy):
    results, doc = _evaluate(toy)
    assert _values(results) == pytest.approx({'Systemic_T/Q_T0': Q, 'Systemic_T/R_T0': R},
                                             rel=1e-12)
    assert check_derivations(results, doc) == []
    inputs = {r.derivation.name: r.inputs for r in results}
    assert inputs['R_T0']['CVP']['data_reference'] == 'Toy2026'
    assert inputs['R_T0']['MAP']['std'] == 5.0
    assert inputs['R_T0']['MAP']['units'] == 'mmHg'


@pytest.mark.unit
def test_a_cellml_derivation_converts_its_inputs_to_the_models_units(toy):
    in_pa = evaluate_cellml(toy['cellml'], {'MAP': (93.0 * MMHG, 'Pa'), 'CVP': (5.0 * MMHG, 'Pa'),
                                            'Q': (Q, 'm3_per_s')}, {'R': 'J_s_per_m6'})
    in_mmhg = evaluate_cellml(toy['cellml'], {'MAP': (93.0, 'mmHg'), 'CVP': (5.0, 'mmHg'),
                                              'Q': (Q, 'm3_per_s')}, {'R': None})
    assert in_pa['R'] == pytest.approx(R, rel=1e-12)
    assert in_mmhg['R'] == pytest.approx(R, rel=1e-12)


@pytest.mark.unit
def test_a_cellml_equation_whose_units_do_not_match_is_refused(toy):
    with open(toy['cellml']) as f:
        text = f.read()
    with open(toy['cellml'], 'w') as f:
        f.write(text.replace('<variable name="CVP" units="Pa"', '<variable name="CVP" units="mmHg"'))
    with pytest.raises(DerivationModelError, match="(?s)analysis found.*'MAP-CVP'.*not equivalent"):
        _evaluate(toy)


@pytest.mark.unit
@pytest.mark.parametrize('inputs, outputs, message', [
    ({'MAP': (93.0, 'second')}, {'R': None},
     "input 'MAP' is in 'second' and the model's 'MAP' in 'Pa'.*not units of one dimension"),
    ({}, {'R': 'Pa'}, "output 'R' is in 'J_s_per_m6' and its parameter in 'Pa'"),
    ({'R': (1.0, 'J_s_per_m6')}, {}, "input 'R' is a computed constant"),
    ({}, {'MAP': None}, "output 'MAP' is a constant"),
    ({'X': (1.0, 'Pa')}, {}, "input 'X' is not a variable"),
])
def test_a_cellml_derivation_refuses_inputs_and_outputs_it_cannot_take(toy, inputs, outputs,
                                                                        message):
    every = {'MAP': (93.0, 'mmHg'), 'CVP': (5.0, 'mmHg'), 'Q': (Q, 'm3_per_s')}
    with pytest.raises(DerivationModelError, match=message):
        evaluate_cellml(toy['cellml'], dict(every, **inputs), outputs)


@pytest.mark.unit
def test_an_input_the_derivation_leaves_out_is_refused_not_left_at_its_placeholder(toy):
    doc = _read(toy['derivations'])
    del doc['derivations'][0]['inputs']['CVP']
    _write(toy['derivations'], doc)
    # CVP's initial value 0 would give R = 93 * MMHG / Q, 154986825 in place of 146654200
    with pytest.raises(DerivationModelError,
                       match="derivation 'R_T0': .*input\\(s\\) 'CVP' of the model are not given"):
        _evaluate(toy)


@pytest.mark.unit
@pytest.mark.parametrize('flow, message', [
    (0.0, r'evaluating the model failed \(float division by zero\) with .*Q = 0.0 m3_per_s'),
    (1e-320, "output 'R' is inf"),
])
def test_a_cellml_derivation_that_cannot_give_a_finite_number_is_refused(toy, flow, message):
    obs = _read(toy['obs'])
    obs['input_items'][1]['value'] = flow
    _write(toy['obs'], obs)
    with pytest.raises(DerivationModelError, match="derivation 'R_T0': .*" + message):
        _evaluate(toy)


UNITS = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" xmlns:xlink="http://www.w3.org/1999/xlink" name="{name}">
{body}
</model>
'''


def _import_units(cellml):
    """Move the units of the derivation model ``cellml`` into ``units/si.cellml``, which it
    imports through ``units/derivation_units.cellml``."""
    with open(cellml) as f:
        text = f.read()
    units = [line for line in text.splitlines() if line.strip().startswith('<units ')]
    names = ('Pa', 'mmHg', 'm3_per_s', 'J_s_per_m6')
    refs = ''.join(f'<units name="{n}" units_ref="{n}"/>' for n in names)
    here = os.path.join(os.path.dirname(cellml), 'units')
    os.makedirs(here)
    with open(os.path.join(here, 'si.cellml'), 'w') as f:
        f.write(UNITS.format(name='si', body='\n'.join(units)))
    with open(os.path.join(here, 'derivation_units.cellml'), 'w') as f:
        f.write(UNITS.format(name='derivation_units',
                             body=f'  <import xlink:href="si.cellml">{refs}</import>'))
    for u in units:
        text = text.replace(u + '\n', '')
    text = text.replace('<component ', '<import xmlns:xlink="http://www.w3.org/1999/xlink" '
                        f'xlink:href="units/derivation_units.cellml">{refs}</import>\n  '
                        '<component ', 1)
    with open(cellml, 'w') as f:
        f.write(text)
    return [os.path.join(here, 'derivation_units.cellml'), os.path.join(here, 'si.cellml')]


@pytest.mark.unit
def test_a_derivation_models_imports_are_among_the_files_it_reads(toy):
    imported = _import_units(toy['cellml'])
    assert '<units name=' not in open(toy['cellml']).read().split('<import')[0]
    assert derivation_files(toy['derivations']) == [
        toy['cellml'], *imported, os.path.join(toy['dir'], 'derivations', 'derivation_funcs.py')]
    assert _values(_evaluate(toy)[0])['Systemic_T/R_T0'] == pytest.approx(R, rel=1e-12)


@pytest.mark.unit
def test_an_input_items_units_must_be_the_models_dimension(toy):
    obs = _read(toy['obs'])
    obs['input_items'][0]['unit'] = 'm3_per_s'
    _write(toy['obs'], obs)
    with pytest.raises(DerivationModelError, match="input 'CVP' is in 'm3_per_s'"):
        _evaluate(toy)


@pytest.mark.unit
def test_an_obs_input_takes_the_parameters_files_own_value_as_the_model_does(toy):
    """The parameters file's derivation_R_T0/CVP gives the input CVP its value in place of the
    input item's, as the generated model takes it (#950)."""
    doc = _read(toy['parameters'])
    doc['derivation_R_T0'] = {'CVP': {'value': 10.0, 'units': 'mmHg',
                                      'data_reference': 'for the test'}}
    _write(toy['parameters'], doc)
    results, _ = _evaluate(toy)
    assert _values(results)['Systemic_T/R_T0'] == pytest.approx((93.0 - 10.0) * MMHG / Q,
                                                                rel=1e-6)


@pytest.mark.unit
def test_a_python_derivation_and_its_errors(toy):
    funcs = os.path.join(toy['dir'], 'derivations', 'derivation_funcs.py')
    with open(funcs, 'a') as f:
        f.write('\n\ndef wrong_outputs(inputs, units):\n    return {"q": 1.0}\n'
                '\n\ndef sees_units(inputs, units):\n    return {"Q": float(len(units))}\n')
    doc = _read(toy['derivations'])
    doc['derivations'] = [doc['derivations'][1]]
    _write(toy['derivations'], doc)
    results, _ = _evaluate(toy)
    assert _values(results) == {'Systemic_T/Q_T0': pytest.approx(Q, rel=1e-15)}

    for spec, error in [('derivations/derivation_funcs.py:wrong_outputs',
                         r"returned \['q'\]; its outputs are \['Q'\]"),
                        ('derivations/derivation_funcs.py:nope', "has no function 'nope'"),
                        ('derivations/derivation_funcs.py', 'names a file but no function')]:
        doc['derivations'][0]['python'] = spec
        _write(toy['derivations'], doc)
        with pytest.raises(DerivationFunctionError, match=error):
            _evaluate(toy)

    # units carries every input and output symbol
    doc['derivations'][0]['python'] = 'derivations/derivation_funcs.py:sees_units'
    _write(toy['derivations'], doc)
    assert _values(_evaluate(toy)[0]) == {'Systemic_T/Q_T0': 3.0}


@pytest.mark.unit
def test_chained_derivations_run_in_the_order_their_parameters_need(toy):
    doc = read_parameters(toy['parameters'])
    derivations = load_derivations(toy['derivations'])
    assert [d.name for d in derivations] == ['R_T0', 'Q_T0']
    assert [d.name for d in order_derivations(derivations, doc)] == ['Q_T0', 'R_T0']
    # R_T0 reads the derived Q_T0, not the stale value cached in the file
    params = _read(toy['parameters'])
    params['Systemic_T']['Q_T0']['value'] = 1.0
    params['Systemic_T']['frac']['value'] = 0.4
    _write(toy['parameters'], params)
    results, _ = _evaluate(toy)
    assert _values(results)['Systemic_T/R_T0'] == pytest.approx(2 * R, rel=1e-12)


@pytest.mark.unit
def test_a_loop_of_derivations_is_refused(toy):
    doc = _read(toy['derivations'])
    doc['derivations'][1]['inputs']['frac'] = {'parameter': 'Systemic_T/R_T0'}
    with pytest.raises(DerivationError, match='derivations loop: (R_T0 -> Q_T0 -> R_T0|'
                                              'Q_T0 -> R_T0 -> Q_T0)'):
        order_derivations(load_derivations(doc, toy['dir']), read_parameters(toy['parameters']))


@pytest.mark.unit
def test_a_parameter_set_by_two_derivations_is_refused(toy):
    doc = _read(toy['derivations'])
    doc['derivations'][1]['outputs'] = {'Q': 'Systemic_T/R_T0'}
    with pytest.raises(DerivationError, match="'Systemic_T/R_T0' is set by derivations "
                                              "'R_T0' and 'Q_T0'"):
        order_derivations(load_derivations(doc, toy['dir']), read_parameters(toy['parameters']))


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    (lambda d: d['derivations'][0]['inputs'].update(CVP={'input_item': 'nope'}),
     "no obs_data has a input_item named 'nope'"),
    (lambda d: d['derivations'][0]['outputs'].update(R='Systemic_T/nope'),
     "has no parameter 'Systemic_T/nope'"),
    (lambda d: d['derivations'][1]['inputs'].update(frac={'data_item': 'CO_toy'}),
     "no obs_data has a data_item named 'CO_toy'"),
])
def test_an_input_or_output_that_does_not_resolve_is_named(toy, change, message):
    doc = _read(toy['derivations'])
    change(doc)
    _write(toy['derivations'], doc)
    with pytest.raises(DerivationError, match=message):
        _evaluate(toy)


@pytest.mark.unit
def test_every_unresolved_input_is_listed_without_raising(toy):
    doc = read_parameters(toy['parameters'])
    assert unresolved_inputs(load_derivations(toy['derivations']), doc, toy['obs']) == []
    raw = _read(toy['derivations'])
    raw['derivations'][0]['inputs'].update(MAP={'data_item': 'nope'},
                                           CVP={'input_item': 'gone'})
    raw['derivations'][1]['inputs'].update(frac={'parameter': 'Systemic_T/missing'})
    # an input another derivation sets resolves even when its cache is not a number
    params = _read(toy['parameters'])
    params['Systemic_T']['Q_T0']['value'] = 'EMPTY_MUST_BE_FILLED'
    _write(toy['parameters'], params)
    found = unresolved_inputs(load_derivations(raw, toy['dir']),
                              read_parameters(toy['parameters']), toy['obs'])
    assert [(name, symbol) for name, symbol, _ in found] == \
        [('R_T0', 'MAP'), ('R_T0', 'CVP'), ('Q_T0', 'frac')]
    assert "no obs_data has a data_item named 'nope'" in found[0][2]
    assert "no parameter 'Systemic_T/missing'" in found[2][2]


@pytest.mark.unit
def test_a_derivation_model_is_checked_without_being_evaluated(toy):
    model, analysed = load_derivation_model(toy['cellml'])
    assert model.name() == 'systemic_resistance'
    with open(toy['cellml']) as f:
        text = f.read()
    with open(toy['cellml'], 'w') as f:
        f.write(text.replace('<variable name="CVP" units="Pa"', '<variable name="CVP" units="mmHg"'))
    with pytest.raises(DerivationModelError, match='analysis found 1 issue'):
        load_derivation_model(toy['cellml'])


@pytest.mark.unit
def test_the_cache_check_fails_after_an_input_changes(toy):
    obs = _read(toy['obs'])
    obs['input_items'][0]['value'] = 5.0 * (1 + 1e-6)
    _write(toy['obs'], obs)
    results, doc = _evaluate(toy)
    found = check_derivations(results, doc)
    assert len(found) == 1 and found[0].startswith("Systemic_T/R_T0: cached 146654199")
    # within rtol 1e-9 is current
    obs['input_items'][0]['value'] = 5.0 * (1 + 1e-12)
    _write(toy['obs'], obs)
    assert check_derivations(*_evaluate(toy)) == []


@pytest.mark.unit
def test_a_parameter_naming_a_derivation_that_does_not_set_it_is_reported(toy):
    params = _read(toy['parameters'])
    params['Systemic_T']['C_T'].update(derivation='R_T0', origin='derived')
    _write(toy['parameters'], params)
    found = check_derivations(*_evaluate(toy))
    assert found == ["Systemic_T/C_T: names derivation 'R_T0', which does not set it."]


# --------------------------------------------------------------------------------------- CLI

@pytest.mark.unit
def test_derive_write_round_trips(toy, capsys):
    before = _read(toy['parameters'])
    args = [toy['derivations'], '--obs', toy['obs']]
    assert derive_main(args) == 0
    obs = _read(toy['obs'])
    obs['data_items'][0]['value'] = 103.0
    _write(toy['obs'], obs)
    assert derive_main(args) == 1
    assert 'rerun with --write' in capsys.readouterr().out
    assert derive_main(args + ['--write']) == 0
    assert derive_main(args) == 0
    after = _read(toy['parameters'])
    assert after['Systemic_T']['R_T0']['value'] == pytest.approx(R * 98.0 / 88.0, rel=1e-12)
    # every other key and parameter is kept
    after['Systemic_T']['R_T0']['value'] = before['Systemic_T']['R_T0']['value']
    assert after == before
    with open(toy['parameters']) as f:
        assert '"C_T": {"value": 1e-8,' in f.read()       # numbers keep their text


@pytest.mark.unit
def test_derive_write_fails_when_a_parameter_names_a_derivation_that_does_not_set_it(toy, capsys):
    params = _read(toy['parameters'])
    params['Systemic_T']['C_T'].update(derivation='R_T0', origin='derived')
    _write(toy['parameters'], params)
    assert derive_main([toy['derivations'], '--obs', toy['obs'], '--write']) == 1
    out = capsys.readouterr().out
    assert "Systemic_T/C_T: names derivation 'R_T0', which does not set it." in out
    assert '--write cannot fix' in out


@pytest.mark.unit
def test_derive_reports_an_error_as_a_message_not_a_traceback(toy, capsys):
    obs = _read(toy['obs'])
    obs['input_items'][1]['value'] = 0.0
    _write(toy['obs'], obs)
    assert derive_main([toy['derivations'], '--obs', toy['obs']]) == 2
    err = capsys.readouterr().err
    assert err.startswith("cuflynx-derive: error: derivation 'R_T0': ")
    assert 'Traceback' not in err
    assert derive_main([toy['derivations'] + '.missing', '--obs', toy['obs']]) == 2
    assert 'No such file' in capsys.readouterr().err


@pytest.mark.unit
def test_derive_write_names_each_output_by_its_derivation_and_marks_it_derived(toy):
    params = _read(toy['parameters'])
    del params['Systemic_T']['R_T0']['derivation']
    params['Systemic_T']['R_T0']['origin'] = 'measured'
    _write(toy['parameters'], params)
    assert derive_main([toy['derivations'], '--obs', toy['obs'], '--write',
                        '--parameters', toy['parameters']]) == 0
    leaf = _read(toy['parameters'])['Systemic_T']['R_T0']
    assert (leaf['derivation'], leaf['origin']) == ('R_T0', 'derived')


@pytest.mark.unit
@pytest.mark.parametrize('origin', [None, 'measured', 'calibrated'])
def test_a_parameter_naming_a_derivation_must_have_origin_derived(toy, origin):
    params = _read(toy['parameters'])
    leaf = params['Systemic_T']['R_T0']
    leaf.pop('origin')
    if origin:
        leaf['origin'] = origin
    _write(toy['parameters'], params)
    with pytest.raises(ValueError, match='A value a derivation calculates .* has origin derived'):
        read_parameters(toy['parameters'])


@pytest.mark.unit
@pytest.mark.parametrize('origin', ['calibrated', 'set_by_hand'])
def test_derive_never_checks_or_overwrites_a_calibrated_or_set_by_hand_value(toy, capsys, origin):
    params = _read(toy['parameters'])
    params['Systemic_T']['R_T0'] = {'value': 2e8, 'units': 'J_s_per_m6', 'origin': origin,
                                    'data_reference': 'calibrated by workflow wf, step s',
                                    'reason': 'for the test'}
    _write(toy['parameters'], params)
    args = [toy['derivations'], '--obs', toy['obs']]
    assert derive_main(args) == 0
    out = capsys.readouterr().out
    assert f'Systemic_T/R_T0: {origin} 200000000.0, derived' in out
    assert f'({origin}: neither checked nor written)' in out
    assert 'matches its derivation (1 value calibrated or set by hand not checked).' in out
    assert derive_main(args + ['--write']) == 0
    assert _read(toy['parameters'])['Systemic_T']['R_T0'] == params['Systemic_T']['R_T0']


@pytest.mark.unit
@pytest.mark.parametrize('origin', [None, 'calibrated', 'set_by_hand'])
def test_a_later_derivation_reads_a_kept_value_as_the_model_does(toy, origin):
    """R_T0 reads Q_T0. A calibrated or set-by-hand Q_T0 is what the model uses, so R_T0 is
    derived from it, not from Q_T0's own derivation; a derived Q_T0 gives what it gave before."""
    q = Q
    if origin:
        q = 2e-4
        params = _read(toy['parameters'])
        params['Systemic_T']['Q_T0'] = {'value': q, 'units': 'm3_per_s', 'origin': origin,
                                        'data_reference': 'for the test', 'reason': 'test'}
        _write(toy['parameters'], params)
    values = _values(_evaluate(toy)[0])
    assert values['Systemic_T/Q_T0'] == pytest.approx(Q, rel=1e-12)
    assert values['Systemic_T/R_T0'] == pytest.approx((93.0 - 5.0) * MMHG / q, rel=1e-12)


DOUBLE_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="double">
  <component name="derivation">
    <variable name="a" units="second" initial_value="0"/>
    <variable name="H" units="second"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>H</ci><apply><times/><cn cellml:units="dimensionless"
        xmlns:cellml="http://www.cellml.org/cellml/2.0#">2</cn><ci>a</ci></apply></apply>
    </math>
  </component>
</model>
"""

TRIPLE_MS_CELLML = """<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="triple">
  <units name="ms"><unit prefix="milli" units="second"/></units>
  <component name="derivation">
    <variable name="H" units="ms" initial_value="0"/>
    <variable name="K" units="ms"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>K</ci><apply><times/><cn cellml:units="dimensionless"
        xmlns:cellml="http://www.cellml.org/cellml/2.0#">3</cn><ci>H</ci></apply></apply>
    </math>
  </component>
</model>
"""


@pytest.mark.unit
def test_an_output_with_no_units_is_read_in_its_variables_units(tmp_path):
    """An output whose leaf gives no units (a global only another derivation reads, as the
    workflow's target fills it) is passed on in its CellML variable's units: H = 2 a = 3 s
    reaches the next derivation as 3000 ms, so K = 3 H = 9000 ms."""
    (tmp_path / 'double.cellml').write_text(DOUBLE_CELLML)
    (tmp_path / 'triple.cellml').write_text(TRIPLE_MS_CELLML)
    _write(str(tmp_path / 'd_derivations.json'), {'derivations': [
        {'name': 'k', 'inputs': {'H': {'parameter': 'global/H'}}, 'outputs': {'K': 'global/K'},
         'cellml': 'triple.cellml'},
        {'name': 'h', 'inputs': {'a': {'parameter': 'global/A'}}, 'outputs': {'H': 'global/H'},
         'cellml': 'double.cellml'}]})
    doc = {'global': {'A': {'value': 1.5, 'units': 'second', 'data_reference': 'test'},
                      'H': {'value': None, 'units': ''},
                      'K': {'value': None, 'units': 'ms'}}}
    values = _values(evaluate_derivations(load_derivations(str(tmp_path / 'd_derivations.json')),
                                          doc))
    assert values['global/H'] == pytest.approx(3.0)
    assert values['global/K'] == pytest.approx(9000.0)


@pytest.mark.unit
def test_a_calibrated_value_drops_its_derivation_so_derive_write_keeps_it(toy):
    """write_calibrated_parameters marks a calibrated leaf calibrated and drops its
    derivation; cuflynx-derive --write on that file then leaves the calibrated value, and the
    derivation still gives the derived value."""
    from libcuflynx.calibration_workflow.runner import write_calibrated_parameters

    class _Target:
        kind = 'array'
        parameters_path = toy['parameters']

        def file(self, suffix):
            return os.path.join(toy['dir'], f'toy_{suffix}')

    merged = [{'model_name': 'R_T0_Systemic_T', 'host_name': 'Systemic_T/R_T0', 'value': 2e8,
               'units': 'J_s_per_m6', 'from_step': 'fit'}]
    path = write_calibrated_parameters(_Target(), merged, 'wf', generated_path=toy['parameters'])
    leaves = _read(path)['Systemic_T']
    assert 'derivation' not in leaves['R_T0'] and leaves['R_T0']['origin'] == 'calibrated'
    assert leaves['R_T0']['value'] == 2e8
    # a value no step fitted keeps its derivation
    assert (leaves['Q_T0']['derivation'], leaves['Q_T0']['origin']) == ('Q_T0', 'derived')
    assert derive_main([toy['derivations'], '--obs', toy['obs'], '--parameters', path,
                        '--write']) == 0
    after = _read(path)['Systemic_T']['R_T0']
    assert after == leaves['R_T0']
    # the derived value is not lost: the source parameters file and the derivation still have it
    assert _read(toy['parameters'])['Systemic_T']['R_T0']['value'] == pytest.approx(R, rel=1e-12)
    assert _values(_evaluate(toy)[0])['Systemic_T/R_T0'] == pytest.approx(R, rel=1e-12)


@pytest.mark.unit
def test_a_set_steps_value_drops_its_derivation_and_is_marked_set_by_hand(toy):
    """A set step's value in the calibrated parameters file is set by hand, with the step's
    reason: no derivation (cuflynx-derive --write would overwrite it) and not calibrated."""
    from libcuflynx.calibration_workflow.runner import write_calibrated_parameters

    class _Target:
        kind = 'array'
        parameters_path = toy['parameters']

        def file(self, suffix):
            return os.path.join(toy['dir'], f'toy_{suffix}')

    merged = [{'model_name': 'R_T0_Systemic_T', 'host_name': 'Systemic_T/R_T0', 'value': 3e8,
               'units': 'J_s_per_m6', 'from_step': 'by_hand', 'origin': 'set_by_hand',
               'reason': 'from the clinic'}]
    path = write_calibrated_parameters(_Target(), merged, 'wf', generated_path=toy['parameters'])
    leaf = _read(path)['Systemic_T']['R_T0']
    assert 'derivation' not in leaf
    assert (leaf['origin'], leaf['reason'], leaf['value']) == ('set_by_hand', 'from the clinic',
                                                               3e8)
    assert leaf['data_reference'].startswith('set by hand in workflow wf, step by_hand')


# --------------------------------------------------------------------------- fixed constants

K_FIXED = 2.5


@pytest.fixture
def fixed_toy(toy):
    """The toy with ``R = k * (MAP - CVP) / Q``, ``k`` a dimensionless constant the CellML file
    gives as 2.5 and the derivation lists in fixed_constants."""
    with open(toy['cellml']) as f:
        text = f.read()
    text = text.replace('<variable name="R" units="J_s_per_m6"/>',
                        '<variable name="R" units="J_s_per_m6"/>\n'
                        f'    <variable name="k" units="dimensionless" initial_value="{K_FIXED}"/>')
    text = text.replace('<apply><divide/><apply><minus/>',
                        '<apply><times/><ci>k</ci><apply><divide/><apply><minus/>')
    text = text.replace('<ci>Q</ci></apply></apply>', '<ci>Q</ci></apply></apply></apply>')
    with open(toy['cellml'], 'w') as f:
        f.write(text)
    doc = _read(toy['derivations'])
    doc['derivations'][0]['fixed_constants'] = ['k']
    _write(toy['derivations'], doc)
    return toy


@pytest.mark.unit
def test_a_fixed_constant_keeps_its_value_from_the_cellml_file(fixed_toy):
    results, _ = _evaluate(fixed_toy)
    assert _values(results)['Systemic_T/R_T0'] == pytest.approx(K_FIXED * R, rel=1e-12)
    by_name = {r.derivation.name: r for r in results}
    assert by_name['R_T0'].fixed_constants == {'k': {'value': K_FIXED, 'units': 'dimensionless'}}
    assert by_name['Q_T0'].fixed_constants == {}
    assert load_derivations(fixed_toy['derivations'])[0].fixed_constants == ('k',)


@pytest.mark.unit
def test_a_fixed_constant_takes_the_parameters_files_value_as_the_generated_model_does(fixed_toy,
                                                                                    capsys):
    """The generated model gives a fixed constant the parameters file's
    ``derivation_<name>/<constant>`` when it has one, so evaluating, checking and ``cuflynx-derive``
    take that value too, not the CellML file's."""
    params = _read(fixed_toy['parameters'])
    params['derivation_R_T0'] = {'k': {'value': '4.0', 'units': 'dimensionless'}}
    _write(fixed_toy['parameters'], params)
    results, doc = _evaluate(fixed_toy)
    assert _values(results)['Systemic_T/R_T0'] == pytest.approx(4.0 * R, rel=1e-12)
    assert {r.derivation.name: r for r in results}['R_T0'].fixed_constants == {
        'k': {'value': 4.0, 'units': 'dimensionless'}}
    params['Systemic_T']['R_T0']['value'] = repr(4.0 * R)
    _write(fixed_toy['parameters'], params)
    results, doc = _evaluate(fixed_toy)
    assert not check_derivations(results, doc)
    assert derive_main([fixed_toy['derivations'], '--obs', fixed_toy['obs']]) == 0
    assert '  fixed constant k = 4.0 dimensionless (from the parameters file)' \
        in capsys.readouterr().out


@pytest.mark.unit
def test_a_constant_not_listed_as_fixed_must_still_be_an_input(fixed_toy):
    doc = _read(fixed_toy['derivations'])
    del doc['derivations'][0]['fixed_constants']
    _write(fixed_toy['derivations'], doc)
    with pytest.raises(DerivationModelError,
                       match="derivation 'R_T0': .*input\\(s\\) 'k' of the model are not given"):
        _evaluate(fixed_toy)
    # listing k does not excuse a forgotten input
    doc['derivations'][0]['fixed_constants'] = ['k']
    del doc['derivations'][0]['inputs']['CVP']
    _write(fixed_toy['derivations'], doc)
    with pytest.raises(DerivationModelError, match="input\\(s\\) 'CVP' of the model are not given"):
        _evaluate(fixed_toy)


@pytest.mark.unit
@pytest.mark.parametrize('fixed, message', [
    (['k', 'R'], "fixed constant 'R' is a computed constant of the model"),
    (['k', 'X'], "fixed constant 'X' is not a variable of the model"),
])
def test_a_fixed_constant_that_is_not_a_constant_of_the_model_is_refused(fixed_toy, fixed,
                                                                         message):
    doc = _read(fixed_toy['derivations'])
    doc['derivations'][0]['fixed_constants'] = fixed
    _write(fixed_toy['derivations'], doc)
    with pytest.raises(DerivationModelError, match=f"derivation 'R_T0': .*{message}"):
        _evaluate(fixed_toy)


@pytest.mark.unit
def test_a_fixed_constant_that_is_also_an_input_is_refused(fixed_toy):
    doc = _read(fixed_toy['derivations'])
    doc['derivations'][0]['fixed_constants'] = ['k', 'CVP']
    with pytest.raises(DerivationError, match="'CVP' both as an input and in fixed_constants"):
        load_derivations(doc, fixed_toy['dir'])
    with pytest.raises(DerivationModelError, match="'CVP' is both an input and a fixed constant"):
        evaluate_cellml(fixed_toy['cellml'], {'MAP': (93.0, 'mmHg'), 'CVP': (5.0, 'mmHg'),
                                              'Q': (Q, 'm3_per_s')}, {'R': None}, ('k', 'CVP'))


@pytest.mark.unit
def test_derive_prints_each_fixed_constant_with_its_value_and_units(fixed_toy, capsys):
    args = [fixed_toy['derivations'], '--obs', fixed_toy['obs']]
    assert derive_main(args + ['--write']) == 0
    out = capsys.readouterr().out
    assert f'  fixed constant k = {K_FIXED!r} dimensionless (from the CellML file)' in out
    assert derive_main(args) == 0


# ------------------------------------------------------------------------------ packing

@pytest.mark.unit
def test_a_packed_workflow_carries_the_targets_derivations(tmp_path):
    from libcuflynx.calibration_workflow import load_workflow, pack_workflow
    from libcuflynx.external_testing.workflow_library import build_workflow_library
    library = build_workflow_library(str(tmp_path / 'library'))
    target = load_workflow(library['chain_array']).target.parameters
    here = os.path.dirname(target)
    shutil.copytree(os.path.join(TOY, 'derivations'), os.path.join(here, 'derivations'))
    shutil.copyfile(os.path.join(TOY, 'toy_derivations.json'), derivations_file_for(target))

    packed = pack_workflow(library['chain_array'], str(tmp_path / 'pack'))
    target_dir = os.path.join('inputs', '_target')
    stem = os.path.basename(target)[:-len('_parameters.json')]
    for relative in (f'{stem}_derivations.json',
                     os.path.join('derivations', 'systemic_resistance.cellml'),
                     os.path.join('derivations', 'derivation_funcs.py')):
        assert os.path.join(target_dir, relative) in packed['files']
    packed_derivations = os.path.join(str(tmp_path / 'pack'), target_dir,
                                      f'{stem}_derivations.json')
    assert derivation_files(packed_derivations) == [
        os.path.join(os.path.dirname(packed_derivations), 'derivations', name)
        for name in ('systemic_resistance.cellml', 'derivation_funcs.py')]

    # a derivation model's imports are packed at their paths, so it evaluates from the pack
    _import_units(os.path.join(here, 'derivations', 'systemic_resistance.cellml'))
    pack_workflow(library['chain_array'], str(tmp_path / 'pack_imports'))
    packed_model = os.path.join(str(tmp_path / 'pack_imports'), target_dir, 'derivations',
                                'systemic_resistance.cellml')
    for name in ('derivation_units.cellml', 'si.cellml'):
        assert os.path.isfile(os.path.join(os.path.dirname(packed_model), 'units', name))
    shutil.rmtree(os.path.join(here, 'derivations'))
    packed_r = evaluate_cellml(packed_model, {'MAP': (93.0, 'mmHg'), 'CVP': (5.0, 'mmHg'),
                                              'Q': (Q, 'm3_per_s')}, {'R': None})
    assert packed_r['R'] == pytest.approx(R, rel=1e-12)

    # a file outside the derivations file's directory cannot be packed beside it
    shutil.copytree(os.path.join(TOY, 'derivations'), os.path.join(here, 'derivations'))
    doc = _read(derivations_file_for(target))
    doc['derivations'][0]['cellml'] = '../elsewhere.cellml'
    _write(derivations_file_for(target), doc)
    with pytest.raises(ValueError, match='outside its directory'):
        pack_workflow(library['chain_array'], str(tmp_path / 'pack2'))


# ---------------------------------------------------- a calibration ignores the input_items

@pytest.mark.integration
@pytest.mark.mpi
def test_a_calibrations_cost_ignores_input_items(base_user_inputs, resources_dir,
                                                 temp_output_dir, temp_generated_models_dir,
                                                 tmp_path):
    """The cost of one parameter set is the same with and without input_items in the
    obs_data, on the real solver (Simple_ODE_Benchmark)."""
    from libcuflynx.param_id.paramID import CVS0DParamID
    from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from libcuflynx.utilities.mpi_utils import get_MPI
    comm = get_MPI().COMM_WORLD

    doc = _read(os.path.join(resources_dir, 'Simple_ODE_Benchmark_obs_data.json'))
    with_inputs = copy.deepcopy(doc)
    with_inputs['input_items'] = [
        {'data_item_name': 'p_measured', 'value': 1.0, 'std': 0.1, 'unit': 'dimensionless',
         'data_reference': 'a number only a derivation reads'}]
    paths = {}
    for name, obs in (('without', doc), ('with', with_inputs)):
        paths[name] = str(tmp_path / f'{name}_obs_data.json')
        _write(paths[name], obs)

    def config(obs_path):
        inputs = base_user_inputs.copy()
        inputs.update({
            'file_prefix': 'Simple_ODE_Benchmark',
            'input_param_file': 'Simple_ODE_Benchmark_parameters.json',
            'model_type': 'cellml', 'solver': 'CVODE_myokit',
            'param_id_method': 'genetic_algorithm', 'pre_time': 0.0, 'sim_time': 8.0,
            'dt': 0.05, 'DEBUG': True, 'do_uq': False, 'do_ia': False,
            'plot_predictions': False, 'solver_info': {'MaximumStep': 0.01},
            'param_id_obs_path': obs_path,
            'params_for_id_path': os.path.join(resources_dir,
                                               'Simple_ODE_Benchmark_params_for_id.json'),
            'param_id_output_dir': temp_output_dir, 'resources_dir': resources_dir,
            'generated_models_dir': temp_generated_models_dir})
        return YamlFileParser().parse_user_inputs_file(
            inputs, obs_path_needed=True, do_generation_with_fit_parameters=False)

    if comm.Get_rank() == 0:
        assert generate_with_new_architecture(False, config(paths['without']))
    comm.Barrier()
    costs = {}
    for name, path in paths.items():
        engine = CVS0DParamID.init_from_dict(config(path)).param_id
        theta = np.asarray(engine.param_id_info['param_mins'], dtype=float) * 1.3 + 0.1
        costs[name] = engine.get_cost_obs_and_pred_from_params(theta)[0]
        assert engine.obs_info['data_item_names'] == ['benchmark/x', 'benchmark/y']
    assert np.isfinite(costs['without'])
    assert costs['with'] == costs['without']


@pytest.mark.unit
def test_a_fixed_constant_declares_its_origin_and_write_records_it_in_the_leaf(fixed_toy):
    """A fixed constant may be ``{name, origin, ...}``; ``--write`` puts the constants, with
    value, units and origin, in the derived leaf's ``fixed_constants`` for the provenance
    diagram. A bare name has no origin; a set_by_hand one without a reason is refused."""
    import json
    doc = _read(fixed_toy['derivations'])
    doc['derivations'][0]['fixed_constants'] = [
        {'name': 'k', 'origin': 'set_by_hand', 'reason': 'a shape factor of 2.5'}]
    _write(fixed_toy['derivations'], doc)
    results, _ = _evaluate(fixed_toy)
    assert {r.derivation.name: r for r in results}['R_T0'].fixed_constants == {
        'k': {'value': K_FIXED, 'units': 'dimensionless', 'origin': 'set_by_hand',
              'reason': 'a shape factor of 2.5'}}
    from libcuflynx.derivations import write_derived_values
    write_derived_values(fixed_toy['parameters'], results)
    leaves = _read(fixed_toy['parameters'])['Systemic_T']
    assert json.loads(leaves['R_T0']['fixed_constants']) == [
        {'derivation': 'R_T0', 'name': 'k', 'value': K_FIXED, 'units': 'dimensionless',
         'origin': 'set_by_hand', 'reason': 'a shape factor of 2.5'}]
    assert 'fixed_constants' not in leaves['Q_T0']
    del doc['derivations'][0]['fixed_constants'][0]['reason']
    assert problems(DERIVATIONS_SCHEMA, doc)


@pytest.mark.unit
def test_a_fixed_constant_named_twice_is_refused(fixed_toy):
    doc = _read(fixed_toy['derivations'])
    doc['derivations'][0]['fixed_constants'] = ['k', {'name': 'k', 'origin': 'measured'}]
    with pytest.raises(DerivationError, match="'R_T0' names a fixed constant twice"):
        load_derivations(doc, fixed_toy['dir'])


# ------------------------------------------------------------------------------- series inputs
def _series_toy(toy, tmp_path):
    """The toy's Q_T0 derivation, from a series data_item (its .npy files) and a series
    input_item: Q = frac * mean(CO trace) * (number of marker samples)."""
    t = np.array([0.0, 0.5, 1.0, 1.5])
    np.save(tmp_path / 't.npy', t)
    np.save(tmp_path / 'co.npy', np.array([0.5e-4, 1e-4, 1.5e-4, 1e-4]))
    obs = _read(toy['obs'])
    obs['data_items'].append({'data_item_name': 'CO_trace', 'data_type': 'series',
                              'operands': ['Systemic_T/u'], 'unit': 'm3_per_s', 'std': 1e-5,
                              't_path': str(tmp_path / 't.npy'),
                              'value_path': str(tmp_path / 'co.npy')})
    obs['input_items'].append({'data_item_name': 'breaths', 'data_type': 'series',
                               'value': [0, 1, 0], 'obs_dt': 0.25, 'unit': 'dimensionless'})
    _write(toy['obs'], obs)
    with open(os.path.join(toy['dir'], 'derivations', 'derivation_funcs.py'), 'a') as f:
        f.write('\n\ndef from_traces(inputs, units):\n'
                '    co, marks = inputs["CO"], inputs["marks"]\n'
                '    assert units["CO"] == "m3_per_s" and units["marks"] == "dimensionless"\n'
                '    assert list(co["t"]) == [0.0, 0.5, 1.0, 1.5]\n'
                '    assert list(marks["t"]) == [0.0, 0.25, 0.5]\n'
                '    return {"Q": inputs["frac"] * co["value"].mean() * marks["value"].size}\n')
    doc = _read(toy['derivations'])
    doc['derivations'][1].update(inputs={'CO': {'data_item': 'CO_trace'},
                                         'marks': {'input_item': 'breaths'},
                                         'frac': {'parameter': 'Systemic_T/frac'}},
                                 python='derivations/derivation_funcs.py:from_traces')
    _write(toy['derivations'], doc)
    return doc


@pytest.mark.unit
def test_a_python_derivation_reads_series_data_and_input_items(toy, tmp_path):
    _series_toy(toy, tmp_path)
    results, _ = _evaluate(toy)
    q = 0.8 * 1e-4 * 3
    assert _values(results) == {'Systemic_T/Q_T0': pytest.approx(q, rel=1e-12),
                                'Systemic_T/R_T0': pytest.approx(R * Q / q, rel=1e-9)}
    inputs = {r.derivation.name: r.inputs for r in results}['Q_T0']
    assert inputs['CO']['units'] == 'm3_per_s' and list(inputs['marks']['value']['value']) == \
        [0, 1, 0]
    # the obs_data parser takes the series input item, and a calibration never reads it
    assert _parse_obs(_read(toy['obs']))['input_items']['breaths']['data_type'] == 'series'


@pytest.mark.unit
def test_a_cellml_derivation_naming_a_series_is_refused(toy, tmp_path):
    doc = _series_toy(toy, tmp_path)
    doc['derivations'][0]['inputs']['CVP'] = {'input_item': 'breaths'}
    _write(toy['derivations'], doc)
    with pytest.raises(DerivationError, match="input 'CVP' \\(input_item 'breaths'\\) is a "
                                              "series, which a cellml derivation cannot read"):
        _evaluate(toy)


MODEL_VALUES_CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" name="m">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <component name="environment"><variable name="time" units="second" interface="public"/></component>
  <component name="parameters">
    <variable name="k" units="per_s" initial_value="3" interface="public"/>
  </component>
  <component name="lib">
    <variable name="k" units="per_s" interface="public"/>
    <variable name="q" units="per_s" interface="public"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><ci>q</ci><apply><plus/><ci>k</ci><ci>k</ci></apply></apply>
    </math>
  </component>
  <component name="C">
    <variable name="q" units="per_s" interface="public"/>
    <variable name="time" units="second" interface="public"/>
    <variable name="w" units="dimensionless" initial_value="1"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>time</ci></bvar><ci>w</ci></apply>
        <apply><minus/><ci>w</ci></apply></apply>
    </math>
  </component>
  <connection component_1="parameters" component_2="lib"><map_variables variable_1="k" variable_2="k"/></connection>
  <connection component_1="lib" component_2="C"><map_variables variable_1="q" variable_2="q"/></connection>
  <connection component_1="environment" component_2="C"><map_variables variable_1="time" variable_2="time"/></connection>
</model>
'''


@pytest.mark.unit
def test_model_values_reads_constants_through_connections_and_leaves_out_the_rest(tmp_path):
    '''C/q is connected to lib's computed q = 2 k (an ODE model); a state and a variable the
    model does not have are left out.'''
    from libcuflynx.derivations.cellml_method import model_values
    path = tmp_path / 'm.cellml'
    path.write_text(MODEL_VALUES_CELLML)
    assert model_values(str(path), {
        'C/q': [('parameters', 'q_C'), ('C', 'q')], 'k': [('parameters', 'k')],
        'C/w': [('C', 'w')], 'B/x': [('B', 'x')]}) == {
        'C/q': (6.0, 'per_s'), 'k': (3.0, 'per_s')}
