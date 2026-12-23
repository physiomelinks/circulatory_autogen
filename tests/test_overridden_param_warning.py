"""A calibration warns of a calibrated parameter that params_to_change sets in every
sub-experiment, since no run uses its calibrated value (#971)."""
import json
import warnings

import pytest

from libcuflynx.param_id.paramID import CVS0DParamID
from libcuflynx.protocol_runners.derived_series import always_overridden


@pytest.mark.unit
@pytest.mark.parametrize('names, rows, expected', [
    ('tank/k', [[1, 2], [3]], True),
    ('tank/k', [[1, 2], ['step']], True),           # a protocol trace is a value too
    ('tank/k', [[1, None], [3]], False),            # null: the calibrated value is used there
    ('tank_module/k', [[1, 2], [3]], True),
    ('tank.k', [[1, 2], [3]], True),
    ('tank/a', [[1, 2], [3]], False),
    (['tank/k', 'tank/a'], [[1, 2], [3]], False),   # a grouped entry still acts through tank/a
])
def test_when_a_calibrated_entry_is_never_used(names, rows, expected):
    assert always_overridden(names, {'params_to_change': {'tank/k': rows}}) is expected


@pytest.mark.unit
@pytest.mark.parametrize('protocol', [None, {}, {'params_to_change': None}])
def test_a_protocol_without_overrides_uses_every_entry(protocol):
    assert not always_overridden(['tank/k'], protocol)


CELLML = '''<?xml version="1.0" encoding="UTF-8"?>
<model xmlns="http://www.cellml.org/cellml/2.0#" xmlns:cellml="http://www.cellml.org/cellml/2.0#" name="decay">
 <units name="per_s"><unit units="second" exponent="-1"/></units>
 <component name="tank">
  <variable name="t" units="second"/>
  <variable name="k" units="per_s" initial_value="0.5"/>
  <variable name="u" units="per_s" initial_value="1"/>
  <variable name="x" units="dimensionless" initial_value="2"/>
  <math xmlns="http://www.w3.org/1998/Math/MathML">
   <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply>
    <apply><minus/><ci>u</ci><apply><times/><ci>k</ci><ci>x</ci></apply></apply></apply>
  </math></component></model>'''


@pytest.mark.integration
@pytest.mark.parametrize('k_rows, warned', [([[0.4, 0.9]], ['tank/k']), (None, [])])
def test_a_calibration_names_the_parameter_no_run_uses(tmp_path, k_rows, warned):
    (tmp_path / 'decay.cellml').write_text(CELLML)
    (tmp_path / 'params.json').write_text(json.dumps({'version': 1, 'params': [
        {'targets': [f'tank/{name}'], 'min': 0.05, 'max': 5, 'name_for_plotting': name,
         'prior': 'uniform'} for name in ('k', 'u')]}))
    (tmp_path / 'obs.json').write_text(json.dumps({
        'protocol_info': {'pre_times': [0.0], 'sim_times': [[1.0, 1.0]],
                          'params_to_change': {'tank/k': k_rows} if k_rows else {}},
        'data_items': [{'data_item_name': 'x_mean', 'data_type': 'constant',
                        'operation': 'mean', 'operands': ['tank/x'], 'unit': 'dimensionless',
                        'weight': 1.0, 'value': 2.0, 'std': 0.1, 'experiment_idx': 0,
                        'subexperiment_idx': 1}]}))
    param_id = CVS0DParamID(
        str(tmp_path / 'decay.cellml'), 'cellml', 'sp_minimize', False, 'decay',
        params_for_id_path=str(tmp_path / 'params.json'),
        param_id_obs_path=str(tmp_path / 'obs.json'), sim_time=None, pre_time=None,
        solver_info={'solver': 'CVODE_myokit', 'rtol': 1e-8, 'atol': 1e-10, 'MaximumStep': 0.01},
        dt=0.01, optimiser_options={'cost_convergence': 1e6}, DEBUG=True,
        param_id_output_dir=str(tmp_path), resources_dir=str(tmp_path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        param_id.run()
    named = [str(w.message).split(' is calibrated')[0] for w in caught
             if 'params_to_change sets it in every' in str(w.message)]
    assert named == warned
