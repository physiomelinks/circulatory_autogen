"""MyokitHelper.get_results extracts each name once per call (operands shared by many obs_data items)."""
import numpy as np

from libcuflynx.solver_wrappers import get_simulation_helper

CELLML = """\
<?xml version='1.0' encoding='UTF-8'?>
<model name="shared" xmlns="http://www.cellml.org/cellml/1.1#" xmlns:cellml="http://www.cellml.org/cellml/1.1#">
  <units name="per_s"><unit units="second" exponent="-1"/></units>
  <component name="m">
    <variable name="t" units="second"/>
    <variable name="k" units="per_s" initial_value="2"/>
    <variable name="x" units="dimensionless" initial_value="1"/>
    <variable name="c" units="dimensionless"/>
    <math xmlns="http://www.w3.org/1998/Math/MathML">
      <apply><eq/><apply><diff/><bvar><ci>t</ci></bvar><ci>x</ci></apply><apply><times/><apply><minus/><ci>k</ci></apply><ci>x</ci></apply></apply>
      <apply><eq/><ci>c</ci><apply><power/><ci>k</ci><cn cellml:units="dimensionless">2</cn></apply></apply>
    </math>
  </component>
</model>
"""


def test_a_name_asked_for_many_times_is_extracted_once(tmp_path):
    path = tmp_path / 'shared.cellml'
    path.write_text(CELLML)
    helper = get_simulation_helper(model_path=str(path), solver='CVODE_myokit', model_type='cellml',
                                   dt=0.1, sim_time=1.0, pre_time=0.0)
    helper.run()
    calls = []
    extract = helper._extract
    helper._extract = lambda name: calls.append(name) or extract(name)
    names = [['m/c'], ['m/x'], ['m/c', 'm/x']] + [['m/c']] * 50
    results = helper.get_results(names)
    assert sorted(calls) == ['m/c', 'm/x']
    constant = np.full(len(helper.get_time()), 4.0)
    assert all(np.array_equal(row[0], constant) for row in [results[0]] + results[3:])
    np.testing.assert_allclose(results[1][0], np.exp(-2 * np.asarray(helper.get_time())), rtol=1e-5)
    np.testing.assert_array_equal(results[2][1], results[1][0])
