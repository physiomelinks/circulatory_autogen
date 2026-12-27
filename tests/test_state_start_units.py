'''A state started from a variable in other units starts from the converted value, on every
backend: x in mm with initial_value="L0", where L0 (mm) is connected to L = 0.002 metre, starts at
2, and at 3 once L is set to 0.003.'''

import shutil

import numpy as np
import pytest

from derivation_toy import SOLVERS

MATHML = 'xmlns="http://www.w3.org/1998/Math/MathML"'
UNITS = ('<units name="mm"><unit units="metre" prefix="milli"/></units>'
         '<units name="per_s"><unit units="second" exponent="-1"/></units>')
DECAY = ('<apply><eq/><apply><diff/><bvar><ci>time</ci></bvar><ci>x</ci></apply>'
         '<apply><minus/><apply><times/><ci>k</ci><ci>x</ci></apply></apply></apply>')
#: how else the cell uses L0: (extra variables, extra equations)
USES = {
    'only as a start': ('', ''),
    'in a computed constant': ('<variable name="dbl" units="mm"/>',
                               '<apply><eq/><ci>dbl</ci><apply><times/><cn cellml:units="dimensionless">'
                               '2</cn><ci>L0</ci></apply></apply>'),
    'in a rate': ('<variable name="w" units="mm" initial_value="0"/>',
                  '<apply><eq/><apply><diff/><bvar><ci>time</ci></bvar><ci>w</ci></apply>'
                  '<apply><minus/><ci>L0</ci><ci>w</ci></apply></apply>'),
}


def _model(extra_variables, extra_equations):
    def var(name, units, initial=None):
        return (f'<variable name="{name}" units="{units}" interface="public_and_private"'
                + ('' if initial is None else f' initial_value="{initial}"') + '/>')
    return ('<?xml version="1.0" encoding="UTF-8"?><model xmlns="http://www.cellml.org/cellml/2.0#" '
            f'xmlns:cellml="http://www.cellml.org/cellml/2.0#" name="m">{UNITS}'
            f'<component name="p">{var("L", "metre", 0.002)}</component>'
            f'<component name="c">{var("time", "second")}{var("k", "per_s", 1)}{var("L0", "mm")}'
            f'{var("x", "mm", "L0")}{extra_variables}<math {MATHML}>{DECAY}{extra_equations}</math>'
            '</component><connection component_1="p" component_2="c">'
            '<map_variables variable_1="L" variable_2="L0"/></connection></model>')


@pytest.mark.integration
@pytest.mark.parametrize('use', USES)
@pytest.mark.parametrize('backend', SOLVERS)
def test_a_start_in_other_units_is_converted(tmp_path, request, backend, use):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    if backend == 'libopencor':
        pytest.importorskip('libopencor')
    if backend.endswith('_batched') and shutil.which('cmake') is None:
        pytest.skip('cmake not found, which the batched C solvers need')
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = SOLVERS[backend]
    path = tmp_path / 'm.cellml'
    path.write_text(_model(*USES[use]))
    path = str(path)
    if model_type != 'cellml':
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=str(tmp_path), module_name='m',
                               casadi_compat=model_type == 'casadi_python',
                               aadc_compat=model_type == 'aadc_python').generate()
    helper = get_simulation_helper(path, solver, model_type=model_type, dt=0.01, sim_time=0.1,
                                   solver_info={'solver': solver, **solver_info})

    def x0():
        assert helper.run()
        return float(np.ravel(helper.get_results([['c/x']], flatten=True)[0])[0])

    assert x0() == pytest.approx(2.0, rel=1e-12)
    helper.reset_and_clear()
    helper.set_param_vals(['p/L'], [0.003])
    helper.reset_states()
    assert x0() == pytest.approx(3.0, rel=1e-12)


def test_only_a_start_in_other_units_is_rewritten():
    import libcellml as lc
    from libcuflynx.utilities.libcellml_helper_funcs import scale_state_starts
    model = lc.Parser(False).parseModel(_model('<variable name="y" units="mm" initial_value="L0"/>'
                                               '<variable name="z" units="per_s" initial_value="k"/>',
                                               ''))
    assert scale_state_starts(model) == ['c.x', 'c.y']
    c = model.component('c')
    assert (c.variable('x').initialValue(), c.variable('z').initialValue()) == ('x_start', 'k')
    assert c.variable('x_start').units().name() == 'mm'
