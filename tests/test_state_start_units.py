'''A state started from a variable in other units starts from the converted value, on every
backend: x in mm with initial_value="L0", where L0 (mm) is connected to L = 0.002 metre, starts at
2, and at 3 once L is set to 0.003.'''

import json
import os
import shutil
import subprocess
import sys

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


#: where p and c sit: (extra components, encapsulation)
LAYOUTS = {
    'flat': ('', ''),
    'c inside p': ('', '<component_ref component="p"><component_ref component="c"/></component_ref>'),
    'p and c inside a parent': ('<component name="top"/>',
                                '<component_ref component="top"><component_ref component="p"/>'
                                '<component_ref component="c"/></component_ref>'),
}
#: a constant a (mm) started from L0 and used in a rate: w(0.1) = a (1 - exp(-0.1))
CONSTANT = ('<variable name="a" units="mm" initial_value="L0"/>'
            '<variable name="w" units="mm" initial_value="0"/>',
            '<apply><eq/><apply><diff/><bvar><ci>time</ci></bvar><ci>w</ci></apply>'
            '<apply><minus/><ci>a</ci><ci>w</ci></apply></apply>')


def _model(extra_variables, extra_equations, layout='flat'):
    components, encapsulation = LAYOUTS[layout]

    def var(name, units, initial=None):
        return (f'<variable name="{name}" units="{units}" interface="public_and_private"'
                + ('' if initial is None else f' initial_value="{initial}"') + '/>')
    return ('<?xml version="1.0" encoding="UTF-8"?><model xmlns="http://www.cellml.org/cellml/2.0#" '
            f'xmlns:cellml="http://www.cellml.org/cellml/2.0#" name="m">{UNITS}{components}'
            f'<component name="p">{var("L", "metre", 0.002)}</component>'
            f'<component name="c">{var("time", "second")}{var("k", "per_s", 1)}{var("L0", "mm")}'
            f'{var("x", "mm", "L0")}{extra_variables}<math {MATHML}>{DECAY}{extra_equations}</math>'
            '</component><connection component_1="p" component_2="c">'
            '<map_variables variable_1="L" variable_2="L0"/></connection>'
            + (f'<encapsulation>{encapsulation}</encapsulation>' if encapsulation else '') + '</model>')


def _skip_unavailable(request, backend):
    if backend == 'aadc':
        request.getfixturevalue('aadc_licensed')
    if backend == 'libopencor':
        pytest.importorskip('libopencor')
    if backend.endswith('_batched') and shutil.which('cmake') is None:
        pytest.skip('cmake not found, which the batched C solvers need')


def simulate(tmp_dir, backend, text, output, settings=()):
    """``output``'s first and last values as loaded, then after each ``(names, values)`` setting."""
    from libcuflynx.solver_wrappers import get_simulation_helper
    solver, model_type, solver_info = SOLVERS[backend]
    path = os.path.join(tmp_dir, 'm.cellml')
    with open(path, 'w') as f:
        f.write(text)
    if model_type != 'cellml':
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        path = PythonGenerator(path, output_dir=tmp_dir, module_name='m',
                               casadi_compat=model_type == 'casadi_python',
                               aadc_compat=model_type == 'aadc_python').generate()
    helper = get_simulation_helper(path, solver, model_type=model_type, dt=0.01, sim_time=0.1,
                                   solver_info={'solver': solver, **solver_info})
    values = []
    for names, vals in [((), ())] + list(settings):
        if names:
            helper.reset_and_clear()
            helper.set_param_vals(list(names), list(vals))
            helper.reset_states()
        assert helper.run()
        trace = np.ravel(helper.get_results([[output]], flatten=True)[0])
        values.append((float(trace[0]), float(trace[-1])))
    return values


CASES = [(use, 'flat') for use in USES] + [('only as a start', layout) for layout in LAYOUTS
                                            if layout != 'flat']


@pytest.mark.integration
@pytest.mark.parametrize('use, layout', CASES)
@pytest.mark.parametrize('backend', SOLVERS)
def test_a_start_in_other_units_is_converted(tmp_path, request, backend, use, layout):
    _skip_unavailable(request, backend)
    (loaded, _), (after_set, _) = simulate(str(tmp_path), backend, _model(*USES[use], layout), 'c/x',
                                           [(['p/L'], [0.003])])
    assert loaded == pytest.approx(2.0, rel=1e-12)
    assert after_set == pytest.approx(3.0, rel=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize('backend', SOLVERS)
def test_a_constant_started_in_other_units_still_generates_and_can_be_set(tmp_path, request,
                                                                          backend):
    """libCellML's generator loops for ever on a constant started from a computed constant, so the
    model runs in a subprocess that a hang fails by its time limit."""
    _skip_unavailable(request, backend)
    (tmp_path / 'm.txt').write_text(_model(*CONSTANT))
    # CVODE_myokit refuses to set a constant started from another variable
    settings = [] if backend == 'myokit' else [(['c/a'], [7.0])]
    code = ('import json, sys; from test_state_start_units import simulate; '
            'd = sys.argv[1]; print(json.dumps(simulate(d, sys.argv[2], '
            f'open(d + "/m.txt").read(), "c/w", {settings!r})))')
    from libcuflynx.utilities.mpi_utils import launcher_environment
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path), backend],
                            cwd=os.path.dirname(__file__), capture_output=True, text=True,
                            timeout=120, env=launcher_environment(os.environ))
    assert result.returncode == 0, result.stderr[-2000:]
    values = json.loads(result.stdout.strip().splitlines()[-1])
    if settings:
        assert values[1][1] == pytest.approx(7.0 * (1 - np.exp(-0.1)), rel=2e-3)


def test_only_a_state_started_in_other_units_is_rewritten():
    import libcellml as lc
    from libcuflynx.utilities.libcellml_helper_funcs import scale_state_starts
    model = lc.Parser(False).parseModel(_model('<variable name="y" units="mm" initial_value="L0"/>'
                                               '<variable name="z" units="per_s" initial_value="k"/>',
                                               ''))
    assert scale_state_starts(model) == ['c.x']
    c = model.component('c')
    assert [c.variable(n).initialValue() for n in 'xyz'] == ['x_start', 'L0', 'k']
    assert c.variable('x_start').units().name() == 'mm'


def test_a_state_in_a_nested_component_is_rewritten():
    import libcellml as lc
    from libcuflynx.utilities.libcellml_helper_funcs import scale_state_starts
    model = lc.Parser(False).parseModel(_model('', '', 'p and c inside a parent'))
    assert scale_state_starts(model) == ['c.x']


def _model_ode_elsewhere():
    """x (mm) starts from L0 in c, and its ODE is in d, connected to c."""
    model = _model('', '')
    model = model.replace(f'<math {MATHML}>{DECAY}</math>', '')
    d = ('<component name="d"><variable name="time" units="second" interface="public_and_private"/>'
         '<variable name="k" units="per_s" initial_value="1"/>'
         '<variable name="x" units="mm" interface="public_and_private"/>'
         f'<math {MATHML}>{DECAY}</math></component>'
         '<connection component_1="c" component_2="d"><map_variables variable_1="time" '
         'variable_2="time"/><map_variables variable_1="x" variable_2="x"/></connection>')
    return model.replace('</model>', d + '</model>')


def test_a_state_whose_ode_is_in_another_component_is_rewritten():
    import libcellml as lc
    from libcuflynx.utilities.libcellml_helper_funcs import scale_state_starts
    model = lc.Parser(False).parseModel(_model_ode_elsewhere())
    assert scale_state_starts(model) == ['c.x']


# CVODE_myokit refuses a state started in one component and differentiated in another, and the
# batched C solvers don't move such a start when L is set (#1166)
@pytest.mark.integration
@pytest.mark.parametrize('backend', [b for b in SOLVERS
                                     if b != 'myokit' and not b.endswith('_batched')])
def test_a_start_in_other_units_is_converted_when_the_ode_is_elsewhere(tmp_path, request, backend):
    _skip_unavailable(request, backend)
    (loaded, _), (after_set, _) = simulate(str(tmp_path), backend, _model_ode_elsewhere(), 'd/x',
                                           [(['p/L'], [0.003])])
    assert loaded == pytest.approx(2.0, rel=1e-12)
    assert after_set == pytest.approx(3.0, rel=1e-12)


@pytest.mark.parametrize('declare, math', [
    ('xmlns:cmeta="http://www.cellml.org/metadata/1.0#"', f'<math {MATHML} cmeta:id="m1">'),
    ('xmlns:mml="http://www.w3.org/1998/Math/MathML"', '<mml:math>')])
def test_maths_using_a_prefix_declared_on_the_model_is_left_alone(declare, math):
    """Such maths cannot be parsed on its own, so its states are not rewritten (#1166)."""
    import libcellml as lc
    from libcuflynx.utilities.libcellml_helper_funcs import scale_state_starts
    text = _model('', '').replace('name="m">', f'{declare} name="m">')
    if math.startswith('<mml:'):
        text = text.replace(f'<math {MATHML}>{DECAY}</math>',
                            '<mml:math>' + DECAY.replace('<', '<mml:').replace('<mml:/', '</mml:')
                            + '</mml:math>')
    else:
        text = text.replace(f'<math {MATHML}>', math)
    model = lc.Parser(False).parseModel(text)
    assert model.component('c').math()
    assert scale_state_starts(model) == []


@pytest.mark.unit
def test_a_model_that_did_not_flatten_keeps_libcellmls_error(tmp_path, capfd):
    """Undeclared units: flattening gives no model, and the generator shows libCellML's cause."""
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    from libcuflynx.utilities.libcellml_helper_funcs import scale_state_starts
    assert scale_state_starts(None) == []
    path = os.path.join(os.path.dirname(__file__), 'test_inputs', 'derivations', 'derivations',
                        'state_with_undeclared_units.cellml')
    with pytest.raises(ValueError, match='not a valid ODE model'):
        PythonGenerator(path, output_dir=str(tmp_path), module_name='m').generate()
    assert 'The model is null' in capfd.readouterr().out
