'''PDE modules (``module_format: pde``) in the C++ generator.

The fixture (tests/data/pde_coupling) is a tank -> tube -> tank model: a draining CellML tank
sets the tube's inlet concentration (the parameter c_in, a boundary_condition on the tube's in port
and its dirichlet start value), the solute is carried along the tube (tube_transport_pde.json:
advection, diffusion, decay; upwind finite differences), and the tube's outlet concentration (the
point value c_out at x = L) feeds a second tank. The generated C++ model must give the same
solution as scipy on the same discretised system.

The relay (also in tests/data/pde_coupling) is two FitzHugh-Nagumo fibres (relay_fibre_pde.json,
each node's membrane the CellML fhn_rest_membrane) joined by a CellML kinetic synapse. A 0D CellML
stim_pulse sets fibre A's parameter I_stim, a local term on its first L_stim; A's tip V (the point
value V_tip) drives the synapse; the synapse's open fraction r sets fibre B's parameter r_syn,
read by the membrane synapse_current on B's first L_syn (I_syn = g_syn r_syn (V - E_syn)). Its
reference is scipy on the same discretisation, with the membranes written in SymPy.'''

import csv
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
import sympy as sp

from libcuflynx.errors import CAInputError
from libcuflynx.pde import load_pde_definition
from libcuflynx.pde.definition import T
from libcuflynx.pde.fd import FiniteDifference

from _module_library import module_sources
from test_external_coupling import _build, _load

DATA = os.path.join(os.path.dirname(__file__), 'data', 'pde_coupling')
MODULES = os.path.join(DATA, 'modules')
DEFINITION = os.path.join(MODULES, 'tube_transport_pde.json')
PREFIX = 'tank_tube_tank'
RELAY_DEFINITION = os.path.join(MODULES, 'relay_fibre_pde.json')
RELAY_END = 45.0
T_END = 2.0
UPWIND = {'c:1': {'offsets': [-1, 0]}}
# the definitions carry no values: a PDE module takes them from the parameters files (the tube's
# from tank_tube_tank_parameters.json, the fibres' from their default parameterisation)
TUBE_VALUES = dict(v=1.0, D=0.01, k=0.5, L=1.0, c_in=0.0)
RELAY_VALUES = {k: v['value'] for k, v in json.loads(open(os.path.join(
    MODULES, 'parameterisations', 'relay_fibre', 'relay_fibre_parameters.json')).read()).items()
    if isinstance(v, dict) and 'value' in v}


def _tube():
    return load_pde_definition(DEFINITION).with_values(TUBE_VALUES)


def _generate(tmp_path, modules=MODULES, prefix=PREFIX, parameters=None, array=None, records=None,
              **extra):
    '''Generate the model; ``parameters`` edits its parameters file (a dict) and ``array`` its
    module array (the text) first; ``records`` edits the array read as JSON records (a list),
    which replaces the CSV.'''
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    resources = tmp_path / 'resources'
    shutil.copytree(os.path.join(DATA, 'resources'), resources, dirs_exist_ok=True)
    if parameters:
        path = resources / f'{prefix}_parameters.json'
        doc = json.loads(path.read_text())
        parameters(doc)
        path.write_text(json.dumps(doc))
    if array:
        path = resources / f'{prefix}_module_array.csv'
        path.write_text(array(path.read_text()))
    if records:
        path = resources / f'{prefix}_module_array.csv'
        rows = [{k: v.split() if k.endswith('instances') else v for k, v in row.items() if v}
                for row in csv.DictReader(path.read_text().splitlines())]
        records(rows)
        path.unlink()
        path.with_suffix('.json').write_text(json.dumps(rows))
    inp = dict(file_prefix=prefix, input_param_file=f'{prefix}_parameters.json', model_type='cpp',
               resources_dir=str(resources), generated_models_dir=str(tmp_path / 'gen'), pre_time=0.0,
               sim_time=T_END, dt=0.01, DEBUG=False, couple_to_1d=False,
               external_modules_dir=[str(modules)],
               solver_info={'solver': 'CVODE', 'dt_solver': 1e-2, 'MaximumNumberOfSteps': 50000,
                            'rtol': 1e-9, 'atol': 1e-12})
    inp.update(extra)
    assert generate_with_new_architecture(False, inp)
    return tmp_path / 'gen' / prefix


def _modules_with(tmp_path, change):
    '''A copy of the fixture's modules whose transport_tube config entry ``change`` edits.'''
    modules = tmp_path / 'modules'
    shutil.copytree(MODULES, modules)
    path = modules / 'pde_coupling_modules_config.json'
    entries = json.loads(path.read_text())
    change(next(e for e in entries if e['module_type'] == 'transport_tube'))
    path.write_text(json.dumps(entries))
    return modules


# ---------------------------------------------------------------------------------------------
# discretisation and configuration
# ---------------------------------------------------------------------------------------------

def test_an_in_port_dirichlet_end_is_not_a_state():
    '''The inlet node's value is the in variable c_in: the states start at the next node.'''
    system = FiniteDifference.from_cells(_tube(), 4, schemes=UPWIND).discretise(
        in_variables=['c_in'])
    assert [str(s) for s in system.states] == [f'c__tube_{i}' for i in range(1, 5)]
    assert sp.Symbol('c_in', real=True) not in system.states
    assert any(r.has(sp.Symbol('c_in', real=True)) for r in system.rates)


def test_a_pde_definition_is_not_read_as_a_module_config():
    sources = module_sources(external_modules_dir=[MODULES], module_library_dirs=None)
    assert [os.path.basename(p) for p in sources.config_files] == ['pde_coupling_modules_config.json']
    assert 'transport_tube' in {key[0] for key in sources.component_registry()}


def test_pde_modules_are_refused_outside_cpp(tmp_path):
    with pytest.raises(CAInputError, match='only generated for model_type: cpp.*"tube"'):
        _generate(tmp_path, model_type='cellml', solver_info={'solver': 'CVODE_myokit'})


def _drop(name):
    def change(entry):
        entry['variables_and_units'] = [e for e in entry['variables_and_units'] if e[0] != name]
    return change


def _rename_c_out(entry):
    entry['exit_ports'][0]['variables'] = ['c_end']
    entry['variables_and_units'][1][0] = 'c_end'


def _relay_modules_with(tmp_path, change):
    '''A copy of the fixture's modules whose relay_fibre config entries ``change`` edits.'''
    modules = tmp_path / 'modules'
    shutil.copytree(MODULES, modules)
    path = modules / 'pde_coupling_modules_config.json'
    entries = json.loads(path.read_text())
    for entry in entries:
        if entry['module_type'] == 'relay_fibre':
            change(entry)
    path.write_text(json.dumps(entries))
    path = modules / 'relay_fibre_pde.json'  # its membrane's CellML path is relative to MODULES
    doc = json.loads(path.read_text())
    for membrane in doc['membranes']:
        membrane['cellml'] = os.path.normpath(os.path.join(MODULES, membrane['cellml']))
    path.write_text(json.dumps(doc))
    return modules


@pytest.mark.parametrize('change, message', [
    (lambda e: e['pde'].update(dx=0.1), r'pde.dx is replaced by pde.nx, the number of cells'),
    (lambda e: e['pde'].update(nx=1), r'pde.nx is the number of cells along each domain, 2 or more'),
    (lambda e: e['pde'].update(nx={'cable': 10}), r'for fibre; not \{'),
])
def test_a_bad_pde_cell_count_is_reported(tmp_path, change, message):
    with pytest.raises(CAInputError, match=message):
        _generate(tmp_path, modules=_relay_modules_with(tmp_path, change), prefix='relay',
                  sim_time=RELAY_END, dt=0.1)


def test_a_records_own_pde_block_sets_its_cell_count(tmp_path):
    '''fibre_A's record gives nx 50 over its type's 100; fibre_B keeps 100.'''
    def records(rows):
        next(r for r in rows if r['name'] == 'fibre_A')['pde'] = {'nx': 50}
    model = _generate(tmp_path, prefix='relay', sim_time=RELAY_END, dt=0.1, records=records)
    code = (model / 'model0d.cpp').read_text()
    assert '"fibre_A/V__fibre_50"' in code and '"fibre_A/V__fibre_51"' not in code
    assert '"fibre_B/V__fibre_100"' in code


@pytest.mark.parametrize('change, message', [
    (_rename_c_out, "lists 'c_end', which is neither a parameter nor a point value of"),
    (lambda e: e['variables_and_units'].append(['h', 'metre', 'access', 'constant']),
     "'h', which is neither a parameter nor a point value"),
    (lambda e: e['variables_and_units'][2].__setitem__(3, 'variable'),
     "parameter 'v' is listed as 'variable'"),
    (lambda e: e['pde'].update(method='spectral'), 'pde.method is one of finite_difference'),
    # a module sets a parameter through a port only when it is a boundary_condition
    (lambda e: e['variables_and_units'][0].__setitem__(3, 'constant'),
     "port variable 'c_in' is a parameter listed as 'constant'"),
    (lambda e: e['exit_ports'][0]['variables'].append('c_extra'),
     'the port variable c_extra is not a variable for vessel type: transport_tube'),
])
def test_a_bad_pde_module_config_is_reported(tmp_path, change, message):
    with pytest.raises(CAInputError, match=message):
        _generate(tmp_path, modules=_modules_with(tmp_path, change))


def test_every_pde_parameter_must_be_listed(tmp_path):
    '''A parameter has no value in the definition, so the config must list it.'''
    with pytest.raises(CAInputError, match='variables_and_units does not list k of .*List every'):
        _generate(tmp_path, modules=_modules_with(tmp_path, _drop('k')),
                  parameters=lambda doc: doc['tube'].pop('k'))


def test_a_pde_parameter_without_a_value_is_reported_as_missing(tmp_path):
    '''A listed parameter the parameters file does not give is CA's usual missing parameter of
    a C++ model.'''
    with pytest.raises(Exception, match="'L_tube' .* invalid initial value 'EMPTY_MUST_BE_FILLED'"):
        _generate(tmp_path, parameters=lambda doc: doc['tube'].pop('L'))


def test_a_definition_used_on_its_own_needs_values():
    with pytest.raises(CAInputError, match='v, D, k, L, c_in has no value'):
        FiniteDifference.from_cells(load_pde_definition(DEFINITION), 4)
    with pytest.raises(CAInputError, match='h is not a parameter'):
        load_pde_definition(DEFINITION).with_values({'h': 1.0})


# ---------------------------------------------------------------------------------------------
# the generated model against scipy
# ---------------------------------------------------------------------------------------------

def _reference(times):
    '''The same model in scipy: both tanks' ODEs and the tube's rates, c_in the source tank and
    the sink fed by the tube's last node (x = L).'''
    from scipy.integrate import solve_ivp
    system = FiniteDifference.from_cells(_tube(), 40, schemes=UPWIND).discretise(
        in_variables=['c_in'])
    params = dict(zip(system.parameters, system.defaults))
    source, sink = sp.symbols('source sink')
    c_in = sp.Symbol('c_in', real=True)
    tube = [r.xreplace(params).xreplace({c_in: source}) for r in system.rates]
    rates = sp.lambdify([source, sink] + system.states,
                        [-source / 0.3, (system.states[-1] - sink) / 0.5] + tube)
    y0 = [1.0, 0.0] + [0.0] * len(system.states)
    ref = solve_ivp(lambda t, y: rates(*y), (0, T_END), y0, method='BDF', t_eval=times,
                    rtol=1e-10, atol=1e-13)
    assert ref.success
    return [str(s) for s in system.states], ref.y.T


def _run(tmp, prefix=PREFIX, **extra):
    model_dir = _generate(tmp, prefix=prefix, **extra)
    _build(model_dir)
    out = tmp / 'out'
    run = subprocess.run([str(model_dir / 'build' / 'main0d'), '-outDir', str(out)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return _load(out / 'sol0D_states.txt'), _load(out / 'sol0D_variables.txt')


@pytest.fixture(scope='module')
def tank_tube_tank_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp('tank_tube_tank'))


def test_the_generated_model_matches_scipy(tank_tube_tank_run):
    (cs, s), (cv, v) = tank_tube_tank_run
    names, ref = _reference(s[:, 0])
    got = np.column_stack([s[:, cs['source/C']], s[:, cs['sink/C']]]
                          + [s[:, cs[f'tube/{n}']] for n in names])
    assert len(names) == 40
    assert np.max(np.abs(got - ref)) < 1e-6, np.max(np.abs(got - ref), axis=0)
    # the point value c_out is the tube's last node, written as a variable
    np.testing.assert_allclose(v[:, cv['tube/c_out']], ref[:, -1], atol=1e-6)
    assert ref[-1, 1] > 0.05  # the pulse reached the sink


def test_a_pde_model_solves_with_klu_and_its_in_variable_rows_reach_the_cellml_columns(tmp_path):
    code = (_generate(tmp_path) / 'model0d.cpp').read_text()
    assert 'SUNLinSol_KLU(y, matrix, context)' in code and 'CVodeSetJacFn(solver, cvodeJac)' in code
    # the tube's c_in (the source tank's concentration) enters its first node's rate only
    rows = re.search(r'inVariableRows\[\] = \{ ([^}]*) \}', code).group(1)
    assert rows == '0, 0'  # row 0, then the arrays' closing 0


def test_pde_values_come_from_the_parameters_file_and_the_default_parameterisation(tmp_path):
    '''Fibre B's I_stim is a boundary_condition connected to nothing, so it is a parameter, as an
    unconnected CellML boundary_condition is: here 0.3 from the model's parameters file. Its other
    values (L) come from the fibre's default parameterisation; fibre A's I_stim is set by the
    stimulus module and fibre B's r_syn by the synapse.'''
    model = _generate(tmp_path, prefix='relay', sim_time=RELAY_END, parameters=lambda doc: doc[
        'fibre_B'].__setitem__('I_stim', {'value': 0.3, 'units': 'dimensionless'}))
    parameters = (model / 'relay_parameters.cellml').read_text()
    assert re.search(r'initial_value="0.3" name="I_stim_fibre_B"', parameters)
    assert re.search(r'initial_value="10.0" name="L_fibre_A"', parameters)
    assert 'I_stim_fibre_A' not in parameters and 'r_syn_fibre_B' not in parameters
    code = (model / 'model0d.cpp').read_text()
    assert 'pde1.inp[1] = v[V_parameters_i_stim_fibre_b];' in code
    # a constant in variable adds no Jacobian entries in the CellML columns: only the connected
    # ones do (A's I_stim, B's r_syn)
    assert code.count('static const int inVariableRows[]') == 2


FHN = dict(k=1.0, alpha=0.1, gamma=0.5)  # fhn_rest_membrane.cellml's constants
SYNAPSE = dict(alpha=2.0, beta=0.5, V_th=0.5, sigma=0.05)  # from relay_parameters.json
STIM = dict(I_stim_amp=1.0, t_stim_end=2.0)


def _fibre(values):
    '''One relay fibre in scipy: (state names, rates(t, y, I_stim, r_syn), size), y its V states
    then each node's fhn membrane w.'''
    pde = load_pde_definition(RELAY_DEFINITION).with_values({**RELAY_VALUES, **values})
    system = FiniteDifference.from_cells(pde, 100).discretise(in_variables=['I_stim', 'r_syn'])
    params = dict(zip(system.parameters, system.defaults))
    I_stim, r_syn = (s for s, _ in system.in_variables)
    ws, closed, w_rates = [], {}, []
    for m in system.membrane_nodes:
        if m.membrane.name == 'synapse':
            i = m.inputs
            closed[m.outputs['I_syn']] = (i['synapse_current/g_syn'] * i['synapse_current/r_syn']
                                          * (i['synapse_current/V'] - i['synapse_current/E_syn']))
            continue
        w = sp.Symbol(f'w_{m.node}')
        V, eps = m.inputs['membrane/V'], m.inputs['membrane/eps']
        ws.append(w)
        closed[m.outputs['I_ion']] = -FHN['k'] * V * (1 - V) * (V - FHN['alpha']) + w
        w_rates.append((eps * (V - FHN['gamma'] * w)).xreplace(params))
    rates = [e.xreplace(closed).xreplace(params) for e in system.rates] + w_rates
    f = sp.lambdify((T, system.states + ws, I_stim, r_syn), rates, 'numpy')
    names = [str(s) for s in system.states] + [f'membrane/w__fibre_{m.node}'
                                               for m in system.membrane_nodes
                                               if m.membrane.name == 'fhn']
    return names, f, len(names), system


def _relay_reference(times):
    '''Fibre A, the synapse and fibre B together: A stimulated by the pulse, B through r.'''
    from scipy.integrate import solve_ivp
    names, fa, n, _ = _fibre({})
    _, fb, _, _ = _fibre({'g_syn': 1.0})
    tip = names.index('V__fibre_100')

    def relay(t, y):
        a, r, b = y[:n], y[n], y[n + 1:]
        stim = STIM['I_stim_amp'] if t < STIM['t_stim_end'] else 0.0
        transmitter = 1 / (1 + np.exp((SYNAPSE['V_th'] - a[tip]) / SYNAPSE['sigma']))
        dr = SYNAPSE['alpha'] * transmitter * (1 - r) - SYNAPSE['beta'] * r
        return np.concatenate([fa(t, a, stim, 0.0), [dr], fb(t, b, 0.0, r)])
    pieces, y = [], np.zeros(2 * n + 1)
    for span in ((0.0, STIM['t_stim_end']), (STIM['t_stim_end'], times[-1])):  # restart as the pulse ends
        sol = solve_ivp(relay, span, y, method='BDF', rtol=1e-10, atol=1e-12, max_step=0.05,
                        dense_output=True)
        assert sol.success
        pieces.append(sol.sol)
        y = sol.y[:, -1]
    ref = np.array([pieces[int(t > STIM['t_stim_end'])](t) for t in times])
    return names, ref[:, :n], ref[:, n:]


def _first_crossing(t, y, level=0.5):
    return t[np.argmax(y > level)] if np.any(y > level) else None


def test_the_relay_matches_scipy(tmp_path):
    (cs, s), (cv, v) = _run(tmp_path, prefix='relay', sim_time=RELAY_END, dt=0.1,
                           solver_info={'solver': 'CVODE', 'dt_solver': 0.02,
                                        'MaximumNumberOfSteps': 50000, 'rtol': 1e-8, 'atol': 1e-10})
    t = s[:, 0]
    names, ref_a, ref_b = _relay_reference(t)
    got_a = np.column_stack([s[:, cs[f'fibre_A/{n}']] for n in names])
    got_b = np.column_stack([s[:, cs['synapse/r']]] + [s[:, cs[f'fibre_B/{n}']] for n in names])
    assert np.max(np.abs(got_a - ref_a)) < 2e-6
    assert np.max(np.abs(got_b - ref_b)) < 2e-6
    # the pulse crossed both fibres, and the point value is A's tip
    tip_a, tip_b = s[:, cs['fibre_A/V__fibre_100']], s[:, cs['fibre_B/V__fibre_100']]
    assert _first_crossing(t, tip_a) < _first_crossing(t, tip_b) < RELAY_END
    np.testing.assert_allclose(v[:, cv['fibre_A/V_tip']], tip_a, atol=1e-6)
