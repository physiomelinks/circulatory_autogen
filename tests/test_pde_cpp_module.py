'''PDE modules (``module_format: pde``) in the C++ generator.

The fixture (tests/data/pde_coupling) is a tank -> tube -> tank model: a draining CellML tank
sets the tube's inlet concentration (an in port, the tube's dirichlet start value), the solute is
carried along the tube (tube_transport_pde.json: advection, diffusion, decay; upwind finite
differences), and the tube's outlet concentration (an out port at x = L) feeds a second tank. The
generated C++ model must give the same solution as scipy on the same discretised system.

The relay (also in tests/data/pde_coupling) is two FitzHugh-Nagumo fibres (relay_fibre_pde.json,
each node's membrane the CellML fhn_rest_membrane) joined by a CellML kinetic synapse: fibre A is
stimulated, its tip's V reaches the synapse through an out port delayed by the release delay
d_rel, and the synapse's open fraction r is fibre B's in port r_syn, a conductance on B's first
SYN_LEN. Its reference is scipy on the same discretisation, with the membrane written in SymPy:
fibre A alone, then the synapse and fibre B driven by A's tip at t - d_rel.'''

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


def _generate(tmp_path, modules=MODULES, prefix=PREFIX, **extra):
    from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
    resources = tmp_path / 'resources'
    shutil.copytree(os.path.join(DATA, 'resources'), resources, dirs_exist_ok=True)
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
    '''The inlet node's value is the in port c_in: the states start at the next node.'''
    system = FiniteDifference.from_spacing(load_pde_definition(DEFINITION), 0.25,
                                           schemes=UPWIND).discretise()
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


def _rename_c_out(entry):
    entry['exit_ports'][0]['variables'] = ['c_end']
    entry['variables_and_units'][1][0] = 'c_end'


@pytest.mark.parametrize('change, message', [
    (_rename_c_out, "'c_end' is not a port of"),
    (lambda e: e['variables_and_units'].append(['h', 'metre', 'access', 'constant']),
     "'h', which is neither a port nor a parameter"),
    (lambda e: e['variables_and_units'][2].__setitem__(3, 'variable'), "'v' is listed as 'variable'"),
    (lambda e: e['pde'].update(method='spectral'), 'pde.method is one of finite_difference'),
])
def test_a_bad_pde_module_config_is_reported(tmp_path, change, message):
    with pytest.raises(CAInputError, match=message):
        _generate(tmp_path, modules=_modules_with(tmp_path, change))


# ---------------------------------------------------------------------------------------------
# the generated model against scipy
# ---------------------------------------------------------------------------------------------

def _reference(times):
    '''The same model in scipy: both tanks' ODEs and the tube's rates, c_in the source tank and
    the sink fed by the tube's last node (x = L).'''
    from scipy.integrate import solve_ivp
    pde = load_pde_definition(DEFINITION)
    system = FiniteDifference.from_spacing(pde, 0.025, schemes=UPWIND).discretise()
    params = dict(zip(system.parameters, system.defaults))
    params.update({pde.symbols['v']: 1.0, pde.symbols['D']: 0.01})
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
    # the out port c_out is the tube's last node, written as a variable
    np.testing.assert_allclose(v[:, cv['tube/c_out']], ref[:, -1], atol=1e-6)
    assert ref[-1, 1] > 0.05  # the pulse reached the sink


def test_a_pde_model_solves_with_klu_and_its_in_port_rows_reach_the_cellml_columns(tmp_path):
    code = (_generate(tmp_path) / 'model0d.cpp').read_text()
    assert 'SUNLinSol_KLU(y, matrix, context)' in code and 'CVodeSetJacFn(solver, cvodeJac)' in code
    # the tube's in port (the source tank's concentration) enters its first node's rate only
    rows = re.search(r'inPortRows\[\] = \{ ([^}]*) \}', code).group(1)
    assert rows == '0, 0'  # row 0, then the arrays' closing 0


FHN = dict(k=1.0, alpha=0.1, gamma=0.5)  # fhn_rest_membrane.cellml's constants


def _fibre(values):
    '''One relay fibre in scipy: (state names, rates(t, y, r_syn), size), y its V states then
    each node's membrane w.'''
    pde = load_pde_definition(RELAY_DEFINITION)
    system = FiniteDifference.from_spacing(pde, 0.1).discretise()
    params = dict(zip(system.parameters, system.defaults))
    params.update({pde.symbols[k]: v for k, v in values.items()})
    ws, ion, w_rates = [], {}, []
    for m in system.membrane_nodes:
        w = sp.Symbol(f'w_{m.node}')
        V, eps = m.inputs['membrane/V'], m.inputs['membrane/eps']
        ws.append(w)
        ion[m.outputs['I_ion']] = -FHN['k'] * V * (1 - V) * (V - FHN['alpha']) + w
        w_rates.append((eps * (V - FHN['gamma'] * w)).xreplace(params))
    rates = [e.xreplace(ion).xreplace(params) for e in system.rates] + w_rates
    heaviside = {'Heaviside': lambda x, h=0.5: np.heaviside(x, h)}
    f = sp.lambdify((T, system.states + ws, sp.Symbol('r_syn', real=True)), rates,
                    modules=[heaviside, 'numpy'])
    names = [str(s) for s in system.states] + [f'membrane/w__fibre_{m.node}'
                                               for m in system.membrane_nodes]
    return names, f, len(names)


def _relay_reference(times, d_rel=1.0):
    from scipy.integrate import solve_ivp
    names, fa, n = _fibre({'STIM_AMP': 1.0})
    a = solve_ivp(lambda t, y: fa(t, y, 0.0), (0, times[-1]), np.zeros(n), method='BDF',
                  rtol=1e-10, atol=1e-12, dense_output=True)
    tip = names.index('V__fibre_100')
    _, fb, _ = _fibre({'SYN_G': 1.0})

    def synapse_and_b(t, y):  # the synapse module's constants, from relay_parameters.json
        transmitter = 1 / (1 + np.exp((0.5 - a.sol(max(t - d_rel, 0.0))[tip]) / 0.05))
        return np.concatenate([[2.0 * transmitter * (1 - y[0]) - 0.5 * y[0]], fb(t, y[1:], y[0])])
    b = solve_ivp(synapse_and_b, (0, times[-1]), np.zeros(n + 1), method='BDF', t_eval=times,
                  rtol=1e-10, atol=1e-12, max_step=0.05)
    assert a.success and b.success
    return names, a.sol(times).T, b.y.T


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
    # the delayed out port is interpolated linearly between steps: 8e-5 at dt_solver 0.1
    assert np.max(np.abs(got_b - ref_b)) < 2e-6
    # the pulse crossed both fibres, and the out port is A's tip delayed by d_rel = 1
    tip_a, tip_b = s[:, cs['fibre_A/V__fibre_100']], s[:, cs['fibre_B/V__fibre_100']]
    assert _first_crossing(t, tip_a) < _first_crossing(t, tip_b) < RELAY_END
    late = t >= 1.0
    np.testing.assert_allclose(v[late, cv['fibre_A/V_tip']], np.interp(t[late] - 1.0, t, tip_a),
                               atol=5e-3)
