'''Whole runs through the C interface (model0d_capi: cf_set_constant, cf_set_initial_states,
cf_set_tolerances, cf_run) of a generated cpp model with PDE modules, for calibration.

The model is the relay of tests/test_pde_cpp_module.py (two FitzHugh-Nagumo fibres joined by a
kinetic synapse). Constants and initial states set at run time must give what a model
regenerated with those values gives; runs on one handle are independent. The delayed relay's
synapse reads fibre A's tip V (a PDE point value) delay ago, and its r starts at the constant r_0:
both set at run time.'''

import ctypes
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from test_external_coupling import _build, _load
from test_pde_cpp_module import MODULES, RELAY_END, _first_crossing, _generate

pytestmark = [pytest.mark.integration, pytest.mark.slow]

SOLVER = {'solver': 'CVODE', 'dt_solver': 0.02, 'MaximumNumberOfSteps': 50000, 'rtol': 1e-8, 'atol': 1e-10}
TIMES = np.arange(0.0, RELAY_END + 1e-9, 0.1)
WATCH = ['synapse/r', 'fibre_A/V__fibre_100', 'fibre_B/V__fibre_100']
CHANGED = {'fibre_A/D': 0.8, 'fibre_A/eps': 0.012, 'synapse/alpha': 3.0, 'fibre_B/g_syn': 0.6}


class Capi:
    '''The C interface of a built model, through ctypes.'''

    def __init__(self, model_dir):
        build = subprocess.run(['cmake', '--build', str(model_dir / 'build'), '--target', 'model0d_capi'],
                               capture_output=True, text=True)
        assert build.returncode == 0 and 'warning' not in build.stdout.lower(), build.stdout + build.stderr
        lib = self.lib = ctypes.CDLL(str(model_dir / 'build' / 'libmodel0d_capi.so'))
        c = ctypes
        for name, args, res in [
                ('cf_api_version', [], c.c_int), ('cf_last_error', [], c.c_char_p),
                ('cf_create', [c.c_char_p], c.c_void_p), ('cf_destroy', [c.c_void_p], None),
                ('cf_n_states', [], c.c_int), ('cf_state_name', [c.c_int], c.c_char_p),
                ('cf_state_index', [c.c_char_p], c.c_int), ('cf_n_constants', [], c.c_int),
                ('cf_constant_name', [c.c_int], c.c_char_p), ('cf_constant_index', [c.c_char_p], c.c_int),
                ('cf_constant_settable', [c.c_int], c.c_int),
                ('cf_set_constant', [c.c_void_p, c.c_int, c.c_double], c.c_int),
                ('cf_get_constant', [c.c_void_p, c.c_int], c.c_double),
                ('cf_default_states', [c.c_void_p, c.c_void_p, c.c_int], c.c_int),
                ('cf_set_initial_states', [c.c_void_p, c.c_void_p, c.c_int], c.c_int),
                ('cf_set_tolerances', [c.c_void_p, c.c_double, c.c_double, c.c_double, c.c_long], c.c_int),
                ('cf_run', [c.c_void_p, c.c_double, c.c_void_p, c.c_int, c.c_void_p, c.c_int, c.c_void_p],
                 c.c_int)]:
            getattr(lib, name).argtypes, getattr(lib, name).restype = args, res
        assert lib.cf_api_version() == 2
        self.h = lib.cf_create(b'')
        assert self.h, lib.cf_last_error()
        self.n = lib.cf_n_states()
        self.states = [lib.cf_state_name(i).decode() for i in range(self.n)]
        self.constants = [lib.cf_constant_name(i).decode() for i in range(lib.cf_n_constants())]

    def error(self):
        return self.lib.cf_last_error().decode()

    def set(self, **values):
        for name, value in values.items():
            flag = self.lib.cf_set_constant(self.h, self.lib.cf_constant_index(name.encode()), value)
            assert flag == 0, self.error()

    def defaults(self):
        y = np.zeros(self.n)
        assert self.lib.cf_default_states(self.h, y.ctypes.data, self.n) == 0, self.error()
        return y

    def start_from(self, y):
        y = np.ascontiguousarray(y, dtype=float)
        assert self.lib.cf_set_initial_states(self.h, y.ctypes.data, self.n) == 0, self.error()

    def run(self, times, names=None, t0=0.0, check=True):
        '''(flag, the states ``names`` (all by default) at ``times``, one row per time).'''
        idx = np.array([self.states.index(n) for n in names] if names else range(self.n), dtype=np.intc)
        times = np.ascontiguousarray(times, dtype=float)
        out = np.full((len(times), len(idx)), np.nan)
        flag = self.lib.cf_run(self.h, t0, times.ctypes.data, len(times), idx.ctypes.data, len(idx),
                               out.ctypes.data)
        assert flag == 0 or not check, self.error()
        return (flag, out) if not check else out


def _relay(tmp_path, delayed=False, **values):
    '''The relay generated (and main0d built) with ``values`` ({'row/name': value}) in its
    parameters file; ``delayed``: its synapse the delayed one, delay 0.5 and r_0 0 unless given.'''
    if delayed:
        values = {'synapse/delay': 0.5, 'synapse/r_0': 0.0, **values}

    def parameters(doc):
        for name, value in values.items():
            row, var = name.split('/')
            entries = doc.setdefault(row, {})
            units = entries.get(var, {}).get('units', 'second' if var == 'delay' else 'dimensionless')
            entries[var] = {'value': value, 'units': units}
    model = _generate(tmp_path, prefix='relay', sim_time=RELAY_END, dt=0.1, solver_info=SOLVER,
                      parameters=parameters if values else None,
                      array=(lambda text: text.replace('kinetic_synapse,v1', 'kinetic_synapse,delayed'))
                      if delayed else None)
    _build(model)
    return model


@pytest.fixture(scope='module')
def relay(tmp_path_factory):
    return _relay(tmp_path_factory.mktemp('relay'))


@pytest.fixture(scope='module')
def capi(relay):
    return Capi(relay)


def test_the_constants_are_the_parameters_file_and_node_placing_ones_are_refused(capi):
    lib = capi.lib
    assert {'synapse/alpha', 'fibre_A/D', 'fibre_A/eps', 'fibre_B/g_syn', 'stim/t_stim_end'} <= set(capi.constants)
    assert not any('membrane' in c or 'fhn' in c for c in capi.constants)  # no membrane constants
    fixed = {c for i, c in enumerate(capi.constants) if not lib.cf_constant_settable(i)}
    assert fixed == {f'{f}/{p}' for f in ('fibre_A', 'fibre_B') for p in ('L', 'L_stim', 'L_syn')}
    assert lib.cf_set_constant(capi.h, capi.constants.index('fibre_A/L'), 12.0) < 0
    assert 'regenerate' in capi.error()
    assert lib.cf_get_constant(capi.h, capi.constants.index('fibre_A/L')) == 10.0
    assert capi.states[:1] == ['synapse/r'] and 'fibre_B/V__fibre_100' in capi.states
    assert lib.cf_state_index(b'fibre_A/V__fibre_0') == capi.states.index('fibre_A/V__fibre_0')


def test_a_run_matches_main0d(relay, capi):
    run = subprocess.run([str(relay / 'build' / 'main0d'), '-outDir', str(relay / 'out')],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    cs, s = _load(relay / 'out' / 'sol0D_states.txt')
    got = capi.run(s[:, 0], WATCH)
    want = np.column_stack([s[:, cs[n]] for n in WATCH])
    assert np.max(np.abs(got - want)) < 1e-4, np.max(np.abs(got - want), axis=0)


def test_constants_set_at_run_time_match_a_regenerated_model(tmp_path, relay, capi):
    regenerated = Capi(_relay(tmp_path, **CHANGED))
    want = regenerated.run(TIMES)
    fresh = Capi(relay)  # a new handle on the default model
    fresh.set(**CHANGED)
    got = fresh.run(TIMES)
    assert np.max(np.abs(got - want)) < 1e-9
    assert np.max(np.abs(got - capi.run(TIMES))) > 0.1  # the constants changed the run


def test_initial_states_set_at_run_time_continue_a_run(capi):
    y0 = capi.defaults()
    assert np.all(y0[[capi.states.index(n) for n in WATCH]] == 0.0)
    first = capi.run(TIMES)
    later = TIMES[TIMES >= 10.0]
    capi.start_from(first[np.searchsorted(TIMES, 10.0)])
    try:
        again = capi.run(later, t0=10.0)
    finally:
        capi.start_from(y0)
    assert np.max(np.abs(again - first[TIMES >= 10.0])) < 1e-5


def test_runs_on_one_handle_are_independent_of_each_other_and_of_failures(capi):
    first = capi.run(TIMES, WATCH)
    assert np.array_equal(capi.run(TIMES, WATCH), first)
    assert capi.lib.cf_set_tolerances(capi.h, 1e-8, 1e-10, 0.02, 3) == 0
    flag, _ = capi.run(TIMES, WATCH, check=False)
    assert flag < 0 and 'CV_TOO_MUCH_WORK' in capi.error()
    assert capi.lib.cf_set_tolerances(capi.h, 1e-8, 1e-10, 0.02, 50000) == 0
    assert np.array_equal(capi.run(TIMES, WATCH), first)


def test_a_delay_and_a_state_starting_at_a_constant_set_at_run_time_match_a_regenerated_model(tmp_path):
    '''The synapse reads fibre A's tip V (a PDE point value) delay ago; r starts at r_0.'''
    model = _relay(tmp_path / 'default', delayed=True)
    assert 'states[S_synapse_module_r] = variables[V_parameters_r_0_synapse];' in \
        (model / 'model0d.cpp').read_text()
    capi = Capi(model)
    short = capi.run(TIMES, WATCH)
    capi.set(**{'synapse/delay': 1.5})
    later = capi.run(TIMES, WATCH)
    capi.set(**{'synapse/r_0': 0.2})
    assert capi.defaults()[capi.states.index('synapse/r')] == 0.2
    long = capi.run(TIMES, WATCH)
    want = Capi(_relay(tmp_path / 'regenerated', delayed=True,
                       **{'synapse/delay': 1.5, 'synapse/r_0': 0.2})).run(TIMES, WATCH)
    assert np.max(np.abs(long - want)) < 1e-9
    assert long[0, 0] == 0.2
    # the delay moved the transmitter release, so fibre B fires about 1 later
    shift = _first_crossing(TIMES, later[:, 2]) - _first_crossing(TIMES, short[:, 2])
    assert 0.8 < shift < 1.2, shift


def _global_relay(tmp_path, D):
    '''The relay with both fibres' D and L global constants (``D``, and L 10) instead of each
    fibre's own.'''
    modules = tmp_path / 'modules'
    shutil.copytree(MODULES, modules)
    path = modules / 'pde_coupling_modules_config.json'
    entries = json.loads(path.read_text())
    for entry in entries:
        if entry['module_type'] == 'relay_fibre':
            for var in entry['variables_and_units']:
                if var[0] in ('D', 'L'):
                    var[3] = 'global_constant'
    path.write_text(json.dumps(entries))
    path = modules / 'parameterisations' / 'relay_fibre' / 'relay_fibre_parameters.json'
    doc = json.loads(path.read_text())
    doc['global'] = {n: doc.pop(n) for n in ('D', 'L')}
    path.write_text(json.dumps(doc))
    path = modules / 'relay_fibre_pde.json'  # its membrane's CellML path is relative to MODULES
    doc = json.loads(path.read_text())
    for membrane in doc['membranes']:
        membrane['cellml'] = os.path.normpath(os.path.join(MODULES, membrane['cellml']))
    path.write_text(json.dumps(doc))

    def parameters(doc):
        doc['global'].update({'D': {'value': D, 'units': 'dimensionless'},
                              'L': {'value': 10.0, 'units': 'dimensionless'}})
    model = _generate(tmp_path / 'gen', modules=modules, prefix='relay', sim_time=RELAY_END, dt=0.1,
                      solver_info=SOLVER, parameters=parameters)
    _build(model)
    return Capi(model)


def test_a_global_constant_is_set_at_run_time_unless_it_places_nodes(tmp_path):
    capi = _global_relay(tmp_path / 'default', 1.0)
    D, L = (next(c for c in capi.constants if c.split('/')[-1] == n and not c.startswith('fibre'))
            for n in ('D', 'L'))
    assert not capi.lib.cf_constant_settable(capi.constants.index(L))
    assert capi.lib.cf_set_constant(capi.h, capi.constants.index(L), 12.0) < 0
    assert 'regenerate' in capi.error()
    assert capi.lib.cf_constant_settable(capi.constants.index(D))
    capi.set(**{D: 0.8})
    want = _global_relay(tmp_path / 'regenerated', 0.8).run(TIMES, WATCH)
    assert np.max(np.abs(capi.run(TIMES, WATCH) - want)) < 1e-9
