'''Whole runs through the C interface (model0d_capi: cf_set_constant, cf_set_initial_states,
cf_set_tolerances, cf_run) of a generated cpp model with PDE modules, for calibration.

The model is the relay of tests/test_pde_cpp_module.py (two FitzHugh-Nagumo fibres joined by a
kinetic synapse). Constants and initial states set at run time must give what a model
regenerated with those values gives; runs on one handle are independent. The delayed relay's
synapse reads fibre A's tip V (a PDE point value) delay ago, and its r starts at the constant r_0:
both set at run time.'''

import ctypes
import json
import subprocess

import numpy as np
import pytest

from test_external_coupling import _build, _load
from test_pde_cpp_module import RELAY_END, _first_crossing, _generate, _relay_modules_with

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
                ('cf_set_constant', [c.c_void_p, c.c_int, c.c_double], c.c_int),
                ('cf_get_constant', [c.c_void_p, c.c_int], c.c_double),
                ('cf_default_states', [c.c_void_p, c.c_void_p, c.c_int], c.c_int),
                ('cf_set_initial_states', [c.c_void_p, c.c_void_p, c.c_int], c.c_int),
                ('cf_set_tolerances', [c.c_void_p, c.c_double, c.c_double, c.c_double, c.c_long], c.c_int),
                ('cf_run', [c.c_void_p, c.c_double, c.c_void_p, c.c_int, c.c_void_p, c.c_int, c.c_void_p],
                 c.c_int),
                ('cf_set_sensitivity_parameters', [c.c_void_p, c.c_void_p, c.c_int], c.c_int),
                ('cf_run_sensitivities', [c.c_void_p, c.c_double, c.c_void_p, c.c_int, c.c_void_p, c.c_int,
                                          c.c_void_p, c.c_void_p], c.c_int)]:
            getattr(lib, name).argtypes, getattr(lib, name).restype = args, res
        assert lib.cf_api_version() == 3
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


    def sensitivities(self, times, parameters, names=None, t0=0.0, check=True):
        '''(flag, the states ``names`` at ``times``, their derivatives by the constants ``parameters``:
        one row per time, then one per parameter).'''
        idx = np.array([self.states.index(n) for n in names] if names else range(self.n), dtype=np.intc)
        params = np.array([self.constants.index(p) for p in parameters], dtype=np.intc)
        flag = self.lib.cf_set_sensitivity_parameters(self.h, params.ctypes.data, len(params))
        if flag == 0:
            times = np.ascontiguousarray(times, dtype=float)
            out = np.full((len(times), len(idx)), np.nan)
            out_s = np.full((len(times), len(params), len(idx)), np.nan)
            flag = self.lib.cf_run_sensitivities(self.h, t0, times.ctypes.data, len(times), idx.ctypes.data,
                                                 len(idx), out.ctypes.data, out_s.ctypes.data)
        assert flag == 0 or not check, self.error()
        return (flag, None, None) if flag else (flag, out, out_s)


def assert_sensitivities_match_differences(capi, times, parameters, names, tolerance):
    '''cf_run_sensitivities against central differences of cf_run (step 1e-4 of each value), relative to
    each parameter's largest difference (the differences' own error is about 1e-5 at rtol 1e-10); a plain
    cf_run afterwards is unchanged.'''
    before = capi.run(times, names)
    _, y, S = capi.sensitivities(times, parameters, names)
    assert np.max(np.abs(y - before)) < 1e-6
    for i, p in enumerate(parameters):
        v = capi.lib.cf_get_constant(capi.h, capi.constants.index(p))
        h = 1e-4 * abs(v)
        capi.set(**{p: v + h})
        up = capi.run(times, names)
        capi.set(**{p: v - h})
        down = capi.run(times, names)
        capi.set(**{p: v})
        fd = (up - down) / (2 * h)
        assert np.max(np.abs(fd)) > 0, p
        assert np.max(np.abs(S[:, i] - fd)) < tolerance * np.max(np.abs(fd)), p
    assert np.array_equal(capi.run(times, names), before)
    return S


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


def test_the_constants_are_the_parameters_file_lengths_included(capi):
    lib = capi.lib
    assert {'synapse/alpha', 'fibre_A/D', 'fibre_A/eps', 'fibre_B/g_syn', 'stim/t_stim_end',
            'fibre_A/L', 'fibre_A/L_stim', 'fibre_B/L_syn'} <= set(capi.constants)
    assert not any('membrane' in c or 'fhn' in c for c in capi.constants)  # no membrane constants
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


def test_a_length_set_at_run_time_matches_a_model_regenerated_at_that_length(tmp_path, relay, capi):
    '''L 10 -> 12 on 100 cells: the spacing becomes 0.12; L_stim and L_syn (3) now cover fewer
    nodes, which the membranes' weights follow.'''
    want = Capi(_relay(tmp_path, **{'fibre_A/L': 12.0})).run(TIMES, WATCH)
    fresh = Capi(relay)
    fresh.set(**{'fibre_A/L': 12.0})
    assert fresh.lib.cf_get_constant(fresh.h, fresh.constants.index('fibre_A/L')) == 12.0
    got = fresh.run(TIMES, WATCH)
    assert np.max(np.abs(got - want)) < 1e-9
    assert np.max(np.abs(got - capi.run(TIMES, WATCH))) > 0.1  # the longer fibre changed the run


def test_a_length_moving_a_region_onto_a_node_pruned_at_generation_fails_the_run(relay):
    '''L 10 -> 5 halves the spacing: L_stim and L_syn (3, absolute) would reach nodes 31-60, which
    were outside every region when generated and have no membrane terms. Scaling them too runs.'''
    fresh = Capi(relay)
    fresh.set(**{'fibre_A/L': 5.0})
    flag, _ = fresh.run(TIMES, WATCH, check=False)
    assert flag < 0 and 'reaches node' in fresh.error() and 'fibre_A' in fresh.error()
    fresh.set(**{'fibre_A/L_stim': 1.5, 'fibre_A/L_syn': 1.5})
    assert np.all(np.isfinite(fresh.run(TIMES, WATCH)))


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


def test_sensitivities_to_a_0d_constant_a_pde_coefficient_a_length_and_a_region_bound_match_differences(relay):
    '''synapse/alpha (CellML), fibre_A/D and eps (PDE coefficients), fibre_A/L (a length: the spacing) and
    fibre_B/L_syn (a region bound: the membrane weights), through the synapse in both directions.'''
    capi = Capi(relay)
    assert capi.lib.cf_set_tolerances(capi.h, 1e-10, 1e-12, 0.02, 500000) == 0
    S = assert_sensitivities_match_differences(
        capi, TIMES, ['synapse/alpha', 'fibre_A/D', 'fibre_A/eps', 'fibre_A/L', 'fibre_B/L_syn'], WATCH, 1e-4)
    assert np.all(S[0] == 0.0)  # no initial state depends on them
    # after initial states set by the caller, which count as independent of the constants
    capi.start_from(capi.defaults())
    assert np.all(capi.sensitivities(TIMES[:3], ['fibre_A/D'], WATCH)[2][0] == 0.0)


def test_a_sensitivity_step_across_a_region_bound_is_refused_and_leaves_the_value_set(relay):
    '''fibre_B/L_syn 3.05 lies on the bound where the synapse region reaches node 31: the value runs, but the
    sensitivity's difference step past it is refused, naming the parameter, in the initialisation's step and
    (initial states set by the caller) in the rates' step. Either way the value set stays, and the handle runs on.'''
    capi = Capi(relay)
    index = capi.constants.index('fibre_B/L_syn')
    capi.set(**{'fibre_B/L_syn': 3.05})
    plain = capi.run(TIMES, WATCH)
    for given_initial_states in (False, True):
        if given_initial_states:
            capi.start_from(capi.defaults())
        flag, _, _ = capi.sensitivities(TIMES, ['fibre_B/L_syn'], WATCH, check=False)
        error = capi.error()
        assert flag < 0 and 'the sensitivity to fibre_B/L_syn takes a difference step to 3.05' in error, error
        assert 'reaches node' in error and 'the value set runs' in error, error
        assert capi.lib.cf_get_constant(capi.h, index) == 3.05
        assert np.array_equal(capi.run(TIMES, WATCH), plain)
    capi.set(**{'fibre_A/D': 0.9})
    assert np.all(np.isfinite(capi.run(TIMES, WATCH)))


def test_sensitivities_are_refused_without_cvode_or_parameters(relay):
    capi = Capi(relay)
    out = np.zeros((len(TIMES), 1))
    one = np.zeros(1, dtype=np.intc)
    flag = capi.lib.cf_run_sensitivities(capi.h, 0.0, TIMES.ctypes.data, len(TIMES), one.ctypes.data, 1,
                                         out.ctypes.data, out.ctypes.data)
    assert flag < 0 and 'no parameters (cf_set_sensitivity_parameters)' in capi.error()
    assert capi.sensitivities(TIMES, [], WATCH, check=False)[0] < 0
    assert 'n must be positive' in capi.error()
    rk4 = capi.lib.cf_create(b'RK4')
    params = np.array([capi.constants.index('fibre_A/D')], dtype=np.intc)
    assert capi.lib.cf_set_sensitivity_parameters(rk4, params.ctypes.data, 1) == 0
    flag = capi.lib.cf_run_sensitivities(rk4, 0.0, TIMES.ctypes.data, len(TIMES), one.ctypes.data, 1,
                                         out.ctypes.data, out.ctypes.data)
    assert flag < 0 and 'need the CVODE solver, not RK4' in capi.error()
    capi.lib.cf_destroy(rk4)


def test_a_delay_and_a_state_starting_at_a_constant_set_at_run_time_match_a_regenerated_model(tmp_path):
    '''The synapse reads fibre A's tip V (a PDE point value) delay ago; r starts at r_0.'''
    model = _relay(tmp_path / 'default', delayed=True)
    assert 'states[S_synapse_module_r] = variables[V_parameters_r_0_synapse];' in \
        (model / 'model0d.cpp').read_text()
    capi = Capi(model)
    assert capi.sensitivities(TIMES, ['synapse/delay'], WATCH, check=False)[0] < 0
    assert 'no sensitivities, as the model has delays' in capi.error()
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


def _global_relay(tmp_path, D, L=10.0):
    '''The relay with both fibres' D and L global constants instead of each fibre's own.'''
    def make_global(entry):
        for var in entry['variables_and_units']:
            if var[0] in ('D', 'L'):
                var[3] = 'global_constant'
    modules = _relay_modules_with(tmp_path, make_global)
    path = modules / 'parameterisations' / 'relay_fibre' / 'relay_fibre_parameters.json'
    doc = json.loads(path.read_text())
    doc['global'] = {n: doc.pop(n) for n in ('D', 'L')}
    path.write_text(json.dumps(doc))

    def parameters(doc):
        doc['global'].update({'D': {'value': D, 'units': 'dimensionless'},
                              'L': {'value': L, 'units': 'dimensionless'}})
    model = _generate(tmp_path / 'gen', modules=modules, prefix='relay', sim_time=RELAY_END, dt=0.1,
                      solver_info=SOLVER, parameters=parameters)
    _build(model)
    return Capi(model)


def test_global_constants_lengths_included_are_set_at_run_time(tmp_path):
    capi = _global_relay(tmp_path / 'default', 1.0)
    D, L = (next(c for c in capi.constants if c.split('/')[-1] == n and not c.startswith('fibre'))
            for n in ('D', 'L'))
    capi.set(**{D: 0.8, L: 12.0})
    want = _global_relay(tmp_path / 'regenerated', 0.8, 12.0).run(TIMES, WATCH)
    assert np.max(np.abs(capi.run(TIMES, WATCH) - want)) < 1e-9
