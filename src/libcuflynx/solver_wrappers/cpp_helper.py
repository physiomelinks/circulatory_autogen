"""model_type: cpp: a generated C++ model run and calibrated through its C interface.

The model generated with ``model_type: cpp`` (``generated_models/<prefix>/``, PDE modules included) is built
once as the shared library ``model0d_capi`` (CMake; SUNDIALS for CVODE, from ``SUNDIALS_DIR``), under a lock
file so that MPI ranks starting together build it once. Each run is one ``cf_run`` over the output times:
the solver restarts at the run's start from the current states, as the C interface does.

Names: states are ``vessel/variable`` (a PDE module's ``row/variable__<domain>_<node>``); parameters are
named as in the parameters file (``vessel/variable``, or ``global/variable`` for a global one). Only states
are logged: an algebraic variable cannot be read from this backend.

Time: as with the other solvers, the model's time starts at 0 at the start of the warm-up (pre_time) and
continues across sub-experiments; the logged window is [pre_time, pre_time + sim_time] in the model's time,
and ``get_time()`` gives it from 0.

solver_info keys: ``solver`` ('CVODE' or a fixed-step method: 'RK4', 'explEul', 'Heun', 'midpoint'),
``rtol``, ``atol``, ``MaximumStep`` (default ``dt_solver``), ``MaximumNumberOfSteps``, and
``pre_time_MaximumStep``, the largest
step during the warm-up (default ``MaximumStep``), so that a long warm-up need not take the logged
window's small steps. protocol_traces (constants that follow a time series) are not supported; constants
set per sub-experiment (params_to_change values) are.
"""
import ctypes
import os
import warnings

import numpy as np

from libcuflynx.coupling import model0d_lib
from libcuflynx.errors import CAInputError
from libcuflynx.solver_wrappers.param_grouping import pair_names_with_values
from libcuflynx.utilities.protocol_shapes import materialise_shapes

# as PrimitiveParsers._CPP_SOLVER_INFO declares them; MaximumStep defaults to dt_solver, then FALLBACK_MAX_STEP
DEFAULTS = {'rtol': 1e-7, 'atol': 1e-9, 'MaximumNumberOfSteps': 5000}
FALLBACK_MAX_STEP = 1e-3


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class CppSimulationHelper:
    """The SimulationHelper surface over a generated C++ model's C interface (states only, no sensitivities)."""

    unresolved_note = ('model_type cpp logs only states, named vessel/variable: an algebraic variable '
                       'cannot be read from it')

    def __init__(self, model_path, dt, sim_time, solver_info=None, pre_time=0.0):
        self.model_path = model_path
        self.model_dir = os.path.dirname(os.path.abspath(model_path))
        self.solver_info = dict(solver_info or {})
        si = {**DEFAULTS, **{k: v for k, v in self.solver_info.items() if v is not None}}
        self.solver = si.get('solver') or 'CVODE'
        self.rtol, self.atol = float(si['rtol']), float(si['atol'])
        self.max_step = float(si.get('MaximumStep') or si.get('dt_solver') or FALLBACK_MAX_STEP)
        self.pre_max_step = float(si.get('pre_time_MaximumStep') or self.max_step)
        self.max_steps = int(si['MaximumNumberOfSteps'])
        self.protocol_info = None

        path = model0d_lib.capi_library(self.model_dir, build_dir=self.solver_info.get('build_dir'))
        lib = self.lib = model0d_lib.load_library(path)
        model0d_lib.declare_calibration_functions(lib)
        if lib.cf_api_version() != model0d_lib.CAPI_VERSION:
            raise model0d_lib.Model0dError(
                f'{path} implements C interface version {lib.cf_api_version()}, this libcuflynx uses '
                f'{model0d_lib.CAPI_VERSION}: regenerate the model and delete its build folder.')
        handle = lib.cf_create(self.solver.encode())
        if not handle:
            raise model0d_lib.Model0dError(self._error())
        self._h = ctypes.c_void_p(handle)

        self.STATE_COUNT = lib.cf_n_states()
        self.state_names = [lib.cf_state_name(i).decode() for i in range(self.STATE_COUNT)]
        self.state_index = {n: i for i, n in enumerate(self.state_names)}
        # get_all_variable_names' component.variable form back to the state name; a PDE module's state has two
        # levels (row/variable__<domain>_<node> under its module), so only the first '/' becomes '.'
        self._from_logged = {n.replace('/', '.', 1): n for n in self.state_names}
        self.constant_index = {lib.cf_constant_name(i).decode(): i for i in range(lib.cf_n_constants())}
        self.default_constants = {n: lib.cf_get_constant(self._h, i) for n, i in self.constant_index.items()}
        self._state_overrides = {}
        self._initialised_by = {}    # constant index -> mask of the states whose initial value depends on it
        self._offline_state = None   # run_offline_pre_and_set_default_state's end state
        self.original_states = self._model_initial_states()
        self.states = self.original_states.copy()
        self.default_states = list(self.original_states)
        self.clock = 0.0
        self.last_states = None
        if sim_time is not None and pre_time is not None:
            self._setup_time(dt, sim_time, pre_time)

    # ------------------------------------------------------------------ the C interface

    def _error(self):
        return self.lib.cf_last_error().decode()

    def _check(self, status, what):
        if status != 0:
            raise model0d_lib.Model0dError(f'{what}: {self._error()}')

    def _model_initial_states(self):
        """The model's initial states at the current constants, with the states set directly."""
        y = np.empty(self.STATE_COUNT)
        self._check(self.lib.cf_default_states(self._h, _ptr(y), self.STATE_COUNT), 'cf_default_states')
        for i, v in self._state_overrides.items():
            y[i] = v
        return y

    def _states_initialised_by(self, index):
        """The mask of the states whose initial value depends on constant ``index``, found once by moving it."""
        if index not in self._initialised_by:
            value = self.lib.cf_get_constant(self._h, index)
            base = self._model_initial_states()
            moved = np.zeros(self.STATE_COUNT, dtype=bool)
            for trial in (2.0 * value + 1.0, -3.0 * value - 7.0):
                self._check(self.lib.cf_set_constant(self._h, index, trial), 'cf_set_constant')
                moved |= self._model_initial_states() != base
            self._check(self.lib.cf_set_constant(self._h, index, value), 'cf_set_constant')
            self._initialised_by[index] = moved
        return self._initialised_by[index]

    def _run_from(self, t0, times, idx, max_step):
        """cf_run from the current states at t0 over ``times``, recording the states ``idx``; None if it failed."""
        self._check(self.lib.cf_set_tolerances(self._h, self.rtol, self.atol, max_step, self.max_steps),
                    'cf_set_tolerances')
        self._check(self.lib.cf_set_initial_states(self._h, _ptr(self.states), self.STATE_COUNT),
                    'cf_set_initial_states')
        times = np.ascontiguousarray(times, dtype=float)
        idx = np.ascontiguousarray(idx, dtype=np.intc)
        out = np.empty((len(times), len(idx)))
        if self.lib.cf_run(self._h, float(t0), _ptr(times), len(times), _ptr(idx), len(idx), _ptr(out)) != 0:
            message = self._error()
            print(f'cpp simulation failed: {message}')
            warnings.warn(f'cpp simulation failed (rtol {self.rtol:g}, atol {self.atol:g}): {message}')
            return None
        return out

    # ------------------------------------------------------------------ time

    def _setup_time(self, dt, sim_time, pre_time, start_time=0.0):
        self.dt = dt
        self.sim_time = sim_time
        self.pre_time = pre_time
        self.start_time = start_time
        self.stop_time = start_time + pre_time + sim_time
        self.n_steps = int(sim_time / dt)
        self.tSim = np.linspace(start_time + pre_time, self.stop_time, self.n_steps + 1)

    def update_times(self, dt, start_time, sim_time, pre_time):
        """A new segment, continuing from the current state; the model's time runs on from the last run."""
        self._setup_time(dt, sim_time, pre_time, start_time=start_time)

    def get_time(self, include_pre_time=False):
        return self.tSim if include_pre_time else self.tSim - self.pre_time

    # ------------------------------------------------------------------ running

    def run(self):
        """Warm up for pre_time, then run the logged window; False (and a warning) if the solver failed."""
        all_states = np.arange(self.STATE_COUNT)
        start = self.clock
        if self.pre_time > 0:
            out = self._run_from(start, [start + self.pre_time], all_states, self.pre_max_step)
            if out is None:
                return False
            self.states[:] = out[-1]
            start += self.pre_time
        times = start + (self.tSim - self.tSim[0])
        out = self._run_from(start, times, all_states, self.max_step)
        if out is None:
            return False
        self.states[:] = out[-1]
        self.last_states = out
        self.clock = float(times[-1])
        return True

    def reset_and_clear(self, only_one_exp=-1):
        self._state_overrides = {}
        self.states[:] = self.original_states
        self.clock = 0.0
        self.last_states = None

    def run_offline_pre_and_set_default_state(self, offline_pre_time):
        """Warm up once, unlogged, from the model's initial states; reset_states() then returns to the end state."""
        offline_pre_time = float(offline_pre_time)
        if offline_pre_time <= 0:
            return
        self._offline_state = None
        self.states[:] = self._model_initial_states()
        out = self._run_from(0.0, [offline_pre_time], np.arange(self.STATE_COUNT), self.pre_max_step)
        if out is None:
            raise RuntimeError(f'the offline warm-up of {offline_pre_time:g} s failed: {self._error()}')
        self._offline_state = out[-1].copy()
        self.original_states = self._offline_state.copy()
        self.reset_states()

    def reset_states(self):
        self.states[:] = self._model_initial_states() if self._offline_state is None else self._offline_state
        self.default_states = list(self.states)
        self.clock = 0.0
        self.last_states = None

    def close_simulation(self):
        if self._h is not None:
            self.lib.cf_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close_simulation()
        except Exception:
            pass

    # ------------------------------------------------------------------ names and values

    def _plain(self, name):
        name = self._from_logged.get(name, name)
        if '/' not in name and name.count('.') == 1:
            name = name.replace('.', '/')
        return name[len('global/'):] if name.startswith('global/') else name

    def _state(self, name):
        name = self._plain(name)
        if name not in self.state_index:
            if name in self.constant_index:
                raise CAInputError(f'{name} is a constant of the cpp model, not a state: only states are logged.')
            raise CAInputError(f'{name} is not a state of the cpp model ({self.model_dir}); only states can '
                               f'be read from model_type cpp, named vessel/variable.')
        return self.state_index[name]

    def _kind(self, name):
        """('state', index) or ('constant', name as the C interface has it)."""
        plain = self._plain(name)
        if plain in self.state_index:
            return 'state', self.state_index[plain]
        if plain in self.constant_index:
            return 'constant', plain
        raise CAInputError(f'{name} is neither a state nor a parameter of the cpp model ({self.model_dir}).')

    def _resolve_name(self, name):
        """As the other helpers resolve a name: ('state', index), ('constant', name) or (None, None)."""
        try:
            return self._kind(name)
        except CAInputError:
            return None, None

    def get_all_variable_names(self):
        """The states, as component.variable (the names CVODE_myokit logs)."""
        return [n.replace('/', '.', 1) for n in self.state_names]

    def _extract(self, name):
        if name == 'time':
            return self.get_time()
        if self.last_states is None:
            raise RuntimeError('Simulation has not been run yet.')
        return self.last_states[:, self._state(name)].copy()

    def get_results(self, variables_list_of_lists, flatten=False):
        if self.last_states is None:
            raise RuntimeError('Simulation has not been run yet.')
        if type(variables_list_of_lists[0]) is not list:
            variables_list_of_lists = [[entry] for entry in variables_list_of_lists]
        results = [[self._extract(name) for name in names] for names in variables_list_of_lists]
        if flatten:
            results = [item for sublist in results for item in sublist]
        return results

    def get_all_results(self, flatten=False):
        return self.get_results(self.get_all_variable_names(), flatten=flatten)

    def get_all_results_dict(self):
        out = {'environment.time': self.get_time()}
        for name in self.get_all_variable_names():
            out[name] = self._extract(name)
        return out

    def get_init_param_vals(self, param_names):
        values = []
        for name_or_list in param_names:
            names = name_or_list if isinstance(name_or_list, list) else [name_or_list]
            vals = []
            for name in names:
                kind, key = self._kind(name)
                vals.append(self.default_states[key] if kind == 'state'
                            else self.lib.cf_get_constant(self._h, self.constant_index[key]))
            values.append(vals if len(vals) > 1 else vals[0])
        return values

    def get_default_param_vals(self, param_names):
        return self.get_init_param_vals(param_names)

    def set_protocol_info(self, protocol_info):
        if protocol_info is not None:
            materialise_shapes(protocol_info)
            for name, values in protocol_info.get('params_to_change', {}).items():
                flat = [v for sub in values for v in (sub if isinstance(sub, list) else [sub])]
                if any(isinstance(v, str) for v in flat):
                    raise CAInputError(f'params_to_change {name} follows a protocol trace: model_type cpp does '
                                       f'not support protocol_traces; set a constant per sub-experiment instead.')
        self.protocol_info = protocol_info

    def set_param_vals(self, param_names, param_vals, change_states=True):
        """Set constants, or states. States that start at a changed constant follow it when ``change_states``
        (between runs), whether or not the constant's value changed; ``change_states=False`` (mid-protocol) keeps
        the current states and refuses to set one."""
        moved = np.zeros(self.STATE_COUNT, dtype=bool)
        for idx, name_or_list in enumerate(param_names):
            for name, val in pair_names_with_values(name_or_list, param_vals[idx], 'set_param_vals'):
                if isinstance(val, str):
                    raise CAInputError(f'{name}: model_type cpp does not support protocol_traces.')
                kind, key = self._kind(name)
                if kind == 'state':
                    if not change_states:
                        raise ValueError(f'set_param_vals(change_states=False) cannot set states directly, but '
                                         f'was given: {name}.')
                    self._state_overrides[key] = float(val)
                    self.states[key] = float(val)
                else:
                    index = self.constant_index[key]
                    if change_states:
                        moved |= self._states_initialised_by(index)
                    self._check(self.lib.cf_set_constant(self._h, index, float(val)), 'cf_set_constant')
        initial = self._model_initial_states()
        self.default_states = list(initial)
        if change_states:
            for i in self._state_overrides:
                moved[i] = True
            self.states[moved] = initial[moved]

    def modify_params_and_run_and_get_results(self, param_names, mod_factors, obs_names, absolute=False):
        if absolute:
            new_param_vals = mod_factors
        else:
            init_param_vals = self.get_init_param_vals(param_names)
            new_param_vals = [a * b for a, b in zip(init_param_vals, mod_factors)]
        self.set_param_vals(param_names, new_param_vals)
        if not self.run():
            raise RuntimeError('simulation failed')
        pred_obs_new = self.get_results(obs_names)
        self.reset_and_clear()
        return pred_obs_new
