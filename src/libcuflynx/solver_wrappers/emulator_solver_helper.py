"""A `SimulationHelper` that answers from a trained emulator instead of integrating (issue #333).

Everything downstream of a simulation -- the cost, Sobol sampling, MCMC, the Laplace Hessian --
reaches the model through the helper interface, so putting the emulator behind that interface
is what lets all of them use it without any of them knowing. The helper is constructed by the
same factory as every other backend (``get_simulation_helper(..., use_emulator=True)``), so an
emulator can be used wherever a solver is.

What it emulates is the *scalar feature* of each obs_data data_item -- the value after the
``operation`` reduction -- not the trace it was reduced from. That is why ``emulates_features``
is True: the two places that would otherwise apply the operation read it and skip that step,
because applying ``max_minus_min`` to an already-reduced scalar would quietly return zero.
Anything that genuinely needs a trace (plotting, saving all outputs, prediction items) raises
rather than inventing one.

Time is still tracked exactly as the real backends track it. The protocol executor accumulates
``tSim`` across sub-experiments whatever ran underneath, so the bookkeeping has to be right even
though nothing is integrated.
"""
import numpy as np

from libcuflynx.emulators.emulator_bundle import EmulatorBundle
from libcuflynx.errors import CAInputError
from libcuflynx.solver_wrappers.param_grouping import pair_names_with_values
from libcuflynx.solver_wrappers.experiment_time import ExperimentTimeMixin

TRACE_REFUSAL = (
    'needs the full simulated trace, which a feature emulator cannot produce -- it predicts '
    'the scalar data_item features only. Re-run with use_emulator: false to plot or save '
    'simulated outputs.')


class SimulationHelper(ExperimentTimeMixin):
    """Emulator-backed drop-in for the solver helpers.

    Args:
        emulator_dir: directory holding the trained bundle (``emulator_metadata.json`` etc).
        dt: output sampling step, kept only so the time bookkeeping matches the real backends.
        sim_time: logged duration.
        solver_info: accepted and ignored; there is no integrator to configure.
        pre_time: unlogged spin-up; absorbed into the emulator at training time.
        bundle: an already-loaded bundle, used instead of reading ``emulator_dir`` (tests, and
            callers that have validated one already).
        out_of_bounds: 'error' | 'warn' | 'clip' -- what to do off the training box.
    """

    emulates_features = True

    def __init__(self, emulator_dir, dt=0.01, sim_time=1.0, solver_info=None, pre_time=0.0,
                 bundle=None, out_of_bounds=None):
        self.emulator_dir = emulator_dir
        self.solver_info = solver_info or {}
        # Loaded eagerly, on every rank. MCMC's worker ranks block inside the pool and never
        # reach a lazy first call, so a rank-0-only load would leave them without an emulator.
        self.bundle = bundle if bundle is not None else EmulatorBundle.load(emulator_dir)
        # None means "whatever this emulator was trained under". The caller here is often a
        # calibration/SA/UQ run whose own settings say nothing about emulation, so defaulting
        # to 'error' at this seam would override a user's emulator_settings.out_of_bounds
        # without ever having read it. An explicit value still wins.
        if out_of_bounds is None:
            trained_with = (self.bundle.meta or {}).get('settings') or {}
            out_of_bounds = trained_with.get('out_of_bounds', 'error')
        self.out_of_bounds = out_of_bounds
        _limit_torch_threads()

        self.dt = dt
        self.sim_time = sim_time
        self.pre_time = pre_time
        self.n_steps = 1
        self.pre_steps = 0
        self.stop_time = (pre_time or 0.0) + (sim_time or 0.0)
        self.tSim = np.linspace(pre_time or 0.0, self.stop_time, 2)
        self._track_experiment_start(0.0, pre_time)

        self.param_names = self.bundle.meta.get('param_names') or []
        self.param_defaults = self.bundle.meta.get('param_defaults') or {}
        self.num_params = len(self.bundle.param_entry_labels)
        self._has_modifiers = bool(self.bundle.meta.get('has_modifiers'))
        self._theta = None
        self._theta_is_authoritative = False
        self._ensemble_thetas = None
        self._ensemble_features = None
        self._features = None
        self._protocol_info = None
        self._obs_map = None
        self._num_obs = None

    # ------------------------------------------------------------------ inputs

    def set_theta(self, theta):
        """Set the calibration vector directly, in ``params_for_id`` entry order.

        This, not ``set_param_vals``, is the emulator's real input. A modifier entry occupies
        one slot in theta but names several model parameters, and by the time the executor calls
        ``set_param_vals`` those slots have already been expanded to per-parameter values --
        which is the wrong thing to feed a surrogate trained on theta. CA's call sites set theta
        here before the protocol runs, so no inversion is ever needed.
        """
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if theta.size != self.num_params:
            raise ValueError(
                f'the emulator was trained on {self.num_params} parameters '
                f'({self.bundle.param_entry_labels}) but was given {theta.size} values.')
        if self._theta is None or not np.array_equal(theta, self._theta):
            self._features = None
        self._theta = theta
        # From here on the executor's set_param_vals for the calibrated set is redundant, and
        # for a modifier entry it is actively wrong (it carries theta * baseline, not theta).
        self._theta_is_authoritative = True

    def set_param_vals(self, param_names, param_vals, change_states=True):
        """Accept the executor's per-parameter values.

        With no modifiers in play these are theta itself, entry for entry, so they are recorded
        as such and the helper works for a caller that only knows the ordinary interface. With
        modifiers they are the expanded per-target values, which theta cannot be recovered from
        here -- ``set_theta`` must have been called, and this is then a consistency check.
        """
        names = list(param_names)
        values = list(param_vals)
        if len(names) != len(values):
            raise ValueError(f'{len(names)} parameter name entries against {len(values)} values')

        if self._is_theta_entry_list(names):
            if self._theta_is_authoritative:
                # theta came from set_theta for this evaluation; these are its expansion.
                return
            if self._has_modifiers:
                raise RuntimeError(
                    'this emulator has modifier parameters, whose theta cannot be recovered '
                    'from expanded parameter values (a modifier slot expands to theta * '
                    'baseline per target). Call set_theta(theta) first.')
            theta = [_single_value(entry_names, value)
                     for entry_names, value in zip(names, values)]
            self.set_theta(theta)
            self._theta_is_authoritative = False
            return

        # Not the calibrated set: the protocol's params_to_change. Those were fixed while the
        # emulator was trained (the protocol fingerprint enforces it), so there is nothing to
        # apply -- but a name that belongs to neither set means the caller thinks it is
        # changing something the emulator cannot see, which must not pass silently.
        known_protocol = set(map(str, ((self._protocol_info or {}).get('params_to_change') or {})))
        unknown = [str(name)
                   for entry, value in zip(names, values)
                   for name, _ in pair_names_with_values(entry, value)
                   if str(name) not in self.param_defaults and str(name) not in known_protocol]
        if unknown:
            raise ValueError(
                f'the emulator cannot change {sorted(set(map(str, unknown)))}: it was trained '
                f'over the params_for_id parameters only, with everything else held at the '
                f'values it was trained with.')

    def _is_theta_entry_list(self, names):
        """True when ``names`` is the calibrated parameter set the emulator was trained on."""
        return _jsonable_names(names) == self.param_names

    # ------------------------------------------------------------------ running

    def predict_ensemble(self, thetas):
        """Predict for many parameter vectors at once, and keep the answers.

        The point is arithmetic, not tidiness. A surrogate costs almost the same to
        evaluate at sixty-four points as at one -- the fitted regressors and classifiers
        are vectorised internally, so the per-call overhead is what dominates. Measured
        on a two-phase RBF emulator with 84 outputs: 84.8 ms for one parameter vector,
        355 ms for sixty-four, which is 15x less per vector.

        An ensemble sampler evaluates its whole population at each step, so it is exactly
        the caller that can supply those sixty-four at once. Nothing else about the cost
        path changes: :meth:`select_from_ensemble` hands one member back at a time, and
        the protocol loop and cost reduction run per member as they always have.
        """
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        if thetas.shape[1] != self.num_params:
            raise ValueError(
                f'the emulator was trained on {self.num_params} parameters '
                f'({self.bundle.param_entry_labels}) but was given vectors of '
                f'{thetas.shape[1]}.')
        self._ensemble_thetas = thetas
        self._ensemble_features = np.atleast_2d(
            self.bundle.predict(thetas, out_of_bounds=self.out_of_bounds))
        return len(thetas)

    def select_from_ensemble(self, index):
        """Make member ``index`` of the last :meth:`predict_ensemble` the current theta.

        Sets the cached features as well as theta, so the evaluation that follows finds
        its answer already computed. ``set_theta`` only clears the cache when theta
        actually changes, so the cost path calling it again with this same vector -- which
        it does -- leaves the prediction intact.
        """
        if self._ensemble_features is None:
            raise RuntimeError('no ensemble has been predicted; call predict_ensemble first.')
        self._theta = self._ensemble_thetas[index]
        self._features = self._ensemble_features[index]
        self._theta_is_authoritative = True

    def run(self):
        """Predict the feature vector for the current theta. Returns success, like a solver."""
        if self._theta is None:
            raise RuntimeError('no parameters have been set on the emulator helper; call '
                               'set_theta(theta) or set_param_vals(...) before run().')
        if self._features is None:
            self._features = self.bundle.predict(self._theta, out_of_bounds=self.out_of_bounds)
        return True

    def update_times(self, dt, start_time, sim_time, pre_time):
        """Time bookkeeping only -- nothing is integrated, but ``tSim`` must still be right.

        The protocol executor concatenates each sub-experiment's ``tSim`` onto a cumulative
        time vector and drops the duplicated first sample, so a missing or single-point axis
        would break the caller rather than the emulator. Mirrors the libOpenCOR backend.
        """
        self.dt = dt
        self.pre_time = pre_time
        self._track_experiment_start(start_time, pre_time)
        self.sim_time = sim_time
        self.pre_steps = int(pre_time / dt) if dt else 0
        self.n_steps = max(int(sim_time / dt) if dt else 1, 1)
        self.stop_time = start_time + pre_time + self.n_steps * dt
        self.tSim = np.linspace(start_time + pre_time, self.stop_time, self.n_steps + 1)

    # ------------------------------------------------------------------ outputs

    def set_obs_map(self, const_idx_to_obs_idx, num_obs=None):
        """Tell the helper which data_item each trained feature belongs to.

        The emulator's outputs are ordered by ``obs_info['const_idx_to_obs_idx']`` while the
        consumers index by data_item. Rather than assume the two coincide, the caller states
        the mapping once at setup; without it they are taken to be the same, which is true
        whenever every data_item is a scalar one -- the only case the emulator supports.
        """
        self._obs_map = [int(i) for i in const_idx_to_obs_idx]
        self._num_obs = int(num_obs) if num_obs is not None else (max(self._obs_map) + 1)

    def get_predicted_features(self):
        """The predicted scalar feature per data_item, ``nan`` for any the emulator misses.

        Indexed by data_item so both reduction sites can read it positionally.
        """
        if self._features is None:
            self.run()
        # Only the data_item features: prediction features (include_prediction_items) follow
        # them in the bundle and are read by name, through get_predicted_prediction_features.
        num_data = len(self._features) - len(getattr(self.bundle, 'prediction_feature_labels',
                                                     None) or [])
        mapping = self._obs_map if self._obs_map is not None else list(range(num_data))
        n_items = self._num_obs if self._num_obs is not None else len(mapping)
        by_item = np.full(max(n_items, len(mapping)), np.nan)
        for k, obs_idx in enumerate(mapping):
            by_item[obs_idx] = self._features[k]
        return by_item

    def get_predicted_prediction_features(self, names):
        """The predicted prediction features (``include_prediction_items``), by name.

        Refuses with a clear message when the emulator was trained without them.
        """
        have = list(getattr(self.bundle, 'prediction_feature_labels', None) or [])
        missing = [str(name) for name in names if str(name) not in have]
        if missing:
            raise NotImplementedError(
                f'the emulator has no prediction feature(s) {missing}; it was trained with '
                f'prediction features {have}. Retrain it with '
                f'emulator_settings.include_prediction_items: true.')
        if self._features is None:
            self.run()
        offset = len(self._features) - len(have)
        return np.asarray([self._features[offset + have.index(str(name))] for name in names],
                          dtype=float)

    def get_results(self, variables_list_of_lists, flatten=False):
        """The predicted features, in the shape the executor expects from a solver.

        Each operand slot holds a length-1 array carrying its data_item's predicted feature.
        The consumers that know about ``emulates_features`` read the value and skip the
        operation; anything else applying ``mean``/``max``/``min`` to it gets the same number
        back, which is the least surprising thing an unaware caller could receive.
        """
        if self._features is None:
            self.run()
        by_item = self.get_predicted_features()
        if self._num_obs is not None and len(variables_list_of_lists) != self._num_obs:
            # The only list the emulator can answer is the obs_data operands, one entry per
            # data_item. A different length means something else was asked for -- prediction
            # variables, most likely, which are traces the emulator does not have.
            raise NotImplementedError(
                f'the emulator can only return the {self._num_obs} obs_data data_item features '
                f'it was trained on, but {len(variables_list_of_lists)} variables were '
                f'requested. Prediction variables and other model outputs are traces, which '
                f'{TRACE_REFUSAL}')
        results = []
        for item_idx, operands in enumerate(variables_list_of_lists):
            operand_names = operands if isinstance(operands, (list, tuple)) else [operands]
            value = by_item[item_idx] if item_idx < by_item.size else np.nan
            results.append([np.array([value], dtype=float) for _ in operand_names])
        if flatten:
            return [array for item in results for array in item]
        return results

    def get_all_variable_names(self):
        """The emulator's outputs, named as the observables they are."""
        return list(self.bundle.feature_labels)

    def get_init_param_vals(self, param_names):
        """Parameter defaults, served from the snapshot taken when the emulator was trained.

        The optimiser's x0 and ``resolve_modifier_baselines`` both read these before anything
        is simulated. The emulator has no model to read them from, so training recorded them.
        """
        out = []
        for entry in param_names:
            names = entry if isinstance(entry, (list, tuple)) else [entry]
            values = []
            for name in names:
                if str(name) not in self.param_defaults:
                    raise ValueError(
                        f'the emulator has no recorded default for {name!r}. It records the '
                        f'params_for_id parameters and any modifier targets/inputs present when '
                        f'it was trained; retrain it if those have changed.')
                values.append(float(self.param_defaults[str(name)]))
            out.append(values if len(values) > 1 else values[0])
        return out

    def get_default_param_vals(self, param_names):
        """Same snapshot -- for an emulator the defaults never move, so the two coincide."""
        return self.get_init_param_vals(param_names)

    # ------------------------------------------------------------------ inert / refused

    def set_protocol_info(self, protocol_info):
        self._protocol_info = protocol_info

    def reset_states(self):
        return None

    def reset_and_clear(self, only_one_exp=-1):
        """No solver state to reset, and the prediction has to survive this.

        The protocol executor calls this after the last sub-experiment of *every* experiment,
        because a real solver must not carry integrator state across them. An emulator has no
        such state, and ``_features`` is a pure function of theta -- the same full feature
        vector serves every segment, which is why :meth:`run` predicts once and indexes it.

        Clearing it here made an eight-experiment study predict **eight times per cost
        evaluation** instead of once, and worse, it discarded the batched prediction that
        :meth:`predict_ensemble` had just computed for the whole walker population -- so the
        vectorised MCMC path paid the batching cost and then re-predicted per walker anyway.
        Measured on the SN_full ox1 study: 205 ms per cost evaluation against 26 ms, and an
        MCMC step of 64 walkers 5.6 s against 0.4 s.

        ``set_theta`` already drops the cache when theta actually changes, which is the only
        thing that can invalidate it.
        """
        return None

    def close_simulation(self):
        return None

    def run_offline_pre_and_set_default_state(self, t):
        # The emulator absorbed every pre-pass at training time; there is no state to settle.
        return None

    def get_all_results(self, flatten=False):
        raise NotImplementedError(f'get_all_results {TRACE_REFUSAL}')

    def get_all_results_dict(self):
        raise NotImplementedError(f'get_all_results_dict {TRACE_REFUSAL}')

    def modify_params_and_run_and_get_results(self, *args, **kwargs):
        raise NotImplementedError(f'modify_params_and_run_and_get_results {TRACE_REFUSAL}')


class ChainedSimulationHelper(SimulationHelper):
    """The emulator helper for a chained emulator (emulators/chained_emulator.py).

    The interface is the whole-protocol helper's: one prediction per theta fills every
    data_item's feature. Here that prediction steps through the calibration's protocol --
    the model run through pre_time for the start states, then each sub-experiment's type
    emulator from the previous end states -- as mapped by :meth:`configure`, which
    calibration calls before the first evaluation, giving it a helper on the model.
    """

    is_chained = True

    def __init__(self, emulator_dir, dt=0.01, sim_time=1.0, solver_info=None, pre_time=0.0,
                 chained=None, out_of_bounds=None):
        from libcuflynx.emulators.chained_emulator import ChainedBundleView, ChainedEmulator
        self.chained = chained if chained is not None else ChainedEmulator.load(emulator_dir)
        self.plan = None
        super().__init__(emulator_dir, dt, sim_time, solver_info, pre_time,
                         bundle=ChainedBundleView(self.chained), out_of_bounds=out_of_bounds)

    def configure(self, obs_info, protocol_info, param_id_info, model_path=None, min_r2=None,
                  check_start_states=True, model_helper=None):
        """Check the emulator against this calibration and map its protocol onto the types.
        ``model_helper`` is a solver helper on the model, which runs each pre_time."""
        from libcuflynx.emulators.chained_emulator import ChainPlan, check_chained_matches
        check_chained_matches(self.chained, param_id_info, model_path)
        if model_helper is None or not hasattr(model_helper, 'get_state_values'):
            raise CAInputError('a chained emulator runs the model through pre_time for the '
                               'start states, so it needs a solver helper on the model that '
                               'gives its states (CVODE_myokit or solve_ivp)')
        trained = list(self.chained.meta.get('all_state_names') or [])
        here = list(model_helper.get_state_names())
        if trained and here != trained:
            raise CAInputError(f'the model has states {here}, the chained emulator was trained '
                               f'with {trained}; retrain it')
        self.chained.check_start_states = bool(check_start_states)
        self.plan = ChainPlan(self.chained, obs_info, protocol_info, min_r2=min_r2)
        self._model_helper = model_helper
        self._param_id_info = param_id_info
        self._features = None

    def _start_states(self, theta, pre_time, first_values):
        """The model's states after pre_time at theta, from its initial values."""
        from libcuflynx.emulators.subexperiment_samples import run_pre_time
        from libcuflynx.parsers.PrimitiveParsers import expand_modifier_param_vals
        helper = self._model_helper
        values = expand_modifier_param_vals(self._param_id_info, np.asarray(theta, float))
        if not run_pre_time(helper, self._param_id_info['param_names'], values,
                            self.plan.ptc_names, first_values, pre_time):
            raise PreTimeFailure(f'the model failed in pre_time ({pre_time}) at theta {theta}')
        states = np.asarray(helper.get_state_values(), float).copy()
        helper.reset_and_clear()
        return states

    def _predict(self, theta):
        if self.plan is None:
            raise RuntimeError('the chained emulator has not been configured for an obs_data; '
                               'calibration does that before the first evaluation.')
        return self.plan.evaluate(theta, self._start_states, self.out_of_bounds)

    def run(self):
        if self._theta is None:
            raise RuntimeError('no parameters have been set on the emulator helper; call '
                               'set_theta(theta) or set_param_vals(...) before run().')
        if self._features is None:
            try:
                self._features = self._predict(self._theta)
            except PreTimeFailure:
                return False
        return True

    def predict_ensemble(self, thetas):
        '''Predict each member; a member whose pre_time fails gets no features, so its run()
        fails as a model's would.'''
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        if thetas.shape[1] != self.num_params:
            raise ValueError(
                f'the emulator was trained on {self.num_params} parameters '
                f'({self.bundle.param_entry_labels}) but was given vectors of '
                f'{thetas.shape[1]}.')
        self._ensemble_thetas = thetas
        self._ensemble_features = []
        for theta in thetas:
            try:
                self._ensemble_features.append(self._predict(theta))
            except PreTimeFailure:
                self._ensemble_features.append(None)
        return len(thetas)

    def get_all_variable_names(self):
        return []


class PreTimeFailure(RuntimeError):
    """The model failed in a chained emulator's pre_time: run() reports it as a failed
    simulation, which calibration scores as an infinite cost."""


def _single_value(entry_names, value):
    """One theta value from an entry that may name several parameters sharing it."""
    pairs = pair_names_with_values(entry_names, value, context='emulator set_param_vals')
    values = [float(v) for _, v in pairs]
    if len(set(values)) > 1:
        raise ValueError(
            f'the emulator was trained on one shared value for {entry_names}, but was given '
            f'differing values {values}. Call set_theta(theta) instead.')
    return values[0]


def _jsonable_names(param_names):
    return [[str(name) for name in (entry if isinstance(entry, (list, tuple)) else [entry])]
            for entry in param_names]


def _limit_torch_threads():
    """One thread per rank.

    Under mpiexec every rank holds its own copy of the emulator, and torch's default is to
    take every core -- N ranks then oversubscribe the machine N-fold and each runs slower than
    it would alone.
    """
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:                                   # pragma: no cover - torch is optional
        pass
