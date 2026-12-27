"""The ``time`` result shared by every SimulationHelper backend.

``ProtocolExecutor.run_protocol`` sets up an experiment's first sub-experiment with
``update_times(dt, 0.0, sim_time, pre_times[e])`` and each later one with
``update_times(dt, current_time, sim_time, 0.0)``, where ``current_time`` includes the warm-up.
So ``tSim`` is always on one clock that starts at the beginning of the warm-up, and the time a
user sees is ``tSim`` minus *the experiment's* warm-up -- not the current sub-experiment's, which
is 0 after the first. That is the same axis as the executor's ``t_by_exp``.
"""
from libcuflynx.solver_wrappers.computed_states import (computed_initial_states, initial_value_links,
                                                        starts_states_only, state_start_equations)


class ExperimentTimeMixin:
    """``get_time()`` and the ``'time'`` result as cumulative time after the experiment's warm-up.

    A helper calls ``_track_experiment_start(start_time, pre_time)`` from its ``update_times``;
    a call with ``start_time == 0`` starts a new experiment and records its warm-up.
    """

    experiment_pre_time = 0.0

    def _track_experiment_start(self, start_time, pre_time):
        if start_time == 0:
            self.experiment_pre_time = float(pre_time or 0.0)

    # ---- offline warm-up (run_offline_pre_and_set_default_state) ----
    # For the helpers that keep the state reset_states() returns to in ``default_state_inits``;
    # the others define clear_offline_default_state themselves.

    _pre_offline_state_inits = None
    _initial_value_links = None

    def _set_states_initialised_by(self, var_idx, val, keep_states=()):
        """Start every state the model initialises from constant ``var_idx`` at ``val``, except
        those indexed in ``keep_states``, and return the indices of the states set. After an
        offline warm-up reset_states() still returns to the warm-up's end state, as in Myokit's
        helper."""
        if self._initial_value_links is None:
            self._initial_value_links = initial_value_links(self.model)
        moved = {state_idx for state_idx, source_idx in self._initial_value_links.items()
                 if source_idx == var_idx and state_idx not in keep_states}
        self._start_states_at(dict.fromkeys(moved, float(val)))
        return moved

    def _set_states_computed_from(self, variables, changed, keep_states=()):
        """Refresh the computed constants in ``variables``, and start the states the model
        computes from a constant in ``changed`` (variable indices) at their new values, except
        those indexed in ``keep_states``. Return the indices of the states set."""
        starts = {idx: val for idx, val in
                  computed_initial_states(self.model, variables, changed).items()
                  if idx not in keep_states}
        self._start_states_at(starts)
        return set(starts)

    def starts_states_only(self, name):
        """Whether ``name`` is a constant that only sets where states start. For the helpers of
        generated Python models; False where ``_resolve_name`` has no kind 'var' (libOpenCOR)."""
        kind, idx = self._resolve_name(name)
        return kind == 'var' and starts_states_only(self.model, idx)

    def state_start_equations(self, name):
        """``{state: [(left, right), ...]}``: the states constant ``name`` starts and the
        equations each start is computed by (``computed_states.state_start_equations``). Empty
        for a helper with no model to read (emulators) or no kind 'var' (libOpenCOR)."""
        resolve = getattr(self, '_resolve_name', None)
        kind, idx = resolve(name) if resolve is not None else (None, None)
        return state_start_equations(self.model, idx) if kind == 'var' else {}

    def _start_states_at(self, starts):
        for state_idx, val in starts.items():
            self.states[state_idx] = val
            if self._pre_offline_state_inits is None:
                self.default_state_inits[state_idx] = val

    def has_offline_default_state(self):
        """Whether reset_states() returns to an offline warm-up's end state."""
        return self._pre_offline_state_inits is not None

    def clear_offline_default_state(self):
        """Forget an offline warm-up: reset_states() returns to the model's initial values."""
        saved = self._pre_offline_state_inits
        if saved is None:
            return
        self._pre_offline_state_inits = None
        self.default_state_inits = list(saved)
        self.reset_states()

    #: called when the helper has put every parameter back at the model's stored value
    #: (``derivations.runtime`` sets the outputs of the model's python derivations again)
    after_restoring_model_values = None

    def _restore_model_values(self):
        """``_init_state()``: every state and constant at the model's stored value, then
        ``after_restoring_model_values``."""
        self._init_state()
        if self.after_restoring_model_values is not None:
            self.after_restoring_model_values()

    def _reset_keeping_offline_warm_state(self):
        """``_restore_model_values()`` for reset_and_clear, keeping an offline warm-up's end state as the
        state reset_states() returns to.

        _init_state() rebuilds ``default_state_inits`` from the model's initial values, so
        calling it bare dropped the warm-up after the first evaluation: ProtocolExecutor calls
        reset_and_clear after every experiment, and every later evaluation then started cold
        (Lotka-Volterra, offline_pre_time 1.3 s: cost 18.8973 on the first evaluation, the cold
        18.8920 on every later one). Myokit's helper re-applies the warm state in reset_states;
        this is the same for the helpers that keep it in ``default_state_inits``.
        """
        warm = None if self._pre_offline_state_inits is None else list(self.default_state_inits)
        self._restore_model_values()
        if warm is not None:
            self.default_state_inits = list(warm)
            self.states = list(warm)

    def _start_offline_warm_up(self):
        """Call first in run_offline_pre_and_set_default_state: the warm-up starts from the
        model's initial values, not from an earlier warm-up's end state."""
        self.clear_offline_default_state()
        self._pre_offline_state_inits = list(self.default_state_inits)
        self.reset_states()

    def get_time(self, include_pre_time=False):
        """The output time points of the current sub-experiment.

        Args:
            include_pre_time: If True, return them on the solver's clock, which starts at the
                beginning of the experiment's warm-up; otherwise relative to the end of it.
        """
        if include_pre_time:
            return self.tSim
        return self.tSim - self.experiment_pre_time
