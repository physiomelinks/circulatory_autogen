"""Several param_ids calibrated together, over one parameter vector.

A shared fit calibration fits the experiments of several param_ids at once, each on its own model,
obs_data and params_for_id, with some of their entries tied to one value: the cost an optimiser
sees is the mean over every weighted observable of them all, as one param_id's is over its own
(``ParamID.get_cost_obs_and_pred_from_params``). The shared fit vector has one slot per tied group of
entries and one per entry no tie names.

Its log posterior is the sum of the parts' log likelihoods (each part's data are independent of
the others') plus one prior term per slot: a tied slot's entries must have the same prior, and
it is counted once, inside every entry's bounds. Built from parts that are ``MCMC`` objects
(``MCMC.from_param_id``), each likelihood is the one that part's own MCMC samples.
"""
import contextlib

import numpy as np


class SharedFitCost:
    """The ``cost_obj`` an optimiser calibrates (``ParamID.make_optimiser``) for the param_ids
    ``parts``, over the shared fit vector.

    Args:
        parts: the ParamIDs.
        slots: for each part, the shared fit slot of each of its entries, in its params_for_id order.
        param_init: the start of the shared fit vector.
    """

    def __init__(self, parts, slots, param_init):
        if len(parts) != len(slots):
            raise ValueError(f'{len(parts)} parts and {len(slots)} slot maps.')
        self.parts = list(parts)
        self.slots = [np.asarray(s, dtype=int) for s in slots]
        self.param_init = np.asarray(param_init, dtype=float)
        self.num_params = len(self.param_init)
        for part, slot in zip(self.parts, self.slots):
            if len(slot) != len(part.param_id_info['param_names']):
                raise ValueError('a part has a slot per entry of its params_for_id.')
            if len(slot) and (slot.min() < 0 or slot.max() >= self.num_params):
                raise ValueError(f'slots {slot.tolist()} are not all of the shared fit vector\'s '
                                 f'{self.num_params}.')
        self.weights = [float(part._total_weighted_obs_denominator()) for part in self.parts]
        self.best_param_vals = None
        # each slot's entries, as (part, index in the part's params_for_id)
        self.slot_entries = [[] for _ in range(self.num_params)]
        for i, slot in enumerate(self.slots):
            for j, k in enumerate(slot):
                self.slot_entries[k].append((i, j))

    def _check_priors(self):
        """Raise unless each tied slot's entries have one prior, and no part's joint prior
        (a stored posterior) is over a tied slot, which it would count once per part."""
        if getattr(self, '_priors_checked', False):
            return
        for k, entries in enumerate(self.slot_entries):
            if len(entries) < 2:
                continue
            specs = {self.parts[i].prior_spec(j) for i, j in entries}
            if len(specs) > 1:
                raise ValueError(f'shared fit slot {k} ties entries with different priors '
                                 f'{sorted(specs, key=str)}; give them the same prior.')
            for i, j in entries:
                for indices, _ in getattr(self.parts[i], 'joint_priors', None) or []:
                    if j in list(indices):
                        raise ValueError(f'shared fit slot {k} is tied and under a joint prior of a '
                                         f'part, which would count it once per part.')
        self._priors_checked = True

    def part_vals(self, param_vals, index):
        """Part ``index``'s vector at the shared fit ``param_vals``."""
        return np.asarray(param_vals, dtype=float).ravel()[self.slots[index]]

    def _mean(self, costs):
        costs = np.asarray(costs, dtype=float)
        if not np.all(np.isfinite(costs)):
            return np.inf
        return float(np.dot(costs, self.weights) / sum(self.weights))

    def part_costs(self, param_vals):
        """Each part's own cost at the shared fit ``param_vals``."""
        return [part.get_cost_from_params(self.part_vals(param_vals, i))
                for i, part in enumerate(self.parts)]

    def get_cost_from_params(self, param_vals):
        return self._mean(self.part_costs(param_vals))

    def get_cost(self, param_vals):
        return self._mean([part.get_cost(self.part_vals(param_vals, i))
                           for i, part in enumerate(self.parts)])

    def get_gradient(self, param_vals):
        gradient = np.zeros(self.num_params)
        for i, part in enumerate(self.parts):
            part_gradient = np.asarray(part.get_gradient(self.part_vals(param_vals, i)),
                                       dtype=float).ravel()
            # a tied slot collects the gradient of each entry it sets
            np.add.at(gradient, self.slots[i], part_gradient * self.weights[i])
        return gradient / sum(self.weights)

    def get_cost_and_gradient(self, param_vals):
        return self.get_cost(param_vals), self.get_gradient(param_vals)

    def get_lnprior_from_params(self, param_vals):
        """One prior term per slot (its first entry's), -inf outside any entry's bounds, plus
        each part's joint priors."""
        self._check_priors()
        param_vals = np.asarray(param_vals, dtype=float).ravel()
        lnprior = 0.0
        for k, entries in enumerate(self.slot_entries):
            terms = [self.parts[i].lnprior_term(j, param_vals[k]) for i, j in entries]
            if not np.all(np.isfinite(terms)):
                return -np.inf
            lnprior += terms[0]
        for i, part in enumerate(self.parts):
            term = part.joint_lnprior(self.part_vals(param_vals, i))
            if not np.isfinite(term):
                return -np.inf
            lnprior += term
        return lnprior

    def get_lnlikelihood_from_params(self, param_vals):
        return float(sum(part.get_lnlikelihood_from_params(self.part_vals(param_vals, i))
                         for i, part in enumerate(self.parts)))

    def get_lnlikelihood_lnprior_from_params(self, param_vals):
        lnprior = self.get_lnprior_from_params(param_vals)
        if not np.isfinite(lnprior):
            return -np.inf
        return lnprior + self.get_lnlikelihood_from_params(param_vals)

    def set_best_param_vals(self, param_vals):
        self.best_param_vals = np.asarray(param_vals, dtype=float)


def shared_fit_mcmc(engines, slots, at, param_id_info, UQ_options, output_dir,
               calibration_output_dir=None):
    """An MCMC over the joint posterior of the param_ids ``engines`` (each part an ``MCMC``
    built from its engine, so each likelihood is the one its own MCMC samples), started at the
    shared fit vector ``at``. ``param_id_info`` names the shared fit slots (``param_names``,
    ``param_mins``, ``param_maxs``); the chain and statistics go in ``output_dir``, and
    ``calibration_output_dir`` holds the shared fit's ``best_cost.npy``."""
    from libcuflynx.param_id.paramID import MCMC
    from libcuflynx.utilities.utility_funcs import Normalise_class

    class SharedFitMCMC(MCMC):
        """``MCMC``'s sampling, chain and statistics, with the joint posterior ``self.shared_fit``
        in place of one param_id's."""

        def get_lnlikelihood_lnprior_from_params(self, param_vals, reset=True):
            return self.shared_fit.get_lnlikelihood_lnprior_from_params(param_vals)

        def can_batch_costs(self):
            return False

        def get_cost_and_obs_from_params(self, param_vals, reset=True):
            return np.array([self.shared_fit.get_cost_from_params(param_vals)]), None

        @contextlib.contextmanager
        def calibration_weighting(self):
            with contextlib.ExitStack() as stack:
                for part in self.shared_fit.parts:
                    stack.enter_context(part.calibration_weighting())
                yield

    parts = [MCMC.from_param_id(engine, dict(UQ_options)) for engine in engines]
    at = np.asarray(at, dtype=float)
    obj = SharedFitMCMC.__new__(SharedFitMCMC)
    obj.__dict__.update(parts[0].__dict__)
    obj.shared_fit = SharedFitCost(parts, slots, at)
    obj.num_params = len(at)
    obj.param_id_info = param_id_info
    obj.param_norm_obj = Normalise_class(param_id_info['param_mins'],
                                         param_id_info['param_maxs'])
    obj.best_param_vals, obj.best_cost = at, np.inf
    obj.output_dir, obj.calibration_output_dir = output_dir, calibration_output_dir
    obj._init_mcmc(dict(UQ_options), DEBUG=getattr(parts[0], 'DEBUG', False))
    return obj
