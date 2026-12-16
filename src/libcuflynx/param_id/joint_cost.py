"""Several param_ids calibrated together, over one parameter vector.

A joint calibration fits the experiments of several param_ids at once, each on its own model,
obs_data and params_for_id, with some of their entries tied to one value: the cost an optimiser
sees is the mean over every weighted observable of them all, as one param_id's is over its own
(``ParamID.get_cost_obs_and_pred_from_params``). The joint vector has one slot per tied group of
entries and one per entry no tie names.

Its log posterior is the sum of the parts' log likelihoods (each part's data are independent of
the others') plus one prior term per slot: a tied slot's entries must have the same prior, and
it is counted once, inside every entry's bounds. Built from parts that are ``MCMC`` objects
(``MCMC.from_param_id``), each likelihood is the one that part's own MCMC samples.
"""
import numpy as np


class JointCost:
    """The ``cost_obj`` an optimiser calibrates (``ParamID.make_optimiser``) for the param_ids
    ``parts``, over the joint vector.

    Args:
        parts: the ParamIDs.
        slots: for each part, the joint slot of each of its entries, in its params_for_id order.
        param_init: the start of the joint vector.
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
                raise ValueError(f'slots {slot.tolist()} are not all of the joint vector\'s '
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
                raise ValueError(f'joint slot {k} ties entries with different priors '
                                 f'{sorted(specs, key=str)}; give them the same prior.')
            for i, j in entries:
                for indices, _ in getattr(self.parts[i], 'joint_priors', None) or []:
                    if j in list(indices):
                        raise ValueError(f'joint slot {k} is tied and under a joint prior of a '
                                         f'part, which would count it once per part.')
        self._priors_checked = True

    def part_vals(self, param_vals, index):
        """Part ``index``'s vector at the joint ``param_vals``."""
        return np.asarray(param_vals, dtype=float).ravel()[self.slots[index]]

    def _mean(self, costs):
        costs = np.asarray(costs, dtype=float)
        if not np.all(np.isfinite(costs)):
            return np.inf
        return float(np.dot(costs, self.weights) / sum(self.weights))

    def part_costs(self, param_vals):
        """Each part's own cost at the joint ``param_vals``."""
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
