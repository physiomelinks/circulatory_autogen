"""Several param_ids calibrated together, over one parameter vector.

A joint calibration fits the experiments of several param_ids at once, each on its own model,
obs_data and params_for_id, with some of their entries tied to one value: the cost an optimiser
sees is the mean over every weighted observable of them all, as one param_id's is over its own
(``ParamID.get_cost_obs_and_pred_from_params``). The joint vector has one slot per tied group of
entries and one per entry no tie names.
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

    def get_lnlikelihood_lnprior_from_params(self, param_vals):
        raise NotImplementedError('a joint calibration has no posterior to sample: its '
                                  'optimiser calibrates it, and an MCMC is run on one model.')

    def set_best_param_vals(self, param_vals):
        self.best_param_vals = np.asarray(param_vals, dtype=float)
