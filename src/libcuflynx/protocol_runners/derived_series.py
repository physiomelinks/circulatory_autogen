"""Derived series: named values computed once from each sub-experiment's outputs.

An obs_data's top-level ``derived_series`` is a list of entries
``{name, operation, operands, operation_kwargs, unit, reject_if_true}``. After each successful
sub-experiment, ``ProtocolExecutor`` evaluates them in order, once, and serves them by name
like model variables: data_items, prediction_items and the saved all-outputs read them as
operands. An entry's value may be a series or a scalar.

- **operands** name model variables (``'time'`` included), earlier entries, or a glob pattern
  (``axon/V__cable_*``), which becomes one 2D array (one row per matching variable, ordered by
  the number in the name, not as text).
- **operation** is any operation func (core, shipped, or from ``operation_funcs_external_path``),
  called as ``func(*operands, **kwargs)``.
- **operation_kwargs** values are passed as given, except a string naming an earlier entry
  (its value) or a parameter (its value in this sub-experiment: ``params_to_change``, else the
  calibrated value, else the model's).
- **reject_if_true**: a truthy value rejects the run; it then counts as a failed simulation
  (an infinite cost in calibration, NaN in Sobol SA).
"""
import fnmatch
import re

import numpy as np

from libcuflynx.errors import CAInputError
from libcuflynx.solver_wrappers.param_grouping import as_name_list, pair_names_with_values

_GLOB_CHARS = set('*?[')


class RunRejected(Exception):
    """A derived series with ``reject_if_true`` came out true: the run counts as failed."""


def _natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', name)]


def _slash(name):
    return name.replace('.', '/')


def check_derived_series(entries, item_names=()):
    """Check an obs_data ``derived_series`` list beyond its schema; return it.

    Names are unique and distinct from the obs_data's items, and an operand or a string kwarg
    naming another entry names an earlier one (entries are evaluated in order).
    """
    seen = []
    for idx, entry in enumerate(entries or []):
        name = entry['name']
        where = f"derived_series[{idx}] ({name!r})"
        if name in seen or name in item_names:
            raise CAInputError(f"{where}: the name is already used by another derived series or "
                               f"item; every name in an obs_data must be unique.")
        later = [entry_b['name'] for entry_b in entries[idx:]]
        refs = list(entry['operands']) + [
            v for v in (entry.get('operation_kwargs') or {}).values() if isinstance(v, str)]
        for ref in refs:
            if ref in later:
                raise CAInputError(f"{where}: {ref!r} is not an earlier derived series. Entries "
                                   f"are computed in order, so move {ref!r} before this one.")
        seen.append(name)
    return entries


class DerivedSeries:
    """The entries of one obs_data, bound to a simulation helper and operation funcs."""

    def __init__(self, entries, sim_helper, operation_funcs_dict):
        self.entries = entries
        self.names = [entry['name'] for entry in entries]
        self._sim_helper = sim_helper
        variable_names = [n for n in map(_slash, sim_helper.get_all_variable_names())
                          if n != 'time']
        for idx, name in enumerate(self.names):
            if _slash(name) in variable_names or name == 'time':
                raise CAInputError(
                    f"derived_series[{idx}] ({name!r}): the name is a model variable or "
                    f"parameter, which it would hide; give the entry another name.")
        self._operands = []   # per entry: list of ('derived'|'model'|'stack', name or names)
        model_names = []
        for idx, entry in enumerate(entries):
            if entry['operation'] not in operation_funcs_dict:
                raise CAInputError(
                    f"derived_series[{idx}] ({entry['name']!r}): unknown operation "
                    f"{entry['operation']!r}. Define it in operation_funcs_external_path.")
            operands = []
            for operand in entry['operands']:
                if operand in self.names[:idx]:
                    operands.append(('derived', operand))
                elif _GLOB_CHARS & set(operand):
                    matched = sorted(fnmatch.filter(variable_names, _slash(operand)),
                                     key=_natural_key)
                    if not matched:
                        raise CAInputError(
                            f"derived_series[{idx}] ({entry['name']!r}): no model variable "
                            f"matches {operand!r}.")
                    operands.append(('stack', matched))
                    model_names.extend(matched)
                else:
                    operands.append(('model', operand))
                    model_names.append(operand)
            self._operands.append(operands)
        self.model_names = list(dict.fromkeys(model_names))
        self._funcs = [operation_funcs_dict[entry['operation']] for entry in entries]

    def compute(self, model_values, param_values):
        """Every entry's value, by name, for one sub-experiment.

        Args:
            model_values: ``{name: array}`` holding at least ``self.model_names``.
            param_values: ``{name: value}`` of the parameters set for this sub-experiment;
                a parameter not there is read from the model.

        Raises:
            RunRejected: an entry with ``reject_if_true`` is true.
        """
        values = {}
        for entry, operands, func in zip(self.entries, self._operands, self._funcs):
            args = []
            for kind, ref in operands:
                if kind == 'derived':
                    args.append(values[ref])
                elif kind == 'stack':
                    args.append(np.vstack([np.asarray(model_values[n], dtype=float) for n in ref]))
                else:
                    args.append(model_values[ref])
            kwargs = {key: self._kwarg(entry, val, values, param_values)
                      for key, val in (entry.get('operation_kwargs') or {}).items()}
            value = func(*args, **kwargs)
            if entry.get('reject_if_true') and bool(np.any(value)):
                raise RunRejected(f"derived series {entry['name']!r} rejected the run")
            values[entry['name']] = value
        return values

    def _kwarg(self, entry, val, values, param_values):
        if not isinstance(val, str):
            return val
        if val in values:
            return values[val]
        if val in param_values:
            value = param_values[val]
        else:
            try:
                value = self._sim_helper.get_init_param_vals([val])[0]
            except (ValueError, KeyError):
                return val   # a plain string kwarg
        if isinstance(value, str):
            raise CAInputError(
                f"derived series {entry['name']!r}: kwarg parameter {val!r} follows the protocol "
                f"trace {value!r} here, so it has no single value.")
        return value


def current_param_values(protocol_info, exp_idx, sub_idx, id_param_names=None,
                         id_param_vals=None):
    """``{name: value}`` of the parameters a sub-experiment sets: the calibrated ones, then its
    ``params_to_change`` (which win, as they are set after)."""
    values = {}
    for names, val in zip(id_param_names or [], id_param_vals if id_param_vals is not None
                          else []):
        values.update(pair_names_with_values(names, val))
    for name, per_exp in (protocol_info.get('params_to_change') or {}).items():
        for each in as_name_list(name):
            values[each] = per_exp[exp_idx][sub_idx]
    return values
