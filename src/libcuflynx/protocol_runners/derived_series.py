"""Derived series: named values computed once from each sub-experiment's outputs.

An obs_data's top-level ``derived_series`` is a list of entries
``{name, operation, operands, operation_kwargs, unit, reject_if_true}``. After each successful
sub-experiment, ``ProtocolExecutor`` evaluates them in order, once, and serves them by name
like model variables: data_items, prediction_items and the saved all-outputs read them as
operands. An entry's value may be a series or a scalar.

- **operands** name model variables (``'time'`` included), earlier entries, or a glob pattern
  (``axon/V__cable_*``), which becomes one 2D array (one row per matching variable, ordered by
  the number in the name, not as text). A pattern matches a component written with or without
  ``_module``, and never a variable named ``time``.
- **operation** is any operation func (core, shipped, or from ``operation_funcs_external_path``),
  called as ``func(*operands, **kwargs)``.
- **operation_kwargs** values are passed as given, except a string, alone or in a list,
  naming an earlier entry (its value) or a string shaped like a model name (``comp/var`` or ``comp.var``) naming a
  parameter, in any spelling the solver accepts (its value in this sub-experiment:
  ``params_to_change``, else the calibrated value, else the model's). Any other string, and
  any kwarg the operation lists in its ``text_kwargs``, is passed as text; a ``comp/var`` name that is not in the model, or names a state, is refused.
  Under CasADi ``do_ad`` a calibrated parameter is its symbol, so the gradient includes it.
- **reject_if_true**: a truthy value rejects the run; it then counts as a failed simulation
  (an infinite cost in calibration, NaN in Sobol SA).
"""
import fnmatch
import inspect
import re

import numpy as np

from libcuflynx.errors import CAInputError
from libcuflynx.solver_wrappers.param_grouping import as_name_list, pair_names_with_values

_GLOB_CHARS = set('*?[')
# A kwarg string read as a model name: identifiers joined by '/' or '.' (comp/var, comp.var).
_MODEL_NAME = re.compile(r'[A-Za-z_]\w*(?:[/.][A-Za-z_]\w*)+')


class RunRejected(Exception):
    """A derived series with ``reject_if_true`` came out true: the run counts as failed."""


def _natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', name)]


def _slash(name):
    return name.replace('.', '/')


def _spellings(name):
    """``name`` with its component written with and without ``_module``, so a pattern matches
    whichever spelling a solver lists."""
    comp, sep, var = name.partition('/')
    if not sep:
        return [name]
    bare = comp[:-len('_module')] if comp.endswith('_module') else comp
    return [name, f'{bare}/{var}', f'{bare}_module/{var}']


def _is_symbolic(value):
    """Whether ``value``, or an entry of a list, is a CasADi symbol or expression."""
    if isinstance(value, (list, tuple)):
        return any(map(_is_symbolic, value))
    return type(value).__module__.partition('.')[0] == 'casadi'


def check_derived_series(entries, item_names=()):
    """Check an obs_data ``derived_series`` list beyond its schema; return it.

    Names are unique and distinct from the obs_data's items, and an operand or a string kwarg
    naming another entry names an earlier one (entries are evaluated in order).
    """
    from libcuflynx.funcs import operation_funcs_user
    seen = []
    for idx, entry in enumerate(entries or []):
        text = getattr(getattr(operation_funcs_user, entry['operation'], None), 'text_kwargs', ())
        name = entry['name']
        where = f"derived_series[{idx}] ({name!r})"
        if name in seen or name in item_names:
            raise CAInputError(f"{where}: the name is already used by another derived series or "
                               f"item; every name in an obs_data must be unique.")
        later = [entry_b['name'] for entry_b in entries[idx:]]
        refs = list(entry['operands']) + [
            v for key, val in (entry.get('operation_kwargs') or {}).items() if key not in text
            for v in (val if isinstance(val, list) else [val]) if isinstance(v, str)]
        for ref in refs:
            if ref in later:
                raise CAInputError(f"{where}: {ref!r} is not an earlier derived series. Entries "
                                   f"are computed in order, so move {ref!r} before this one.")
        seen.append(name)
    return entries


def rejecting_entries(protocol_info):
    """Names of the ``derived_series`` entries with ``reject_if_true``."""
    return [entry['name'] for entry in (protocol_info or {}).get('derived_series') or []
            if entry.get('reject_if_true')]


def refuse_derived_operands(pid, what, rejects_too=False):
    """Raise CAInputError when a gradient backend that cannot see derived series meets one.

    Refused: a data item reading a derived series (its operand would be dropped or wrong), and
    with ``rejects_too`` an entry with ``reject_if_true`` (a backend computing its own cost would
    give a finite cost for a rejected run). ``what`` names the backend in the message.
    """
    protocol_info = getattr(pid, 'protocol_info', None)
    names = {entry['name'] for entry in (protocol_info or {}).get('derived_series') or []}
    if not names:
        return
    read = list(dict.fromkeys(v for operands in pid.obs_info['operands'] for v in operands
                              if v in names))
    if read:
        raise CAInputError(
            f"{what} cannot differentiate through the derived series {read} the data items "
            f"read. Set do_ad to false (finite differences), or use model_type casadi_python.")
    rejects = rejecting_entries(protocol_info) if rejects_too else []
    if rejects:
        raise CAInputError(
            f"{what} cannot apply reject_if_true of the derived series {rejects}. Set do_ad "
            f"to false (finite differences).")


def refuse_symbolic_rejects(protocol_info):
    """Raise CAInputError for a ``reject_if_true`` entry in CasADi's symbolic cost: its graph
    is built once and evaluated at other parameter values, so it cannot reject a run."""
    rejects = rejecting_entries(protocol_info)
    if rejects:
        raise CAInputError(
            f"CasADi's symbolic cost (gradient optimisers such as sp_minimize, and do_ad) cannot "
            f"apply reject_if_true of the derived series {rejects}. Use a gradient-free "
            f"optimiser (CMA-ES, genetic_algorithm), or a cellml model with do_ad false.")


class DerivedSeries:
    """The entries of one obs_data, bound to a simulation helper and operation funcs."""

    def __init__(self, entries, sim_helper, operation_funcs_dict):
        self.entries = entries
        self.names = [entry['name'] for entry in entries]
        self._sim_helper = sim_helper
        self._resolve = getattr(sim_helper, '_resolve_name', None)
        self._keys = {}
        variable_names = [n for n in map(_slash, sim_helper.get_all_variable_names())
                          if n != 'time']
        for idx, name in enumerate(self.names):
            if name == 'time' or _slash(name) in variable_names or self._resolves(name):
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
                    matched = sorted(
                        (n for n in variable_names if n.rpartition('/')[2] != 'time'
                         and any(fnmatch.fnmatchcase(each, _slash(operand))
                                 for each in _spellings(n))),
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
        for idx, (entry, func) in enumerate(zip(entries, self._funcs)):
            try:
                inspect.signature(func).bind(*entry['operands'],
                                             **(entry.get('operation_kwargs') or {}))
            except TypeError as err:
                raise CAInputError(
                    f"derived_series[{idx}] ({entry['name']!r}): its operands and "
                    f"operation_kwargs do not fit the operation {entry['operation']!r}: "
                    f"{err}.") from None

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
            args = [values[ref] if kind == 'derived'
                    else [model_values[n] for n in ref] if kind == 'stack' else model_values[ref]
                    for kind, ref in operands]
            text = getattr(func, 'text_kwargs', ())
            kwargs = {key: val if key in text else self._kwarg(entry, val, values, param_values)
                      for key, val in (entry.get('operation_kwargs') or {}).items()}
            try:
                value = func(*[np.vstack([np.asarray(row, dtype=float) for row in arg])
                               if kind == 'stack' else arg
                               for (kind, _), arg in zip(operands, args)], **kwargs)
            except CAInputError as err:
                raise CAInputError(f"derived series {entry['name']!r}: {err}") from err
            except Exception as err:
                if not (_is_symbolic(args) or _is_symbolic(list(kwargs.values()))):
                    raise
                raise CAInputError(
                    f"derived series {entry['name']!r}: the operation {entry['operation']!r} does "
                    f"not work in CasADi's symbolic cost (gradient optimisers such as sp_minimize, "
                    f"and do_ad). Use a gradient-free optimiser (CMA-ES, genetic_algorithm), or a "
                    f"cellml model with do_ad false.") from err
            if entry.get('reject_if_true') and bool(np.any(value)):
                raise RunRejected(f"derived series {entry['name']!r} rejected the run")
            values[entry['name']] = value
        return values

    def _resolves(self, name):
        return self._resolve is not None and self._key(name)[0] is not None

    def _key(self, name):
        """The solver's (kind, id) of a model name, the same for all its spellings; (None, name)
        when it does not resolve."""
        if name not in self._keys:
            key = self._resolve(name) if self._resolve is not None else (None, None)
            self._keys[name] = key if key[0] is not None else (None, name)
        return self._keys[name]

    def _kwarg(self, entry, val, values, param_values):
        if isinstance(val, list):
            return [self._kwarg(entry, each, values, param_values) for each in val]
        if not isinstance(val, str):
            return val
        if val in values:
            return values[val]
        if not _MODEL_NAME.fullmatch(val):
            return val   # text, such as an expression
        key = self._key(val)
        if key[0] in ('state', 'alg'):
            raise CAInputError(
                f"derived series {entry['name']!r}: kwarg {val!r} is a state or a computed "
                f"variable, which has no single value; pass it as an operand instead.")
        by_key = {self._key(name): value for name, value in param_values.items()}
        runtime = getattr(self._sim_helper, 'python_derivations', None)
        if key in by_key:
            value = by_key[key]
        elif runtime is not None and runtime.key(val) in runtime.outputs & runtime.values.keys():
            value = runtime.values[runtime.key(val)]   # what the derivation gave, on every backend
        else:
            try:
                value = self._sim_helper.get_init_param_vals([val])[0]
            except (ValueError, KeyError):
                if '/' in val:
                    raise CAInputError(
                        f"derived series {entry['name']!r}: kwarg {val!r} names no model "
                        f"variable or parameter.") from None
                return val   # text with a '.', such as a file name
        if isinstance(value, str):
            raise CAInputError(
                f"derived series {entry['name']!r}: kwarg parameter {val!r} follows the protocol "
                f"trace {value!r} here, so it has no single value.")
        if not isinstance(value, (list, tuple, np.ndarray, int, float, np.number)):
            return value   # a symbol (CasADi do_ad)
        value = np.asarray(value)
        return value.item() if value.size == 1 else value


def current_param_values(protocol_info, exp_idx, sub_idx, id_param_names=None,
                         id_param_vals=None, symbol_of=None, null_values=None):
    """``{name: value}`` of the parameters a sub-experiment sets: the calibrated ones, then its
    ``params_to_change`` (which win, as they are set after).

    ``symbol_of(name)``, when given, is a calibrated parameter's symbol (CasADi ``do_ad``) or
    None; a symbol stands in for the number so the gradient includes it. A ``null``
    params_to_change value takes ``null_values[key]`` (``protocol_executor.derived_null_values``:
    the model's value) when it has the key, else the name is left out: a calibrated name keeps its
    value (or symbol), and a python derivation's output is read as the derived value.
    """
    values = {}
    for names, val in zip(id_param_names or [], id_param_vals if id_param_vals is not None
                          else []):
        for name, number in pair_names_with_values(names, val):
            symbol = symbol_of(name) if symbol_of is not None else None
            values[name] = number if symbol is None else symbol
    for name, per_exp in (protocol_info.get('params_to_change') or {}).items():
        value = per_exp[exp_idx][sub_idx]
        for each in as_name_list(name):
            if value is not None:
                values[each] = value
            elif each not in values and name in (null_values or {}):
                values[each] = null_values[name]
    return values


def always_overridden(names, protocol_info):
    """True when ``params_to_change`` gives every name in ``names`` (a calibrated entry: a name
    or a list of them) a value in every sub-experiment, so no run uses the entry's value."""
    fixed = set()
    for key, per_exp in ((protocol_info or {}).get('params_to_change') or {}).items():
        # null is the model's value, so the calibrated one.
        if all(value is not None for row in per_exp for value in row):
            fixed.update(s for each in as_name_list(key) for s in _spellings(_slash(each)))
    return all(_slash(name) in fixed for name in as_name_list(names))
