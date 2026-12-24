'''
Python derivations at run time.

A generated model's python derivations stay outside the model: their outputs are parameters of
it, and their inputs parameters too (a model parameter, or the derivation's own
``derivation_<name>/<symbol>`` for an obs_data number or a fixed constant). An obs_data series
input is not a parameter: generation copies its data into the file and the function gets it,
as numpy arrays, on every call. Generation lists them in ``<prefix>_python_derivations.json``
beside the model (:mod:`.embed`), and ``get_simulation_helper`` attaches them to the model's
simulation helper (:func:`attach_python_derivations`): each runs once then, and again after a
``set_param_vals`` that changes the value of a parameter it reads, and its outputs are set too.
A calibration of a parameter a derivation sets starts from the value that first run gave it
(:meth:`PythonDerivations.start_value`), not the model's.
So a calibration may vary the inputs and constants of a python derivation, by any method, and a
derivation none of whose parameters a calibration changes runs once per helper.

The function is not part of the model's equations, so a gradient method cannot differentiate
through it: ``ParamID.get_gradient`` takes the gradient for a calibrated parameter a python
derivation reads by central finite differences on the cost (:func:`fd_entries`), and the exact
gradient for the rest.
'''

import copy
import json
import math
import os

import numpy as np

from libcuflynx.derivations.embed import RUNTIME_SUFFIX
from libcuflynx.derivations.python_method import (DerivationFunctionError,
                                                  derivation_function)
from libcuflynx.errors import CAInputError
from libcuflynx.schemas import PYTHON_DERIVATIONS_SCHEMA
from libcuflynx.schemas.validation import validate
from libcuflynx.solver_wrappers.param_grouping import pair_names_with_values
from libcuflynx.utilities.parameter_names import model_name, output_model_name


def _read_only(values):
    '''``values`` as a float array a derivation function cannot change: every call gets it.'''
    array = np.asarray(values, dtype=np.float64)
    array.setflags(write=False)
    return array


def runtime_file_for(model_path):
    '''``<prefix>_python_derivations.json`` beside the generated model ``model_path``
    (``<prefix>.cellml``, ``<prefix>.py``, ...).'''
    directory, base = os.path.split(str(model_path))
    return os.path.join(directory, os.path.splitext(base)[0] + RUNTIME_SUFFIX)


class PythonDerivations:
    '''The python derivations of a generated model (:func:`runtime_file_for`), with the values
    of the parameters they read and set, as last set.'''

    def __init__(self, path):
        with open(path, encoding='utf-8') as f:
            doc = json.load(f)
        validate(PYTHON_DERIVATIONS_SCHEMA, doc, source=str(path), what='python derivations file')
        base_dir = os.path.dirname(os.path.abspath(path))
        self.entries = [dict(entry, function=derivation_function(entry['python'], base_dir),
                             kept=set(entry.get('kept_outputs', ())),
                             series={s: {k: _read_only(v) for k, v in data.items()}
                                     for s, data in entry.get('series', {}).items()})
                        for entry in doc['derivations']]
        #: model name -> the name to give the simulation helper, of every parameter a
        #: derivation reads or sets (a global's plain name as global/<name>)
        self.helper_names = {}
        for e in self.entries:
            for key in ('inputs', 'outputs'):
                e[key] = {s: self._key(name) for s, name in e[key].items()}
        #: every model parameter (model name) a derivation reads
        self.inputs = {name for e in self.entries for name in e['inputs'].values()}
        #: every model parameter (model name) a derivation sets
        self.outputs = {name for e in self.entries for name in e['outputs'].values()}
        #: model name -> units, of every parameter a derivation sets
        self.output_units = {name: e['units'].get(s, '') for e in self.entries
                             for s, name in e['outputs'].items()}
        self.values = {}
        #: model name -> the value the first run gave it, of every parameter a derivation sets
        self.start = {}
        self._resolve = None
        self._by_variable = {}

    def use_names_of(self, helper):
        '''Read names from here on as ``helper`` (the simulation helper) does, so that every name
        it takes for a parameter, such as the generated model's own
        ``parameters/C_T_systemic_T``, is that parameter here too.'''
        self._resolve = helper._resolve_name
        self._by_variable = {self._resolve(helper_name): key
                             for key, helper_name in self.helper_names.items()}
        self._by_variable.pop((None, None), None)  # a name the model does not have

    def _key(self, file_name):
        key = model_name(file_name)
        self.helper_names[key] = file_name if '/' in file_name else 'global/' + file_name
        return key

    def key(self, name):
        '''The model name of a parameter as ``set_param_vals`` takes it (``systemic_T/C_T``,
        ``C_T_systemic_T`` or ``parameters/C_T_systemic_T``).'''
        key = self._by_variable.get(self._resolve(name)) if self._resolve else None
        return key or model_name(output_model_name(name))

    def refuse_trace(self, name, value):
        '''Raise when ``value`` is a protocol trace's name and a derivation reads parameter
        ``name``: its function is called between runs, so its outputs cannot follow a trace.'''
        if not isinstance(value, str):
            return
        for e in self.entries:
            if self.key(name) in e['inputs'].values():
                raise CAInputError(
                    f"params_to_change gives '{name}' the protocol trace '{value}', but the python "
                    f"derivation '{e['name']}' ({e['python']}) reads '{name}'. A python derivation "
                    f"runs between simulations, so its outputs cannot follow a trace. Write "
                    f"'{e['name']}' as a CellML derivation, which is part of the model's equations.")

    def update(self, param_names, param_vals, run_all=False, derive=()):
        '''Take the values ``set_param_vals`` was given (names and values as it takes them) and
        evaluate every derivation (``run_all``) or every one that reads a value that changed, or
        reads an output of one evaluated here. ``derive`` (model names of outputs) are evaluated
        whether or not an input changed. Returns ``(names, values)`` of the outputs to set,
        named for the helper; empty when no input changed (setting a value it already has does
        not run a derivation). A value that is not a number (a
        symbol) is not taken; a protocol trace for an input is refused (:meth:`refuse_trace`).'''
        changed = set()
        for name_or_list, value_or_list in zip(param_names, param_vals):
            for name, value in pair_names_with_values(name_or_list, value_or_list):
                self.refuse_trace(name, value)
                name = self.key(name)
                if name not in self.values:
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError, RuntimeError):  # RuntimeError: a CasADi symbol
                    continue
                if value != self.values[name]:
                    self.values[name] = value
                    changed.add(name)
        names, values = [], []
        for e in self.entries:
            wanted = set(e['outputs'].values())
            if not (run_all or changed.intersection(e['inputs'].values())):
                wanted.intersection_update(derive)
            if not wanted:
                continue
            result = e['function']({**{s: self.values[n] for s, n in e['inputs'].items()},
                                    **{s: dict(data) for s, data in e['series'].items()}},
                                   dict(e['units']))
            # an output whose parameter is kept (calibrated, set by hand) is not set
            if not isinstance(result, dict) or \
                    not set(e['outputs']) <= set(result) <= set(e['outputs']) | e['kept']:
                raise DerivationFunctionError(
                    f"python derivation '{e['name']}' ({e['python']}) returned "
                    f"{sorted(result) if isinstance(result, dict) else type(result).__name__}; "
                    f"its outputs are {sorted(set(e['outputs']) | e['kept'])}.")
            for symbol, name in e['outputs'].items():
                if name not in wanted:
                    continue
                value = float(result[symbol])
                if not math.isfinite(value):
                    raise DerivationFunctionError(
                        f"python derivation '{e['name']}': output '{symbol}' is {value} with "
                        f"inputs {({s: self.values[n] for s, n in e['inputs'].items()})}.")
                self.values[name] = value
                changed.add(name)
                names.append(self.helper_names[name])
                values.append(value)
        return names, values

    def start_value(self, name, value):
        '''The value parameter ``name`` starts at: a derivation's output, the value the first run
        gave it; another parameter, ``value`` (its value in the model).'''
        return self.start.get(self.key(name), value)

    def downstream(self, param_names):
        '''The outputs (model names) that depend on any of ``param_names``, also through another
        derivation.'''
        reached = {self.key(name) for name in param_names}
        found = set()
        while True:
            new = {name for e in self.entries if reached.intersection(e['inputs'].values())
                   for name in e['outputs'].values()} - found
            if not new:
                return found
            found |= new
            reached |= new

    def changed_by(self, param_names):
        '''The outputs (model names) that setting ``param_names`` sets or changes.'''
        return self.downstream(param_names) | self.outputs.intersection(
            map(self.key, param_names))

    def take_out_derived(self, param_names, param_vals):
        '''``(names, values, derive)``: the names and values without each output given None, which
        ``derive`` holds (model names): None there is the value its derivation gives.'''
        names, values, derive = [], [], set()
        for name, value in zip(param_names, param_vals):
            if value is None and isinstance(name, str) and self.key(name) in self.outputs:
                derive.add(self.key(name))
            else:
                names.append(name)
                values.append(value)
        return names, values, derive

    def evaluate(self, param_names, param_vals, then=()):
        '''``{helper name: value}`` of every parameter a derivation sets, with every derivation
        run at the values last set, ``param_names`` set to ``param_vals`` over them (names and
        values as ``set_param_vals`` takes them), and each ``(names, values)`` of ``then`` set
        after them in turn. The values kept here, and so the helper, are not changed.'''
        other = copy.copy(self)
        other.values = dict(self.values)
        other.update(param_names, param_vals, run_all=True)
        for names, values in then:
            names, values, derive = self.take_out_derived(names, values)
            other.update(names, values, derive=derive)
        return {self.helper_names[name]: other.values[name] for name in sorted(self.outputs)}


def attach_python_derivations(helper, model_path):
    '''Give ``helper`` (a SimulationHelper of the generated model ``model_path``) the model's
    python derivations, when it has any: each runs once now, from the values the helper starts
    with, and its ``set_param_vals`` (and a CasADi or AADC helper's
    ``_create_param_subset``) then also sets the outputs of every derivation that reads a
    parameter it set; an output given None there is set to what its derivation gives. A helper whose reset puts the model's stored values back takes the values
    of that first run again. ``helper.python_derivations`` is the :class:`PythonDerivations`.
    A protocol whose trace drives a parameter a derivation reads is refused.
    A model without python derivations leaves ``helper`` as it is (read the attribute with
    ``getattr(helper, 'python_derivations', None)``). Returns ``helper``.'''
    path = runtime_file_for(model_path) if model_path else None
    if path is None or not os.path.isfile(path):
        return helper
    runtime = PythonDerivations(path)
    runtime.use_names_of(helper)
    names = sorted(runtime.inputs | runtime.outputs)
    runtime.values = {name: float(value) for name, value in zip(
        names, helper.get_init_param_vals([runtime.helper_names[n] for n in names]))}
    set_param_vals = helper.set_param_vals
    # every derivation runs once, so its outputs start from its inputs' values
    outputs, values = runtime.update([], [], run_all=True)
    if outputs:
        set_param_vals(outputs, values)
    runtime.start = {name: runtime.values[name] for name in runtime.outputs}
    start_values = dict(runtime.values)

    def start_again():
        runtime.values = dict(start_values)
        if outputs:
            set_param_vals(outputs, values)

    helper.after_restoring_model_values = start_again

    def set_with_derivations(param_names, param_vals, change_states=True):
        param_names, param_vals, derive = runtime.take_out_derived(param_names, param_vals)
        set_param_vals(param_names, param_vals, change_states=change_states)
        outputs, values = runtime.update(param_names, param_vals, derive=derive)
        if outputs:
            set_param_vals(outputs, values, change_states=change_states)

    helper.set_param_vals = set_with_derivations
    create_param_subset = getattr(helper, '_create_param_subset', None)
    if create_param_subset is not None:
        def create_with_derivations(param_names, param_vals=None):
            create_param_subset(param_names, param_vals)
            if param_vals is not None:
                outputs, values = runtime.update(param_names, param_vals)
                if outputs:
                    set_param_vals(outputs, values)

        helper._create_param_subset = create_with_derivations
    set_protocol_info = getattr(helper, 'set_protocol_info', None)
    if set_protocol_info is not None:
        def set_checked_protocol_info(protocol_info):
            for name, rows in ((protocol_info or {}).get('params_to_change') or {}).items():
                for value in (value for row in rows for value in row):
                    runtime.refuse_trace(name, value)
            set_protocol_info(protocol_info)

        helper.set_protocol_info = set_checked_protocol_info
    helper.python_derivations = runtime
    return helper


def fd_entries(param_id_info, runtime):
    '''The indices of the params_for_id entries one of whose parameters a python derivation of
    ``runtime`` reads: their gradient is taken by finite differences.'''
    if runtime is None:
        return []
    found = []
    for j, names in enumerate(param_id_info['param_names']):
        members = names if isinstance(names, (list, tuple)) else [names]
        if runtime.inputs.intersection(runtime.key(m) for m in members):
            found.append(j)
    return found
