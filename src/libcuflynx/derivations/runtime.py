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

A value given for an output wins over its derivation. A calibration of an output overrides the
derivation for the whole run, with a warning, and one of both an input and an output of the same
derivation is refused (:func:`set_calibrated`). An output set in the same call as an input (a
protocol's ``params_to_change``) keeps the value given.

The function is not part of the model's equations, so a gradient method cannot differentiate
through it: ``ParamID.get_gradient`` takes the gradient for a calibrated parameter a python
derivation reads by central finite differences on the cost (:func:`fd_entries`), and the exact
gradient for the rest.
'''

import copy
import json
import math
import os
import warnings

import numpy as np

from libcuflynx.derivations.embed import RUNTIME_SUFFIX
from libcuflynx.derivations.python_method import (DerivationFunctionError,
                                                  derivation_function)
from libcuflynx.errors import CAInputError
from libcuflynx.schemas import PYTHON_DERIVATIONS_SCHEMA
from libcuflynx.schemas.validation import validate
from libcuflynx.solver_wrappers.param_grouping import pair_names_with_values
from libcuflynx.utilities.mpi_utils import get_MPI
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
        #: every output (model name) a calibration sets: its derivation does not set it
        self.calibrated = set()

    def _key(self, file_name):
        key = model_name(file_name)
        self.helper_names[key] = file_name if '/' in file_name else 'global/' + file_name
        return key

    @staticmethod
    def key(name):
        '''The model name of a parameter as ``set_param_vals`` takes it (``systemic_T/C_T`` or
        ``C_T_systemic_T``).'''
        return model_name(output_model_name(name))

    def update(self, param_names, param_vals, run_all=False):
        '''Take the values ``set_param_vals`` was given (names and values as it takes them) and
        evaluate every derivation (``run_all``) or every one that reads a value that changed, or
        reads an output of one evaluated here. Returns ``(names, values)`` of the outputs to set,
        named for the helper; empty when no input changed (setting a value it already has does
        not run a derivation). An output that is itself given, or calibrated, keeps its value. A
        value that is not a number (a symbol) is not taken.'''
        changed, given = set(), set(self.calibrated)
        for name_or_list, value_or_list in zip(param_names, param_vals):
            for name, value in pair_names_with_values(name_or_list, value_or_list):
                name = self.key(name)
                if name not in self.values:
                    continue
                given.add(name)
                try:
                    value = float(value)
                except (TypeError, ValueError, RuntimeError):  # RuntimeError: a CasADi symbol
                    continue
                if value != self.values[name]:
                    self.values[name] = value
                    changed.add(name)
        names, values = [], []
        for e in self.entries:
            if not (run_all or changed.intersection(e['inputs'].values())):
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
                if name in given:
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

    def set_calibrated(self, param_names):
        '''Take the parameters a calibration sets (the ``param_names`` of its params_for_id
        entries). An output among them is no longer set by its derivation; one with an input or
        a constant of the same derivation is a CAInputError. Returns the outputs overridden,
        ``{helper name: derivation name}``.'''
        calibrated = {self.key(name) for names in param_names
                      for name in (names if isinstance(names, (list, tuple)) else [names])}
        overridden = {}
        for e in self.entries:
            inputs, outputs = ([self.helper_names[n] for n in e[key].values() if n in calibrated]
                               for key in ('inputs', 'outputs'))
            if inputs and outputs:
                raise CAInputError(
                    f"params_for_id calibrates both {', '.join(inputs)} and "
                    f"{', '.join(outputs)}, but the python derivation '{e['name']}' calculates "
                    f"{', '.join(outputs)} from {', '.join(inputs)}. Calibrate the input, and "
                    f"the derivation gives the output, or calibrate the output, which overrides "
                    f"the derivation.")
            overridden.update(dict.fromkeys(outputs, e['name']))
        self.calibrated = calibrated & self.outputs
        return overridden

    def start_value(self, name, value):
        '''The value parameter ``name`` starts at: a derivation's output, the value the first run
        gave it; another parameter, ``value`` (its value in the model).'''
        return self.start.get(self.key(name), value)

    def evaluate(self, param_names, param_vals):
        '''``{helper name: value}`` of every parameter a derivation sets, with every derivation
        run at the values last set, ``param_names`` set to ``param_vals`` over them (names and
        values as ``set_param_vals`` takes them). The values kept here, and so the helper, are
        not changed.'''
        other = copy.copy(self)
        other.values = dict(self.values)
        other.update(param_names, param_vals, run_all=True)
        return {self.helper_names[name]: other.values[name] for name in sorted(self.outputs)}


def attach_python_derivations(helper, model_path):
    '''Give ``helper`` (a SimulationHelper of the generated model ``model_path``) the model's
    python derivations, when it has any: each runs once now, from the values the helper starts
    with, and its ``set_param_vals`` (and a CasADi or AADC helper's
    ``_create_param_subset``) then also sets the outputs of every derivation that reads a
    parameter it set, and ``helper.python_derivations`` is the :class:`PythonDerivations`.
    A model without python derivations leaves ``helper`` as it is (read the attribute with
    ``getattr(helper, 'python_derivations', None)``). Returns ``helper``.'''
    path = runtime_file_for(model_path) if model_path else None
    if path is None or not os.path.isfile(path):
        return helper
    runtime = PythonDerivations(path)
    names = sorted(runtime.inputs | runtime.outputs)
    runtime.values = {name: float(value) for name, value in zip(
        names, helper.get_init_param_vals([runtime.helper_names[n] for n in names]))}
    set_param_vals = helper.set_param_vals
    # every derivation runs once, so its outputs start from its inputs' values
    outputs, values = runtime.update([], [], run_all=True)
    if outputs:
        set_param_vals(outputs, values)
    runtime.start = {name: runtime.values[name] for name in runtime.outputs}

    def set_with_derivations(param_names, param_vals, change_states=True):
        set_param_vals(param_names, param_vals, change_states=change_states)
        outputs, values = runtime.update(param_names, param_vals)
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
    helper.python_derivations = runtime
    return helper


def set_calibrated(helper, param_id_info):
    '''Tell the python derivations of ``helper`` which parameters a calibration (or a
    sensitivity analysis) with ``param_id_info`` sets (:meth:`PythonDerivations.set_calibrated`),
    warning (on rank 0) of each derivation output it overrides. Nothing for a helper
    without python derivations.'''
    runtime = getattr(helper, 'python_derivations', None)
    if runtime is None or param_id_info is None:
        return
    before = runtime.calibrated
    overridden = runtime.set_calibrated(param_id_info['param_names'])
    if before - runtime.calibrated:
        # an output no longer calibrated is its derivation's again
        names, values = runtime.update([], [], run_all=True)
        if names:
            helper.set_param_vals(names, values)
    if overridden and get_MPI().COMM_WORLD.Get_rank() == 0:
        listed = ', '.join(f"{name} (derivation '{derivation}')"
                           for name, derivation in overridden.items())
        warnings.warn(f'params_for_id calibrates a parameter a python derivation calculates: '
                      f'{listed}. The calibrated value overrides the derivation, which is not '
                      f'used for it.', UserWarning, stacklevel=2)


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
