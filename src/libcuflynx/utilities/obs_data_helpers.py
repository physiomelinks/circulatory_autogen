import numpy as np
import pandas as pd
try:
    import yaml
except ImportError:  # optional dependency
    yaml = None
import json
import os, sys
import re
import warnings
from typing import Any
from libcuflynx.utilities.subexperiment_types import (validate_emulator_ranges,
                                                     validate_emulator_types,
                                                     validate_subexperiment_types)

# ---------------------------------------------------------------------------
# obs_data.json schema vocabularies
#
# Single source of truth for the value sets used by obs_data data_items, exposed
# via accessor functions so external tools (e.g. GUI editors) can populate their
# dropdowns by introspecting circulatory_autogen instead of hardcoding the lists
# — keeping them in sync as CA evolves. See get_valid_data_types() /
# get_valid_plot_types().
# ---------------------------------------------------------------------------

# Recognised data_item ``data_type`` values. An observable compared against a
# distribution is a ``constant`` whose cost_type takes ``prob_dist_params``.
VALID_DATA_TYPES = ("constant", "series", "frequency")

# A constant drawn on a figure of its own with every constant of its label
# (item_name_for_plotting), in any experiment or subexperiment, against a params_to_change
# value (utilities.pooled_plots).
POOLED = "pooled"

# The same figure against each item's experiment label instead.
POOLED_VS_EXP_NAME = "pooled_vs_exp_name"

# The plot_types that draw a constant on a pooled figure.
POOLED_PLOT_TYPES = (POOLED, POOLED_VS_EXP_NAME)

# Recognised ``plot_type`` values. ``None`` / ``""`` means "draw no marker".
VALID_PLOT_TYPES = (
    "horizontal",
    "vertical",
    "vertical_from_subexp_start",
    "horizontal_from_min",
    "series",
    "frequency",
    POOLED,
    POOLED_VS_EXP_NAME,
)


# Older names of ``pooled``, refused when an obs_data is read (``check_older_plot_types``).
OLDER_PLOT_TYPES = ("separate_vs_subexp", "separate_vs_params_to_change")

# A plot_type that draws no marker.
NO_MARKER_PLOT_TYPES = ("None", "none", "NONE", "null", "Null", "NULL", "nan", "")

# Operations whose result is in the units of their operand, so a constant they make sits on
# its trace's axis: what decides the default plot_type when the trace's unit is unknown
# (CA reads no model units when it reads obs_data).
SAME_SCALE_OPERATIONS = frozenset((
    'max', 'min', 'mean', 'max_in_range', 'min_in_range', 'mean_in_range', 'max_first_half',
    'steady_state_avg', 'steady_state_min', 'max_minus_min', 'max_minus_min_in_range',
    'max_minus_mean_in_range', 'mean_in_range_minus_initial', 'abs_diff_start_to_last_quarter',
    'addition', 'subtraction', 'V_plateau', 'mean_AP_threshold', 'calc_min_peak',
    'min_between_first_two_spikes', 'AHP_minus_steady_state_min'))


def plot_type_list(plot_type):
    """A data_item's plot_type as the list of types it draws: [] for null, NaN or "None", the
    one type as a list, a list as given less its no-marker entries."""
    if plot_type is None or (isinstance(plot_type, float) and np.isnan(plot_type)):
        return []
    types = plot_type if isinstance(plot_type, (list, tuple)) else [plot_type]
    return [str(t) for t in types if str(t) not in NO_MARKER_PLOT_TYPES]


def pooled_plot_types(plot_type):
    """The pooled types a plot_type (string or list) holds, in order."""
    return [t for t in plot_type_list(plot_type) if t in POOLED_PLOT_TYPES]


def draws_only_off_trace(plot_type):
    """Whether a plot_type draws its item only on pooled figures (nothing over the trace)."""
    types = plot_type_list(plot_type)
    return bool(types) and all(t in POOLED_PLOT_TYPES for t in types)


def default_plot_types(data_type, shares_label, same_unit):
    """The plot types of a data_item with no plot_type: its data_type for a series or
    frequency item. A constant whose unit is its trace's (``same_unit``) is drawn
    ``horizontal`` over the trace, and also ``pooled`` when another constant has its label
    (``shares_label``); one in another unit cannot sit on the trace and is drawn ``pooled``
    only."""
    if data_type != "constant":
        return [data_type]
    if not same_unit:
        return [POOLED]
    return ["horizontal", POOLED] if shares_label else ["horizontal"]


def _missing(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


def item_plot_label(item):
    """A data_item's item_name_for_plotting, or its default (the trace's name and operation),
    from the item as written: what groups constants on a pooled figure."""
    from libcuflynx.parsers.PrimitiveParsers import default_item_name_for_plotting
    label = item.get("item_name_for_plotting")
    if not _missing(label) and str(label):
        return str(label)
    operands = item.get("operands")
    trace = item.get("trace_name_for_plotting")
    if _missing(trace) or not str(trace):
        trace = (str(operands[0]) if operands is not None and len(operands)
                 else item.get("data_item_name"))
    operation = item.get("operation")
    return default_item_name_for_plotting(trace, None if _missing(operation) else operation)


def resolved_plot_types(data_items, protocol_info=None):
    """Each data_item's plot types (``plot_type_list``), a missing plot_type (absent, None or
    NaN; an explicit null is spelled "None" first) taking ``default_plot_types``: a constant
    shares its label (``item_plot_label``) when another constant has it; its unit is its
    trace's when it equals the unit of a series item on the same operand, or, with none, when
    its operation keeps its operand's units (``SAME_SCALE_OPERATIONS``) or it has none.
    Raises ``CAInputError`` for a plot_type that is not a known one, a plot_vs that names no
    params_to_change entry, or two items of one pooled label that name different ones."""
    check_plot_types(data_items)
    check_plot_vs(data_items, (protocol_info or {}).get("params_to_change"))

    def operand(item):
        operands = item.get("operands")
        return str(operands[0]) if operands is not None and len(operands) else ""

    trace_units, label_counts = {}, {}
    for item in data_items:
        if item.get("data_type") == "series":
            trace_units.setdefault(operand(item), item.get("unit"))
        elif item.get("data_type", "constant") == "constant":
            label = item_plot_label(item)
            label_counts[label] = label_counts.get(label, 0) + 1
    resolved = []
    for item in data_items:
        plot_type = item.get("plot_type")
        if not _missing(plot_type):
            resolved.append(plot_type_list(plot_type))
            continue
        operation = item.get("operation")
        same_unit = (trace_units[operand(item)] == item.get("unit")
                     if operand(item) in trace_units else
                     plot_type_list(operation) == [] or operation in SAME_SCALE_OPERATIONS)
        resolved.append(default_plot_types(
            item.get("data_type", "constant"), label_counts.get(item_plot_label(item), 0) > 1,
            same_unit))
    return resolved


def check_older_plot_types(data_items, where):
    """Raise ``CAInputError`` when a data_item's plot_type holds one of OLDER_PLOT_TYPES, naming
    the file (``where``) and the type to write instead."""
    from libcuflynx.errors import CAInputError
    old = sorted({t for item in data_items for t in plot_type_list(item.get("plot_type"))
                  if t in OLDER_PLOT_TYPES})
    if old:
        raise CAInputError(f'{where} has items with the older plot_type {", ".join(old)}, which '
                           f'libcuflynx no longer reads. Change to the new name "{POOLED}".')


def check_plot_types(data_items):
    """Raise ``CAInputError`` when a data_item's plot_type holds one not in VALID_PLOT_TYPES."""
    from libcuflynx.errors import CAInputError
    for item in data_items:
        unknown = [t for t in plot_type_list(item.get("plot_type")) if t not in VALID_PLOT_TYPES]
        if unknown:
            raise CAInputError(
                f"data_item '{item.get('data_item_name')}' has plot_type "
                f"{', '.join(map(repr, unknown))}, which is not one of "
                f"{', '.join(VALID_PLOT_TYPES)}.")


def check_plot_vs(data_items, params_to_change):
    """Raise ``CAInputError`` when a data_item's ``plot_vs`` is not a params_to_change entry,
    or two constants of one label name different ones."""
    from libcuflynx.errors import CAInputError
    keys = set(params_to_change or {})
    chosen = {}
    for item in data_items:
        plot_vs = item.get("plot_vs")
        if _missing(plot_vs):
            continue
        name = item.get("data_item_name")
        if plot_vs not in keys:
            raise CAInputError(
                f"data_item '{name}' has plot_vs '{plot_vs}', which is not a params_to_change "
                f"entry of protocol_info ({', '.join(sorted(keys)) or 'it has none'}).")
        label = item_plot_label(item)
        other = chosen.setdefault(label, (plot_vs, name))
        if other[0] != plot_vs:
            raise CAInputError(
                f"data_items '{other[1]}' and '{name}' share the label '{label}', so they are "
                f"drawn on one pooled figure, but name different plot_vs ('{other[0]}', "
                f"'{plot_vs}'); give them the same one.")


# The cost function a data_item gets when it does not name one. Single source of truth:
# PrimitiveParsers reads it rather than restating the literal, OMEXParsers.DEFAULT_COST_TYPE
# aliases it, and a front-end introspects it via get_default_cost_type() to label an empty
# cost-type picker honestly (CUFLynx #212) instead of hardcoding a fourth answer.
#
# gaussian_MLE, not MSE: CA used to give three different answers for the same question --
# MSE for an ordinary data_item, gaussian_MLE on OMEX import, and gaussian_MLE forced for
# Bayesian/MCMC (ensure_mle_cost_type_for_bayesian_inner). A default that changes depending
# on which door you came in is not a default. gaussian_MLE is the one that is already right
# for the probabilistic paths, and it uses the std a data_item is required to carry anyway.
DEFAULT_COST_TYPE = "gaussian_MLE"

# What the default used to be, so a run can tell the user what changed and how to pin it.
PREVIOUS_DEFAULT_COST_TYPE = "MSE"



def obs_item_names(obs_info):
    """Each data_item's identity, i.e. what an operation_kwargs reference resolves against.

    One key, not a fallback chain. A dict assembled by hand elsewhere is brought into the
    current vocabulary by :func:`normalise_obs_info` at the boundary it arrives on, which is
    also where its author is told to move -- a silent fallback here told nobody anything, and
    kept the old spelling working indefinitely.

    Works on a ``prediction_info`` too, which is why that dict now spells its keys this way.
    """
    return _column(obs_info, "data_item_names")


def obs_item_labels(obs_info):
    """Each data_item's display label (the scalar feature). See ``obs_item_names``."""
    return _column(obs_info, "item_names_for_plotting")


def obs_trace_labels(obs_info):
    """Each data_item's trace label (the series it is drawn from). See ``obs_item_names``."""
    return _column(obs_info, "trace_names_for_plotting")


def _column(info, key):
    """The column at *key* as a list, or ``[]``.

    Tested against ``None`` rather than for truthiness. Several obs_info values are numpy
    arrays -- the ground-truth and std vectors, and the parameter bounds -- and
    ``array or []`` raises "the truth value of an array with more than one element is
    ambiguous". The keys these accessors read happen to be lists today, so the older
    spelling worked; it worked by luck, and a caller passing an array had no way to know.
    """
    value = (info or {}).get(key)
    return [] if value is None else list(value)


#: The optional item key naming where a datum comes from, spelled as the parameters-file
#: column (``utilities.parameterisations.PARAMETER_COLUMNS``). libcuflynx never requires it.
DATA_REFERENCE_KEY = 'data_reference'


def obs_item_references(info):
    """Each item's ``data_reference`` (a string, or None when the item has none).

    Works on an ``obs_info`` and on a ``prediction_info`` alike; ``[]`` for an info built
    without the column.
    """
    return _column(info, "data_references")


def data_reference_line(references):
    """``'Data: <ref>; <ref>'`` for the distinct references given, in order, or None when
    there are none. The source line a plot of those items carries."""
    distinct = list(dict.fromkeys(str(r).strip() for r in references
                                  if isinstance(r, str) and r.strip()))
    return 'Data: ' + '; '.join(distinct) if distinct else None


def obs_experiment_indices(info):
    """Which experiment each data_item belongs to, one per item.

    An accessor rather than a raw read for the same reason the label ones are: a downstream
    reader that goes through this is immune to the key being renamed, and CUFLynx reads this
    in two modules.
    """
    return _column(info, "experiment_idxs")


def obs_subexperiment_indices(info):
    """Which sub-experiment each data_item belongs to. See ``obs_experiment_indices``."""
    return _column(info, "subexperiment_idxs")


def obs_scalar_rows(info):
    """For each *constant* observable in order, the data_item row it came from.

    The bridge between two index spaces, and the one most easily misused: the cost vectors
    (``ground_truth_const``, ``std_const_vec``) are indexed by position in *this* list, while
    ``experiment_idxs`` and the labels are indexed by the values *in* it. Reading one with the
    other's counter is silently a different observable (#349).
    """
    return _column(info, "const_idx_to_obs_idx")


def obs_operand_lists(info):
    """Each item's operands -- the model variables it reduces -- as a list per item.

    Works on an ``obs_info`` and on a ``prediction_info`` alike, which is why
    ``prediction_info`` stores a list per item rather than the bare qname it used to.
    """
    return _column(info, "operands")


#: Top-level key naming an obs_data file: the module parameterisation (or data set) it belongs
#: to. In a module library a parameterisation's ``parameterisations/<name>/<name>_obs_data.json``
#: carries ``"obs_data_name": "<name>"``. Optional;
#: see ``schemas/obs_data.schema.json``.
OBS_DATA_NAME_KEY = 'obs_data_name'


def check_obs_data_name(json_obj, path=None):
    """The ``obs_data_name`` of an obs_data document, or None when it has none.

    ``json_obj`` is the loaded file. A name that is not a non-empty string is a ValueError.
    When ``path`` lies in a ``parameterisations/<name>/`` directory of a module
    library, a missing or different ``obs_data_name`` is warned about (UserWarning), since the
    file then describes another parameterisation than the one it is filed under.
    """
    name = json_obj.get(OBS_DATA_NAME_KEY) if isinstance(json_obj, dict) else None
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"obs_data{' ' + str(path) if path else ''}: '{OBS_DATA_NAME_KEY}' "
                         f"must be a non-empty string, not {name!r}.")
    if isinstance(name, str):
        name = name.strip()
    if path is not None:
        directory = os.path.dirname(os.path.abspath(str(path)))
        if os.path.basename(os.path.dirname(directory)) == 'parameterisations':
            instance = os.path.basename(directory)
            if name != instance:
                found = f"'{OBS_DATA_NAME_KEY}' is {name!r}" if name is not None else \
                    f"it has no '{OBS_DATA_NAME_KEY}'"
                warnings.warn(
                    f"obs_data {path} is in the directory of parameterisation '{instance}', "
                    f"but {found}. Set \"{OBS_DATA_NAME_KEY}\": \"{instance}\" if it is that "
                    f"parameterisation's data, or move it.", UserWarning, stacklevel=2)
    return name


#: Superseded keys of the parsed ``obs_info`` dict the parser hands the engine (not of the
#: obs_data file, whose schema has its own keys).
LEGACY_OBS_INFO_KEYS = {
    'obs_names': 'data_item_names',
    'names_for_plotting': 'item_names_for_plotting',
}

#: The same for ``prediction_info`` -- and the targets are deliberately NOT the same.
#:
#: ``names_for_plotting`` appears in both tables and means something different in each: the
#: *item* label in an obs_info, the *trace* label in a prediction_info. Merging the two tables
#: would silently move a trace label into the item-label slot, which is the kind of mistake that
#: shows up as a mislabelled axis months later rather than as a failure. ``names`` is worse: it
#: holds a model qname, so mapping it to ``data_item_names`` by analogy with obs_info's
#: ``obs_names`` would feed qnames to the uniqueness check while the solver was handed
#: identities. ``test_the_two_info_tables_disagree_on_purpose`` pins this apart.
LEGACY_PREDICTION_INFO_KEYS = {
    'names': 'operands',
    'names_for_plotting': 'trace_names_for_plotting',
}

LEGACY_INFO_KEY_ADVICE = {
    'obs_names': ("obs_info['obs_names'] is deprecated: use 'data_item_names', which is the "
                  "same list under the name the obs_data entry uses ('data_item_name')."),
    'names': ("prediction_info['names'] is deprecated: use 'operands', which holds the same "
              "model qnames as a list per item, matching obs_info['operands']."),
    'obs_info.names_for_plotting': (
        "obs_info['names_for_plotting'] is deprecated: it was the *item* label, so use "
        "'item_names_for_plotting'. The trace's axis label is 'trace_names_for_plotting'."),
    'prediction_info.names_for_plotting': (
        "prediction_info['names_for_plotting'] is deprecated: it was the *trace* label, so use "
        "'trace_names_for_plotting'. The item's own label is 'item_names_for_plotting'."),
}


def _advice(where, old):
    """The advice for *old*, disambiguated by dict when the key means two things."""
    return LEGACY_INFO_KEY_ADVICE.get(f'{where}.{old}') or LEGACY_INFO_KEY_ADVICE[old]


def _normalise_info(info, table, where):
    """Rewrite a parsed info dict's superseded keys, warning once per key.

    A copy rather than a mutation, because a dict handed in by a caller is theirs;
    an error rather than a precedence rule when both spellings are set, because no reading of
    that is not a mistake; and one warning per key, not per element.

    ``None`` passes through -- ``prediction_info`` is genuinely optional, and a caller that
    has none should not have to say so twice.
    """
    if info is None or not isinstance(info, dict):
        return info

    out = dict(info)
    seen_legacy = []
    for old, new in table.items():
        if old not in out:
            continue
        if new in out:
            raise ValueError(
                f"{where} sets both '{old}' and its replacement '{new}'. "
                f"Remove '{old}'. {_advice(where, old)}")
        out[new] = out.pop(old)
        seen_legacy.append(old)

    # `names` held a flat list of qnames; `operands` is a list *per item*, as it already is on
    # obs_info. Renaming the key without reshaping would leave one name covering two shapes,
    # which is the confusion this whole change exists to remove.
    if 'names' in table and 'names' in seen_legacy:
        out['operands'] = [list(n) if isinstance(n, (list, tuple)) else [n]
                           for n in out['operands']]

    for old in seen_legacy:
        warnings.warn(_advice(where, old), DeprecationWarning, stacklevel=3)
    return out


def normalise_obs_info(obs_info):
    """An ``obs_info`` in the current vocabulary. See :func:`_normalise_info`."""
    return _normalise_info(obs_info, LEGACY_OBS_INFO_KEYS, 'obs_info')


def normalise_prediction_info(prediction_info):
    """A ``prediction_info`` in the current vocabulary. See :func:`_normalise_info`."""
    return _normalise_info(prediction_info, LEGACY_PREDICTION_INFO_KEYS, 'prediction_info')


def get_default_cost_type():
    """The ``cost_type`` a data_item gets when it does not specify one."""
    return DEFAULT_COST_TYPE


def get_valid_data_types():
    """Return the recognised obs_data ``data_type`` values (excluding deprecated aliases)."""
    return list(VALID_DATA_TYPES)


def get_valid_plot_types():
    """Return the recognised obs_data ``plot_type`` values (excluding ``None``)."""
    return list(VALID_PLOT_TYPES)


# The keys of an obs_data ``input_items`` entry: a number (or, data_type ``series``, a series)
# a parameter derivation reads (libcuflynx.derivations), never scored. Required keys first; the
# rest default to None, data_type to ``constant``. A constant also requires ``value``; a series
# has ``value`` and ``obs_dt``, or ``t_path`` and ``value_path``.
INPUT_ITEM_REQUIRED_KEYS = ('data_item_name', 'unit')
INPUT_ITEM_KEYS = INPUT_ITEM_REQUIRED_KEYS + (
    'value', 'data_type', 'obs_dt', 't_path', 'value_path',
    'std', 'prob_dist_params', 'data_reference', 'comment', 'species', 'location')


def parse_input_items(json_obj):
    """An obs_data's ``input_items`` as ``{data_item_name: item}``, each item with every key of
    ``INPUT_ITEM_KEYS`` (None where it is not given). The schema has checked their keys and
    types; a name given twice, or a ``source`` key (an input item names its reference in
    ``data_reference``), is a ValueError."""
    items = {}
    for idx, raw in enumerate((json_obj or {}).get('input_items') or []):
        if 'source' in raw:
            raise ValueError(f"input_items[{idx}] ({raw.get('data_item_name')!r}) has 'source', "
                             f"which an input item does not take: name where the number comes "
                             f"from in 'data_reference'.")
        missing = [k for k in INPUT_ITEM_REQUIRED_KEYS if raw.get(k) is None]
        if raw.get('data_type', 'constant') == 'constant' and raw.get('value') is None:
            missing.append('value')
        if missing:
            raise ValueError(f'input_items[{idx}] is missing {missing}.')
        name = str(raw['data_item_name'])
        if name in items:
            raise ValueError(f"input_items: data_item_name {name!r} is given twice.")
        items[name] = {key: raw.get(key) for key in INPUT_ITEM_KEYS}
        items[name]['data_type'] = raw.get('data_type') or 'constant'
    return items


class ObsDataCreator:
    """Builder for the observation-data structure used by calibration and SA.

    Produces the same structure as an ``obs_data.json`` file, in memory. Add the
    protocol info first, then one data item per observable, then retrieve the
    dict with [`get_obs_data_dict`][utilities.obs_data_helpers.ObsDataCreator.get_obs_data_dict]
    (or write it to disk with ``dump_to_path``)::

        obs = ObsDataCreator()
        obs.add_protocol_info(pre_times, sim_times, params_to_change)
        obs.add_data_item(entry)
        obs_data_dict = obs.get_obs_data_dict()

    The result is consumed by
    [`CVS0DParamID.set_ground_truth_data`][param_id.paramID.CVS0DParamID.set_ground_truth_data]
    and
    [`SensitivityAnalysis.set_ground_truth_data`][sensitivity_analysis.sensitivityAnalysis.SensitivityAnalysis.set_ground_truth_data].
    """

    def __init__(self):
        self.obs_data_dict = {}
        self.obs_data_dict['protocol_info'] = {}
        self.obs_data_dict['prediction_items'] = []
        self.obs_data_dict['data_items'] = []

    def add_protocol_info(self, pre_times, sim_times, params_to_change,
                          experiment_labels=None, offline_pre_time=None,
                          subexperiment_types=None, emulator_ranges=None,
                          protocol_shapes=None, emulator_types=None):
        """
        Add protocol information to the dictionary.
        pre_times: list of pre-simulation times for each experiment
        sim_times: 2D list of lists of simulation times for each experiment and subexperiment
        params_to_change: dictionary with parameter names as keys and list of lists of values Each parameter should have a value
        entry the same shape as sim_times.
        experiment_labels: list of labels for each experiment
        offline_pre_time: optional scalar; unlogged warmup before experiments (see parameter-identification docs)
        subexperiment_types: optional, a type label per sub-experiment (same shape as sim_times)
        emulator_ranges: optional, {type: {sim_times, pre_times, inputs, params_to_change}} ranges for
            emulator training (see utilities/subexperiment_types.py)
        protocol_shapes: optional, {name: shape} waveforms params_to_change can name
        emulator_types: optional, {type: {start_states, end_states}} for a chained emulator
        """
        # check pre_times is list and sim_times 2D list of lists
        if not isinstance(pre_times, list):
            raise ValueError("pre_times should be a list")
        if not isinstance(sim_times, list) or not all(isinstance(sublist, list) for sublist in sim_times):
            raise ValueError("sim_times should be a 2D list of lists")
        # check sizes of lists are correct
        num_exps = len(sim_times)
        if len(pre_times) != num_exps:
            raise ValueError("pre_times should have the same length as the number of experiments (number of rows of sim_times).")
        if not all(isinstance(entry, list) for entry in sim_times):
            raise ValueError("sim_times should be a 2D list with one row for each experiment and a column for each subexperiment.")
        if experiment_labels is not None:
            if len(experiment_labels) != num_exps:
                raise ValueError("experiment_labels should have the same length as the number of experiments (number of rows of sim_times).")
        else:
            # if experiment_labels is not provided, create default labels
            experiment_labels = [f'exp_{i}' for i in range(num_exps)]
        if type(params_to_change) is not dict:
            raise ValueError("params_to_change should be a dictionary with parameter names as keys and lists of values as values.")
        for param, values in params_to_change.items():
            if len(values) != num_exps:
                raise ValueError(f"Parameter {param} should have the same number of values as the number of experiments ({num_exps}).")
            if not all(isinstance(v, list) for v in values):
                raise ValueError(f"Parameter {param} should have a list of values for each subexperiment.")
            if not all(len(v) == len(sim_times[i]) for i, v in enumerate(values)):
                raise ValueError(f"Parameter {param} should have the same number of values as the number of subexperiments for each experiment.")
        
        # now add to dict
        self.obs_data_dict['protocol_info']['pre_times'] = pre_times
        self.obs_data_dict['protocol_info']['sim_times'] = sim_times
        self.obs_data_dict['protocol_info']['params_to_change'] = params_to_change
        self.obs_data_dict['protocol_info']['experiment_labels'] = experiment_labels
        if offline_pre_time is not None:
            self.obs_data_dict['protocol_info']['offline_pre_time'] = float(offline_pre_time)
        if subexperiment_types is not None:
            self.obs_data_dict['protocol_info']['subexperiment_types'] = subexperiment_types
        if emulator_ranges is not None:
            self.obs_data_dict['protocol_info']['emulator_ranges'] = emulator_ranges
        if protocol_shapes is not None:
            self.obs_data_dict['protocol_info']['protocol_shapes'] = protocol_shapes
        if emulator_types is not None:
            self.obs_data_dict['protocol_info']['emulator_types'] = emulator_types
        validate_subexperiment_types(self.obs_data_dict['protocol_info'])
        validate_emulator_ranges(self.obs_data_dict['protocol_info'])
        validate_emulator_types(self.obs_data_dict['protocol_info'])

    def add_prediction_item(self, variable, unit, experiment_idx, data_reference=None):
        """
        Add a prediction item to the dictionary.
        variable: the model variable to record ("vessel/variable"); it also names the item
        unit: unit of the variable
        experiment_idx: index of the experiment this prediction item belongs to
        data_reference: optional; where the item's held-out data come from
        """
        # check that experiment_idx is valid
        if experiment_idx < 0 or experiment_idx >= len(self.obs_data_dict['protocol_info']['sim_times']):
            raise ValueError(f"experiment_idx {experiment_idx} is out of bounds for the number of experiments ({len(self.obs_data_dict['protocol_info']['sim_times'])}).")

        prediction_item = {
            'data_item_name': variable,
            'operands': [variable],
            'unit': unit,
            'experiment_idx': experiment_idx
        }
        if data_reference is not None:
            prediction_item[DATA_REFERENCE_KEY] = data_reference
        self.obs_data_dict['prediction_items'].append(prediction_item)

    #TODO Create functions for adding entries to the data_items
    def add_data_item(self, entry):
        """
        Add a data item to the dictionary.
        entry: dictionary containing the data item

        ``operation_kwargs`` (optional, default ``{}``) is a dict of keyword arguments passed to
        the ``operation`` func, on top of the ``operands`` it receives positionally, i.e.
        ``operation(*operands, **operation_kwargs)``. Keys must be keyword arguments of that func
        (an unknown key raises), and ``series_output`` is reserved for circulatory_autogen. A
        string value that matches the ``data_item_name`` of an earlier data item is replaced at
        run time by that observable's computed value. See issues #304 and #466 and the
        parameter-identification tutorial page.
        """
        required_keys = ['data_item_name', 'operands', 'unit', 'value', 'std']
        required_series_keys = ['obs_dt']
        optional_keys = ['trace_name_for_plotting', 'item_name_for_plotting', 'operation',
                         'operation_kwargs', 'cost_kwargs', 'weight', 'std',
                         'experiment_idx', 'subexperiment_idx', DATA_REFERENCE_KEY]

        if 'operation_kwargs' in entry and not isinstance(entry['operation_kwargs'], dict):
            raise ValueError(
                f"'operation_kwargs' must be a dict of keyword arguments for the 'operation' "
                f"func, got {type(entry['operation_kwargs']).__name__}.")

        if 'cost_kwargs' in entry and not isinstance(entry['cost_kwargs'], dict):
            raise ValueError(
                f"'cost_kwargs' must be a dict of keyword arguments for the 'cost_type' "
                f"func, got {type(entry['cost_kwargs']).__name__}.")

        # Caught here rather than at parse time, which is where the uniqueness rule is
        # enforced: by then the offending call is long gone, and the message can only name the
        # collision, not the line that made it (#466).
        existing = {i.get('data_item_name') for i in self.obs_data_dict.get('data_items', [])}
        existing |= {i.get('data_item_name')
                     for i in self.obs_data_dict.get('prediction_items', [])}
        if entry.get('data_item_name') in existing:
            raise ValueError(
                f"data_item_name {entry['data_item_name']!r} is already used by another item. "
                f"Each item needs its own name; a shared spelling goes in "
                f"'trace_name_for_plotting' instead.")

        if 'trace_name_for_plotting' not in entry:
            operands = entry.get('operands') or []
            entry['trace_name_for_plotting'] = str(operands[0]) if operands \
                else entry['data_item_name']
        # check that trace_name_for_plotting only has one _ in it and remove if not
        if entry['trace_name_for_plotting'].count('_') > 1:
            print('Warning: trace_name_for_plotting contains multiple underscores, replacing with \\_')
            entry['trace_name_for_plotting'] = re.sub('_', r'\_', entry['trace_name_for_plotting'])
        if 'operation' not in entry:
            entry['operation'] = None # default to None if not provided
        if 'weight' not in entry:
            entry['weight'] = 1.0 # default to 1.0 if not provided

        if 'subexperiment_idx' not in entry:
            entry['subexperiment_idx'] = 0  # default to 0 if not provided
        if 'experiment_idx' not in entry:
            entry['experiment_idx'] = 0  # default to 0 if not provided
        for key in required_keys:
            if key not in entry:
                raise ValueError(f"Entry is missing required key: {key}")
        # check if value is a list or array and asign data_type accordingly
        if 'data_type' not in entry:
            if type(entry['value']) is list or type(entry['value']) is np.ndarray:
                entry['data_type'] = 'series'
                if 'obs_dt' in entry.keys():
                    pass
                elif 'dt' in entry.keys():
                    print("Warning: 'dt' for the time step of series data items is deprecated, ",
                        "please use 'obs_dt' instead. Setting 'obs_dt' to 'dt'.")
                    entry['obs_dt'] = entry['dt']
                    pass
                else:
                    raise ValueError(f"obs_dt is required for series entries")
            else:
                entry['data_type'] = 'constant'


        if self.obs_data_dict['protocol_info'] != {}:
            # check that experiment_idx and subexperiment_idx are valid if there is a protocol_info
            if entry['experiment_idx'] < 0 or entry['experiment_idx'] >= len(self.obs_data_dict['protocol_info']['sim_times']):
                raise ValueError(f"experiment_idx {entry['experiment_idx']} is out of bounds for the number of experiments ({len(self.obs_data_dict['protocol_info']['sim_times'])}).")
            if entry['subexperiment_idx'] < 0 or entry['subexperiment_idx'] >= len(self.obs_data_dict['protocol_info']['sim_times'][entry['experiment_idx']]):
                raise ValueError(f"subexperiment_idx {entry['subexperiment_idx']} is out of bounds for the number of subexperiments in experiment {entry['experiment_idx']} ({len(self.obs_data_dict['protocol_info']['sim_times'][entry['experiment_idx']])}).")

        for key in entry.keys():
            if isinstance(entry[key], np.ndarray):
                entry[key] = entry[key].tolist()
            elif isinstance(entry[key], np.generic):
                entry[key] = entry[key].item()

        self.obs_data_dict['data_items'].append(entry)

    def add_input_item(self, entry):
        """Add an input item: a number (or series) a parameter derivation reads, never scored.

        entry: dict with ``data_item_name``, ``value`` and ``unit`` (a series: ``data_type``
        ``series`` with ``obs_dt``, or ``t_path`` and ``value_path``), and optionally ``std``,
        ``data_reference``, ``comment``, ``species``, ``location`` and
        ``prob_dist_params``.
        """
        parse_input_items({'input_items': [entry]})
        unknown = sorted(set(entry) - set(INPUT_ITEM_KEYS))
        if unknown:
            raise ValueError(f"input item keys {unknown} are not input item keys "
                             f"({list(INPUT_ITEM_KEYS)}).")
        names = {i.get('data_item_name') for key in ('data_items', 'prediction_items',
                                                     'input_items')
                 for i in self.obs_data_dict.get(key, [])}
        if entry.get('data_item_name') in names:
            raise ValueError(f"data_item_name {entry.get('data_item_name')!r} is already used "
                             f"by another item.")
        self.obs_data_dict.setdefault('input_items', []).append(dict(entry))

    def get_obs_data_dict(self):
        """
        Returns the observation data dictionary.
        """
        return self.obs_data_dict

    def dump_to_path(self, output_path):
        """
        Dumps the observation data dictionary to a JSON file.
        """
        with open(output_path, 'w') as f:
            obs_data_dict = dict(self.obs_data_dict)
            if not obs_data_dict.get('prediction_items'):
                obs_data_dict.pop('prediction_items', None)
            json.dump(obs_data_dict, f, indent=2)
        print(f"Observation data dumped to {output_path}")
    
    def load_from_json_file(self, input_path):
        """
        Loads the observation data dictionary from a JSON file.
        input_path: path to the JSON file
        """
        with open(input_path, 'r') as f:
            data = json.load(f)
        self.obs_data_dict = data
        print(f"Observation data loaded from {input_path}")
        return data


def fill_protocol_info(
    obs_data: dict[str, Any] | None, protocol_info: dict[str, Any]
) -> dict[str, Any]:
    """Put ``protocol_info`` into an obs_data document, returning a new dict.

    An existing document's labels and colours are kept when they still fit the
    new schedule: those are the parts a user writes for themselves ("1 Hz
    pacing" reads better than "pacing, period 1000"), and re-deriving the timings
    is no reason to throw them away.

    A bare list of data items is refused (``cuflynx-upgrade obs-data`` converts one).

    Here rather than beside the ``.mmt`` reader that first needed it: every key
    it writes -- ``protocol_info``, ``data_items``, ``experiment_labels``,
    ``experiment_colors`` -- is this module's vocabulary. A copy of this living beside one
    *producer* of a protocol_info would be a second place to update and a
    second thing to forget; the EasyML reader produces one too, and so could
    anything else.
    """
    if isinstance(obs_data, list):
        from libcuflynx.upgrade import hint
        raise ValueError("obs_data is a bare list of data items, which libcuflynx no longer "
                         "reads. " + hint("obs-data", "<file>", " --user-inputs <user_inputs.yaml>"))
    out = dict(obs_data or {})
    existing = out.get("protocol_info") or {}
    merged = dict(protocol_info)
    n = len(protocol_info.get("sim_times", []))
    for key in ("experiment_labels", "experiment_colors"):
        kept = existing.get(key)
        if isinstance(kept, list) and len(kept) == n:
            merged[key] = kept
    kept = existing.get("subexperiment_labels")
    if isinstance(kept, list) and [len(labels or []) for labels in kept] == [
            len(times) for times in protocol_info.get("sim_times", [])]:
        merged["subexperiment_labels"] = kept
    out["protocol_info"] = merged
    return out
