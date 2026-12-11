"""obs_data items in the model's units.

A data item that reads one model variable directly (no ``operation``) is scored in that
variable's units: :func:`to_model_units` scales its ``value`` and ``std`` from the item's
``unit`` to the variable's, and records the factor (``UNIT_FACTOR``: value in the model's
units = factor * value in the item's) so plots can draw the data and the model output in the
item's own unit. Units that are not of one dimension are refused. An item with an operation is
left as written: its unit is the operation's result, which the model does not give.
"""
import os

import numpy as np

from libcuflynx.errors import CAInputError

UNIT_FACTOR = 'model_unit_factor'
SCALED_TYPES = ('constant', 'series', 'frequency')


def cellml_for(model_path):
    """The CellML file the model at ``model_path`` was generated from: the file itself, or the
    ``.cellml`` beside a generated ``.py``/``.cpp`` of the same name; None when there is none."""
    if not model_path:
        return None
    path = str(model_path)
    if not path.endswith('.cellml'):
        path = os.path.splitext(path)[0] + '.cellml'
    return path if os.path.isfile(path) else None


class ModelUnits:
    """The units of a CellML model's variables, named ``component/variable``."""

    def __init__(self, cellml_path):
        import libcellml
        self._lc = libcellml
        with open(cellml_path, encoding='utf-8') as f:
            model = libcellml.Parser(False).parseModel(f.read())
        if model.hasUnresolvedImports():
            importer = libcellml.Importer(False)
            importer.resolveImports(model, os.path.dirname(os.path.abspath(cellml_path)))
            model = importer.flattenModel(model)
        self.model = model

    def of(self, name):
        """The units name of the variable ``component/variable`` (a nested vessel by its path,
        ``SN/soma/membrane/V``); None when the model has none."""
        from libcuflynx.utilities.parameter_names import output_model_name
        component, _, variable = output_model_name(name).rpartition('/')
        found = self.model.component(component, True) if component else None
        var = found.variable(variable) if found is not None else None
        return var.units().name() if var is not None and var.units() is not None else None

    def factor(self, from_unit, to_unit):
        """``f`` with value in ``to_unit`` = f * value in ``from_unit``. ValueError when they are
        not of one dimension or cannot be read."""
        if from_unit == to_unit:
            return 1.0
        a, b = self.model.units(from_unit), self.model.units(to_unit)
        if a is not None and b is not None:
            if not self._lc.Units.compatible(a, b):
                raise ValueError(f"'{from_unit}' and '{to_unit}' are not of one dimension")
            return self._lc.Units.scalingFactor(b, a)
        from libcuflynx.utilities.utility_funcs import UnitConverter
        return UnitConverter().get_scale_factor(from_unit, to_unit)


def _missing(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in (
        '', 'None', 'none', 'null', 'Null', 'nan')


def _scale(x, factor):
    if _missing(x) or isinstance(x, str):
        return x
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_scale(v, factor) for v in x]
    return x * factor


def to_model_units(gt_df, model_path):
    """``gt_df`` with each directly-read item's ``value`` and ``std`` in its model variable's
    units and its factor in the column ``UNIT_FACTOR`` (1 for the rest). Unchanged when the
    model has no CellML file to read units from (an external_python model).
    CAInputError naming the item when its unit and the variable's are not of one dimension."""
    path = cellml_for(model_path)
    if gt_df is None or gt_df.empty or path is None:
        return gt_df
    units = ModelUnits(path)
    gt_df = gt_df.copy()
    factors = [_item_factor(units, row.get('data_item_name'), row.get('operands'),
                            row.get('operation'), row.get('data_type'), row.get('unit'),
                            row.get('prob_dist_params'))
               for _, row in gt_df.iterrows()]
    gt_df[UNIT_FACTOR] = factors
    for column in ('value', 'std'):
        if column in gt_df.columns:
            gt_df[column] = [_scale(x, f) if f != 1.0 else x
                             for x, f in zip(gt_df[column], factors)]
    return gt_df


def prediction_unit_factors(prediction_info, model_path):
    """Each prediction item's factor (model value = f * value in the item's ``unit``) for the
    items :func:`to_model_units` would convert, 1 for the rest and for a model with no CellML
    file. CAInputError as there."""
    names = (prediction_info or {}).get('data_item_names') or []
    path = cellml_for(model_path)
    if path is None:
        return [1.0] * len(names)
    units = ModelUnits(path)
    info, n = prediction_info, len(names)
    return [_item_factor(units, names[i], info['operands'][i],
                         (info.get('operations') or [None] * n)[i],
                         (info.get('data_types') or [None] * n)[i],
                         (info.get('units') or [None] * n)[i])
            for i in range(n)]


def _item_factor(units, name, operands, operation, data_type, unit, prob_dist_params=None):
    """The factor of one item that reads one variable directly; 1 for any other item."""
    operands = [o for o in (operands if isinstance(operands, (list, tuple)) else [])
                if not _missing(o)]
    model_unit = units.of(operands[0]) if len(operands) == 1 else None
    if (not _missing(operation) or data_type not in SCALED_TYPES or _missing(unit)
            or model_unit is None):
        return 1.0
    try:
        factor = units.factor(str(unit), model_unit)
    except ValueError as e:
        raise CAInputError(
            f"obs_data item '{name}' is in '{unit}', but its model variable '{operands[0]}' is "
            f"in '{model_unit}', which cannot be converted to it ({e}). Give the item's value "
            f"and std in units of one dimension with '{model_unit}', or an operation that "
            f"turns the variable into its unit.") from None
    if factor != 1.0 and isinstance(prob_dist_params, dict):
        raise CAInputError(
            f"obs_data item '{name}' is in '{unit}' and its model variable '{operands[0]}' in "
            f"'{model_unit}': its prob_dist_params cannot be converted. Give them in "
            f"'{model_unit}' and set the item's unit to it.")
    return factor


def unit_factors(gt_df):
    """Each item's ``UNIT_FACTOR`` (1 where :func:`to_model_units` did not set one)."""
    if gt_df is None or UNIT_FACTOR not in getattr(gt_df, 'columns', ()):
        return [1.0] * (0 if gt_df is None else len(gt_df))
    return [1.0 if _missing(f) else float(f) for f in gt_df[UNIT_FACTOR]]
