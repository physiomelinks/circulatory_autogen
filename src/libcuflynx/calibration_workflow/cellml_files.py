'''
A CellML file as a workflow model (``{"cellml_model_path": ..., "parameters": ...}``): its
parameters are its constants, named ``component/variable`` in the flattened model, and a step
runs a copy with its values written in (flattened when the file has imports).
'''

import os
import xml.etree.ElementTree as ET

from libcuflynx.calibration_workflow.spec import WorkflowError

_XLINK_HREF = '{http://www.w3.org/1999/xlink}href'


def _import_hrefs(path):
    '''The hrefs of the ``<import>`` elements of the CellML file at ``path``, in document order;
    comments, other elements' links and ``#`` fragments are not imports. A file that is not XML
    has none.'''
    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError):
        return []
    return [href for element in tree.iter()
            if isinstance(element.tag, str) and element.tag.rsplit('}', 1)[-1] == 'import'
            for href in [element.get(_XLINK_HREF)] if href and not href.startswith('#')]


def _flat_model(path, where):
    import libcellml
    if not os.path.isfile(path):
        raise WorkflowError(f'{where}: its CellML model file {path} does not exist.')
    with open(path, encoding='utf-8') as f:
        model = libcellml.Parser(False).parseModel(f.read())
    if model is None:
        raise WorkflowError(f'{where}: {path} is not a CellML model.')
    importer = libcellml.Importer(False)
    importer.resolveImports(model, os.path.dirname(os.path.abspath(path)))
    if model.hasUnresolvedImports():
        raise WorkflowError(f'{where}: {path} has imports that cannot be resolved; keep the files '
                            f'it imports where it names them.')
    return importer.flattenModel(model) if model.hasImports() else model


def read_cellml_constants(path, where=''):
    '''``{'component/variable': {'value': float, 'units': str}}`` of the constants of the CellML
    model at ``path`` (its imports resolved and flattened), in model order: the variables the
    libCellML analyser finds constant, with a numeric initial value.'''
    import libcellml
    flat = _flat_model(path, where)
    analyser = libcellml.Analyser()
    analyser.analyseModel(flat)
    analysed = analyser.analyserModel()
    if not analysed.isValid():
        issues = '; '.join(analyser.issue(i).description()
                           for i in range(min(analyser.issueCount(), 5)))
        raise WorkflowError(f'{where}: the CellML model {path} cannot be analysed: {issues}')
    constants = {}
    for variable in analysed.constants():
        var = variable.variable()
        try:
            value = float(var.initialValue())
        except ValueError:
            continue
        component = var.parent().name()
        units = var.units().name() if var.units() is not None else ''
        constants[f'{component}/{var.name()}'] = {'value': value, 'units': units}
    return constants


def write_cellml_with_values(source, values, output_path, where='', keep=()):
    '''Write ``source`` with each ``{'component/variable': value}`` of ``values`` as its initial
    value to ``output_path``, by the calibrated-model writer
    (``param_id.calibrated_model.write_cellml_values``): flattened when ``source`` has imports,
    else the file itself with only those values changed. Checks each value is in the file
    written. The files of the model's python derivations go with it; the constants ``keep`` are
    set by none of them (``derivations.runtime.copy_python_derivations``). Returns
    ``output_path``.'''
    from libcuflynx.derivations.runtime import copy_python_derivations
    from libcuflynx.param_id.calibrated_model import write_cellml_values
    names = list(values)
    report = write_cellml_values(source, {n: float(values[n]) for n in names}, output_path)
    written = read_cellml_constants(output_path, where)
    wrong = report['unresolved'] + [
        n for n in report['updated'] if n not in written or
        abs(written[n]['value'] - float(values[n])) > 1e-12 * max(1.0, abs(float(values[n])))]
    if wrong:
        raise WorkflowError(f'{where}: writing the values of {wrong} into a copy of {source} '
                            f'failed; they are not constants of the model it writes.')
    copy_python_derivations(source, output_path, keep)
    return output_path


def cellml_imports(path, missing=None):
    '''The files the CellML file at ``path`` imports, and those they import, as real paths. An
    import whose file does not exist is left out; given a list ``missing``, it is appended there
    as ``(importing file, href)``.'''
    found, todo = [], [os.path.realpath(path)]
    seen = set(todo)
    while todo:
        current = todo.pop()
        for href in _import_hrefs(current):
            if '://' in href:
                continue
            imported = os.path.realpath(os.path.join(os.path.dirname(current), href))
            if not os.path.isfile(imported):
                if missing is not None:
                    missing.append((current, href))
            elif imported not in seen:
                seen.add(imported)
                found.append(imported)
                todo.append(imported)
    return found
