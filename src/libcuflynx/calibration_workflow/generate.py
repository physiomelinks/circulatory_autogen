'''
Generating a workflow model -- a library module on its own, or a module array -- with some of
its parameters overridden.
'''

import json
import os
import shutil

from libcuflynx.calibration_workflow.naming import STEP_VESSEL, host_model_name
from libcuflynx.calibration_workflow.spec import WorkflowError
from libcuflynx.derivations.core import OWN_PREFIX, copy_derivations, derivations_file_for
from libcuflynx.utilities import parameters_file

# the value generation writes for a parameter nothing gave one
UNSET_VALUE = 'EMPTY_MUST_BE_FILLED'


class UnsetModelParameters(RuntimeError):
    '''Generation left parameters without a value: ``model_names`` (``x_C``).'''

    def __init__(self, label, model_names):
        self.model_names = list(model_names)
        super().__init__(f'generating {label}: no value for {", ".join(self.model_names)}.')


_MODEL_EXTENSIONS = {'cellml': '.cellml', 'python': '.py', 'casadi_python': '.py',
                     'aadc_python': '.py', 'cpp': '.cpp'}


def read_parameter_rows(path):
    '''The rows of a generated model's parameters file (``<prefix>_parameters.json`` beside the
    generated model), named as the model names them (``parameters_file.model_parameter_rows``).'''
    return parameters_file.model_parameter_rows(path)


def with_overrides(doc, overrides, where=''):
    '''The parameters document ``doc`` with each row of ``overrides`` (``variable_name`` as a
    model's parameters file names it, ``C/q`` or ``mod__A/p``) set over what it has.'''
    for row in overrides:
        parameters_file.set_leaf(doc, parameters_file.name_path(row['variable_name'], where=where),
                                 parameters_file.leaf_from_row(row), where)
    return doc


def generate_parameterisation(target, work_dir, file_prefix, overrides=(), library_inputs=None,
                              model_type='cellml', solver=None, vessel=STEP_VESSEL,
                              protocol=None, instance_values=None, obs_data_path=None):
    '''Generate the module parameterisation ``target`` (a spec.Target) alone, as a single
    module-array record named ``vessel``, under ``work_dir``. A supermodule's record gets
    ``instance_values`` (``{sub: {var: parameter}}``) as its values in the model's parameters
    file, or a new instance's, from its version (``supermodules.instance_values_from_version``).

    ``overrides`` are parameter rows (``variable_name`` as a model's parameters file names it,
    ``mod__A/p``, ``units``, ``value``, ``data_reference``) set in the model's parameters file,
    which wins over every parameterisation and supermodule default. ``library_inputs`` are the
    generation keys that locate the modules (``module_library_dirs`` etc.).

    ``obs_data_path`` (a step's obs_data) gives the values of the obs_data inputs of the
    derivations the model embeds, and the series its python derivations read.

    Returns ``{'model_path', 'flat_model_path', 'parameters_path', 'resources_dir',
    'generated_models_dir', 'inp_data_dict'}`` (``flat_model_path``: the CellML with its
    imports resolved, None for other model types; ``parameters_path``: every value the model
    uses, the generated ``<prefix>_parameters.json``); raises RuntimeError when generation
    fails. Not MPI-aware: call it on one rank.

    ``protocol`` (``{qname: value}``, as :func:`select.protocol_values` reads an obs_data)
    gives the parameters generation leaves without a value: they are set in the model's
    parameters file and the model generated again. Parameters still without one raise
    :class:`UnsetModelParameters`.
    '''
    work_dir = os.path.abspath(work_dir)
    resources_dir = os.path.join(work_dir, 'resources')
    os.makedirs(resources_dir, exist_ok=True)
    record = {'name': vessel, 'module_type': target.module_type,
              'module_subtype': target.version, 'parameterisation': target.parameterisation,
              'inp_instances': [], 'out_instances': []}
    array = os.path.join(resources_dir, f'{file_prefix}_module_array.json')
    with open(array, 'w') as f:
        json.dump([record], f, indent=1)
    path = os.path.join(resources_dir, parameters_file.parameters_file_name(file_prefix))
    doc = parameters_file.new_document()
    values = _instance_values(record, library_inputs, instance_values)
    if values is not None:
        doc[vessel] = values
    parameters_file.write_parameters_file(path, with_overrides(doc, overrides, f'{path}: '))
    return _generate(work_dir, resources_dir, file_prefix, model_type, solver, library_inputs,
                     target.label(), protocol, obs_data_path)


def _instance_values(record, library_inputs, instance_values=None):
    '''The values of the module-array ``record`` in its model's parameters file when it is a
    supermodule instance (``instance_values`` if given, else a new instance's, from its version);
    None for a component.'''
    from libcuflynx.utilities.module_library import ModuleSources
    from libcuflynx.utilities.supermodules import instance_values_from_version
    registry = ModuleSources(dict(library_inputs or {})).supermodule_registry()
    key = (record['module_type'], record['module_subtype'])
    if key not in registry:
        return None
    if instance_values is not None:
        return instance_values
    return instance_values_from_version(registry[key], registry, record.get('parameterisation'),
                                        f'"{record["name"]}" {key}')


def generate_module_array(model, work_dir, file_prefix, overrides=(), library_inputs=None,
                          model_type='cellml', solver=None, protocol=None, obs_data_path=None):
    '''Generate the module array ``model`` (a spec.ModuleArray) under ``work_dir``, from a copy
    of its module array and its parameters file and, given a step's ``obs_data_path``, its
    derivations file with the files that names (the target, generated without one, keeps its
    parameters file's values for what they derive, and drops the derivations' own parameters,
    ``derivation_<name>``). ``overrides`` (rows named as a model's parameters
    file names them) are set over the parameters file's values. A select.SelectedArray is written
    from its records, its parameters file holding the target's entries of its supermodule
    instances with ``overrides`` over them. Returns as :func:`generate_parameterisation`.'''
    work_dir = os.path.abspath(work_dir)
    resources_dir = os.path.join(work_dir, 'resources')
    os.makedirs(resources_dir, exist_ok=True)
    path = os.path.join(resources_dir, parameters_file.parameters_file_name(file_prefix))
    doc = parameters_file.read_parameters_file(model.parameters)
    unembedded = None
    records = getattr(model, 'records', None)
    if records is not None:
        array = os.path.join(resources_dir, f'{file_prefix}_module_array.json')
        with open(array, 'w') as f:
            json.dump(records, f, indent=1)
        doc = dict(parameters_file.new_document(),
                   **{r['name']: doc[r['name']] for r in records
                      if r['name'] in doc and not parameters_file.is_leaf(doc[r['name']])})
    else:
        extension = os.path.splitext(model.module_array)[1].lower() or '.csv'
        array = os.path.join(resources_dir, f'{file_prefix}_module_array{extension}')
        shutil.copyfile(model.module_array, array)
        if obs_data_path:
            copy_derivations(model.parameters, path, _copy_file)
        else:
            # without its derivations, the model has none of their own parameters, and leaves
            # out what only they read
            doc = {key: value for key, value in doc.items() if not key.startswith(OWN_PREFIX)}
            derivations = derivations_file_for(model.parameters)
            if os.path.isfile(derivations):
                unembedded = derivations
    parameters_file.write_parameters_file(path, with_overrides(doc, overrides, f'{path}: '))
    if unembedded:
        library_inputs = dict(library_inputs or {}, unembedded_derivations=unembedded)
    return _generate(work_dir, resources_dir, file_prefix, model_type, solver, library_inputs,
                     model.label(), protocol, obs_data_path)


def _copy_file(source, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copyfile(source, destination)


def generate_external(model, work_dir, file_prefix, overrides=()):
    '''An external Python model (a spec.ExternalModel) is not generated: this writes the values
    it runs with, ``generated_models/<prefix>/<prefix>_parameters.json`` under ``work_dir`` --
    its ``SIM_HELPER.parameters`` defaults with ``overrides`` (rows named ``component/variable``)
    over them -- which the run reads as its ``external_parameters_file``. Returns as
    :func:`generate_parameterisation`, ``model_path`` being the model's own file.'''
    from libcuflynx.calibration_workflow.resolve import read_external_parameters
    work_dir = os.path.abspath(work_dir)
    resources_dir = os.path.join(work_dir, 'resources')
    generated_models_dir = os.path.join(work_dir, 'generated_models')
    model_dir = os.path.join(generated_models_dir, file_prefix)
    os.makedirs(resources_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, parameters_file.parameters_file_name(file_prefix))
    doc = parameters_file.new_document()
    reference = f'SIM_HELPER.parameters of {os.path.basename(model.path)}'
    for name, value in read_external_parameters(model.path, model.label()).items():
        parameters_file.set_leaf(doc, parameters_file.name_path(name),
                                 {'value': repr(float(value)), 'units': '',
                                  'data_reference': reference})
    parameters_file.write_parameters_file(path, with_overrides(doc, overrides, f'{path}: '))
    return {'model_path': model.path, 'flat_model_path': None, 'parameters_path': path,
            'resources_dir': resources_dir, 'generated_models_dir': generated_models_dir,
            'inp_data_dict': {'file_prefix': file_prefix, 'model_type': 'external_python',
                              'external_model_path': model.path,
                              'external_parameters_file': path}}


def generate_cellml(model, work_dir, file_prefix, overrides=(), model_type='cellml'):
    '''A CellML model (a spec.CellMLModel) keeps its own equations: this writes the values it
    runs with, ``generated_models/<prefix>/<prefix>_parameters.json`` under ``work_dir`` -- its
    constants, its parameters file's values over them, and ``overrides`` (rows named
    ``component/variable``) over those -- and ``<prefix>.cellml`` beside it, the model
    (flattened when it has imports) with every value that differs from its own written in, and
    the files of its python derivations, which give their values here too. As in a module array,
    a derivation does not set a value a step calibrated or set, or one the parameters file marks
    so.
    A Python ``model_type`` (``spec.CELLML_MODEL_TYPES`` other than ``cellml``) also gets
    ``<prefix>.py``, that CellML's code by ``PythonGenerator``, which is then the model the step
    runs (``model_path``); the CellML stays ``flat_model_path``. Returns as
    :func:`generate_parameterisation`.'''
    from libcuflynx.calibration_workflow.cellml_files import (read_cellml_constants,
                                                              write_cellml_with_values)
    from libcuflynx.calibration_workflow.resolve import read_cellml_parameters
    from libcuflynx.derivations.core import is_kept
    from libcuflynx.derivations.runtime import derived_model_values
    work_dir = os.path.abspath(work_dir)
    resources_dir = os.path.join(work_dir, 'resources')
    generated_models_dir = os.path.join(work_dir, 'generated_models')
    model_dir = os.path.join(generated_models_dir, file_prefix)
    os.makedirs(resources_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, parameters_file.parameters_file_name(file_prefix))
    own = read_cellml_constants(model.path, model.label())
    doc = parameters_file.new_document()
    for qname, constant in read_cellml_parameters(model, model.label()).items():
        reference = (f'initial value in {os.path.basename(model.path)}'
                     if constant['value'] == own[qname]['value']
                     else os.path.basename(model.parameters))
        parameters_file.set_leaf(doc, parameters_file.name_path(qname),
                                 {'value': repr(float(constant['value'])),
                                  'units': constant['units'], 'data_reference': reference})
    doc = with_overrides(doc, overrides, f'{path}: ')
    keep = {'/'.join(parameters_file.name_path(row['variable_name'])) for row in overrides
            if row.get('origin') != parameters_file.DERIVED}
    if model.parameters:
        keep |= {'/'.join(place) for place, leaf in parameters_file.leaves(
            parameters_file.read_parameters_file(model.parameters, kind=parameters_file.MODEL))
            if is_kept(leaf)}
    derived = derived_model_values(
        model.path, {'/'.join(place): leaf['value'] for place, leaf in parameters_file.leaves(doc)},
        keep)
    for qname, value in derived.items():
        leaf = parameters_file.get_leaf(doc, parameters_file.name_path(qname))
        if float(leaf['value']) != value:
            leaf.update(value=repr(value), origin=parameters_file.DERIVED,
                        data_reference='given by its python derivation')
    parameters_file.write_parameters_file(path, doc)
    values = {}
    for place, leaf in parameters_file.leaves(doc):
        qname = '/'.join(place)
        if qname not in own:
            raise WorkflowError(f'{model.label()}: a value is given for "{qname}", which is not '
                                f'a constant of the CellML model {model.path}.')
        if float(leaf['value']) != own[qname]['value']:
            values[qname] = float(leaf['value'])
    model_path = os.path.join(model_dir, f'{file_prefix}.cellml')
    write_cellml_with_values(model.path, values, model_path, model.label(), keep)
    cellml_path = model_path
    if model_type != 'cellml':
        # imported here: only a Python model type needs the generator
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        model_path = PythonGenerator(
            cellml_path, output_dir=model_dir, module_name=file_prefix,
            casadi_compat=(model_type == 'casadi_python'),
            aadc_compat=(model_type == 'aadc_python')).generate()
    return {'model_path': model_path, 'flat_model_path': cellml_path, 'parameters_path': path,
            'resources_dir': resources_dir, 'generated_models_dir': generated_models_dir,
            'inp_data_dict': {'file_prefix': file_prefix, 'model_type': model_type}}


def generate_model(model, work_dir, file_prefix, overrides=(), library_inputs=None,
                   model_type='cellml', solver=None, protocol=None, instance_values=None,
                   obs_data_path=None):
    '''Generate a workflow model of any kind: :func:`generate_module_array` for a
    spec.ModuleArray, :func:`generate_parameterisation` for a library module (a supermodule's
    with ``instance_values``, if given, as its instance's values), :func:`generate_external`
    for an external Python model (whatever ``model_type`` says), :func:`generate_cellml` for a
    CellML model.'''
    if model.kind == 'external':
        return generate_external(model, work_dir, file_prefix, overrides)
    if model.kind == 'cellml':
        return generate_cellml(model, work_dir, file_prefix, overrides, model_type)
    if model.kind == 'array':
        return generate_module_array(model, work_dir, file_prefix, overrides, library_inputs,
                                     model_type, solver, protocol=protocol,
                                     obs_data_path=obs_data_path)
    return generate_parameterisation(model, work_dir, file_prefix, overrides, library_inputs,
                                     model_type, solver, protocol=protocol,
                                     instance_values=instance_values, obs_data_path=obs_data_path)


def _unset(resources_dir, file_prefix):
    '''``[(name, units)]`` the failed generation left without a value, named as the model's
    parameters file names them (``C/x``), from the unfinished parameters file it wrote.'''
    path = os.path.join(resources_dir, f'{file_prefix}_parameters_unfinished.json')
    if not os.path.isfile(path):
        return []
    return [(r['variable_name'], r.get('units', ''))
            for r in parameters_file.read_parameter_rows(path)
            if (r.get('value') or '').strip() == UNSET_VALUE]


def _generate(work_dir, resources_dir, file_prefix, model_type, solver, library_inputs, label,
              protocol=None, obs_data_path=None):
    try:
        return _generate_once(work_dir, resources_dir, file_prefix, model_type, solver,
                              library_inputs, label, obs_data_path)
    except RuntimeError:
        unset = _unset(resources_dir, file_prefix)
        if not unset:
            raise
    given = {host_model_name(qname): (qname, value) for qname, value in (protocol or {}).items()}
    filled = [{'variable_name': name, 'units': units,
               'value': repr(float(given[host_model_name(name)][1])),
               'data_reference': 'start of the step\'s protocol (obs_data params_to_change)'}
              for name, units in unset if host_model_name(name) in given]
    missing = [host_model_name(name) for name, _ in unset if host_model_name(name) not in given]
    if missing:
        raise UnsetModelParameters(label, missing)
    path = os.path.join(resources_dir, parameters_file.parameters_file_name(file_prefix))
    parameters_file.write_parameters_file(
        path, with_overrides(parameters_file.read_parameters_file(path), filled, f'{path}: '))
    os.remove(os.path.join(resources_dir, f'{file_prefix}_parameters_unfinished.json'))
    return _generate_once(work_dir, resources_dir, file_prefix, model_type, solver,
                          library_inputs, label, obs_data_path)


def _generate_once(work_dir, resources_dir, file_prefix, model_type, solver, library_inputs,
                   label, obs_data_path=None):
    # imported here: generation pulls in libCellML, which nothing else in the workflow needs
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    generated_models_dir = os.path.join(work_dir, 'generated_models')
    config = {'file_prefix': file_prefix, 'input_param_file': f'{file_prefix}_parameters.json',
              'model_type': model_type, 'resources_dir': resources_dir,
              'generated_models_dir': generated_models_dir, 'DEBUG': False,
              # generation is not a run of the study: its dated user_inputs copy goes with the
              # staged resources, not into a param_id_output under the current directory
              'write_cuflynx_study': False}
    if solver:
        config['solver'] = solver
    if obs_data_path:
        config['param_id_obs_path'] = os.path.abspath(obs_data_path)
    config.update(library_inputs or {})
    if not generate_with_new_architecture(False, config):
        raise RuntimeError(f'generating {label} failed; the generator\'s messages above say '
                           f'why.')
    model_dir = os.path.join(generated_models_dir, file_prefix)
    flat = os.path.join(model_dir, f'{file_prefix}_flat.cellml')
    return {
        'model_path': os.path.join(model_dir,
                                   file_prefix + _MODEL_EXTENSIONS.get(model_type, '.cellml')),
        # the CellML model with its imports resolved into one file (cellml only)
        'flat_model_path': flat if os.path.isfile(flat) else None,
        # every value the model uses, in the form of a model's parameters file
        'parameters_path': os.path.join(model_dir,
                                        parameters_file.parameters_file_name(file_prefix)),
        'resources_dir': resources_dir,
        'generated_models_dir': generated_models_dir,
        'inp_data_dict': config,
    }
