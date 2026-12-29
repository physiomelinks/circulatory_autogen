"""Machine-readable JSON Schemas of libcuflynx's input files, shipped as package data.

The module config, module array and parameters schemas are physiome_schemas'
(https://github.com/physiomelinks/physiome_schemas), shared with CUFLynx, PhLynx and
physiome-modules: ``physiome_schemas/`` holds copies of one tagged version, and its
``pin.json`` the tag and commit (:data:`PHYSIOME_SCHEMAS`). They change by a physiome_schemas
PR and then a new pin, written by ``python -m libcuflynx.schemas.pin_physiome_schemas
<checkout>``. The other schemas are libcuflynx's own.

* ``module_array.schema.json`` -- ``<prefix>_module_array.json``: a list of instance records,
  in the current (PhLynx) or the older libcuflynx keys, with the optional ``per_submodule_inputs`` /
  ``per_submodule_outputs`` of a supermodule instance and the optional ``parameterisation``
  (an ``instance`` key is refused).
* ``module_config.schema.json`` -- ``*_modules_config.json``: component entries in either key
  style, with their ports and ``variables_and_units`` (and an optional
  ``default_parameterisation``, older name ``default_instance``), and supermodule entries.
* ``parameters.schema.json`` -- ``<prefix>_parameters.json`` (a model's parameter values) and
  ``parameterisations/<name>/<name>_parameters.json`` (a module's): nested instance,
  sub-instance, variable (``utilities/parameters_file.py``).
* ``obs_data.schema.json`` -- ``<name>_obs_data.json``: the optional ``obs_data_name``, the
  ``data_items``, ``prediction_items``, ``input_items`` and ``protocol_info`` (with
  ``protocol_traces`` and ``protocol_shapes``).
* ``derivations.schema.json`` -- ``<name>_derivations.json``: how parameters are calculated from
  obs_data input items, data items and other parameters, by a CellML model or a Python function
  (``libcuflynx.derivations``).
* ``python_derivations.schema.json`` -- ``<prefix>_python_derivations.json``, an output of
  generation: a generated model's python derivations in its parameter names, which its
  simulation helper evaluates at run time (``libcuflynx.derivations.runtime``).
* ``params_for_id.schema.json`` -- ``<prefix>_params_for_id.json``: the parameters a
  calibration identifies, a flat list of entries (version 1; ``utilities/params_for_id_file.py``).
  A params_for_id CSV is refused; ``cuflynx-upgrade params-for-id`` converts it.
* ``variable_mapping.schema.json`` -- ``<prefix>_variable_mapping.csv``: the JSON form of a
  variable mapping (the LaTeX symbol of each variable, for the methods text), which the CSV is
  converted to on read (``libcuflynx.reporting.variable_mapping.variable_mapping_document``);
  columns beyond libcuflynx's (such as a CellDL editor's ``bondgraph``) are kept.
* ``calibration_workflow.schema.json`` -- ``calibration_workflow.json``: ordered calibrations
  of module parameterisations merged into a supermodule parameterisation
  (``libcuflynx.calibration_workflow``, whose ``spec.py`` and ``resolve.py`` check the same
  rules and those that need the library).
* ``provenance_graph.schema.json`` -- ``provenance_graph.json``, an output rather than an input:
  how a workflow run's values were set, as nodes and edges (``libcuflynx.reporting.provenance``,
  which checks what it writes against the schema). CUFLynx draws the same file. The schema is
  closed, so its ``schema_version`` goes up whenever it gains or changes a kind, style or key,
  and a reader refuses a version it does not know.
* ``pde_definition.schema.json`` -- ``<name>_pde.json``: the mathematics of a PDE system (fields,
  equations, domains, boundary and interface conditions, local terms, CellML membranes, ports,
  outputs), with no discretisation (``libcuflynx.pde``).
* ``progress.schema.json`` -- ``progress.json``, an output: how far a running Sobol analysis,
  emulator training or profile likelihood is (``libcuflynx.utilities.progress``). Open: a phase
  may carry keys a reader does not know.
* ``calibration_record.schema.json`` -- ``<p>_calibration.json`` beside a parameter set: the
  date, libcuflynx version and sha256 of every input of the calibration workflow that wrote it
  (``libcuflynx.calibration_workflow.default_set``), or physiome-modules' calibration summary.

Every reader checks its file against its schema when it loads it
(:mod:`libcuflynx.schemas.validation`), so a schema is the definition of its file's structure:
what an editor, PhLynx or CUFLynx accepts is what libcuflynx accepts. The readers check only
what a schema cannot (that a file exists, that a vessel is in the model). For obs_data,
params_for_id and parameters the schema runs first. A variable mapping's reader first checks
that the CSV has the ``variable_name`` and ``latex`` columns, then the schema, then for a name
given twice; its writer first checks for an empty or repeated ``variable_name``, then the
schema. Module configs, module arrays and calibration workflows are checked by their readers
first, for those readers' more specific messages, and then by the schema. Enums that
libcuflynx keeps as registries (prior types, step kinds, data types, variable kinds ...) are
generated into libcuflynx's own schemas by :mod:`libcuflynx.schemas.registries`, which only
checks those in the physiome_schemas ones. Use :func:`schema_file` or
:func:`load_schema` to get at them.
"""

import json
import os

from libcuflynx.utilities.package_resources import package_data_file

MODULE_ARRAY_SCHEMA = 'module_array.schema.json'
MODULE_CONFIG_SCHEMA = 'module_config.schema.json'
OBS_DATA_SCHEMA = 'obs_data.schema.json'
PARAMS_FOR_ID_SCHEMA = 'params_for_id.schema.json'
CALIBRATION_WORKFLOW_SCHEMA = 'calibration_workflow.schema.json'
VARIABLE_MAPPING_SCHEMA = 'variable_mapping.schema.json'
PARAMETERS_SCHEMA = 'parameters.schema.json'
DERIVATIONS_SCHEMA = 'derivations.schema.json'
PYTHON_DERIVATIONS_SCHEMA = 'python_derivations.schema.json'
PROVENANCE_GRAPH_SCHEMA = 'provenance_graph.schema.json'
PROGRESS_SCHEMA = 'progress.schema.json'
PDE_DEFINITION_SCHEMA = 'pde_definition.schema.json'
CALIBRATION_RECORD_SCHEMA = 'calibration_record.schema.json'


#: The directory of the pinned physiome_schemas copies, and the pin file in it.
PHYSIOME_SCHEMAS_DIR = 'physiome_schemas'
PHYSIOME_SCHEMAS_PIN = 'pin.json'
#: The schemas that are physiome_schemas', not libcuflynx's.
PHYSIOME_SCHEMA_NAMES = (MODULE_ARRAY_SCHEMA, MODULE_CONFIG_SCHEMA, PARAMETERS_SCHEMA)


def schema_file(name):
    """The shipped schema ``name`` as an :class:`importlib.abc.Traversable`."""
    if name in PHYSIOME_SCHEMA_NAMES:
        return package_data_file('libcuflynx.schemas', PHYSIOME_SCHEMAS_DIR, name)
    return package_data_file('libcuflynx.schemas', name)


def load_schema(name):
    """The shipped schema ``name`` (e.g. ``MODULE_ARRAY_SCHEMA``) as a dict."""
    return json.loads(schema_file(name).read_text(encoding='utf-8'))


def source_schemas_dir():
    """This package's schemas directory when it is in a source checkout (with a
    ``pyproject.toml`` above ``src/``), else None: the place a command that rewrites schemas
    may write."""
    here = os.path.dirname(os.path.abspath(str(schema_file(OBS_DATA_SCHEMA))))
    root = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    return here if os.path.isfile(os.path.join(root, 'pyproject.toml')) else None


def _physiome_schemas_pin():
    pin = json.loads(package_data_file('libcuflynx.schemas', PHYSIOME_SCHEMAS_DIR,
                                       PHYSIOME_SCHEMAS_PIN).read_text(encoding='utf-8'))
    return {'tag': pin['tag'], 'commit': pin['commit']}


#: The physiome_schemas version of the module config, module array and parameters schemas:
#: ``{"tag": "v0.2.0", "commit": "<sha>"}``, read from ``physiome_schemas/pin.json``.
PHYSIOME_SCHEMAS = _physiome_schemas_pin()
