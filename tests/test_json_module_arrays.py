"""JSON module arrays, CSV read through the same records, and supermodules.

A module array may be ``<prefix>_module_array.json`` -- a list of records (``name, module_type,
module_subtype, inp_instances, out_instances``) -- and a CSV array is read by converting each row
to the same record (utilities/config_schemas.py).

A supermodule is a module config entry with ``"module_format": "supermodule"`` and the
``submodule_versions`` it is built from; its instances are its own module array beside the config
(tests/_supermodules.py writes both from one dict). An instance of it in a module array expands
into ``<instance>__<sub>`` records before anything else sees the array (utilities/supermodules.py).
Its hosts are linked to submodules by ``per_submodule_inputs`` / ``per_submodule_outputs``.

The fixture modules are those of test_config_schemas.py.
"""
import copy
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from _supermodules import split_supermodule, write_supermodule, write_supermodules
from test_config_schemas import (FULL_PARAMS, FULL_ROWS, _assert_same_generated_models,
                                 _prescribed_params, _simulate, _write_library, modules_config)

from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from libcuflynx.utilities.config_schemas import (load_supermodule_registry, load_module_array,
                                                 main as config_schemas_main,
                                                 normalise_module_config_entry,
                                                 read_module_array_records, module_array_path,
                                                 module_array_to_json, vessel_records_to_frame)
from libcuflynx.utilities.module_library import ModuleSources
from libcuflynx.utilities.supermodules import (expand_supermodules, instance_values_from_version,
                                               write_instance_parameters)
from libcuflynx.utilities import parameters_file
from _parameters import MODULE, read_parameters, write_parameters
import _module_library as module_library
from libcuflynx.utilities.mpi_utils import launcher_environment

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOURCES_DIR = os.path.join(REPO_ROOT, 'tests', 'test_inputs', 'resources')


# --------------------------------------------------------------------------------------------
# fixtures: a module library with supermodules
# --------------------------------------------------------------------------------------------

def _rec(name, module_type, inp=(), out=(), subtype='nn', **extra):
    """A PhLynx-key record."""
    record = {'name': name, 'module_type': module_type, 'module_subtype': subtype,
              'inp_instances': list(inp), 'out_instances': list(out)}
    record.update(extra)
    return record


# supermodules are written with their instance records inline, as "submodules"; on disk they
# are a config entry with submodule_versions and a module array (tests/_supermodules.py)

# "flowpair": a collector fed by the host, and a Multiply gain feeding a host reader
FLOWPAIR = {
    'module_type': 'flowpair', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
    'description': 'a flow collector and a gain, for tests',
    'submodules': [_rec('coll', 'collector'), _rec('g', 'gain')],
    'default_parameterisation': 'default',
    # its template, in its default parameterisation: the values a new instance starts from
    'instance_parameters': {'g': {'mean': ('1.5e-05', 'm3_per_s', 'flowpair_default'),
                                  'amp': ('0.25', 'dimensionless', 'flowpair_default'),
                                  'omega': ('3.0', 'per_s', 'flowpair_default')}},
}
FLOWPAIR_DEFAULTS = [  # (variable_name, units, value) of its parameterisation "default": a global
    ('global/some_global', 'dimensionless', '7.0'),
]
# "inner": a gain feeding a reader, internally; "outer" nests an "inner" next to a collector
INNER = {
    'module_type': 'inner', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
    'submodules': [_rec('g', 'gain', out=['rd']), _rec('rd', 'reader', inp=['g'])],
}
OUTER = {
    'module_type': 'outer', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
    'submodules': [
        _rec('src', 'flow_src', out=['coll']),
        _rec('coll', 'collector', inp=['src']),
        _rec('in', 'inner', subtype='supermodule'),
    ],
}
# a cycle: loop_a contains a loop_b, which contains a loop_a
LOOP_A = {'module_type': 'loop_a', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
          'submodules': [_rec('b', 'loop_b', subtype='supermodule')]}
LOOP_B = {'module_type': 'loop_b', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
          'submodules': [_rec('a', 'loop_a', subtype='supermodule')]}

SUPERMODULES = [FLOWPAIR, INNER, OUTER, LOOP_A, LOOP_B]
FLOWPAIR_ENTRY, FLOWPAIR_RECORDS, _ = split_supermodule(FLOWPAIR)


@pytest.fixture(scope='module')
def super_library_dir(tmp_path_factory):
    directory = _write_library(tmp_path_factory.mktemp('super_modules'), {
        'schema_test_modules_config.json': modules_config(),
    })
    # its global first; write_supermodules adds the template to the same parameterisation
    write_parameters(os.path.join(directory, 'parameterisations', 'default',
                                  'default_parameters.json'),
                     [{'variable_name': name, 'units': units, 'value': value,
                       'data_reference': 'flowpair_default'}
                      for name, units, value in FLOWPAIR_DEFAULTS], MODULE)
    write_supermodules(directory, SUPERMODULES, 'super_modules_config.json')
    return directory


@pytest.fixture(scope='module')
def registry(super_library_dir):
    return load_supermodule_registry([os.path.join(super_library_dir, 'super_modules_config.json')])


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def _write_csv(path, records):
    with open(path, 'w') as f:
        f.write('name,module_subtype,module_type,inp_instances,out_instances\n')
        for r in records:
            f.write(f"{r['name']},{r['module_subtype']},{r['module_type']},"
                    f"{' '.join(r['inp_instances'])},{' '.join(r['out_instances'])}\n")


def _write_array(resources_dir, prefix, records, fmt):
    """Write ``records`` as csv or json."""
    if fmt == 'csv':
        path = os.path.join(resources_dir, f'{prefix}_module_array.csv')
        _write_csv(path, records)
        return path
    path = os.path.join(resources_dir, f'{prefix}_module_array.json')
    with open(path, 'w') as f:
        json.dump(records, f, indent=1)
    return path


def _write_instances(array, modules_dir):
    """Each supermodule instance of the module array ``array`` gets its values in the model's
    parameters file, new from its version (the supermodules in ``modules_dir``, an
    external_modules_dir)."""
    write_instance_parameters(array, ModuleSources({'external_modules_dir': modules_dir})
                              .supermodule_registry())


def _write_host_parameters(path, params, data_reference='test'):
    """Set ``params`` in the model's parameters file ``path``, over what it holds (its
    supermodule instances' values, made from their versions)."""
    doc = (parameters_file.read_parameters_file(path) if os.path.isfile(path)
           else parameters_file.new_document())
    for row in params:
        parameters_file.set_leaf(doc, parameters_file.name_path(row[0]), {
            'value': row[2], 'units': row[1],
            'data_reference': row[3] if len(row) > 3 else data_reference})
    parameters_file.write_parameters_file(path, doc)


def _generate(work_dir, modules_dir, prefix, records, params, fmt='json', data_reference='test'):
    """Write the module array, its parameters, and its supermodule instances' values (new,
    from their versions), and generate the model; returns the CellML path."""
    work_dir = str(work_dir)
    resources_dir = os.path.join(work_dir, 'resources')
    os.makedirs(resources_dir, exist_ok=True)
    _write_instances(_write_array(resources_dir, prefix, records, fmt), modules_dir)
    _write_host_parameters(os.path.join(resources_dir, f'{prefix}_parameters.json'), params,
                           data_reference)
    generated_dir = os.path.join(work_dir, 'generated_models')
    config = {
        'file_prefix': prefix,
        'input_param_file': f'{prefix}_parameters.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'resources_dir': resources_dir,
        'generated_models_dir': generated_dir,
        'external_modules_dir': modules_dir,
        'DEBUG': False,
    }
    assert generate_with_new_architecture(False, config), f'generation of {prefix} failed'
    return os.path.join(generated_dir, prefix, f'{prefix}.cellml')


def _full_records():
    return [_rec(name, module_type, inp, out) for name, module_type, inp, out in FULL_ROWS]


def _generated_parameters(cellml_path):
    prefix = os.path.splitext(os.path.basename(cellml_path))[0]
    # the generated model's parameters, named as the model names them
    return {row['variable_name']: row for row in parameters_file.model_parameter_rows(
        os.path.join(os.path.dirname(cellml_path), f'{prefix}_parameters.json'))}


def _expand(records, registry):
    """Expand ``records``: ``(records, the supermodules' globals)``."""
    from libcuflynx.utilities.config_schemas import normalise_vessel_records
    records = normalise_vessel_records(records, 'test')
    return expand_supermodules(records, registry, 'test')


def read_records(records):
    from libcuflynx.utilities.config_schemas import normalise_vessel_records
    return normalise_vessel_records(records)


def _links(records):
    return {r['name']: (r['inp_instances'], r['out_instances']) for r in records}


# the host model the flowpair instance sits in: two sources feed its collector, its gain
# feeds a reader
def _flowpair_host(instance='pair', per_inputs=None, per_outputs=None):
    return [
        _rec('src_a', 'flow_src', out=[instance]),
        _rec('src_b', 'flow_src', out=[instance]),
        _rec(instance, 'flowpair', subtype='supermodule',
             per_submodule_inputs=per_inputs if per_inputs is not None else {'coll': ['src_a', 'src_b']},
             per_submodule_outputs=per_outputs if per_outputs is not None else {'g': ['rd']}),
        _rec('rd', 'reader', inp=[instance]),
    ]


def _flowpair_flattened(instance='pair', join='__'):
    """The flowpair host expanded by hand. With join='_' it is an array that can be generated
    (a name may not contain '__'); compare it with _assert_same_up_to_level_joins."""
    coll, g = f'{instance}{join}coll', f'{instance}{join}g'
    return [
        _rec('src_a', 'flow_src', out=[coll]),
        _rec('src_b', 'flow_src', out=[coll]),
        _rec(coll, 'collector', inp=['src_a', 'src_b']),
        _rec(g, 'gain', out=['rd']),
        _rec('rd', 'reader', inp=[g]),
    ]


def _assert_same_up_to_level_joins(flattened, expanded):
    """The expanded model's files, with its '__' level joins written '_', are the files of
    the model generated from the same array flattened by hand with '_' joins. The generated
    parameters files are nested as each model's own parameters file is, so they are compared by
    the model's names for their parameters."""
    dir_a, dir_b = os.path.dirname(flattened), os.path.dirname(expanded)
    names = sorted(f for f in os.listdir(dir_a) if os.path.isfile(os.path.join(dir_a, f)))
    assert names == sorted(f for f in os.listdir(dir_b) if os.path.isfile(os.path.join(dir_b, f)))
    for name in names:
        if name.endswith('_parameters.json'):
            rows_a = parameters_file.model_parameter_rows(os.path.join(dir_a, name))
            rows_b = parameters_file.model_parameter_rows(os.path.join(dir_b, name))
            assert sorted(rows_a, key=lambda r: r['variable_name']) == sorted(
                ({k: v.replace('__', '_') for k, v in r.items()} for r in rows_b),
                key=lambda r: r['variable_name']), name
            continue
        with open(os.path.join(dir_a, name), 'rb') as fa, open(os.path.join(dir_b, name), 'rb') as fb:
            assert fa.read() == fb.read().replace(b'__', b'_'), name


HOST_PARAMS = (_prescribed_params('src_a', 1.0e-5, 0.5, 6.0) +
               _prescribed_params('src_b', 2.0e-5, 0.3, 4.0))


def _flowpair_defaults(instance, join='_'):
    '''The values of a new flowpair instance (its template) as host rows of the vessels
    ``<instance><join><submodule>``. Its parameterisation's global ``some_global`` is left out: no
    module of the flattened model declares it, so a host file may not set it.'''
    return [(f'{instance}{join}{sub}/{var}', units, value, reference)
            for sub, values in FLOWPAIR['instance_parameters'].items()
            for var, (value, units, reference) in values.items()]


# --------------------------------------------------------------------------------------------
# 1. JSON and CSV
# --------------------------------------------------------------------------------------------

@pytest.mark.integration
def test_json_generates_the_same_model_as_csv(tmp_path, super_library_dir):
    records = _full_records()
    reference = _generate(tmp_path / 'csv', super_library_dir, 'jv_full', records, FULL_PARAMS,
                          fmt='csv')
    path = _generate(tmp_path / 'json', super_library_dir, 'jv_full', records, FULL_PARAMS)
    _assert_same_generated_models(reference, path)


@pytest.mark.unit
def test_json_and_csv_give_the_same_frame(tmp_path):
    records = _full_records()
    frames = {}
    for fmt in ('csv', 'json'):
        directory = tmp_path / fmt
        directory.mkdir()
        frames[fmt] = load_module_array(_write_array(str(directory), 'm', records, fmt))[0]
    assert frames['json'].equals(frames['csv'])
    assert list(frames['csv'].columns) == ['name', 'module_type', 'module_subtype', 'inp_instances',
                                           'out_instances', 'inp_port_types', 'out_port_types']
    assert frames['csv'].iloc[2].tolist() == ['coll', 'collector', 'nn', ['src_a', 'src_b'], [],
                                              {}, {}]


@pytest.mark.unit
def test_space_separated_lists_are_accepted_in_json(tmp_path):
    path = tmp_path / 'm_module_array.json'
    path.write_text(json.dumps([_rec('a', 'flow_src', out=['b c'])]))
    assert read_module_array_records(str(path))[0]['out_instances'] == ['b', 'c']
    path.write_text(json.dumps([{'name': 'a', 'module_type': 'x', 'module_subtype': 'nn',
                                 'out_instances': 'b  c'}]))
    record = read_module_array_records(str(path))[0]
    assert record['out_instances'] == ['b', 'c'] and record['inp_instances'] == []


@pytest.mark.unit
@pytest.mark.parametrize('record, message', [
    ({'name': 'a', 'module_type': 'x', 'module_subtype': 'nn', 'out_vessels': []},
     r'record 1 \("a"\) has \[\'out_vessels\'\], keys libcuflynx no longer reads.*'
     r'cuflynx-upgrade module-array'),
    ({'name': 'a', 'module_type': 'x'}, r'record 1 \("a"\): "module_subtype" is required'),
    ({'module_type': 'x', 'module_subtype': 'nn'}, r'record 1: "name" is required'),
    ({'name': 'a', 'module_type': 'x', 'module_subtype': 'nn', 'inp_instances': [1]},
     r'"inp_instances" must be a list of names'),
    ({'name': 'a', 'module_type': 'x', 'module_subtype': 'nn',
      'per_submodule_inputs': [{'p': ['h'], 'q': ['h']}]}, r'"per_submodule_inputs"\[0\] must be'),
    ('not a record', r'record 1 is a str'),
])
def test_bad_json_records_are_reported_with_file_index_and_key(tmp_path, record, message):
    path = tmp_path / 'm_module_array.json'
    path.write_text(json.dumps([_rec('ok', 'flow_src'), record]))
    with pytest.raises(ValueError, match=message) as info:
        read_module_array_records(str(path))
    assert str(path) in str(info.value)


@pytest.mark.unit
def test_module_array_file_is_looked_for_json_first(tmp_path):
    assert module_array_path(str(tmp_path), 'm').endswith('m_module_array.csv')
    (tmp_path / 'm_module_array.csv').write_text('')
    assert module_array_path(str(tmp_path), 'm').endswith('m_module_array.csv')
    (tmp_path / 'm_module_array.json').write_text('')
    # both: the JSON is used, and the CSV named in a warning (a CSV edited after `to-json`
    # wrote the JSON beside it would otherwise be ignored silently)
    with pytest.warns(UserWarning, match='Using m_module_array.json; the others are ignored'):
        assert module_array_path(str(tmp_path), 'm').endswith('m_module_array.json')


# --------------------------------------------------------------------------------------------
# 2. CSV -> JSON -> records
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_csv_to_json_round_trip(tmp_path):
    csv_path = _write_array(str(tmp_path), 'm', _full_records(), 'csv')
    json_path = module_array_to_json(csv_path, str(tmp_path / 'm.json'))
    assert read_module_array_records(json_path) == read_module_array_records(csv_path)
    with open(json_path) as f:
        text = f.read()
    raw = json.loads(text)
    assert len(text.splitlines()) == len(raw) + 2  # one record per line
    assert list(raw[0]) == ['name', 'module_type', 'module_subtype', 'inp_instances',
                            'out_instances']


@pytest.mark.unit
def test_to_json_command_line(tmp_path):
    csv_a = _write_array(str(tmp_path), 'a', _full_records(), 'csv')
    csv_b = _write_array(str(tmp_path), 'b', _full_records()[:3], 'csv')
    assert config_schemas_main(['to-json', csv_a, csv_b]) == 0
    assert 'module_type' in json.loads((tmp_path / 'b_module_array.json').read_text())[0]
    result = subprocess.run([sys.executable, '-m', 'libcuflynx.utilities.config_schemas',
                             'to-json', csv_a], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, env=launcher_environment(os.environ))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(tmp_path / 'a_module_array.json')


# --------------------------------------------------------------------------------------------
# 3. supermodules
# --------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_supermodule_entries_are_normalised_and_kept_out_of_the_module_dataframe(
        super_library_dir, registry):
    from libcuflynx.parsers.PrimitiveParsers import JSONFileParser
    entry = normalise_module_config_entry(FLOWPAIR_ENTRY)
    assert (entry['module_type'], entry['module_subtype']) == ('flowpair', 'supermodule')
    assert entry['submodule_versions'] == [{'module_type': 'collector', 'module_subtype': 'nn'},
                                           {'module_type': 'gain', 'module_subtype': 'nn'}]
    assert 'submodules' not in entry
    assert normalise_module_config_entry(split_supermodule(INNER)[0])['module_type'] == 'inner'
    # the registry reads each version's instances from its module array
    flowpair = registry[('flowpair', 'supermodule')]
    assert [s['name'] for s in flowpair['submodules']] == ['coll', 'g']
    assert flowpair['submodules'][0]['module_type'] == 'collector'
    assert set(registry) == {('flowpair', 'supermodule'), ('inner', 'supermodule'),
                             ('outer', 'supermodule'), ('loop_a', 'supermodule'),
                             ('loop_b', 'supermodule')}
    frame = JSONFileParser().json_files_to_dataframe(
        [os.path.join(super_library_dir, f) for f in ('super_modules_config.json',
                                                      'schema_test_modules_config.json')])
    assert 'flowpair' not in set(frame['module_type'])
    assert 'submodules' not in frame.columns


@pytest.mark.unit
@pytest.mark.parametrize('entry, message', [
    (dict(FLOWPAIR_ENTRY, component_file='x.cellml'), 'has "component_file"'),
    (dict(FLOWPAIR_ENTRY, BC_type='supermodule'), 'no longer reads'),
    # inline instance records: the converter is named
    (FLOWPAIR, r"has \['submodules'\], keys libcuflynx no longer reads.*"
               r"cuflynx-upgrade module-config lib\.json"),
    (dict(FLOWPAIR_ENTRY, submodule_versions=[]), 'needs "submodule_versions"'),
    (dict(FLOWPAIR_ENTRY, submodule_versions='gain'), 'needs "submodule_versions"'),
    ({k: v for k, v in FLOWPAIR_ENTRY.items() if k != 'submodule_versions'},
     'needs "submodule_versions"'),
    (dict(FLOWPAIR_ENTRY, submodule_versions=['gain']), 'a submodule version is'),
    (dict(FLOWPAIR_ENTRY, submodule_versions=[{'module_type': 'gain'}]), 'a submodule version is'),
    (dict(FLOWPAIR_ENTRY, submodule_versions=[{'module_type': 'gain', 'module_subtype': 'nn',
                                               'name': 'g'}]), 'a submodule version is'),
    (dict(FLOWPAIR_ENTRY, submodule_versions=[{'module_type': 'gain', 'module_subtype': ' '}]),
     'a submodule version is'),
    (dict(FLOWPAIR_ENTRY, submodule_versions=[{'module_type': 'gain', 'module_subtype': 'nn'}] * 2),
     r"lists \[\('gain', 'nn'\)\] more than once"),
])
def test_bad_supermodule_entries(entry, message):
    with pytest.raises(ValueError, match=message):
        normalise_module_config_entry(entry, source='lib.json')


@pytest.mark.unit
@pytest.mark.parametrize('records, versions, message', [
    ([dict(_rec('coll', 'collector'), parameterisation='p'), _rec('g', 'gain')], None,
     r"\['coll'\] name a parameterisation\. A submodule's values are in the supermodule's "
     r"default parameterisation"),
    ([_rec('coll', 'collector'), _rec('g', 'gain'), _rec('rd', 'reader')], None,
     r"instances of \[\('reader', 'nn'\)\].*does not list"),
    ([_rec('coll', 'collector')], None,
     r"lists submodule_versions \[\('gain', 'nn'\)\], which no instance"),
    ([_rec('coll', 'collector'), _rec('coll', 'gain')], None, r"names \['coll'\] are repeated"),
    ([_rec('coll', 'collector', inp=['nowhere']), _rec('g', 'gain')], None,
     r'record 0 \("coll"\): "inp_instances" names \[\'nowhere\'\], which are not submodules'),
    ([_rec('coll', 'collector'), _rec('g', 'gain', out=['host'])], None,
     r'"out_instances" names \[\'host\'\], which are not submodules'),
    ([_rec('coll', 'collector'), _rec('in', 'inner', subtype='supermodule',
                                      per_submodule_inputs={'rd': ['outside']})],
     [('collector', 'nn'), ('inner', 'supermodule')],
     r'"per_submodule_inputs" names \[\'outside\'\] for "rd", which are not submodules'),
])
def test_bad_supermodule_arrays(tmp_path, records, versions, message):
    """A supermodule version's module array is checked when the registry reads it, against
    the versions its config lists."""
    entry, _, _ = split_supermodule(dict(FLOWPAIR, submodules=records))
    if versions is None:
        versions = [('collector', 'nn'), ('gain', 'nn')]
    entry['submodule_versions'] = [{'module_type': t, 'module_subtype': s} for t, s in versions]
    config = tmp_path / 'flowpair_supermodule_modules_config.json'
    config.write_text(json.dumps([entry]))
    (tmp_path / 'flowpair_supermodule_module_array.json').write_text(json.dumps(records))
    with pytest.raises(ValueError, match=message) as error:
        load_supermodule_registry([str(config)])
    assert 'flowpair_supermodule_' in str(error.value)


@pytest.mark.unit
def test_a_supermodule_without_its_module_array_is_an_error(tmp_path):
    config = tmp_path / 'flowpair_supermodule_modules_config.json'
    config.write_text(json.dumps([FLOWPAIR_ENTRY]))
    with pytest.raises(ValueError, match=r'its module array .*flowpair_supermodule_module_array'
                                         r'\.json, which lists its submodule instances.*does not '
                                         r'exist'):
        load_supermodule_registry([str(config)])


@pytest.mark.unit
def test_a_supermodule_s_module_array_is_not_read_as_a_module_config(super_library_dir):
    """external_modules_dir reads every JSON file in it as a config, but the module arrays
    beside a supermodule's config."""
    files = module_library.module_sources(external_modules_dir=super_library_dir).config_files
    assert sorted(os.path.basename(f) for f in files) == ['schema_test_modules_config.json',
                                                          'super_modules_config.json']


@pytest.mark.unit
def test_the_module_array_is_found_beside_the_config_by_type_and_subtype(tmp_path):
    from libcuflynx.utilities.config_schemas import supermodule_array_path
    config = write_supermodule(tmp_path / 'lib', FLOWPAIR, 'anything_modules_config.json')
    assert supermodule_array_path(config, FLOWPAIR_ENTRY) == \
        str(tmp_path / 'lib' / 'flowpair_supermodule_module_array.json')
    entry = load_supermodule_registry([config])[('flowpair', 'supermodule')]
    assert entry['submodules'] == read_records(FLOWPAIR_RECORDS)


@pytest.mark.unit
def test_expansion_prefixes_and_links_hosts(registry):
    expanded, _ = _expand(_flowpair_host(), registry)
    assert [r['name'] for r in expanded] == ['src_a', 'src_b', 'pair__coll', 'pair__g', 'rd']
    flattened = _flowpair_flattened()
    assert _links(expanded) == _links(flattened)
    assert vessel_records_to_frame(expanded).equals(vessel_records_to_frame(flattened))


@pytest.mark.unit
def test_host_order_is_kept_and_hosts_are_prepended_and_appended(registry):
    config = copy.deepcopy(registry)
    # a flowpair variant whose collector has an internal input and whose gain an internal output
    config[('flowpair', 'supermodule')]['submodules'] = read_records([
        _rec('coll', 'collector', inp=['g']), _rec('g', 'gain', out=['coll'])])
    host = [
        _rec('h1', 'flow_src', out=['x', 'pair', 'y']),
        _rec('pair', 'flowpair', subtype='supermodule',
             per_submodule_inputs={'g': ['h1'], 'coll': ['h1']},
             per_submodule_outputs={'g': ['h2']}),
        _rec('h2', 'reader', inp=['a', 'pair', 'b']),
        _rec('x', 'reader'), _rec('y', 'reader'), _rec('a', 'gain'), _rec('b', 'gain'),
    ]
    links = _links(_expand(host, config)[0])
    # the instance name is replaced in place, in per_submodule_inputs order
    assert links['h1'][1] == ['x', 'pair__g', 'pair__coll', 'y']
    assert links['h2'][0] == ['a', 'pair__g', 'b']
    # hosts come before the internal inputs, and after the internal outputs
    assert links['pair__coll'] == (['h1', 'pair__g'], [])
    assert links['pair__g'] == (['h1'], ['pair__coll', 'h2'])


@pytest.mark.unit
def test_port_types_follow_the_names_expansion_gives(registry):
    """A host's port types for a supermodule instance go to each submodule it links to, a
    submodule's for a sibling are prefixed, and the instance's for a host go to the submodules
    that host links to; then each connection carries them on both sides."""
    from libcuflynx.utilities.config_schemas import share_connection_port_types
    config = copy.deepcopy(registry)
    config[('flowpair', 'supermodule')]['submodules'] = read_records([
        _rec('coll', 'collector', inp=['g']),
        _rec('g', 'gain', out=[{'name': 'coll', 'port_types': ['t_inner']}])])
    host = [
        _rec('h1', 'flow_src', out=['x', {'name': 'pair', 'port_types': ['t_h1']}]),
        _rec('pair', 'flowpair', subtype='supermodule',
             out=[{'name': 'h2', 'port_types': ['t_h2']}],
             per_submodule_inputs={'g': ['h1'], 'coll': ['h1']},
             per_submodule_outputs={'g': ['h2']}),
        _rec('h2', 'reader', inp=['pair']), _rec('x', 'reader'),
    ]
    expanded = {r['name']: r for r in share_connection_port_types(_expand(host, config)[0])}
    assert expanded['h1']['out_port_types'] == {'pair__g': ['t_h1'], 'pair__coll': ['t_h1']}
    assert expanded['pair__g']['out_port_types'] == {'pair__coll': ['t_inner'], 'h2': ['t_h2']}
    assert expanded['pair__g']['inp_port_types'] == {'h1': ['t_h1']}
    assert expanded['pair__coll']['inp_port_types'] == {'h1': ['t_h1'], 'pair__g': ['t_inner']}
    assert expanded['h2']['inp_port_types'] == {'pair__g': ['t_h2']}


@pytest.mark.unit
def test_per_submodule_as_a_dict_equals_a_list_of_dicts(registry):
    as_dict = _flowpair_host(per_inputs={'coll': ['src_a', 'src_b']}, per_outputs={'g': ['rd']})
    as_list = _flowpair_host(per_inputs=[{'coll': ['src_a', 'src_b']}], per_outputs=[{'g': ['rd']}])
    assert _expand(as_dict, registry) == _expand(as_list, registry)
    with pytest.raises(ValueError, match='lists submodule "coll" twice'):
        _expand(_flowpair_host(per_inputs=[{'coll': ['src_a']}, {'coll': ['src_b']}]), registry)


@pytest.mark.integration
def test_supermodule_generates_the_same_model_as_the_flattened_array_and_runs(
        tmp_path, super_library_dir):
    params = HOST_PARAMS + _flowpair_defaults('pair')
    flattened = _generate(tmp_path / 'flat', super_library_dir, 'jv_pair',
                          _flowpair_flattened(join='_'), params)
    # the instance's parameters file stands in for the flattened model's gain parameters
    expanded = _generate(tmp_path / 'super', super_library_dir, 'jv_pair', _flowpair_host(),
                         HOST_PARAMS)
    _assert_same_up_to_level_joins(flattened, expanded)
    results = _simulate(expanded, ['pair__coll/v_seen', 'rd/v_seen', 'pair/coll/v_seen'])
    assert results['pair__coll/v_seen'].size > 0 and results['rd/v_seen'].size > 0
    # the submodule's output by its path, the form to write
    assert np.array_equal(results['pair/coll/v_seen'], results['pair__coll/v_seen'])


@pytest.mark.integration
def test_a_supermodule_parameterisation_applies_and_host_values_override_it(tmp_path,
                                                                            super_library_dir):
    host = HOST_PARAMS + [('pair/g/mean', 'm3_per_s', '9e-06', 'host_value')]
    params = _generated_parameters(_generate(tmp_path, super_library_dir, 'jv_defaults',
                                             _flowpair_host(), host))
    assert (params['mean_pair__g']['value'], params['mean_pair__g']['data_reference']) == \
        ('9e-06', 'host_value')
    assert (params['amp_pair__g']['value'], params['amp_pair__g']['data_reference']) == \
        ('0.25', 'flowpair_default')
    assert params['omega_pair__g']['value'] == '3.0'


@pytest.mark.unit
def test_supermodule_parameters_are_renamed_and_globals_added_once(registry):
    host = _flowpair_host('p1') + [
        _rec('src_c', 'flow_src', out=['p2']),
        _rec('p2', 'flowpair', subtype='supermodule', per_submodule_inputs={'coll': ['src_c']}),
    ]
    _, rows = _expand(host, registry)
    # the parameterisation's global, once; the instances' values are the model's file's
    assert [row['variable_name'] for row in rows] == ['some_global']
    assert rows[0] == {'variable_name': 'some_global', 'units': 'dimensionless', 'value': '7.0',
                       'data_reference': 'flowpair_default',
                       'source': 'flowpair/supermodule parameterisation default'}


@pytest.mark.unit
def test_merge_default_parameters_keeps_host_rows():
    import numpy as np
    from libcuflynx.parsers.ModelParsers import merge_default_parameters
    dtype = [(c, '<U80') for c in ('variable_name', 'units', 'value', 'data_reference')]
    host = np.array([('a', 'm', '1', 'host')], dtype=dtype)
    merged = merge_default_parameters(host, [
        {'variable_name': 'a', 'units': 'm', 'value': '2', 'data_reference': 'default'},
        {'variable_name': 'b', 'units': 'm', 'value': '3', 'data_reference': 'default'}])
    assert merged.tolist() == [('a', 'm', '1', 'host'), ('b', 'm', '3', 'default')]


@pytest.mark.unit
@pytest.mark.parametrize('change, message', [
    # an unknown submodule in per_submodule_*
    (lambda h: h[2].update(per_submodule_inputs={'nope': ['src_a', 'src_b']}),
     r'per_submodule_inputs names \[\'nope\'\], which are not submodules'),
    # a host names the instance but no per_submodule entry links them
    (lambda h: h[2].update(per_submodule_inputs={'coll': ['src_a']}),
     r'"src_b" lists "pair" in its out list, but no per_submodule_inputs'),
    (lambda h: h[2].update(per_submodule_outputs={}),
     r'"rd" lists "pair" in its inp list, but no per_submodule_outputs'),
    # a per_submodule host that does not name the instance back
    (lambda h: h[0].update(out_instances=[]),
     r'per_submodule_inputs\["coll"\] names host "src_a", but "src_a" does not list "pair"'),
    (lambda h: h[3].update(inp_instances=[]),
     r'per_submodule_outputs\["g"\] names host "rd", but "rd" does not list "pair"'),
    # a host that does not exist
    (lambda h: h[2]['per_submodule_outputs'].update(coll=['ghost']),
     r'names host "ghost", which is not in the module array'),
    # an unknown supermodule type
    (lambda h: h[2].update(module_type='nosuch'),
     r'"pair" is a supermodule instance of type \(nosuch, supermodule\), but no supermodule'),
    (lambda h: h[2].update(module_subtype='other'),
     r'type \(flowpair, other\), but no supermodule entry'),
])
def test_expansion_errors(registry, change, message):
    host = _flowpair_host()
    change(host)
    with pytest.raises(ValueError, match=message) as info:
        _expand(host, registry)
    assert str(info.value).startswith('test: ')


@pytest.mark.unit
def test_nested_supermodules_expand_recursively(registry):
    host = [_rec('o', 'outer', subtype='supermodule')]
    expanded, _ = _expand(host, registry)
    assert _links(expanded) == {
        'o__src': ([], ['o__coll']),
        'o__coll': (['o__src'], []),
        'o__in__g': ([], ['o__in__rd']),
        'o__in__rd': (['o__in__g'], []),
    }


@pytest.mark.unit
def test_nested_supermodule_links_through_its_own_per_submodule(registry):
    config = copy.deepcopy(registry)
    config[('outer', 'supermodule')]['submodules'] = read_records([
        _rec('src', 'flow_src', out=['in']),
        _rec('in', 'inner', subtype='supermodule', per_submodule_inputs={'rd': ['src']}),
    ])
    links = _links(_expand([_rec('o', 'outer', subtype='supermodule')], config)[0])
    assert links['o__src'] == ([], ['o__in__rd'])
    assert links['o__in__rd'] == (['o__src', 'o__in__g'], [])


@pytest.mark.integration
def test_nested_supermodule_generates_the_same_model_as_the_flattened_array(
        tmp_path, super_library_dir):
    gain = _prescribed_params('o_in_g', 1.0e-5, 0.5, 3.0)
    src = _prescribed_params('o_src', 2.0e-5, 0.4, 5.0)
    flattened = _generate(tmp_path / 'flat', super_library_dir, 'jv_nested', [
        _rec('o_src', 'flow_src', out=['o_coll']),
        _rec('o_coll', 'collector', inp=['o_src']),
        _rec('o_in_g', 'gain', out=['o_in_rd']),
        _rec('o_in_rd', 'reader', inp=['o_in_g']),
    ], gain + src)
    nested = _generate(tmp_path / 'nested', super_library_dir, 'jv_nested',
                       [_rec('o', 'outer', subtype='supermodule')],
                       _prescribed_params('o/in/g', 1.0e-5, 0.5, 3.0)
                       + _prescribed_params('o/src', 2.0e-5, 0.4, 5.0))
    _assert_same_up_to_level_joins(flattened, nested)


@pytest.mark.unit
def test_nesting_cycles_are_detected(registry):
    with pytest.raises(ValueError, match=r'nest in a cycle \(loop_a/supermodule -> '
                                         r'loop_b/supermodule -> loop_a/supermodule\)'):
        _expand([_rec('x', 'loop_a', subtype='supermodule')], registry)


@pytest.mark.integration
def test_an_instance_named_heart_does_not_trigger_the_heart_special_cases(
        tmp_path, super_library_dir):
    """The CellML generator checks a heart's venous inputs, finding the heart by its
    module_type. It may not fire for a supermodule instance named 'heart', which is gone after
    expansion, and no pulmonary vessels appear."""
    params = HOST_PARAMS + _flowpair_defaults('heart')
    flattened = _generate(tmp_path / 'flat', super_library_dir, 'jv_heart',
                          _flowpair_flattened('heart', join='_'), params)
    expanded = _generate(tmp_path / 'super', super_library_dir, 'jv_heart',
                         _flowpair_host('heart'), HOST_PARAMS)
    _assert_same_up_to_level_joins(flattened, expanded)
    with open(expanded) as f:
        text = f.read()
    assert 'name="par"' not in text and 'name="pvn"' not in text


@pytest.mark.unit
def test_load_model_expands_before_the_heart_block(tmp_path, super_library_dir):
    from libcuflynx.parsers.ModelParsers import CSV0DModelParser
    resources = tmp_path / 'resources'
    resources.mkdir()
    _write_instances(_write_array(str(resources), 'm', _flowpair_host('heart'), 'json'),
                     super_library_dir)
    _write_host_parameters(str(resources / 'm_parameters.json'), HOST_PARAMS)
    parser = CSV0DModelParser({
        'vessels_csv_abs_path': str(resources / 'm_module_array.json'),
        'parameters_csv_abs_path': str(resources / 'm_parameters.json'),
        'model_type': 'cellml', 'external_modules_dir': super_library_dir})
    model = parser.load_model()
    assert list(model.vessels_df['name']) == ['src_a', 'src_b', 'heart__coll', 'heart__g', 'rd']


# --------------------------------------------------------------------------------------------
# 4. every resources/ module array, as JSON
# --------------------------------------------------------------------------------------------

RESOURCE_PREFIXES = sorted(os.path.basename(p)[:-len('_module_array.csv')]
                           for p in glob.glob(os.path.join(RESOURCES_DIR, '*_module_array.csv')))
# 1D/0D split intermediates that tests write into resources/ (gitignored), not inputs
RESOURCE_PREFIXES = [p for p in RESOURCE_PREFIXES if not p.endswith(('_0d', '_1d'))
                     or not os.path.exists(os.path.join(RESOURCES_DIR, p[:-3] + '_module_array.csv'))]


def _generate_resource(work_dir, prefix, fmt):
    resources = os.path.join(str(work_dir), 'resources')
    os.makedirs(resources, exist_ok=True)
    shutil.copy(os.path.join(RESOURCES_DIR, f'{prefix}_parameters.json'), resources)
    csv_path = os.path.join(RESOURCES_DIR, f'{prefix}_module_array.csv')
    if fmt == 'csv':
        shutil.copy(csv_path, resources)
    else:
        module_array_to_json(csv_path, os.path.join(resources, f'{prefix}_module_array.json'))
    config = {'file_prefix': prefix, 'input_param_file': f'{prefix}_parameters.json',
              'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': resources,
              'generated_models_dir': os.path.join(str(work_dir), 'generated_models'),
              'DEBUG': False}
    try:
        ok = generate_with_new_architecture(False, config)
    except (Exception, SystemExit):
        ok = False
    return ok, os.path.join(str(work_dir), 'generated_models', prefix, f'{prefix}.cellml')


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.usefixtures('skip_generated_model_checks')
@pytest.mark.parametrize('prefix', RESOURCE_PREFIXES)
def test_every_resources_module_array_generates_identically_as_json(tmp_path, prefix):
    if not os.path.exists(os.path.join(RESOURCES_DIR, f'{prefix}_parameters.json')):
        pytest.skip(f'{prefix} has no parameters file')
    ok, reference = _generate_resource(tmp_path / 'csv', prefix, 'csv')
    if not ok:
        pytest.skip(f'{prefix} does not generate from its CSV either')
    ok, converted = _generate_resource(tmp_path / 'json', prefix, 'json')
    assert ok, f'{prefix} generates from CSV but not from JSON'
    _assert_same_generated_models(reference, converted)


@pytest.mark.integration
def test_a_heart_inside_a_supermodule_is_still_the_heart(tmp_path):
    """The generators found the monolithic heart by its name, "heart", which a heart inside a
    supermodule (here "H__heart") cannot have: its ivc input was mapped to zero flow in a
    component "heart_module" that did not exist, and generation still reported success. It is
    now found by its module_type, and simulates exactly as the plain model."""
    library = tmp_path / 'lib'
    write_supermodule(library, {
        'module_type': 'cardio', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
        'submodules': [{'name': 'heart', 'module_type': 'heart', 'module_subtype': 'vp_Ca',
                        'inp_instances': [], 'out_instances': []}]}, 'cardio_modules_config.json')
    from libcuflynx.utilities.config_schemas import module_array_csv_to_records
    plain = module_array_csv_to_records(os.path.join(RESOURCES_DIR, '3compartment_module_array.csv'))
    params = [(r['variable_name'], r['units'], r['value'])
              for r in read_parameters(os.path.join(RESOURCES_DIR, '3compartment_parameters.json'))]
    reference = _generate(tmp_path / 'plain', None, '3compartment', plain, params)

    wrapped = []
    for record in plain:
        record = dict(record)
        if record['name'] == 'heart':
            record.update(name='H', module_type='cardio', module_subtype='supermodule',
                          per_submodule_inputs={'heart': record['inp_instances']},
                          per_submodule_outputs={'heart': record['out_instances']})
        else:
            record['inp_instances'] = ['H' if n == 'heart' else n for n in record['inp_instances']]
            record['out_instances'] = ['H' if n == 'heart' else n for n in record['out_instances']]
        wrapped.append(record)
    renamed = [('H/' + n if n.startswith('heart/') else n, u, v) for n, u, v in params]
    model = _generate(tmp_path / 'wrapped', str(library), '3compartment', wrapped, renamed)
    with open(model) as f:
        text = f.read()
    assert 'component_2="H__heart_module"' in text or 'component_1="H__heart_module"' in text
    assert '"heart_module"' not in text
    ref = _simulate(reference, ['aortic_root/u', 'heart/u_lv'], sim_time=1.0)
    new = _simulate(model, ['aortic_root/u', 'H__heart/u_lv'], sim_time=1.0)
    assert np.allclose(ref['aortic_root/u'], new['aortic_root/u'], rtol=1e-6)
    assert np.allclose(ref['heart/u_lv'], new['H__heart/u_lv'], rtol=1e-6)


@pytest.mark.unit
def test_convert_0d_to_1d_keeps_a_json_arrays_supermodule_links(tmp_path, registry):
    """A CSV cannot hold per_submodule_* links, so a JSON 0D array is converted to a JSON
    hybrid array, with every key of every record kept."""
    from libcuflynx.scripts.convert_0d_to_1d import convert_0d_to_1d
    from libcuflynx.utilities.config_schemas import dump_vessel_records
    records = read_records(_flowpair_host() + [_rec('A', 'flow_src', out=[])])
    (tmp_path / 'm_0d_module_array.json').write_text(dump_vessel_records(records))
    write_instance_parameters(str(tmp_path / 'm_0d_module_array.json'), registry)
    convert_0d_to_1d('m', str(tmp_path), 'm_0d_parameters.json', vess_1d_list=['A'])
    hybrid = tmp_path / 'm_hybrid_module_array.json'
    assert hybrid.exists() and not (tmp_path / 'm_hybrid_module_array.csv').exists()
    converted = {r['name']: r for r in read_module_array_records(str(hybrid))}
    assert (converted['A']['module_type'], converted['A']['module_subtype']) == ('FV1D_vessel', 'nn')
    assert converted['pair']['per_submodule_inputs'] == {'coll': ['src_a', 'src_b']}
    assert converted['pair']['per_submodule_outputs'] == {'g': ['rd']}
    # the instance's values go with the parameters
    hybrid_parameters = parameters_file.read_parameters_file(str(tmp_path / 'm_hybrid_parameters.json'))
    assert hybrid_parameters['pair'] == \
        parameters_file.read_parameters_file(str(tmp_path / 'm_0d_parameters.json'))['pair']
    expanded, _ = expand_supermodules(list(converted.values()), registry, 'test')
    assert 'pair__coll' in {r['name'] for r in expanded}


@pytest.mark.unit
def test_convert_0d_to_1d_keeps_a_records_own_pde_block(tmp_path, registry):
    """A JSON 0D array converts to a JSON hybrid array, so a record's own pde options reach
    it unchanged."""
    from libcuflynx.scripts.convert_0d_to_1d import convert_0d_to_1d
    from libcuflynx.utilities.config_schemas import dump_vessel_records
    records = read_records(_flowpair_host() + [_rec('A', 'flow_src', out=[])])
    records = [dict(r, pde={'nx': 49}) if r['name'] == 'pair' else r for r in records]
    (tmp_path / 'm_0d_module_array.json').write_text(dump_vessel_records(records))
    write_instance_parameters(str(tmp_path / 'm_0d_module_array.json'), registry)
    convert_0d_to_1d('m', str(tmp_path), 'm_0d_parameters.json', vess_1d_list=['A'])
    converted = {r['name']: r for r in
                 read_module_array_records(str(tmp_path / 'm_hybrid_module_array.json'))}
    assert converted['pair']['pde'] == {'nx': 49}


@pytest.mark.unit
def test_convert_0d_to_1d_writes_its_coupling_rows_as_vessel_slash_variable(tmp_path):
    """The rows for the 0D neighbours' coupling variables are host rows, so they are
    written <vessel>/<variable>, the only form libcuflynx reads."""
    import pandas as pd
    from libcuflynx.scripts.convert_0d_to_1d import convert_0d_to_1d
    from libcuflynx.utilities.config_schemas import dump_vessel_records
    records = read_records([_rec('up', 'arterial', out=['A'], subtype='vp'),
                            _rec('A', 'arterial', inp=['up'], out=['down'], subtype='vp'),
                            _rec('down', 'venous', inp=['A'], subtype='pv')])
    (tmp_path / 'm_0d_module_array.json').write_text(dump_vessel_records(records))
    write_parameters(tmp_path / 'm_0d_parameters.json', [])
    convert_0d_to_1d('m', str(tmp_path), 'm_0d_parameters.json', vess_1d_list=['A'])
    rows = [r['variable_name'] for r in read_parameters(tmp_path / 'm_hybrid_parameters.json')]
    assert rows == ['up/u_out', 'down/u_in']


@pytest.mark.unit
def test_the_1d_generator_reads_the_merged_parameters(tmp_path):
    """The 1D generator read the parameters file again, so a 1D vessel's parameter set by a
    supermodule's default_parameters never reached it ("Parameter l_FV1D_0 not found"). It
    now reads the model's merged parameters."""
    from types import SimpleNamespace
    from libcuflynx.generators.Python1DGenerator import CVS1DPythonGenerator
    from libcuflynx.parsers.ModelParsers import merge_default_parameters
    from libcuflynx.parsers.PrimitiveParsers import CSVFileParser
    params = tmp_path / 'm_parameters.json'
    write_parameters(params, 'variable_name,units,value,data_reference\nFV1D_0/r,metre,0.01,file\n')
    vessels = tmp_path / 'm_1d_module_array.csv'
    vessels.write_text('name,module_subtype,module_type,inp_instances,out_instances\nFV1D_0,nn,FV1D_vessel,,\n')
    from libcuflynx.utilities.parameters_file import parameters_array
    from libcuflynx.utilities.parameter_names import model_name
    merged = merge_default_parameters(
        parameters_array([dict(r, variable_name=model_name(r['variable_name']))
                          for r in read_parameters(params)]),
        [{'variable_name': 'l_FV1D_0', 'units': 'metre', 'value': '0.2', 'data_reference': 'default'}])
    model = SimpleNamespace(all_parameters_array=merged)
    generator = CVS1DPythonGenerator(model, 'm_1d', str(vessels), str(params),
                                     str(tmp_path / 'run1d' / 'input.ini'), str(tmp_path / 'gen'))
    values = dict(zip(generator.params_df['variable_name'], generator.params_df['value']))
    assert values == {'r_FV1D_0': '0.01', 'l_FV1D_0': '0.2'}


@pytest.mark.unit
def test_a_supermodule_parameter_reaches_a_nested_supermodules_submodules(tmp_path, registry):
    """A model's value of a submodule of a nested supermodule (o/in/g/mean: submodule g of the
    inner supermodule in) reaches it."""
    from libcuflynx.utilities.config_schemas import load_expanded_vessel_records
    values = instance_values_from_version(registry[('outer', 'supermodule')], registry)
    assert values == {'src': {}, 'coll': {}, 'in': {'g': {}, 'rd': {}}}
    array = _write_array(str(tmp_path), 'm', [_rec('o', 'outer', subtype='supermodule')], 'json')
    write_parameters(tmp_path / 'm_parameters.json',
                     'variable_name,units,value,data_reference\n'
                     'o/in/g/mean,m3_per_s,2e-05,outer\no/coll/mean,m3_per_s,1e-05,outer\n')
    # an instance with an entry in the model's file, here made by hand, is generated
    records, _ = load_expanded_vessel_records(array, registry)
    assert {'o__in__g', 'o__coll'} <= {r['name'] for r in records}
    from libcuflynx.utilities.parameter_names import model_name
    assert {model_name(r['variable_name']): r['value']
            for r in read_parameters(tmp_path / 'm_parameters.json')} == \
        {'mean_o__in__g': '2e-05', 'mean_o__coll': '1e-05'}


@pytest.mark.unit
def test_a_host_linked_twice_is_an_error(registry):
    """A host listing an instance twice, or a per_submodule_* list naming a host twice, gave
    out and inp lists that no longer matched (src -> [S_coll, S_g, S_coll, S_g] against
    S_coll <- [src])."""
    twice = _flowpair_host()
    twice[0]['out_instances'] = ['pair', 'pair']
    with pytest.raises(ValueError, match='"src_a" lists "pair" more than once in its out list'):
        _expand(twice, registry)
    with pytest.raises(ValueError, match=r'per_submodule_inputs\["coll"\] names \[\'src_a\'\] more than once'):
        _expand(_flowpair_host(per_inputs={'coll': ['src_a', 'src_a', 'src_b']}), registry)


@pytest.mark.unit
def test_a_bad_submodule_record_is_reported_in_its_module_array(tmp_path):
    config = tmp_path / 'x_s_modules_config.json'
    config.write_text(json.dumps([{'module_type': 'x', 'module_subtype': 's',
                                   'module_format': 'supermodule',
                                   'submodule_versions': [{'module_type': 'inertance',
                                                           'module_subtype': 'nn'}]}]))
    array = tmp_path / 'x_s_module_array.json'
    array.write_text(json.dumps([{'name': 'I_p', 'module_type': 'inertance'}]))
    with pytest.raises(ValueError) as error:
        load_supermodule_registry([str(config)])
    message = str(error.value)
    assert f'{array}, record 0 ("I_p")' in message and 'module_subtype' in message


def _component_entry(**port):
    return {'module_type': 'v', 'module_subtype': 'nn', 'component_file': 'v.cellml',
            'component_type': 'v_type',
            'entrance_ports': [dict({'port_type': 'p', 'variables': ['x']}, **port)],
            'exit_ports': [], 'variables_and_units': [['x', 'm', 'access', 'variable']]}


@pytest.mark.unit
@pytest.mark.parametrize('value', ['bogus', 1, 2.5, {'a': 1}])
def test_an_unknown_multi_port_is_an_error_in_the_code_and_the_schema(value):
    jsonschema = pytest.importorskip('jsonschema')
    from libcuflynx.schemas import MODULE_CONFIG_SCHEMA, load_schema
    entry = _component_entry(multi_port=value)
    with pytest.raises(ValueError, match='has multi_port'):
        normalise_module_config_entry(entry)
    assert not jsonschema.Draft202012Validator(load_schema(MODULE_CONFIG_SCHEMA)).is_valid([entry])


@pytest.mark.unit
@pytest.mark.parametrize('value, expected', [(None, None), (False, None),
                                             (True, 'True'), ('true', 'True'), ('True', 'True')])
def test_multi_port_true_and_false_in_any_form(value, expected):
    jsonschema = pytest.importorskip('jsonschema')
    from libcuflynx.schemas import MODULE_CONFIG_SCHEMA, load_schema
    entry = _component_entry(multi_port=value)
    port = normalise_module_config_entry(entry)['entrance_ports'][0]
    assert port.get('multi_port') == expected
    assert jsonschema.Draft202012Validator(load_schema(MODULE_CONFIG_SCHEMA)).is_valid([entry])


@pytest.mark.unit
def test_a_component_entry_needs_its_cellml_file():
    entry = _component_entry()
    del entry['component_file']
    with pytest.raises(ValueError, match=r"is missing \['component_file'\]"):
        normalise_module_config_entry(entry)


@pytest.mark.unit
def test_a_null_connection_list_is_empty_in_the_code_and_the_schema(tmp_path):
    jsonschema = pytest.importorskip('jsonschema')
    from libcuflynx.schemas import MODULE_ARRAY_SCHEMA, load_schema
    records = [{'name': 'a', 'module_type': 'x', 'module_subtype': 'nn', 'inp_instances': None, 'out_instances': None}]
    assert jsonschema.Draft202012Validator(load_schema(MODULE_ARRAY_SCHEMA)).is_valid(records)
    path = tmp_path / 'm_module_array.json'
    path.write_text(json.dumps(records))
    record = read_module_array_records(str(path))[0]
    assert record['inp_instances'] == [] and record['out_instances'] == []


def _two_flowpairs_in_a_row():
    """src -> S1 (collector) ... S1 (gain) -> S2 (collector) ... S2 (gain) -> rd."""
    return [
        _rec('src', 'flow_src', out=['S1']),
        _rec('S1', 'flowpair', subtype='supermodule', inp=['src'], out=['S2'],
             per_submodule_inputs={'coll': ['src']}, per_submodule_outputs={'g': ['S2']}),
        _rec('S2', 'flowpair', subtype='supermodule', inp=['S1'], out=['rd'],
             per_submodule_inputs={'coll': ['S1']}, per_submodule_outputs={'g': ['rd']}),
        _rec('rd', 'reader', inp=['S2']),
    ]


@pytest.mark.unit
@pytest.mark.parametrize('order', [[0, 1, 2, 3], [0, 2, 1, 3]])
def test_two_supermodule_instances_link_to_each_other_in_either_order(registry, order):
    """S2's per_submodule_inputs names the instance S1, and S1's per_submodule_outputs names
    S2. Expanding one used to leave the other naming an instance that no longer existed."""
    records = _two_flowpairs_in_a_row()
    expanded, _ = _expand([records[i] for i in order], registry)
    links = _links(expanded)
    assert links['src'][1] == ['S1__coll']
    assert links['S1__coll'][0] == ['src']
    assert links['S1__g'][1] == ['S2__coll']
    assert links['S2__coll'][0] == ['S1__g']
    assert links['S2__g'][1] == ['rd']
    assert links['rd'][0] == ['S2__g']


@pytest.mark.unit
def test_two_sibling_supermodule_instances_inside_a_supermodule_link(registry):
    """The same, one level down: two flowpairs as submodules of another supermodule."""
    entry, records, _ = split_supermodule({
        'module_type': 'chain', 'module_subtype': 'supermodule', 'module_format': 'supermodule',
        'submodules': [
            _rec('src', 'flow_src', out=['p']),
            _rec('p', 'flowpair', subtype='supermodule', inp=['src'], out=['q'],
                 per_submodule_inputs={'coll': ['src']}, per_submodule_outputs={'g': ['q']}),
            _rec('q', 'flowpair', subtype='supermodule', inp=['p'], out=['rd'],
                 per_submodule_inputs={'coll': ['p']}, per_submodule_outputs={'g': ['rd']}),
            _rec('rd', 'reader', inp=['q']),
        ]})
    chain = dict(normalise_module_config_entry(entry), submodules=read_records(records))
    expanded, _ = _expand([_rec('c', 'chain', subtype='supermodule')],
                          {**registry, ('chain', 'supermodule'): chain})
    links = _links(expanded)
    assert links['c__p__g'][1] == ['c__q__coll']
    assert links['c__q__coll'][0] == ['c__p__g']
    assert links['c__q__g'][1] == ['c__rd']


@pytest.mark.unit
@pytest.mark.parametrize('record, message', [
    ({"name": "a b", "module_type": "heart", "module_subtype": "vp"}, '"name" \'a b\' contains whitespace'),
    ({"name": "a", "module_type": "he art", "module_subtype": "vp"}, '"module_type" \'he art\' contains whitespace'),
    ({"name": "a", "module_type": "heart", "module_subtype": "v p"},
     '"module_subtype" \'v p\' contains whitespace'),
])
def test_a_name_with_whitespace_is_an_error(record, message):
    """The generator's frame keeps a cell's first word only, so "a b" used to become "a" there
    while expansion and the connection lists kept "a b"."""
    from libcuflynx.utilities.config_schemas import normalise_vessel_record
    with pytest.raises(ValueError, match=message):
        normalise_vessel_record(record)


@pytest.mark.unit
def test_a_space_separated_string_is_still_a_list_of_names():
    from libcuflynx.utilities.config_schemas import normalise_vessel_record
    record = normalise_vessel_record({"name": "a", "module_type": "heart", "module_subtype": "vp",
                                      "inp_instances": "b  c"})
    assert record['inp_instances'] == ['b', 'c']


@pytest.mark.unit
def test_the_schema_rejects_a_name_with_whitespace():
    jsonschema = pytest.importorskip('jsonschema')
    from libcuflynx.schemas import MODULE_ARRAY_SCHEMA, load_schema
    validator = jsonschema.Draft202012Validator(load_schema(MODULE_ARRAY_SCHEMA))
    assert not validator.is_valid([{"name": "a b", "module_type": "heart", "module_subtype": "vp"}])
    assert validator.is_valid([{"name": "a", "module_type": "heart", "module_subtype": "vp",
                                "inp_instances": "b c"}])


@pytest.mark.integration
def test_extra_keys_in_a_json_array_do_not_change_the_model(tmp_path):
    """Extra keys become extra columns of the generator's frame, and the model generated from
    a JSON array with an extra key is the one generated from the CSV."""
    prefix = '3compartment'
    ok, reference = _generate_resource(tmp_path / 'csv', prefix, 'csv')
    assert ok
    resources = tmp_path / 'json' / 'resources'
    resources.mkdir(parents=True)
    shutil.copy(os.path.join(RESOURCES_DIR, f'{prefix}_parameters.json'), resources)
    json_path = module_array_to_json(os.path.join(RESOURCES_DIR, f'{prefix}_module_array.csv'),
                                     str(resources / f'{prefix}_module_array.json'))
    with open(json_path) as f:
        records = json.load(f)
    for i, record in enumerate(records):
        record['label'] = f'vessel {i}'
    with open(json_path, 'w') as f:
        json.dump(records, f)
    config = {'file_prefix': prefix, 'input_param_file': f'{prefix}_parameters.json',
              'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': str(resources),
              'generated_models_dir': str(tmp_path / 'json' / 'generated_models'), 'DEBUG': False}
    assert generate_with_new_architecture(False, config)
    _assert_same_generated_models(
        reference, str(tmp_path / 'json' / 'generated_models' / prefix / f'{prefix}.cellml'))


@pytest.mark.unit
def test_resources_module_arrays_and_module_configs_validate_against_the_json_schemas(
        tmp_path, super_library_dir):
    jsonschema = pytest.importorskip('jsonschema')
    from libcuflynx.schemas import MODULE_CONFIG_SCHEMA, MODULE_ARRAY_SCHEMA, load_schema
    vessel_schema = load_schema(MODULE_ARRAY_SCHEMA)
    module_schema = load_schema(MODULE_CONFIG_SCHEMA)
    for schema in (vessel_schema, module_schema):
        jsonschema.Draft202012Validator.check_schema(schema)
    vessel_validator = jsonschema.Draft202012Validator(vessel_schema)
    module_validator = jsonschema.Draft202012Validator(module_schema)

    for prefix in RESOURCE_PREFIXES:
        csv_path = os.path.join(RESOURCES_DIR, f'{prefix}_module_array.csv')
        json_path = module_array_to_json(csv_path, str(tmp_path / f'{prefix}.json'))
        with open(json_path) as f:
            vessel_validator.validate(json.load(f))
    vessel_validator.validate(_flowpair_host())
    vessel_validator.validate(_flowpair_host(per_inputs=[{'coll': ['src_a', 'src_b']}]))

    config_files = (glob.glob(os.path.join(module_library.modules_dir_or_skip(), '**',
                                           '*_modules_config.json'), recursive=True) +
                    glob.glob(os.path.join(super_library_dir, '*_modules_config.json')))
    assert len(config_files) > 20
    for path in config_files:
        with open(path, encoding='utf-8-sig') as f:
            module_validator.validate(json.load(f))
    # a supermodule version's instances are a module array
    supermodule_arrays = glob.glob(os.path.join(super_library_dir, '*_module_array.json'))
    assert len(supermodule_arrays) == len(SUPERMODULES)
    for path in supermodule_arrays:
        with open(path) as f:
            vessel_validator.validate(json.load(f))
    phlynx_component = {'module_type': 'a', 'module_subtype': 'nn', 'component_file': 'f.cellml',
                        'component_type': 'a_type', 'entrance_ports': [], 'exit_ports': [],
                        'variables_and_units': []}
    module_validator.validate([phlynx_component])

    # what the loaders reject, the schemas reject too
    assert not vessel_validator.is_valid([{'name': 'a', 'module_type': 'x', 'BC_type': 'nn'}])
    assert not vessel_validator.is_valid([{'name': 'a', 'module_type': 'x', 'module_subtype': 'nn',
                                           'inp_vessels': []}])
    assert not vessel_validator.is_valid([{'name': 'a', 'vessel_type': 'x', 'BC_type': 'nn',
                                           'out_instances': []}])
    assert not vessel_validator.is_valid([{'name': 'a', 'module_type': 'x'}])
    assert not module_validator.is_valid([dict(FLOWPAIR_ENTRY, component_file='x.cellml')])
    assert not module_validator.is_valid([dict(phlynx_component, BC_type='nn')])
    module_validator.validate([FLOWPAIR_ENTRY])
    assert not module_validator.is_valid([dict(FLOWPAIR_ENTRY, submodules=FLOWPAIR_RECORDS)])
    assert not module_validator.is_valid([dict(FLOWPAIR_ENTRY, submodule_versions=[])])
    assert not module_validator.is_valid([{k: v for k, v in FLOWPAIR_ENTRY.items()
                                           if k != 'submodule_versions'}])
    assert not module_validator.is_valid([dict(FLOWPAIR_ENTRY, submodule_versions=[
        {'module_type': 'gain', 'module_subtype': 'nn', 'name': 'g'}])])


@pytest.mark.unit
def test_an_api_block_needs_name_role_and_transport_in_the_code_and_the_schema():
    jsonschema = pytest.importorskip('jsonschema')
    from libcuflynx.generators.cpp.api import APIConfigError, validate_api_block
    from libcuflynx.schemas import MODULE_CONFIG_SCHEMA, load_schema
    validator = jsonschema.Draft202012Validator(load_schema(MODULE_CONFIG_SCHEMA))
    entries = module_library.library_config_entries('coupling')
    entry = next(e for e in entries if isinstance(e.get('api'), dict))
    validate_api_block(entry['api'])
    assert validator.is_valid([entry])
    for key in ('name', 'role', 'transport'):
        broken = dict(entry, api={k: v for k, v in entry['api'].items() if k != key})
        with pytest.raises(APIConfigError, match=key):
            validate_api_block(broken['api'])
        assert not validator.is_valid([broken]), key
    broken = dict(entry, api=dict(entry['api'], role='server'))
    with pytest.raises(APIConfigError, match='role'):
        validate_api_block(broken['api'])
    assert not validator.is_valid([broken])
