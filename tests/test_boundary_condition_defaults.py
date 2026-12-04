"""A boundary_condition variable's value (C-0152 section 5): a connection supplies it, or else
the parameters file, or else its module's default parameterisation. A default is optional: one
with neither a connection nor a value anywhere is asked for, in
``<prefix>_parameters_unfinished.json``, and the model is not generated.

Built on the workflow test library: lin_c's ``x`` is a boundary condition on its lin_port
entrance port, which lin_a's exit port supplies; lin_c's default parameterisation sets q and k,
not x.
"""
import json
import os

import pytest

from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from libcuflynx.utilities import parameters_file

PREFIX = 'bc'


def _record(name, module_type, inp=(), out=()):
    return {'name': name, 'module_type': module_type, 'module_subtype': 'v1',
            'inp_instances': list(inp), 'out_instances': list(out)}


def _generate(tmp_path, records, parameters=None, default_x=None):
    """Generate ``records`` on the workflow library, lin_c's default parameterisation setting x
    to ``default_x`` unless it is None; returns (succeeded, resources dir, model dir)."""
    modules = build_workflow_library(str(tmp_path / 'library'))['modules']
    if default_x is not None:
        _set_default_x(modules, default_x)
    resources = tmp_path / 'resources'
    resources.mkdir()
    (resources / f'{PREFIX}_module_array.json').write_text(json.dumps(records))
    (resources / f'{PREFIX}_parameters.json').write_text(
        json.dumps(dict({'schema_version': 1}, **(parameters or {}))))
    config = {'file_prefix': PREFIX, 'input_param_file': f'{PREFIX}_parameters.json',
              'model_type': 'cellml', 'solver': 'CVODE_myokit', 'resources_dir': str(resources),
              'generated_models_dir': str(tmp_path / 'generated'), 'DEBUG': False,
              'module_library_dirs': [modules], 'use_builtin_modules': False}
    return (generate_with_new_architecture(False, config), resources,
            tmp_path / 'generated' / PREFIX)


def _set_default_x(modules, value):
    """Add x to lin_c's default parameterisation."""
    path = os.path.join(modules, 'lin_c', 'versions', 'v1', 'parameterisations', 'default',
                        'default_parameters.json')
    with open(path) as f:
        document = json.load(f)
    document['x'] = {'value': value, 'units': 'dimensionless', 'data_reference': 'test default'}
    with open(path, 'w') as f:
        json.dump(document, f)


def _generated_values(model_dir):
    return {r['variable_name']: r for r in
            parameters_file.model_parameter_rows(str(model_dir / f'{PREFIX}_parameters.json'))}


@pytest.mark.integration
def test_a_connected_boundary_condition_needs_no_value(tmp_path):
    ok, _, model_dir = _generate(tmp_path, [_record('a', 'lin_a', out=['c']),
                                            _record('c', 'lin_c', inp=['a'])])
    assert ok
    values = _generated_values(model_dir)
    assert 'x_c' not in values and {'q_c', 'k_c', 'p_a'} <= set(values)


@pytest.mark.integration
def test_an_unconnected_boundary_condition_with_neither_value_nor_default_is_asked_for(
        tmp_path, capsys):
    ok, resources, model_dir = _generate(tmp_path, [_record('c', 'lin_c')])
    assert not ok
    assert not (model_dir / f'{PREFIX}_parameters.json').exists()
    unfinished = parameters_file.read_parameters_file(
        str(resources / f'{PREFIX}_parameters_unfinished.json'))
    assert unfinished['c']['x']['value'] == 'EMPTY_MUST_BE_FILLED'
    assert unfinished['c']['q']['value'] == '1.0'
    assert 'c/x: a boundary condition of "c" that no connected module' in capsys.readouterr().out


@pytest.mark.integration
def test_an_unconnected_boundary_condition_takes_its_default(tmp_path):
    ok, _, model_dir = _generate(tmp_path, [_record('c', 'lin_c')], default_x=4.0)
    assert ok
    x = _generated_values(model_dir)['x_c']
    assert float(x['value']) == 4.0
    assert x['data_reference'].startswith('from ')


@pytest.mark.integration
def test_a_value_in_the_parameters_file_wins_over_the_default(tmp_path):
    ok, _, model_dir = _generate(
        tmp_path, [_record('c', 'lin_c')],
        {'c': {'x': {'value': 7.0, 'units': 'dimensionless', 'data_reference': 'host'}}},
        default_x=4.0)
    assert ok
    assert float(_generated_values(model_dir)['x_c']['value']) == 7.0
