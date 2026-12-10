"""A boundary_condition variable's value (C-0152 section 5): a connection supplies it, or else
the parameters file, or else its module's default parameterisation, but only when the module's
config lists it in ``boundary_condition_defaults`` (Q-0351, Q-0356). One with neither a
connection nor such a value is asked for, in ``<prefix>_parameters_unfinished.json``, and the
model is not generated.

Built on the workflow test library: lin_c's ``x`` is a boundary condition on its lin_port
entrance port, which lin_a's exit port supplies; lin_c's default parameterisation sets q and k,
not x. The chain supermodule holds a lin_c instance, C.
"""
import json
import os

import pytest

from libcuflynx.external_testing.workflow_library import build_workflow_library
from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture
from libcuflynx.utilities import parameters_file
from libcuflynx.utilities.module_library import ModuleSources
from libcuflynx.utilities.supermodules import instance_values_from_version

PREFIX = 'bc'


def _record(name, module_type, inp=(), out=()):
    return {'name': name, 'module_type': module_type, 'module_subtype': 'v1',
            'inp_instances': list(inp), 'out_instances': list(out)}


def _generate(tmp_path, records, parameters=None, default_x=None, flagged=True):
    """Generate ``records`` on the workflow library, lin_c's default parameterisation setting x
    to ``default_x`` unless it is None, and its config listing x in boundary_condition_defaults
    when ``flagged``; returns (succeeded, resources dir, model dir)."""
    modules = build_workflow_library(str(tmp_path / 'library'))['modules']
    if default_x is not None:
        _set_default_x(modules, default_x, flagged)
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


def _set_default_x(modules, value, flagged=True):
    """Add x to lin_c's default parameterisation, and to chain's for its C, and list it in lin_c's
    boundary_condition_defaults when ``flagged``."""
    leaf = {'value': value, 'units': 'dimensionless', 'data_reference': 'test default'}
    for module_type, nest in (('lin_c', lambda d: d), ('chain', lambda d: d['C'])):
        path = os.path.join(modules, module_type, 'versions', 'v1', 'parameterisations',
                            'default', 'default_parameters.json')
        _edit_json(path, lambda d: nest(d).update(x=leaf))
    if flagged:
        _edit_json(os.path.join(modules, 'lin_c', 'versions', 'v1', 'lin_c_v1_modules_config.json'),
                   lambda entries: entries[0].update(boundary_condition_defaults=['x']))


def _edit_json(path, change):
    with open(path) as f:
        document = json.load(f)
    change(document)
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


@pytest.mark.integration
def test_a_default_the_config_does_not_list_is_not_used(tmp_path, capsys):
    ok, resources, _ = _generate(tmp_path, [_record('c', 'lin_c')], default_x=4.0, flagged=False)
    assert not ok
    unfinished = parameters_file.read_parameters_file(
        str(resources / f'{PREFIX}_parameters_unfinished.json'))
    assert unfinished['c']['x']['value'] == 'EMPTY_MUST_BE_FILLED'
    assert 'boundary_condition_defaults' in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize('flagged', [True, False])
def test_a_supermodule_template_copies_only_the_defaults_the_config_lists(tmp_path, flagged):
    """A new chain instance's C/x comes from chain's default parameterisation only when lin_c
    lists x; a parameterisation the record names supplies it either way."""
    modules = build_workflow_library(str(tmp_path / 'library'))['modules']
    _set_default_x(modules, 4.0, flagged)
    sources = ModuleSources({'module_library_dirs': [modules], 'use_builtin_modules': False})
    registry, components = sources.supermodule_registry(), sources.component_registry()
    chain = registry[('chain', 'v1')]
    values = instance_values_from_version(chain, registry, components=components)
    assert ('x' in values['C']) == flagged
    assert float(values['C']['q']['value']) == 1.0
    named = instance_values_from_version(chain, registry, 'default', components=components)
    assert float(named['C']['x']['value']) == 4.0
