"""A generated model's CellML name is its file_prefix, made a valid CellML identifier."""
import os
import re
import shutil

import libcellml
import pytest

from libcuflynx.generators.naming import make_identifier
from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture


@pytest.mark.unit
@pytest.mark.parametrize('file_prefix,name', [
    ('3compartment', 'N_3compartment'),
    ('br-1977', 'br_1977'),
    ('SN_simple_flat', 'SN_simple_flat'),
])
def test_a_file_prefix_becomes_a_cellml_identifier(file_prefix, name):
    assert make_identifier(file_prefix) == name


@pytest.mark.integration
@pytest.mark.parametrize('file_prefix,name', [
    ('3compartment', 'N_3compartment'),
    ('br-1977', 'br_1977'),
])
def test_the_generated_model_is_named_after_its_file_prefix(
        file_prefix, name, base_user_inputs, resources_dir, temp_output_dir,
        temp_generated_models_dir):
    """The 3compartment model generated under file_prefix gets that name, which libCellML's
    validator accepts in the flattened model."""
    model_resources = os.path.join(temp_output_dir, 'resources')
    os.makedirs(model_resources, exist_ok=True)
    shutil.copy(os.path.join(resources_dir, '3compartment_module_array.csv'),
                os.path.join(model_resources, f'{file_prefix}_module_array.csv'))
    shutil.copy(os.path.join(resources_dir, '3compartment_parameters.json'), model_resources)
    config = dict(base_user_inputs, file_prefix=file_prefix, model_type='cellml',
                  input_param_file='3compartment_parameters.json', resources_dir=model_resources,
                  generated_models_dir=temp_generated_models_dir)

    assert generate_with_new_architecture(False, config)

    path = os.path.join(temp_generated_models_dir, file_prefix, f'{file_prefix}.cellml')
    with open(path) as f:
        text = f.read()
    assert re.search(r'<model name="([^"]*)"', text).group(1) == name

    parser = libcellml.Parser(False)
    model = parser.parseModel(text)
    importer = libcellml.Importer(False)
    importer.resolveImports(model, os.path.dirname(path))
    flat = importer.flattenModel(model)
    assert flat.name() == name
    validator = libcellml.Validator()
    validator.validateModel(flat)
    assert [validator.issue(i).description() for i in range(validator.issueCount())] == []
