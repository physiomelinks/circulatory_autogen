"""
Tests for model autogeneration functionality.

These tests verify that models can be generated correctly from parameter files.
"""
import os
import re
import pytest
import yaml

from _module_library import library_inputs

import libcuflynx.parsers.PrimitiveParsers as primitive_parsers
from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture


# generic_junction_test2_* have nodes whose compliant end shares its side with another end, which
# the node rule refuses (#616); generic_junction_test_* is the rule-following version of the same
# network.
_MIXED_NODE_XFAIL = "mixed node, see #616; generic_junction_test is the rule-following version"


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("file_prefix,input_param_file,model_type,solver", [
    ('ports_test', 'ports_test_parameters.json', 'cellml', 'CVODE_myokit'),
    ('test_init_states', 'test_init_states_parameters.json', 'cellml', 'CVODE_myokit'),
    ('3compartment', '3compartment_parameters.json', 'cellml', 'CVODE_myokit'),
    ('3compartment_extra_ops', '3compartment_extra_ops_parameters.json', 'cellml', 'CVODE_myokit'),
    ('simple_physiological', 'simple_physiological_parameters.json', 'cellml', 'CVODE_myokit'),
    ('parasympathetic_model', 'parasympathetic_model_parameters.json', 'cellml', 'CVODE_myokit'),
    ('test_fft', 'test_fft_parameters.json', 'cellml', 'CVODE_myokit'),
    ('neonatal', 'neonatal_parameters.json', 'cellml', 'CVODE_myokit'),
    ('generic_junction_test_closed_loop', 'generic_junction_test_closed_loop_parameters.json', 'cellml', 'CVODE_myokit'),
    pytest.param('generic_junction_test2_closed_loop', 'generic_junction_test_closed_loop_parameters.json', 'cellml', 'CVODE_myokit',
                 marks=pytest.mark.xfail(strict=True, reason=_MIXED_NODE_XFAIL)),
    ('generic_junction_test_open_loop', 'generic_junction_test_open_loop_parameters.json', 'cellml', 'CVODE_myokit'),
    pytest.param('generic_junction_test2_open_loop', 'generic_junction_test_open_loop_parameters.json', 'cellml', 'CVODE_myokit',
                 marks=pytest.mark.xfail(strict=True, reason=_MIXED_NODE_XFAIL)),
    ('SN_simple', 'SN_simple_parameters.json', 'cellml', 'CVODE_myokit'),
    ('physiological', 'physiological_parameters.json', 'cellml', 'CVODE_myokit'),
    ('control_phys', 'control_phys_parameters.json', 'cellml', 'CVODE_myokit'),
    ('control_parasymp', 'control_parasymp_parameters.json', 'cellml', 'CVODE_myokit'),
    ('control_phys_asd', 'control_phys_asd_parameters.json', 'cellml', 'CVODE_myokit'),
])
def test_generate_cellml_model_succeeds(file_prefix, input_param_file, model_type, solver, base_user_inputs, resources_dir, temp_generated_models_dir):
    """
    Test that CellML model generation succeeds for various model configurations.
    
    Args:
        file_prefix: Model file prefix
        input_param_file: Parameter file name
        model_type: Type of model to generate
        solver: Solver to use
        base_user_inputs: Base user inputs configuration fixture
        resources_dir: Resources directory fixture
    """
    # Setup configuration
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': file_prefix,
        'input_param_file': input_param_file,
        'model_type': model_type,
        'solver': solver,
        'generated_models_dir': temp_generated_models_dir,
        **library_inputs(file_prefix),
    })

    # Verify parameter file exists
    param_file_path = os.path.join(resources_dir, input_param_file)
    assert os.path.exists(param_file_path), f"Parameter file not found: {param_file_path}"
    
    # Generate model
    success = generate_with_new_architecture(False, config)
    
    # Assert generation succeeded
    assert success, f"Model generation failed for {file_prefix} with {input_param_file}"


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "file_prefix,input_param_file,model_type,solver",
    [
        ('3compartment', '3compartment_parameters.json', 'python', 'solve_ivp'),
        ('SN_simple', 'SN_simple_parameters.json', 'python', 'solve_ivp'),
        ('pid_control', 'pid_control_parameters.json', 'python', 'solve_ivp'),
        ('Lotka_Volterra', 'Lotka_Volterra_parameters.json', 'casadi_python', 'casadi_integrator'),
        ('3compartment', '3compartment_parameters.json', 'casadi_python', 'casadi_integrator'),
        ('3compartment_nonstiff', '3compartment_nonstiff_parameters.json', 'casadi_python', 'casadi_integrator'),
    ],
)
def test_generate_python_model_succeeds(file_prefix, input_param_file, model_type, solver, base_user_inputs, resources_dir, temp_generated_models_dir):
    """
    Test that Python model generation succeeds for selected configurations.
    """
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': file_prefix,
        'input_param_file': input_param_file,
        'model_type': model_type,
        'solver': solver,
        'generated_models_dir': temp_generated_models_dir,
    })
    if model_type == 'casadi_python':
        config['solver_info'] = {
            'method': 'cvodes',
            'max_step_size': 0.001,
            'max_num_steps': 5000,
        }
    elif model_type == 'python':
        config['solver_info'] = {
            'method': 'RK45',
            'max_step': 0.001,
            'rtol': 1e-8,
            'atol': 1e-8,
        }

    param_file_path = os.path.join(resources_dir, input_param_file)
    assert os.path.exists(param_file_path), f"Parameter file not found: {param_file_path}"

    success = generate_with_new_architecture(False, config)
    assert success, f"Python model generation failed for {file_prefix} with {input_param_file}"

    if file_prefix == '3compartment_nonstiff':
        model_path = os.path.join(
            temp_generated_models_dir, file_prefix, f'{file_prefix}.py'
        )
        with open(model_path) as f:
            source = re.sub(r'\s+', '', f.read())
        assert 'heart_trv_module_r_lin' in source, "heart_nonstiff linear valve resistance should be in generated model"
        assert 'heart_trv_module_r_lin*state.heart_trv_module_v' in source
        assert 'heart_trv_module_b*state.heart_trv_module_v*fabs(state.heart_trv_module_v)' not in source


@pytest.mark.integration
@pytest.mark.slow
def test_generate_python_model_is_human_readable_by_default(base_user_inputs, resources_dir, temp_generated_models_dir):
    """
    Test that default Python generation adds the debug-friendly readability layer.
    """
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': '3compartment',
        'input_param_file': '3compartment_parameters.json',
        'model_type': 'python',
        'solver': 'solve_ivp',
        'generated_models_dir': temp_generated_models_dir,
        'solver_info': {
            'method': 'RK45',
            'max_step': 0.001,
            'rtol': 1e-8,
            'atol': 1e-8,
        },
    })

    param_file_path = os.path.join(resources_dir, '3compartment_parameters.json')
    assert os.path.exists(param_file_path), f"Parameter file not found: {param_file_path}"

    success = generate_with_new_architecture(False, config)
    assert success, "Python model generation failed for 3compartment"

    model_path = os.path.join(temp_generated_models_dir, '3compartment', '3compartment.py')
    utilities_path = os.path.join(temp_generated_models_dir, '3compartment', '3compartment_utilities.py')
    assert os.path.exists(model_path), f"Generated Python model not found: {model_path}"
    assert os.path.exists(utilities_path), f"Generated Python utilities not found: {utilities_path}"

    with open(model_path, 'r', encoding='utf-8') as fh:
        generated_code = fh.read()
    with open(utilities_path, 'r', encoding='utf-8') as fh:
        utilities_code = fh.read()

    assert "state = StateView(states)" in generated_code
    assert "var = VarView(variables)" in generated_code
    assert "rate = RateView(rates)" in generated_code
    assert "def initialise_variables(states, rates, variables):" in generated_code
    assert "var.pvn_module_q_c = state.pvn_module_q_c_change" in generated_code
    assert "var.heart_module_u_lv" in generated_code
    assert "class VarView(_ArrayView):" in utilities_code
    assert "def initialise_variables(states, rates, variables):" not in utilities_code
    assert "def describe_variables(variables):" in utilities_code


def _assert_original_python_code_generated(generated_models_dir, file_prefix):
    model_path = os.path.join(generated_models_dir, file_prefix, f'{file_prefix}.py')
    utilities_path = os.path.join(generated_models_dir, file_prefix, f'{file_prefix}_utilities.py')

    assert os.path.exists(model_path), f"Generated Python model not found: {model_path}"
    assert not os.path.exists(utilities_path), (
        "Original Python generation should not emit a utilities helper module."
    )

    with open(model_path, 'r', encoding='utf-8') as fh:
        generated_code = fh.read()

    assert "_UTILITIES_PATH = Path(__file__).with_name(" not in generated_code
    assert "StateView" not in generated_code
    assert "VarView" not in generated_code
    assert "RateView" not in generated_code
    assert "states[" in generated_code
    assert "rates[" in generated_code
    assert "variables[" in generated_code


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("config_source", ["inp_data_dict", "user_inputs_yaml"])
def test_generate_python_model_uses_original_code_when_human_readable_disabled(
    config_source,
    base_user_inputs,
    resources_dir,
    temp_generated_models_dir,
    temp_output_dir,
    monkeypatch,
):
    """
    Test that disabling human_readable preserves the original indexed Python code
    for both direct config dictionaries and user_inputs.yaml loading.
    """
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': '3compartment',
        'input_param_file': '3compartment_parameters.json',
        'model_type': 'python',
        'solver': 'solve_ivp',
        'generated_models_dir': temp_generated_models_dir,
        'human_readable': False,
        'solver_info': {
            'method': 'RK45',
            'max_step': 0.001,
            'rtol': 1e-8,
            'atol': 1e-8,
        },
    })

    param_file_path = os.path.join(resources_dir, '3compartment_parameters.json')
    assert os.path.exists(param_file_path), f"Parameter file not found: {param_file_path}"

    if config_source == "inp_data_dict":
        success = generate_with_new_architecture(False, config)
    else:
        temp_user_inputs_dir = os.path.join(temp_output_dir, "user_inputs")
        os.makedirs(temp_user_inputs_dir, exist_ok=True)
        user_inputs_path = os.path.join(temp_user_inputs_dir, "user_inputs.yaml")
        with open(user_inputs_path, 'w', encoding='utf-8') as fh:
            yaml.safe_dump(config, fh)

        monkeypatch.setattr(primitive_parsers, "user_inputs_dir", temp_user_inputs_dir)
        success = generate_with_new_architecture(False, None)

    assert success, f"Python model generation failed for config source {config_source}"
    _assert_original_python_code_generated(temp_generated_models_dir, '3compartment')


@pytest.mark.integration
@pytest.mark.slow
def test_generate_cpp_model_succeeds(base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir):
    """
    Test that CPP model generation succeeds for aortic_bif_1d model.
    
    Args:
        base_user_inputs: Base user inputs configuration fixture
        resources_dir: Resources directory fixture
        temp_output_dir: Temporary output directory fixture
    """
    # Setup configuration for CPP model
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': 'aortic_bif_1d',
        'input_param_file': 'aortic_bif_1d_parameters.json',
        'model_type': 'cpp',
        'solver': 'RK4',
        'solver_info': {'dt_solver': 0.0001},
        'couple_to_1d': True,
        'generated_models_dir': temp_generated_models_dir,
        'cpp_generated_models_dir': temp_output_dir,
        'cpp_1d_model_config_path': None,
    })
    
    # Verify parameter file exists
    param_file_path = os.path.join(resources_dir, 'aortic_bif_1d_parameters.json')
    assert os.path.exists(param_file_path), f"Parameter file not found: {param_file_path}"
    
    # Generate model
    success = generate_with_new_architecture(False, config)
    
    # Assert generation succeeded
    assert success, "CPP model generation failed for aortic_bif_1d"


@pytest.mark.integration
@pytest.mark.slow
def test_generate_model_with_invalid_parameters_fails(base_user_inputs, resources_dir, temp_generated_models_dir):
    """
    Test that model generation fails gracefully with invalid parameters.
    
    When given invalid file paths, the function should raise a FileNotFoundError
    rather than silently failing or crashing.
    
    Args:
        base_user_inputs: Base user inputs configuration fixture
        resources_dir: Resources directory fixture
    """
    # Setup configuration with invalid file prefix
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': 'nonexistent_model',
        'input_param_file': 'nonexistent_parameters.json',
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'generated_models_dir': temp_generated_models_dir,
    })
    
    # Attempt to generate model - should raise FileNotFoundError
    # The function doesn't catch exceptions, so missing files will raise an error
    with pytest.raises(FileNotFoundError, match="No such file or directory"):
        generate_with_new_architecture(False, config)


def test_casadi_if_else_transform_replaces_ternaries():
    """Unit test: Python ternary expressions become ca.if_else in casadi_compat mode."""
    from libcuflynx.generators.PythonGenerator import PythonGenerator

    source = (
        "def compute_rates(voi, states, rates, variables):\n"
        "    rate.x = 1.0 if a > b else 2.0\n"
        "    rate.y = 3.0 if c > d else 4.0 if e > f else 5.0\n"
    )
    transformed = PythonGenerator._apply_casadi_if_else_transform(source)
    assert "if " not in transformed.split("def compute_rates")[1]
    assert "ca.if_else" in transformed
    assert transformed.count("ca.if_else") == 3


@pytest.mark.parametrize("denominator", [-2.0, 4.0, 0.0])
def test_casadi_division_guard_keeps_the_denominator(denominator):
    """casadi_compat guards every denominator away from zero, and leaves any other denominator
    as it is -- its sign included. The guard once used max(|d|, 1e-300), which turned every
    negative denominator positive (the CO2 chemoreflex of control_phys_asd divided by one)."""
    ca = pytest.importorskip("casadi")
    from libcuflynx.generators.PythonGenerator import PythonGenerator

    source = (
        "def compute_rates(voi, states, rates, variables):\n"
        "    return numerator / denominator\n"
    )
    transformed = PythonGenerator._apply_casadi_if_else_transform(source)
    namespace = {"ca": ca, "fabs": ca.fabs, "numerator": 3.0, "denominator": denominator}
    exec(transformed, namespace)
    value = float(namespace["compute_rates"](None, None, None, None))
    assert value == (3.0 / denominator if denominator else 3.0 / 1e-300)


def test_casadi_division_guard_keeps_the_sign():
    """A negative denominator divides with its sign; a zero one in an unselected branch stays finite."""
    import casadi as ca
    import numpy as np
    from libcuflynx.generators.PythonGenerator import PythonGenerator

    source = (
        "def f(a, b):\n"
        "    return a / b, ca.if_else(b == 0, 1.0, a / b)\n"
    )
    namespace = {"ca": ca, "fabs": ca.fabs}
    exec(PythonGenerator._apply_casadi_if_else_transform(source), namespace)
    a, b = ca.SX.sym("a"), ca.SX.sym("b")
    f = ca.Function("f", [a, b], list(namespace["f"](a, b)))
    q, selected = (float(v) for v in f(3.0, -2.0))
    assert q == -1.5 and selected == -1.5
    _, guarded = f(3.0, 0.0)
    assert float(guarded) == 1.0
    grad = ca.Function("g", [a, b], [ca.jacobian(namespace["f"](a, b)[1], a)])
    assert np.isfinite(float(grad(3.0, 0.0)))


def test_casadi_compat_utilities_use_if_else_helpers():
    """Unit test: casadi_compat utilities emit ca.if_else comparison helpers."""
    from libcuflynx.generators.PythonGenerator import PythonGenerator

    lines = PythonGenerator._comparison_helper_lines(casadi_compat=True)
    code = "\n".join(lines)
    assert "import casadi" not in code
    assert "ca.if_else" in code
    assert "bool(x)" not in code

