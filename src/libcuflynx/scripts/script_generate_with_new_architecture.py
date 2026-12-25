'''
Created on 29/10/2021

@author: Gonzalo D. Maso Talou, Finbar J. Argus
'''

import sys
import os
import re
import traceback
import yaml
import numpy as np
from libcuflynx.errors import CAInputError
from libcuflynx.utilities.paths import default_user_inputs_dir

user_inputs_dir = default_user_inputs_dir()

from libcuflynx.parsers.ModelParsers import CSV0DModelParser
from libcuflynx.generators.CVSCellMLGenerator import CVS0DCellMLGenerator
from libcuflynx.generators.PythonGenerator import PythonGenerator
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
from libcuflynx.utilities.utility_funcs import change_parameter_values_and_save
from libcuflynx.scripts import _cli

try:
    import libcellml as lc
    LIBCELLML_AVAILABLE = True
except ImportError:
    LIBCELLML_AVAILABLE = False


def _is_cellml2_model_with_libcellml(model_path):
    """Return True when strict libCellML parsing/validation succeeds."""
    if not LIBCELLML_AVAILABLE:
        return False

    try:
        with open(model_path, "r", encoding="utf-8") as rf:
            model_text = rf.read()

        parser = lc.Parser(True)
        model = parser.parseModel(model_text)
        if model is None or parser.issueCount() > 0:
            return False

        validator = lc.Validator()
        validator.validateModel(model)
        return validator.issueCount() == 0
    except Exception:
        return False


def _refuse_delays_outside_cpp(model, model_type):
    """Only the C++ generator implements a module's ``delay_info``; any other model type would
    generate the delayed variable equal to the undelayed one."""
    if model_type == 'cpp' or 'delay_info' not in model.vessels_df.columns:
        return
    delayed = [row.name for row in model.vessels_df.itertuples()
               if isinstance(row.delay_info, dict)]
    if delayed:
        names = ', '.join('"%s"' % name for name in delayed)
        raise CAInputError(
            f'delay_info (delayed variables) is only generated for model_type: cpp; the modules '
            f'{names} use it, and '
            f'model_type {model_type} would run them without the delay. Use model_type: cpp, '
            f'or remove the delay from those modules.')


def _refuse_pde_outside_cpp(model, model_type):
    """Only the C++ generator builds PDE modules (module_format "pde"); the others would leave
    them out of the model."""
    if model_type == 'cpp' or 'module_format' not in model.vessels_df.columns:
        return
    rows = [row.name for row in model.vessels_df.itertuples() if row.module_format == 'pde']
    if rows:
        names = ', '.join('"%s"' % name for name in rows)
        raise CAInputError(f'PDE modules (module_format "pde") are only generated for model_type: '
                           f'cpp; the modules {names} are PDE modules.')


def generate_with_new_architecture(do_generation_with_fit_parameters=False,
                                   inp_data_dict=None):
    """Generate a model from its module array and parameters file.

    Reads the module array (CSV or JSON) and the parameters file (JSON) the config names
    and emits a flat model in the configured ``model_type`` (CellML, Python, C++
    or CasADi) into the generated-models directory.

    Args:
        do_generation_with_fit_parameters: If True, regenerate using previously
            fitted parameters instead of the values in the parameters file.
        inp_data_dict: Configuration dict (see
            [`get_default_inp_data_dict`][utilities.utility_funcs.get_default_inp_data_dict]).
            If None, the values are loaded from ``user_inputs.yaml``.

    Returns:
        bool: True if generation succeeded, False otherwise.
    """
    yaml_parser = YamlFileParser()
    inp_data_dict = yaml_parser.parse_user_inputs_file(inp_data_dict, obs_path_needed=False,
                                                       do_generation_with_fit_parameters=do_generation_with_fit_parameters)

    if inp_data_dict['model_type'] == 'external_python':
        # No code generation either, and for a stronger reason: the model *is* a solver the user
        # already has (see solver_wrappers.external_simulation_helper). Verify the file exists so
        # a wrong path fails here rather than at the first simulation.
        external_path = inp_data_dict['model_path']
        if not os.path.exists(external_path):
            print(f'external_python model file not found: {external_path}')
            print('Create it (a .py file defining a solver class and SIM_HELPER = ThatClass; '
                  'see funcs_user/example_model_external/ or funcs_user/example_model_scipy/) '
                  'or set external_model_path in user_inputs.yaml.')
            return False
        return True

    DEBUG = inp_data_dict['DEBUG']
    file_prefix = inp_data_dict['file_prefix']
    resources_dir = inp_data_dict['resources_dir']
    # resources_dir = inp_data_dict['resources_dir']
    generated_models_dir = inp_data_dict['generated_models_dir']
    generated_models_subdir = inp_data_dict['generated_models_subdir']
    vessels_csv_abs_path = inp_data_dict['vessels_csv_abs_path']
    parameters_csv_abs_path = inp_data_dict['parameters_csv_abs_path']
    file_prefix_0d = inp_data_dict.get('file_prefix_0d')
    file_prefix_1d = inp_data_dict.get('file_prefix_1d')

    solver_info = inp_data_dict['solver_info']

    if do_generation_with_fit_parameters:
        param_id_output_dir_abs_path = inp_data_dict['param_id_output_dir_abs_path']
        # check if uncalibrated model is cellml2.0
        if inp_data_dict['model_type'] == 'cellml':
            uncalibrated_model_path = inp_data_dict['uncalibrated_model_path']
            if _is_cellml2_model_with_libcellml(uncalibrated_model_path):
                best_param_vals_path = os.path.join(param_id_output_dir_abs_path, 'best_param_vals.npy')
                param_names_path = os.path.join(param_id_output_dir_abs_path, 'param_names.csv')
                best_param_vals = np.load(best_param_vals_path)
                param_names = np.loadtxt(param_names_path, dtype=str)

                calibrated_cellml_path = os.path.join(
                    generated_models_subdir, f'{file_prefix}.cellml'
                )
                change_parameter_values_and_save(
                    uncalibrated_model_path,
                    param_names,
                    best_param_vals,
                    calibrated_cellml_path
                )
                inp_data_dict['model_path'] = calibrated_cellml_path
                return True
        
        parser = CSV0DModelParser(inp_data_dict, parameter_id_dir=param_id_output_dir_abs_path)
    else:
        parser = CSV0DModelParser(inp_data_dict)

    model = parser.load_model()
    _refuse_delays_outside_cpp(model, inp_data_dict['model_type'])
    _refuse_pde_outside_cpp(model, inp_data_dict['model_type'])

    if DEBUG:
        print("Check point 0")
        print("\n")

    if inp_data_dict['model_type'] == 'cellml':
        code_generator = CVS0DCellMLGenerator(model, inp_data_dict)
        success = code_generator.generate_files()
    elif inp_data_dict['model_type'] in ['python', 'casadi_python', 'aadc_python']:
        # First generate the CellML model, then emit a Python module in the same directory.
        cellml_generator = CVS0DCellMLGenerator(model, inp_data_dict)
        success = cellml_generator.generate_files()
        if success:
            cellml_path = os.path.join(generated_models_subdir, f'{file_prefix}.cellml')
            py_gen = PythonGenerator(
                cellml_path,
                output_dir=generated_models_subdir,
                module_name=file_prefix,
                human_readable=inp_data_dict.get('human_readable', True),
                casadi_compat=(inp_data_dict['model_type'] == 'casadi_python'),
                aadc_compat=(inp_data_dict['model_type'] == 'aadc_python'),
            )
            py_gen.generate()
            success = True
    elif inp_data_dict['model_type'] == 'cpp':
        from libcuflynx.generators.cpp.generator import CVS0DCppGenerator
        from libcuflynx.generators.Python1DGenerator import CVS1DPythonGenerator
        solver_info = inp_data_dict['solver_info']
        solver_cpp = solver_info.get('solver', 'CVODE')
        print(f"Using Cpp solver: {solver_cpp}")
        dtSample = inp_data_dict['dt']
        if 'dt_solver' not in solver_info:
            raise ValueError(
                f'model_type cpp with solver {solver_cpp} needs solver_info.dt_solver, the step '
                f'of the generated C++ solver (for CVODE, the interval at which it returns). Add '
                f'it under solver_info in user_inputs.yaml, e.g. dt_solver: {dtSample}.')
        dtSolver = solver_info['dt_solver']
        nMaxSteps = solver_info['MaximumNumberOfSteps']
        # The generated C++ used to hardcode its tolerances, so these were the one part of
        # solver_info a cpp user could not set (issue #398). The defaults are the literals that
        # used to be emitted, so a config that sets neither generates exactly what it did before.
        reltol = solver_info.get('rtol', 1e-7)
        abstol = solver_info.get('atol', 1e-9)
        stepped = [key for key in ('MaximumStep', 'pre_time_MaximumStep') if solver_info.get(key) is not None]
        if stepped:
            print(f"model_type cpp: {' and '.join(stepped)} apply when libcuflynx runs the model; the generated "
                  f"program run on its own takes steps of dt_solver ({dtSolver}).")

        if inp_data_dict['couple_to_1d']:
            # object from class CVS0DCppGenerator
            if 'create_main_0d' in inp_data_dict:
                create_main_0d = inp_data_dict['create_main_0d']
            else:
                create_main_0d = False
            if 'model_1d_config_path' in inp_data_dict:
                model_1d_config_path = inp_data_dict['model_1d_config_path']
            else:
                if 'cpp_1d_model_config_path' in inp_data_dict:
                    model_1d_config_path = inp_data_dict['cpp_1d_model_config_path']
                else:
                    raise CAInputError("No model_1d_config_path or cpp_1d_model_config_path found in inp_data_dict")
            if 'cpp_generated_models_dir' in inp_data_dict:
                cpp_generated_models_dir = inp_data_dict['cpp_generated_models_dir']
            else:
                cpp_generated_models_dir = None

            if 'generate_1d' in inp_data_dict:
                generate_1d = inp_data_dict['generate_1d']
            else:
                generate_1d = False
            if not generate_1d:
                print("WARNING: 1D model input files and solver will not be generated. Check they already exist and they run properly.")
                print("     Otherwise, modify your choice in the user input yaml file.")
               
            if DEBUG:
                print("Check point 1A")

            code_generator = CVS0DCppGenerator(model, generated_models_subdir, file_prefix, #XXX
                                            resources_dir=resources_dir, solver=solver_cpp, 
                                            dtSample=dtSample, dtSolver=dtSolver, nMaxSteps=nMaxSteps,
                                            reltol=reltol, abstol=abstol,
                                            couple_to_1d=inp_data_dict['couple_to_1d'],
                                            cpp_generated_models_dir=cpp_generated_models_dir,
                                            model_1d_config_path=model_1d_config_path,
                                            create_main_0d=create_main_0d,
                                            conn_1d_0d_info=parser.conn_1d_0d_info,
                                            DEBUG=DEBUG)
            
            if DEBUG:
                print("Check point 2A")
            
            code1d_generator = None
            if generate_1d:
                # the 1D part split_0d_1d_module_array wrote, under the name parse_user_inputs_file
                # chose for it (whatever the input module array's name and format)
                vessels1d_csv_abs_path = inp_data_dict['vessels_csv_abs_path'] = inp_data_dict['vessels_1d_csv_abs_path']
                if 'solver_1d_type' in inp_data_dict:
                    if inp_data_dict['solver_1d_type'].startswith('py'):
                        code1d_generator = CVS1DPythonGenerator(model, file_prefix_1d, vessels1d_csv_abs_path, parameters_csv_abs_path,
                                                        model_1d_config_path, generated_models_subdir, 
                                                        cpp_generated_models_dir=cpp_generated_models_dir,
                                                        solver=solver_cpp, dtSample=dtSample, dtSolver=dtSolver, 
                                                        conn_1d_0d_info=parser.conn_1d_0d_info)
                    elif inp_data_dict['solver_1d_type'].startswith('cpp'):
                        #XXX This would use the class CVS1DCppGenerator() that Finbar was working on.
                        raise CAInputError('Class for generating Cpp files for 1D model not yet implemented. Please change your 1D solver type.')
                else:
                    raise CAInputError('solver_1d_type not found in user input yaml file. Please specify your 1D solver type.')

            if DEBUG:
                print("Check point 3A")
    
        else:
            # object from class CVS0DCppGenerator
            if DEBUG:
                print("Check point 1B")
            code_generator = CVS0DCppGenerator(model, generated_models_subdir, file_prefix,
                                            resources_dir=resources_dir, solver=solver_cpp,
                                            dtSample=dtSample, dtSolver=dtSolver, nMaxSteps=nMaxSteps,
                                            reltol=reltol, abstol=abstol)
            if DEBUG:
                print("Check point 2B")


        code_generator.generate_cellml(inp_data_dict)
        if DEBUG:
            print("Check point 3")
        code_generator.annotate_cellml()
        if DEBUG:
            print("Check point 4")
        success0d = code_generator.generate_cpp()
        if DEBUG:
            print(f"Check point with success (0d) {success0d}")
        
        success1d = True
        if inp_data_dict['couple_to_1d']:
            if generate_1d:
                success1d = code1d_generator.generate_files()
        if DEBUG:
            print(f"Check point with success (1d) {success1d}")

        if success0d and success1d:
            success = True
        else:
            success = False

    else: 
        print('model_type must be either cellml or cpp, not ' + inp_data_dict['model_type'])
        success = False
    
    return success


def main(argv=None):
    """Entry point for the ``cuflynx-generate`` command."""
    parser = _cli.build_parser(
        'Generate a model from its module array and parameters file, in the configured '
        'model_type (CellML, Python, C++ or CasADi).')
    parser.add_argument(
        'with_fit_parameters', nargs='?', default=False, type=_cli.boolean,
        metavar='True|False',
        help='regenerate using the parameter values a previous calibration fitted, instead of '
             'the values in the parameters file (default: False)')
    args = parser.parse_args(argv)

    # A failed generation (validation included) exits 1, so a launcher such as
    # run_param_id.sh stops before calibrating a model that was not written.
    success = generate_with_new_architecture(
        args.with_fit_parameters, _cli.load_user_inputs(args))
    if not success:
        print('Model generation failed: see the messages above.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
