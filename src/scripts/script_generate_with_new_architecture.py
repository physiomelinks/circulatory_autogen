'''
Created on 29/10/2021

@author: Gonzalo D. Maso Talou, Finbar J. Argus
'''

import sys
import os
import re
import traceback
import yaml
root_dir = os.path.join(os.path.dirname(__file__), '../..')
sys.path.append(os.path.join(root_dir, 'src'))

user_inputs_dir= os.path.join(root_dir, 'user_run_files')

from parsers.ModelParsers import CSV0DModelParser
from generators.CVSCellMLGenerator import CVS0DCellMLGenerator
from generators.CVSCppGenerator import CVS0DCppGenerator, CVS1DPythonGenerator, get_cardiac_period, get_petsc_solver
from generators.PythonGenerator import PythonGenerator
from parsers.PrimitiveParsers import YamlFileParser


def generate_with_new_architecture(do_generation_with_fit_parameters=False,
                                   inp_data_dict=None):

    yaml_parser = YamlFileParser()
    inp_data_dict = yaml_parser.parse_user_inputs_file(inp_data_dict, obs_path_needed=False, 
                                                       do_generation_with_fit_parameters=do_generation_with_fit_parameters)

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
    # Get solver from solver_info (check both 'solver' and 'method' for backward compatibility)
    solver = solver_info.get('solver') or solver_info.get('method')

    if do_generation_with_fit_parameters:
        param_id_output_dir_abs_path = inp_data_dict['param_id_output_dir_abs_path']
        parser = CSV0DModelParser(inp_data_dict, parameter_id_dir=param_id_output_dir_abs_path)
    else:
        parser = CSV0DModelParser(inp_data_dict)

    model = parser.load_model()

    if DEBUG:
        print("Check point 0")
        print("\n")

    if inp_data_dict['model_type'] == 'cellml_only':
        code_generator = CVS0DCellMLGenerator(model, inp_data_dict)
        success = code_generator.generate_files()
    elif inp_data_dict['model_type'] == 'python':
        # First generate the CellML model, then emit a Python module in the same directory.
        cellml_generator = CVS0DCellMLGenerator(model, inp_data_dict)
        success = cellml_generator.generate_files()
        if success:
            cellml_path = os.path.join(generated_models_subdir, f'{file_prefix}.cellml')
            py_gen = PythonGenerator(cellml_path, output_dir=generated_models_subdir, module_name=file_prefix)
            py_gen.generate()
            success = True
    elif inp_data_dict['model_type'] == 'cpp':
        solver_info = inp_data_dict['solver_info']
        solver_cpp = solver_info.get('solver', 'CVODE')
        print(f"Using Cpp solver: {solver_cpp}")
        dtSample = inp_data_dict['dt']
        dtSolver = solver_info['dt_solver']
        nMaxSteps = solver_info['MaximumNumberOfSteps']
        # PETSc time integration scheme (with the PETSc solver): petsc_solver in solver_info, by default BDF2 (see
        # get_petsc_solver())
        petsc_solver = get_petsc_solver(solver_info.get('petsc_solver'))
        # time window: the cpp model runs from 0 to pre_time + sim_time and saves its results from pre_time
        # (checked by get_time_window() in the generators)
        pre_time = inp_data_dict['pre_time']
        sim_time = inp_data_dict['sim_time']

        if inp_data_dict['couple_to_1d']:
            # object from class CVS0DCppGenerator
            # main0d.cpp, the main program of the 0d solver of a coupled model: written by default (without it, the
            # 0d solver cannot be built); create_main_0d: False in the user inputs skips it, e.g. for a main written by
            # hand. A fully 0d model always has its main program in <file_prefix>.cc, and does not use this input.
            if 'create_main_0d' in inp_data_dict:
                create_main_0d = inp_data_dict['create_main_0d']
            else:
                create_main_0d = True
            if 'model_1d_config_path' in inp_data_dict:
                model_1d_config_path = inp_data_dict['model_1d_config_path']
            else:
                if 'cpp_1d_model_config_path' in inp_data_dict:
                    model_1d_config_path = inp_data_dict['cpp_1d_model_config_path']
                else:
                    print("No model_1d_config_path or cpp_1d_model_config_path found in inp_data_dict")
                    sys.exit(1)
            if 'cpp_generated_models_dir' in inp_data_dict:
                cpp_generated_models_dir = inp_data_dict['cpp_generated_models_dir']
            else:
                cpp_generated_models_dir = None

            # Python 1d solver (run1DBFmodel.py, in its own repository), run by the coupled simulation: its path is
            # written into the coupler configuration file (solver1d_path)
            solver_1d_path = None
            if str(inp_data_dict.get('solver_1d_type', 'py')).startswith('py'):
                solver_1d_path = inp_data_dict.get('solver_1d_path')
                if not solver_1d_path:
                    sys.exit("ERROR :: solver_1d_path not found in the user input yaml file: give the path of run1DBFmodel.py "
                             "of the Python 1D solver (absolute, or relative to the user input yaml file), needed to couple "
                             "a 0D model to it")
                if not os.path.isfile(solver_1d_path):
                    sys.exit(f"ERROR :: solver_1d_path {solver_1d_path} of the user input yaml file not found: give the path "
                             "of run1DBFmodel.py of the Python 1D solver (absolute, or relative to the user input yaml file)")

            if 'generate_1d' in inp_data_dict:
                generate_1d = inp_data_dict['generate_1d']
            else:
                generate_1d = False
            if not generate_1d:
                print("WARNING: 1D model input files and solver will not be generated. Check they already exist and they run properly.")
                print("     Otherwise, modify your choice to 'generate_1d: True' in the user input yaml file.")
               
            # cardiac period (parameter T), read once here for the 0d generator (coupler configuration) and the
            # 1d generator (input.ini)
            T0 = get_cardiac_period(parameters_csv_abs_path)

            if DEBUG:
                print("Check point 1A")

            code_generator = CVS0DCppGenerator(model, generated_models_subdir, file_prefix, #XXX
                                            resources_dir=resources_dir, solver=solver_cpp, 
                                            dtSample=dtSample, dtSolver=dtSolver, nMaxSteps=nMaxSteps,
                                            pre_time=pre_time, sim_time=sim_time, T0=T0, petsc_solver=petsc_solver,
                                            couple_to_1d=inp_data_dict['couple_to_1d'],
                                            cpp_generated_models_dir=cpp_generated_models_dir,
                                            model_1d_config_path=model_1d_config_path,
                                            solver_1d_path=solver_1d_path,
                                            create_main_0d=create_main_0d,
                                            conn_1d_0d_info=parser.conn_1d_0d_info,
                                            results_dir=inp_data_dict.get('cpp_results_dir'),
                                            init_state_path=inp_data_dict.get('init_state_path'),
                                            DEBUG=DEBUG)
            
            if DEBUG:
                print("Check point 2A")
            
            code1d_generator = None
            if generate_1d:
                # 1d vessel array split from the vessel array by the parser (in the folder of the generated model)
                vessels1d_csv_abs_path = inp_data_dict['vessels_csv_abs_path'] = inp_data_dict['vessels_1d_csv_abs_path']
                if 'solver_1d_type' in inp_data_dict:
                    if inp_data_dict['solver_1d_type'].startswith('py'):
                        code1d_generator = CVS1DPythonGenerator(model, file_prefix_1d, vessels1d_csv_abs_path, parameters_csv_abs_path,
                                                        model_1d_config_path, generated_models_subdir, 
                                                        cpp_generated_models_dir=cpp_generated_models_dir,
                                                        solver=solver_cpp, dtSample=dtSample, dtSolver=dtSolver, 
                                                        pre_time=pre_time, sim_time=sim_time, T0=T0, petsc_solver=petsc_solver,
                                                        conn_1d_0d_info=parser.conn_1d_0d_info,
                                                        inflow_func_1d=inp_data_dict.get('inflow_func_1d'),
                                                        bc_modules_1d=parser.bc_modules_1d,
                                                        material_modules_1d=parser.material_modules_1d)
                    elif inp_data_dict['solver_1d_type'].startswith('cpp'):
                        #XXX This would use the class CVS1DCppGenerator() that Finbar was working on.
                        sys.exit('ERROR :: Class for generating Cpp files for 1D model not yet implemented. Please change your 1D solver type.')
                else:
                    sys.exit('ERROR :: solver_1d_type not found in user input yaml file. Please specify your 1D solver type.')

            if DEBUG:
                print("Check point 3A")
    
        else:
            # object from class CVS0DCppGenerator
            if DEBUG:
                print("Check point 1B")
            code_generator = CVS0DCppGenerator(model, generated_models_subdir, file_prefix,
                                            resources_dir=resources_dir, solver=solver_cpp,
                                            dtSample=dtSample, dtSolver=dtSolver, nMaxSteps=nMaxSteps,
                                            pre_time=pre_time, sim_time=sim_time, petsc_solver=petsc_solver,
                                            results_dir=inp_data_dict.get('cpp_results_dir'))
            if DEBUG:
                print("Check point 2B")


        if not code_generator.generate_cellml(inp_data_dict):
            # the Cpp code is generated from this CellML model: generate_cpp() analyses it again with libCellML,
            # and stops if it is not a valid ODE model
            print("generate_cpp :: WARNING: the check of the CellML model failed (see the messages above). "
                  "The Cpp generation continues: check the generated model.")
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
        print('model_type must be either cellml_only or cpp, not ' + inp_data_dict['model_type'])
        success = False
    
    return success


if __name__ == '__main__':
    # Exit code: 0 if the model is generated, 1 otherwise, so that the calling scripts can check it.
    # The errors found by the generation stop it with sys.exit(1) (after printing their message); SystemExit is not an
    # Exception, so it is not caught below and keeps its exit code.
    if len(sys.argv) < 2:
        print("Usage: script_generate_with_new_architecture.py <do_generation_with_fit_parameters>")
        print("e.g. script_generate_with_new_architecture.py True")
        sys.exit(1)
    do_generation_with_fit_parameters = sys.argv[1] in ['true', 'True']
    try:
        # if len(sys.argv) > 2 and sys.argv[2] not in ["None", "none"]:
        #     inp_data_dict = sys.argv[2]
        #     print(inp_data_dict)
        #     generate_with_new_architecture(do_generation_with_fit_parameters, inp_data_dict=inp_data_dict)
        # else:
        #     generate_with_new_architecture(do_generation_with_fit_parameters)
        success = generate_with_new_architecture(do_generation_with_fit_parameters)
    except Exception:
        print(traceback.format_exc())
        print("generate :: ERROR: model generation failed with the error above")
        sys.exit(1)
    if not success:
        print("generate :: ERROR: model generation failed, see the messages above")
        sys.exit(1)
