# Model Generation and Simulation

## Prerequisites

- OpenCOR Python environment set up (see [Getting Started](getting-started.md)).
- A `user_inputs.yaml` file configured with `file_prefix`, `resources_dir`, and `generated_models_dir`.
- `*_vessel_array.csv` and `*_parameters.csv` files in your resources directory.

## Software Outline

The Circulatory_Autogen project (`[project_dir]`) contains five folders as presented below:       

- **resources**: Contains example config csv files that define models (`[file_prefix]_vessel_array.csv`), parameters (`[file_prefix]_parameters.csv`), parameters to calibrate (`[file_prefix]_params_for_id.csv`), and ground truth data to calibrate towards (`[file_prefix]_obs_data.json`) for generating and calibrating models.
- **src**: Containts the source code for autogeneration, parameter id, and other utilities.
- **user_run_files**: Includes bash run files for the user and the `user_inputs.yaml` file, which is the main config file for the run settings.
- **funcs_user**: Contains user defined functions for calculating ouput features from model outputs, for fitting to ground truths. The corresponding src file, which contains other available functions to use in the parameter id is `[project_dir]/src/param_id/operation_funcs.py`. This directory also contains functions for user defined cost functions.
- **module_config_user**: Contains user defined units, CellML modules, and configuration files for those modules. This allows the user to create their own modules and specify how they can be coupled with other modules. The corresponding source directory, which contains all built-in modules and configs, is `[project_dir]/src/generators/resources/`.  

!!! Note 
    For recommended use, the user should create a separate `[CA_user_dir]` for the specific model they are creating. In this dir there should be the following:

    - **[file_prefix]_user_inputs.yaml**
    - **resources**: Contains the config csv files that defines model connection network ([file_prefix]_vessel_array.csv) and parameters ([file_prefix]_parameters.csv) that will be generated and config files to prescribe the parameters to calibrate ([file_prefix]_params_for_id.csv) and the ground truth to calibrate towards ([file_prefix]_obs_data.json).

!!! Note 
    Set `external_modules_dir` to a directory where you store additional `*_modules.cellml` and `*_modules_config.json` files if you want modules external to the repo. This path can be relative to your `user_inputs.yaml` location.

The following folders will be generated in `[CA_user_dir]` (or `[project_dir]` if `user_inputs_path_override` isn't defined) after running model autogeneration and parameter identification.

- **generated_models**: Includes the generated code for the models that have been automatically generated. It also contains the generated models with parameters that have been fit with the parameter identification code. These models can be run in OpenCOR or through OpenCOR's version of Python.
- **param_id_output**: Includes all outputs from parameter identification runs, including predicted parameter values, minimum costs, standard deviations of parameters (if doing MCMC), and plots of the fitting results and parameter distributions.

## Model Generation

This section shows how to generate your desired model. There are several examples to show the generality of the circulatory_autogen software.

The following are the steps for model autogeneration.

1. Create the **vessel_array** and **parameters** files in CSV format for the intended model. Standard names of vessel and parameters files are **[model name]_vessel_array.csv** and **[model name]_parameters.csv**, respectively. 

    Those files should be added to your `resources` directory which is set with `resources_dir` in your `[CA_user_dir]/[file_prefix]_user_inputs.yaml` (or `[project_dir]/user_run_files/user_inputs.yaml` if `user_inputs_path_override` isn't defined). 

!!! Note
    The standard location for the resources dir is `[CA_user_dir]/resources`.

!!! info
    If the name of your model is *3compartment*, the user files needed for generation are:

    - `3compartment_vessel_array.csv`
    - `3compartment_parameters.csv`

!!! Note
    You can refer to the section [Designing a new model](design-model.md) for more details on creating vessel_array and parameters files.

2. Go to the `[CA_user_dir]` and open the `[file_prefix]_user_inputs.yaml` to edit. You can use your editor of choice. `file_prefix` should be the name of your model, and `input_param_file` should be `[file_prefix]_parameters.csv` as shown below. If you keep the default `user_run_files/user_inputs.yaml`, set `user_inputs_path_override` to point to your `[CA_user_dir]/[file_prefix]_user_inputs.yaml`. Set `model_type` to `cellml_only` (default), `python`, or `cpp` depending on the output you want.

    ![user_inputs.yaml file](images/user-inputs.png)


3. To run autogeneration, navigate to the `user_run_files` directory and run:
        
        ./run_autogeneration.sh
        
    As shown below, this will create CellML files for the generated model and test that the simulation runs. Consequently, If there are no errors, it shows the *"Model generation has been successful."* message at the end.

    !!! Note 
    Alternatively, use an IDE, set the Python interpreter to `opencor_pythonshell_path` (see [Getting Started](getting-started.md)), and run `script_generate_with_new_architecture.py` from `[project_dir]/src/scripts`.

    ![Run autogeneration output](images/run-autogeneration.png)

4. Generated files are located in `[generated_models_dir]/[file_prefix]`. (`generated_models_dir` defaults to `[project_dir]/generated_models` unless you set it in `user_inputs.yaml`.) 

    For `model_type: cellml_only`, four CellML files and a CSV file are generated. The CSV file includes model parameters, and the four CellML files contain the modules, parameters, units/constants, and main model.

    For `model_type: python`, a Python module is also generated alongside the CellML files. 
    
    For `model_type: cpp`, C++ source files are generated and may be written to `cpp_generated_models_dir` depending on your settings. When a C++ model is run, its results are saved in `[cpp_results_dir]/[file_prefix]/`, where `cpp_results_dir` is an optional user input, by default `simulation_outputs_cpp` next to `generated_models_dir`. A C++ model coupled to the Python 1D solver (`couple_to_1d: True`, `solver_1d_type: py`) also needs `solver_1d_path`: the path of `run1DBFmodel.py` of the 1D solver, which is in its own repository (absolute, or relative to the user inputs file). It is written into the coupler configuration file (`solver1d_path` in `coupler_config.json`). The coupled model can start from the last output row of a fully 0D run, the folder `initStatePath` of `coupler_config.json`: set it with the optional user input `init_state_path` (absolute, or relative to the user inputs file; `None` to start from the initial values of the parameter file). Without it, the generator assumes that the equivalent fully 0D model has the file prefix of the coupled model with `hybrid` replaced by `0d` (e.g., `cvs_model_hybrid` and `cvs_model_0d`), and writes its results folder, found by renaming the folders named after the file prefix in the results folder of the coupled model (e.g., `files_0d/cvs_model_0d/simulation_outputs_cpp/cvs_model_0d/`). It prints a warning to check that folder, and further warnings if its files are missing or its last output time is not a multiple of the cardiac period `T`. Run the fully 0D model first. If a time-dependent `inlet_flow` module (e.g., `BC_type` `nn_fourier_8` or `nn_aorticbif`) feeds the inlet of a 1D vessel, also set `inflow_func_1d`: the name of a built-in inflow function of the 1D solver (e.g., `inflow_aorticbif`, see `BUILTIN_INFLOW_FUNCS` in `vessel.py` of the 1D solver), which the 1D solver uses with the cardiac period `T` of the model. The parameters of the `inlet_flow` module are not used. A constant `inlet_flow` module (`BC_type` `nn_constant`) does not need `inflow_func_1d`: the 1D solver uses a constant inflow. The constant values of `inlet_flow` (constant), `inlet_pressure`, `outlet_pressure` and `outlet_flow` modules at 1D vessels (parameters `v_[module name]` and `P_[module name]`) are written into the 1D input file (`Qin`, `Pin`, `Pout`, `Qout`). The 1D solver takes one value of each (this is a limitation of the 1D solver to be addressed): if the modules of one kind have different values, the first one is used, with a warning.

    ![Generated files](images/generated-files.png)

    !!! info
        For a typical autogeneration, the parameters.csv file will be the same as the parameters.csv file in `[project_dir]/resources` directory. However, when the parameter identification is run, it will contain the identified parameter values.

!!! Note
    There is a test for the autogeneration running. To run the test, navigate to `user_run_files` and run the below command.

        ./run_test_autogeneration.sh
    
## Model Simulation

Once you have generated the models, open OpenCOR and open the generated `[file_prefix].cellml`, which is the main CellML file. This file automatically incorporates the `[file_prefix]_modules.cellml`, `[file_prefix]_parameters.cellml` and `[file_prefix]_units.cellml` files.

When it is opened, click on the **Simulation** tab (highlighted with a yellow box in the below image). If there is no error, OpenCOR shows you a new page where models can be simulated. (If there is an error specific to the cellml code then it will be shown here.)

![Model Simulation](images/model-simulation.png)

Several individual parts on this page are:

- Simulation settings
- ODE solver settings
- Parameters and variables
- Run control
- Run diagnostics
- Graphs and results

You should set the simulation's starting, ending, and data output step size. Also, if you have a stiff problem you may need to set the maximum_time_step to a small value.

ODE solver settings contains many settings related to the solver such as maximum step size, iteration method, absolute and relative tolerance, name of solver, etc. (shown in the blue box in the above image.)

The parameters and variables section shows all constant and variable parameters that are used in the model (see [Designing a model](design-model.md) for more information on setting up parameters). You can plot variables by right-clicking each parameter you want for the y-axis and then choosing the x-axis variable (e.g., time). 

The run control is on the top left section, as shown in the purple color box in the image. Click on the triangle button to run. For further control, see the [OpenCOR Tutorial](https://tutorial-on-cellml-opencor-and-pmr.readthedocs.io/en/latest/_downloads/d271cfcef7e288704c61320e64d77e2d/OpenCOR-Tutorial-v17.pdf).

## Plotting the Results of C++ Models

The script `src/utilities/plot_simulation_results.py` plots the results of models run with the C++ solvers (`model_type: cpp`): a fully 0D model, a hybrid (coupled 1D-0D) model, or the comparison of the two. It makes one figure per module (0D module or 1D vessel), with one subplot per quantity (flow, pressure, volume), and saves the figures in a multi-page PDF and as PNG files.

1. Run the models first. The script reads their results files:
    - 0D model, or 0D part of a hybrid model: `sol0D_states.txt` and `sol0D_variables.txt` in `[cpp_results_dir]/[file_prefix]/`;
    - 1D part of a hybrid model: `sol1D_vess[ID]_[vessel name].txt` in the results folder of the 1D solver (by default `res/` in the folder of the 1D input file `model_1d_config_path`).

2. Set the inputs in the settings block at the top of the script. Each of them can also be given on the command line (`-h` lists the options).
    - `MODE`: `compare` (two models), `0d` or `hybrid` (one model).
    - `USER_INPUTS_0D` and `USER_INPUTS_HYBRID`: the user inputs files of the models. The script takes from them the paths of the vessel array, the parameters file, the generated CellML model and the results.
    - `PLOT`: what to plot; empty to plot everything. An item is a module (e.g., `heart`), a variable of a module (e.g., `heart/v_aov`, or `A_aorta_ascending_1/Pmid` for a 1D vessel) or a quantity of a module (e.g., `A_aorta_*/pressure`). Wildcards (`*`, `?`) are allowed.
    - `TIME_AXIS`: `last_cycles` (default: the last `N_CYCLES` cardiac cycles of each run, both plotted from 0 s), `from_start` (the time since the first output time of each run) or `absolute` (the output times). The cardiac period is the parameter `T` of the parameters file, unless `PERIOD` is set.
    - `POSITIONS_1D` and `PLOT_1D_AREA` (the 1D results plotted), `PRESSURE_UNIT` (`mmHg` by default), the line styles, and `OUTPUT_DIR` (by default `plots/` in the results folder of the plotted model, of the hybrid model in a comparison).
    - `REFERENCE_1D`: a fully 1D reference run of the same network (see `make_fully_1d_reference.py` in [Other Useful Scripts](other-features.md)), plotted with the models when its results are available. With `auto` (default), the script looks for the run folder of the hybrid model with its file prefix renamed, `hybrid` replaced by `1d` (e.g., `files_1d/aortic_bif_1d/run000/` for `aortic_bif_hybrid`). `None` turns it off, and a path selects a run (its `input.ini` or its folder).

3. Run the script with the OpenCOR Python shell (`opencor_pythonshell_path`, see [Getting Started](getting-started.md)), e.g., from `[project_dir]`:

        [opencor_pythonshell_path] src/utilities/plot_simulation_results.py --inputs-0d [CA_user_dir]/[file_prefix_0d]_user_inputs.yaml --inputs-hybrid [CA_user_dir]/[file_prefix_hybrid]_user_inputs.yaml

    With `--list`, the script prints the modules and the variables that it would plot, and plots nothing.

The variables plotted are:

- for a 0D module: the flows and the pressures at its inlet and at its outlet (its vessel ports), its internal flows and pressures, and its volume. A variable that a module receives from a connected module (e.g., the inlet pressure of a `pv` vessel, computed by the upstream vessel) is found through the connections of the generated CellML model, and the legend gives the variable it is read from. For a module with several outlets (e.g., a split junction), the sum of the outlet flows is also plotted. For a terminal, the pressure `u` in its compliance is labelled midpoint, also when it is the pressure of its entrance port (`vp` terminals);
- for the heart (`SPECIAL_VESSEL_TYPES`): all its saved variables, in the subplots of `SUBPLOT_LAYOUTS` (pressures, chamber volumes, valve flows, activation functions, valve opening states), then the other ones grouped by units;
- for a 1D vessel: the flow and the pressure at the inlet, at the midpoint and at the outlet (first, middle and last cells), and the volume of the vessel.

In a comparison, the modules of the two models are matched by name. A module that is 0D in both models is compared variable by variable (0D-0D). A module that becomes a 1D vessel in the hybrid model is compared by position (0D-1D): the inlet flow and pressure of the 0D module with those of the first 1D cell, the outlet ones with those of the last 1D cell, the internal ones with those of the midpoint, and the volumes. The colour marks the position (or the variable). The first model is drawn with wide, transparent solid lines, and the hybrid model with dashed lines on top.

With a 1D reference, its 1D vessels are matched by name, and each of its RCR terminals with the 0D module at the outlet of the same vessel in the models: the pressure in the compliance of the RCR terminal with the pressure `u` in the compliance of the 0D terminal (both labelled midpoint), and its outflow with the outlet flow. The reference is drawn with thin solid lines, and a single model plotted with it with dashed lines. The script also writes `[name]_differences.csv` to the output folder: for each model and each pair of curves with the same quantity and label, the largest and the root mean square difference from the reference at the plotted times, also relative to the range of the reference curve. With `--no-pdf --no-png`, only the differences are written.

!!! Note
    The modules are matched by name only: a 0D module and a 1D vessel with different names are plotted on separate pages.

## Expected outcome

You should have a generated model in `[generated_models_dir]/[file_prefix]` and be able to run it in OpenCOR or via Python.

The results will be shown after running the model. These results include run-time, settings, and other related parameters, as shown in the yellow box at the bottom of the image.
