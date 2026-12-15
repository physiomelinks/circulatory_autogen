## Other Useful Scripts

These scripts can be found in `src/scripts/`, except those marked as in `src/utilities/`. Most are examples or utilities and may need adjustments for your specific model.

## Prerequisites

- A configured `user_inputs.yaml` and relevant resource files.
- The OpenCOR Python environment if scripts invoke OpenCOR.

### generate_modules_files.py

Converts a generic CellML file into the modular format used by Circulatory_Autogen.

- Currently works for models made from a single module.
- Generates `[file_prefix]_modules.cellml` and `[file_prefix]_module_config.json` in `module_config_user/`.

### generate_obs_json.py

Example script for automating creation of an `obs_data.json` file from input data.

- Use this as a template if you do not want to hand-edit JSON.
- Note: it uses legacy fields such as `sample_rate`; update to `obs_dt` for series entries.
- For a more structured helper, see `example_format_obs_data_json_file.py`.

### example_format_obs_data_json_file.py

Example script showing how to build an `obs_data.json` using the helper class in `src/utilities/obs_data_helpers.py`.

### read_and_insert_parameters.py

Updates a `parameters.csv` file with values from a JSON input file.

### generate_vessel_array.py

Fills the `BC_type` and `vessel_type` columns of a vessel array that gives only the connections of the modules (`name`, `inp_vessels`, `out_vessels`), from the names of the modules and their connections.

- The model is closed-loop if a module is named `heart`, and open-loop otherwise. In an open-loop model, a module whose name contains `input_flow` is the inlet flow.
- Modules whose names end in `_T` or contain `sink` are arterial terminals. In a closed-loop model, modules whose names start with `V_` are veins, and modules whose names contain `venous` are venous compartments (`Min_junction`).
- Every other module is an arterial vessel (`BC_type` `pv_[tube law]`, or `vv_[tube law]` next to the heart or to the inlet flow), with a material module `K_tube_[module name]`, which is added to the vessel array.
- The vessels at each junction then get junction types, so that the junctions are admissible in a 0D model: `Min_junction` or `Nout_junction` (with `juncsModel: original`, `merge_junction` or `split_junction` for a junction of three vessels).
- Model choices: `heartModel`, `inflowType`, `vessTubeLaw`, `vessPropModel` and `juncsModel`, read from the dictionary of user inputs `inp_data_dict` if it is given. Otherwise, the defaults are used: `heart`, `nn_adan_2`, `nonlinear_visco`, `material_prop_visco_const` and `general`.
- The output is `[file_prefix]_FINAL_vessel_array.csv`, next to the input file, which is not changed. Check it, then rename it to `[file_prefix]_vessel_array.csv` to use it.

Call the function from Python (running the file without arguments stops with an error), or import and use it within another function/class:

```python
import sys
sys.path.append('[project_dir]/src/scripts')
from generate_vessel_array import generate_vessel_array_fun
generate_vessel_array_fun(vessels_csv_abs_path='[resources_dir]/[file_prefix]_vessel_array.csv')
```

Alternatively, pass `inp_data_dict`, a dictionary with at least `file_prefix`, `vessels_csv_abs_path`, `parameters_csv_abs_path`, `model_type`, `couple_to_1d` and `external_modules_dir`, and the model choices above.

### generate_param_array.py

Creates the parameters file of a model from its vessel array, whose `BC_type` and `vessel_type` columns must be filled (e.g., by `generate_vessel_array.py`). It writes one row for each constant parameter of each module (`[parameter name]_[module name]`), one for each unconnected inlet or outlet boundary condition of a `terminal` module of an open-loop model, and one for each global constant. Global constants with a default value in the script (e.g., `T`, `rho`, `mu`, and the parameters of the heart and of its valves) get that value and its data reference. Every other row gets the value `-1.0` and the data reference `TO_DO`, to be filled in.

!!! Warning
    The output is `[file_prefix]_parameters.csv`, next to the vessel array: an existing file with that name is overwritten.

Call the function from Python, as for `generate_vessel_array.py`, or import and use it within another function/class:

```python
import sys
sys.path.append('[project_dir]/src/scripts')
from generate_param_array import generate_param_array_fun
generate_param_array_fun(vessels_csv_abs_path='[resources_dir]/[file_prefix]_vessel_array.csv')
```

### convert_0d_to_1d.py

Utility for converting a 0D vessel array into a 1D representation (useful when preparing 1D-0D coupled models).

### check_coupling_modules.py

In `src/utilities/`. Checks the module library for 0D modules that cannot be coupled to 1D vessels at some of their vessel ports, without generating a model. At each 1D-0D connection, the 1D solver imposes a relation between the pressure and the flow from the value that the 0D module sends, and returns one value to the module. The C++ generator stops the generation of a hybrid model when a value sent at one connection depends, without a state in between, on a value received at another connection. From the CellML equations of each module, the script lists:

- the pairs of vessel ports of one module that cannot both be connected to 1D vessels (e.g., `split_junction` with `BC_type` `vv`, whose outlet pressure depends on the flows received at both outlets through its viscous term);
- the vessel ports that cannot be connected to a 1D vessel at all;
- the pairs of modules, and the port types other than `vessel_port`, through which such a dependence could pass from one 1D vessel to another.

Run it with the OpenCOR Python shell (it needs `sympy`), e.g., from `[project_dir]`:

    [opencor_pythonshell_path] src/utilities/check_coupling_modules.py [--external-modules-dir <dir>] [--all]

With `--external-modules-dir`, the modules of that folder are also checked. With `--all`, the ports of every module with vessel ports are also printed, with the received values that each sent value depends on.

### run_multiple_param_id.py

Runs multiple parameter identification experiments over a list of observation files.

### plot_simulation_results.py

In `src/utilities/` (extended and generalised version of `plot_generated_model_outputs.py`). Plots the results of models run with the C++ solvers: a fully 0D model, a hybrid (coupled 1D-0D) model, or the comparison of the two, module by module. See [Plotting the Results of C++ Models](model-generation-simulation.md#plotting-the-results-of-c-models).

### plot_coupling_volume_checks.py

In `src/utilities/`. Checks the mass conservation of a hybrid (coupled 1D-0D) run, and plots it. It reads the volume diagnostics that the two solvers write at the output times of every hybrid run: `coupling_volumes.txt`, written by the 1D solver in its results folder (by default `res/`), and `sol0D_coupling.txt`, written by the 0D solver in `[cpp_results_dir]/[file_prefix]/`. The checks are:

1. at each 1D-0D connection: the volume received by the 1D vessels minus the volume sent by the 0D model, which is round-off;
2. in the 1D network: the volume gained at the 1D-1D junctions, whose numerical treatment is not exactly conservative;
3. in the 0D model: the change of the 0D volume plus the volume sent to the 1D model. It is round-off for a closed-loop 0D model; for an open-loop one, it is the volume that entered through its boundary modules;
4. the change of the total volume (0D and 1D), and its parts.

Run it with the OpenCOR Python shell, e.g., from `[project_dir]`:

    [opencor_pythonshell_path] src/utilities/plot_coupling_volume_checks.py <coupling_volumes.txt, or its folder> [<sol0D_coupling.txt, or its folder>] [--T0 <cardiac period>] [--out <figure file>] [--show]

Without `sol0D_coupling.txt`, only checks 1 and 2 are done. The figure is saved as `coupling_volume_checks.png` next to `coupling_volumes.txt`, unless `--out` is given. With `--T0` (the parameter `T` of the model, in s), the changes over each complete cardiac cycle are also printed, to show how close the run is to a periodic state.

### make_fully_1d_reference.py

In `src/utilities/`. Makes the fully 1D counterpart of a hybrid (coupled 1D-0D) model: the same 1D network, run by the Python 1D solver alone, with the 0D terminals of the hybrid model replaced by the RCR Windkessel terminals of the 1D solver, with the same parameters. The two runs then solve the same model, so their differences measure the error of the 1D-0D coupling: plot them with `REFERENCE_1D` of `plot_simulation_results.py` (see [Plotting the Results of C++ Models](model-generation-simulation.md#plotting-the-results-of-c-models)).

- The hybrid model must be open-loop. Its inflow must be set by the 1D solver (`inflow_func_1d`), and each 1D-0D connection must be the outlet of one 1D vessel, coupled to a terminal module whose proximal resistance the 1D solver applies: `vp_R1CR2_wCont`, the same model as the RCR terminal, or `vp_ZCIR_wCont` and `vp_R1CR2_wI`, which also have an inertance that the RCR terminal does not have (the script warns).
- All the terminals must have the same fraction R_T1/(R_T1 + R_T2) and the same outlet pressure: the 1D solver takes one value of each for all its RCR terminals (`R_T_frac` and `Pout` in `input.ini`).
- The run folder is made from the 1D input files of the hybrid model, with the same discretisation, time step rules, inflow and initial state. By default, it is the run folder of the hybrid model with its file prefix renamed, `hybrid` replaced by `1d` (e.g., `files_1d/aortic_bif_1d/run000/` for `aortic_bif_hybrid`). `--out` sets another folder, and `--overwrite` replaces an existing one.
- For the same time steps in both runs, set the maximum step of the 0D solver (`MaximumStep`) to at least the output time step `dt`. For the same initial state, start the 0D terminals at the initial pressure of the 1D vessels (`PiniA` in `input.ini`): the script warns otherwise, and gives the value of `q_init` to set.

Make the run folder, then run the fully 1D model with the 1D solver (`solver_1d_path`), e.g., from `[project_dir]`:

    [opencor_pythonshell_path] src/utilities/make_fully_1d_reference.py [CA_user_dir]/[file_prefix]_user_inputs.yaml
    [opencor_pythonshell_path] [solver_1d_path] --initFile [run folder]/input.ini


## Expected outcome

You should be able to locate and run auxiliary scripts for module conversion, data preparation, and batch workflows.