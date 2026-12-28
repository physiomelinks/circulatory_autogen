# Designing a model

This section describes how to design a model to be run in Circulatory Autogen. There are two sub sections included in this guide as follows.

1. [Creating a new model](#creating-a-new-model)

2. [Converting an existing CellML model to run in Circulatory Autogen](#converting-an-existing-cellml-model-to-run-in-circulatory-autogen)

## Prerequisites

- Familiarity with your CellML module structure.
- A place to store user modules and configs (`module_config_user/` or an external modules directory).

## Creating a new model

This software is designed so the user can easily make their own modules and couple them with existing modules. The steps are as follows.

1. Create a `[module_category]_modules.cellml` file in `[project_dir]/module_config_user/` (or add to one you made before).

2. Put your cellml model into the `[module_category]_modules.cellml` file.

3. Create a corresponding module configuration entry in a JSON file within `[project_dir]/module_config_user/`. The code loads all `*.json` files in `module_config_user` (as well as the module library's configs), so you can name it with your category (e.g. `[module_category]_modules_config.json`). These module declarations detail the variables that can be accessed, the constants that must be defined, and the available ports of the module.

4. When possible, use units the module library defines. If you need to define new units, define them in `[project_dir]/module_config_user/user_units.cellml` (or in an external modules directory; see below).

5. Include your new module into a `[CA_user_dir]/[file_prefix]_module_array.csv` file.

    !!! Note
        Modules that are connected as each others inputs and outputs will be coupled together with any ports with corresponding name. 
        
        For an example, if VesselOne has an exit_port 'vessel_port' and VesselTwo has an entrance_port 'vessel_port', they will be coupled with the variables declared in their corresponding 'vessel_port'. You must be careful when making a new module, that the modules it couples to only has matching port types for the ones that are necessary for coupling.

        Additionally, if a module has a general_port [port_name], it will couple to any entrance, exit, or general port in a connected vessel with the port name [port_name]. 

        Standard usage: entrance and exit ports are used for spatial connections (e.g. exit to entrance of a parent and daughter vessel), whereas general ports are used for non-spatial connections (e.g a port for a material property of a whole vessel)

6. Define model constants in a `[CA_user_dir]/[file_prefix]_parameters.json` file. OR run the autogeneration, which will call an error and create a `[CA_user_dir]/[file_prefix]_parameters_unfinished.json`. See [model generation and simulation](model-generation-simulation.md)

The following sections include more details on creating the above required files.

### Creating module_array and parameter files

This section discusses creating a module_array and parameters files to build a new desired model.

One standard module array file contains five important columns, described below. The names are PhLynx's (#163).

- **name** is the name of the module instance, often a common organ or part of the cardiovascular system.
- **module_type** is the module, which exists in the module library ([physiome-modules](https://github.com/physiomelinks/physiome-modules), pinned by libcuflynx), one of the `[project_dir]/module_config_user/*_config.json` files, or your own `module_library_dirs` / `external_modules_dir`.
- **module_subtype** is its variant: for a vessel, the type of the boundary condition at its input and output.
- **inp_instances** are the instances feeding this one.
- **out_instances** are the instances this one feeds.

The order of these lists matters for a module with more than one port of a type: its inputs take
its entrance ports of each `port_type` in the order `inp_instances` lists them, and its outputs
its exit ports in `out_instances` order (an instance with no port of that type is skipped). A
monolithic heart's three `vessel_port` entrances are `v_ivc`, `v_svc` and `v_pvn`, so its
vessel inputs are listed inferior vena cava, superior vena cava, pulmonary vein; its two exits
are the aorta and the pulmonary artery. The rows' order in the array does not matter. A port
left unconnected is a boundary condition, which takes its value from the parameters file or else
its module's default parameterisation (see [boundary conditions](#boundary-condition-values)); to leave
an earlier port out while connecting a later one, list a module that sets it in its place, e.g.
a `zero_flow` instance (`module_type` `zero_flow`, `module_subtype` `nn`) first among a heart's
vessel inputs for a heart with one vena cava.

Some examples of possible inputs

| Column name    | Possible inputs                                                                                               |
|----------------|---------------------------------------------------------------------------------------------------------------|
| name           | User defined, but it is better to use common names like 'heart', 'pvn', 'par', etc.                           |
| module_subtype | 'vv', 'vp', 'pv', 'pp', 'pp_wCont', 'pp_wLocal', 'nn' (linked to module_subtype in the modules config JSON files) |
| module_type    | 'heart', 'arterial', 'arterial_simple', 'venous', 'terminal', 'gas_transport_simple', 'pulomonary_GE', 'baroreceptor', 'chemoreceptor' (linked to module_type in the modules config JSON files)  |
| inp_instances  | name of the input instances, one (or more) of the names in the other rows                                    |
| out_instances  | name of the output instances, one (or more) of the names in the other rows                                   |

A module array with the columns `BC_type`, `vessel_type`, `inp_vessels` or `out_vessels` is refused; convert it once with `cuflynx-upgrade module-array [file]`.

#### JSON module arrays

The module array can also be a JSON file, `[file_prefix]_module_array.json`: a list of records, one per module instance.

```json
[
 {"name": "src", "module_type": "flow_src", "module_subtype": "nn", "inp_instances": [], "out_instances": ["coll"]},
 {"name": "coll", "module_type": "collector", "module_subtype": "nn", "inp_instances": ["src"], "out_instances": []}
]
```

A record uses these keys. `name` and the type and subtype are required. The input and output lists are optional JSON lists; a space-separated string is accepted too. A record may also name the parameterisation whose parameters it uses, `"parameterisation": "[name]"` (see [Module versions and parameterisations](#module-versions-and-parameterisations)). Other keys are allowed, and keys holding plain values become extra columns, as extra CSV columns do.

A connection couples every port type the two instances share. To couple only some, write the
entry as an object naming them: `"inp_instances": [{"name": "aorta", "port_types": ["vessel_port"]}]`.
Either instance's entry may name them; if both do, they must name the same ones, and each must be
a port type of both instances' facing ports. A type the connection leaves out stays unconnected by
it (its boundary conditions need values in the parameters file), and the connection is not counted
in the port order above for that type. A CSV cannot hold this form, and neither can a model with
1D vessels yet.

A CSV module array is read by converting each row to this record first, so a CSV and its JSON conversion generate byte-identical models. The generator looks for the module array in this order: `[file_prefix]_module_array.json`, then `[file_prefix]_module_array.csv`. A `[file_prefix]_vessel_array.json` or `.csv` is refused; `cuflynx-upgrade module-array [file]` renames and converts it.

To convert CSV arrays, run

```bash
python -m libcuflynx.utilities.config_schemas to-json resources/my_model_module_array.csv [more.csv ...]
```

This writes `my_model_module_array.json` next to each CSV, one record per line. From Python, use `libcuflynx.utilities.config_schemas.module_array_to_json(csv_path, json_path=None)`, and `read_module_array_records(path)` to read either a CSV or a JSON array as records.

JSON Schemas for the module array, for module config files and for the top level of obs_data files ship with the package, in `libcuflynx/schemas/`: `module_array.schema.json`, `module_config.schema.json` and `obs_data.schema.json`. The module array, module config and parameters schemas are a pinned version of [physiome_schemas](https://github.com/physiomelinks/physiome_schemas), shared with PhLynx, CUFLynx and physiome-modules (`libcuflynx/schemas/physiome_schemas/`; `libcuflynx.schemas.PHYSIOME_SCHEMAS` names the version). libcuflynx checks every file against its schema when it reads it, so a file that an editor or PhLynx validates against the schema is one libcuflynx accepts. Errors name the file, the record (with its name) and the key, and say what the key is for.

Below figure is an example of a module_array file.

![Example of module_array file](images/module-array.png)

Every row of the module array file represents a specific part or module in the defined system. Therefore, each module needs several parameters for modeling and generating a CellML file.

These parameters go in the model's parameters file, `[resources_dir]/[file_prefix]_parameters.json`, beside the module array. It is JSON nested by instance, sub-instance and variable (schema `libcuflynx/schemas/parameters.schema.json`):

```json
{"schema_version": 1,
 "global": {"R": {"value": 8.314, "units": "J_per_mol_K", "data_reference": "..."}},
 "aortic_root": {"C": {"value": 1.2e-8, "units": "m3_per_Pa", "data_reference": "Liang2009"}},
 "heart": {"lv": {"E_A": {"value": 366575000, "units": "J_per_m6", "data_reference": "Liang_2009_Table_2"}}}}
```

- A parameter is an object with **value** (a number, or text such as `EMPTY_MUST_BE_FILLED`), **units** (as in CellML's units file) and **data_reference** (where the value comes from, typically `[last_name][date][first_word_of_paper]`). An optional **origin** says what set the value (`measured`, `inherited`, `set_by_hand`, `derived` or `calibrated`), and **reason** says why, which `set_by_hand` requires; a value a derivation calculates names it in **derivation** and has origin `derived` (see `parameter-derivations.md`), and a calibrated value is written with origin `calibrated` and no `derivation`; generation carries both into its parameters file for a calibration workflow's provenance diagram. Any other string key, such as a library's `sourced`, is kept and not read.
- Every other object is an instance (a module-array record) or a sub-instance of a supermodule instance. `global` holds the global constants.
- `global`, `value` and `schema_version` are reserved: no module-array record, submodule or variable may have those names.
- Numbers keep the text they are written with (`1.2e-8` stays `1.2e-8` in the generated model).

A parameters CSV (`variable_name,units,value,data_reference`) is refused. Convert one once with `cuflynx-upgrade parameters [file]`, which writes the `.json` beside it, and name the `.json` file in `input_param_file`.

!!! Note
    If you forget to add or insert any needed parameter in the file when you run the code, it shows you this message at the end:

    ![Error in parameter file](images/error-parameters.png)

    At this time, you should open `[resources_dir]/[file_prefix]_parameters_unfinished.json`, which holds every parameter the model needs, with *EMPTY_MUST_BE_FILLED* value and data_reference for those your file does not set. Fill them in, then remove `_unfinished` from the file's name (overwriting the original) and rerun the code.

#### Naming parameters

A parameter's path in the parameters file is how it is written everywhere else, with a `/` between the levels, as obs_data operands and params_for_id targets do:

| Written | Meaning | Name in the generated model |
|---|---|---|
| `aortic_root/C` | `C` of the vessel `aortic_root` | `C_aortic_root` |
| `heart/lv/E` | `E` of the submodule `lv` of the supermodule instance `heart` | `E_heart__lv` |
| `R` or `global/R` | the global constant `R` | `R` |

The generated model uses `[variable_name]_[vessel_name]`, because a CellML name cannot contain `/`. A parameter is checked: one under a vessel that is not in the module array, a variable its module does not have, a global constant under a vessel, or a global (`C_aortic_root` under `global`) no module declares, is an error that lists every such parameter.

A parameters CSV written in the older `[variable_name]_[vessel_name]` form is converted in two steps, after the model's module configs and module array: `cuflynx-upgrade parameter-names --module-array [resources_dir]/[file_prefix]_module_array.csv` (add `--module-library-dir` for modules from a library), which rewrites a name only when exactly one reading of it is a variable of that vessel's module and reports the rest, then `cuflynx-upgrade parameters [resources_dir]/[file_prefix]_parameters.csv`.

### Modules and definition of a new module

The modules that can be coupled together in your model come from the module library, [physiome-modules](https://github.com/physiomelinks/physiome-modules): libcuflynx pins one release of it and downloads it on first use (see [Downloaded module libraries](#downloaded-module-libraries)). Each module has its own folder there, with its CellML file. Each module file has a corresponding `*_modules_config.json` file that defines connection ports and variables. Additionally, CellML and JSON files in `module_config_user` contain extra modules you define locally.

![Modules](images/module-folder.png)

<!-- The `base_script.cellml` is the template of the main cellml file that gets generated (shown below). It uses the `units.cellml` in the main generated code to add all types of units. Also, the modules config JSON files are used in autogeneration to know how to couple the cellml files in the arrangement defined by the module_array file. -->
<!--  -->
<!-- ![base_script.cellml](images/base-script.png) -->

If you want to create a new module, create or add to a `module_config_user/[module_category]_modules.cellml` file and a matching JSON config file (e.g. `module_config_user/[module_category]_modules_config.json`). You can also keep these files outside the repo by setting `external_modules_dir` in your `user_inputs.yaml` to a directory containing `*_modules.cellml`, `*_modules_config.json`, and optionally any `*units.cellml` files (e.g. `user_units.cellml`).

To use a module library laid out one module per directory (for example [physiome-modules](https://github.com/physiomelinks/physiome-modules)), set `module_library_dirs` to one or more directories. Each one is searched recursively for `*_modules.cellml`, `*_modules_config.json` (or `*_module_config.json`) and `*units.cellml` files; other JSON files, such as parameter or obs_data files kept next to a module, are ignored. The copies of the library a run makes in its output directory are skipped too, so a calibration workflow kept inside its library, with its output beside it, runs again: the folders a run's `inputs/index.json` lists, a run's step folders and `_target/` (in a folder holding `inputs/` and the workflow's snapshot `calibration_workflow.json`), and the libraries a `calibration_workflow.json` below the library's own folder names inside its folder (a packed workflow's `modules/`). Keep your own modules out of a folder a workflow file names as its library: the scan leaves them out, and the error for a missing module names that folder. Units defined identically in several files are written once; a unit defined differently in two files is an error.

A `(module_type, module_subtype)` defined in more than one source comes from the most specific source: `external_modules_dir` first, then `module_library_dirs` in the order you list them, then the pinned physiome-modules release, then `module_config_user`. The other definitions' config entries and CellML components are left out of the model. Because one module silently replacing another is easy to miss, a `ModuleShadowWarning` says how many types are defined differently in more than one source and which sources they are taken from (naming the types when there are five or fewer). A copy identical to the one it shadows (the same config entry and CellML file) is used without a warning. The debug log (logger `libcuflynx.utilities.module_library`) lists every copy. A type defined twice within one source (two files of one library, say) is an error.

```yaml
module_library_dirs:
  - /path/to/physiome-modules/modules
```

#### Downloaded module libraries

A `module_library_dirs` entry can also be a release: the URL of a library archive (`.tar.gz` or `.zip`) and the sha256 of its bytes. The first use downloads it, checks the sha256, unpacks it into the user cache and uses its `modules/` folder; later runs read the cache without a network.

```yaml
module_library_dirs:
  - url: https://github.com/physiomelinks/physiome-modules/releases/download/v2026.12.2/physiome-modules-v2026.12.2.tar.gz
    sha256: <the release's .sha256 file>
```

libcuflynx ships no modules of its own: it pins one physiome-modules release, which every model is generated from. It is downloaded on first use, and comes after any `module_library_dirs` you list and before `module_config_user`. (`use_builtin_modules` is no longer read: a file that sets it is refused; delete the line.)

The cache is `$CUFLYNX_CACHE_DIR` when set, else the platform's user cache (`~/.cache/libcuflynx` on Linux, `~/Library/Caches/libcuflynx` on macOS, `%LOCALAPPDATA%\libcuflynx` on Windows). On a machine without a network, such as an HPC compute node, download ahead of time on a login node:

```bash
cuflynx-modules fetch --config user_run_files/user_inputs.yaml
cuflynx-modules status --config user_run_files/user_inputs.yaml
```

`fetch` downloads the pinned release and every release the config (a `user_inputs.yaml` or a calibration workflow JSON) lists; `status` says which are downloaded.

As shown in the below figure, there are three different parts for each module: the primary specification (module_type, module_subtype, component_file, component_type), then the ports and their types, and finally, variables and constants.

![module_config.json](images/module-config.png)

Following is one of the modules in the `BG_modules` file. The main body of a specific module contains variables declaration, constitutive parameters, and state variables. Then, the constitutive relations and eventually, ODE equations.

![Module](images/module.png)

### Example of creating a new module

This section shows a simple example to create a new module

We want to define a new module type with the name of **"arterial"** with the subtype (boundary condition type) **"vp"**. Additionally, we want to use the **"vp_type"** module, whose cellml code is shown in the above figure. Also, the module is located in the `BG_modules.cellml` file.

module_type, module_subtype, module_format, component_file, component_type and other related information are added to the modules config JSON file, as shown below (the figure uses older key names: `vessel_type`, `BC_type`, `module_file` and `module_type` for the component). We can now use this module_type in the module_array file in `[resources_dir]` to add the module with specified inputs, outputs and parameters. In the ports, you should add the **"vessel_port"** type for connecting to the other parts. Additionally, each CellML component can be used by many module types.

![vp_type module](images/vp_type-module.png)

The entries in the module config JSON file are detailed as follows.

The keys are PhLynx's. An entry with the older keys `vessel_type`, `BC_type` or `module_file`, or with `default_instance`, is refused; convert the file once with `cuflynx-upgrade module-config [file]`. An entry missing one of its four keys stops the generation with an error.

- **module_type**: This will be the "module_type" entry in the module_array file
- **module_subtype**: This will be the "module_subtype" entry in the module_array file
- **module_format**: `cellml` for a CellML module. `external_api` marks an entry that is not CellML but describes, in an `api` block, how the generated model talks to another model (see below).
- **component_file**: The file beside the config (in the module library, `[CA_dir]/module_config_user/`, or your `external_modules_dir`) that contains the CellML module this config entry links to.
- **component_type**: The name of the module/computational_environment within the module cellml file.
- **entrance_ports**: Specification of the port types that this module can take if it is connected as an output instance (in the other's `out_instances`) of another module. If a port_type matches to the port_type of a exit_port in a module coupled as an input, then the port_types variables, e.g. [v_in, u] get mapped to the variables in the coupled modules exit port e.g. [v, u_out].
- **exit_ports**: Specification of the port types that this module can take if it is connected as an input instance (in the other's `inp_instances`) of another module.
- **general_ports**: Specification of the port types that this module can take if it is connected as any type of connection to another module. Port entries are:
    - **port_types**: The name of the type of port. If two vessels are connected vessel_a to vessel_b, and vessel_a has an exit_port with the same port_type as an entrance_port of vessel_b, then a connection will be made. 
    - **variables**: These are the variables within the module that will be connected to the variables in the corresponding port of the connected vessel/module.
    !!! Note 
        If you want a port variable to be able to couple to multiple other modules, set `"multi_port": "True"` in the entrance, exit, or general port. `"multi_port": "sum"` is used for variables that take in multiple port variables and sum them to equal this variable.
    - **multi_port** (optional): lets one port connect to several modules. Its values are case-insensitive: `"sum"`, `"Sum"` and `"SUM"` are the same. It is either a string that applies to the whole port, or a list with one entry per port variable (below). The string forms are:
        - `"True"`: this module's port variables are mapped to the corresponding variables of every connected module.
        - `"sum"`: each of the port's variables is the sum, over every module connected through the port, of the neighbour's corresponding variable. This is the same as the list form with `"sum"` for every variable, described below, and it means the same on every `port_type`. It is what PhLynx's `"Sum"` means. For example, a `volume_sum` module has an entrance `volume_port` `[q]` with `"sum"`, so `q` is the total volume of every module connected to it through that port. For example, the module library's `microvasculature_network` Nout modules have an exit `flow_port` `[v_out_sum]` with `"Sum"`, so `v_out_sum` is the sum of the downstream modules' inflows. As in the list form, the sum is positive on both entrance and exit ports, and only one side of a connection may sum.
        - `"Multiply"`: the port must have exactly one variable. Whichever end of a connection it is on, each connected module's corresponding variable is set to `multiply_factor` times this module's variable. The generated component that does this is `multiport_multiply_[neighbour_name]_[neighbour_variable]`. If the neighbour's port is a `"sum"`, the scaled value is added as one term of its sum instead. A connection cannot be Multiply on both ends. This matches PhLynx.
        - Leave `multi_port` out, or set it to `null` or `false`, for a one-to-one port. The string `"False"` is refused; `cuflynx-upgrade module-config [file]` drops it.
    - **multiply_factor** (optional, default 1): the factor of a port's Multiply variables, e.g. `{"port_type": "gain_port", "variables": ["x"], "multi_port": "Multiply", "multiply_factor": 2.5}`. For a list-form port it may instead be a list aligned with `variables`, a number for each `"multiply"` entry and `null` for the others: `{"variables": ["v", "u"], "multi_port": ["multiply", "True"], "multiply_factor": [4, null]}`. A PhLynx export without a `multiply_factor` keeps the factor in PhLynx's user interface, not in the config file; add it to the config by hand. It is an error on a port with no Multiply variable.
    - **multi_port** as a **list with one entry per port variable**, aligned with `variables`, when some variables must be summed over the connected modules and others shared with them:

        ```json
        {"port_type": "vessel_port", "variables": ["v_in", "u"], "multi_port": ["sum", "True"]}
        ```

        - `"sum"`: this module's variable (an input of the module) equals the sum, over every module connected through this port, of that module's corresponding port variable, i.e. the variable at the same position in its matching port, which a plain one-to-one mapping would have paired it with. The sum is computed in a generated algebraic component, `multiport_sum_[vessel_name]_[variable_name]`, declared in the units of this module's variable. A neighbour variable in different but compatible units (e.g. `mm3_per_s` summed into `m3_per_s`) is scaled; incompatible units stop the generation with an error. A connected `"sum"` variable may be of any parameter type (below). If no module is connected through the port, it must be a `boundary_condition`: it is then a constant like any other unconnected boundary condition, its value `[vessel_name]/[variable_name]` must be set in the parameters file, and no sum component is written for it. A `"sum"` variable of another parameter type with nothing connected stops the generation with an error. A neighbour that reaches a `"sum"` through two connections (it is listed twice in `out_instances`, or it or the summing module has two ports of the matching `port_type` that both connect it) would be counted twice, so generation stops with an error naming both modules.
        - `"True"`: this module's variable is mapped to the corresponding variable of **every** connected module. It is normally an output of this module (one source, many sinks).
        - `"multiply"`: as a whole-port `"Multiply"`, for this variable only: each connected module's corresponding variable is set to this variable times its factor (`multiply_factor`, above), or gets it as one term of its `"sum"`. Only one end of a variable pair may be `"multiply"`.

        A list-form port works as an entrance port (many upstream modules), an exit port (many downstream modules) or a general port. With one connected module it behaves exactly like a plain port. For example, a `flow_merge` node (many inflows, one outflow) has the entrance port above, `[v_in, u]` with `["sum", "True"]`, and a plain exit port `[v_out, u_d]`, with `v_out = v_in` and `u = u_d`: the node's inflow is the sum of the upstream flows, and every upstream module reads the node pressure. A `flow_split` node (one inflow, many outflows) puts the list on its exit port instead, `[v_out, u_d]` with `["sum", "True"]`. Only one side of a connection may mark a variable `"sum"`. A variable may be `"sum"` on several of a module's ports: it is then the sum over the neighbours of all of them, in one `multiport_sum_[vessel_name]_[variable_name]` component. When coupling a C++ model to a 1D model (`couple_to_1d`), the port of a module that faces a 1D vessel cannot be `"sum"`, `"Multiply"` or list-form if 0D modules also connect to it: the coupler sets that port's variables, so generation raises `NotImplementedError`. Such a port is allowed when the 1D vessel is its only neighbour (the sum then has no terms and stays the boundary condition the coupler sets), and such ports elsewhere in the module and the 0D model, such as a volume sum, are allowed.
- **variables_and_units**: This specifies all of the constants and the accesible variables of the cellml module. The entries are:
    - [0] **variable name**: corresponding to the name in the cellml file
    - [1] **variable unit**: corresponsing to the unit specification in `units.cellml`
    - [2] **access or no_access**: whether the variable can be accessed within the cellml simulation. This should always be "access" for accessibility, unless you want to decrease memory usage.
    - [3] **parameter type**: can be constant, global_constant, variable, or boundary_condition.
      - <a id="boundary-condition-values"></a>If parameter_type is boundary_condition, a connected port sets it from the module on the other side, and it needs no value. An unconnected one is a constant, whose value comes from `[resources_dir]/[file_prefix]_parameters.json` (`[vessel_name]/[variable_name]`) or, when that file does not set it, from the module's default parameterisation. A default is recommended but optional: with neither, generation stops and writes `[file_prefix]_parameters_unfinished.json`, where the value to fill in is `EMPTY_MUST_BE_FILLED`.

    !!! Note
        All constants are required to be entered in the `[resources_dir]/[file_prefix]_parameters.json` file, under their vessel: **[vessel_name]/[variable_name]** (see [Naming parameters](#naming-parameters)).

        All global_constants are required to be entered in the `[resources_dir]/[file_prefix]_parameters.json` file under `global`.


### Connecting vessels at a node

A **node** is a point where `vessel_port` ends meet: the outlet of a vessel, the inlets of the
vessels it feeds through that port, the outlets of anything else feeding those inlets, and so on.
A vessel's subtype letters say what each of its ends does at a node: `v` (compliant, it sets the
pressure there and takes the flows) or `p` (it takes that pressure and gives its flow).

A node of two ends is a plain pair: a `v` end meets a `p` end. At a node of **three or more**
ends, one side of the node (the upstream outlets, or the downstream inlets) has a single end, and
**that end must be compliant**: a vessel end with letter `v`, or, for a module that is not a
vessel, a port whose `multi_port` has a `"sum"` entry (a whole-port `"sum"`, or a list containing
`"sum"`, such as a heart chamber's `[v_in, u]` port with `["sum", "True"]`). It owns the node:
its flow is the sum of the flows of the ends on the other side, all of them its direct
neighbours, and they all read its pressure.

"Compliant" means the same for every module: the end that takes the sum and shares the pressure.
A `"Multiply"` port broadcasts one scaled value and a plain `"True"` port maps one value to every
neighbour; neither sums anything, so neither can own a node of three or more ends, and such a
node is refused. Either still connects to a single neighbour (a two-ended node).

- A split: the parent's outlet is `v` and the daughters' inlets are `p`, e.g. a `Nout_junction`
  `pv` feeding `pv` and `pp` vessels.
- A merge: the child's inlet is `v` and the merging outlets are `p`, e.g. `vp` vessels into a
  `venous` `vp`.

Generation refuses a node that breaks this, naming the node's ends and the end that must be
compliant. Fix it by swapping subtypes so the end alone on its side is `v` and the others are `p`
(for a split, parent `pp -> pv` and a compliant daughter `vv -> pv`, with a module type whose
port there takes several connections), for a module that is not a vessel by giving that port a
`"sum"` entry, or by putting a lumped `vv` vessel between the lone end
and the others, which then owns the node. A node with several ends on **both** sides cannot be
owned by one end and is refused: join those vessels through a `vv` vessel they merge into and
split from, whose inlet and outlet then each own a node. Nodes with a
1D (`FV1D_vessel`) end are coupled by the 1D coupler and are not checked. See issue #616.
`tests/test_inputs/resources/generic_junction_test_open_loop_module_array.csv` follows the rule at every split;
`generic_junction_test2_open_loop` is the same network with four of its splits mixed, and is refused.

**Models made with renamed module versions.** The module library renamed many versions, most of
them from the placeholder `nn` to the model's published name (`BVC_GI nn` is now `BVC_GI
ArgusUNPUBLISHED_v01`, `baroreceptor nn` is `baroreceptor Ursino1998_v01`); generation then
stops with "combination of module_type = ... and module_subtype = ... doesn't exist". The
equations are the same, so convert the module array once with
`cuflynx-upgrade module-names [resources_dir]/[file_prefix]_module_array.json --module-library-dir [library]/modules`
(or with `CUFLYNX_MODULE_LIBRARY` set). It retypes each instance as the library's `renames.json`
says; instance names, and so the parameters, obs_data and params_for_id, do not change. The
instances of a junction module type are listed for `cuflynx-upgrade junctions`, below. A version
renamed since (in the library's `version_renames.json`) stops generation with an error naming the
type and version it is now, and why: change the module array's entry to those.

**Models made with the junction module types.** The module library had junction module types
(`Min_junction`, `Nout_junction`, `MinNout_junction`, `split_junction`, `merge_junction`,
`2in2out_junction`, their `_simple` and `venous_` variants, the microvasculature's
`<vessel>_Min`/`_Nout`/`_Minlet`/`_Noutlet`/`_MinNout`, `flow_merge` and `flow_split`): vessels
with a fixed number of numbered ports, or a summed port named `v_in_sum`/`v_out_sum`. It replaced
them by the ordinary vessels, whose compliant end sums its node as above. Generation refuses a model
that still has a module type starting with `Min_`, `Nout_` or `MinNout_`, naming its instances and
this command. Convert a model once, after
`cuflynx-upgrade module-names`, with
`cuflynx-upgrade junctions [resources_dir]/[file_prefix]_module_array.json --module-library-dir [library]/modules`.
It retypes each junction to the version the library's `renames.json` names (the equations are the
same), splits an `inlet_flow constant_2` into two `constant` sources, removes a `flow_merge` or
`flow_split` and joins its neighbours, and renames what changed in `[file_prefix]_parameters.json`,
`[file_prefix]_obs_data*.json` and `[file_prefix]_params_for_id*.json`: `v_in_sum` and `v_out_sum`
become `v_in` and `v_out`, and a numbered port flow (`J/v_out_1`) becomes the inflow of the
neighbour on that port (`s1/v`). It lists values the new version has no variable for, which it
drops, and any name it could not map.

**Models made with the flat heart.** The module library split its flat heart versions (`heart`
`vp`, `vp_LVprop`, `vp_wCont`, `vp_wCont_ASD` and `vp_wCont_nonstiff`, also known by their older
types `heart_LVprop`, `heart_ASD` and `heart_nonstiff`) into heart supermodules
(`Argus2026_v01`, `controlled_Argus2026_v01`, `nonstiff_Argus2026_v01`) of a cardiac clock, four
chambers and four valves. Convert a model once with
`cuflynx-upgrade heart [resources_dir]/[file_prefix]_module_array.json --module-library-dir [library]/modules`.
Its heart record becomes a supermodule instance whose neighbours are given per submodule: a vena
cava goes to `ra`, the pulmonary vein to `la`, the aorta and the pulmonary artery to `aov` and
`puv`, a volume sum to the four chambers and each control effector to the chamber or clock it
drives (a CSV array becomes the `.json` beside it, since a CSV cannot hold `per_submodule_*`).
A neighbour whose version has no port its submodule takes, under the older name of a version that
has (`efferent_heart_elastance_effector nn_lv`, now `lv`), takes the library's name; any other such
neighbour is refused. The
`vp_wCont_ASD` heart's shunt becomes an `asd_shunt` resistor from `la` to `ra`. Its values move
into the submodules (`global/E_lv_A` becomes `heart/lv/E_A`; `T_ac` becomes `heart/ra/T_c` and
`heart/la/T_c`), and so do the names in `[file_prefix]_obs_data*.json` (`heart/q_lv` becomes
`heart/lv/q`) and `[file_prefix]_params_for_id*.json`. `rho`, `T`, `T_min` and `l_eff` stay
global. The library's `renames.json` (`heart_parameters`) says what each flat name becomes. The
command refuses, and writes nothing, for a flat heart with no supermodule version (`vp_new_valve`,
`vp_Ca`), for an output with no single counterpart (`heart/q_heart`, the sum of the chambers:
sum `heart/ra/q` ... `heart/lv/q` instead), and for a calibration of a flat parameter that now
sets several parameters at different factors: calibrate that through a `modifies` entry with the
`scale` modifier. Where `renames.json` names a parameterisation for a flat version, the heart
takes it: a `vp_LVprop` heart takes `Argus2026_v01`'s `LVprop`, whose derivations set `ra`, `rv`
and `la`'s elastances from `lv`'s in the model, so a calibration of `E_lv_A` becomes one of
`heart/lv/E_A` and the other chambers follow it (see [In a module library](parameter-derivations.md#in-a-module-library)).

### Coupling to other models: the `api` block

A module config entry with `"module_format": "external_api"` and an `api` block is a module
that is not CellML: another model the generated C++ (`model_type: cpp`) runs with. It is a row
of the module array, connected to CellML modules through its ports like any module, and values
it sets become libCellML external variables of the generated code. Three kinds exist:

- a **Python model**, such as a FEniCS PDE (`role: provider`, `transport: python`), run with
  `cuflynx-couple`;
- the **FV 1D solver** (`FV1D_vessel` / `FV1D_solver`: `named_pipe` consumers and a `process`),
  run through the coupler;
- a **C++ program** driving a generated class (`role: provider`, `transport: cpp_class`).

[Coupling to external models](external-coupling/index.md) describes all three. The blocks are
validated when the module configs load (`libcuflynx/generators/cpp/api.py`).

### Supermodules

A supermodule is a named group of modules that a module array uses like one module. Its version is an entry in a `*_modules_config.json` file, in a directory listed in `module_library_dirs` (or in `external_modules_dir`), naming the module versions it is built from:

```json
{"module_type": "heart", "module_subtype": "supermodule", "module_format": "supermodule",
 "description": "four chambers, four valves and a cardiac clock",
 "submodule_versions": [
   {"module_type": "cardiac_clock", "module_subtype": "nn"},
   {"module_type": "chamber", "module_subtype": "vv"}
 ],
 "default_parameterisation": "adult"}
```

Its instances and their connections are a module array of their own, `[module_type]_[module_subtype]_module_array.json` beside the config (`heart_supermodule_module_array.json`):

```json
[{"name": "clock", "module_type": "cardiac_clock", "module_subtype": "nn", "out_instances": ["ra", "rv", "la", "lv"]},
 {"name": "ra", "module_type": "chamber", "module_subtype": "vv", "inp_instances": ["clock"], "out_instances": ["trv"]}]
```

- **module_type / module_subtype**: the type that instances name in a module array.
- **module_format**: `"supermodule"`. A supermodule has no `component_file`/`component_type`; it is never a component module, and its type may not also be a component module's type.
- **submodule_versions**: the versions its module array's records use. Each record uses one of them, and each is used.
- The module array's names are local to the supermodule, and their input and output lists name other submodules only. A record names no `"parameterisation"`.
- **default_parameterisation** (optional): the [parameterisation](#module-versions-and-parameterisations) used when a module-array record names none. It is the template of a new instance's values.
- An inline `submodules` list or a `default_parameters` CSV is refused. `cuflynx-upgrade module-config [file] --module-library-dir [library]` converts them: the submodule records to the module array file, `submodule_versions` into the entry, each instance's values into the default parameterisation, and a `default_parameters` CSV to the parameterisation `parameterisations/default/`.
- **description** (optional).

A supermodule's parameterisation, `parameterisations/[name]/[name]_parameters.json`, is nested by its instances, with its globals under `global`:

```json
{"schema_version": 1,
 "global": {"T": {"value": 1, "units": "second", "data_reference": "Liang_2009_Table_2"}},
 "ra": {"E_A": {"value": 7998000, "units": "J_per_m6", "data_reference": "Liang_2009_Table_2"}},
 "lv": {"E_A": {"value": 366575000, "units": "J_per_m6", "data_reference": "Liang_2009_Table_2"}},
 "soma": {"i_M": {"g_M": {"value": 1.0, "units": "dimensionless", "data_reference": "..."}}}}
```

An instance that is itself a supermodule nests a level further (`soma` above), over its own version's default parameterisation. A supermodule version's directory has no other parameters file; a `[module_type]_[module_subtype]_parameters.json` beside its module array is refused, and `cuflynx-upgrade parameters [its config]` folds it into the default parameterisation.

#### A model's supermodule instances

A supermodule instance's values are in the model's parameters file, under its name, like any instance's: `heart/lv/E_A` is `{"heart": {"lv": {"E_A": ...}}}` in `resources/3compartment_parameters.json`.

- They are copied once, when the instance is made, from its version's template: the version's default parameterisation, or the one the record names in its place, and the templates of the supermodules nested in it under them:

  ```
  cuflynx-upgrade supermodule-instances resources/3compartment_module_array.json --module-library-dir [library]
  ```

  (with `--external-modules-dir` (repeatable) as the model is generated with, and `--parameters [file]` for a parameters file that is not `[prefix]_parameters.json` beside the array). It writes the values of each supermodule instance the file has no entry for, and leaves the others; `--instance [name]` picks instances and `--replace` writes theirs again from the version, over the model's values.
- A named supermodule parameterisation replaces the default, so it sets every instance value the default sets; an instance made from one that lacks some is refused, naming them. (Its globals are read from it at generation; a global it lacks comes from the submodule version's default.)
- After that the model's file holds the instance's values, so editing or calibrating one model changes no other. Generation refuses a supermodule instance the file has no entry for, naming that command.
- Of the supermodule's parameterisation, generation reads only the globals. A value the model's file does not set comes from the submodule version's `default_parameterisation`.
- A calibration of the model (a calibration workflow, or a selection of a nested instance) writes its values to the model's file. In a module library, `calibrate apply` of a submodule version writes every instance of it, in the supermodule versions' default parameterisations and in every system model's parameters file.
- A model made with the per-instance files `[prefix]_supermodule_parameters/[instance].json` beside its module array is converted by `cuflynx-upgrade parameters [prefix]_parameters.csv` (or the `.json`), which moves each file in under its instance; the model's own values win.

An instance in a module array names the supermodule's type and links its hosts, the modules outside it, to individual submodules:

```json
{"name": "heart", "module_type": "heart", "module_subtype": "supermodule",
 "per_submodule_inputs": {"ra": ["venous_svc"], "la": ["pvn"]},
 "per_submodule_outputs": {"aov": ["aortic_root"], "puv": ["par"]}}
```

`per_submodule_inputs` lists, for a submodule, the hosts that feed it; each of those hosts lists the instance (`heart`) in its outputs. `per_submodule_outputs` lists the hosts a submodule feeds; each of those lists the instance in its inputs. Either may also be written as a list of one-key objects, `[{"ra": ["venous_svc"]}, {"la": ["pvn"]}]`.

Before anything else reads the module array, each instance is replaced, at its position, by one record per submodule:

- submodule `ra` becomes `heart__ra` (the levels of a path are joined with `__`), and its links to other submodules are prefixed the same way;
- the hosts in `per_submodule_inputs["ra"]` come first in `heart__ra`'s inputs, and the hosts in `per_submodule_outputs["ra"]` last in its outputs;
- in a host, the instance name is replaced, in place, by every `heart__[submodule]` that the instance links it to.

So the model's parameters and outputs are named after the expanded modules, e.g. `E_heart__lv`, `heart__lv/q`. In your own files, write the path instead: `heart/lv/E` in a parameters file and `heart/lv/q` in obs_data operands, or `SN/soma/membrane/V` two levels down. The flat `heart__lv/q` is accepted too. A path that is not a submodule is an error. A supermodule parameterisation CSV row in the older `[variable]_[submodule]` form can only be split by guessing (`g_leak_Na` is `g` of `leak_Na` or `g_leak` of `Na`); `cuflynx-upgrade parameter-names --supermodule-config [config] --module-library-dir [library]` rewrites such rows once, checking each against the submodules' variables, before `cuflynx-upgrade parameters`. The supermodule parameterisation's globals are used for every global that `[file_prefix]_parameters.json` does not set, so values in your parameters file always win. A global used by several parameterisations is added once. The supermodule's globals win over those of its submodules' own parameterisations.

A submodule can itself be a supermodule instance, with its own `per_submodule_inputs`/`per_submodule_outputs` naming its siblings; it is expanded in turn. A supermodule that contains itself, directly or through others, is an error.

#### Naming a submodule by its path

A host can also name a submodule directly, by its path, in its own `inp_instances`/`out_instances`: `"out_instances": ["heart/ra"]`, or `"neuron/soma/membrane"` two levels down. The reference becomes `heart__ra` where it stands, so each host keeps its own order (with `per_submodule_*`, every host gets the submodules in that object's order), and the submodule takes the host as it would from `per_submodule_*`. A `per_submodule_*` key may be a path too, `{"soma/membrane": ["axon"]}`: it is passed down to the nested instance `soma`. Paths are allowed only in a host's lists and in `per_submodule_*` keys, not in the instance's own lists or in a supermodule's submodule records, and a path that names nothing once everything is expanded is an error.

Because the levels are joined with `__`, a module-array or submodule name may not contain `__` nor begin or end with `_`: then `heart__ra` splits back into `heart/ra` one way only (with a single `_`, `a` + `b_c` and `a_b` + `c` would both be `a_b_c`). Nested levels joined with a single `_` (`heart_ra/q` in an obs_data operand or a params_for_id row, `E_heart_ra` in a parameters CSV) are refused; `cuflynx-upgrade parameter-names` rewrites them in a parameters CSV.

#### Interface

A supermodule entry may declare an ordered `interface`:

```json
"interface": [{"name": "venous_return", "submodule": "ra", "port_type": "vessel_port", "label": "RA inflow"},
              {"name": "aortic_outflow", "submodule": "aov", "port_type": "vessel_port", "label": "aorta"}]
```

Each entry names a submodule (a path for a nested one) and a port type; names are unique and every path must exist. A host that lists the instance with no `per_submodule_*` entry for it is linked to the first entry whose `port_type` is one of its own ports facing the instance (its exit and general ports when it feeds the instance, its entrance and general ports when the instance feeds it). Keys starting `phlynx_` (PhLynx's layout and interface metadata) are read and ignored, on records and on config entries.

Expansion stops with an error that names the file, the instance and the key when a `per_submodule_*` names a submodule that does not exist, or a host that does not exist or does not list the instance back; when a module lists the instance but no `per_submodule_*` entry (or interface entry) links them; or when no supermodule of the instance's type was found. An instance named `heart` is not treated as the legacy `heart` module: after expansion there is no module called `heart`.

### Module versions and parameterisations

A module library (such as [physiome-modules](https://github.com/physiomelinks/physiome-modules)) lays out each version of a module with its *parameterisations*, named parameter sets:

```
modules/<category>/<module_type>/versions/<version>/
    <module_type>_<version>_modules.cellml
    <module_type>_<version>_modules_config.json      one entry; module_subtype is <version>
    <module_type>_<version>_units.cellml
    parameterisations/<name>/
        <name>_parameters.json                      nested parameter values, rooted at the module
        <name>_obs_data.json                        optional; "obs_data_name": "<name>"
        <name>_params_for_id.json                   optional
```

!!! Note
    A version with an `instances/` directory and no `parameterisations/` is refused: rename the directory to `parameterisations/`. A parameterisation with only a `[name]_parameters.csv` is refused: convert it with `cuflynx-upgrade parameters [file]`, or a whole library with `cuflynx-upgrade parameters [modules directory]`. A module-array record names its parameterisation with `"parameterisation"`: `"instance"` there is an error, since an instance is the record itself.

A parameterisation changes only parameters, never the equations. Its parameters file has the model file's form rooted at the module: the module's own variables at the top, with no vessel, and the `global_constant` variables it sets under `global`:

```json
{"schema_version": 1,
 "global": {"rho": {"value": 1050, "units": "Js2_per_m5", "data_reference": "known", "sourced": "yes"}},
 "C": {"value": 1.2e-8, "units": "m3_per_Pa", "data_reference": "Liang2009", "sourced": "yes"}}
```

A global constant of the module at the top, or a variable under `global` that is not one of its global constants, is an error.

The config entry names the parameterisation used by default:

```json
{"module_type": "chamber", "module_subtype": "v1", "component_file": "chamber_v1_modules.cellml",
 "component_type": "chamber_type", "default_parameterisation": "adult", ...}
```

A module-array record chooses a parameterisation with `"parameterisation"`:

```json
{"name": "lv", "module_type": "chamber", "module_subtype": "v1", "parameterisation": "neonate",
 "inp_instances": ["mv"], "out_instances": ["aov"]}
```

When the model is generated, the parameterisation's parameters file is looked for next to the config file the record's `(module_type, module_subtype)` came from: `[config directory]/parameterisations/[name]/[name]_parameters.json`. Each of its variables `[variable]` becomes `[variable]_[record name]` (`C_lv`); a global keeps its plain name. A record without `"parameterisation"` uses the entry's `default_parameterisation`, if the entry has one and that file exists. Otherwise no parameterisation parameters are loaded.

Parameterisation parameters are defaults. A parameter that `[file_prefix]_parameters.json` sets keeps the value from that file. The order of precedence is:

1. your `[file_prefix]_parameters.json`, which holds a supermodule instance's values too;
2. a supermodule's parameterisation (its globals);
3. the parameterisation of an ordinary module: the one its record names, or its version's `default_parameterisation` (for a submodule, always the default).

Within one level, the first record in the (expanded) module array wins, so a global set by several parameterisations is added once. A global is one value for the whole model, so if parameterisations set it to different values you get a `ConflictingGlobalWarning` naming each value, its units and the record that set it: the modules after the first run at a value their parameterisation did not choose. Set the global in `[file_prefix]_parameters.json` to choose it, which also silences the warning. A supermodule parameterisation overriding the parameterisations inside it is not warned about. If the units differ too, the modules most likely mean different quantities by one name, and one of them needs renaming.

A parameterisation that does not exist is an error. The error names the version directory and lists the parameterisations it has. Naming a parameterisation of a module whose config has no `parameterisations/` directory next to it is an error too.

An obs_data file may carry a top-level `"obs_data_name"`, a string naming the data set. A parameterisation's `[name]_obs_data.json` sets it to the parameterisation's name. If a file in `parameterisations/[name]/` has a different or missing `obs_data_name`, a warning is raised when the file is read. Files without the key are read without a warning. The parsed obs_data carries the name as `obs_data_name`, or `None` when the file has none.

## Converting an existing CellML model to run in Circulatory Autogen

Circulatory Autogen provides a script to convert an existing CellML model (with parameters hardcoded in the modules) to a format that can be used with Circulatory_Autogen. This format defines parameters in a separate file so they can be used for calibration and specifies modules in a config file with ports for easy coupling.
You can find the script **"generate_modules_files.py"** at `[CA_dir]/src/libcuflynx/scripts`.

Update the script to change the `input_model` variable to the path of your CellML model and `output_dir` variable to the directory where you need to create the resources files and the new `[file_prefix]_user_inputs.yaml` file.

This script generates `[file_prefix]_modules.cellml` and `[file_prefix]_module_config.json` in the `module_config_user` directory. `[file_prefix]_parameters.json` and `[file_prefix]_module_array.csv` files are created in `[output_dir]/resources` and `[file_prefix]_user_inputs.yaml` is created in `[output_dir]`.

You only need to update the `user_inputs.yaml` file at the `user_run_files` directory to set **`user_inputs_path_override:`** to `[output_dir]/[file_prefix]_user_inputs.yaml` to run model autogeneration.

!!! Note
    You can update the **file_prefix**, **vessel_name** and the **data_reference** variables in the `generate_modules_files.py` at the `src/libcuflynx/scripts` directory before running the script, so it will generate files with the defined variables.

!!! Warning
    You need to specify the variable name of time as the **time_variable**.

    Variable **component_name** should be the name of the component for which you want to generate files.

## Expected outcome

You should have:

- A `*_modules.cellml` file and a matching modules config JSON.
- Updated `*_module_array.csv` and `*_parameters.json` files referencing your modules.
- A `user_inputs.yaml` file that points to your resources directory.

