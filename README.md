# Overview

[![Tests](https://github.com/FinbarArgus/circulatory_autogen/workflows/Tests/badge.svg)](https://github.com/FinbarArgus/circulatory_autogen/actions/workflows/tests.yml)

This project allows the generation and calibration of cellml (and soon to be more) circulatory system models from an array of module/vessel names and connections.

> **Note:** Test results and pass percentage are displayed in the [GitHub Actions workflow summary](https://github.com/FinbarArgus/circulatory_autogen/actions/workflows/tests.yml). The badge above shows the overall test status (passing/failing). 

# Tutorial

Follow the instructions in the tutorial to run the project: https://physiomelinks.github.io/circulatory_autogen/

# AI-generated interactive tutorial

BETA MODE: This AI-generated tutorial can be used to further understand the code base: https://deepwiki.com/FinbarArgus/circulatory_autogen/1-overview

# C++ models and coupled 1D–0D models

> **Note:** this section documents the branch [`devel_1d0dcoupler_mpi`](https://github.com/beatriceghitti/circulatory_autogen/tree/devel_1d0dcoupler_mpi) of a fork of Circulatory Autogen (CA). This branch will be merged with the official [circulatory_autogen release](https://github.com/physiomelinks/circulatory_autogen/tree/release/0.8.0) and this section will be integrated with the existing documentation (main / tutorial) later [TO DO].

With `model_type: cpp`, CA generates a C++ version of a model, which runs without OpenCOR:

- **Fully 0D model.** One C++ program integrates the 0D model, which is the CellML model translated into C++ by libCellML. It can use CVODE (SUNDIALS), PETSc or an explicit method.
- **Coupled 1D–0D model (hybrid model).** Some vessels of the vessel array are 1D vessels, and the other modules form the 0D model. The 1D network is simulated by the Python 1D blood flow solver [`py-heterodim-hemo-solver`](https://github.com/beatriceghitti/py-heterodim-hemo-solver/tree/devel_coupler_mpi) [CHANGE THIS], folder `codes-1d-0d-varyng-params-tube-laws-CAcoupler`. The 0D model is simulated by a generated C++ program, the 0D solver `main0d`. A C++ coupler orchestrates the 1D-0D coupling and relays the messages between the two solvers. The three programs run together as one MPI job.

**Contents**

- [Requirements](#requirements)
- [User inputs](#user-inputs)
- [Fully 0D C++ models](#fully-0d-c-models)
- [Coupled 1D–0D models](#coupled-1d0d-models)
- [Changing or moving a generated model](#changing-or-moving-a-generated-model)
- [How the coupling works](#how-the-coupling-works)
- [Current limitations](#current-limitations)
- [Tests](#tests)

## Requirements

The installation of everything below is described in [`requirements_cpp/REQUIREMENTS_HOWTO.md`](requirements_cpp/REQUIREMENTS_HOWTO.md).

| Software | Needed for |
|---|---|
| Python of CA (see [Getting Started](tutorial/docs/getting-started.md)), with `libcellml` and `sympy` | Generation |
| C++17 compiler | All C++ models |
| SUNDIALS (CVODES), version 7 or later, serial | `solver: CVODE`, and fully 0D models with an explicit solver |
| PETSc | `solver: PETSC` |
| MPI (Open MPI) | Coupled models, and PETSc |
| nlohmann-json | The coupler (coupled models) |
| Python with `numpy`, `scipy`, `pandas`, `matplotlib` and `mpi4py` | The 1D solver (coupled models) |
| The 1D solver, [`py-heterodim-hemo-solver`](https://github.com/beatriceghitti/py-heterodim-hemo-solver/tree/devel_coupler_mpi), branch `devel_coupler_mpi` | Coupled models |

**One MPI for all the programs.** A coupled simulation is one MPI job. `mpirun`, the coupler, `main0d`, PETSc (if used) and `mpi4py` must all use the same MPI installation. Otherwise the job hangs or stops at start-up. On a cluster, load the same MPI module (e.g., `module load mpi/openmpi-x86_64` on the ABI HPC) before building and before every run. Build `mpi4py` from source against that MPI. `src/coupler/launch_coupled_mpi.bash` checks this before every coupled run.

**Where the libraries are.** The Makefiles take the installation folders from the variables `SUNDIALS_DIR`, `NLOHMANN_JSON_DIR`, `PETSC_DIR` and `PETSC_ARCH`. Set each one in the environment (e.g. `export PETSC_DIR=/path/to/petsc-install` in `~/.bashrc`, or a module on a cluster), or change its default in the Makefile templates (`src/makefiles_cpp/`, `src/coupler/MakefileCoupler`). By default, SUNDIALS and nlohmann-json are taken from Spack, and PETSc from `$HOME/petsc-install`. Every build prints the folders it uses.

## User inputs

These keys of `[file_prefix]_user_inputs.yaml` are specific to C++ models; the other keys are as for the other model types (e.g., CellML). The paths (`cpp_results_dir`, `cpp_generated_models_dir`, `solver_1d_path`, `model_1d_config_path`, `init_state_path`) can be absolute, or relative to the user inputs file.

| Key | Models | Meaning |
|---|---|---|
| `model_type` | all | `cpp` |
| `solver` | all | ODE solver of the 0D model: `CVODE` or `PETSC`. Fully 0D models can also use the explicit `explEul`, `Heun`, `midpoint` or `RK4`. |
| `solver_info: MaximumStep` | all | Maximum time step of the 0D solver [s]. In a coupled model, it sets also the largest coupling time step. |
| `solver_info: MaximumNumberOfSteps` | all | Maximum number of internal steps of the 0D solver in one call. |
| `solver_info: petsc_solver` | all | If `solver: PETSC`, set the PETSc scheme: `BDF1`, `CN` or `BDF2` (default). |
| `dt` | all | Output time step [s]. |
| `pre_time`, `sim_time` | all | The model runs from 0 to `pre_time + sim_time`, and its results are saved from `pre_time`. Both must be multiples of `dt`. |
| `cpp_results_dir` | all | Results folder. Default: `simulation_outputs_cpp` next to `generated_models_dir`. |
| `couple_to_1d` | coupled | `True`. |
| `cpp_generated_models_dir` | coupled | Folder of the generated C++ files. Default: `[generated_models_dir]/[file_prefix]_cpp`. |
| `create_main_0d` | coupled | `True` (default): write `main0d.cpp`, the main program of the 0D solver. `False` skips it, e.g., for a main program written by hand; the folder then cannot be built as generated. Fully 0D models do not use it: their main program is always in `[file_prefix].cc`. |
| `solver_1d_type` | coupled | `py`, the Python 1D solver. A C++ 1D solver (`cpp`) is not implemented. |
| `solver_1d_path` | coupled | Path of `run1DBFmodel.py` in `codes-1d-0d-varyng-params-tube-laws-CAcoupler` of the 1D solver (absolute, or relative to the user inputs file). |
| `generate_1d` | coupled | `True`: write the 1D input files. |
| `model_1d_config_path` | coupled | Path of the `input.ini` file of the 1D solver, e.g. `files_1d/[file_prefix]/run000/input.ini`. The 1D input files are written in its folder. |
| `inflow_func_1d` | coupled | Built-in inflow function of the 1D solver, if a time-dependent `inlet_flow` module feeds a 1D vessel. |
| `init_state_path` | coupled | Folder of the results of a fully 0D run, whose last output row gives the initial state (absolute, or relative to the user inputs file). `None`: start from the initial values of the parameters file. By default, the generator derives it from the equivalent fully 0D model, whose file prefix has `hybrid` replaced by `0d`. |

Generation is run as for the other model types: `./run_autogeneration.sh` in `user_run_files`, or `src/scripts/script_generate_with_new_architecture.py`. The tutorial page [Model Generation and Simulation](tutorial/docs/model-generation-simulation.md) gives more on these inputs.

## Fully 0D C++ models

1. **Generate** the model with `model_type: cpp` and `couple_to_1d: False`. The C++ files are written in `[generated_models_dir]/[file_prefix]/`, next to the CellML files:
    - `[file_prefix].cc` and `[file_prefix].h`: the model, the ODE solver and the main program;
    - `Makefile` and `runCVODE.bash` (CVODE and explicit solvers), or `MakefilePETSC` and `runPETSC.bash` (PETSc).
2. **Build and run** from that folder with `./runCVODE.bash` or `./runPETSC.bash`. The script builds the model, runs it (with PETSc, through `mpirun -np 1`), and prints `SUCCESS` or `FAILED`.
3. **Results** are written in `[cpp_results_dir]/[file_prefix]/`, one row per output time from `pre_time`:
    - `sol0D_states.txt`: the states;
    - `sol0D_variables.txt`: the variables.

   Their header gives the column index, the name (`module/variable`) and the units of each column.
4. **Plot** the results with `src/utilities/plot_simulation_results.py`, described in [Plotting the Results of C++ Models](tutorial/docs/model-generation-simulation.md#plotting-the-results-of-c-models).

## Coupled 1D–0D models

### Defining the model

A coupled model has one vessel array and one parameters file, as a fully 0D model:

- **1D vessels.** A 1D vessel is a row of the vessel array with `vessel_type: FV1D_vessel` and `BC_type: nn`.
- **Parameters of a 1D vessel**, in SI units in the parameters file:
  - length `l_[vessel]`;
  - radius `r_0_[vessel]`, or `rProx_0_[vessel]` and `rDist_0_[vessel]` for a tapered vessel;
  - Young's modulus `E_[vessel]` and wall thickness `h_0_[vessel]`, or those of its `K_tube_[vessel]` module;
  - reference pressure `u_0_[vessel]` and external pressure `u_ext_[vessel]`.
- **Artery or vein.** The 1D generator decides from the vessel name:
  - an artery: a name starting with `A_`, or containing `art` or `aort`;
  - a vein: a name starting with `V_`, or containing `ven` or `vein`.

  For any other name, set the type by hand after generation (last column of the vess file: 1 for an artery, 0 for a vein). Otherwise the 1D solver stops.
- **Terminals with a proximal resistance** (`vp_R1CR2_wCont`, `vp_R1CR2_wI`, `vp_ZCIR_wCont`). When one of these is coupled to a 1D vessel, the 1D solver applies the proximal resistance (`R_T1` or `Zc`) at the vessel end. In a fully 0D model, the proximal resistance is not applied.

At generation, the parser:

- splits the global vessel array into a 0D and a 1D vessel array;
- finds the 1D–0D connections, and writes them in the connections file `[file_prefix]_coupler1d0d.json`. A connection is a node where one or more 1D vessel ends meet one port of a 0D module;
- selects the variables each connection exchanges, from the ports of the 0D module, and fills in the parameters of the 0D model that the 1D solver sets;
- replaces the boundary modules at 1D vessels (`inlet_flow`, `inlet_pressure`, `outlet_pressure`, `outlet_flow`) with boundary conditions of the 1D solver, whose values are written in `input.ini`;
- connects a volume sum that includes 1D vessels to a module `volume_sum_1D`. Its value, the total volume of the 1D network, is sent by the 1D solver at every coupling time step. This is a global connection.

Not every configuration can be coupled. For example, a 0D module that sends a pressure at two ports on 1D vessels, depending on the flows at both, cannot be coupled. The generator then stops with an error. The modules `split_to1d` and `merge_from1d` take two 1D vessels on one side. `src/utilities/check_coupling_modules.py` checks the module library for 0D modules that cannot be coupled to 1D vessels at some of their ports (see [Other Useful Scripts](tutorial/docs/other-features.md)).

### Generated files

In `cpp_generated_models_dir` (the C++ folder):

| File | Contents |
|---|---|
| `model0d.cc`, `model0d.h` | The 0D model, its ODE solver, and the coupling functions. |
| `main0d.cpp` | The main program of the 0D solver (`create_main_0d: True`). |
| `Makefile` or `MakefilePETSC` | Builds `main0d` with `mpic++`/`mpicxx`. |
| `coupler_mpi_common.h` | The definitions shared by the coupler and the 0D solver: message tags, protocol version, time tolerance and rounding. It is a copy of `src/coupler/coupler_mpi_common.h`. |
| `[file_prefix]_coupler1d0d.json` | The 1D–0D connections, read by the coupler and the 0D solver. |
| `coupler_config.json` | The configuration of the coupled simulation (below). |
| `run_coupler1d0d.bash` | Builds `main0d` and the coupler, and runs the coupled simulation. |

In the folder of `model_1d_config_path` (the 1D run folder, `generate_1d: True`):

| File | Contents |
|---|---|
| `input.ini` | The configuration of the 1D solver, with `couple_to_0d: True`. |
| `input_files/vess_[file_prefix].txt`, `nodes_[file_prefix].txt`, `names_[file_prefix].csv` | The 1D network. Nodes of type `999` are coupled with the 0D model. |
| `input_files/[file_prefix]_coupler1d0d.json` | A copy of the connections file. The 1D solver checks it against the coupler's at start-up. |

`coupler_config.json`:

| Key | Meaning |
|---|---|
| `inputFold`, `networkName` | The C++ folder and the file prefix (the connections file is `[inputFold][networkName]_coupler1d0d.json`). |
| `ODEsolver`, `PETSc_solver` | The ODE solver of the 0D model, and the PETSc scheme. |
| `T0` | The cardiac period, the parameter `T` of the model. |
| `pre_time`, `sim_time` | The time window. |
| `solver0d_path` | The path to `main0d`. |
| `python_path` | The path to the Python that runs the 1D solver. By default, the Python of the OpenCOR used for the generation. Change it to use another Python, e.g., a conda environment. |
| `solver1d_path` | The path to `run1DBFmodel.py`. |
| `initFile_sim1d_path` | The path to the file `input.ini` for the run of the 1D solver. |
| `initStatePath` | The folder of the initial state, or `None`. |

### Running

```bash
cd [cpp_generated_models_dir]
./run_coupler1d0d.bash
```

The script:

1. builds `main0d` from scratch (`make clean`, then `make`, with `Makefile` or `MakefilePETSC`);
2. builds the coupler in `src/coupler/` (`make -f MakefileCoupler`), only if needed (see "When the coupler is rebuilt" below);
3. runs `src/coupler/launch_coupled_mpi.bash coupler_config.json`.

`launch_coupled_mpi.bash` reads the configuration file. It then checks that the coupler and `main0d` were built from the current sources and that all the programs use the same MPI. Finally, it starts the three programs as one MPMD (Multiple Program, Multiple Data) MPI job, with one rank each:

```bash
mpirun -np 1 coupler coupler_config.json \
     : -np 1 main0d -coupled 1 -ODEsolver ... -T0 ... -preTime ... -simTime ... -networkName ... -initStatePath ... \
     : -np 1 <python> -u run1DBFmodel.py --coupled --initFile input.ini --ODEsolver ... --T0 ... --preTime ... --simTime ... --initStatePath ...
```

- **When the coupler is rebuilt.** All the models share the coupler in `src/coupler/`. `make` rebuilds it only when needed, without `make clean`:
  - `make` rebuilds a file when a file it depends on is newer. The coupler depends on its object files. Each object file depends on its source file, on the headers it includes (listed by the compiler in the `.d` files), and on `src/coupler/.build_id`.
  - `.build_id` records what the coupler is built with: the MPI compiler wrapper and its compile line, the `mpirun` version, `NLOHMANN_JSON_DIR` and the compiler flags. At every build, `MakefileCoupler` rewrites this file only if one of them has changed. So the coupler is rebuilt when you load another MPI module, build from another machine that shares the folder, or upgrade MPI.
  - The run script builds through `flock`, so runs started at the same time build the coupler one at a time, and do not delete it under each other.
  - To force a rebuild: `cd src/coupler && make -f MakefileCoupler clean && make -f MakefileCoupler`.
- **MPI slots.** The job needs three MPI slots. With fewer cores or slots, append `--oversubscribe` (Open MPI) to the `launch_coupled_mpi.bash` line of `run_coupler1d0d.bash`: arguments after the configuration file are passed to `mpirun`.
- **Environment variables** of `launch_coupled_mpi.bash`:
  - `MPIRUN`: the MPI launcher;
  - `COUPLER`: the coupler executable;
  - `PYTHON_CFG`: the Python that reads the configuration file;
  - `SKIP_MPI_CHECK`.
- **Running in the background.** `run_coupler1d0d.bash` has commented lines that write a log file or run the job in the background.
- **Initial state.** With `initStatePath`, both solvers start from the last output row of a fully 0D run of the same model:
  - the 0D model takes its states from that row;
  - each 1D vessel takes the flow and the pressure of the 0D module with the same name, uniform along the vessel.

  Run the fully 0D model first. A closed-loop model started from the initial values of the parameters file can fail in the start-up transient.

**Results:**

- **0D**, in `[cpp_results_dir]/[file_prefix]/`:
  - `sol0D_states.txt` and `sol0D_variables.txt`, as for a fully 0D model;
  - `sol0D_coupling.txt`: the 0D blood volume and the volume moved through each connection since the start (for diagnostic purposes).
- **1D**, in `res/` of the 1D run folder, in CGS units:
  - `sol1D_vess[ID]_[name].txt`: flow, pressure and area at the inlet, midpoint and outlet of each vessel, and their integral averages over the vessel;
  - `coupling_volumes.txt`: the volume checks of the 1D side (for diagnostic purposes).
- **Scripts** in `src/utilities/`, described in the tutorial ([Plotting the Results of C++ Models](tutorial/docs/model-generation-simulation.md#plotting-the-results-of-c-models), [Other Useful Scripts](tutorial/docs/other-features.md)):
  - `plot_simulation_results.py` plots a hybrid model, alone or against its fully 0D model (and/or against its fully 1D model, if open-loop network);
  - `plot_coupling_volume_checks.py` plots the mass conservation checks;
  - `make_fully_1d_reference.py` writes the fully 1D counterpart of an open-loop hybrid model, which `plot_simulation_results.py` can plot as a reference.

## Changing or moving a generated model

- **Parameters and user inputs.** The generated files hold the values of the parameters and of the user inputs at generation:
  - the parameter values are compiled into the 0D model (`[file_prefix].cc` or `model0d.cc`);
  - the parameters of the 1D vessels are written into the 1D input files (`vess_[file_prefix].txt`, `input.ini`).

  After a change of the parameters file, of the vessel array or of the user inputs, generate the model again. The run scripts then rebuild the executables. If a coupled model starts from a fully 0D run (`init_state_path`), also generate and run the fully 0D model again, so that the initial state corresponds to the new parameters.
- **Absolute paths.** The generated files contain absolute paths:
  - `coupler_config.json`: all its paths;
  - `run_coupler1d0d.bash`: the folder of the coupler (`FOLDERcoupler`);
  - `input.ini`: the 1D run folder (`testFold`);
  - the executables (`main0d`, and that of a fully 0D model): the results folder, compiled in.

  After moving CA, the 1D solver or the folders of a model, or to run a model on another machine (e.g., a model generated on a laptop and run on a cluster), generate the model again where it runs.
- **Numerical settings of the 1D solver.** No user input sets them. The generator writes them into `input.ini`:
  - `FVord` (`[numerics]`): the order of the finite-volume scheme, `1` with PETSc `BDF1` and `2` otherwise, so that it is not higher than the order of the ODE solver of the 0D model;
  - `CFL` (`[numerics]`): the CFL number, `0.9`;
  - `dxMax` (`[discretization]`): the largest cell size, `1.0` cm.

  To change them, edit `input.ini` after generation. Generating the model again with `generate_1d: True` overwrites `input.ini`. With `generate_1d: False`, the generator keeps the 1D input files as they are, with these edits, but does not update them either (e.g., after a change of the parameters).

## How the coupling works

The three programs have separate roles:

- **The coupler** (`src/coupler/coupler.cpp`) reads `coupler_config.json` and the connections file. At start-up, it sends the coupling set-up to both solvers. It then relays every message between them, and checks the times and values it relays. It computes nothing from the coupled values.
- **The 0D solver** (`main0d`) integrates the 0D model. At each 1D–0D connection, a variable of the 0D model is external: the flow or the pressure computed by the 1D solver. The 0D solver knows nothing of the 1D model.
- **The 1D solver** (`run1DBFmodel.py --coupled`) integrates the 1D network, and makes all the coupling computations. At each coupled node, it solves the boundary problem between the 1D vessel ends and the values sent by the 0D model. It knows nothing of the 0D equations or of the ODE solver.

**Start-up.** The coupler sends both solvers a handshake:

- the numbers of connections: in total, global (e.g., volume sum) and one-to-one;
- the cardiac period, `pre_time` and `sim_time`;
- the time tolerance, and the save and end times;
- the PETSc scheme (if applicable, `None` otherwise);
- the protocol version.

It then sends the table of the connections. Each solver checks these against its own files. On a mismatch (e.g., files from different generations or a coupler built from other sources), it stops the whole job with a message saying what to regenerate or rebuild.

**Each coupling time step**, from $t^n$ to $t^{n+1}$:

1. **Time step.** The 0D solver proposes its step (`MaximumStep`). The 1D solver takes the smaller of this step and its own CFL time step (shortened to end at the next output time). Both solvers use the step agreed.
2. **Queries.** The 0D solver integrates from $t^n$ to $t^{n+1}$, with CVODE (stop time $t^{n+1}$) or with one PETSc step. Every evaluation of its right-hand side is a query to the 1D solver: every internal step, every Newton iteration, and every column of the finite-difference Jacobian.
    - The 0D solver sends the time $t$ and, for each connection, the values of its port.
    - The 1D solver solves the boundary problem of each connection, with the state of the vessel ends at $t$, and returns a flow or a pressure.
    - The 1D solution itself is not changed by the queries.
3. **Flux accumulators.** For each connection k, the 0D model integrates an extra state $M_k$: the volume moved through the connection. Its rate is the same flow that the volume equations of the 0D module use. At the end of the step, the 0D solver sends the increment $\Delta M_k$.
4. **1D update.** The 1D solver builds the boundary state of each coupled vessel end from the mean flow $\Delta M_k / \Delta t$. It imposes $\Delta M_k$ exactly as the volume through the boundary face to ensure mass conservation at each 1D-0D coupled interface, and updates its vessels.

   So, at every connection and every step, the volume that leaves the 0D model equals the volume that enters the 1D network, to round-off. This holds for every ODE solver of a coupled model.
5. **Global connections.** If a volume sum includes 1D vessels, the 1D solver sends the total volume of the 1D network.

**What a connection exchanges.** This depends on the port of the 0D module at the node:

| 0D module at the node | 0D solver sends | 1D boundary problem | 1D solver returns |
|---|---|---|---|
| Receives a flow. Its pressure is sent through a resistance, or depends affinely on the received flow. | Its pressure $P^{0D}$ and the resistance $R \geq 0$, so that $p = P^{0D} \pm R\cdot q$. | The flow through $R$ between $P^{0D}$ and the vessel end, or an imposed pressure if $R = 0$. | Flow |
| Receives a pressure, with one 1D vessel at the node. | Its flow $Q^{0D}$. | An imposed flow. | Pressure |
| Receives a pressure, with two or more 1D vessels at the node. | Its flow $Q^{0D}$. | A junction of the 1D vessel ends with the 0D flow. | Pressure |

- **Pressure-receiving modules whose flow depends affinely on the received pressure** are exchanged as flow-receiving ones (first row).
- **Total pressure.** With `couplePtot_0d: 1` in `input.ini`, the pressure imposed or returned at a single vessel end without a resistance ($R = 0$, or the second row) is the total pressure $p + 0.5\rho u^2$. The default is `couplePtot_0d: 0` and uses the static pressure $p$. At a junction of several vessels, `couplePtot` sets it (default is 1), as at the fully 1D junctions.
- **Units.** The 0D model uses SI units, and the 1D solver uses CGS units. The 1D solver converts the values.

**ODE solvers.** A coupled model must use CVODE or PETSc (`BDF1`, `CN` or `BDF2`). The generator, the coupler and the 1D solver refuse the explicit solvers: the 0D parts of a coupled model are stiff, and an explicit method whose step is the coupling time step can be unstable in general. `BDF2` is the default PETSc scheme because it damps the stiff modes of the 0D model, which `CN` does not. The CVODE tolerances are set in the generator (`REL_TOL`, `ABS_TOL` in `src/generators/CVSCppGenerator.py`).

**Time synchronisation and errors.**

- The coupler and both solvers round times to one time tolerance (`COUPLING_TOL_TIME` in `coupler_mpi_common.h`), with the same rounding function.
- The coupler checks that:
  - the two solvers are at the same time;
  - every query time is within the coupling time step;
  - the 0D solver reaches the end of the step;
  - every relayed value is finite.
- An error in any of the three programs stops the whole MPI job, with the message of the program that failed. The other programs do not wait for it.

**Volume checks.** `sol0D_coupling.txt` and `coupling_volumes.txt` give four checks, which `plot_coupling_volume_checks.py` plots:

1. per connection, the volume received by the 1D vessels against $M_k$;
2. the volume balance of the 1D network;
3. the volume of the 0D model plus the volumes moved through the connections;
4. the total blood volume, constant for a closed-loop model.

The balance of the 1D network (check 2) is exact apart from the 1D junctions of the 1D solver. These conserve mass only to the accuracy of their numerical method, and the residual of check 2 measures that leak.

## Current limitations

- **The 1D network of a coupled model** cannot contain 0D elements of the 1D solver (RCR terminals, 0D sinks or sources, arterio-venous vascular beds), and cannot have gravity. Model these 0D parts in the 0D model.
- **One value per boundary constant.** The 1D solver takes one value of each boundary constant (`Qin`, `Pin`, `Pout`, `Qout`) for the whole network. If the boundary modules of one kind have different values, the first one is used, with a warning.
- **Pressure sent to two 1D vessels.** A 0D module that sends a pressure to two or more 1D vessels, depending on the flows of all of them, is not implemented: the generator stops with an error.
- **Explicit ODE solvers** are available for fully 0D models only.
- **Artery or vein type.** The type of a 1D vessel comes from its name only.
- **Parallelism.** The coupler and the two solvers each run on one MPI rank.
- **Parameter identification and sensitivity analysis** are currently not available for C++ models, fully 0D or coupled: they run the CellML or Python models only.
- **C++ 1D solver.** `solver_1d_type: cpp` is not implemented.

## Tests

*To be completed.*

# License
circulatory_autogen is fully open source and distributed under the very permissive Apache License 2.0. See LICENSE for more information.
