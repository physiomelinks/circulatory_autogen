# Overview

[![Tests](https://github.com/FinbarArgus/circulatory_autogen/workflows/Tests/badge.svg)](https://github.com/FinbarArgus/circulatory_autogen/actions/workflows/tests.yml)

This project allows the generation and calibration of cellml (and soon to be more) circulatory system models from an array of module/vessel names and connections.

> **Note:** Test results and pass percentage are displayed in the [GitHub Actions workflow summary](https://github.com/FinbarArgus/circulatory_autogen/actions/workflows/tests.yml). The badge above shows the overall test status (passing/failing). 

# Tutorial

Follow the instructions in the tutorial to run the project: https://physiomelinks.github.io/circulatory_autogen/

# AI-generated interactive tutorial

BETA MODE: This AI-generated tutorial can be used to further understand the code base: https://deepwiki.com/FinbarArgus/circulatory_autogen/1-overview

# C++ models and coupled 1D–0D models

> **Note:** this section documents the branch [`devel_1d0dcoupler_mpi`](https://github.com/beatriceghitti/circulatory_autogen/tree/devel_1d0dcoupler_mpi) of a fork of Circulatory Autogen (CA). This branch will be merged with the official [circulatory_autogen release](https://github.com/physiomelinks/circulatory_autogen/tree/release/0.8.0) and this section will be integrated with the existing documentation (main / tutorial) later [TO UPDATE].

With `model_type: cpp`, CA generates a C++ version of a model, which runs without OpenCOR:

- **Fully 0D model.** One C++ program integrates the 0D model, which is the CellML model translated into C++ by libCellML. It can use CVODE (SUNDIALS), PETSc or an explicit method.
- **Coupled 1D–0D model (hybrid model).** Some vessels of the vessel array are 1D vessels, and the other modules form the 0D model. The 1D network is simulated by the Python 1D blood flow solver [`py-heterodim-hemo-solver`](https://github.com/ABI-Animus-Laboratory/py-heterodim-hemo-solver/tree/devel_coupler_mpi), folder `codes-1d-0d-varyng-params-tube-laws-CAcoupler`. The 0D model is simulated by a generated C++ program, the 0D solver `main0d`. A C++ coupler orchestrates the 1D-0D coupling and relays the messages between the two solvers. The three programs run together as one MPI job.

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
| The 1D solver, [`py-heterodim-hemo-solver`](https://github.com/ABI-Animus-Laboratory/py-heterodim-hemo-solver/tree/devel_coupler_mpi), branch `devel_coupler_mpi` | Coupled models |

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

  For any other name, the generator warns and writes -1 in the last column of the vess file. The 1D solver then takes the vessel as an artery, with a warning. For a vein, set 0 there by hand after generation.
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

The folder [`resources/coupler`](resources/coupler) contains test models for the generation and the simulation of coupled 1D–0D models, and for their comparison with their fully 0D and fully 1D counterparts. Each test is a folder named after its file prefix, and contains only input files:

- **Fully 0D and hybrid models:** the user inputs file `[file_prefix]_user_inputs.yaml`, and the vessel array and the parameters file in `input_files/`. `aortic_bif_0d`, `aortic_bif_0d_nonlinear` and `cvs_model_0d` have two user inputs files: `[file_prefix]_cpp_user_inputs.yaml` for the C++ model, and `[file_prefix]_user_inputs.yaml` for the CellML model (`model_type: cellml_only`). A single `[file_prefix]_user_inputs.yaml` can be modified in place for generating a CellML or C++ model.
- **Fully 1D models:** the configuration file of the 1D solver, `run000/input.ini`, and the 1D input files in `run000/input_files/`.

**Important notes:**

- **These are tests of the coupling.** They check the generation of coupled models, the coupled runs, the mass conservation at the 1D–0D connections, and the agreement with the fully 0D and fully 1D counterparts. They are simplified models, not always fully physiological.
- **Set `solver_1d_path` in every hybrid model.** In the user inputs files of the hybrid models, `solver_1d_path` is a placeholder: `<path_to_py-heterodim-hemo-solver>/codes-1d-0d-varyng-params-tube-laws-CAcoupler/run1DBFmodel.py`. Replace it with the path of `run1DBFmodel.py` in your clone of the 1D solver, absolute or relative to the user inputs file. Otherwise, the generation stops with an error.
- **Each test has its own user inputs file**, which replaces `user_run_files/user_inputs.yaml`. Set `user_inputs_path_override` in `user_run_files/user_inputs.yaml` to the absolute path of the user inputs file of the test. All the inputs then come from that file, and its relative paths are relative to its folder.
- **A comparison needs the same parameters.** Compare a fully 0D, a hybrid and a fully 1D model of the same network only if they have the same parameters (geometry, wall and blood properties, terminals, inflow), and compare periodic cycles of the runs (`plot_simulation_results.py` plots the last cycles of each run by default). The table [Counterparts](#counterparts) lists the counterparts in `resources/coupler`, and what differs between them. After you change a parameter of a model, change it in its counterparts too, and generate them again. In a fully 1D model, also check the values of `input.ini` that are not parameters of the 0D model. For example, the outlet pressure `Pout` of its RCR terminals must equal the outlet pressure `u_out` of the 0D terminals: a difference shifts all the pressures.
- **The 1D vessels are elastic.** The 1D solver has no wall viscosity: the only dissipation in the 1D vessels is the friction of the blood. The 0D vessels with a `material_prop_visco_const` module are viscoelastic. So a hybrid model differs from a viscoelastic fully 0D counterpart in the walls of the vessels that are 1D in the hybrid model. In the 1D vessels, expect high-frequency oscillations and steeper wave fronts, which the viscoelastic walls of the 0D vessels damp. For a comparison with the same wall model, use the elastic fully 0D models (`adan56_0d_elastic`, `aortic_bif_0d_nonlinear_elastic`).
- **More fully 1D tests** are in the folder [`resources/runs`](https://github.com/ABI-Animus-Laboratory/py-heterodim-hemo-solver/tree/devel_coupler_mpi/resources/runs) of the 1D solver (see its section [Test cases](https://github.com/ABI-Animus-Laboratory/py-heterodim-hemo-solver/tree/devel_coupler_mpi#test-cases)). They run the 1D solver alone.

### Running a test

1. **Hybrid model:** set `solver_1d_path` in its user inputs file.
2. **User inputs:** in `user_run_files/user_inputs.yaml`, set `user_inputs_path_override` to the user inputs file of the test, e.g., `/path/to/circulatory_autogen/resources/coupler/cvs_model_hybrid/cvs_model_hybrid_user_inputs.yaml`.
3. **Generation:** `cd user_run_files && ./run_autogeneration.sh`. Generate one model at a time: two generations running at the same time can fail.
4. **Run:**
    - fully 0D model: `./runCVODE.bash`, or `./runPETSC.bash` with `solver: PETSC`, in `resources/coupler/[file_prefix]/generated_models/[file_prefix]/`;
    - hybrid model: `./run_coupler1d0d.bash` in `resources/coupler/[file_prefix]/generated_models/[file_prefix]_cpp/`;
    - fully 1D model: from the CA folder, as `testFold` in its `input.ini` is relative to the CA folder:

      ```bash
      python <path_to_py-heterodim-hemo-solver>/codes-1d-0d-varyng-params-tube-laws-CAcoupler/run1DBFmodel.py \
          --initFile resources/coupler/aortic_bif_1d/run000/input.ini
      ```

   **Run the fully 0D counterpart first** for the hybrid models `cvs_model_hybrid` and `adan56_hybrid*`. Their `init_state_path` is the results folder of their fully 0D counterpart, e.g., `../cvs_model_0d/simulation_outputs_cpp/cvs_model_0d/`, and they start from its last output row. By default, the `aortic_bif_hybrid*` models start from the initial values of their parameters files (`init_state_path: None`), as they are simple bifurcation models converging in a few cardiac cycles, but an `init_state_path` can be provided for these models too.
5. **Plots**, from the CA folder:

    ```bash
    # hybrid model and its fully 0D counterpart
    python src/utilities/plot_simulation_results.py --mode compare \
        --inputs-0d resources/coupler/cvs_model_0d/cvs_model_0d_cpp_user_inputs.yaml \
        --inputs-hybrid resources/coupler/cvs_model_hybrid/cvs_model_hybrid_user_inputs.yaml
    # hybrid model and its fully 1D counterpart
    python src/utilities/plot_simulation_results.py --mode hybrid \
        --inputs-hybrid resources/coupler/aortic_bif_hybrid_v3/aortic_bif_hybrid_v3_user_inputs.yaml \
        --reference-1d resources/coupler/aortic_bif_1d/run000
    # mass conservation checks of a hybrid model
    python src/utilities/plot_coupling_volume_checks.py \
        resources/coupler/aortic_bif_hybrid_v3/files_1d/run000/res \
        resources/coupler/aortic_bif_hybrid_v3/simulation_outputs_cpp/aortic_bif_hybrid_v3 --T0 1.1
    ```

   Give the fully 1D counterpart with `--reference-1d`: the names of the fully 1D tests do not follow the rule of `--reference-1d auto` (file prefix with `hybrid` replaced by `1d`).

**Outputs.** The generation and the runs write in the folder of the test:

- `generated_models/`: the generated files;
- `simulation_outputs_cpp/[file_prefix]/`: the results of the 0D model;
- `files_1d/run000/` (hybrid model): the 1D input files, and the 1D results in `res/`;
- `run000/res/` (fully 1D model): the 1D results.

They are not part of the tests: do not commit them.

### Test models

**Aortic bifurcation** (`aortic_bif_*`). A parent vessel and two daughter vessels: the aortic bifurcation of Xiao et al. (2014) and Boileau et al. (2015). Open loop, with the inflow `inflow_aorticbif` prescribed at the inlet of the parent vessel. In the hybrid models, a volume sum includes the 1D vessels (global connection). Note: the 1D vessels `parent`, `daughter_1` and `daughter_2` have no artery or vein type in their names; the generator warns, and the 1D solver takes them as arteries.

| Test | Model | Contents |
|---|---|---|
| `aortic_bif_0d` | fully 0D | Linear 0D vessels (`split_junction` `vv`, `arterial` `pv`), `terminal` `pp` terminals. |
| `aortic_bif_0d_nonlinear` | fully 0D | Nonlinear viscoelastic 0D vessels (`vv_nonlinear_visco`, `pv_nonlinear_visco`, `material_prop_visco_const`). |
| `aortic_bif_0d_nonlinear_elastic` | fully 0D | Nonlinear elastic 0D vessels (`vv_nonlinear`, `pv_nonlinear`, `material_prop_const`), `pp_R1CR2_wCont` terminals. |
| `aortic_bif_hybrid_v1` | hybrid | The three vessels 1D, with `pp_R1CR2_wCont` terminals. |
| `aortic_bif_hybrid_v2` | hybrid | The three vessels 1D, with 0D vessels (`arterial_simple_novisco` `pp`) as terminals. |
| `aortic_bif_hybrid_v3` | hybrid | The three vessels 1D, with `vp_R1CR2_wCont` terminals: the 1D solver applies their proximal resistance at the vessel ends. |
| `aortic_bif_hybrid_config2` | hybrid | Parent vessel and `daughter_1` 1D, `daughter_2` 0D: a junction of two 1D vessels with a 0D vessel. |
| `aortic_bif_hybrid_config3` | hybrid | Parent vessel 0D (`split_junction` `vv_nonlinear`), daughter vessels 1D: a 0D module at a node with two 1D vessels. |
| `aortic_bif_hybrid_split_to1d` | hybrid | A `split_to1d` module feeds the two 1D daughter vessels. |
| `aortic_bif_hybrid_split_merge_from1d` | hybrid | 1D vessel, `split_to1d` module, two 1D vessels, `merge_from1d` module, 1D vessel, 0D terminal. PETSc (`BDF2`). |
| `aortic_bif_1d` | fully 1D | The three vessels 1D, with RCR terminals of the 1D solver. Made from `aortic_bif_hybrid_v3` by `src/utilities/make_fully_1d_reference.py`. |

**Closed-loop circulation** (`cvs_model_*`). A heart, the pulmonary circulation, 26 arterial vessels (ascending aorta, aortic arch and its branches, thoracic and abdominal aorta, common iliac arteries), 7 terminals (head, arms and legs: `vp_ZCIR_wCont`; trunk: `pp_R1ICR2I`), 7 venous compartments, the venae cavae, and the total blood volume.

| Test | Model | Contents |
|---|---|---|
| `cvs_model_0d` | fully 0D | The 26 arterial vessels are nonlinear viscoelastic 0D vessels. |
| `cvs_model_hybrid` | hybrid | The 26 arterial vessels 1D. The 0D heart feeds the 1D ascending aorta, and the total blood volume includes the 1D network (global connection). Starts from the results of `cvs_model_0d`. |

**ADAN56** (`adan56_*`). The 77 arterial vessels and 31 terminals of the ADAN56 benchmark network (Boileau et al. (2015)). Open loop, with the inflow `inflow_adan56` prescribed at the inlet of `aortic_arch_I`, except for the closed-loop models.

| Test | Model | Contents |
|---|---|---|
| `adan56_0d_elastic` | fully 0D | All the vessels are nonlinear elastic 0D vessels, with `pp_R1CR2_wCont` terminals. |
| `adan56_hybrid_terminals` | hybrid | All the vessels 1D, and the 31 terminals 0D (`pp_R1CR2_wCont`): 31 one-to-one connections. Starts from the results of `adan56_0d_elastic`. |
| `adan56_1d` | fully 1D | All the vessels 1D, with RCR terminals of the 1D solver (`R_T_frac: 0.2`). |
| `adan56_0d` | fully 0D | All the vessels are nonlinear viscoelastic 0D vessels, with `pp_R1ICR2I` terminals. |
| `adan56_hybrid` | hybrid | 38 vessels 1D: the aorta, the aortic arch and its branches up to the subclavian arteries (with the carotid and vertebral arteries), the renal and mesenteric arteries, and the iliac arteries. The other 39 vessels (the axillary, femoral, celiac and four posterior intercostal arteries, and the vessels downstream of them) are 0D, as in `adan56_0d`. Starts from the results of `adan56_0d`. |
| `adan56_0d_reduced` | fully 0D | `adan56_0d`, with each of the 9 0D regions of `adan56_hybrid` replaced by one `pp_R1ICR2I` module: same total resistance and compliance, with the proximal resistance and inertance fitted to the input impedance of the region. |
| `adan56_hybrid_reduced` | hybrid | `adan56_hybrid` with the same 9 lumped regions. Starts from the results of `adan56_0d_reduced`. |
| `adan56_0d_reduced_closedloop` | fully 0D | `adan56_0d_reduced` in a closed loop: heart, pulmonary circulation, 8 venous compartments and the venae cavae, calibrated to the flows and pressures of the open-loop model. |
| `adan56_hybrid_reduced_closedloop` | hybrid | `adan56_hybrid_reduced` in the same closed loop: the 0D heart feeds the 1D aortic arch. Starts from the results of `adan56_0d_reduced_closedloop`. |

**Note.** Most of the 0D/hybrid test models provided generate with CVODE solver (`solver: CVODE` in `[file_prefix]_user_inputs.yaml`). However, all models can also be generated and solved using PETSc, by switching to `solver: PETSC` and selecting the preferred PETSc method (`petsc_solver: BDF2` (recommended), `BDF1`, or `CN` in `solver_info`).

### Counterparts

| Hybrid model | Fully 0D counterpart | Fully 1D counterpart | Differences |
|---|---|---|---|
| `aortic_bif_hybrid_v1`, `aortic_bif_hybrid_v3` | `aortic_bif_0d_nonlinear_elastic` | `aortic_bif_1d` (of `aortic_bif_hybrid_v3`) | None: the models are elastic, with the same parameters. The terminals have the same resistances and compliance: `pp_R1CR2_wCont` in `aortic_bif_0d_nonlinear_elastic` and `aortic_bif_hybrid_v1`, `vp_R1CR2_wCont` in `aortic_bif_hybrid_v3` (the 1D solver applies their proximal resistance), and RCR terminals of the 1D solver in `aortic_bif_1d`. The initial volumes of the terminals of `aortic_bif_hybrid_v3` are different, which changes only the start of the run. |
| other `aortic_bif_hybrid*` | — | — | The `aortic_bif_0d*` models have the same parameters, but other 0D modules for the vessels or the terminals. Compare them with these hybrid models only qualitatively. |
| `cvs_model_hybrid` | `cvs_model_0d` | — | Viscoelastic 0D vessels in `cvs_model_0d`. The characteristic impedance `Zc` of the 6 `vp_ZCIR_wCont` terminals is 0 in `cvs_model_0d`, as a fully 0D model does not apply it, and that of the upstream 1D vessel in `cvs_model_hybrid`, where the 1D solver applies it. |
| `adan56_hybrid_terminals` | `adan56_0d_elastic` | `adan56_1d` | None: all three models are elastic, with the same parameters. `adan56_1d` has RCR terminals of the 1D solver, with the same resistances and compliances as the 0D terminals. |
| `adan56_hybrid`, `adan56_hybrid_reduced`, `adan56_hybrid_reduced_closedloop` | `adan56_0d`, `adan56_0d_reduced`, `adan56_0d_reduced_closedloop` | — | The 38 vessels that are 1D in the hybrid model are viscoelastic 0D vessels in the fully 0D model. The 12 terminals at the outlets of these vessels are `pp_R1CR2_wCont` in the hybrid model, and `pp_R1ICR2I` with a negligible inertance (`I_T1 = I_T2 = 1e-6` [Js2_per_m6]) in the fully 0D model. |

# License
circulatory_autogen is fully open source and distributed under the very permissive Apache License 2.0. See LICENSE for more information.
