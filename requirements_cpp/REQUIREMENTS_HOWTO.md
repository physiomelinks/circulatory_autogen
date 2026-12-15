# Requirements of the C++ models and of the coupled 1D–0D models

This file explains how to install what Circulatory Autogen (CA) needs to build and run C++ models (`model_type: cpp`), fully 0D or coupled with the Python 1D solver. Generation itself only needs the Python of CA (see the tutorial, Getting Started).

The commands are for Ubuntu (tested on Ubuntu 24.04), and for a cluster with environment modules. Paths such as `$HOME/petsc-install` are examples: use any folder.

## Contents

1. [What is needed](#1-what-is-needed)
2. [System packages](#2-system-packages)
3. [MPI](#3-mpi)
4. [Spack](#4-spack)
5. [SUNDIALS](#5-sundials)
6. [nlohmann-json](#6-nlohmann-json)
7. [PETSc](#7-petsc)
8. [Python of the 1D solver](#8-python-of-the-1d-solver)
9. [How the Makefiles find the libraries](#9-how-the-makefiles-find-the-libraries)
10. [Checks](#10-checks)

## 1. What is needed

| Software | Fully 0D, CVODE or explicit | Fully 0D, PETSc | Coupled, CVODE | Coupled, PETSc | Version tested |
|---|---|---|---|---|---|
| C++17 compiler (`g++`) | ✓ | ✓ | ✓ | ✓ | gcc 13.3 |
| SUNDIALS (CVODES), version 7 or later, serial | ✓ | | ✓ | | 7.3.0 |
| MPI (Open MPI) | | ✓ | ✓ | ✓ | 4.1.6 |
| PETSc, built with that MPI | | ✓ | | ✓ | 3.24.1 |
| nlohmann-json (for the coupler) | | | ✓ | ✓ | 3.11.3 |
| Python with `numpy`, `scipy`, `pandas`, `matplotlib`, and `mpi4py` built with that MPI | | | ✓ | ✓ | Python 3.12 (OpenCOR 0.8.3), mpi4py 4.1.1 |
| The 1D solver, [`py-heterodim-hemo-solver`](https://github.com/beatriceghitti/py-heterodim-hemo-solver/tree/devel_coupler_mpi) (branch `devel_coupler_mpi`) | | | ✓ | ✓ | |

The fully 0D models built with `Makefile` (CVODE and the explicit solvers) link SUNDIALS in both cases.

## 2. System packages

On Ubuntu:

```bash
sudo apt update
sudo apt install build-essential cmake gfortran git python3 python3-pip
```

On a cluster, these are usually available already, or as modules.

## 3. MPI

A coupled simulation is one MPI job with three programs: the coupler, the 0D solver `main0d`, and the 1D solver. All of the following must use **the same MPI installation**, with the same implementation, version and library file:

- `mpirun`;
- the MPI compiler wrappers (`mpic++`, `mpicxx`) that build the coupler and `main0d`;
- PETSc, if used;
- `mpi4py`, in the Python of the 1D solver.

With different MPIs, the job hangs or stops in `MPI_Init`, or each program starts its own job. If you change MPI, rebuild PETSc and `mpi4py` by hand. The run script of a coupled model rebuilds `main0d` at every run, and the coupler whenever it was built with another MPI (see "When the coupler is rebuilt" in the README).

**Ubuntu.** Install Open MPI:

```bash
sudo apt install openmpi-bin libopenmpi-dev
```

Do not also install a second MPI, e.g., the MPICH development package `libmpich-dev`. Otherwise `mpicc`, `mpicxx` and `mpirun` can come from different MPIs.

**Cluster.** Load the Open MPI module of the cluster before you build anything (PETSc, `mpi4py`, the coupler, `main0d`), and before every run. For example, on the ABI HPC:

```bash
module load mpi/openmpi-x86_64
```

- Load the same module in every shell and job script.
- Do not load a second MPI module, e.g., the MPICH module that CA's parallel parameter identification uses.

**Spack.** Do not let Spack build its own MPI for the libraries of CA: install SUNDIALS without MPI (`sundials~mpi`, section 5).

## 4. Spack

[Spack](https://spack.readthedocs.io/en/latest/getting_started.html) installs SUNDIALS and nlohmann-json in your home folder, without administrator rights. It is optional (sections 5 and 6 give the alternatives), but it is the default of the Makefiles.

```bash
# prerequisites on Ubuntu
sudo apt install bzip2 ca-certificates g++ gcc gfortran git gzip lsb-release patch python3 tar unzip xz-utils zstd
# Spack, e.g., in $HOME/spack
git clone -c feature.manyFiles=true --depth=2 https://github.com/spack/spack.git $HOME/spack
. $HOME/spack/share/spack/setup-env.sh
```

To have Spack in every shell, add the last line to `~/.bashrc` (or `~/.zshrc`).

## 5. SUNDIALS

CA needs SUNDIALS version 7 or later (the library `libsundials_core`), serial, i.e., without MPI. The SUNDIALS packages of some systems are older: e.g., `libsundials-dev` of Ubuntu 24.04 is version 6.4.1, which does not work.

**With Spack:**

```bash
spack install sundials~mpi
spack location -i sundials~mpi      # folder of the installation
```

**Without Spack:** build SUNDIALS from source with CMake, with MPI off, and install it in a folder of your choice (see the [SUNDIALS installation guide](https://sundials.readthedocs.io/en/latest/sundials/Install_link.html)).

The Makefiles find it through `SUNDIALS_DIR` (section 9). By default, this is the SUNDIALS of Spack. The executables store the folder of the SUNDIALS libraries, so no `LD_LIBRARY_PATH` is needed to run them.

## 6. nlohmann-json

A header-only JSON library, used by the coupler (coupled models only). Install it in one of these ways:

```bash
spack install nlohmann-json            # with Spack (the default of the coupler's Makefile)
sudo apt install nlohmann-json3-dev    # or the Ubuntu package (version 3.11.3 on Ubuntu 24.04): NLOHMANN_JSON_DIR=/usr
```

Alternatively, copy its `include/nlohmann/json.hpp` into a folder of your choice. The coupler's Makefile finds it through `NLOHMANN_JSON_DIR` (section 9).

## 7. PETSc

Needed only with `solver: PETSC`. Build PETSc from source with the MPI of section 3: its `configure` uses the MPI compiler wrappers (`mpicc`, `mpicxx`, `mpif90`) found in `PATH`. So, on a cluster, load the MPI module first.

```bash
git clone -b release https://gitlab.com/petsc/petsc.git $HOME/petsc
cd $HOME/petsc
git checkout v3.24.1          # or the latest release, see https://petsc.org/release/install/
./configure --prefix=$HOME/petsc-install --with-debugging=0 --with-shared-libraries=1 --with-fortran-bindings=0 \
    --download-fblaslapack --download-hdf5 --download-metis --download-parmetis --download-scalapack \
    --download-mumps --download-hypre --with-openmp=1
```

- **`--prefix`:** the installation folder. It must be different from the source folder.
- **`--with-fortran-bindings=0`:** skips the Fortran interfaces, which shortens the build.
- **The configure summary** must show the MPI of section 3, e.g. `MPI: Implementation: openmpi` and `OMPI_VERSION: 4.1.6`. Otherwise, fix `PATH` (or the loaded module) and configure again.

Then build, install and check PETSc. `configure` and `make` print the exact commands, with your folders, at the end of each step; they are of this form:

```bash
make PETSC_DIR=$HOME/petsc PETSC_ARCH=arch-linux-c-opt all
make PETSC_DIR=$HOME/petsc PETSC_ARCH=arch-linux-c-opt install
make PETSC_DIR=$HOME/petsc-install PETSC_ARCH="" check
```

The PETSc Makefiles find PETSc through `PETSC_DIR` and `PETSC_ARCH` (section 9):

- for an installation made with `make install`, as above, `PETSC_DIR` is the installation folder and `PETSC_ARCH` is empty;
- for a build used from the source folder, `PETSC_DIR` is the source folder and `PETSC_ARCH` its configuration (e.g. `arch-linux-c-opt`).

## 8. Python of the 1D solver

In a coupled run, the 1D solver runs with the Python given by `python_path` in `coupler_config.json`. By default, the generator writes the Python of the OpenCOR used for the generation. This Python needs `numpy`, `scipy`, `pandas`, `matplotlib` and `mpi4py`.

`mpi4py` must be built against the MPI of section 3. Build it from source, with that MPI available (on a cluster, the module loaded):

```bash
<python> -m pip install --no-binary=mpi4py --force-reinstall --no-cache-dir mpi4py
```

A Python that comes with its own `mpi4py`, such as OpenCOR's, needs this too: its `mpi4py` may have been built with another MPI.

**Another Python,** e.g., a conda environment:

```bash
conda create -n ca-1d python numpy scipy pandas matplotlib
conda activate ca-1d
pip install --no-binary=mpi4py mpi4py
which python                         # set python_path in coupler_config.json to this
```

Do **not** install `mpi4py` with conda (`conda install mpi4py`): conda then also installs its own MPI.

**The 1D solver.** Clone the repository [`py-heterodim-hemo-solver`](https://github.com/beatriceghitti/py-heterodim-hemo-solver/tree/devel_coupler_mpi), branch `devel_coupler_mpi` [CHANGE THIS]. Set `solver_1d_path` in the user inputs to its `codes-1d-0d-varyng-params-tube-laws-CAcoupler/run1DBFmodel.py`.

## 9. How the Makefiles find the libraries

| Variable | Library | Makefile templates | Default |
|---|---|---|---|
| `SUNDIALS_DIR` | SUNDIALS | `src/makefiles_cpp/cpp_0d/Makefile`, `src/makefiles_cpp/cpp_hybrid/Makefile` | `spack location -i sundials` |
| `NLOHMANN_JSON_DIR` | nlohmann-json | `src/coupler/MakefileCoupler` | `spack location -i nlohmann-json` |
| `PETSC_DIR`, `PETSC_ARCH` | PETSc | `src/makefiles_cpp/cpp_0d/MakefilePETSC`, `src/makefiles_cpp/cpp_hybrid/MakefilePETSC` | `$HOME/petsc-install`, empty |

Each variable can be set in two ways:

- **In the environment**, e.g., in `~/.bashrc`:

  ```bash
  export SUNDIALS_DIR=/path/to/sundials-install
  export NLOHMANN_JSON_DIR=/path/to/nlohmann-json-install
  export PETSC_DIR=/path/to/petsc-install
  ```

  A module on a cluster may set them too. The values of the environment are then used.
- **In the Makefile.** Change the default at the top of the Makefile templates, before generating a model; or change it in the Makefile of a generated model. For SUNDIALS and nlohmann-json, replace the Spack line with the path of the installation. If Spack has several builds of a library, you can instead give the one to use, e.g., `spack location -i sundials~mpi`.

A value given on the `make` command line is used in any case.

At every build, each Makefile prints the value it uses and where it comes from: `environment`, `file` (the Makefile, including its Spack default) or `command line`. It stops with an error if the folder does not contain the library.

The generator copies the Makefile templates into each generated model. A model generated before a change keeps its old Makefiles until it is generated again.

## 10. Checks

These must all report the same MPI (implementation and version):

```bash
mpirun --version
<python> -c "from mpi4py import MPI; print(MPI.Get_library_version())"
ldd <C++ folder of the model>/main0d | grep -i -E 'mpi|petsc'
```

The coupled run script, `src/coupler/launch_coupled_mpi.bash`, makes this check before every run. It covers `mpirun`, the coupler, `main0d`, the MPI that PETSc was built with, and `mpi4py`, and it compares the MPI library files that they load. It stops with an error if they differ; `SKIP_MPI_CHECK=1` skips the check.

To check that an executable finds SUNDIALS (with `LD_LIBRARY_PATH` empty):

```bash
ldd <C++ folder of the model>/main0d | grep sundials       # or the executable of a fully 0D model
```
