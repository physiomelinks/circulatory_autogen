# Compiler: MPI C++ wrapper, as the 0d solver communicates with the coupler through MPI.
# It must belong to the same MPI installation as the coupler, the mpi4py used by the 1d solver,
# and the mpirun used to launch the coupled run.
CXX = mpic++
# Compiler flags (add -g for debug, or -O2/-O3 for optimization, or -Wall for enabling warning messages)
CXXFLAGS = -Wall -O2 -std=c++17 $(INC_DIR)
# Skip the deprecated MPI C++ bindings (we use the C API; avoids header warnings)
CPPFLAGS = -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

# SUNDIALS (CVODES, version 7 or later, serial build): SUNDIALS_DIR is the folder of its installation, with include/ and
# lib/ (or lib64/). It can be given in two ways:
# - in the environment, e.g. 'export SUNDIALS_DIR=/path/to/sundials-install' (or set by a module on a cluster): the
#   value of the environment is used, and the lines below are ignored;
# - otherwise, the lines below: by default, the SUNDIALS installed with Spack ('spack location -i sundials'). If Spack
#   has several SUNDIALS builds, give the one to use (e.g. 'spack location -i sundials~mpi'), or replace the Spack line
#   with the path of the installation.
# (A value on the make command line, e.g. 'make SUNDIALS_DIR=/path/to/sundials-install', is used in any case.)
# See requirements_cpp/REQUIREMENTS_HOWTO.md.
ifndef SUNDIALS_DIR
  SUNDIALS_DIR := $(shell spack location -i sundials 2> /dev/null)
  # SUNDIALS_DIR := /path/to/sundials-install
endif
# folder of the SUNDIALS libraries: lib/, or lib64/ on some systems
SUNDIALS_LIB_DIR := $(patsubst %/,%,$(dir $(firstword $(wildcard $(SUNDIALS_DIR)/lib/libsundials_core.* $(SUNDIALS_DIR)/lib64/libsundials_core.*))))
$(info Makefile :: SUNDIALS_DIR = $(SUNDIALS_DIR) ($(origin SUNDIALS_DIR)))
ifeq ($(wildcard $(SUNDIALS_DIR)/include/cvodes/cvodes.h),)
  $(error SUNDIALS_DIR = '$(SUNDIALS_DIR)' ($(origin SUNDIALS_DIR)) does not contain include/cvodes/cvodes.h: set SUNDIALS_DIR to the folder of the SUNDIALS installation, in the environment or in this Makefile (see requirements_cpp/REQUIREMENTS_HOWTO.md))
endif
ifeq ($(SUNDIALS_LIB_DIR),)
  $(error no libsundials_core in $(SUNDIALS_DIR)/lib or $(SUNDIALS_DIR)/lib64: SUNDIALS 7 or later is needed (see requirements_cpp/REQUIREMENTS_HOWTO.md))
endif
INC_DIR = -I$(SUNDIALS_DIR)/include
LIB_DIR = -L$(SUNDIALS_LIB_DIR)

# Linker flags. -rpath stores the folder of the SUNDIALS libraries in the executable, which then finds them at run time
# without LD_LIBRARY_PATH.
LDFLAGS  = $(LIB_DIR) -Wl,-rpath,$(SUNDIALS_LIB_DIR)
# Linker libraries
LDLIBS = -lsundials_cvodes \
	 -lsundials_sunmatrixdense \
         -lsundials_sunlinsoldense \
         -lsundials_nvecserial \
         -lsundials_core \
         -lm

# Source files
SRCS = main0d.cpp model0d.cc
# Object files (auto-generated from SRCS)
OBJS := $(SRCS:.cpp=.o) # OBJS = $(SRCS:.cpp=.o)
OBJS := $(OBJS:.cc=.o)
# Output/target binary
TARGET = main0d

# Build rules
.PHONY: all clean

all: $(TARGET)

# Link target	
$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS) $(LDLIBS)

# Header dependencies: when compiling, the compiler also writes a .d file next to each object file (-MMD), listing
# the headers it includes (model0d.h, coupler_mpi_common.h), so that make recompiles the object file when one of
# them changes, e.g. after regenerating the model, without 'make clean'. -MP: a header that no longer exists does not
# stop make. An object file without its .d file (e.g. built before) is recompiled once.
DEPFLAGS = -MMD -MP
DEPS := $(OBJS:.o=.d)

# Compile source files
%.o: %.cpp %.d
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@
%.o: %.cc %.d
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# .d files: written by the compiler (no rule to make them), and read only if they exist
$(DEPS):
include $(wildcard $(DEPS))

# Clean
clean:
	rm -f $(OBJS) $(DEPS) $(TARGET)
