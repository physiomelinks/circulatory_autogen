'''
Created on 29/10/2021

@author: Finbar Argus, Gonzalo D. Maso Talou
'''

import pandas as pd
import numpy as np
import os
import csv
import json
import copy
import warnings
import yaml
try:
    # Not a declared dependency (#435). libcuflynx parses YAML with pyyaml; a ScalarFloat only
    # ever reaches here inside a config dict handed over by a *caller* that parsed it with
    # ruamel (CUFLynx does, to keep comments), and such a caller has ruamel installed by
    # definition. So the guard is the whole feature, not a fallback.
    from ruamel.yaml.scalarfloat import ScalarFloat
except Exception:
    ScalarFloat = None
import re

from libcuflynx.errors import CAInputError
from libcuflynx.utilities.protocol_shapes import materialise_shapes, validate_trace_references
from libcuflynx.utilities.subexperiment_types import (validate_emulator_ranges,
                                                     validate_emulator_types,
                                                     validate_subexperiment_types)
from libcuflynx.parsers.solver_names import canonical_solver_name
from libcuflynx.schemas import OBS_DATA_SCHEMA, PARAMS_FOR_ID_SCHEMA
from libcuflynx.schemas.validation import validate as validate_schema
from libcuflynx.utilities.obs_data_helpers import (check_obs_data_name, check_older_plot_types,
                                        DATA_REFERENCE_KEY,
                                        DEFAULT_COST_TYPE, PREVIOUS_DEFAULT_COST_TYPE,
                                        VALID_DATA_TYPES, default_plot_types,
                                        parse_input_items, plot_type_list,
                                        resolved_plot_types)
from libcuflynx.param_id.prediction_plots import check_prediction_plots
from libcuflynx.param_id.modifier_funcs import (BUILTIN_MODIFIER_FUNCS, get_modifier_funcs,
                                     probe_affine)

# Rank only -- no collectives here. Importing mpi4py for it initialised MPI and
# registered an atexit MPI_Finalize in every process that merely parsed a config,
# and that finalise aborts on macOS when a NIC goes away (#396). mpi_utils
# answers without opening MPI when nothing launched this process.
from libcuflynx.utilities import mpi_utils as _mpi_utils
from libcuflynx.utilities.module_library import as_dir_list, renamed_version_error
from libcuflynx.utilities.parameter_names import hoisted_names, output_model_name, path_name
from libcuflynx.utilities.config_schemas import (load_module_config, load_module_array,
                                                 module_array_path)
from libcuflynx.utilities.paths import (default_generated_models_dir, default_funcs_user_dir,
                                        default_param_id_output_dir, default_resources_dir,
                                        default_sensitivity_outputs_dir, default_user_inputs_dir,
                                        missing_user_inputs_message, user_data_root)

mpi_available = _mpi_utils.mpi_available()
rank = _mpi_utils.rank()


class ObsDataError(CAInputError):
    """An ``obs_data.json`` the parser cannot use, described well enough to fix it.

    The message carries the offending numbers rather than naming the keys and leaving the
    reader to go and look them up. See :class:`libcuflynx.errors.CAInputError` for why
    input errors raise rather than ``exit()``.
    """


class UserInputsError(CAInputError):
    """A ``user_inputs`` configuration the parser cannot use. The message says what to change."""


def resolve_user_path(path, base_dir):
    """Resolve a user-supplied relative file path from user inputs against ``base_dir``.

    Absolute paths and empty values are returned unchanged. ``parse_user_inputs_file``
    picks the base: the directory of a config named by ``user_inputs_path_override``; for
    ``user_run_files/user_inputs.yaml``, :func:`~libcuflynx.utilities.paths.user_data_root`
    (the checkout root, ``$CUFLYNX_USER_DIR`` if set, the cwd from a wheel install), since
    the launchers run from ``user_run_files/``; for a dict, the cwd, as for ``resources_dir``.
    """
    if not path or os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


# ---------------------------------------------------------------------------
# Backend solver schema
# ---------------------------------------------------------------------------
# AADC solver methods whose forward integration the tape can record step-for-step. An adaptive
# integrator picks its step sizes from the state, so the sequence of operations changes with the
# parameters and cannot be replayed from a tape. Lives here (not in param_id/aadc_backend.py,
# which imports it) so the schema and the check that enforces it cannot drift, and so the
# dependency points one way: the backend depends on the schema, not the reverse.
AADC_TAPE_CONSISTENT_METHODS = ('rk4', 'implicit_euler_ift', 'semi_implicit', 'implicit_newton')

# The stiff BDF methods do not go through the standard replay tape at all: aadc_backend.
# cost_and_grad dispatches each to its own gradient implementation *before* the
# AADC_TAPE_CONSISTENT_METHODS check, so they are AD-capable without being members of it. Kept
# as a separate tuple rather than folded into the one above, because that one means "the standard
# tape can replay this step sequence" and these are not that -- but both are AD-capable, which is
# what ad_suitable_methods advertises.
AADC_BDF_AD_METHODS = ('bdf_newton', 'semi_implicit_signed')

# The methods aadc_python_solver_helper.run() can actually integrate. A tool building a
# "run a simulation" menu must use this rather than methods_by_solver, which is a superset
# (issue #346).
AADC_FORWARD_METHODS = ('adaptive_rk45', 'semi_implicit', 'semi_implicit_signed',
                        'implicit_euler_ift', 'implicit_newton', 'bdf_newton', 'rk4')

# Every AADC method that can produce an analytic gradient, by either route.
AADC_AD_METHODS = AADC_TAPE_CONSISTENT_METHODS + AADC_BDF_AD_METHODS

#: The model_type of a run whose user_inputs names neither a model_type nor a solver: the CellML
#: model run by Myokit's CVODES (solver CVODE_myokit).
DEFAULT_MODEL_TYPE = 'cellml'

#: casadi_integrator's solver_info 'jit' when unset: compile the model to C. Without a C compiler
#: an unset jit falls back to no jit with a warning; an explicit jit: true is an error.
CASADI_JIT_DEFAULT = True

#: The do_ad of a run whose user_inputs does not set it: finite-difference gradients. With do_ad
#: true the gradient is the model_type's default analytic source (default_gradient_source).
DEFAULT_DO_AD = False
#: The calibration method used when user_inputs names no param_id_method.
DEFAULT_PARAM_ID_METHOD = 'CMA-ES'

# Single source of truth for which generated model_types exist, which solvers are
# valid for each, and which methods/plugins are valid for each solver. Used for
# input validation here AND surfaced to downstream tools (e.g. the CUFLynx
# settings UI) so they don't hardcode these lists. Keep this in sync with
# solver_wrappers.get_simulation_helper.
SOLVER_SCHEMA = {
    'model_types': ['cellml', 'python', 'cpp', 'casadi_python', 'aadc_python',
                    'external_python'],
    'solvers_by_model_type': {
        'cellml': ['CVODE_myokit', 'CVODE_libopencor', 'BE_batched_c', 'CVODES_batched_c'],
        'python': ['solve_ivp'],
        # What the C++ generator (generators/cpp) emits; it reads this list as its SUPPORTED_SOLVERS.
        'cpp': ['CVODE', 'RK4', 'explEul', 'Heun', 'midpoint'],
        'casadi_python': ['casadi_integrator'],
        'aadc_python': ['aadc_semi_implicit'],
        # The one way to bring your own Python model: the user supplies a solver CLASS (an FE
        # code, a compiled library, a scipy solve_ivp of their own) that does its own time
        # stepping, and CA only wraps it. See solver_wrappers/external_simulation_helper.py.
        # too -- see funcs_user/example_model_scipy/ for the same case in the new contract.
        'external_python': ['external'],
    },
    # Methods/plugins valid for each solver.
    'methods_by_solver': {
        'CVODE_myokit': ['CVODE'],
        'CVODE_libopencor': ['CVODE'],
        # adaptive implicit one-step methods over independent blocks of states, in generated C
        'BE_batched_c': ['backward_euler', 'trbdf2'],
        # one CVODES (BDF) per block of states, on the same generated C
        'CVODES_batched_c': ['CVODE'],
        'solve_ivp': ['RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA', 'forward_euler'],
        'CVODE': ['CVODE'],
        'RK4': ['RK4'],
        'explEul': ['explEul'],
        'Heun': ['Heun'],
        'midpoint': ['midpoint'],
        # 'cvodes'/'idas' are adaptive SUNDIALS integrators, differentiated by forward
        # sensitivities (param_id.casadi_backend.FORWARD_SENSITIVITY_METHODS).
        # 'semi_implicit_euler' is a fixed-step damped scheme implemented in the
        # CasADi helper (not a SUNDIALS plugin), differentiated in reverse mode.
        # 'bdf' is a fixed-step implicit BDF (order 2, BDF1 startup) built as a symbolic
        # CasADi graph with a rootfinder per step; stable for stiff models and
        # differentiable via the implicit-function theorem.
        'casadi_integrator': ['cvodes', 'idas', 'collocation', 'rk', 'semi_implicit_euler', 'bdf'],
        # 'rk4' is fixed-step and is what the AADC tape records, so it is the method for which
        # the forward cost and the tape gradient are of the same function (see do_ad).
        # There is deliberately no 'bdf' here: that method handed the solve to scipy's
        # solve_ivp with AADC supplying only the RHS and Jacobian, so the trajectory never
        # reached the tape. The AD tape has no bdf branch either, so do_ad silently recorded
        # rk4 instead -- cost and gradient were different functions. Use 'semi_implicit' for
        # stiff models, or model_type 'casadi_python' for a differentiable symbolic BDF.
        'aadc_semi_implicit': ['adaptive_rk45', 'semi_implicit', 'semi_implicit_signed',
                               'implicit_euler_ift', 'implicit_newton', 'bdf_newton', 'rk4'],
        # A single placeholder method, because there is nothing here for CA to choose: the
        # external class owns its own integration scheme. The entry exists so every solver has
        # a method menu (a downstream form would otherwise have an empty control), and so the
        # derived tables below -- forward_methods_by_solver, stiff_suitable_methods -- have
        # something to name.
        'external': ['external'],
    },
    # Shorthands accepted for a model_type's solver, and the solver each is read as (at read
    # time, by resolve_solver_alias). `CVODE` is cpp's own solver; for a cellml model it means
    # CVODE_myokit.
    'solver_aliases_by_model_type': {
        'cellml': {'CVODE': 'CVODE_myokit'},
    },
    # The model_type used when none is specified (see DEFAULT_MODEL_TYPE); its solver is
    # default_solver_by_model_type[default_model_type], and the do_ad used when none is
    # specified is default_do_ad. default_gradient_source(model_type, solver) names the
    # analytic gradient do_ad: true takes.
    'default_model_type': DEFAULT_MODEL_TYPE,
    'default_do_ad': DEFAULT_DO_AD,
    'default_param_id_method': DEFAULT_PARAM_ID_METHOD,
    # Default solver for each model_type (used when none is specified).
    'default_solver_by_model_type': {
        # CVODE_myokit: installed with libcuflynx, whereas CVODE_libopencor needs the
        # `libopencor` extra (Python 3.12 or later).
        'cellml': 'CVODE_myokit',
        'python': 'solve_ivp',
        'cpp': 'CVODE',
        'casadi_python': 'casadi_integrator',
        'aadc_python': 'aadc_semi_implicit',
        'external_python': 'external',
    },
}

# Per-integrator suitability of the analytic-gradient backends, so a front-end (e.g. CUFLynx) can
# gate its "Gradient" menu on the *selected integrator*, not just model_type/solver -- issue #298.
#
# Every casadi_integrator method supports CasADi AD: cvodes/idas by forward sensitivities, the
# symbolic methods (collocation, rk, semi_implicit_euler, bdf) by reverse mode.
# AD-suitable aadc_semi_implicit methods are exactly the fixed-step ones the tape can replay;
# 'adaptive_rk45' chooses its steps from the state, so the forward solve and the gradient would
# integrate different systems. Derived from AADC_TAPE_CONSISTENT_METHODS, which aadc_backend
# enforces, so the schema and the runtime check cannot drift (issue #336).
SOLVER_SCHEMA['ad_suitable_methods'] = {
    'casadi_integrator': list(SOLVER_SCHEMA['methods_by_solver']['casadi_integrator']),
    'aadc_semi_implicit': [m for m in SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit']
                           if m in AADC_AD_METHODS],
}
# Which methods each solver can run as a plain forward solve. Only aadc_semi_implicit currently
# differs from methods_by_solver -- see AADC_FORWARD_METHODS.
SOLVER_SCHEMA['forward_methods_by_solver'] = {
    solver: (list(AADC_FORWARD_METHODS) if solver == 'aadc_semi_implicit' else list(methods))
    for solver, methods in SOLVER_SCHEMA['methods_by_solver'].items()
}
# Myokit CVODES forward-sensitivity (FSA) is the analytic gradient for stiff cellml models;
# its method is 'CVODE'. CVODE_libopencor has no forward sensitivities (libOpenCOR exposes none),
# so it is absent: its gradient is finite differences.
SOLVER_SCHEMA['fsa_suitable_methods'] = {
    'CVODE_myokit': ['CVODE'],
}
# Which integrators can be trusted on a STIFF model. A tool offering a method menu for a stiff
# model (the cardiovascular ones are stiff) should restrict to these: the others either fail
# outright or, worse, return a plausible-looking trace that is badly wrong.
#
# The aadc_semi_implicit entry is measured, not assumed -- 3compartment, sim_time=0.2,
# pre_time=0, output heart/u_lv, against CVODE_myokit (7294 ... 7.171e4), from issue #346:
#
#   rk4                  OverflowError at dt 1e-3, 1e-4 and 1e-5
#   adaptive_rk45        no return; killed at 180 s for a 0.01 s horizon
#   semi_implicit        OK, +6.7%
#   implicit_newton      OK, -1.9%
#   implicit_euler_ift   OK but -84%  <- the dangerous one: it completed and looked plausible
#   bdf_newton           fails on floor() over an active idouble
#   semi_implicit_signed OK, +2%  (at its defaults: max_step 0.001, jac_lag 10)
#
# Re-measured for #348 at dt 1e-3 against Radau (rtol 1e-9), same setup, u_lv mean / max:
#   semi_implicit +0.6% / +0.7%, implicit_newton -0.2% / -0.2%, semi_implicit_signed +0.5% /
#   +0.6%, bdf_newton -0.0% / +0.0% (max error 9.3e-6 of the peak; the floor() failure is gone,
#   but it is slow: 3.4 s for these 0.2 s, 46 s for 2 s -- #788), and implicit_euler_ift -42% /
#   -57%. implicit_euler_ift now raises instead: its Levenberg-Marquardt solve stops on xtol,
#   which the largest state dominates, with the valve states unsolved (see
#   aadc_python_solver_helper._check_implicit_euler_step).
#
# semi_implicit_signed was previously withheld from this list after measuring ~4.4x high while
# its forward integrator was being written. That measurement was taken from the model's own cold
# initial conditions with pre_time=0, where the whole window is a startup transient: every
# variant of the scheme -- and CVODE itself -- peaks near 3.1e5 there, so it showed a difference
# between two setups rather than between two integrators. Re-measured after a 5 s spin-up, the
# scheme's four distinguishing features (signed diagonal, lagged Jacobian, sub-stepping, no valve
# clamp) land it within 2% of CVODE_myokit, which is better than semi_implicit's +16% at dt=0.01.
# Its stability depends on max_step and jac_lag together, so both are documented above.
#
# implicit_euler_ift is deliberately excluded. It is still in ad_suitable_methods (on a non-stiff
# model it converges and its IFT gradient is exact); on a stiff one its step solve stops short,
# and it now raises rather than returning a smooth, wrong trace (#348).
#
# The others follow from the integrators themselves: CVODE is BDF-based; solve_ivp's stiff
# solvers are Radau/BDF/LSODA; CasADi's implicit methods (cvodes/idas/bdf/semi_implicit_euler)
# are stable where its explicit rk is not.
SOLVER_SCHEMA['stiff_suitable_methods'] = {
    'CVODE_myokit': ['CVODE'],
    # Both L-stable, so stiff-safe.
    'BE_batched_c': ['backward_euler', 'trbdf2'],
    'CVODES_batched_c': ['CVODE'],
    'CVODE_libopencor': ['CVODE'],
    'CVODE': ['CVODE'],
    'solve_ivp': ['Radau', 'BDF', 'LSODA'],
    'casadi_integrator': ['cvodes', 'idas', 'bdf', 'semi_implicit_euler'],
    'aadc_semi_implicit': ['semi_implicit', 'semi_implicit_signed', 'implicit_newton'],
    # Explicitly empty rather than absent: the cpp fixed-step solvers offer only an explicit
    # method. A consumer must be able to tell "assessed, nothing qualifies" from "not in the
    # table at all", so every solver in methods_by_solver has an entry here (enforced by the
    # schema tests).
    'RK4': [],
    'explEul': [],
    'Heun': [],
    'midpoint': [],
    # Not empty, and not an assessment either: 'external' is a placeholder for "whatever scheme
    # the user's class implements", so CA cannot say whether it is stiff-safe -- only the author
    # can. An empty list would make a remove-only method filter (CUFLynx's) strip the solver's
    # one method and leave a stiff-model menu with nothing in it.
    'external': ['external'],
}

# Default integrator per solver, for a front-end (CUFLynx) to pre-select: the method CA itself
# uses when solver_info names none. casadi_integrator -> 'cvodes': adaptive, stiff-safe, and
# differentiated by CVODES forward sensitivities.
SOLVER_SCHEMA['default_method_by_solver'] = {
    'casadi_integrator': 'cvodes',
    # 'implicit_newton', not 'rk4'. rk4 was chosen in #336 for being tape-consistent, without
    # checking it could integrate anything: on 3compartment it raises OverflowError at dt 1e-3,
    # 1e-4 and 1e-5, while implicit_newton lands within 2% of CVODE_myokit. A default has to be
    # able to produce a number first and be AD-friendly second (issue #346).
    'aadc_semi_implicit': 'implicit_newton',
}


# The integrator-specific `solver_info` settings each solver accepts, in schema form, so a tool
# (e.g. CUFLynx) can auto-populate the solver settings form when a solver is picked -- the
# companion to SOLVER_SCHEMA's solver/method menus. Each descriptor: `name` (the solver_info key),
# `type` ('int' | 'float' | 'bool' | 'str' | 'dict' | 'enum'), `default` (None => no built-in
# default; falls back to the integrator's own), `required`, `description`; enums add `choices`.
# The framework keys ('solver', 'method', 'dt_solver') are handled separately (method comes from
# SOLVER_SCHEMA['methods_by_solver']) and are not listed here. Defaults mirror
# get_solver_info_default(); this is the single source of truth for _SOLVER_INTEGRATOR_KEYS below.
_SI_RTOL = {'name': 'rtol', 'type': 'float', 'default': 1e-8, 'required': False,
            'description': 'Relative integration tolerance.'}
_SI_ATOL = {'name': 'atol', 'type': 'float', 'default': 1e-8, 'required': False,
            'description': 'Absolute integration tolerance.'}
# The libOpenCOR CVODE backend: each setting is a SolverCvode property (maximum_step,
# maximum_number_of_steps, relative_tolerance, absolute_tolerance). Defaults mirror
# libopencor_helper.DEFAULT_SOLVER_INFO.
_LIBOPENCOR_SOLVER_INFO = [
    {'name': 'MaximumStep', 'type': 'float', 'default': 0.001, 'required': False,
     'description': 'Maximum integrator step size (SolverCvode.maximum_step).'},
    {'name': 'MaximumNumberOfSteps', 'type': 'int', 'default': 5000, 'required': False,
     'description': 'Maximum number of internal integrator steps per output step '
                    '(SolverCvode.maximum_number_of_steps).'},
    _SI_RTOL, _SI_ATOL,
]

# Derived, so the key hints below and the model_type menu name the same set of solvers.
_CPP_SOLVERS = frozenset(SOLVER_SCHEMA['solvers_by_model_type']['cpp'])

# The cpp solvers (CVODE and the fixed-step RK4/explEul/Heun/midpoint) are not run through a
# SimulationHelper at all: their solver_info is baked into the emitted C++ by the cpp branch of
# script_generate_with_new_architecture, which forwards these values to the C++ generator (generators/cpp) (plus the
# framework key `dt_solver`, which becomes the solver step).
#
# 'MaximumStep' is deliberately absent: the generated C++ integrates at the fixed `dt_solver`, so
# there is no maximum-step-size knob for it to control. Advertising a setting nothing reads makes
# a downstream tool (e.g. CUFLynx) render a control the user can change with no effect and no way
# to tell -- the same reasoning as the notes on 'CVODE_myokit' and 'aadc_semi_implicit'.
_CPP_SOLVER_INFO = [
    {'name': 'MaximumNumberOfSteps', 'type': 'int', 'default': 5000, 'required': False,
     'description': 'Maximum number of internal integrator steps (emitted as CVODE mxsteps).'},
    {**_SI_RTOL, 'default': 1e-7,
     'description': 'Relative integration tolerance (emitted as the generated solver\'s reltol).'},
    {**_SI_ATOL, 'default': 1e-9,
     'description': 'Absolute integration tolerance (emitted as the generated solver\'s abstol).'},
]

# CVODE_myokit is deliberately NOT in that family. myokit.Simulation exposes only
# set_max_step_size / set_min_step_size / set_tolerance -- there is no max-step-count
# knob, so myokit_helper never reads MaximumNumberOfSteps. Advertising a setting the
# code never reads makes a downstream tool (e.g. CUFLynx) render a control that
# silently does nothing -- the same reasoning as the note on 'aadc_semi_implicit'
# below.
_MYOKIT_SOLVER_INFO = [
    {'name': 'MaximumStep', 'type': 'float', 'default': 0.001, 'required': False,
     'description': 'Maximum integrator step size (myokit Simulation.set_max_step_size).'},
    # rel 1e-6 / abs 1e-8, not the 1e-8/1e-8 the rest of the CVODE family declares. abs stays
    # at the 1e-8 floor previous users ran at, so existing models do not start failing; rel is
    # relaxed to 1e-6 because the relative knob is where most of the 1e-8/1e-8 interactive
    # solve cost was (1e-8/1e-8 measured ~2.3x slower than Myokit's own defaults on
    # 3compartment). Front-ends seed interactive solves from these declared defaults, and the
    # helper applies the same values when the user sets neither, so declared and effective
    # cannot drift (mirrored by myokit_helper.CA_DEFAULT_*; a test pins them equal). FSA still
    # forces 1e-8/1e-8 when the user set none -- a sloppy forward solve makes a poor gradient
    # (see myokit_helper.apply_cvodes_tolerances).
    {**_SI_RTOL, 'default': 1e-6},
    {**_SI_ATOL, 'default': 1e-8},
]

# The scipy solve_ivp settings, for the libCellML-generated 'python' models the shared SciPy
# helper integrates.
_SOLVE_IVP_SOLVER_INFO = [
    {'name': 'max_step', 'type': 'float', 'default': 0.001, 'required': False,
     'description': 'Maximum step size passed to scipy.integrate.solve_ivp.'},
    _SI_RTOL, _SI_ATOL,
    {'name': 'vectorized', 'type': 'bool', 'default': False, 'required': False,
     'description': 'Whether the RHS accepts vectorised input (scipy solve_ivp option).'},
    {'name': 'dense_output', 'type': 'bool', 'default': False, 'required': False,
     'description': 'Whether to compute a continuous (dense) solution.'},
    {'name': 'jac', 'type': 'str', 'default': None, 'required': False,
     'description': 'Optional Jacobian specification for implicit methods.'},
]

# Each solver lists its step limits before its tolerances, so every settings form a tool builds
# from this shows them in the same order.
SOLVER_INFO_FIELDS = {
    'CVODE_myokit': _MYOKIT_SOLVER_INFO,
    'CVODE_libopencor': _LIBOPENCOR_SOLVER_INFO,
    # Defaults mirror solver_wrappers/batched_c_helper.py. rtol is looser than CVODE's: backward Euler
    # is first order, so its cost grows as 1/rtol.
    'BE_batched_c': [
        {'name': 'MaximumStep', 'type': 'float', 'default': None, 'required': False,
         'description': 'Longest step (unbounded by default: outputs are interpolated, not stepped to).'},
        {'name': 'MaximumNumberOfSteps', 'type': 'int', 'default': 10000000, 'required': False,
         'description': 'Most steps one block may take in one run.'},
        {**_SI_RTOL, 'default': 1e-4,
         'description': 'Relative tolerance of the local error, against each state\'s largest size so far.'},
        {**_SI_ATOL, 'default': 1e-8},
        {'name': 'threads', 'type': 'int', 'default': 1, 'required': False,
         'description': 'OpenMP threads over the blocks (results are the same for any number).'},
        {'name': 'jacobian', 'type': 'enum', 'default': 'exact', 'required': False,
         'choices': ['exact', 'finite_difference'],
         'description': "'exact': generated by differentiating the equations; 'finite_difference': "
                        "differences of the rates (for comparison)."},
        {'name': 'build_dir', 'type': 'str', 'default': None, 'required': False,
         'description': 'Folder that caches the built C library of each model (the system temp folder by '
                        'default).'},
    ],
    # Defaults mirror solver_wrappers/batched_c_helper.py: CVODE_myokit's tolerances, BE_batched_c's other settings.
    'CVODES_batched_c': [
        {'name': 'MaximumStep', 'type': 'float', 'default': None, 'required': False,
         'description': 'Longest step (unbounded by default: outputs are interpolated, not stepped to).'},
        {'name': 'MaximumNumberOfSteps', 'type': 'int', 'default': 10000000, 'required': False,
         'description': 'Most steps one block may take in one run.'},
        {**_SI_RTOL, 'default': 1e-6},
        {**_SI_ATOL, 'default': 1e-8},
        {'name': 'threads', 'type': 'int', 'default': 1, 'required': False,
         'description': 'OpenMP threads over the blocks (results are the same for any number).'},
        {'name': 'jacobian', 'type': 'enum', 'default': 'exact', 'required': False,
         'choices': ['exact', 'finite_difference'],
         'description': "'exact': generated by differentiating the equations; 'finite_difference': "
                        "CVODES's difference quotients."},
        {'name': 'build_dir', 'type': 'str', 'default': None, 'required': False,
         'description': 'Folder that caches the built C library of each model (the system temp folder by '
                        'default).'},
    ],
    **{solver: _CPP_SOLVER_INFO for solver in SOLVER_SCHEMA['solvers_by_model_type']['cpp']},
    'solve_ivp': _SOLVE_IVP_SOLVER_INFO,
    # Deliberately one free-form field and no integrator knobs. CA does not integrate an
    # external model, so rtol/max_step/... would be settings nothing reads -- and what an
    # external solver does need to be told (a mesh, a device, a scheme's own tolerance) is not
    # something CA can enumerate. The whole dict is handed to the user's init_solver.
    'external': [
        {'name': 'user_config', 'type': 'dict', 'default': None, 'required': False,
         'description': "free-form options dict passed to the user class's init_solver via "
                        "config['solver_info']"},
        {'name': 'external_parameters_file', 'type': 'str', 'default': None, 'required': False,
         'description': "a parameters file ({component: {variable: {value, ...}}}) whose values "
                        "replace the defaults of SIM_HELPER.parameters; set from the user input "
                        "external_parameters_file"},
    ],
    'casadi_integrator': [
        {'name': 'max_step_size', 'type': 'float', 'default': 0.001, 'required': False,
         'description': 'Maximum step size for the adaptive CasADi integrators (cvodes/idas/etc).'},
        {'name': 'max_step', 'type': 'float', 'default': 0.001, 'required': False,
         'description': ('Internal sub-step cap for the symbolic bdf method (self.dt is split '
                         'into ceil(dt/max_step) implicit sub-steps); distinct from '
                         'max_step_size, which sizes the adaptive integrators.')},
        {'name': 'max_num_steps', 'type': 'int', 'default': 5000, 'required': False,
         'description': 'Maximum number of internal integrator steps.'},
        {'name': 'reltol', 'type': 'float', 'default': 1e-8, 'required': False,
         'description': 'Relative integration tolerance (SUNDIALS naming).'},
        {'name': 'abstol', 'type': 'float', 'default': 1e-10, 'required': False,
         'description': 'Absolute integration tolerance (SUNDIALS naming).'},
        {'name': 'options', 'type': 'dict', 'default': None, 'required': False,
         'description': 'Extra options passed straight through to the CasADi integrator.'},
        {'name': 'jit', 'type': 'bool', 'default': CASADI_JIT_DEFAULT, 'required': False,
         'description': ('Generate C for the model right-hand side and its derivatives and '
                         'compile it (methods cvodes, idas, collocation, rk); on by default. '
                         'Each integrator compiles once per process. Needs a C compiler: '
                         'left unset, it runs without jit (with a warning) when there is none; '
                         'set to true, it is an error. false turns it off.')},
        {'name': 'compiler', 'type': 'enum', 'default': 'shell', 'required': False,
         'choices': ['shell', 'clang'],
         'description': ("CasADi's JIT compiler plugin: 'shell' runs a system C compiler "
                         "(gcc by default), 'clang' uses CasADi's built-in clang where it has "
                         "one. Read only with jit.")},
        {'name': 'jit_options', 'type': 'dict', 'default': None, 'required': False,
         'description': ("Options for the JIT compiler plugin, e.g. {compiler: clang, flags: "
                         "['-O3']} for 'shell'. Default flags ['-O2']. Read only with jit.")},
    ],
    'aadc_semi_implicit': [
        {'name': 'tol', 'type': 'float', 'default': 1e-8, 'required': False,
         'description': 'Integration tolerance for the adaptive AADC integrator.'},
        {'name': 'threads', 'type': 'int', 'default': 4, 'required': False,
         'description': 'Number of threads for AADC evaluation.'},
        {'name': 'max_step', 'type': 'float', 'default': 0.001, 'required': False,
         'description': "Internal sub-step cap for bdf_newton and semi_implicit_signed (default "
                        "0.001, matching CasADi BDF). The number of sub-steps per output step is "
                        "ceil(dt/max_step); raising it towards dt removes the sub-stepping that "
                        "makes a lagged Jacobian safe -- see jac_lag."},
        {'name': 'jac_lag', 'type': 'int', 'default': 10, 'required': False,
         'description': "How many sub-steps the signed scheme reuses one diagonal Jacobian for "
                        "before recomputing it (semi_implicit_signed, and the tape/kernel "
                        "gradients of the same scheme). Higher is faster and less stable, and "
                        "it is only safe in combination with sub-stepping: measured on "
                        "3compartment at dt=0.01, jac_lag=10 with no sub-stepping diverges "
                        "within 15 steps, while the same lag at max_step=0.001 (10 sub-steps) "
                        "stays within 2% of CVODE_myokit. Set to 1 to recompute every sub-step."},
        {'name': 'gradient_strategy', 'type': 'enum', 'default': 'tape', 'required': False,
         'choices': ['tape', 'kernel', 'vbdf'],
         'description': "How method 'semi_implicit_signed' evaluates its gradient: 'tape' "
                        "records the whole integration on one AADC tape and replays it; "
                        "'kernel' replays compute_rates recorded once as an aadc-ode kernel "
                        "(faster; needs the [aadc] extra, and falls back to 'tape' with a "
                        "warning when aadc-ode is not installed); 'vbdf' drives the "
                        "integration with aadc-ode's adaptive variable-order BDF "
                        "(VbdfIntegrator) -- the cost converges with vbdf_rtol instead of "
                        "sitting at a fixed-step offset, and the gradient is the discrete "
                        "adjoint of the computed solution (on a switching model it omits the "
                        "switch-time term; aadc-ode warns, see docs/aadc-ode-0.15-vbdf-driver.md). "
                        "'vbdf' needs aadc-ode >= 0.15; on an older aadc-ode it warns and falls "
                        "back to 'kernel'. Same integration either "
                        "way -- this chooses how the loop runs, not what it solves. Ignored by "
                        "every other method."},
        # The vbdf_* fields below are read only when gradient_strategy=='vbdf'
        # (aadc_backend._cost_and_grad_vbdf / _resolve_vbdf_controller). Registered here per the
        # repo rule that every user-configurable solver_info setting is discoverable, so CUFLynx
        # can expose vbdf and its knobs (review finding I2).
        {'name': 'vbdf_controller', 'type': 'enum', 'default': 'cvode', 'required': False,
         'choices': ['cvode', 'auto', 'classic'],
         'description': "vbdf step/order controller. 'cvode' (default): the CVODES-style "
                        "controller with a Newton convergence test, for every model. 'auto': "
                        "'cvode' for a switching rhs (valves, a heart clock -- at least one "
                        "branch in the recorded Jacobian), 'classic' for a smooth one. "
                        "'classic' was no faster on a smooth model and much slower on the "
                        "switching ones. Only read when gradient_strategy=='vbdf'."},
        {'name': 'vbdf_switch_stops', 'type': 'enum', 'default': 'off', 'required': False,
         'choices': ['auto', 'off'],
         'description': "Whether the vbdf solve steps through switch crossings ('off', the "
                        "default) or lands its steps on located crossings ('auto'). With "
                        "'auto' the located times are frozen in the adjoint, which then omits "
                        "the switch-time (saltation) term (aadc-ode warns); measured on the "
                        "circulation models that costs gradient accuracy and gains no speed. "
                        "Only read when gradient_strategy=='vbdf'."},
        {'name': 'vbdf_scale_floor', 'type': 'float', 'default': 1e-9, 'required': False,
         'description': "Floor of the vbdf per-state error scale, relative to the largest state "
                        "magnitude (aadc-ode vbdf.nominal_scale floor_rel). Too small (aadc-ode's "
                        "own 1e-12) holds tiny states to an absolute tolerance below the Newton "
                        "round-off and the step collapses (control_parasymp: ~100x slower); too "
                        "large loosens them. Only read when gradient_strategy=='vbdf'."},
        {'name': 'vbdf_rtol', 'type': 'float', 'default': 1e-8, 'required': False,
         'description': "Error-control tolerance for the vbdf adaptive step/order. Tightening it "
                        "converges cost and gradient toward a converged reference: at the "
                        "default 1e-8 every gradient component of the four benchmark models is "
                        "within 1e-4 of converged CVODES (1e-6 is ~1.5x faster on 3compartment "
                        "but up to 3e-3 off). Only read when gradient_strategy=='vbdf'."},
        {'name': 'vbdf_gradient', 'type': 'enum', 'default': 'adjoint', 'required': False,
         'choices': ['adjoint', 'tangent'],
         'description': "How the vbdf driver differentiates the computed solution: 'adjoint' "
                        "(one reverse pass; its cost does not grow with the number of "
                        "calibrated parameters) or 'tangent' (forward sensitivities, one "
                        "direction per calibrated parameter). Both give the same gradient to "
                        "round-off. Only read when gradient_strategy=='vbdf'."},
        # No 'gradient_method' here: nothing reads it. AD vs FD is chosen by the `do_ad` flag
        # (see SciPyMinimizeOptimiser.run, which falls back to finite differences when it is off),
        # and which AD backend runs follows from model_type/solver in
        # ParamID.get_gradient. Advertising a setting the code never reads makes CUFLynx
        # render a control that silently does nothing.
    ],
}
# Expose the solver_info field schema alongside the solver/method menus for one-stop discovery.
SOLVER_SCHEMA['solver_info_fields_by_solver'] = SOLVER_INFO_FIELDS


# Option (setting) descriptors for the per-method `optimiser_options` blocks, so downstream tools
# (e.g. the CUFLynx settings UI) can auto-populate the correct settings fields when a calibration
# method is selected instead of hardcoding them. Each descriptor: `name` (the optimiser_options
# key), `type` ('int' | 'float' | 'bool' | 'enum'), `default` (None => must be supplied by the
# user; no built-in default), `required`, and a `description`; enum settings add `choices`. Keep
# in sync with the optimiser classes in param_id/optimisers.py.
_OPT_NUM_CALLS = {
    'name': 'num_calls_to_function', 'type': 'int', 'default': None, 'required': True,
    'description': 'Evaluation budget: maximum number of cost-function calls.',
}
_OPT_COST_CONVERGENCE = {
    'name': 'cost_convergence', 'type': 'float', 'default': 1e-4, 'required': False,
    'description': 'Stop once the cost drops below this value.',
}
_OPT_MAX_PATIENCE = {
    'name': 'max_patience', 'type': 'int', 'default': 10, 'required': False,
    'description': 'Stop after this many generations without an improvement in cost.',
}
# Genetic-algorithm population sizing. These are the single source of truth for the defaults --
# GeneticAlgorithmOptimiser._population_sizes() reads them from here rather than duplicating the
# numbers, so the schema and the code cannot drift and a front-end can pre-fill the real values
# (a None default would render as a blank field, see #277). DEBUG substitutes a documented
# quick-run scale-down, and that too is advertised here via `debug_default` -- the single source
# of truth GeneticAlgorithmOptimiser._debug_population() derives from, so a front-end can show/pass
# the exact values CA runs under DEBUG without hardcoding them (#313). An option with no DEBUG
# variant simply omits `debug_default`. The population per generation is
# num_survivors + num_survivors*num_mutations_per_survivor + num_cross_breed.
_OPT_GA_NUM_ELITE = {
    'name': 'num_elite', 'type': 'int', 'default': 12, 'debug_default': 4, 'required': False,
    'description': 'Genetic algorithm: top individuals carried over unchanged each generation '
                   '(elitism). Reduced to 4 when DEBUG is on.',
}
_OPT_GA_NUM_SURVIVORS = {
    'name': 'num_survivors', 'type': 'int', 'default': 48, 'debug_default': 6, 'required': False,
    'description': 'Genetic algorithm: individuals that survive to reproduce each generation. '
                   'Reduced to 6 when DEBUG is on.',
}
_OPT_GA_NUM_MUTATIONS_PER_SURVIVOR = {
    'name': 'num_mutations_per_survivor', 'type': 'int', 'default': 12, 'debug_default': 2,
    'required': False,
    'description': 'Genetic algorithm: mutated offspring generated per survivor each generation. '
                   'Reduced to 2 when DEBUG is on.',
}
_OPT_GA_NUM_CROSS_BREED = {
    'name': 'num_cross_breed', 'type': 'int', 'default': 120, 'debug_default': 10,
    'required': False,
    'description': 'Genetic algorithm: cross-bred (recombined) offspring per generation. '
                   'Reduced to 10 when DEBUG is on.',
}
# What the GA minimises. 'likelihood' is the log posterior, negated so that lower is still
# better -- it lets the GA search the same objective MCMC samples, which is what makes a GA a
# usable way to find a starting point for UQ.
_OPT_OBJECTIVE_FUNCTION = {
    'name': 'objective_function', 'type': 'enum', 'default': 'cost', 'required': False,
    'choices': ['cost', 'likelihood'],
    'description': "Genetic algorithm: what to minimise. 'cost' is the weighted cost function; "
                   "'likelihood' is the negative log posterior (log likelihood + log prior).",
}
_OPT_USE_RELATIVE_COST_TOLERANCE = {
    'name': 'use_relative_cost_tolerance', 'type': 'bool', 'default': False, 'required': False,
    'description': 'Genetic algorithm: also count a generation as stalled when the *fractional* '
                   'change in cost falls below relative_cost_tolerance, not only when the absolute '
                   'change falls below cost_convergence. Useful when the objective is large in '
                   'magnitude (e.g. a log posterior), where an absolute threshold never trips.',
}
_OPT_RELATIVE_COST_TOLERANCE = {
    'name': 'relative_cost_tolerance', 'type': 'float', 'default': 1e-3, 'required': False,
    'description': 'Genetic algorithm: the fractional cost change below which a generation '
                   'counts as stalled. Only read when use_relative_cost_tolerance is true.',
}


# Single source of truth for the prior distributions a params_for_id `prior` column may name,
# i.e. the valid values of that column. Surfaced to downstream tools (e.g. the CUFLynx
# params_for_id editor) the same way PARAM_ID_METHODS is, so they can populate a prior picker
# without hardcoding the list. Keep in sync with ParamID.get_lnprior_from_params().
#
# Declared rather than left implicit because an unrecognised value used to be *accepted*: the
# column was read straight to a numpy array, and get_lnprior_from_params matched it against
# 'uniform'/'exponential'/'normal' and fell through every branch when it matched none. Falling
# through skips that parameter's own range check, so a mis-spelled prior -- 'Normal', say --
# silently stopped bounding the parameter at all, and an MCMC walker could leave [min, max]
# with a finite lnprior instead of -inf. A typo must not quietly unbound a parameter.
# Each prior also declares the values it takes, in `params`. Those were previously hardcoded
# in get_lnprior_from_params -- the exponential's rate behind a "TODO make this user
# modifiable", the normal's mean and std behind a "temporarily" -- so a user who wanted a
# prior centred anywhere other than the middle of the range had no way to say so, and no way
# to discover that the number was fixed. Each entry names a params_for_id column, with the
# previous hardcoded value as its default so existing files are unaffected.
PARAM_PRIOR_TYPES = {
    'uniform': {
        'label': 'Uniform',
        'description': 'Flat across [min, max]. The default when no prior is given.',
        'params': [],
    },
    'exponential': {
        'label': 'Exponential',
        'description': ('Decays from prior_origin with scale prior_scale, favouring smaller '
                        'values. Truncated to [min, max] unless the parameter is unbounded.'),
        # One-sided: it decays away from its origin in one direction, so an unbounded
        # exponential's derived range runs from the origin rather than straddling it.
        'support': 'one_sided',
        'params': [
            {'name': 'prior_lambda', 'type': 'float', 'default': 1.0, 'positive': True,
             'role': 'rate',
             'description': ('Decay rate relative to max, the original parameterisation. '
                             'Only used when prior_scale is not given.')},
            {'name': 'prior_origin', 'type': 'float', 'default': 0.0, 'positive': False,
             'role': 'location', 'default_expr': '0',
             'description': 'Where the decay starts. Defaults to zero, as it always was.'},
            {'name': 'prior_scale', 'type': 'float', 'default': None, 'positive': True,
             'role': 'scale', 'default_expr': 'max / prior_lambda',
             'description': ('Decay scale, in the parameter\'s own units. Defaults to '
                             'max / prior_lambda, which reproduces the original rate. '
                             'Required when unbounded, since there is then no max.')},
        ],
    },
    'normal': {
        'label': 'Normal',
        'description': 'Gaussian, truncated to [min, max] unless the parameter is unbounded.',
        'support': 'symmetric',
        'params': [
            {'name': 'prior_mean', 'type': 'float', 'default': None, 'positive': False,
             'within_bounds': True, 'role': 'location',
             'default_expr': '(min + max) / 2',
             'description': 'Centre of the Gaussian. Defaults to the centre of [min, max].'},
            {'name': 'prior_std', 'type': 'float', 'default': None, 'positive': True,
             'role': 'scale', 'default_expr': '(max - min) / 6',
             'description': ('Standard deviation. Defaults to one sixth of the range, which '
                             'puts [min, max] at +/- 3 sigma.')},
        ],
    },
}

# The params_for_id column that marks a parameter as unbounded, i.e. having no min/max of its
# own: the prior defines where it lives, and the range CA needs for everything else is derived
# from that prior instead of typed.
PARAM_UNBOUNDED_COLUMN = 'unbounded'

# ---------------------------------------------------------------------------------------------
# params_for_id as JSON.
#
# The CSV is still readable and always will be, but it is converted to this structure on read, so
# there is exactly one code path behind the front door. The JSON shape exists because the CSV
# cannot express two things the user asked for: a group of parameters with *different* names
# (a CSV row has one param_name for all its vessels), and a parameter that modifies other
# parameters. `targets` -- a list of full component/param qnames -- removes the first restriction;
# the second arrives with modifier entries in a follow-up.
PARAMS_FOR_ID_JSON_VERSION = 1

# What a modifier parameter can do to the parameters it names. Exported as data, not hardcoded
# downstream: a front-end builds its menu by reading this, the same way it reads PARAM_PRIOR_TYPES
# and the cost-func registry, so adding an operation here is the only edit needed.
#
# `default_min`/`default_max` are advisory bounds for the UI. A scale multiplier is
# dimensionless, so unlike every other parameter its bounds are not physical values -- which is
# the most likely user error, and the reason the UI should be able to offer sane ones.
PARAM_MODIFIERS = {
    'scale': {
        'description': 'one calibrated multiplier applied to every target\'s default value',
        'applies_to': 'value',
        'dimensionless': True,
        'default_min': 0.5,
        'default_max': 2.0,
        # The theta at which the operation leaves every target at its baseline. Local
        # sensitivity analysis evaluates there: theta's model-default is not a model value
        # (reading a target's default as theta would scale every target by it).
        'identity': 1.0,
    },
}
DEFAULT_PARAM_MODIFIER = 'scale'


def _is_missing_plot_type(plot_type):
    """An absent plot_type: None or NaN (pandas fills a row that lacks the key)."""
    return plot_type is None or (isinstance(plot_type, float) and np.isnan(plot_type))


def _empty_prediction_info():
    """The shape ``process_obs_info`` fills for prediction_items.

    One definition rather than three literals: the keys are the same as obs_info's, and three
    copies is how a fourth comes to differ from the other three.
    """
    return {'operands': [], 'units': [], 'data_item_names': [],
            'trace_names_for_plotting': [], 'item_names_for_plotting': [],
            'experiment_idxs': [], 'data_types': [], 'values': [], 'stds': [], 'obs_dts': [],
            'operations': [], 'operation_kwargs': [], 'subexperiment_idxs': [],
            'data_references': []}


def cost_experiment_idxs(protocol_info):
    """The experiments a calibration simulates: those a data_item belongs to.

    An experiment no data_item references (one only prediction items use -- a validation or
    prediction experiment) contributes nothing to the cost, so the cost paths never run it; it
    is simulated after calibration for the predictions and their validation, and for SA or
    emulator training only when a prediction feature is measured in it. Set by
    ``process_protocol_and_weights``; every experiment when absent (a hand-built protocol).
    """
    protocol_info = protocol_info or {}
    idxs = protocol_info.get('cost_experiment_idxs')
    if idxs is None:
        num = protocol_info.get('num_experiments', len(protocol_info.get('sim_times') or []))
        return list(range(int(num)))
    return list(idxs)


def check_value_shape(where, data_type, value, std, obs_dt):
    """An item is a scalar or a series, never both: the shape of its data must say which.

    ``constant``: ``value`` and ``std`` are single numbers. ``series``: ``value`` is a list,
    ``std`` a number or a list of the same length, and ``obs_dt`` is set. Missing data (a
    distribution-costed item, a prediction without held-out data) is not checked; neither is
    ``frequency``, which has its own rules. Shared by data_items and prediction_items.
    """
    def is_list(x):
        return isinstance(x, (list, tuple, np.ndarray)) and np.ndim(x) >= 1

    def missing(x):
        if x is None:
            return True
        if is_list(x):
            return False
        try:
            return bool(pd.isna(x))
        except (TypeError, ValueError):
            return False

    if data_type == 'constant':
        if not missing(value) and is_list(value):
            raise ValueError(
                f"{where} is data_type 'constant', so its value must be a single number, not a "
                f"list of {len(value)}. A list of values over time is data_type 'series' (with "
                f"obs_dt).")
        if not missing(std) and is_list(std):
            raise ValueError(
                f"{where} is data_type 'constant', so its std must be a single number, not a "
                f"list.")
    elif data_type == 'series':
        if missing(value):
            return
        if not is_list(value):
            raise ValueError(
                f"{where} is data_type 'series', so its value must be a list of samples (k * "
                f"obs_dt apart), not the single number {value!r}. A single number is data_type "
                f"'constant'.")
        if not missing(std) and is_list(std) and len(std) not in (1, len(value)):
            raise ValueError(
                f"{where} is a series of {len(value)} values but has {len(std)} stds; give one "
                f"std per value, or a single number.")
        if missing(obs_dt):
            raise ValueError(
                f"{where} is data_type 'series', so it needs obs_dt: the spacing of its samples "
                f"in seconds.")


#: How an obs_data file may spell "no operation". The same set process_obs_info treats as None.
_NO_OPERATION_SPELLINGS = ('', 'None', 'none', 'Null', 'null', 'nan')


def check_prediction_operation_references(gt_df, prediction_info):
    """A prediction item's ``operation_kwargs`` may name an *earlier prediction item* only,
    and only one that has an operation and is not a series.

    A string kwarg value equal to an item's ``data_item_name`` is a reference to that item's
    value (#466). For a prediction feature only the prediction items are evaluated together
    -- the validation after calibration has no data_item features -- so a reference to a
    data_item, or to a later prediction item, could not be resolved the same way everywhere.
    Sensitivity analysis and emulator training evaluate only the scalar prediction items, so a
    reference to an item without an operation, or to a series, has no value there either: it
    used to reach the operation as the item's name, a string (``TypeError``, or a plausible
    wrong number). Refused here, at parse time, rather than as a confusing error after a
    simulation.
    """
    if not prediction_info:
        return
    data_names = set()
    if gt_df is not None and len(gt_df) and "data_item_name" in gt_df.columns:
        data_names = {str(name) for name in gt_df["data_item_name"]}
    pred_names = [str(name) for name in (prediction_info.get("data_item_names") or [])]
    operations = list(prediction_info.get("operations") or [None] * len(pred_names))
    data_types = list(prediction_info.get("data_types") or [None] * len(pred_names))
    for idx, kwargs in enumerate(prediction_info.get("operation_kwargs") or []):
        for key, value in (kwargs or {}).items():
            if not isinstance(value, str):
                continue
            if value in data_names:
                raise ValueError(
                    f"prediction_items[{idx}] ('{pred_names[idx]}'): operation_kwargs {key!r} "
                    f"references data_item {value!r}. A prediction item's operation_kwargs may "
                    f"reference earlier prediction_items only.")
            if value in pred_names[idx:]:
                raise ValueError(
                    f"prediction_items[{idx}] ('{pred_names[idx]}'): operation_kwargs {key!r} "
                    f"references prediction item {value!r}, which is not earlier in "
                    f"prediction_items. References are resolved in order; move {value!r} "
                    f"before '{pred_names[idx]}'.")
            if value in pred_names[:idx]:
                ref = pred_names.index(value)
                if operations[ref] is None or data_types[ref] == 'series':
                    what = 'has no operation' if operations[ref] is None else "is a series"
                    raise ValueError(
                        f"prediction_items[{idx}] ('{pred_names[idx]}'): operation_kwargs {key!r} "
                        f"references prediction item {value!r}, which {what}. A reference must "
                        f"name an earlier prediction item with an operation that gives one "
                        f"number (data_type 'constant', or no data_type and an operation such "
                        f"as 'max' or 'mean'): only those have a value in every analysis.")


def _is_missing(val):
    """None or a scalar NaN; a list (even an empty one) is not missing."""
    if val is None:
        return True
    if isinstance(val, (list, tuple, np.ndarray)):
        return False
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def has_no_data(item):
    """Whether a data_item (a dict, or a row of gt_df) has weight 0 and no data.

    Such an item is a constant or series with ``value`` null or left out, no file to load
    it from, and a scalar ``weight`` of 0. It is never scored, so it needs no ``std``; the
    plots draw the model alone for it. Its ground truth is NaN (a constant) or an empty
    series.
    """
    if item.get("data_type") not in ("constant", "series"):
        return False
    weight = item.get("weight", 1.0)
    if isinstance(weight, (list, tuple, np.ndarray)):
        return False
    try:
        if _is_missing(weight) or float(weight) != 0.0:
            return False
    except (TypeError, ValueError):
        return False
    return all(_is_missing(item.get(key))
               for key in ("value", "t_path", "value_path", "vm_path", "im_path"))


def _series_is_scored(gt_df, II):
    """Whether series row ``II`` can contribute to the cost at all.

    Two ways it cannot. A zero weight drops an item from the cost outright -- that is what
    ``weight`` means everywhere else in the parser, and how a study switches an observable
    off without deleting it. And an item carrying no samples has nothing to be compared
    against whatever the solver produces.

    Used only to decide whether an item's ``obs_dt`` may constrain the solver timestep. A
    series nobody scores cannot require anything of dt, and a placeholder that does is a
    study-stopping bug: SN_full ships eight empty, zero-weighted series at 1e-4 whose only
    effect was to block every evaluation.
    """
    row = gt_df.iloc[II]
    weight = row.get("weight", 1.0)
    try:
        if weight is not None and float(weight) == 0.0:
            return False
    except (TypeError, ValueError):
        pass                                    # an unreadable weight is not a reason to skip
    value = row.get("value")
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return True                             # a scalar in a series row: let it speak


def _obs_item_label(gt_df, II):
    """How to refer to row ``II`` of ``gt_df`` in an error message.

    Its ``data_item_name`` when it has one, because that is what the obs_data file calls it
    and so what the reader will search for; otherwise the operands, which at least say which
    variable it came from; and failing both, the row index.
    """
    try:
        row = gt_df.iloc[II]
    except (IndexError, KeyError):
        return f"item {II}"
    name = row.get("data_item_name") if hasattr(row, "get") else None
    if isinstance(name, str) and name:
        return name
    operands = row.get("operands") if hasattr(row, "get") else None
    if isinstance(operands, (list, tuple)) and operands:
        return "/".join(str(o) for o in operands)
    return f"item {II}"


def check_data_item_names_unique(gt_df, prediction_info=None, input_item_names=()):
    """Every item answers to one name, and no name answers to two items.

    ``data_item_name`` is what an ``operation_kwargs`` value naming another item resolves
    against (#466), so a repeat is not a cosmetic clash: the reference silently takes whichever
    item was evaluated last. That is exactly how the shipped 3compartment extra-ops example came
    to compute ``max - max`` (a constant 0.0) where it meant ``max - mean``, with every test
    still passing. Checked across data_items *and* prediction_items, since a reference does not
    care which list an item came from, and the input_items, which a derivation names the same way.
    """
    counts = {}
    if gt_df is not None and len(gt_df) and "data_item_name" in gt_df.columns:
        for name in gt_df["data_item_name"].tolist():
            counts.setdefault(str(name), []).append("data_items")
    for name in ((prediction_info or {}).get("data_item_names") or []):
        counts.setdefault(str(name), []).append("prediction_items")
    for name in input_item_names:
        counts.setdefault(str(name), []).append("input_items")

    duplicated = {name: where for name, where in counts.items() if len(where) > 1}
    if duplicated:
        detail = "; ".join(
            f"{name!r} x{len(where)} (in {', '.join(sorted(set(where)))})"
            for name, where in sorted(duplicated.items()))
        raise ValueError(
            f"Duplicate 'data_item_name' in obs_data: {detail}. Each item needs its own name: "
            f"an operation_kwargs reference to a repeated one silently resolves to whichever "
            f"item was evaluated last. The plotting label 'trace_name_for_plotting' may repeat.")


def default_trace_names_for_plotting(gt_df):
    """Column of ``trace_name_for_plotting`` defaults: the first operand, i.e. the model variable
    whose trace would be drawn. Falls back to the item's name for an item with no operand (one
    built purely from other items' values, such as a difference of two observables)."""
    # Tolerates either column being absent: both are REQUIRED, and the schema loop reports
    # that with a message naming the rename -- but only if this default does not KeyError first.
    if "data_item_name" not in gt_df.columns:
        return ['' for _ in range(len(gt_df))]
    operand_col = gt_df["operands"] if "operands" in gt_df.columns else [None] * len(gt_df)
    names = []
    for operands, item_name in zip(operand_col, gt_df["data_item_name"]):
        first = ''
        if isinstance(operands, (list, tuple, np.ndarray)) and len(operands):
            first = str(operands[0])
        names.append(first or str(item_name))
    return names


def default_item_names_for_plotting(gt_df):
    """Column of ``item_name_for_plotting`` defaults. See ``default_item_name_for_plotting``."""
    return [default_item_name_for_plotting(trace, operation)
            for trace, operation in zip(gt_df["trace_name_for_plotting"], gt_df["operation"])]


def default_item_name_for_plotting(trace_name, operation):
    """The label an obs_data item carries when it does not state ``item_name_for_plotting``.

    ``trace_name`` names the *series*; the operation is what turns that series into the scalar
    feature the item actually is, so the item's label is the pair. An item with no operation is
    the series itself, and gets the trace's name unchanged rather than a dangling ``(None)``.
    """
    trace_name = '' if trace_name is None else str(trace_name)
    if operation is None or str(operation).strip() in ('', 'None', 'none', 'Null', 'null', 'nan'):
        return trace_name
    return f'{trace_name} ({operation})'


def _modifier_name(mod):
    """The modifier function's name from a modifiers record."""
    return mod.get("modifier") or DEFAULT_PARAM_MODIFIER


def resolve_modifier_baselines(param_id_info, sim_helper):
    """Fill in each modifier's `baselines`, `resolved_inputs` and `affine` from the model, once.

    Resolved once at setup and never re-derived, because on some backends
    ``get_init_param_vals`` reads the live parameter array: after ``set_param_vals`` has written,
    it returns the value just written, not the model default. Re-deriving a scale baseline from
    it mid-calibration would apply theta to an already-scaled value and compound the factor every
    iteration -- theta=1.2 twice giving 1.44x. ``get_default_param_vals`` reads the frozen
    snapshot instead, and this runs before any parameter has been set.

    Idempotent: a modifier whose baselines are already resolved is left alone.
    """
    # param_id_info is not always set by the time a simulation helper exists -- several entry
    # points build the helper first and call set_param_id_info afterwards -- so this has to be a
    # no-op rather than an error when there is nothing to resolve yet. The later call from
    # set_param_id_info does the work in that case.
    if not param_id_info:
        return param_id_info
    modifiers = param_id_info.get("modifiers") or []
    if not modifiers:
        return param_id_info

    if not hasattr(sim_helper, 'get_default_param_vals'):
        raise NotImplementedError(
            f"{type(sim_helper).__name__} does not implement get_default_param_vals, which a "
            f"modifier parameter needs to resolve its baselines. A modifier applies "
            f"theta * baseline_i, and reading the baseline from the live parameter array would "
            f"compound the factor across calibration iterations.")

    funcs = get_modifier_funcs(param_id_info.get("modifier_funcs_external_path"))

    def _default(qname):
        value = sim_helper.get_default_param_vals([[qname]])[0]
        if isinstance(value, (list, tuple)):
            value = value[0]
        return float(value)

    for mod in modifiers:
        if mod.get("baselines") is None:
            raw = sim_helper.get_default_param_vals([[q] for q in mod["targets"]])
            baselines = []
            for value in raw:
                if isinstance(value, (list, tuple)):
                    value = value[0]
                baselines.append(float(value))
            mod["baselines"] = baselines

        fn = funcs.get(_modifier_name(mod))
        if fn is None:
            raise ValueError(
                f"modifier '{mod['name']}' uses modifier function {_modifier_name(mod)!r}, "
                f"which is not in the registry. Registered: {sorted(funcs)}.")

        # Declared inputs resolve to model defaults exactly once, like the baselines -- a
        # value read mid-calibration would already have been written by the optimiser.
        if mod.get("resolved_inputs") is None:
            resolved = {}
            for name, qnames in (mod.get("inputs") or {}).items():
                if isinstance(qnames, list):
                    resolved[name] = [_default(q) for q in qnames]
                else:
                    resolved[name] = _default(qnames)
            mod["resolved_inputs"] = resolved

        # p_i = a_i*theta + b_i, probed numerically per target. a_i is the constant
        # chain-rule weight the analytic gradients apply (dp_i/dtheta); a non-affine
        # function is refused here, before it can make a gradient silently wrong.
        if mod.get("affine") is None:
            a_list, b_list = [], []
            for baseline in mod["baselines"]:
                a, b = probe_affine(fn, baseline, mod["resolved_inputs"],
                                    _modifier_name(mod))
                a_list.append(a)
                b_list.append(b)
            mod["affine"] = {"a": a_list, "b": b_list}
    return param_id_info


def expand_modifier_param_vals(param_id_info, param_vals):
    """Turn the optimiser's parameter vector into the values set_param_vals receives.

    A modifier occupies one slot in the vector (its theta) but names N model parameters, so its
    slot expands to N values, one per target. Everything else passes through untouched.

    The expansion is the whole of the modifier's arithmetic: the entry's modifier function is
    called per target, ``p_i = fn(theta, baseline_i, **resolved_inputs)`` -- ``scale`` is just
    the built-in ``theta * baseline_i``.

    N names against N values is paired positionally by pair_names_with_values (#376), which is
    why no backend needs to know modifiers exist.
    """
    modifiers = param_id_info.get("modifiers") or []
    if not modifiers:
        return list(param_vals)

    funcs = get_modifier_funcs(param_id_info.get("modifier_funcs_external_path"))
    by_index = {mod["index"]: mod for mod in modifiers}
    out = []
    for idx, value in enumerate(param_vals):
        mod = by_index.get(idx)
        if mod is None:
            out.append(value)
            continue
        baselines = mod.get("baselines")
        if baselines is None:
            raise ValueError(
                f"modifier '{mod['name']}' has no resolved baselines. Call "
                f"resolve_modifier_baselines(param_id_info, sim_helper) once at setup, before "
                f"any parameter has been written.")
        fn = funcs.get(_modifier_name(mod))
        if fn is None:
            raise NotImplementedError(
                f"modifier function {_modifier_name(mod)!r} is declared but not in the "
                f"registry. Registered: {sorted(funcs)}.")
        declared = getattr(fn, 'modifier_inputs', {}) or {}
        resolved = mod.get("resolved_inputs")
        if declared and resolved is None:
            raise ValueError(
                f"modifier '{mod['name']}' has unresolved inputs {sorted(declared)}. Call "
                f"resolve_modifier_baselines(param_id_info, sim_helper) once at setup.")
        out.append([float(fn(float(value), b, **(resolved or {}))) for b in baselines])
    return out


def param_name_for_gen(vessel, param_name):
    """The name a flat generated model gives a module's constant.

    ``('global', 'q_init') -> 'q_init'``; ``('aortic_root', 'C') -> 'C_aortic_root'``.

    Pure and model-free: no simulation helper, no libCellML, no built ``param_id_info`` and no
    output directory. That matters because the rule is needed at *upload* time by tools that
    have only a file (CUFLynx #210), while CA itself only published it as run artifacts --
    ``param_id_info["param_names_for_gen"]`` and ``param_names_for_gen.csv``. A tool that
    reimplements the rule does not fail loudly when CA changes it; it silently resolves to a
    *different* variable, seeds the wrong slider and writes the wrong constant into a
    calibrated CellML. This function is the single statement of the rule --
    ``_build_param_id_info_from_entries`` calls it rather than restating it.
    """
    return str(param_name) if str(vessel) == 'global' else f'{param_name}_{vessel}'


def model_qname_candidates(qname):
    """Names a flat model may have given ``qname``, most specific first.

    ``'aortic_root/C' -> ['aortic_root/C', 'parameters/C_aortic_root',
    'parameters_global/C_aortic_root', 'C_aortic_root']``

    A nested vessel may be given by its path: ``heart/lv/E`` is ``heart__lv/E``.

    CA answers the *rule*; the caller decides which candidate exists, because only it has the
    uploaded model's variable set. Ordering is meaningful: the first hit wins, so the
    component-qualified name is offered before any flattened alias and the bare name last.

    Mirrors the alias list in ``solver_wrappers.name_resolver.VariableNameResolver``, which
    cannot be imported without pulling in ``solver_wrappers/__init__`` (and thus scipy); both
    take the hoisted names from ``utilities.parameter_names.hoisted_names``.
    """
    text = output_model_name(qname)
    if '/' not in text:
        return [text] if text else []
    vessel, param = text.rsplit('/', 1)
    vessel, param = vessel.strip(), param.strip()
    gen = param_name_for_gen(vessel, param)

    candidates = [f'{vessel}/{param}']
    if vessel.endswith('_module'):
        candidates.append(f'{vessel[:-len("_module")]}/{param}')
    else:
        candidates.append(f'{vessel}_module/{param}')
    candidates += [f'parameters/{gen}', f'parameters_{vessel}/{param}',
                   f'parameters_global/{gen}']
    candidates += hoisted_names(vessel, param) + [gen]
    # order-preserving de-duplication: 'global/x' makes several candidates coincide
    seen, ordered = set(), []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return ordered


def param_entry_labels(param_id_info):
    """One reporting label per calibrated variable (theta), for anything keyed by parameter.

    Reads ``param_labels`` (a grouped row joins its qnames, a modifier uses its own name), with
    the same fallback as ``sobolSA._param_labels`` for a param_id_info built by hand or loaded
    from before the key existed (#355). Sensitivities and their consumers key on this rather
    than on a row's first member: a grouped derivative is d/dtheta over all members, and
    labelling it with one member's qname would report it as a different quantity.
    """
    labels = param_id_info.get("param_labels")
    if labels is not None:
        return list(labels)
    return ['+'.join(n) if isinstance(n, (list, tuple)) else str(n)
            for n in param_id_info["param_names"]]


def written_entry_labels(param_id_info):
    """``{label: label as written}`` for each ``param_entry_labels`` label, in order: a nested
    vessel by its path as the params_for_id writes it (``heart/lv/E`` for the model's
    ``heart__lv/E``); a modifier's label unchanged."""
    modifiers = {m["index"] for m in param_id_info.get("modifiers") or []}
    return {label: label if II in modifiers else '+'.join(path_name(n) for n in label.split('+'))
            for II, label in enumerate(param_entry_labels(param_id_info))}


def apply_modifier_identity_nominals(param_id_info, nominal_vals):
    """Overwrite each modifier's slot in ``nominal_vals`` with the theta that leaves its
    targets at their baselines.

    A nominal parameter vector read from the model (``get_init_param_vals`` over first members)
    is right for ordinary and grouped rows, but a modifier's slot is theta, not a model value --
    the first target's default there would be fed to the modifier function as theta. The right
    nominal is the theta at which the targets sit at their model defaults: invert the affine
    mapping at the first target, ``theta0 = (baseline_0 - b_0) / a_0`` (for scale that is
    exactly the identity, 1.0). Multi-target entries whose targets would invert to different
    thetas keep the first target exact -- the others are as close as one theta allows, which
    is the entry's own approximation, not this function's. Falls back to the operation's
    static ``identity`` metadata for records without probed coefficients (built by hand or
    saved before the probe existed). An entry that gives its own ``theta`` has that instead.
    Returns ``nominal_vals``, modified in place.
    """
    for mod in param_id_info.get("modifiers") or []:
        if mod.get("theta") is not None:
            nominal_vals[mod["index"]] = float(mod["theta"])
            continue
        modifier = _modifier_name(mod)
        affine = mod.get("affine")
        baselines = mod.get("baselines")
        if affine is not None and baselines:
            a0, b0 = float(affine["a"][0]), float(affine["b"][0])
            if a0 == 0.0:
                raise ValueError(
                    f"modifier '{mod['name']}' ({modifier!r}) has dp/dtheta = 0 at its first "
                    f"target -- theta does not move it, so no nominal theta exists and "
                    f"calibrating it is meaningless.")
            nominal_vals[mod["index"]] = (float(baselines[0]) - b0) / a0
            continue
        meta = PARAM_MODIFIERS.get(modifier)
        if meta is None or 'identity' not in meta:
            raise NotImplementedError(
                f"modifier function {modifier!r} has no affine coefficients resolved and no "
                f"identity value; cannot choose a nominal theta for '{mod['name']}'. Call "
                f"resolve_modifier_baselines(param_id_info, sim_helper) first.")
        nominal_vals[mod["index"]] = meta['identity']
    return nominal_vals


def modifier_weights_by_index(param_id_info):
    """Per-entry chain-rule weights: ``{entry_index: [w_i per member]}`` for modifier entries.

    A calibrated theta that governs several model parameters has
    ``d(anything)/d(theta) = sum_i w_i * d(anything)/d(p_i)`` with ``w_i = dp_i/dtheta``. Every
    modifier function is affine in theta (``p_i = a_i*theta + b_i``, enforced by the probe at
    resolve time), so ``w_i = a_i`` -- for the built-in scale that is the baseline itself.
    Shared-value groups (``w_i = 1``) are not in the map -- absence means unit weights. Raises
    if a modifier is unresolved, because a weight guessed at is a gradient silently wrong.
    """
    out = {}
    for mod in param_id_info.get("modifiers") or []:
        baselines = mod.get("baselines")
        if baselines is None:
            raise ValueError(
                f"modifier '{mod['name']}' has no resolved baselines. Call "
                f"resolve_modifier_baselines(param_id_info, sim_helper) once at setup, before "
                f"any parameter has been written.")
        affine = mod.get("affine")
        if affine is not None:
            out[mod["index"]] = [float(a) for a in affine["a"]]
        elif _modifier_name(mod) == 'scale':
            # A record from before the affine probe existed (or built by hand): for scale,
            # dp_i/dtheta is the baseline itself, so the old behaviour is still exact.
            out[mod["index"]] = [float(b) for b in baselines]
        else:
            raise ValueError(
                f"modifier '{mod['name']}' ({_modifier_name(mod)!r}) has no affine coefficients. "
                f"Call resolve_modifier_baselines(param_id_info, sim_helper) once at setup.")
    return out


def save_param_modifiers(param_id_info, output_dir):
    """Write ``param_modifiers.json`` to ``output_dir`` (rank 0 only; no-op without modifiers).

    A scale result is uninterpretable without this record -- best_param_vals holds theta, and
    theta alone does not say what any model parameter ended up at. Recording the baselines
    means reproducing a result does not depend on the model file being unchanged. Callable at
    any point (idempotent overwrite): the parse-time save happens before baselines can be
    resolved, so the calibration run saves again once they are.
    """
    modifiers = param_id_info.get("modifiers") or []
    if modifiers and rank == 0:
        modifiers_path = os.path.join(output_dir, 'param_modifiers.json')
        with open(modifiers_path, 'w') as f:
            json.dump(modifiers, f, indent=2)


def param_modifiers(external_path=None):
    """The modifier functions available to params_for_id entries, as introspectable data.

    One record per registered modifier function -- the built-ins the package ships and (when
    ``external_path`` is given) an external file -- each carrying ``description``,
    ``applies_to``, ``inputs`` (``{name: 'float'|'list'}``: what the entry must supply
    qnames for) and ``user_defined``. Built-ins with static UI metadata (scale's
    ``default_min``/``default_max``/``dimensionless``/``identity``) keep those keys. A
    front-end builds its modifier form from this rather than hardcoding CA's vocabulary,
    the same way it reads the cost-func registry.
    """
    out = {}
    for name, fn in get_modifier_funcs(external_path).items():
        meta = {
            'description': getattr(fn, 'modifier_description', name),
            'applies_to': 'value',
            'inputs': dict(getattr(fn, 'modifier_inputs', {}) or {}),
            'user_defined': BUILTIN_MODIFIER_FUNCS.get(name) is not fn,
        }
        static = PARAM_MODIFIERS.get(name)
        if static is not None and BUILTIN_MODIFIER_FUNCS.get(name) is fn:
            meta = {**static, **meta, 'description': static.get('description',
                                                               meta['description'])}
        out[name] = meta
    return out


# Keys an entry may carry. Anything else is a typo and is refused, on the same reasoning as
# operation_kwargs/cost_kwargs: a key nothing reads changes nothing and gives no sign it was
# ignored.
PARAMS_FOR_ID_ENTRY_KEYS = frozenset({
    'name', 'targets', 'param_type', 'min', 'max', 'name_for_plotting',
    'prior', 'prior_params', PARAM_UNBOUNDED_COLUMN, 'comment',
    # A modifier entry names the parameters it acts on with `modifies` instead of `targets`, and
    # says what it does to them with `modifier` -- the name of a registered modifier function
    # (built-in, funcs_user, or modifier_funcs_external_path). `inputs` supplies the model
    # qname(s) for each input the function declares; their *default* values are what the
    # function receives. min/max/prior belong to the modifier's own calibrated value, not to
    # the parameters it modifies. ("Operations" act on *outputs*, in obs_data; what acts on
    # parameters is a modifier.)
    'modifies', 'modifier', 'inputs',
    # A modifier entry's `theta` is where its calibrated value starts and what a local
    # sensitivity is taken about; without it, the theta that leaves the modified parameters at
    # their values in the model.
    'theta',
})


# How wide the derived range is, in standard deviations either side of the prior's centre.
# Five puts ~1 sample in 3.5 million outside it, so the box is not meaningfully constraining
# while staying finite -- which it must be. min/max are not only the prior's truncation: they
# are the optimiser's search box, the Sobol sampling range, the denominator of the parameter
# normalisation, and the fallback finite-difference step. An actually infinite range makes the
# normalisation NaN and every calibration with it, so "unbounded" has to mean "wide enough not
# to bind", not "absent".
UNBOUNDED_SIGMA_SPAN = 5.0


def eval_prior_default(expr, bounds=None, params=None):
    """Evaluate a ``default_expr`` against a row's bounds and its other prior params.

    The expressions live in PARAM_PRIOR_TYPES so there is one statement of what a
    blank field means -- CA computes the default from it, and a downstream editor
    shows the same number in the field's placeholder. Previously the formulas were
    written twice: once in get_lnprior_from_params and once in whatever prose a UI
    chose, which is how "the centre of the range" and the value actually used drift
    apart.

    Deliberately tiny: names (min/max/other params), numbers, and arithmetic. No
    calls, no attributes, no comprehensions -- these come from CA's own schema, but
    an evaluator that can only do arithmetic cannot become something else later.
    Returns None when a name it needs is unavailable (an unbounded row has no max).
    """
    import ast as _ast

    names = dict(bounds or {})
    names.update({k: v for k, v in (params or {}).items() if v is not None})

    def _ev(node):
        if isinstance(node, _ast.Expression):
            return _ev(node.body)
        if isinstance(node, _ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValueError('non-numeric constant')
        if isinstance(node, _ast.Name):
            if node.id not in names or names[node.id] is None:
                raise KeyError(node.id)
            return float(names[node.id])
        if isinstance(node, _ast.UnaryOp) and isinstance(node.op, (_ast.UAdd, _ast.USub)):
            v = _ev(node.operand)
            return v if isinstance(node.op, _ast.UAdd) else -v
        if isinstance(node, _ast.BinOp) and isinstance(
                node.op, (_ast.Add, _ast.Sub, _ast.Mult, _ast.Div)):
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, _ast.Add):
                return a + b
            if isinstance(node.op, _ast.Sub):
                return a - b
            if isinstance(node.op, _ast.Mult):
                return a * b
            if b == 0:
                raise ZeroDivisionError
            return a / b
        raise ValueError(f'unsupported expression node {type(node).__name__}')

    try:
        value = _ev(_ast.parse(str(expr), mode='eval'))
    except (KeyError, ZeroDivisionError, ValueError, SyntaxError, TypeError):
        return None
    return value if np.isfinite(value) else None


def prior_param_default(prior_type, name, bounds=None, params=None):
    """The value a blank ``name`` takes for ``prior_type``: its literal default, or
    the one derived from the row's bounds. None when it cannot be derived."""
    for spec in PARAM_PRIOR_TYPES.get(prior_type, {}).get('params', []):
        if spec['name'] != name:
            continue
        if spec.get('default_expr'):
            derived = eval_prior_default(spec['default_expr'], bounds, params)
            if derived is not None:
                return derived
        return spec.get('default')
    return None


def _truthy_flag(value):
    """Whether a params_for_id boolean cell is set.

    Spelled several ways in the wild -- 1, true, TRUE, yes, y -- and blank/NaN is
    not set. Anything unrecognised is an error rather than a quiet False: a cell
    the user filled in must not be ignored.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ('', 'nan'):
        return False
    if text in ('1', '1.0', 'true', 'yes', 'y'):
        return True
    if text in ('0', '0.0', 'false', 'no', 'n'):
        return False
    raise ValueError(
        f"'{PARAM_UNBOUNDED_COLUMN}' must be true/false (or 1/0, yes/no), got {value!r}.")


def _prior_param_by_role(prior_type, role):
    for spec in PARAM_PRIOR_TYPES.get(prior_type, {}).get('params', []):
        if spec.get('role') == role:
            return spec['name']
    return None


def prior_supports_unbounded(prior_type):
    """Whether a prior can stand in for a parameter's range.

    It can when it declares both where it sits and how wide it is -- a location
    and a scale -- because those are what the derived range is built from. A
    uniform has neither and is *defined* by the range, so it cannot; an
    exponential has a rate but no location, so there is no centre to build
    around.
    """
    return bool(_prior_param_by_role(prior_type, 'location')
                and _prior_param_by_role(prior_type, 'scale'))


def derive_bounds_from_prior(prior_type, params, row_idx=None):
    """``(min, max)`` for an unbounded parameter, from its prior's own centre and width.

    ``params`` is the validated output of :func:`normalise_prior_params`. Both the
    location and the scale must be stated: their usual defaults are derived *from*
    the range, so leaving them out here would be circular.
    """
    where = '' if row_idx is None else f' (params_for_id row {row_idx})'
    if not prior_supports_unbounded(prior_type):
        supported = ', '.join(sorted(p for p in PARAM_PRIOR_TYPES if prior_supports_unbounded(p)))
        raise ValueError(
            f"'{PARAM_UNBOUNDED_COLUMN}' is set{where}, but the prior is '{prior_type}', which "
            f"has no centre and width to derive a range from. Priors that do: {supported}.")

    loc_name = _prior_param_by_role(prior_type, 'location')
    scale_name = _prior_param_by_role(prior_type, 'scale')
    loc, scale = params.get(loc_name), params.get(scale_name)
    missing = [n for n, v in ((loc_name, loc), (scale_name, scale)) if v is None]
    if missing:
        raise ValueError(
            f"'{PARAM_UNBOUNDED_COLUMN}' is set{where}, so {' and '.join(missing)} must be "
            f"given: without a range there is nothing left to derive them from.")

    span = UNBOUNDED_SIGMA_SPAN * float(scale)
    # A symmetric prior straddles its centre; a one-sided one decays away from its
    # origin in a single direction, so a range centred on that origin would put half
    # the box where the prior has no mass at all.
    if PARAM_PRIOR_TYPES[prior_type].get('support') == 'one_sided':
        return (float(loc), float(loc) + span)
    return (float(loc) - span, float(loc) + span)

# Every `params` entry above names a params_for_id column. Collected once so the parser can
# tell a prior hyper-parameter column from an unrelated one, and so a downstream tool can
# render exactly the fields the chosen prior uses.
PARAM_PRIOR_PARAM_NAMES = tuple(
    spec['name'] for meta in PARAM_PRIOR_TYPES.values() for spec in meta['params']
)

# The CSV columns that become prior_params entries in the JSON structure rather than top-level
# keys. Derived from the prior declarations so the converter cannot miss a newly added
# hyper-parameter (params_for_id JSON, issue #355 follow-up).
PARAMS_FOR_ID_CSV_PRIOR_COLUMNS = tuple(PARAM_PRIOR_PARAM_NAMES)

# What an absent, blank or NaN `prior` entry means -- and what the whole column defaults to
# when params_for_id has no `prior` at all.
DEFAULT_PARAM_PRIOR_TYPE = 'uniform'


def normalise_prior_type(value, row_idx=None):
    """The canonical ``PARAM_PRIOR_TYPES`` key for one ``prior`` cell.

    Blank/NaN means the default. Surrounding whitespace and letter case are
    normalised, so a hand-written 'Normal' resolves to 'normal' instead of
    unbounding the parameter. Anything genuinely unrecognised raises, because
    the alternative -- the historical behaviour -- was to accept it and silently
    drop that parameter's range check.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return DEFAULT_PARAM_PRIOR_TYPE
    text = str(value).strip()
    if not text or text.lower() == 'nan':
        return DEFAULT_PARAM_PRIOR_TYPE
    key = text.lower()
    if key not in PARAM_PRIOR_TYPES:
        where = '' if row_idx is None else f' (params_for_id row {row_idx})'
        raise ValueError(
            f"unknown prior '{text}'{where}. Valid priors are: "
            f"{', '.join(sorted(PARAM_PRIOR_TYPES))}."
        )
    return key


def normalise_prior_params(prior_type, row, row_idx=None):
    """The hyper-parameters for one row's prior, validated against its declaration.

    ``row`` is anything supporting ``.get(name)`` -- a DataFrame row or a plain
    dict. Returns ``{name: float or None}`` for exactly the values this prior
    declares; None means "not stated", which the likelihood turns into the
    documented default (the centre of the range, a sixth of the range) since
    those depend on bounds this function does not own.

    A value supplied for a prior that does not take it is an error, not something
    to ignore: `prior_std` on a uniform row means the user believes they set a
    width, and silently dropping it gives them a different posterior than the one
    they asked for.

    A value declared ``within_bounds`` is checked against the row's own min/max
    when the row carries them. Every prior is truncated to [min, max], so a centre
    outside it describes a peak the sampler can never reach: every draw sits on a
    tail and is pulled to the nearer bound. That is legal arithmetic and almost
    never what was meant, so it is refused here rather than run.
    """
    where = '' if row_idx is None else f' (params_for_id row {row_idx})'
    declared = {spec['name']: spec for spec in PARAM_PRIOR_TYPES[prior_type]['params']}

    for name in PARAM_PRIOR_PARAM_NAMES:
        if name in declared:
            continue
        raw = row.get(name) if hasattr(row, 'get') else None
        if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == '':
            continue
        raise ValueError(
            f"'{name}' was given{where}, but the prior is '{prior_type}', which does not use "
            f"it. {prior_type} takes: {', '.join(declared) if declared else 'no parameters'}."
        )

    out = {}
    for name, spec in declared.items():
        raw = row.get(name) if hasattr(row, 'get') else None
        if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == '':
            out[name] = spec['default']
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"'{name}'{where} must be a number, got {raw!r}.") from exc
        if not np.isfinite(value):
            raise ValueError(f"'{name}'{where} must be finite, got {raw!r}.")
        if spec['positive'] and value <= 0:
            raise ValueError(
                f"'{name}'{where} must be greater than zero, got {value}.")
        if spec.get('within_bounds'):
            bounds = _row_bounds(row)
            if bounds is not None and not (bounds[0] <= value <= bounds[1]):
                raise ValueError(
                    f"'{name}'{where} must lie within the parameter's range "
                    f"[{bounds[0]}, {bounds[1]}], got {value}. Every prior is truncated to "
                    f"that range, so a centre outside it is a peak the sampler can never "
                    f"reach.")
        out[name] = value
    return out


def _row_bounds(row):
    """``(min, max)`` for a params_for_id row, or None when it does not carry them.

    None rather than an error: this function is also called with a bare dict of
    hyper-parameters (a downstream editor validating one row's fields), and a
    caller that cannot supply bounds should still get every other check.
    """
    try:
        lo = row.get('min') if hasattr(row, 'get') else None
        hi = row.get('max') if hasattr(row, 'get') else None
        if lo is None or hi is None:
            return None
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return (lo, hi)


# Single source of truth for the parameter-identification (calibration) methods, i.e. the valid
# values of `param_id_method`. Surfaced to downstream tools (e.g. the CUFLynx settings UI) the
# same way SOLVER_SCHEMA is, so they can populate a calibration-method menu AND the per-method
# settings form without hardcoding either. Each method's `options` lists the `optimiser_options`
# keys it reads (see _OPT_* above). Keep in sync with ParamID.run()'s param_id_method
# dispatch (paramID.py) and the optimiser classes (optimisers.py).
#: Reproducibility. Omitted, the run is as random as it was; set, the candidate sequence is
#: fixed, which is what lets a scaling sweep be compared at equal work (#344).
_OPT_SEED = {'name': 'seed', 'type': 'int', 'default': None, 'required': False,
             'description': ('Random seed. Omitted, the search is unseeded and two runs of the '
                             'same configuration differ; set, two runs at the same MPI rank '
                             'count draw the same candidates. Note the search is still not '
                             'rank-independent: CMA-ES sizes its population from the rank count '
                             'too, so above a few ranks the candidates change.')}

PARAM_ID_METHODS = {
    'genetic_algorithm': {
        'label': 'Genetic algorithm',
        'gradient_based': False,
        'description': 'Gradient-free population-based global search.',
        # This order is the order a front-end lays the form out in, so the stopping rules sit
        # together: the relative one is the same decision as cost_convergence/max_patience, not
        # a separate feature, and is unreadable parked at the far end past the population sizes.
        'options': [_OPT_NUM_CALLS, _OPT_COST_CONVERGENCE, _OPT_MAX_PATIENCE,
                    # Only the GA reads these two, for the same reason it alone reads
                    # objective_function below: a log-posterior objective sits in the hundreds
                    # and never moves by less than an absolute threshold.
                    _OPT_USE_RELATIVE_COST_TOLERANCE, _OPT_RELATIVE_COST_TOLERANCE,
                    _OPT_GA_NUM_ELITE, _OPT_GA_NUM_SURVIVORS,
                    _OPT_GA_NUM_MUTATIONS_PER_SURVIVOR, _OPT_GA_NUM_CROSS_BREED, _OPT_SEED,
                    # Only the GA reads this: it is the one optimiser that can be driven by a
                    # log-posterior (it needs no gradient of it), and the one whose selection
                    # step had to change to cope with the negative costs that produces.
                    _OPT_OBJECTIVE_FUNCTION],
    },
    'CMA-ES': {
        'label': 'CMA-ES',
        'aliases': ['CMAES', 'cmaes'],
        'gradient_based': False,
        'description': 'Covariance-matrix-adaptation evolution strategy (gradient-free).',
        'options': [
            # CMA-ES falls back to a 10000-call budget when none is given (GA requires one).
            {**_OPT_NUM_CALLS, 'default': 10000, 'required': False},
            _OPT_COST_CONVERGENCE, _OPT_MAX_PATIENCE, _OPT_SEED,
        ],
    },
    'bayesian': {
        'label': 'Bayesian optimisation',
        'gradient_based': False,
        'description': 'Surrogate-model Bayesian optimisation (experimental / untested).',
        # The acquisition-function constants (acq_func, n_initial_points, random_state) are
        # currently hardcoded in paramID.py, not user-configurable, so they are not listed here.
        # Bayesian falls back to a 10000-call budget when none is given (param_id_run_script.py);
        # only the genetic algorithm genuinely requires it, so advertise the default here (#277).
        'options': [{**_OPT_NUM_CALLS, 'default': 10000, 'required': False}],
    },
    'sp_minimize': {
        'label': 'Gradient descent (L-BFGS-B)',
        'gradient_based': True,
        'description': ('Local bounded L-BFGS-B. Uses an automatic-differentiation gradient for '
                        'casadi_python, aadc_python, or cellml + CVODE_myokit + do_ad; '
                        'finite differences otherwise.'),
        # The gradient source is the top-level `do_ad` user input, not an optimiser_option; the
        # sources available for a given model_type/solver are exposed by gradient_sources().
        'options': [_OPT_COST_CONVERGENCE],
    },
    'multi_start_sp_minimize': {
        'label': 'Multi-start gradient descent',
        'gradient_based': True,
        'description': ('L-BFGS-B from many scattered starts, so it exploits the gradient while '
                        'still escaping local minima. Same AD gradient sources as sp_minimize.'),
        'options': [
            {'name': 'num_starts', 'type': 'int', 'default': 10, 'required': False,
             'description': 'Number of L-BFGS-B starts scattered across the parameter box '
                            '(defaults to 4 when DEBUG is on).'},
            {'name': 'start_sampling', 'type': 'enum', 'default': 'sobol', 'required': False,
             'choices': ['sobol', 'latin_hypercube', 'random'],
             'description': 'How the start points are sampled across the parameter box.'},
            {'name': 'include_init_point', 'type': 'bool', 'default': True, 'required': False,
             'description': 'Include the parameters-CSV x0 as one of the starts.'},
            {**_OPT_SEED, 'description': 'Seed for the deterministic start sampling.'},
            {'name': 'fd_step', 'type': 'float', 'default': 1e-4, 'required': False,
             'description': 'Finite-difference step used when no AD gradient is available.'},
            {'name': 'no_new_starts_on_convergence', 'type': 'bool', 'default': True,
             'required': False,
             'description': 'Stop launching new starts once one has converged.'},
            {'name': 'convergence_cluster_tol_frac', 'type': 'float', 'default': 0.02,
             'required': False,
             'description': ('Fraction of each parameter range within which two minima are '
                             'treated as the same cluster.')},
            _OPT_COST_CONVERGENCE,
        ],
    },
}

#: What a calibration saves of its best fit, read by every method: the best fit's every model
#: variable per experiment it fits (all_outputs_with_best_param_vals_exp_<e>.npz), which a long
#: protocol makes hundreds of MB (#858).
OUTPUT_OPTIONS = [
    {'name': 'save_all_outputs', 'type': 'bool', 'default': True, 'required': False,
     'description': ('Save the best fit\'s model variables per experiment '
                     '(all_outputs_with_best_param_vals_exp_<e>.npz, and its _plot copy when '
                     'the results are plotted). false saves neither; the calibration\'s plots '
                     'do not need them, but a workflow figure of the best fit does.')},
    {'name': 'all_outputs_variables', 'type': 'list', 'default': None, 'required': False,
     'description': ('The model variables that file keeps ("<vessel>/<variable>" or '
                     '"<component>/<variable>"), besides time and the obs_data operands, which '
                     'it always keeps so the best-fit figures can be drawn. Omitted, it keeps '
                     'every variable.')},
]
for _meta in PARAM_ID_METHODS.values():
    _meta['options'] = _meta['options'] + OUTPUT_OPTIONS


def valid_param_id_methods():
    """All accepted `param_id_method` strings: canonical names plus their aliases."""
    names = []
    for canonical, meta in PARAM_ID_METHODS.items():
        names.append(canonical)
        names.extend(meta.get('aliases', []))
    return names


def param_id_method_options(param_id_method):
    """The `optimiser_options` settings a given `param_id_method` accepts (aliases resolved), for
    tools that auto-populate a per-method settings form. Returns the list of option descriptor
    dicts (see PARAM_ID_METHODS); an empty list for an unknown method."""
    for canonical, meta in PARAM_ID_METHODS.items():
        if param_id_method == canonical or param_id_method in meta.get('aliases', []):
            return meta.get('options', [])
    return []


def uq_options(library=None):
    """The `UQ_options` settings a given sampler `library` reads, for tools that auto-populate
    the UQ settings form.

    The samplers do not take the same settings: `num_tune` and `pymc_method` are pyMC's alone,
    and `_build_sampler` passes them to no other backend. Until now that was said only in each
    description ("Ignored by emcee"), which a form cannot act on -- so an emcee user was offered
    a tuning count that nothing would read and a pyMC algorithm that would not run, and had no
    way to tell those apart from the settings that do apply.

    A descriptor carrying `libraries` applies to those backends only; one without it applies to
    every backend, which is the common case and keeps the annotation to the exceptions. Returns
    every option when `library` is None, so a caller wanting the whole schema (or a tool that
    has not chosen a backend yet) still gets it.

    Unknown library names return the library-agnostic options rather than nothing: a front-end
    on a newer CA than its schema knows should degrade to the settings that are certainly
    right, not to an empty form.
    """
    options = ANALYSIS_OPTIONS['uq']['options']
    if library is None:
        return list(options)
    return [opt for opt in options
            if 'libraries' not in opt or library in opt['libraries']]


def solver_info_fields(solver):
    """The `solver_info` settings a given solver accepts (see SOLVER_INFO_FIELDS), for tools that
    auto-populate the solver settings form. Empty list for an unknown solver."""
    return SOLVER_INFO_FIELDS.get(solver, [])


def _gradient_sources(model_type, solver=None, method=None, use_emulator=False):
    """The gradient sources available for the gradient-based param-id methods (`sp_minimize`,
    `multi_start_sp_minimize`) with this `model_type` + `solver` (+ optional integrator `method`),
    for a front-end that offers a "Gradient" menu without hardcoding CA's rules.

    Each descriptor:
      * ``value``  -- 'FD' | 'AD' | 'FSA' (the UI selector value)
      * ``label``  -- human-readable name
      * ``do_ad``  -- the top-level ``do_ad`` user-input flag CA needs for this source. There is
                      no per-method "gradient" option in CA: AD vs finite differences is chosen by
                      ``do_ad``, and which analytic backend runs follows from model_type/solver.
                      Finite differences is ``do_ad`` False; every analytic source is ``do_ad`` True.
      * ``requires_all_differentiable`` -- True only for CasADi AD, which needs every operation in
                      the specific model to be differentiable. That is a per-model runtime property
                      (not knowable from model_type/solver alone), so a caller that has loaded the
                      model should gate the source on it -- e.g. via ``is_circulatory_differentiable``
                      over the cost/operation funcs. All other sources are False.
      * ``description``

    The analytic source, if any, follows exactly ``ParamID.get_gradient`` dispatch (and
    ``AD_GRADIENT_MODEL_TYPES`` / ``fsa_gradient_available`` in the optimisers):
      * ``casadi_python``               -> symbolic CasADi AD
      * ``aadc_python``                 -> AADC tape AD (needs a Matlogica licence at runtime)
      * ``cellml`` + ``CVODE_myokit`` -> Myokit CVODES forward sensitivity (FSA)
      * otherwise                       -> finite differences only
    Finite differences is always available. This is the single source of truth these rules were
    previously duplicated from in downstream tools (e.g. CUFLynx); keep it in step with
    get_gradient.

    ``use_emulator`` (issue #333) collapses the menu to finite differences alone: the analytic
    arms differentiate the real model, and an emulator run is not evaluating it.

    When ``method`` (the integrator plugin) is given, the analytic source is additionally gated on
    per-integrator suitability (``SOLVER_SCHEMA['ad_suitable_methods']`` /
    ``['fsa_suitable_methods']``): an AD descriptor is omitted for a method its backend cannot
    differentiate, and FSA for a non-FSA method. ``method=None`` leaves the source ungated.
    Issue #298.

    Each descriptor also carries ``default``: True for the one source to pre-select for this
    model -- its analytic source when it has one (CasADi AD for casadi_python, Myokit FSA for
    cellml + CVODE_myokit, AADC AD for aadc_python), else FD. ``default_gradient_source``
    returns its value.
    """
    sources = [{
        'value': 'FD', 'label': 'Finite difference', 'do_ad': False,
        'requires_all_differentiable': False,
        'description': ('Central finite differences of the cost; works for any model_type, at '
                        'the cost of extra simulations per gradient.'),
    }]
    if use_emulator:
        # Every analytic arm differentiates the real model, which is not the function an
        # emulator run evaluates -- offering one would mean descending a different function
        # than the cost reports. FD on the emulator is exact for what is being minimised, and
        # costs 2M matrix multiplies rather than 2M simulations (#333).
        return sources
    if model_type == 'casadi_python':
        casadi_methods = SOLVER_SCHEMA['methods_by_solver']['casadi_integrator']
        ad_suitable = SOLVER_SCHEMA['ad_suitable_methods']['casadi_integrator']
        # Gate only a *known* casadi_integrator method that is AD-unsuitable (none at present);
        # an unknown or unspecified method leaves AD offered.
        if method is None or method not in casadi_methods or method in ad_suitable:
            sources.append({
                'value': 'AD', 'label': 'Automatic differentiation (CasADi)', 'do_ad': True,
                'requires_all_differentiable': True,
                'description': ('Exact symbolic CasADi gradient. Requires every operation in the '
                                'model to be differentiable.'),
            })
    elif model_type == 'aadc_python':
        aadc_methods = SOLVER_SCHEMA['methods_by_solver']['aadc_semi_implicit']
        aadc_ad_suitable = SOLVER_SCHEMA['ad_suitable_methods']['aadc_semi_implicit']
        # Gate only a *known* aadc method the tape cannot record (adaptive_rk45); an unknown or
        # unspecified method leaves AD offered, matching the casadi branch above.
        if method is not None and method in aadc_methods and method not in aadc_ad_suitable:
            return sources
        sources.append({
            'value': 'AD', 'label': 'Automatic differentiation (AADC)', 'do_ad': True,
            'requires_all_differentiable': False,
            'description': 'Exact AADC tape gradient (requires a Matlogica AADC licence at runtime).',
        })
    elif model_type == 'cellml' and solver == 'CVODE_myokit':
        solver_methods = SOLVER_SCHEMA['methods_by_solver'].get(solver, [])
        fsa_suitable = SOLVER_SCHEMA['fsa_suitable_methods'].get(solver, [])
        if method is None or method not in solver_methods or method in fsa_suitable:
            sources.append({
                'value': 'FSA', 'label': 'Forward sensitivity (Myokit CVODES)', 'do_ad': True,
                'requires_all_differentiable': False,
                'description': ('Myokit CVODES forward-sensitivity gradient; the analytic gradient '
                                'path for stiff cellml models.'),
            })
    return sources


def gradient_sources(model_type, solver=None, method=None, use_emulator=False):
    sources = _gradient_sources(model_type, solver, method, use_emulator)
    default = sources[-1]  # the analytic source when there is one, else FD
    for source in sources:
        source['default'] = source is default
    return sources


gradient_sources.__doc__ = _gradient_sources.__doc__


def default_gradient_source(model_type=DEFAULT_MODEL_TYPE, solver=None, method=None,
                            use_emulator=False):
    """The value ('AD', 'FSA' or 'FD') of the default gradient source of this model (see
    gradient_sources). Defaults to the default model_type and its solver."""
    if solver is None:
        solver = SOLVER_SCHEMA['default_solver_by_model_type'].get(model_type)
    return next(src['value'] for src in gradient_sources(model_type, solver, method, use_emulator)
                if src['default'])


# Settings blocks for the non-calibration analysis modes (sensitivity, MCMC, identifiability), in
# the same descriptor shape as a param_id method's `options`, so a tool can auto-populate their
# settings forms too. Each entry gives the enabling top-level flag (`enable_flag`), the
# user_inputs key holding the block (`options_key`), and the option descriptors the mode reads.
# A descriptor with `methods` is read only when the mode's `method` option is one of them (a
# form shows and sends it for those methods only); one without is read by every method.
# Keep in sync with sensitivityAnalysis.py / paramID.py (MCMC) / identifiabilityAnalysis.py.
ANALYSIS_OPTIONS = {
    'sensitivity_analysis': {
        'label': 'Sobol sensitivity analysis',
        'enable_flag': 'do_sensitivity',
        'options_key': 'sa_options',
        'options': [
            {'name': 'method', 'type': 'enum', 'default': 'sobol', 'required': False,
             'choices': ['sobol', 'local'],
             'description': ('Sensitivity method: global variance-based Sobol indices, or '
                             '"local" derivative-based sensitivities (see gradient_method '
                             'for which backends can produce them).')},
            # Only read by method 'local'. Declared so downstream tools offer the choice
            # rather than hardcoding it, and so FD is something the user picks by name: it
            # costs 2M simulations and its accuracy depends on a step size the analytic arms
            # do not have, so it must never stand in silently for them. The arms carry their
            # own names -- AD / FSA, the same vocabulary as gradient_sources() and the Laplace
            # gradient_source -- because only an explicit name can be offered, disabled, or
            # reported back by a UI; each validates against the backend rather than being
            # silently reinterpreted.
            {'name': 'gradient_method', 'type': 'enum', 'default': 'auto', 'required': False,
             'methods': ['local'],
             'choices': ['auto', 'AD', 'FSA', 'FD'],
             'description': ('For method "local": how to differentiate. "auto" picks the '
                             "backend's own analytic arm and fails where there is none; "
                             '"AD" is the exact CasADi jacobian (casadi_python); "FSA" is '
                             'Myokit CVODES forward sensitivities (cellml + '
                             'CVODE_myokit + do_ad); "FD" is central finite differences, '
                             'which works on any backend that runs a forward simulation, at '
                             '2M simulations for M parameters.')},
            # Only read by method 'local' with gradient_method 'FD'. Declared because it is
            # not a tuning detail: on Lotka-Volterra, moving it from 1e-3 to 1e-2 changes a
            # sensitivity coefficient by up to 48%, since `max` of an oscillating trace is a
            # rough functional. A number that swings the answer that far belongs to the user.
            {'name': 'fd_rel_step', 'type': 'float', 'default': 1e-3, 'required': False,
             'methods': ['local'],
             'description': ('For method "local" with gradient_method "FD": the finite-'
                             'difference step, relative to each parameter. Too large and it '
                             'measures curvature rather than the derivative; too small and '
                             'solver noise dominates.')},
            # enum, not str: sobol_SA.generate_samples dispatches on exactly these two
            # and raises ValueError on anything else, so a free string only lets a
            # typo through to run time.
            {'name': 'sample_type', 'type': 'enum', 'default': 'saltelli', 'required': False,
             'methods': ['sobol'],
             'choices': ['saltelli', 'sobol'],
             'description': 'SALib sampling scheme: saltelli or sobol.'},
            # Real default lives in the fill-in block below (sets 32 when absent), so the schema
            # must advertise it rather than an empty required field (see issue #277).
            {'name': 'num_samples', 'type': 'int', 'default': 32, 'required': False,
             'methods': ['sobol'],
             'description': ('Base sample count; the actual number of runs is num_samples*(2M+2) '
                             'for Sobol, where M is the number of parameters.')},
            # Read by sobol_SA.run_local_jacobian (sobolSA.JACOBIAN_DEFAULTS), for the PCA
            # reduction's redundancy check.
            {'name': 'jacobian_points', 'type': 'int', 'default': 8, 'required': False,
             'methods': ['sobol'],
             'description': ('For method "sobol": how many of the Saltelli base points the run '
                             'also takes local derivatives at, for a "pca" parameter '
                             "reduction's redundancy_check. 0 skips them.")},
            {'name': 'jacobian_location', 'type': 'enum', 'default': 'base_points',
             'methods': ['sobol'],
             'required': False, 'choices': ['base_points', 'centre'],
             'description': ('Where the local derivatives are taken: at jacobian_points base '
                             'points, or at the centre of the box only.')},
            {'name': 'jacobian_scheme', 'type': 'enum', 'default': 'central', 'required': False,
             'methods': ['sobol'],
             'choices': ['central', 'forward'],
             'description': ('central (2 runs per parameter and point) or forward (1) '
                             'differences.')},
            {'name': 'jacobian_step', 'type': 'float', 'default': 1e-2, 'required': False,
             'methods': ['sobol'],
             'description': ('The difference step: in ln(parameter), or, for bounds that '
                             'straddle 0, as a fraction of the range.')},
            {'name': 'jacobian_check_steps', 'type': 'bool', 'default': True,
             'methods': ['sobol'],
             'required': False,
             'description': ('Also take the derivatives with half the step (twice the runs), so '
                             'a reduction can leave out points where they disagree '
                             '(redundancy_converged_only). Set false, with '
                             'redundancy_converged_only: false, to halve the derivative runs.')},
            # Read by sobol_SA (both methods go through it for their options) and by
            # run_local_sensitivity. Off, the outputs are exactly the data_item features, as
            # they always were.
            {'name': 'include_prediction_items', 'type': 'bool', 'default': False,
             'required': False,
             'description': ('Also report the sensitivity of the obs_data prediction_items that '
                             'are scalar features, as extra outputs labelled by their '
                             'data_item_name: an item with an operation and data_type '
                             'constant, or no data and a reducing operation such as max. The '
                             'others (no operation, or a series) are skipped with a warning '
                             'naming them. A feature measured in an experiment with no '
                             'data_items makes the SA simulate that experiment too. With use_emulator, the emulator must have been trained with '
                             'emulator_settings.include_prediction_items.')},
        ],
    },
    # Named 'uq' rather than 'mcmc' because MCMC is one method of uncertainty quantification, not
    # the whole of it: 'method' below is the seam other UQ methods (SMC, surrogate/history
    # matching -- #333/#334) are added at, the same way sa_options and ia_options already select
    # their method.
    'uq': {
        'label': 'Uncertainty quantification',
        'enable_flag': 'do_uq',
        'options_key': 'UQ_options',
        'options': [
            {'name': 'method', 'type': 'enum', 'default': 'mcmc', 'required': False,
             'choices': ['mcmc', 'laplace'],
             'description': "Uncertainty-quantification method. 'mcmc' samples the posterior "
                            "from the best fit; 'laplace' approximates it there by a Gaussian "
                            'from the Hessian of the cost (ia_options configure that), without '
                            'sampling.'},
            {'name': 'library', 'type': 'enum', 'default': 'emcee', 'required': False,
             'methods': ['mcmc'],
             'choices': ['emcee', 'pymc'],
             'description': 'Sampler backend for method=mcmc. emcee is the built-in affine '
                            'invariant ensemble sampler; pymc adds Metropolis and sequential '
                            'Monte Carlo and needs the optional [uq] extra.'},
            {'name': 'num_steps', 'type': 'int', 'default': 5000, 'required': False,
             'methods': ['mcmc'],
             'description': 'Number of MCMC steps per walker.'},
            {'name': 'num_samples', 'type': 'int', 'default': 2000, 'required': False,
             'methods': ['laplace'],
             'description': "method 'laplace' in a calibration workflow's uq step: the draws of "
                            'the Gaussian it stores as its distribution (those outside the '
                            'params_for_id bounds are dropped).'},
            {'name': 'posterior_predictive', 'type': 'bool', 'default': True, 'required': False,
             'description': "A calibration workflow's uq step: after the MCMC or Laplace "
                            'approximation, run the posterior predictive check '
                            '(param_id.posterior_predictive): the model at posterior draws, '
                            'and how often the data lies inside their intervals. Written in '
                            "the step's posterior_predictive directory."},
            {'name': 'posterior_predictive_samples', 'type': 'int', 'default': 100,
             'required': False,
             'description': 'The posterior draws the posterior predictive check simulates.'},
            {'name': 'num_walkers', 'type': 'int', 'default': None, 'required': False,
             'methods': ['mcmc'],
             'description': 'Number of ensemble walkers (defaults to 2 * number of parameters).'},
            {'name': 'burn_in', 'type': 'float', 'default': 0.5, 'required': False,
             'methods': ['mcmc'],
             'description': 'Samples discarded before the chain is used. A value below 1 is a '
                            'fraction of num_steps; 1 or above is a number of steps.'},
            # Read by MCMC._build_sampler for the pymc backend. It was read but not
            # advertised, which is the same defect as advertising a setting nothing reads, only
            # inverted: the knob exists and matters (it triples the iteration count at its
            # default) but no front-end could discover or change it.
            {'name': 'num_tune', 'type': 'int', 'default': 1000, 'required': False,
             'methods': ['mcmc'],
             'libraries': ['pymc'],
             'description': 'Tuning (warm-up) draws the pymc backend discards before sampling. '
                            'Ignored by emcee, which tunes as it goes. These are on top of '
                            'num_steps, so 1000 tune plus 500 draws is 1500 iterations.'},
            # The backend's other undeclared setting, and the one that changes the answer rather
            # than what it costs to get it. Same defect as num_tune above: _build_sampler reads
            # it with a hardcoded fallback, so it sat at 'mcmc' with nothing able to reach it.
            {'name': 'pymc_method', 'type': 'enum', 'default': 'mcmc', 'required': False,
             'methods': ['mcmc'],
             'choices': ['mcmc', 'smc'],
             'libraries': ['pymc'],
             'description': "pyMC sampling algorithm: 'mcmc' is Metropolis, 'smc' is sequential "
                            'Monte Carlo, which can cross a low-probability region between modes '
                            'that Metropolis gets stuck on one side of. Ignored by emcee.'},
            {'name': 'chain_save_every', 'type': 'int', 'default': 50, 'required': False,
             'methods': ['mcmc'],
             'description': 'Steps between writes of the partial chain to mcmc_chain.npy, so a '
                            'running chain can be watched and a cancelled one is not lost. 0 '
                            'saves only at the end, which a very wide chain on a slow shared '
                            'filesystem may prefer. Under pymc it counts post-tuning draws and '
                            "the partial chain holds rank 0's draws so far as a single walker; "
                            "pymc_method 'smc' has no per-draw hook, so it saves only at the "
                            'end whatever this is set to.'},
        ],
    },
    # Read by libcuflynx.sensitivity_analysis.parameter_reduction.ParamReduction.from_options,
    # which takes its option names and defaults from here. It reads a Sobol run's saved files
    # (sensitivity_dir) and writes the params_for_id of the parameters it keeps.
    'param_reduction': {
        'label': 'Parameter reduction',
        'enable_flag': 'do_param_reduction',
        'options_key': 'param_reduction_options',
        'options': [
            {'name': 'method', 'type': 'enum', 'default': 'pca', 'required': False,
             'choices': ['pca', 'sobol', 'manual'],
             'description': ('How to choose the parameters to calibrate from a Sobol analysis, '
                             'or "manual": the parameters named in "parameters", chosen by hand '
                             'for the "reason" given, with no Sobol analysis read. '
                             '"pca": PCA of the Sobol outputs (scaled by their obs_data std and '
                             'weight), Sobol indices of each mode, then one parameter per mode '
                             'that moves the data by more than its noise, largest mode first. '
                             '"sobol": the n_params parameters with the highest index over the '
                             'outputs, by criterion.')},
            {'name': 'n_params', 'type': 'int', 'default': None, 'required': False,
             'methods': ['pca', 'sobol'],
             'description': ('How many parameters to keep. For "pca" at most this many (default: '
                             'one per informative mode); "sobol" needs it.')},
            {'name': 'index_type', 'type': 'enum', 'default': 'ST', 'required': False,
             'methods': ['pca', 'sobol'],
             'choices': ['ST', 'S1'],
             'description': 'Rank by total (ST) or first-order (S1) Sobol indices.'},
            {'name': 'criterion', 'type': 'enum', 'default': 'max', 'required': False,
             'methods': ['sobol'],
             'choices': ['max', 'mean'],
             'description': ('For "sobol": a parameter\'s score over the outputs, the max or the '
                             'mean of its index.')},
            {'name': 'threshold', 'type': 'float', 'default': None, 'required': False,
             'methods': ['sobol'],
             'description': 'For "sobol": parameters scoring below it are dropped.'},
            {'name': 'min_mode_std', 'type': 'float', 'default': 1.0, 'required': False,
             'methods': ['pca'],
             'description': ('For "pca": a mode is informative when its standard deviation over '
                             'the Sobol samples is at least this many obs_data stds. Below it, '
                             'the mode moves the data by less than the noise. The samples fill the whole '
                             'prior box, so this is a global, prior-wide measure, not local to the '
                             'fit.')},
            {'name': 'variance_fraction', 'type': 'float', 'default': 1.0, 'required': False,
             'methods': ['pca'],
             'description': ('For "pca": only the leading modes that together explain this '
                             'fraction of the scaled output variance are considered. The default 1 is no '
                             'relative cut: every mode above min_mode_std counts. A smaller '
                             'value ignores the noise, so it can drop a small mode the data '
                             'resolve.')},
            {'name': 'min_index', 'type': 'float', 'default': 0.05, 'required': False,
             'methods': ['pca'],
             'description': ('For "pca": with redundancy_check, a parameter whose largest index '
                             'over the informative modes is below this is not a candidate. '
                             'Without it, a mode whose largest index among the parameters not '
                             'yet kept is below this is skipped; no free parameter drives it.')},
            {'name': 'redundancy_check', 'type': 'bool', 'default': True, 'required': False,
             'methods': ['pca'],
             'description': ('For "pca": keep a parameter only if its effect on the informative '
                             'modes over its prior range, after removing what the parameters '
                             'already kept explain, is at least min_mode_std noise stds. The '
                             'effects come from the local derivatives the Sobol run saves at '
                             'sa_options.jacobian_points of its base points. Parameters that move the '
                             'data the same way (a product, a ratio, a scaling symmetry) are '
                             'then kept once. Off: one parameter per informative mode, which '
                             'does not reduce when the outputs are a time course with more modes '
                             'than parameters.')},
            {'name': 'redundancy_statistic', 'type': 'enum', 'default': 'median', 'required': False,
             'methods': ['pca'],
             'choices': ['rms', 'median'],
             'description': ('For "pca" with redundancy_check: how a parameter\'s unexplained '
                             'effect at the Jacobian points is summarised: rms (any point where '
                             'it is unexplained counts) or median (most points must agree).')},
            {'name': 'redundancy_converged_only', 'type': 'bool', 'default': True,
             'methods': ['pca'],
             'required': False,
             'description': ('For "pca" with redundancy_check: leave out Jacobian points where '
                             'the derivatives at the step and half of it differ by more than '
                             'redundancy_convergence_tol. Needs sa_options.jacobian_check_steps.')},
            {'name': 'redundancy_convergence_tol', 'type': 'float', 'default': 0.1,
             'methods': ['pca'],
             'required': False,
             'description': ('For redundancy_converged_only: the largest change between the two '
                             'steps, relative to the effect (or to min_mode_std, if larger).')},
            {'name': 'parameters', 'type': 'list', 'default': None, 'required': False,
             'methods': ['manual'],
             'description': ('For "manual" (which needs it): the parameters to keep, each named '
                             'as its params_for_id entry is labelled ("heart/E_lv_A"; a grouped '
                             'entry\'s names joined by "+"; a modifier\'s name).')},
            {'name': 'reason', 'type': 'str', 'default': None, 'required': False,
             'methods': ['manual'],
             'description': 'For "manual" (which needs it): why these parameters were chosen.'},
            {'name': 'sensitivity_dir', 'type': 'str', 'default': None, 'required': False,
             'description': ('The Sobol run to read (its output_dir). Default: '
                             'sa_options.output_dir. In a calibration workflow, the '
                             'sensitivity_from step\'s.')},
            {'name': 'output_dir', 'type': 'str', 'default': None, 'required': False,
             'description': ('Where reduced_params_for_id.json and the reduction\'s report go. '
                             'Default: <sensitivity_dir>/param_reduction. A relative path is '
                             'under sensitivity_dir.')},
        ],
    },
    'identifiability_analysis': {
        'label': 'Identifiability analysis',
        'enable_flag': 'do_ia',
        'options_key': 'ia_options',
        'options': [
            {'name': 'method', 'type': 'enum', 'default': 'Laplace', 'required': True,
             'choices': ['Laplace', 'profile_likelihood'],
             'description': 'Identifiability method: Laplace approximation or profile likelihood.'},
            # The source for the Laplace Hessian. 'FD' uses sub_method below (a finite-difference
            # Hessian of the log-posterior). 'AD'/'FSA' build the Fisher information matrix
            # J^T diag(1/std^2) J from the analytic observable sensitivities (CasADi jacobian for
            # casadi_python, Myokit CVODES for cellml + CVODE_myokit) -- i.e. the same
            # sources gradient_sources(model_type, solver) advertises for calibration. Which of
            # AD/FSA is actually usable follows from model_type/solver, so a front-end should
            # offer only gradient_sources(...)'s values (plus FD); an unavailable choice raises.
            {'name': 'gradient_source', 'type': 'enum', 'default': 'FD', 'required': False,
             'methods': ['Laplace'],
             'choices': ['FD', 'AD', 'FSA'],
             'description': ('Source for the Laplace Hessian: FD (finite-difference sub_method), '
                             'AD (exact CasADi, casadi_python), or FSA (Myokit CVODES Fisher '
                             'information, cellml + CVODE_myokit). See '
                             'gradient_sources(model_type, solver) for what the current model '
                             'supports.')},
            # enum, not str: utility_funcs.calculate_hessian dispatches on these. Only consulted
            # when gradient_source is 'FD'. 'AD' is a fourth branch there but raises
            # NotImplementedError, so it is deliberately not offered; any other value falls back
            # to plain finite differences with only a printed warning, which a free string invites.
            {'name': 'sub_method', 'type': 'enum', 'default': 'parabola_fit', 'required': False,
             'methods': ['Laplace'],
             'choices': ['parabola_fit', 'numdifftools_finite_diff'],
             'description': 'Finite-difference Hessian method for the Laplace approximation '
                            '(used when gradient_source is FD).'},
            # The three profile_likelihood settings, read by
            # ProfileLikelihood.profile_likelihood_options, which takes its defaults from here.
            {'name': 'num_points', 'type': 'int', 'default': 50, 'required': False,
             'methods': ['profile_likelihood'],
             'description': 'Profile likelihood: held values per parameter sweep (>= 2). Each '
                            'is a full re-calibration of the other parameters.'},
            {'name': 'range_factor', 'type': 'float', 'default': 0.2, 'required': False,
             'methods': ['profile_likelihood'],
             'description': 'Profile likelihood: sweep half-width either side of the best fit, '
                            'as a fraction of the parameter\'s [min, max] range (0 < x <= 1). '
                            'The sweep is clipped to [min, max].'},
            {'name': 'optimiser_options', 'type': 'dict', 'default': None, 'required': False,
             'methods': ['profile_likelihood'],
             'description': 'Profile likelihood: optimiser_options merged over the '
                            'calibration\'s for each re-calibration, e.g. a smaller '
                            'num_calls_to_function.'},
        ],
    },
    # Emulation is the odd one out among these modes: it has a *train* step and a *use* step,
    # so it carries a second flag. `enable_flag` (do_emulation) trains an emulator against the
    # solver named by `solver`; `use_flag` (use_emulator) makes calibration, SA, MCMC and IA
    # evaluate the trained emulator instead of that solver. They are independent -- training
    # once and then using it across several runs is the normal shape (#333).
    # `group` / `group_label` name the heading a front end shows this mode under: an emulator
    # is one kind of surrogate (a reduced-order model, run as an external_python model, is the
    # other and has no settings here).
    'emulation': {
        'label': 'Emulator',
        'group': 'surrogate',
        'group_label': 'Surrogate',
        'enable_flag': 'do_emulation',
        'use_flag': 'use_emulator',
        'options_key': 'emulator_settings',
        'options': [
            {'name': 'emulator_dir', 'type': 'str', 'default': None, 'required': False,
             'description': ('Directory holding the trained emulator. Defaults to '
                             '<param_id_output_dir>/emulators/<file_prefix>_<obs_prefix>. A '
                             'relative one is taken from the folder of the yaml '
                             'user_inputs_path_override names.')},
            # Not a preference so much as an escape hatch. joblib is what autoemulate
            # itself writes and reads, but some fitted emulators hold an uninitialised
            # C-extension descriptor (`_abc._abc_data`) that pickle cannot take apart,
            # and `joblib.dump` then kills the training run *after* every simulation has
            # been paid for (issue #468). 'auto' tries joblib, then cloudpickle, then
            # dill, and records which one wrote the bundle -- that library is then needed
            # wherever it is read. None of the three is a superset: measured on
            # autoemulate 2.1.2, dill FAILS on torch-backed emulators that joblib saves
            # fine (a PyCapsule it recurses on), so switching to it outright -- the fix
            # #468 proposes -- would break the common case to fix the rare one.
            {'name': 'model_serialiser', 'type': 'enum', 'default': 'auto', 'required': False,
             'choices': ['auto', 'joblib', 'cloudpickle', 'dill'],
             'description': ('How the fitted emulator is pickled: auto (joblib, then '
                             'cloudpickle, then dill, until one works), or one of those '
                             'named outright. Change it if training fails with "cannot '
                             'pickle" while saving.')},
            # A str rather than a list: descriptor types are scalar, and the accepted names are
            # a runtime property of the installed autoemulate, discoverable through
            # emulators.emulator_trainer.emulator_model_names() -- so a tool offers that list
            # and joins the selection with commas, instead of a menu hardcoded here.
            {'name': 'models', 'type': 'str', 'default': 'default', 'required': False,
             'description': ('Which emulators to fit and compare: "default" for autoemulate\'s '
                             'default set, "all" for every registered one, or a comma-separated '
                             'list of names (see emulator_model_names()).')},
            {'name': 'num_train_samples', 'type': 'int', 'default': 128, 'required': False,
             'description': ('Number of simulations run to build the training set. This is the '
                             'up-front cost the emulator has to earn back.')},
            # The only setting here that skips the simulations. Training is two costs -- the
            # N truth-model runs (minutes to hours, and the whole reason emulators exist) and
            # the fit (seconds) -- and without this every attempt at a different emulator or a
            # different fit setting pays the first one again for samples already on disk.
            {'name': 'reuse_samples', 'type': 'bool', 'default': False, 'required': False,
             'description': ('Refit using the design and simulated features already saved in '
                             'emulator_dir (training_data.npz) instead of running the '
                             'simulations again: the setting for trying a different "models", '
                             'test_fraction, n_iter, n_splits, min_r2 or random_seed without '
                             'paying for the truth-model runs a second time. It runs no new '
                             'simulations, so num_train_samples, sample_type and '
                             'log_scale_params are ignored -- the saved design is what gets '
                             'fitted, however many points it holds -- and it needs a previous '
                             'training run in emulator_dir, so the first run must have '
                             'reuse_samples false. Refused when the parameter bounds, '
                             'obs_data, protocol or model have changed since those samples '
                             'were simulated: retrain with reuse_samples false instead.')},
            # enum, not str: EmulatorTrainer.design dispatches on exactly these three and
            # raises ValueError on anything else, so a free string only defers a typo to
            # run time -- after the model has been generated.
            {'name': 'sample_type', 'type': 'enum', 'default': 'sobol', 'required': False,
             'choices': ['sobol', 'latin_hypercube', 'random'],
             'description': ('Design of experiments over the params_for_id box. Same vocabulary '
                             'as optimiser_options.start_sampling.')},
            {'name': 'num_stages', 'type': 'int', 'default': 1, 'required': False,
             'description': ('How many sampling stages the design is drawn in. 1 (the '
                             'default) is the single-stage design described by sample_type, '
                             'and nothing changes. Above 1, num_train_samples is split by '
                             'frac_per_stage and each share is drawn with its own '
                             'method_per_stage entry -- which is what lets a later stage '
                             'place its points using the features the earlier stages '
                             'actually returned, instead of over the box in ignorance of '
                             'the response.')},
            # Comma-separated strings for the same reason `models` is one: descriptor types
            # are scalar, so a form-driven tool has only a string to offer. A hand-written
            # yaml can give a real list and both are accepted.
            {'name': 'frac_per_stage', 'type': 'str', 'default': None, 'required': False,
             'per_stage': True,
             'description': ('Share of num_train_samples for each stage, as a list or a '
                             'comma-separated string with one entry per stage, adding up to '
                             '1 (e.g. "0.6,0.4"). Defaults to an even split.')},
            # item_choices, not choices: the value is a list, so a tool renders one
            # menu per stage from this rather than a single menu for the whole setting.
            # Listed here so a method added to CA appears in those menus without a
            # change on the tool's side.
            {'name': 'method_per_stage', 'type': 'str', 'default': None, 'required': False,
             'item_choices': ['sobol', 'latin_hypercube', 'random', 'gradient_weighted',
                              'error_weighted'],
             'per_stage': True,
             'description': ('How each stage draws its points, one entry per stage (e.g. '
                             '"sobol,gradient_weighted"). sobol, latin_hypercube and '
                             'random spread points over the box; gradient_weighted and '
                             'error_weighted place them using what the earlier stages '
                             'simulated, and so cannot come first. Defaults to sample_type '
                             'for the first stage and gradient_weighted for the rest. '
                             'gradient_weighted draws between the pairs of neighbouring '
                             'samples whose features differ most, which resolves a '
                             'threshold an even design straddles -- a neuron that only '
                             'fires above a rheobase, say. error_weighted cross-validates '
                             'a cheap radial-basis surrogate over the samples so far, '
                             'interpolates its error across the whole box, and draws '
                             'against that, so it can propose points nowhere near an '
                             'existing sample and does not need the response to be steep '
                             'to find it hard. Both can only sharpen structure an earlier '
                             'stage already found, so leave the first stage big enough to '
                             'find it. Note that clustering points across a discontinuity '
                             'helps a model that can represent one (a forest, or the '
                             'classifier half of a two_phase emulator) and HURTS a smooth '
                             'global fit, which rings around the jump -- so match the '
                             'stage to the emulator in models.')},
            {'name': 'weight_per_stage', 'type': 'str', 'default': None, 'required': False,
             'per_stage': True,
             'description': ('How strongly each stage follows its own scores, as a list, a '
                             'comma-separated string, or one value for every stage. 0 '
                             'ignores them and makes the stage a plain random top-up; 0.5 '
                             'spreads half the probability uniformly and distributes half '
                             'by score; 1 (the default) draws in proportion to the scores; '
                             'above 1 raises them to that power, concentrating harder on '
                             'the worst regions and covering fewer of them. Ignored by the '
                             'space-filling methods, which have no scores.')},
            {'name': 'log_scale_params', 'type': 'bool', 'default': False, 'required': False,
             'description': ('Space the design logarithmically in each parameter. Worth setting '
                             'when a bound spans decades; requires every min to be positive.')},
            {'name': 'random_seed', 'type': 'int', 'default': 0, 'required': False,
             'description': 'Seed for the design and the fit, so a training run is repeatable.'},
            {'name': 'test_fraction', 'type': 'float', 'default': 0.2, 'required': False,
             'description': ('Fraction of the design held out and never trained on, which is '
                             'what the reported R2/RMSE are measured against.')},
            {'name': 'n_splits', 'type': 'int', 'default': 5, 'required': False,
             'description': 'Cross-validation folds autoemulate uses when comparing emulators.'},
            {'name': 'n_iter', 'type': 'int', 'default': 10, 'required': False,
             'description': 'Hyper-parameter settings sampled per emulator during tuning.'},
            # The classifier halves of a two_phase_/multi_phase_ emulator had no search at
            # all while the regression halves got n_iter tuned draws each -- and on an
            # obs_data where half the items are counts, the untuned half is the one doing
            # most of the damage. 1 reproduces the untuned behaviour exactly.
            {'name': 'classifier_n_iter', 'type': 'int', 'default': 4, 'required': False,
             'description': ('Configurations tried per classifier in a two-phase or '
                             'multi-phase emulator, scored by cross-validated log loss. '
                             '1 means sklearn defaults only, as before.')},
            # What the fit is *selected on*. 'r2' is the default because it is what every
            # existing bundle was chosen by, and changing that silently would make two runs
            # of the same config incomparable. 'cost' measures each feature's error in units
            # of its own obs_data sigma and weights it the way the cost does -- the currency
            # the emulator is actually used in. R2 divides by the feature's spread across
            # the design, which has no relationship to the cost: a worst-feature R2 of
            # 0.9943 has been measured alongside the cost understated 4.1x.
            {'name': 'tuning_metric', 'type': 'enum', 'default': 'r2', 'required': False,
             'choices': ['r2', 'cost'],
             'description': ('Metric the hyper-parameter search and the choice between '
                             'emulator families are decided by. r2 is autoemulate\'s own '
                             'default; cost weights each feature by 1/sigma from the '
                             'obs_data, which is the scale the cost is denominated in.')},
            # The refusal that makes the rest of it safe. An emulator below this is not slower
            # or noisier -- it is confidently wrong, and nothing downstream can tell.
            {'name': 'min_r2', 'type': 'float', 'default': 0.9, 'required': False,
             'description': ('Refuse to use an emulator whose worst held-out per-feature R2 is '
                             'below this. Raise it for results you intend to publish.')},
            # enum, not str: EmulatorBundle.check_bounds dispatches on these, and the default
            # has to be the strict one -- outside its design an emulator is an extrapolation
            # with no error estimate at all.
            {'name': 'out_of_bounds', 'type': 'enum', 'default': 'error', 'required': False,
             'choices': ['error', 'warn', 'clip'],
             'description': ('What to do when a parameter falls outside the box the emulator '
                             'was trained in: refuse, warn and extrapolate, or clip to the box.')},
            {'name': 'check_start_states', 'type': 'bool', 'default': True, 'required': False,
             'description': ('Chained emulators: check the states each sub-experiment starts '
                             'from against what training saw, under out_of_bounds. False '
                             'passes them through unchecked; parameters and the '
                             'emulator_ranges inputs are still checked.')},
            # Read by chained_emulator.train_chained, after the training simulations.
            {'name': 'end_state_rtol', 'type': 'float', 'default': 1e-3, 'required': False,
             'description': ('Chained emulators: how far a type with end_states "start" may '
                             'drift over a sub-experiment, as a fraction of each state\'s '
                             'spread over training. Training refuses a type that drifts more.')},
            # Read by chained_emulator.train_chained, before the training simulations.
            {'name': 'check_obs_data_coverage', 'type': 'bool', 'default': True,
             'required': False,
             'description': ('Chained emulators: before training, check that emulator_ranges '
                             'cover the values in every obs_data in resources_dir, and refuse '
                             'to train when one is outside.')},
            {'name': 'fd_rel_step', 'type': 'float', 'default': 1e-3, 'required': False,
             'description': ('Relative step for the finite-difference gradient over the '
                             'emulator, which is the only gradient source an emulator has.')},
            # Read by EmulatorTrainer. The prediction features are appended after the data_item
            # features and fingerprinted separately, so a calibration using the emulator still
            # reads (and checks) only the data_item features.
            {'name': 'include_prediction_items', 'type': 'bool', 'default': False,
             'required': False,
             'description': ('Also train the emulator on the obs_data prediction_items that are '
                             'scalar features (an operation, and data_type constant or no data), '
                             'so a sensitivity analysis with '
                             'sa_options.include_prediction_items can use it. The others (no '
                             'operation, or a series) are skipped with a warning naming them. Calibration with the emulator '
                             'still fits the data_item features only.')},
        ],
    },
}


def analysis_options(mode, method=None):
    """The option descriptors for a non-calibration analysis mode ('sensitivity_analysis',
    'uq', 'identifiability_analysis', ...); an empty list for an unknown mode.

    With `method` (a value of the mode's `method` option), only the options that method reads:
    those with no `methods` marker and those whose marker names it."""
    meta = ANALYSIS_OPTIONS.get(mode)
    options = meta['options'] if meta else []
    if method is None:
        return options
    return [opt for opt in options if 'methods' not in opt or method in opt['methods']]


# user_inputs keys CA does not read, with the key to write instead.
REMOVED_USER_INPUTS_KEYS = {
    'ga_options': 'optimiser_options',
    'debug_ga_options': 'debug_optimiser_options',
    'mcmc_options': 'UQ_options',
    'debug_mcmc_options': 'debug_UQ_options',
    'do_mcmc': 'do_uq',
}

# optimiser_options keys CA does not read, with what to do instead.
REMOVED_OPTIMISER_OPTIONS = {
    'sigma0': ("The CMA-ES option 'sigma0' has been removed: it was never applied (nevergrad "
               "chooses the initial step from the parameter bounds). Delete the sigma0 line "
               "from {where}."),
}


def refuse_removed_optimiser_options(options, where='optimiser_options'):
    """Raise ValueError for an option in REMOVED_OPTIMISER_OPTIONS."""
    for key, message in REMOVED_OPTIMISER_OPTIONS.items():
        if key in (options or {}):
            raise ValueError(message.format(where=where))


def refuse_removed_user_inputs(inp_data_dict):
    """Raise ValueError naming the replacement for a key or value CA does not accept."""
    for old_key, new_key in REMOVED_USER_INPUTS_KEYS.items():
        if old_key in inp_data_dict:
            raise ValueError(f'user_inputs key {old_key!r} is not supported; '
                             f'write {new_key!r} instead.')
    for where in ('optimiser_options', 'debug_optimiser_options'):
        refuse_removed_optimiser_options(inp_data_dict.get(where), where)
    if inp_data_dict.get('model_type') == 'cellml_only':
        raise ValueError("model_type 'cellml_only' is not supported; write 'cellml' instead.")
    solver_info = inp_data_dict.get('solver_info') or {}
    method = solver_info.get('method')
    if method in ('bdf_tape', 'bdf_kernel'):
        raise ValueError(f"solver_info method {method!r} is not supported; write method: "
                         f"semi_implicit_signed with gradient_strategy: {method[4:]} instead.")


# Every top-level user_inputs key libcuflynx reads or writes back (the keys the parser derives
# are here too, since a dated user_inputs_<yymmdd>.yaml holds them, and the keys a pipeline
# bundle or CUFLynx's export writes: model_file, do_simulation, do_calibration). A key not
# listed is refused when a file is read, so add a new key here:
# tests/test_new_user_first_hour.py checks every key the code reads is listed.
KNOWN_USER_INPUTS_KEYS = frozenset({
    'DEBUG', 'MaximumNumberOfSteps', 'UQ_options', 'calibrated_entries',
    'cost_funcs_external_path', 'couple_to_1d',
    'coupler_pipe_dir', 'cpp_1d_model_config_path', 'cpp_generated_models_dir', 'cpp_output_dir',
    'create_main_0d', 'cuflynx_study_copy_inputs', 'cuflynx_working_dir', 'debug_UQ_options',
    'debug_optimiser_options', 'do_ad', 'do_calibration', 'do_emulation', 'do_ia',
    'do_param_reduction', 'do_sensitivity', 'do_simulation', 'do_uq', 'dt', 'emulator_settings',
    'external_model_path',
    'external_modules_dir', 'external_parameters_file', 'file_name_prefix', 'file_prefix',
    'file_prefix_0d', 'file_prefix_1d',
    'generate_1d', 'generated_model_path', 'generated_models_dir', 'generated_models_subdir',
    'human_readable', 'ia_options', 'identifiability_analysis_options', 'input_param_file',
    'joint_priors', 'max_num_steps', 'max_step', 'method', 'model_1d_config_path', 'model_path',
    'model_file', 'model_type', 'modifier_funcs_external_path', 'module_array_path',
    'module_library_dirs', 'num_samples',
    'obs_data_dict', 'one_rank', 'operation_funcs_external_path', 'optimiser_options',
    'output_dir', 'override_best_param_vals_for_ia', 'param_id_method', 'param_id_obs_path',
    'param_id_output_dir', 'param_id_output_dir_abs_path', 'param_reduction_options',
    'parameters_csv_abs_path', 'parameters_path', 'params_for_id', 'params_for_id_file',
    'params_for_id_path',
    'plot_predictions', 'pre_time', 'resources_dir', 'sa_options', 'sample_type', 'sim_time',
    'solver', 'solver_1d_type', 'solver_info', 'study_name', 'uncalibrated_model_path',
    'use_emulator', 'user_inputs_path', 'user_inputs_path_override',
    'validate_generated_model',
    'vessels_0d_csv_abs_path', 'vessels_1d_csv_abs_path', 'vessels_csv_abs_path',
    'write_cuflynx_study',
})


# The known keys the parser (or a calibration workflow) sets itself, overwriting any value a
# user gives. They do not warn, but are never offered as the key a user meant.
DERIVED_USER_INPUTS_KEYS = frozenset({
    'calibrated_entries', 'cuflynx_working_dir', 'file_prefix_0d', 'file_prefix_1d', 'generated_models_subdir',
    'model_path', 'param_id_output_dir_abs_path', 'parameters_csv_abs_path',
    'params_for_id_path', 'uncalibrated_model_path', 'user_inputs_path',
    'vessels_0d_csv_abs_path', 'vessels_1d_csv_abs_path', 'vessels_csv_abs_path',
})

# The optimiser_options keys of every param_id_method, so one put at the top level is pointed
# to optimiser_options.
OPTIMISER_OPTION_KEYS = frozenset(option['name'] for method in PARAM_ID_METHODS.values()
                                  for option in method.get('options', []))


def unknown_user_inputs_keys(inp_data_dict):
    """``{key: closest key a user sets, or None}`` for the top-level keys libcuflynx does not
    read. An optimiser option at the top level maps to ``'optimiser_options'``."""
    import difflib
    candidates = sorted(KNOWN_USER_INPUTS_KEYS - DERIVED_USER_INPUTS_KEYS
                        - set(PROTOCOL_TIME_KEYS))
    unknown = {}
    for key in inp_data_dict:
        if key in KNOWN_USER_INPUTS_KEYS or key in REMOVED_USER_INPUTS_KEYS:
            continue
        if key in OPTIMISER_OPTION_KEYS:
            unknown[key] = 'optimiser_options'
            continue
        close = difflib.get_close_matches(str(key), candidates, n=1, cutoff=0.6)
        unknown[key] = close[0] if close else None
    return unknown


# Times a run takes from its obs_data's protocol_info. A user_inputs file may not set them; a
# dict built in code may, and then they win over the protocol (protocol_times).
PROTOCOL_TIME_KEYS = ('pre_time', 'sim_time')


def refuse_protocol_time_keys(inp_data_dict, source):
    """Raise UserInputsError when a user_inputs file sets pre_time or sim_time."""
    found = [key for key in PROTOCOL_TIME_KEYS if key in inp_data_dict]
    if found:
        raise UserInputsError(
            f'{source} sets {" and ".join(found)}, which user_inputs no longer holds: a run '
            f'takes its times from the pre_times and sim_times of its obs_data\'s protocol_info '
            f'(param_id_obs_path). Run `cuflynx-upgrade user-inputs {source}` to move them '
            f'there.')


def protocol_times(inp_data_dict):
    """``(pre_time, sim_time)`` for a run: the dict's own values where it sets them, else the
    first sub-experiment of experiment 0 of its obs_data's protocol_info (``obs_data_dict``,
    or the file at ``param_id_obs_path``). ``(0.0, None)`` with no obs_data."""
    pre, sim = inp_data_dict.get('pre_time'), inp_data_dict.get('sim_time')
    if pre is not None and sim is not None:
        return pre, sim
    obs = inp_data_dict.get('obs_data_dict')
    path = inp_data_dict.get('param_id_obs_path')
    if obs is None and path and os.path.isfile(path):
        # An unreadable file leaves the times unset: the obs_data reader names what is wrong.
        try:
            with open(path, encoding='utf-8-sig') as handle:
                obs = json.load(handle)
        except (OSError, ValueError):
            obs = None
    protocol = obs.get('protocol_info') if isinstance(obs, dict) else None
    if protocol:
        if pre is None:
            pre = (protocol.get('pre_times') or [None])[0]
        if sim is None:
            sim = ((protocol.get('sim_times') or [[None]])[0] or [None])[0]
    return (0.0 if pre is None else pre), sim


def refuse_unknown_user_inputs_keys(inp_data_dict, source):
    """Raise UserInputsError naming each key of a user_inputs file that libcuflynx does not
    read, with the closest key it does read, so a mistyped key cannot silently leave its
    default in place. For a file a user wrote: a dict built in code may carry keys of its own.
    Every MPI rank raises, as every rank reads the same file."""
    refuse_protocol_time_keys(inp_data_dict, source)
    from libcuflynx.utilities.module_library import refuse_use_builtin_modules
    refuse_use_builtin_modules(inp_data_dict, where=source)
    lines = []
    for key, close in unknown_user_inputs_keys(inp_data_dict).items():
        if key in OPTIMISER_OPTION_KEYS:
            hint = ' It is an optimiser option: put it under optimiser_options.'
        else:
            hint = f' Did you mean {close!r}?' if close else ''
        lines.append(f'  {key!r} is not a key libcuflynx reads.{hint}')
    if lines:
        raise UserInputsError(f'{source} has unknown user_inputs keys:\n' + '\n'.join(lines))


# Keys that name a file in place of the keys libcuflynx reads: alias -> what it sets.
USER_INPUTS_PATH_ALIASES = {
    'module_array_path': ('file_prefix', 'resources_dir'),
    'parameters_path': ('input_param_file',),
}
_MODULE_ARRAY_SUFFIXES = ('_module_array.json', '_module_array.csv')


def apply_user_inputs_path_aliases(inp_data_dict, user_files_dir=''):
    """Replace the alias keys by the keys they stand for, in place.

    ``module_array_path: resources/<prefix>_module_array.json`` sets ``file_prefix`` and
    ``resources_dir``; ``parameters_path: <file>`` sets ``input_param_file`` (absolute, so it
    is not joined to ``resources_dir``). A relative path resolves from ``user_files_dir``, as
    ``resources_dir`` does. An alias whose target key is also set to something else raises
    UserInputsError. The aliases are removed, so the resolved config holds only the keys they
    stand for."""
    if inp_data_dict.get('module_array_path'):
        given = str(inp_data_dict.pop('module_array_path'))
        name = os.path.basename(given)
        suffix = next((s for s in _MODULE_ARRAY_SUFFIXES if name.endswith(s)), None)
        if suffix is None or name == suffix:
            raise UserInputsError(f'module_array_path {given!r} must name a '
                                  f'<file_prefix>_module_array.json or .csv file.')
        derived = {'file_prefix': name[:-len(suffix)], 'resources_dir': os.path.dirname(given)}
        for key, value in derived.items():
            set_to = inp_data_dict.get(key)
            same = (set_to == value if key == 'file_prefix' else set_to is not None and
                    os.path.normpath(os.path.join(user_files_dir, str(set_to))) ==
                    os.path.normpath(os.path.join(user_files_dir, value)))
            if set_to is not None and not same:
                raise UserInputsError(f'module_array_path {given!r} means {key}: {value!r}, but '
                                      f'{key} is set to {set_to!r}. Set one of them.')
            inp_data_dict[key] = value
    else:
        inp_data_dict.pop('module_array_path', None)
    if inp_data_dict.get('parameters_path'):
        given = str(inp_data_dict.pop('parameters_path'))
        if inp_data_dict.get('input_param_file'):
            raise UserInputsError(f'parameters_path {given!r} and input_param_file '
                                  f'{inp_data_dict["input_param_file"]!r} are both set. Set one '
                                  f'of them.')
        inp_data_dict['input_param_file'] = os.path.abspath(os.path.join(user_files_dir, given))
    else:
        inp_data_dict.pop('parameters_path', None)


def invalid_solver_message(solver_name):
    """The message for a ``solver`` no model type has, listing the solvers of each."""
    valid = '; '.join(f'{model_type}: {", ".join(solvers)}'
                      for model_type, solvers in SOLVER_SCHEMA['solvers_by_model_type'].items())
    return f'Invalid solver: {solver_name}. Valid solvers by model_type: {valid}.'


def default_model_type_for(inp_data_dict):
    """The model_type for user_inputs that name none: the model_type whose solvers include the
    named solver (``solver`` or ``solver_info.solver``, shorthands included), else
    DEFAULT_MODEL_TYPE. So ``solver: casadi_integrator`` alone means a casadi_python model."""
    solver = (inp_data_dict.get('solver_info') or {}).get('solver', inp_data_dict.get('solver'))
    if solver is not None:
        owners = [mt for mt, solvers in SOLVER_SCHEMA['solvers_by_model_type'].items()
                  if solver in solvers
                  or solver in SOLVER_SCHEMA['solver_aliases_by_model_type'].get(mt, {})]
        if owners:
            # in SOLVER_SCHEMA order, cellml first: CVODE, cpp's solver and cellml's shorthand
            # for CVODE_myokit, reads as cellml
            return owners[0]
    return DEFAULT_MODEL_TYPE


#: user_inputs key holding the solver as the user wrote it, when resolve_solver_alias read it as
#: another solver; user_inputs_as_written puts it back.
SOLVER_AS_WRITTEN_KEY = '_solver_as_written'


def resolve_solver_alias(inp_data_dict):
    """Read a solver shorthand (``SOLVER_SCHEMA['solver_aliases_by_model_type']``) as the solver
    it names, in both ``solver`` and ``solver_info.solver``: ``CVODE`` for a cellml model is
    ``CVODE_myokit``. Prints one line when it does, and records the written name for
    ``user_inputs_as_written``."""
    model_type = inp_data_dict.get('model_type') or default_model_type_for(inp_data_dict)
    aliases = SOLVER_SCHEMA['solver_aliases_by_model_type'].get(model_type, {})
    solver_info = inp_data_dict.get('solver_info') or {}
    written = solver_info.get('solver', inp_data_dict.get('solver'))
    if written not in aliases:
        return
    resolved = aliases[written]
    if inp_data_dict.get('solver') == written:
        inp_data_dict['solver'] = resolved
    if solver_info.get('solver') == written:
        inp_data_dict['solver_info'] = dict(solver_info, solver=resolved)
    inp_data_dict[SOLVER_AS_WRITTEN_KEY] = written
    print(f'solver {written} for a {model_type} model: using {resolved}')


def solver_alias_note(inp_data_dict):
    """'' or the sentence saying which solver a shorthand was read as, for error messages."""
    written = inp_data_dict.get(SOLVER_AS_WRITTEN_KEY)
    if not written:
        return ''
    solver = (inp_data_dict.get('solver_info') or {}).get('solver', inp_data_dict.get('solver'))
    return (f" (solver {written!r} was read as {solver!r} for this "
            f"{inp_data_dict.get('model_type') or default_model_type_for(inp_data_dict)} model)")


def user_inputs_as_written(inp_data_dict):
    """A copy of ``inp_data_dict`` with the solver the user wrote in place of the one a shorthand
    was read as (resolve_solver_alias), for writing user_inputs back. It leaves out pre_time and
    sim_time, which come from the obs_data."""
    out = {key: value for key, value in inp_data_dict.items() if key not in PROTOCOL_TIME_KEYS}
    written = out.pop(SOLVER_AS_WRITTEN_KEY, None)
    if written:
        if 'solver' in out:
            out['solver'] = written
        if isinstance(out.get('solver_info'), dict) and 'solver' in out['solver_info']:
            out['solver_info'] = dict(out['solver_info'], solver=written)
    return out


def save_dated_user_inputs(inp_data_dict):
    """Best-effort: archive the resolved run config as ``user_inputs_<yymmdd>.yaml``, so
    every run keeps a dated, reproducible record of what was run (mirrors the
    params_for_id / obs_data archival). It goes in the study's working dir,
    ``<param_id_output_dir>/inputs/user_inputs/``, when the config has a
    ``param_id_output_dir`` and writes a study manifest that copies its inputs
    (``cuflynx_study.copies_inputs``); otherwise in ``resources_dir``. Never raises — a
    failure here must not abort a run. Only rank 0 writes (avoids MPI clobber)."""
    if rank != 0:
        return
    try:
        from libcuflynx.utilities import cuflynx_study
        if inp_data_dict.get('param_id_output_dir') and cuflynx_study.copies_inputs(inp_data_dict):
            resources_dir = cuflynx_study.user_inputs_archive_dir(inp_data_dict)
            os.makedirs(resources_dir, exist_ok=True)
        else:
            resources_dir = inp_data_dict.get('resources_dir')
        if not resources_dir or not os.path.isdir(resources_dir):
            return
        # Keep only yaml-serialisable entries so a stray object never breaks a run.
        safe = {}
        for key, value in user_inputs_as_written(inp_data_dict).items():
            try:
                yaml.safe_dump({key: value})
            except Exception:
                continue
            safe[key] = value
        out_path = os.path.join(resources_dir, cuflynx_study.dated_user_inputs_name())
        with open(out_path, 'w') as f:
            yaml.safe_dump(safe, f, default_flow_style=False, sort_keys=False)
    except Exception:
        pass


# Resolved once at import so tests can monkeypatch it, but off user_data_root() rather
# than off this file's location: installed, the old __file__-relative form pointed into
# site-packages (#431). The funcs_user sys.path shim is gone: the built-in funcs now ship
# inside libcuflynx.funcs and user funcs are loaded from explicit external paths (#433).
user_inputs_dir = default_user_inputs_dir()

class scriptFunctionParser(object):
    '''
    Parses scripts with functions into objects (dicts) which holds the functions
    '''

    def __init__(self, operation_funcs_external_path=None, cost_funcs_external_path=None):
        '''
        Constructor

        ``operation_funcs_external_path`` / ``cost_funcs_external_path`` (issue #303): optional
        paths to external Python files with additional user operation / cost funcs, merged in
        alongside the built-ins by ``get_operation_funcs_dict`` / ``get_cost_funcs_dict`` (and
        ``cost_func_metadata``). ``None``/empty -> only the built-in funcs shipped in
        ``libcuflynx.funcs``.
        '''
        self.operation_funcs_external_path = operation_funcs_external_path
        self.cost_funcs_external_path = cost_funcs_external_path

    def get_operation_funcs_dict(self, mode="numpy"):
        from libcuflynx.param_id import operation_funcs

        return operation_funcs.get_operation_funcs_dict_for_mode(
            mode, external_path=self.operation_funcs_external_path)

    def get_default_user_operation_funcs(self, mode="numpy"):
        """User operations are merged in ``get_operation_funcs_dict``; this is kept for API compatibility."""
        return {}

    def add_user_operation_func(self, operation_funcs_dict, func):
        operation_funcs_dict[func.__name__] = func
        return operation_funcs_dict

    def add_user_cost_func(self, cost_funcs_dict, func):
        cost_funcs_dict[func.__name__] = func
        return cost_funcs_dict

    def get_cost_funcs_dict(self, mode="numpy"):
        from libcuflynx.funcs import cost_funcs_user

        return cost_funcs_user.get_cost_funcs_dict_for_mode(
            mode, external_path=self.cost_funcs_external_path)

    def cost_func_metadata(self, mode="numpy"):
        """Discoverable cost metadata (see cost_funcs_user.cost_func_metadata), including any
        external costs from ``cost_funcs_external_path``."""
        from libcuflynx.funcs import cost_funcs_user

        return cost_funcs_user.cost_func_metadata(
            mode, external_path=self.cost_funcs_external_path)

class YamlFileParser(object):
    '''
    Parses Yaml files 
    '''
    def __init__(self):
        '''
        Constructor
        '''
    
    def parse_user_inputs_file(self, inp_data_dict, obs_path_needed=False, do_generation_with_fit_parameters=False):
        
        loaded_from = None
        if inp_data_dict is None:
            loaded_from = os.path.join(user_inputs_dir, 'user_inputs.yaml')
            if not os.path.isfile(loaded_from):
                raise FileNotFoundError(missing_user_inputs_message(loaded_from))
            with open(loaded_from, 'r') as file:
                inp_data_dict = yaml.load(file, Loader=yaml.FullLoader)
            if "user_inputs_path_override" in inp_data_dict.keys() and inp_data_dict["user_inputs_path_override"]:
                if os.path.exists(inp_data_dict["user_inputs_path_override"]):
                    loaded_from = inp_data_dict["user_inputs_path_override"]
                    user_files_dir = os.path.dirname(inp_data_dict["user_inputs_path_override"])
                    with open(inp_data_dict["user_inputs_path_override"], 'r') as file:
                        inp_data_dict = yaml.load(file, Loader=yaml.FullLoader)
                else:
                    raise FileNotFoundError(
                        f"user_inputs_path_override in {loaded_from} names "
                        f"{inp_data_dict['user_inputs_path_override']}, which does not exist. "
                        f"Correct the path, or set user_inputs_path_override: False to use "
                        f"{loaded_from} itself.")
            else:
                user_files_dir = ''
        else:
            user_files_dir = ''

        if inp_data_dict is None:
            raise UserInputsError(f'{loaded_from or "the user inputs"} holds no settings: '
                                  f'expected a mapping of user_inputs keys.')
        if loaded_from is not None:
            refuse_unknown_user_inputs_keys(inp_data_dict, loaded_from)
        apply_user_inputs_path_aliases(inp_data_dict, user_files_dir)

        if 'file_prefix' not in inp_data_dict.keys():
            raise UserInputsError(f'{loaded_from or "user_inputs"} has no file_prefix: set it to '
                                  f'the model name its resources files start with '
                                  f'(e.g. file_prefix: 3compartment).')
        else:
            file_prefix = inp_data_dict['file_prefix']

        # The study manifest (utilities/cuflynx_study.py): every analysis run from this config
        # records itself in <param_id_output_dir>/<study_name>_cuflynx_study.json so CUFLynx can
        # reopen the study. A caller passing a dict can name the yaml it came from itself.
        if not inp_data_dict.get('study_name'):
            inp_data_dict['study_name'] = file_prefix
        if inp_data_dict.get('write_cuflynx_study') is None:
            inp_data_dict['write_cuflynx_study'] = True
        if loaded_from and not inp_data_dict.get('user_inputs_path'):
            inp_data_dict['user_inputs_path'] = os.path.abspath(loaded_from)

        if 'couple_to_1d' not in inp_data_dict.keys():
            inp_data_dict['couple_to_1d'] = False
        
        if 'param_id_method' not in inp_data_dict.keys():
            inp_data_dict['param_id_method'] = DEFAULT_PARAM_ID_METHOD
        inp_data_dict.setdefault('do_ad', DEFAULT_DO_AD)

        # do_ad asks the gradient-based methods for an exact gradient: AD for casadi_python and
        # aadc_python, Myokit CVODES forward sensitivities for cellml with CVODE_myokit. Without
        # one it is refused here, as the optimisers refuse it; do_ad: false runs on finite
        # differences. An emulator run is exempt: its gradient is finite differences on the
        # emulator, and paramID turns do_ad off for it (#333).
        method = inp_data_dict.get('param_id_method')
        model_type = inp_data_dict.get('model_type')
        exact_gradient = model_type in ('casadi_python', 'aadc_python') or (
            model_type == 'cellml' and inp_data_dict.get('solver', 'CVODE_myokit') == 'CVODE_myokit')
        if method in ('sp_minimize', 'multi_start_sp_minimize') and inp_data_dict.get('do_ad') \
                and not exact_gradient and not inp_data_dict.get('use_emulator'):
            raise UserInputsError(
                f'{method} with do_ad: true needs an exact gradient, which model_type '
                f'"{model_type}" with solver "{inp_data_dict.get("solver")}" does not have. One '
                f'comes from model_type "casadi_python" or "aadc_python" (AD), or "cellml" with '
                f'solver "CVODE_myokit" (forward sensitivities). Set do_ad: false to run on '
                f'finite differences.')

        # The user's own funcs files and external_python model (see resolve_user_path for
        # the base each kind of caller gets).
        user_paths_base = user_files_dir or (user_data_root() if loaded_from else os.getcwd())
        for _key in ('cost_funcs_external_path', 'operation_funcs_external_path',
                     'modifier_funcs_external_path', 'external_model_path',
                     'external_parameters_file', 'generated_model_path'):
            if inp_data_dict.get(_key):
                inp_data_dict[_key] = resolve_user_path(inp_data_dict[_key], user_paths_base)

        # overwrite dir paths if set in user_inputs.yaml
        if "resources_dir" in inp_data_dict.keys():
            inp_data_dict['resources_dir'] = os.path.join(user_files_dir, inp_data_dict['resources_dir'])
        else:
            inp_data_dict['resources_dir'] = default_resources_dir()
        if "param_id_output_dir" in inp_data_dict.keys():
            inp_data_dict['param_id_output_dir'] = os.path.join(user_files_dir, inp_data_dict['param_id_output_dir'])
        else:
            inp_data_dict['param_id_output_dir'] = default_param_id_output_dir()
        if "generated_models_dir" in inp_data_dict.keys():
            inp_data_dict['generated_models_dir'] = os.path.join(user_files_dir, inp_data_dict['generated_models_dir'])
        else:
            inp_data_dict['generated_models_dir'] = default_generated_models_dir()
        
        if inp_data_dict.get('param_id_obs_path'):
            # Resolved for every stage, since the dated archive of this config names it too.
            given_obs_path = inp_data_dict['param_id_obs_path']
            obs_path = os.path.join(user_files_dir, given_obs_path)
            if not os.path.isabs(given_obs_path) and not os.path.exists(obs_path):
                # A relative path that is not there from the current directory (or from the
                # directory of the user_inputs_path_override file) is taken from the user
                # directory, so `cd user_run_files && ./run_param_id.sh` finds it too.
                in_user_dir = os.path.join(user_data_root(), given_obs_path)
                if os.path.exists(in_user_dir):
                    obs_path = in_user_dir
            inp_data_dict['param_id_obs_path'] = obs_path

        if obs_path_needed:
            if 'param_id_obs_path' in inp_data_dict.keys():
                if not os.path.exists(inp_data_dict['param_id_obs_path']):
                    raise FileNotFoundError(
                        f'param_id_obs_path={inp_data_dict["param_id_obs_path"]} does not exist '
                        f'(a relative path is looked for from the current directory, or the '
                        f'user_inputs_path_override file\'s directory, then from the user '
                        f'directory {user_data_root()}).')
            else:
                print(f'param_id_obs_path not defined in user_inputs.yaml')
                print(f'Must run param_id.create_param_id_obs to create the param_id_observables')
                inp_data_dict['param_id_obs_path'] = None

            from libcuflynx.utilities import params_for_id_file
            if 'params_for_id_file' in inp_data_dict.keys():
                inp_data_dict['params_for_id_path'] = os.path.join(inp_data_dict['resources_dir'], inp_data_dict['params_for_id_file'])
                params_for_id_file.refuse_csv(inp_data_dict['params_for_id_path'],
                                              'params_for_id_file: ')
            else:
                inp_data_dict['params_for_id_path'] = os.path.join(
                    inp_data_dict['resources_dir'],
                    params_for_id_file.params_for_id_file_name(file_prefix))
                csv_path = inp_data_dict['params_for_id_path'][:-len('.json')] + '.csv'
                if not os.path.exists(inp_data_dict['params_for_id_path']) and \
                        os.path.exists(csv_path):
                    params_for_id_file.refuse_csv(csv_path)
                if not os.path.exists(inp_data_dict['params_for_id_path']):
                    print(f'params_for_id_path={inp_data_dict["params_for_id_path"]} does not exist')
                    print(f'Therefore, you must run param_id.create_params_for_id to define the parameters for identification')
                    inp_data_dict['params_for_id_path'] = None

        if do_generation_with_fit_parameters:
            data_str_addon = re.sub('.json', '', os.path.split(inp_data_dict['param_id_obs_path'])[1])
            inp_data_dict['param_id_output_dir_abs_path'] = os.path.join(inp_data_dict['param_id_output_dir'], 
                                                                         inp_data_dict['param_id_method'] + f'_{file_prefix}_{data_str_addon}')
            inp_data_dict['generated_models_subdir'] = os.path.join(inp_data_dict['generated_models_dir'], 
                                                                    file_prefix + '_' + data_str_addon)
        else:
            inp_data_dict['generated_models_subdir'] = os.path.join(inp_data_dict['generated_models_dir'], file_prefix)
        
        os.makedirs(inp_data_dict['generated_models_dir'], exist_ok=True)
        os.makedirs(inp_data_dict['generated_models_subdir'], exist_ok=True)
            
        refuse_removed_user_inputs(inp_data_dict)
        if 'model_type' not in inp_data_dict.keys():
            inp_data_dict['model_type'] = default_model_type_for(inp_data_dict)
        resolve_solver_alias(inp_data_dict)

        if inp_data_dict.get('model_type') == 'external_python':
            model_ext = None
            # The "model" is the user's own solver class in funcs_user/, not a generated file.
            # Default to funcs_user/{file_prefix}_model.py, overridable via
            # 'external_model_path'.
            external_path = inp_data_dict.get('external_model_path')
            if not external_path:
                external_path = os.path.join(default_funcs_user_dir(), f'{file_prefix}_model.py')
            inp_data_dict['model_path'] = external_path
            inp_data_dict['uncalibrated_model_path'] = external_path
        elif inp_data_dict.get('model_type') in ['python', 'casadi_python']:
            model_ext = '.py'
        elif inp_data_dict.get('model_type') == 'cellml':
            model_ext = '.cellml'
        elif inp_data_dict.get('model_type') == 'cpp':
            model_ext = '.cpp'
        elif inp_data_dict.get('model_type') == 'aadc_python':
            model_ext = '.py'
        else:
            raise UserInputsError(f'Invalid model_type: {inp_data_dict.get("model_type")}. Valid '
                                  f'model types: {sorted(SOLVER_SCHEMA["solvers_by_model_type"])}.')

        if model_ext is not None:
            # generated_model_path names a model to run that is kept somewhere else, such as the
            # copy in a study's working dir (cuflynx_study.export_working_dir).
            generated_path = os.path.join(inp_data_dict['generated_models_subdir'], f'{file_prefix}{model_ext}')
            kept_path = inp_data_dict.get('generated_model_path')

            if do_generation_with_fit_parameters:
                inp_data_dict['model_path'] = generated_path
                inp_data_dict['uncalibrated_model_path'] = kept_path or os.path.join(
                    inp_data_dict["generated_models_dir"], file_prefix, file_prefix + model_ext)
            else:
                inp_data_dict['model_path'] = kept_path or generated_path
                inp_data_dict['uncalibrated_model_path'] = inp_data_dict['model_path']


        if 'dt' not in inp_data_dict.keys():
            inp_data_dict['dt'] = 0.01
        else:
            if ScalarFloat is not None and isinstance(inp_data_dict['dt'], ScalarFloat):
                inp_data_dict['dt'] = float(inp_data_dict['dt'])
            if type(inp_data_dict['dt']) != float:
                raise UserInputsError(f'dt must be a float (e.g. 0.01 or 1.0), but is '
                                      f'{inp_data_dict["dt"]!r} ({type(inp_data_dict["dt"]).__name__}).')
            
        inp_data_dict['pre_time'], inp_data_dict['sim_time'] = protocol_times(inp_data_dict)

        # Parse and validate the solver parameter
        # Supported solvers: SOLVER_SCHEMA['solvers_by_model_type']
        
        # Sourced from the module-level SOLVER_SCHEMA (single source of truth).
        _solvers = SOLVER_SCHEMA['solvers_by_model_type']
        _methods = SOLVER_SCHEMA['methods_by_solver']
        valid_cellml_solvers = _solvers['cellml']
        valid_cpp_solvers = _solvers['cpp']  # TODO should this be different to methods?
        valid_cpp_methods = _solvers['cpp']
        valid_python_solvers = _solvers['python']
        valid_solve_ivp_methods = _methods['solve_ivp']
        valid_casadi_solvers = _solvers['casadi_python']
        valid_casadi_solver_plugins = _methods['casadi_integrator']
        valid_aadc_solvers = _solvers.get('aadc_python', [])
        valid_external_solvers = _solvers.get('external_python', [])

        solver_name = inp_data_dict.get('solver_info', {}).get('solver')
        if solver_name is None:
            solver_name = inp_data_dict.get('solver')
        if solver_name is not None:
            solver_name = canonical_solver_name(solver_name)
            if (inp_data_dict.get('solver_info') or {}).get('solver') is not None:
                inp_data_dict['solver_info']['solver'] = solver_name

        if solver_name is None:
            # From the schema, not a ladder of literals. SOLVER_SCHEMA is what CUFLynx and
            # every other consumer reads, so a second copy here is a second answer waiting
            # to disagree with it -- and it had: this branch defaulted casadi_python to
            # 'cvodes', which is a *method* of the casadi_integrator solver rather than a
            # solver, and the only solver the factory accepts for that model type is
            # 'casadi_integrator'. Nothing caught it because a defaulted solver skips the
            # validation in the else arm below.
            model_type = inp_data_dict.get('model_type')
            solver_name = SOLVER_SCHEMA['default_solver_by_model_type'].get(model_type)
            if solver_name is None:
                raise UserInputsError(f'Invalid model_type: {model_type}. Valid model types: '
                                      f'{sorted(SOLVER_SCHEMA["default_solver_by_model_type"])}.')
        else:
            valid_aadc_solvers = SOLVER_SCHEMA['solvers_by_model_type'].get('aadc_python', [])
            if (solver_name not in valid_cellml_solvers and
                solver_name not in valid_cpp_solvers and
                solver_name not in valid_python_solvers and
                solver_name not in valid_casadi_solvers and
                solver_name not in valid_aadc_solvers and
                solver_name not in valid_external_solvers):
                raise UserInputsError(invalid_solver_message(solver_name))
        

        if 'solver_info' in inp_data_dict:
            inp_data_dict['solver_info'] = step_from_dt_solver(
                solver_name, inp_data_dict['solver_info'])

        if 'solver_info' not in inp_data_dict.keys():
            inp_data_dict['solver_info'] = _solver_info_default_for(
                inp_data_dict['model_type'], solver_name
            )
        else:
            defaults = _solver_info_default_for(inp_data_dict['model_type'], solver_name)
            if inp_data_dict.get('model_type') == 'casadi_python':
                if 'max_num_steps' not in inp_data_dict['solver_info']:
                    inp_data_dict['solver_info']['max_num_steps'] = defaults.get('max_num_steps', 5000)
            elif inp_data_dict.get('model_type') == 'python':
                if 'max_step' not in inp_data_dict['solver_info']:
                    inp_data_dict['solver_info']['max_step'] = defaults.get('max_step', 0.001)
            elif inp_data_dict.get('model_type') == 'aadc_python':
                pass  # AADC solver handles its own defaults
            elif inp_data_dict.get('model_type') == 'external_python':
                pass  # the external solver class handles its own integration
            elif ('MaximumNumberOfSteps' in defaults
                  and 'MaximumNumberOfSteps' not in inp_data_dict['solver_info']):
                inp_data_dict['solver_info']['MaximumNumberOfSteps'] = defaults['MaximumNumberOfSteps']
        if 'solver' not in inp_data_dict['solver_info'].keys():
            inp_data_dict['solver_info']['solver'] = solver_name
        elif inp_data_dict.get('model_type') == 'cpp':
            if solver_name.startswith('RK4'):
                inp_data_dict['solver_info']['solver'] = 'RK4'
                solver_name = 'RK4'
            elif solver_name.startswith('CVODE'):
                inp_data_dict['solver_info']['solver'] = 'CVODE'
                solver_name = 'CVODE'

        solver_info = dict(inp_data_dict['solver_info'])
        if 'solver' not in solver_info:
            solver_info['solver'] = solver_name

        if solver_info.get('solver') in valid_cellml_solvers:
            # Variable-step: MaximumStep bounds the step and dt_solver is not read.
            check_dt_solver_and_max_step(solver_info)
        else:
            dt_solver = solver_info.get('dt_solver')
            if dt_solver is None:
                dt_solver = solver_info.get('MaximumStep')
            if dt_solver is None:
                dt_solver = solver_info.get('max_step_size')
            if dt_solver is None:
                dt_solver = solver_info.get('max_step')
            if dt_solver is not None:
                solver_info['dt_solver'] = dt_solver

        inp_data_dict['solver_info'] = solver_info

        if 'solver' in inp_data_dict:
            del inp_data_dict['solver']

        if 'method' in inp_data_dict.get('solver_info', {}):
            solver_method = inp_data_dict['solver_info']['method']
        else:
            if inp_data_dict.get('model_type') == 'cpp':
                # each cpp solver is its own one method
                solver_method = solver_name if solver_name in valid_cpp_solvers else None
                if solver_method is not None:
                    inp_data_dict['solver_info']['method'] = solver_method
                else:
                    raise UserInputsError(f'solver {solver_name} not compatible with model_type cpp; '
                                          f'use one of {valid_cpp_solvers}.')
            elif solver_name in valid_external_solvers:
                # There is no method to choose: the external class owns its scheme. The
                # placeholder keeps solver_info the same shape as every other model_type's.
                solver_method = 'external'
                inp_data_dict['solver_info']['method'] = solver_method
            else:
                if solver_name in valid_cellml_solvers:
                    # a CellML solver's default method is the first it lists
                    solver_method = _methods[solver_name][0]
                    inp_data_dict['solver_info']['method'] = solver_method
                elif solver_name.startswith('CVODE'):
                    solver_method = 'CVODE'
                    inp_data_dict['solver_info']['method'] = solver_method
                elif solver_name in SOLVER_SCHEMA['default_method_by_solver']:
                    solver_method = SOLVER_SCHEMA['default_method_by_solver'][solver_name]
                    inp_data_dict['solver_info']['method'] = solver_method
                else:
                    print('Method not set in solver_options, which should be set for solver solve_ivp,'
                        'using default method RK45')
                    solver_method = 'RK45'
                    inp_data_dict['solver_info']['method'] = solver_method

        if (solver_name not in valid_cellml_solvers
            and solver_name not in valid_python_solvers
            and solver_name not in valid_cpp_solvers
            and solver_name not in valid_casadi_solvers
            and solver_name not in valid_aadc_solvers
            and solver_name not in valid_external_solvers):
            raise UserInputsError(invalid_solver_message(solver_name))
        
        
        # Validate solver-model compatibility
        # CellML and CasADi solvers cannot be used with Python models
        if inp_data_dict.get('model_type') == 'python' and solver_name not in valid_python_solvers:
            raise UserInputsError(f'Solver {solver_method} cannot be used with Python models '
                                  f'(model_type="python"). Use {valid_python_solvers}.')

        # solve_ivp methods can only be used with the libCellML-generated Python models
        if solver_method in valid_solve_ivp_methods:
            if inp_data_dict.get('model_type') not in ['python', None]:
                raise UserInputsError(
                    f'solve_ivp method {solver_method} requires model_type to be "python". Use '
                    f'CVODE_myokit or CVODE_libopencor for CellML models, {valid_cpp_solvers} '
                    f'for Cpp models.')

        if solver_name in valid_cellml_solvers and solver_method not in _methods[solver_name]:
            raise UserInputsError(f'solver method {solver_method} not compatible with solver '
                                  f'{solver_name}, use {_methods[solver_name]}.')
        
        if solver_name in valid_cpp_solvers and solver_method not in valid_cpp_methods:
            raise UserInputsError(f'solver method {solver_method} not compatible with solver '
                                  f'{solver_name}, use {valid_cpp_methods} for Cpp models.')
        if solver_name in valid_python_solvers and solver_method not in valid_solve_ivp_methods:
            raise UserInputsError(f'solver method {solver_method} not compatible with solver '
                                  f'{solver_name}, use {valid_solve_ivp_methods} for Python models.')

        # CellML and Python solvers cannot be used with CasADi Python models
        if inp_data_dict.get('model_type') == 'casadi_python' and solver_name not in valid_casadi_solvers:
            raise UserInputsError(f'Solver {solver_method} cannot be used with CasADi Python models '
                                  f'(model_type="casadi_python"). Use {valid_casadi_solvers}.')

        # AADC solvers can only be used with AADC Python models
        if inp_data_dict.get('model_type') == 'aadc_python' and solver_name not in valid_aadc_solvers:
            raise UserInputsError(f'Solver {solver_name} cannot be used with AADC Python models. '
                                  f'Use {valid_aadc_solvers}.')

        # The external solver wraps a user-supplied solver class, and nothing else can.
        if inp_data_dict.get('model_type') == 'external_python' and solver_name not in valid_external_solvers:
            raise UserInputsError(f'Solver {solver_name} cannot be used with external Python models '
                                  f'(model_type="external_python"). Use {valid_external_solvers}.')
        if solver_name in valid_external_solvers and inp_data_dict.get('model_type') != 'external_python':
            raise UserInputsError(
                f'Solver {solver_name} requires model_type to be "external_python": it wraps a '
                f'user-supplied solver class that does its own time stepping (the class '
                f'registered as SIM_HELPER in external_model_path).')

        # CasADi solvers can only be used with CasADi Python models.
        # aadc_python is exempted here so that a stale config carrying the removed AADC
        # method 'bdf' falls through to validate_solver_info below, which names the methods
        # aadc_semi_implicit actually accepts, rather than being rejected with a misleading
        # "requires model_type casadi_python" message.
        if solver_method in valid_casadi_solver_plugins:
            if inp_data_dict.get('model_type') not in ['casadi_python', 'aadc_python', None]:
                raise UserInputsError(
                    f'CasADi solver {solver_method} requires model_type to be "casadi_python". '
                    f'Use CVODE_myokit or CVODE_libopencor for CellML models, '
                    f'{valid_cpp_solvers} for Cpp models.')

        # The external helper is built from solver_info at every construction site, so the
        # values file of an external model travels there.
        if inp_data_dict.get('model_type') == 'external_python' and \
                inp_data_dict.get('external_parameters_file'):
            inp_data_dict['solver_info']['external_parameters_file'] = \
                inp_data_dict['external_parameters_file']

        try:
            validate_solver_info(solver_name, inp_data_dict['solver_info'])
        except ValueError as exc:
            raise UserInputsError(f'{exc}{solver_alias_note(inp_data_dict)}') from None

        inp_data_dict.setdefault('DEBUG', False)
        if inp_data_dict['DEBUG'] and 'debug_UQ_options' in inp_data_dict:
            inp_data_dict['UQ_options'] = inp_data_dict['debug_UQ_options']
        # Every stage reads UQ_options, do_uq or not; a config that names none gets the defaults.
        if inp_data_dict.get('UQ_options') is None:
            inp_data_dict['UQ_options'] = {}
        # cuflynx-plot reads it; the shipped user_inputs.yaml sets it true.
        inp_data_dict.setdefault('plot_predictions', True)

        if 'external_modules_dir' not in inp_data_dict.keys() or inp_data_dict['external_modules_dir'] is None:
            inp_data_dict['external_modules_dir'] = None
        else:
            # one directory or a list of them; relative paths are relative to the user files dir
            resolved = []
            for ext_dir in as_dir_list(inp_data_dict['external_modules_dir']):
                if not os.path.isabs(ext_dir):
                    ext_dir = os.path.join(user_files_dir, ext_dir)
                if not os.path.exists(ext_dir):
                    raise FileNotFoundError(f'external_modules_dir={ext_dir} does not exist.')
                resolved.append(ext_dir)
            if isinstance(inp_data_dict['external_modules_dir'], (list, tuple)):
                inp_data_dict['external_modules_dir'] = resolved
            else:
                inp_data_dict['external_modules_dir'] = resolved[0]

        # module_library_dirs: one entry or a list, each searched recursively for modules. An
        # entry is a path, relative to the user_inputs.yaml directory like external_modules_dir,
        # or a release {"url", "sha256"}, downloaded into the user cache on first use.
        from libcuflynx.utilities.library_download import resolve_library_entry
        module_library_dirs = []
        library_entries = inp_data_dict.get('module_library_dirs')
        if isinstance(library_entries, dict):
            library_entries = [library_entries]
        for entry in as_dir_list(library_entries):
            library_dir = resolve_library_entry(entry, user_files_dir)
            if not os.path.isdir(library_dir):
                raise FileNotFoundError(f'module_library_dirs entry {library_dir} does not exist.')
            module_library_dirs.append(library_dir)
        inp_data_dict['module_library_dirs'] = module_library_dirs or None

        # for sensitivity analysis and parameter identification
        if not 'sa_options' in inp_data_dict.keys():
            inp_data_dict['sa_options'] = None

        # Sensitivity output goes in the study's working dir (<param_id_output_dir>/sensitivity,
        # a relative output_dir under it) when the study manifest copies its inputs there;
        # otherwise under sensitivity_outputs/. An absolute output_dir is kept as given.
        from libcuflynx.utilities import cuflynx_study
        if cuflynx_study.copies_inputs(inp_data_dict):
            sa_parent = default_sa_dir = cuflynx_study.sensitivity_dir(inp_data_dict)
        else:
            sa_parent = default_sensitivity_outputs_dir()
            default_sa_dir = os.path.join(sa_parent, file_prefix + '_SA_results')
        if inp_data_dict['sa_options'] is None:
            inp_data_dict['sa_options'] = {
                'method': 'sobol',
                'num_samples': 32,
                'sample_type': 'saltelli',
                'output_dir': default_sa_dir
            }
        else:
            if 'output_dir' not in inp_data_dict['sa_options'].keys():
                inp_data_dict['sa_options']['output_dir'] = default_sa_dir
            else:
                if not os.path.isabs(inp_data_dict['sa_options']['output_dir']):
                    inp_data_dict['sa_options']['output_dir'] = os.path.join(sa_parent, inp_data_dict['sa_options']['output_dir'])
            
            if not os.path.exists(inp_data_dict['sa_options']['output_dir']):
                os.makedirs(inp_data_dict['sa_options']['output_dir'], exist_ok=True)
            
            if 'method' not in inp_data_dict['sa_options'].keys():
                print('No method specified for sensitivity analysis, setting to sobol by default')
                inp_data_dict['sa_options']['method'] = 'sobol'
            # the Sobol sampling manager is built for every method, but only sobol samples:
            # the defaults are announced only to a sobol run
            sobol = inp_data_dict['sa_options']['method'] == 'sobol'
            if 'num_samples' not in inp_data_dict['sa_options'].keys():
                if sobol:
                    print('No num_samples specified for sensitivity analysis, setting to 32 by default')
                inp_data_dict['sa_options']['num_samples'] = 32
            if 'sample_type' not in inp_data_dict['sa_options'].keys():
                if sobol:
                    print('No sample_type specified for sensitivity analysis, setting to saltelli by default')
                inp_data_dict['sa_options']['sample_type'] = 'saltelli'
            
        # Parameter reduction after a Sobol analysis (ANALYSIS_OPTIONS['param_reduction']):
        # only the method is filled in, so an option another method reads is not set for it.
        # sensitivity_dir defaults to the Sobol run's output_dir, and a relative output_dir is
        # under sensitivity_dir.
        if 'do_param_reduction' not in inp_data_dict.keys():
            inp_data_dict['do_param_reduction'] = False
        reduction_options = dict(inp_data_dict.get('param_reduction_options') or {})
        reduction_options.setdefault('method', 'pca')
        if not reduction_options.get('sensitivity_dir'):
            reduction_options['sensitivity_dir'] = inp_data_dict['sa_options']['output_dir']
        elif not os.path.isabs(reduction_options['sensitivity_dir']):
            reduction_options['sensitivity_dir'] = os.path.join(
                sa_parent, reduction_options['sensitivity_dir'])
        if not reduction_options.get('output_dir'):
            reduction_options['output_dir'] = os.path.join(reduction_options['sensitivity_dir'],
                                                           'param_reduction')
        elif not os.path.isabs(reduction_options['output_dir']):
            reduction_options['output_dir'] = os.path.join(reduction_options['sensitivity_dir'],
                                                           reduction_options['output_dir'])
        inp_data_dict['param_reduction_options'] = reduction_options

        if 'do_ia' not in inp_data_dict.keys():
            inp_data_dict['do_ia'] = False
        
        if 'ia_options' not in inp_data_dict.keys():
            inp_data_dict['ia_options'] = {
                'method': 'Laplace'
            }
        else:
            if 'method' not in inp_data_dict['ia_options'].keys():
                print('No method specified for identifiability analysis, setting to Laplace by default')
                inp_data_dict['ia_options']['method'] = 'Laplace'

        # Emulator settings (#333). Two flags, because emulation has two steps: do_emulation
        # trains one against the solver named by `solver`, use_emulator makes the analyses
        # evaluate it. Defaults here must match ANALYSIS_OPTIONS['emulation'], which is what a
        # settings form shows the user.
        if 'do_emulation' not in inp_data_dict.keys():
            inp_data_dict['do_emulation'] = False
        if 'use_emulator' not in inp_data_dict.keys():
            inp_data_dict['use_emulator'] = False
        if inp_data_dict.get('emulator_settings') is None:
            inp_data_dict['emulator_settings'] = {}
        emulator_settings = inp_data_dict['emulator_settings']
        emulator_settings.setdefault('emulator_dir', None)
        if user_files_dir and emulator_settings['emulator_dir'] \
                and not os.path.isabs(emulator_settings['emulator_dir']):
            emulator_settings['emulator_dir'] = os.path.join(user_files_dir,
                                                             emulator_settings['emulator_dir'])
        emulator_settings.setdefault('model_serialiser', 'auto')
        emulator_settings.setdefault('models', 'default')
        emulator_settings.setdefault('num_train_samples', 128)
        emulator_settings.setdefault('reuse_samples', False)
        emulator_settings.setdefault('sample_type', 'sobol')
        emulator_settings.setdefault('num_stages', 1)
        emulator_settings.setdefault('frac_per_stage', None)
        emulator_settings.setdefault('method_per_stage', None)
        emulator_settings.setdefault('weight_per_stage', None)
        emulator_settings.setdefault('log_scale_params', False)
        emulator_settings.setdefault('random_seed', 0)
        emulator_settings.setdefault('test_fraction', 0.2)
        emulator_settings.setdefault('n_splits', 5)
        emulator_settings.setdefault('n_iter', 10)
        emulator_settings.setdefault('classifier_n_iter', 4)
        emulator_settings.setdefault('tuning_metric', 'r2')
        # chained emulators: read by train_chained
        emulator_settings.setdefault('check_obs_data_coverage', True)
        emulator_settings.setdefault('end_state_rtol', 1e-3)
        emulator_settings.setdefault('include_prediction_items', False)
        # The settings read again when an emulator is used (USE_TIME_SETTINGS) are defaulted
        # only for a run that trains one, and saved with it. A run that only uses an emulator
        # takes its own value when it names one, else the emulator's (use_time_setting):
        # filling the default in here made every such run ignore what training set.
        if inp_data_dict['do_emulation']:
            # Imported here: the emulators package also loads its trainer.
            from libcuflynx.emulators.emulator_bundle import USE_TIME_SETTINGS
            for name, default in USE_TIME_SETTINGS.items():
                emulator_settings.setdefault(name, default)

        if inp_data_dict.get('optimiser_options') is None:
            inp_data_dict['optimiser_options'] = {}

        # debug_optimiser_options overrides optimiser_options when DEBUG is True.
        if inp_data_dict['DEBUG']:
            if 'debug_optimiser_options' in inp_data_dict.keys() and inp_data_dict['debug_optimiser_options'] is not None:
                debug_opts = inp_data_dict['debug_optimiser_options']
                if isinstance(debug_opts, dict):
                    for key, value in debug_opts.items():
                        if key in inp_data_dict['optimiser_options']:
                            if inp_data_dict['optimiser_options'][key] != value:
                                print(f'Note: debug_optimiser_options["{key}"] overriding optimiser_options["{key}"] '
                                      f'({inp_data_dict["optimiser_options"][key]} -> {value})')
                        inp_data_dict['optimiser_options'][key] = value

        # for generation only
    
        inp_data_dict['vessels_csv_abs_path'] = module_array_path(inp_data_dict['resources_dir'], file_prefix)
        inp_data_dict['parameters_csv_abs_path'] = os.path.join(inp_data_dict['resources_dir'], inp_data_dict['input_param_file'])

        if inp_data_dict.get('model_type') == 'cpp' and inp_data_dict.get('couple_to_1d'):
            file_prefix_0d = file_prefix + '_0d'
            file_prefix_1d = file_prefix + '_1d'

            # The 0D and 1D parts are intermediate files written by
            # CSV0DModelParser.split_0d_1d_module_array from the (supermodule-expanded) vessel
            # array, whatever its format. They are always <prefix>_{0d,1d}_module_array.csv, so
            # the 1D generator finds them under the same names.
            resources_dir = inp_data_dict['resources_dir']
            vessel_filename_0d = os.path.join(resources_dir, file_prefix_0d + '_module_array.csv')
            vessel_filename_1d = os.path.join(resources_dir, file_prefix_1d + '_module_array.csv')

            inp_data_dict['file_prefix_0d'] = file_prefix_0d
            inp_data_dict['file_prefix_1d'] = file_prefix_1d
            inp_data_dict['vessels_0d_csv_abs_path'] = vessel_filename_0d
            inp_data_dict['vessels_1d_csv_abs_path'] = vessel_filename_1d

        # Archive a dated copy of the resolved config for reproducibility.
        save_dated_user_inputs(inp_data_dict)

        return inp_data_dict


# Keys always allowed in solver_info (framework metadata, not passed to integrators).
_FRAMEWORK_SOLVER_INFO_KEYS = frozenset({'solver', 'method', 'dt_solver'})

# Other names a solver still reads for one of its fields: accepted in solver_info, but not
# advertised, so a settings form shows each setting once. casadi_integrator reads reltol/abstol,
# falling back to the rtol/atol every other solver uses.
SOLVER_INFO_ALIASES = {'casadi_integrator': {'rtol': 'reltol', 'atol': 'abstol'}}

# Integrator-specific keys that may appear in solver_info for each backend. Derived from
# SOLVER_INFO_FIELDS (the schema surfaced to tools) so the validation and the advertised settings
# cannot drift apart -- add a field there and it is both offered to the UI and accepted here --
# plus the solver's SOLVER_INFO_ALIASES.
_SOLVER_INTEGRATOR_KEYS = {
    solver: frozenset(field['name'] for field in fields) | frozenset(SOLVER_INFO_ALIASES.get(solver, {}))
    for solver, fields in SOLVER_INFO_FIELDS.items()
}


# The solver's own maximum-step key, seeded from the framework key dt_solver when unset.
_MAX_STEP_KEY_BY_SOLVER = {'solve_ivp': 'max_step', 'casadi_integrator': 'max_step_size'}


def step_from_dt_solver(solver_name, solver_info):
    """A copy of ``solver_info`` with the solver's maximum-step key set from ``dt_solver``
    when only ``dt_solver`` is given."""
    solver_info = dict(solver_info)
    step_key = _MAX_STEP_KEY_BY_SOLVER.get(solver_name)
    if step_key and 'dt_solver' in solver_info:
        solver_info.setdefault(step_key, solver_info['dt_solver'])
    return solver_info


def check_dt_solver_and_max_step(solver_info, model_type='cellml'):
    """Raise when a cellml (variable-step) solver is given both ``dt_solver`` and a different
    ``MaximumStep``, and warn (once per run) when it is given ``dt_solver`` and no ``MaximumStep``.

    For these solvers ``MaximumStep`` bounds the integrator step and ``dt_solver`` is not read
    (it is the step of the fixed-step and C++ solvers), so two different values mean the config
    asks for a step it would not get. Every entry point applies this one rule: the yaml/dict
    parser, ``CVS0DParamID`` and ``SensitivityAnalysis``.
    """
    if not solver_info:
        return
    solver = solver_info.get('solver') or \
        SOLVER_SCHEMA['default_solver_by_model_type'].get(model_type or 'cellml')
    solver = canonical_solver_name(solver) if solver else solver
    solver = SOLVER_SCHEMA['solver_aliases_by_model_type'].get(model_type or 'cellml', {}).get(
        solver, solver)
    if solver not in SOLVER_SCHEMA['solvers_by_model_type']['cellml']:
        return
    dt_solver, max_step = solver_info.get('dt_solver'), solver_info.get('MaximumStep')
    if dt_solver is not None and 'MaximumStep' not in solver_info:
        # Python shows a warning from one line once per process: once per run, on rank 0.
        if rank == 0:
            warnings.warn(
                f"solver_info sets dt_solver={dt_solver} without MaximumStep for the "
                f"variable-step solver {solver!r}. dt_solver has no effect for this solver, and "
                f"its step is unbounded unless MaximumStep is set. Set MaximumStep to bound the "
                f"step, or remove dt_solver.", UserWarning)
    if dt_solver is None or max_step is None or float(dt_solver) == float(max_step):
        return
    raise ValueError(
        f"solver_info sets dt_solver={dt_solver} and MaximumStep={max_step} for the "
        f"variable-step solver {solver!r}. MaximumStep sets its maximum step; dt_solver is only "
        f"read by the fixed-step and C++ solvers. Remove dt_solver, or set it equal to "
        f"MaximumStep.")


# What to write instead of a CVODE-style key on a solver that does not take it.
_SOLVER_INFO_KEY_HINTS = {
    ('casadi_integrator', 'MaximumStep'): 'use max_step_size instead of MaximumStep',
    ('casadi_integrator', 'MaximumNumberOfSteps'):
        'use max_num_steps instead of MaximumNumberOfSteps',
    ('solve_ivp', 'MaximumStep'): 'use max_step instead of MaximumStep',
    ('solve_ivp', 'MaximumNumberOfSteps'): 'solve_ivp has no step-count limit',
    ('CVODE_myokit', 'MaximumNumberOfSteps'):
        "Myokit has no step-count limit; bound the step with MaximumStep",
    **{(cpp, 'MaximumStep'): 'the generated C++ integrates at the fixed step dt_solver; '
                             'use dt_solver instead of MaximumStep'
       for cpp in _CPP_SOLVERS},
}


def validate_solver_info(solver_name, solver_info):
    """
    Validate solver_info keys against the selected solver backend.

    Raises ValueError listing unsupported keys and the allowed keys for that solver.
    """
    solver_name = canonical_solver_name(solver_name)
    if solver_name not in _SOLVER_INTEGRATOR_KEYS:
        raise ValueError(
            f'Cannot validate solver_info for unknown solver {solver_name!r}. '
            f'Known solvers: {sorted(_SOLVER_INTEGRATOR_KEYS)}'
        )

    allowed = _FRAMEWORK_SOLVER_INFO_KEYS | _SOLVER_INTEGRATOR_KEYS[solver_name]
    unsupported = sorted(
        key for key in solver_info.keys()
        if key not in allowed
    )
    if not unsupported:
        return

    integrator_keys = sorted(_SOLVER_INTEGRATOR_KEYS[solver_name])
    framework_keys = sorted(_FRAMEWORK_SOLVER_INFO_KEYS)
    hints = [_SOLVER_INFO_KEY_HINTS[(solver_name, key)] for key in unsupported
             if (solver_name, key) in _SOLVER_INFO_KEY_HINTS]

    hint_text = f' Hint: {"; ".join(hints)}.' if hints else ''
    raise ValueError(
        f'solver_info contains key(s) not supported by solver {solver_name!r}: {unsupported}. '
        f'Allowed framework keys: {framework_keys}. '
        f'Allowed integrator keys for {solver_name}: {integrator_keys}.{hint_text}'
    )


def solver_field_defaults(solver_name):
    """{setting: default} for the solver_info settings ``solver_name`` declares in SOLVER_INFO_FIELDS (a default of
    None means unset, e.g. no step limit); empty for a solver that declares none."""
    return {f['name']: f.get('default') for f in SOLVER_INFO_FIELDS.get(solver_name, []) if 'default' in f}


def _solver_info_default_for(model_type, solver_name):
    """``get_solver_info_default`` narrowed to the keys ``solver_name`` accepts.

    The defaults are per model_type, but a model_type can host backends with
    different settings: cellml covers both CVODE_libopencor (which takes
    MaximumNumberOfSteps) and CVODE_myokit (which has no such knob), so only the
    keys validate_solver_info accepts for ``solver_name`` are kept.
    """
    defaults = get_solver_info_default(model_type)
    if solver_name != defaults.get('solver') and solver_name in SOLVER_INFO_FIELDS:
        # the model_type's defaults are its default solver's; another solver brings its own (BE_batched_c's
        # MaximumNumberOfSteps counts per block over a whole run, so CVODE's 5000 would stop it within a second)
        defaults = {'solver': solver_name, **{k: v for k, v in solver_field_defaults(solver_name).items()
                                              if v is not None}}
    allowed = _SOLVER_INTEGRATOR_KEYS.get(solver_name)
    if allowed is None:
        return defaults
    allowed = allowed | _FRAMEWORK_SOLVER_INFO_KEYS
    return {k: v for k, v in defaults.items() if k in allowed}


def get_solver_info_default(model_type):
    if model_type == 'cellml':
        # CVODE_myokit's declared defaults (SOLVER_INFO_FIELDS), the values its helper applies.
        return {
            'solver': 'CVODE_myokit',
            'MaximumNumberOfSteps': 5000,
            **solver_field_defaults('CVODE_myokit'),
        }
    if model_type == 'python':
        return {
            'solver': 'solve_ivp',
            'method': 'RK45',
            'max_step': 0.001,
            'rtol': 1e-8,
            'atol': 1e-8,
        }
    if model_type == 'cpp':
        return {
            'solver': 'CVODE',
            'MaximumStep': 0.001,
            'MaximumNumberOfSteps': 5000,
            'rtol': 1e-8,
            'atol': 1e-8
        }
    if model_type == 'casadi_python':
        return {
            'solver': 'casadi_integrator',
            'method': 'cvodes',
            'max_step_size': 0.001,
            'max_num_steps': 5000,
            'reltol': 1e-8,
            'abstol': 1e-10,
        }
    if model_type == 'aadc_python':
        return {
            'solver': 'aadc_semi_implicit',
            'method': 'adaptive_rk45',
            'tol': 1e-8,
            'threads': 4,
        }
    if model_type == 'external_python':
        # No tolerances or step sizes: the external class integrates itself. 'user_config' is
        # left out rather than defaulted to {} so the user class can tell "not configured" from
        # "configured empty".
        return {
            'solver': 'external',
            'method': 'external',
        }
    raise ValueError(f'Invalid model type: {model_type}')

class CSVFileParser(object):
    '''
    Parses CSV files
    '''

    def __init__(self):
        '''
        Constructor
        '''
        
    def get_data_as_dataframe_multistrings(self, filename, has_header=True, vessel_array=False):
        '''
        Returns the data in the CSV file as a Pandas dataframe where entries in the data array that have two
        entries are put in a list in the entry for the dataframe
        :param filename: filename of CSV file
        :param has_header: If CSV file has a header
        :param vessel_array: the file is a module array (CSV in the libcuflynx or PhLynx
            layout, or JSON records); it is read by utilities/config_schemas.load_module_array,
            with libcuflynx column names. Supermodule instances are not expanded here: use
            load_module_array with a supermodule registry for that.
        '''
        if vessel_array:
            return load_module_array(filename)[0]
        if( has_header ):
            csv_dataframe = pd.read_csv(filename, dtype=str, na_filter=False)
        else:
            csv_dataframe = pd.read_csv(filename, dtype=str, header=None, na_filter=False)

        csv_dataframe = csv_dataframe.rename(columns=lambda x: x.strip())
        # Ensure object dtype so list-like assignments are allowed (pandas >=2.0 uses StringArray)
        csv_dataframe = csv_dataframe.astype(object)
        for II in range(csv_dataframe.shape[0]):
            for column_index, column_name in enumerate(csv_dataframe.columns):
                entry = csv_dataframe.iat[II, column_index]
                if type(entry) is not str:
                    sub_entries = []
                else:
                    sub_entries = entry.split()

                if column_name in ['vessel_name', 'inp_instances', 'out_instances',
                                   'inp_vessels', 'out_vessels']:
                    if sub_entries == []:
                        new_entry = []
                        pass
                    else:
                        new_entry = [sub_entry.strip() for sub_entry in sub_entries]
                else:
                    if sub_entries == []:
                        new_entry = []
                    else:
                        new_entry = sub_entries[0].strip()

                # Use iat to avoid pandas trying to broadcast list-like values.
                csv_dataframe.iat[II, column_index] = new_entry

        # for column_name in csv_dataframe.columns:
        #     if column_name == 'vessel_name':
        #         continue
        #     csv_dataframe[column_name] = csv_dataframe[column_name].str.strip()
    
        return csv_dataframe

    def get_data_as_dataframe(self, filename, has_header=True):
        '''
        Returns the data in the CSV file as a Pandas dataframe
        :param filename: filename of CSV file
        :param has_header: If CSV file has a header
        '''
        if (has_header):
            csv_dataframe = pd.read_csv(filename, dtype=str)
        else:
            csv_dataframe = pd.read_csv(filename, dtype=str, header=None)

        # Strip the header names as well as the values. Callers address these columns by name
        # (issue #159), so a stray space after a comma in the header row would otherwise make a
        # column unfindable under the name the user can see in their file.
        if has_header:
            csv_dataframe = csv_dataframe.rename(
                columns=lambda name: name.strip() if isinstance(name, str) else name)

        for column_name in csv_dataframe.columns:
            csv_dataframe[column_name] = csv_dataframe[column_name].str.strip()

        return csv_dataframe

    def get_data_as_nparray(self,filename,has_header=True):
        '''
        Returns the data in the CSV file as a numpy array
        :param filename: filename of CSV file
        :param has_header: If CSV file has a header
        '''

        csv_dataframe = self.get_data_as_dataframe(filename, has_header)
    
        csv_np_array = csv_dataframe.to_numpy()
        dtypes = []
        for column in list(csv_dataframe.columns):
            dtypes.append((column,'<U80'))
            
        csv_np_array = np.array(list(zip(*csv_np_array.T)), dtype=dtypes)
    
        return csv_np_array

    def get_data_as_dictionary(self,filename):
        '''
        Returns the data in the CSV file as a Python dictionary
        :param filename: filename of CSV file
        '''

        csv_dataframe = self.get_data_as_dataframe(filename).T
        csv_dictionary = csv_dataframe.to_dict()
        
        return list(csv_dictionary.values())


    def get_param_id_params_as_lists_of_tuples(self, param_id_dir):

        param_names = []

        with open(os.path.join(os.path.join(param_id_dir, 'param_names_for_gen.csv')), 'r') as f:
            rd = csv.reader(f)
            for row in rd:
                param_names.append(row)


        # get date identifier of the parameter id
        date_id = np.load(os.path.join(os.path.join(param_id_dir, 'date.npy'))).item()

        param_vals = np.load(os.path.join(param_id_dir, 'best_param_vals.npy'))
        param_name_and_val = []
        
        for name_or_list, val in zip(param_names, param_vals):
            if isinstance(name_or_list, list):
                for name in name_or_list:
                    param_name_and_val.append((name, val))
            else:
                param_name_and_val.append((name, val))

        return param_name_and_val, date_id


class JSONFileParser(object):
    '''
    Parses json files
    '''

    def __init__(self):
        '''
        Constructor
        '''

    def json_to_dataframe(self, json_path):
        with open(json_path, encoding='utf-8-sig') as rf:
            json_obj = json.load(rf)
        df = pd.DataFrame(json_obj)
        return df

    @staticmethod
    def _is_json_module_file(file):
        # macOS writes AppleDouble '._<name>.json' sidecar files on non-native partitions; they
        # match '.json' but are binary and blow up json.load, so skip them here (issue #83).
        return file.endswith('.json') and not file.startswith('._')

    def module_config_to_dataframe(self, json_path, exclude=()):
        """The component entries of one module config JSON file, in either the libcuflynx or
        the PhLynx schema, as a dataframe with libcuflynx column names (see
        utilities/config_schemas.py). Supermodule entries are left out, and so are the
        ``(file, (module_type, module_subtype))`` pairs in ``exclude``.

        An entry's ``api`` block gets ``_config_dir``, the folder of this file, so files the api
        names (e.g. an external model's Python file) are found relative to their config."""
        entries = [e for e in load_module_config(json_path)
                   if (str(json_path), (e['module_type'], e['module_subtype'])) not in exclude]
        config_dir = os.path.dirname(os.path.abspath(json_path))
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get('api'), dict):
                entry['api'].setdefault('_config_dir', config_dir)
            # the CellML file this definition's component is written from: another source may
            # define a component of the same name for a different module
            entry['component_path'] = (os.path.realpath(os.path.join(config_dir, entry['component_file']))
                                       if entry.get('component_file') else None)
        return pd.DataFrame(entries)

    def json_files_to_dataframe(self, json_files, exclude=()):
        """All module config entries from ``json_files``, in order, as one dataframe, without
        those in ``exclude`` (``ModuleSources.excluded_entries``: shadowed definitions)."""
        # a file of supermodule entries only gives an empty frame: those entries are read by
        # config_schemas.load_supermodule_registry, never joined as components
        dfs = [self.module_config_to_dataframe(path, exclude) for path in json_files]
        dfs = [df for df in dfs if not df.empty]
        if not dfs:
            raise ValueError('No module config JSON files were found: check '
                             'external_modules_dir and module_library_dirs')
        return pd.concat(dfs, ignore_index=True)

    def get_data_as_dataframe_multistrings(self, filename, has_header=True):
        '''
        Returns the data in the CSV file as a Pandas dataframe where entries in the data array that have two
        entries are put in a list in the entry for the dataframe
        :param filename: filename of CSV file
        '''
        with open(filename, 'r') as f:
            json_obj = json.load(f)
        df = pd.DataFrame(json_obj)
        return df

    def append_module_config_info_to_vessel_df(self, vessel_df, module_df, version_renames=None):
        """Add each module's config columns to ``vessel_df``. A module the configs lack, but
        ``version_renames`` (``ModuleSources.version_renames``) says was renamed, raises
        CAInputError naming its new type and version. A record's own ``pde`` block replaces
        its module's keys one by one."""

        add_on_lists = {column:[] for column in module_df.columns[2:]}
        own_pde = list(vessel_df['pde']) if 'pde' in vessel_df.columns else [None] * len(vessel_df)
        for vessel_tup, own in zip(vessel_df.itertuples(), own_pde):
            module_type = vessel_tup.module_type
            module_subtype = vessel_tup.module_subtype
            if len(module_subtype) <1 or len(module_type) <1:
                raise CAInputError('You have an empty entry in your module array')
            this_vessel_module_df = module_df.loc[((module_df["module_type"] == module_type)
                                                   & (module_df["module_subtype"] == module_subtype))].squeeze()
            if this_vessel_module_df.empty:
                renamed = renamed_version_error(version_renames or {}, module_type, module_subtype)
                if renamed:
                    raise renamed
                raise CAInputError(f'combination of module_type = {module_type} and module_subtype = '
                                   f'{module_subtype} doesn\'t exist, check module_config.json for '
                                   f'this combination. If the module library renamed this '
                                   f'version, convert the module array with: cuflynx-upgrade '
                                   f'module-names <module array> --module-library-dir '
                                   f'<library>/modules')
            for column in add_on_lists:
                # deepcopy to make sure that the lists for different vessel same module are not linked
                val = this_vessel_module_df[column]
                is_na = False
                try:
                    mask = pd.isna(val)
                    if isinstance(mask, (np.bool_, bool)):
                        is_na = bool(mask)
                    else:
                        # array-like: consider NaN only if all entries are NaN
                        is_na = bool(np.all(mask))
                except Exception:
                    is_na = False

                if column == 'pde' and isinstance(own, dict):
                    val = {**(val if isinstance(val, dict) else {}), **own}
                    is_na = False
                if is_na:
                    add_on_lists[column].append("None")
                else:
                    add_on_lists[column].append(copy.deepcopy(val))

        for column in add_on_lists:
            vessel_df[column] = add_on_lists[column]


def validate_params_to_change(protocol_info, entry="params_to_change"):
    """
    Raise ValueError if the rows of protocol_info[entry] (params_to_change, or another
    entry of its shape) are not aligned with sim_times.

    Every key must have one experiment row per entry in sim_times, and each row
    must have one value per subexperiment (len(sim_times[exp_idx])).
    """
    ptc = protocol_info.get(entry) or {}
    if not ptc:
        return

    sim_times = protocol_info.get("sim_times")
    if sim_times is None:
        raise ValueError("protocol_info missing required key 'sim_times'")

    n_exp = len(sim_times)
    pre_times = protocol_info.get("pre_times")
    if pre_times is not None and len(pre_times) != n_exp:
        raise ValueError(
            f"pre_times length ({len(pre_times)}) does not match "
            f"num_experiments ({n_exp})"
        )

    errors = []
    for key, rows in sorted(ptc.items()):
        if not isinstance(rows, (list, tuple)):
            errors.append(
                f"  {key}: expected list of experiment rows, got {type(rows).__name__}"
            )
            continue
        if len(rows) != n_exp:
            errors.append(
                f"  {key}: {len(rows)} experiment row(s), expected {n_exp}"
            )
            continue
        for exp_idx, pair in enumerate(rows):
            n_sub = len(sim_times[exp_idx])
            if not isinstance(pair, (list, tuple)):
                errors.append(
                    f"  {key}[{exp_idx}]: expected list, got {type(pair).__name__}"
                )
            elif len(pair) != n_sub:
                errors.append(
                    f"  {key}[{exp_idx}]: {len(pair)} sub value(s), expected {n_sub}"
                )

    if errors:
        raise ValueError(
            f"{entry} shape mismatch:\n" + "\n".join(errors)
        )


def _held_out_std(entry, entry_idx):
    """A prediction item's held-out std, checked like a data item's: one finite
    positive number for a constant; for a series, one such number (applied to every
    point) or a list as long as the series, every entry finite and positive."""
    where = f"prediction_items[{entry_idx}] ({entry.get('data_item_name')!r})"
    std = entry['std']
    if entry['data_type'] == 'constant':
        if isinstance(std, (list, tuple, np.ndarray)):
            raise ValueError(f"{where}: a constant's 'std' is one number, got a list.")
        stds = np.array([float(std)])
    else:
        n = np.atleast_1d(np.asarray(entry['value'], dtype=float)).size
        stds = np.atleast_1d(np.asarray(std, dtype=float)).ravel()
        if stds.size == 1:
            stds = np.full(n, stds[0])
        elif stds.size != n:
            raise ValueError(f"{where}: 'std' has {stds.size} entries but the series "
                             f"has {n} points; give one number or one per point.")
    if not np.all(np.isfinite(stds)) or np.any(stds <= 0.0):
        raise ValueError(f"{where}: every 'std' entry must be finite and > 0, got "
                         f"{std!r}.")
    return float(stds[0]) if entry['data_type'] == 'constant' else stds.tolist()


def read_source_as_data_reference(obs_data, where='obs_data'):
    """``obs_data`` with the ``source`` of each data_item and prediction_item read as its
    ``data_reference``, which it replaces; an item with both keeps its ``data_reference``.

    The only reader of that key: everything downstream reads ``data_reference``. ``obs_data``
    itself is left as it is. Warns once per call, on rank 0, giving the number of items;
    ``where`` names the file in the warning.
    """
    read, count = dict(obs_data), 0
    for kind in ('data_items', 'prediction_items'):
        if not obs_data.get(kind):
            continue
        read[kind] = []
        for item in obs_data[kind]:
            if 'source' in item:
                count += 1
                item = dict(item)
                source = item.pop('source')
                if item.get(DATA_REFERENCE_KEY) is None:
                    item[DATA_REFERENCE_KEY] = source
            read[kind].append(item)
    if count and rank == 0:
        warnings.warn(
            f"{where}: {count} item(s) use 'source', which has been replaced by "
            f"'{DATA_REFERENCE_KEY}'. Each is read as the item's {DATA_REFERENCE_KEY} (one with "
            f"both keeps its {DATA_REFERENCE_KEY}); rename the key in the file.", UserWarning)
    return read


class ObsAndParamDataParser(object):
    def __init__(self, modifier_funcs_external_path=None):
        # Optional external file of user modifier functions (issue #383), threaded from the
        # `modifier_funcs_external_path` config key -- mirrors operation/cost funcs. Modifier
        # entries validate against the merged registry, and the path is recorded on the built
        # param_id_info so the expansion and resolve steps load the same registry later.
        self.modifier_funcs_external_path = modifier_funcs_external_path

    def parse_obs_data_json(
        self,
        param_id_obs_path=None,
        obs_data_dict=None,
        model_type=None,
        method=None,
    ):
        """
        Loads the ground truth observation data from the JSON file and returns
        the core data structures: gt_df, protocol_info, and prediction_info.
        An obs_data written without a protocol_info (a bare list of data items, timed by
        user_inputs.yaml), or with items' older keys (``variable``, ``name_for_plotting``), is
        refused, naming ``cuflynx-upgrade obs-data``; one with ``OLDER_PLOT_TYPES``, naming the
        type to write instead.
        """
        
        if param_id_obs_path is not None:
            with open(param_id_obs_path, encoding='utf-8-sig') as rf:
                json_obj = json.load(rf)
        elif obs_data_dict is not None:
            json_obj = obs_data_dict
        else:
            print("No obs data path or obs data dict provided, exiting")
            return None

        from libcuflynx.upgrade import hint, older_obs_data
        older = older_obs_data(json_obj)
        if older:
            where = param_id_obs_path or 'obs_data'
            timed = isinstance(json_obj, dict) and 'protocol_info' in json_obj
            raise ValueError(
                f'{where} has {older}, which libcuflynx no longer reads. '
                + hint('obs-data', where,
                       '' if timed else ' --user-inputs <the user_inputs.yaml it ran with>'))

        # The schema owns the file's structure (keys, types, enums); what follows reads it,
        # fills defaults, and checks what needs the protocol.
        validate_schema(OBS_DATA_SCHEMA, json_obj, source=param_id_obs_path or 'obs_data',
                        what='obs_data file')
        check_older_plot_types(json_obj.get('data_items') or [], param_id_obs_path or 'obs_data')

        # Optional top-level "obs_data_name" (the parameterisation/data set the file belongs
        # to); warns when a file filed under parameterisations/<name>/ names another
        # parameterisation.
        obs_data_name = check_obs_data_name(json_obj, param_id_obs_path)
        json_obj = read_source_as_data_reference(json_obj, param_id_obs_path or 'obs_data')

        gt_df, protocol_info, prediction_info = None, None, None
        REQUIRED = "REQUIRED"

        def _is_missing_scalar(val):
            if val is None:
                return True
            try:
                is_na = pd.isna(val)
            except Exception:
                return False
            return isinstance(is_na, (bool, np.bool_)) and bool(is_na)

        def _hydrate_series_data_items(data_items):
            """
            Load series values given as ``t_path`` + ``value_path`` (.npy files).

            When ``value`` is missing it is loaded from ``value_path`` (and
            ``obs_dt`` from ``t_path`` if omitted). ``std`` must always be set
            in the JSON: either one positive scalar (applied to every sample)
            or a vector with the same length as the series.

            Raises ValueError if a series item specifies embedded ``value`` and
            ``t_path`` / ``value_path`` at the same time.
            """
            if not data_items:
                return data_items

            def _series_length(item, y_arr=None):
                if y_arr is not None:
                    return len(y_arr)
                val = item.get("value")
                if isinstance(val, (list, tuple, np.ndarray)):
                    return len(val)
                return 0

            def _normalize_series_std(item, y_arr=None):
                var = item.get("data_item_name", "<unknown>")
                if "std" not in item or _is_missing_scalar(item.get("std")):
                    raise ValueError(
                        f"Series data item {var!r} requires 'std' in the JSON "
                        f"(one positive scalar applied to all samples, or a "
                        f"vector with the same length as the series)."
                    )
                n = _series_length(item, y_arr)
                if n < 1:
                    raise ValueError(
                        f"Series data item {var!r}: cannot set 'std' without "
                        f"series 'value' or loaded .npy data."
                    )
                std_raw = item["std"]
                if isinstance(std_raw, (int, float, np.integer, np.floating)):
                    std_scalar = float(std_raw)
                    if std_scalar <= 0.0 or not np.isfinite(std_scalar):
                        raise ValueError(
                            f"Series data item {var!r}: scalar 'std' must be "
                            f"finite and > 0, got {std_raw!r}."
                        )
                    item["std"] = [std_scalar] * n
                    return

                if isinstance(std_raw, (list, tuple, np.ndarray)):
                    std_arr = np.asarray(std_raw, dtype=np.float64).ravel()
                    if std_arr.size == 1:
                        std_scalar = float(std_arr[0])
                        if std_scalar <= 0.0 or not np.isfinite(std_scalar):
                            raise ValueError(
                                f"Series data item {var!r}: scalar 'std' must "
                                f"be finite and > 0, got {std_scalar!r}."
                            )
                        item["std"] = [std_scalar] * n
                        return
                    if std_arr.size != n:
                        raise ValueError(
                            f"Series data item {var!r}: 'std' length "
                            f"({std_arr.size}) does not match series length "
                            f"({n})."
                        )
                    if np.any(std_arr <= 0.0) or not np.all(np.isfinite(std_arr)):
                        raise ValueError(
                            f"Series data item {var!r}: every 'std' entry must "
                            f"be finite and > 0."
                        )
                    item["std"] = std_arr.tolist()
                    return

                raise ValueError(
                    f"Series data item {var!r}: 'std' must be a scalar or list, "
                    f"got {type(std_raw).__name__}."
                )

            def _has_embedded_series_value(item):
                if "value" not in item:
                    return False
                val = item.get("value")
                if _is_missing_scalar(val):
                    return False
                if isinstance(val, (list, tuple, np.ndarray)):
                    return len(val) > 0
                return True

            hydrated = []
            for raw in data_items:
                item = copy.deepcopy(raw)
                dtype = item.get("data_type")
                if dtype != "series" or has_no_data(item):
                    hydrated.append(item)
                    continue
                # A single number is not a series: say so before the series helpers try to
                # take its length (obs_dt is checked after hydration, which may supply it).
                check_value_shape(f"data_items[{len(hydrated)}] "
                                  f"('{item.get('data_item_name', '<unknown>')}')",
                                  'series', item.get("value"), None, 1.0)

                t_path = item.get("t_path")
                value_path = item.get("value_path")

                if _has_embedded_series_value(item) and (t_path or value_path):
                    var = item.get("data_item_name", "<unknown>")
                    raise ValueError(
                        f"Series data item {var!r} specifies both embedded 'value' "
                        f"and 't_path'/'value_path' (.npy files). Use one source only: "
                        f"either embed 'value' in the JSON or provide 't_path' and "
                        f"'value_path', not both."
                    )

                need_value = (
                    "value" not in item
                    or _is_missing_scalar(item.get("value"))
                )
                y_arr = None
                if need_value and t_path and value_path:
                    t_arr = np.load(t_path)
                    y_arr = np.asarray(np.load(value_path), dtype=np.float64)
                    item["value"] = y_arr.tolist()
                    if "obs_dt" not in item or _is_missing_scalar(item.get("obs_dt")):
                        item["obs_dt"] = (
                            float(np.mean(np.diff(t_arr))) if len(t_arr) > 1 else 1.0
                        )
                elif _has_embedded_series_value(item):
                    y_arr = np.asarray(item["value"], dtype=np.float64)

                _normalize_series_std(item, y_arr)

                hydrated.append(item)
            return hydrated

        if 'data_items' in json_obj:
            data_items = _hydrate_series_data_items(json_obj['data_items'])
            # An explicit null plot_type draws no marker; an absent one takes the default
            # below. Both are missing to the defaults fill, so null is spelled out first.
            for item in data_items:
                if 'plot_type' in item and item['plot_type'] is None:
                    item['plot_type'] = 'None'
            gt_df = pd.DataFrame(data_items)

        protocol_info = copy.deepcopy(json_obj['protocol_info'])
        protocol_defaults = {
            "params_to_change": {},
            "offline_pre_time": None,
            "subexperiment_labels": None,
            "experiment_labels": None,
            "experiment_ids": None,
            "experiment_colors": None,
            "comment": None,
            "protocol_traces": {},
            # The same waveforms written as Myokit-style events rather than
            # point tables; expanded into protocol_traces below.
            "protocol_shapes": {},
            # sub-experiment labels, the ranges an emulator is trained over and how each
            # type's emulator uses the states (utilities/subexperiment_types.py); a
            # calibration with the model ignores them
            "subexperiment_types": None,
            "emulator_ranges": None,
            "emulator_types": None,
        }

        # keys and types are the schema's; here each missing key gets its default
        for key, default in protocol_defaults.items():
            if key not in protocol_info or _is_missing_scalar(protocol_info[key]):
                protocol_info[key] = copy.deepcopy(default)

        if protocol_info.get('params_to_change_factors'):
            raise ValueError(
                "protocol_info.params_to_change_factors multiplies the values a calibration "
                "workflow step's model gives its parameters, so it is resolved by the workflow "
                "and read only in a workflow step; in a plain run give absolute values in "
                "params_to_change.")
        protocol_info.pop('params_to_change_factors', None)
        validate_params_to_change(protocol_info)
        validate_subexperiment_types(protocol_info)
        validate_emulator_ranges(protocol_info)
        validate_emulator_types(protocol_info)
        # Shapes become traces here, once, so every consumer downstream --
        # solver helpers, plotting, anything added later -- keeps seeing only
        # protocol_traces and needs no knowledge of shapes.
        materialise_shapes(protocol_info)
        validate_trace_references(protocol_info)

        # Load Prediction Info
        if 'prediction_items' in json_obj.keys():
            prediction_items = json_obj['prediction_items']

            # A prediction_item is a data_item without a ground truth, so it carries the
            # same names. Its `operands` is the single model variable to record; the
            # legacy spelling was `variable`, which also named the item (#466).
            prediction_entry_defaults = {
                "data_item_name": REQUIRED,
                "operands": REQUIRED,
                "unit": REQUIRED,
                "trace_name_for_plotting": lambda entry: str((entry.get("operands") or [''])[0])
                    or str(entry.get("data_item_name", '')),
                "item_name_for_plotting": lambda entry: str(entry.get("trace_name_for_plotting", '')),
                "experiment_idx": 0,
                # Optional measured data for the prediction: held-out data it is checked
                # against afterwards, never scored in the calibration. A series needs obs_dt.
                "data_type": None,
                "value": None,
                "std": None,
                "obs_dt": None,
                # Optional reduction of the operands to one number, with the same vocabulary
                # as a data_item's. An item with an operation is a scalar *feature*: held-out
                # data is compared with operation(operands), and sensitivity analysis and
                # emulator training can include it (include_prediction_items).
                "operation": None,
                "operation_kwargs": None,
                # The sub-experiment of experiment_idx the item's operands are recorded over;
                # defaults to that experiment's last one.
                "subexperiment_idx": None,
                # Where the held-out value comes from (a citation, as a parameters file's
                # data_reference). Optional; reported in validation_results.json.
                "data_reference": None,
            }
            optional_ground_truth = ("data_type", "value", "std", "obs_dt",
                                     "operation", "operation_kwargs", "subexperiment_idx")
            pred_sim_times = (protocol_info or {}).get('sim_times') or [[None]]

            prediction_info = _empty_prediction_info()
            for entry_idx, raw_entry in enumerate(prediction_items):
                entry = copy.deepcopy(raw_entry)
                # keys and types are the schema's; here each missing key gets its default
                missing_pred_required = []
                for key, default in prediction_entry_defaults.items():
                    if key not in entry or _is_missing_scalar(entry[key]):
                        if default == REQUIRED:
                            missing_pred_required.append(key)
                            continue
                        entry[key] = default(entry) if callable(default) else copy.deepcopy(default)

                if len(missing_pred_required) > 0:
                    raise ValueError(
                        f"Missing required keys in prediction_items[{entry_idx}]: {sorted(missing_pred_required)}"
                    )

                prediction_info['operands'].append(list(entry['operands']))
                prediction_info['units'].append(entry['unit'])
                prediction_info['data_item_names'].append(entry['data_item_name'])
                prediction_info['trace_names_for_plotting'].append(
                    entry['trace_name_for_plotting'])
                prediction_info['item_names_for_plotting'].append(
                    entry['item_name_for_plotting'])
                where = f"prediction_items[{entry_idx}] ('{entry['data_item_name']}')"
                exp_idx = int(entry['experiment_idx'])
                if not 0 <= exp_idx < len(pred_sim_times):
                    raise ValueError(
                        f"{where}: experiment_idx {exp_idx} is not an experiment of "
                        f"protocol_info, which has {len(pred_sim_times)}.")
                num_sub = len(pred_sim_times[exp_idx])
                sub_idx = entry['subexperiment_idx']
                sub_idx = num_sub - 1 if sub_idx is None else int(sub_idx)
                if not 0 <= sub_idx < num_sub:
                    raise ValueError(
                        f"{where}: subexperiment_idx {sub_idx} is not a sub-experiment of "
                        f"experiment {exp_idx}, which has {num_sub}.")
                prediction_info['experiment_idxs'].append(exp_idx)
                prediction_info['subexperiment_idxs'].append(sub_idx)
                if entry['value'] is not None and entry['data_type'] is None:
                    raise ValueError(
                        f"{where} has a value, so it needs data_type 'constant' or "
                        f"'series'.")
                if entry['data_type'] is not None and entry['data_type'] not in (
                        'constant', 'series'):
                    raise ValueError(
                        f"{where}: data_type must be 'constant' or 'series', got "
                        f"{entry['data_type']!r}.")
                check_value_shape(where, entry['data_type'], entry['value'], entry['std'],
                                  entry['obs_dt'])
                if entry['value'] is not None and entry['std'] is not None:
                    entry['std'] = _held_out_std(entry, entry_idx)
                operation = entry['operation']
                if operation is not None and str(operation).strip() in _NO_OPERATION_SPELLINGS:
                    operation = None
                operation_kwargs = entry['operation_kwargs'] or {}
                if operation_kwargs and operation is None:
                    raise ValueError(
                        f"prediction_items[{entry_idx}] ('{entry['data_item_name']}') has "
                        f"operation_kwargs but no operation. operation_kwargs are the "
                        f"keyword arguments of the operation func; name the operation, or "
                        f"drop operation_kwargs.")
                prediction_info['data_types'].append(entry['data_type'])
                prediction_info['values'].append(entry['value'])
                prediction_info['stds'].append(entry['std'])
                prediction_info['obs_dts'].append(entry['obs_dt'])
                prediction_info['operations'].append(operation)
                prediction_info['operation_kwargs'].append(dict(operation_kwargs))
                prediction_info['data_references'].append(entry['data_reference'])
        else:
            prediction_info = _empty_prediction_info()


        # Fill common optional fields so downstream processing can rely on defaults.
        if gt_df is not None:
            item_defaults = {
                # The item's identity. Unique across data_items and prediction_items, because
                # it is what an operation_kwargs value naming another item resolves against
                # (#466) -- two items answering to one name means a reference silently picks
                # whichever was computed last. Spelled `variable` before #466, which also stood
                # in as the operand; that fallback is gone and `operands` is required.
                "data_item_name": REQUIRED,
                "data_type": REQUIRED,
                "unit": REQUIRED,
                "weight": 1.0,
                "operands": REQUIRED,
                "operation": None,
                # Two labels, because the old `name_for_plotting` named two things. The trace name
                # is the axis label of the series; the item name is the label of the scalar the
                # operation reduces it to, and is what a sensitivity table lists. Deliberately
                # allowed to repeat -- the mean and the max of one trace share a trace name.
                "trace_name_for_plotting": default_trace_names_for_plotting,
                "item_name_for_plotting": default_item_names_for_plotting,
                "operation_kwargs": lambda df: [{} for _ in range(len(df))],
                # Extra keyword arguments for the data_item's cost_type func (issue #84), the
                # cost-side counterpart of operation_kwargs. std and weight are supplied by CA
                # from the fields above and are rejected here -- see param_id.cost_kwargs.
                "cost_kwargs": lambda df: [{} for _ in range(len(df))],
                # The scalar ground truth, and required as such -- but only for an item that
                # has one. An item whose cost scores it against a distribution states its
                # ground truth in "prob_dist_params" instead, and carrying a dummy value/std
                # alongside would be a number nothing reads (issue #421). Enforced per row
                # below rather than by REQUIRED, which is per column.
                "value": np.nan,
                "std": np.nan,
                "experiment_idx": 0,
                "subexperiment_idx": 0,
                # Missing: the default is set below from the protocol (resolved_plot_types).
                "plot_type": None,
                # The params_to_change key a pooled figure draws the item against (#804).
                "plot_vs": None,
                "plot_color": None,
                "comment": None,
                "cost_type": DEFAULT_COST_TYPE,
                "frequencies": None,
                # If omitted, phase weighting should follow the same weighting as amplitude.
                "phase_weight": lambda df: df["weight"],
                "phase": None,
                "prob_dist_params": None,
                "obs_dt": None,
                "dt": None,
                "sample_rate": None,
                "species": None,
                "location": None,
                # Where the datum comes from (a citation, as a parameters file's
                # data_reference). Optional; reported beside the error vectors and on the
                # reconstruction plots.
                "data_reference": None,
                "t_path": None,
                "value_path": None,
            }


            # keys and types are the schema's; here each missing column gets its default
            missing_required_cols = []
            # No data items at all is a valid obs_data: a protocol-only file says
            # how to drive the model without yet saying what to measure, which is
            # what an obs_data generated from a model's own protocol looks like
            # before its targets are added. There is nothing to validate, and the
            # column defaults below are derived from other columns -- so on an
            # empty frame they raised KeyError: 'data_item_name' instead.
            # An empty frame skips validation -- there is nothing to validate, and the
            # callable defaults derive from other columns -- but it must still carry the
            # schema's columns. `process_obs_info` reads them by name, so a frame with none
            # made every read a KeyError and an obs_data carrying only protocol_info
            # impossible to open at all.
            if len(gt_df) == 0:
                for col in item_defaults:
                    if col not in gt_df.columns:
                        gt_df[col] = pd.Series(dtype=object)

            for col, default in ({} if len(gt_df) == 0 else item_defaults).items():

                if col not in gt_df.columns:
                    if default == REQUIRED:
                        missing_required_cols.append(col)
                        continue
                    if callable(default):
                        gt_df[col] = pd.Series(default(gt_df), index=gt_df.index)
                    else:
                        gt_df[col] = default
                else:
                    if default != REQUIRED:
                        missing_mask = gt_df[col].apply(_is_missing_scalar)
                        if missing_mask.any():
                            if callable(default):
                                default_series = pd.Series(default(gt_df), index=gt_df.index)
                                gt_df[col] = gt_df[col].where(~missing_mask, default_series)
                            else:
                                gt_df[col] = gt_df[col].where(~missing_mask, default)

            # indices are integers: JSON Schema's integer takes 1.0, and pandas makes the
            # column float whenever an item leaves the key out
            for col in ('experiment_idx', 'subexperiment_idx'):
                if col in gt_df.columns and len(gt_df):
                    gt_df[col] = gt_df[col].astype(int)

            if len(missing_required_cols) > 0:
                hint = ""
                if "operands" in missing_required_cols:
                    hint += (" Every data_item states the model variable(s) it reduces in "
                             "'operands', as a list.")
                raise ValueError(
                    f"Missing required data_item keys: {sorted(missing_required_cols)}.{hint}"
                )

            # An obs_data with no data_items is valid -- a protocol-only file says how to drive
            # the model without yet saying what to measure -- and the schema loop above is
            # skipped for it, so none of these columns exist to validate. (data_type values are
            # the schema's.)

            missing_ground_truth = []
            for row_idx in range(len(gt_df)):
                row = gt_df.iloc[row_idx]
                if not _is_missing_scalar(row["prob_dist_params"]) or has_no_data(row):
                    continue
                absent = [key for key in ("value", "std") if _is_missing_scalar(row[key])]
                if absent:
                    missing_ground_truth.append(
                        f"'{row['data_item_name']}' (cost_type '{row['cost_type']}') is "
                        f"missing {' and '.join(absent)}")
            if missing_ground_truth:
                raise ValueError(
                    "Every data_item needs a ground truth to be scored against: either "
                    "'value' and 'std', or 'prob_dist_params' for a cost that compares "
                    "against a distribution (kernel_density_estimation, multimodal_gaussian, "
                    "poisson_MLE). An item drawn on the plots but not scored has weight 0 "
                    "and value null. " + "; ".join(missing_ground_truth))

            # A scalar item carries a number, a series a list -- never the other.
            for row_idx in range(len(gt_df)):
                row = gt_df.iloc[row_idx]
                check_value_shape(
                    f"data_items[{row_idx}] ('{row['data_item_name']}')", row["data_type"],
                    row["value"], row["std"], row["obs_dt"])

            if len(gt_df):
                gt_df["plot_type"] = pd.Series(
                    resolved_plot_types(gt_df.to_dict("records"), protocol_info),
                    index=gt_df.index, dtype=object)

        # Numbers parameter derivations read (libcuflynx.derivations): returned for them, and
        # read by nothing that scores, plots or validates.
        input_items = parse_input_items(json_obj)
        check_data_item_names_unique(gt_df, prediction_info, input_items)
        check_prediction_operation_references(gt_df, prediction_info)
        # Figures across experiments (#568): checked structurally here; that each item is a
        # scalar feature needs the operation funcs, so plot_prediction_plots checks it.
        prediction_plots = check_prediction_plots(
            json_obj.get('prediction_plots') if isinstance(json_obj, dict) else None,
            gt_df, prediction_info, protocol_info)

        return {
            "gt_df": gt_df, 
            "protocol_info": protocol_info, 
            "prediction_info": prediction_info,
            "obs_data_name": obs_data_name,
            "prediction_plots": prediction_plots,
            "input_items": input_items,
        }

    def process_obs_info(self, gt_df, output_dir, dt):
        """
        Generates the detailed obs_info dictionary, including names, units, 
        plotting defaults, operations, and kwargs from the ground truth dataframe.
        """
        obs_info = {}

        # --- Simple Array Generation ---
        N = gt_df.shape[0]
        
        # The item identity, which doubles as the key an operation_kwargs reference to
        # another item resolves against (#466). Spelled as the entry key it comes from.
        obs_info["data_item_names"] = gt_df["data_item_name"].tolist()
        obs_info["data_types"] = gt_df["data_type"].tolist()
        obs_info["units"] = gt_df["unit"].tolist()
        # value in the model's units = factor * value in the item's unit (utilities.obs_units)
        from libcuflynx.utilities.obs_units import unit_factors
        obs_info["unit_factors"] = unit_factors(gt_df)
        obs_info["experiment_idxs"] = [gt_df.iloc[II].get("experiment_idx", 0) for II in range(N)]
        obs_info["subexperiment_idxs"] = [gt_df.iloc[II].get("subexperiment_idx", 0) for II in range(N)]

        # --- Plotting Colors ---
        possible_colors = ['b', 'g', 'c', 'm', 'y', 'tab:brown', 'tab:pink', 'tab:olive', 'tab:orange']
        obs_info["plot_colors"] = [gt_df.iloc[II].get("plot_color", possible_colors[II % len(possible_colors)]) 
                                        for II in range(N)]
        
        # --- Plot types: each item's list of them (parse_obs_data_json fills a missing one
        # from the protocol; a gt_df built without one gets the default of a constant no
        # other shares a label with); [] draws no marker. plot_vs: a pooled figure's x key ---
        plot_types = gt_df["plot_type"] if "plot_type" in gt_df.columns else [None] * N
        obs_info["plot_type"] = [
            default_plot_types(data_type, False, True)
            if _is_missing_plot_type(plot_type) else plot_type_list(plot_type)
            for plot_type, data_type in zip(plot_types, gt_df["data_type"])]
        obs_info["plot_vs"] = [
            None if _is_missing_plot_type(v) else str(v)
            for v in (gt_df["plot_vs"] if "plot_vs" in gt_df.columns else [None] * N)]

        # --- Operations ---
        obs_info["operations"] = []
        obs_info["operands"] = []
        obs_info["operation_kwargs"] = [gt_df.iloc[II].get("operation_kwargs", {}) for II in range(N)]
        obs_info["cost_kwargs"] = [gt_df.iloc[II].get("cost_kwargs", {}) for II in range(N)]
        obs_info["freqs"] = [gt_df.iloc[II].get("frequencies") for II in range(N)]
        obs_info["trace_names_for_plotting"] = [
            gt_df.iloc[II].get("trace_name_for_plotting", obs_info["data_item_names"][II])
            for II in range(N)]
        obs_info["item_names_for_plotting"] = [
            gt_df.iloc[II].get("item_name_for_plotting",
                               obs_info["trace_names_for_plotting"][II])
            for II in range(N)]
        # a string or None: a hand-built gt_df may leave the column out or hold NaN
        obs_info["data_references"] = [
            ref if isinstance(ref, str) else None
            for ref in (gt_df.iloc[II].get("data_reference") for II in range(N))]

        for II in range(N):
            op = gt_df.iloc[II].get("operation")
            operands = gt_df.iloc[II].get("operands")
            # Filter out empty operands, should tolerate empty operands exists
            if isinstance(operands, (list, tuple, np.ndarray)):
                operands = [op for op in list(operands) if op]
            if op in ["Null", "None", "null", "none", "", "nan", np.nan, None]:
                op = None
            obs_info["operations"].append(op)
            obs_info["operands"].append(operands)

        # --- Weights and Cost Types ---
        weights = gt_df["weight"].to_numpy()
        data_types = np.array(obs_info["data_types"])
        
        obs_info["num_obs"] = N
        obs_info["weight_const_vec"] = weights[data_types == "constant"]
        obs_info["weight_series_vec"] = weights[data_types == "series"]
        obs_info["weight_amp_vec"] = weights[data_types == "frequency"]

        phase_weights = gt_df.apply(
            lambda row: row["phase_weight"] if row.get("phase_weight") is not None else row["weight"],
            axis=1,
        )
        obs_info["weight_phase_vec"] = phase_weights[data_types == "frequency"].to_numpy()

        obs_info["cost_type"] = [gt_df.iloc[II].get("cost_type", DEFAULT_COST_TYPE)
                                 for II in range(N)]
        # The default changed from MSE to gaussian_MLE (CUFLynx #212), so a study whose
        # obs_data omits cost_type is now scored differently than it was. Say so once, naming
        # the items and how to keep the old behaviour -- a silent re-scoring is exactly the
        # kind of change that makes an old result irreproducible with no sign anything moved.
        defaulted = [str(gt_df.iloc[II].get("data_item_name", II)) for II in range(N)
                     if not gt_df.iloc[II].get("cost_type")]
        if defaulted and DEFAULT_COST_TYPE != PREVIOUS_DEFAULT_COST_TYPE:
            warnings.warn(
                f"{len(defaulted)} obs_data item(s) do not set 'cost_type' and now default to "
                f"'{DEFAULT_COST_TYPE}' (previously '{PREVIOUS_DEFAULT_COST_TYPE}'): "
                f"{defaulted[:8]}{' ...' if len(defaulted) > 8 else ''}. Costs from before this "
                f"change are not comparable. Set \"cost_type\": \"{PREVIOUS_DEFAULT_COST_TYPE}\" "
                f"on those items to keep the old scoring.")

        obs_info = self.get_ground_truth_values(gt_df, obs_info, output_dir, dt)
        
        return obs_info
    
    def get_ground_truth_values(self, gt_df, obs_info, output_dir, dt):

        # _______ First we access data for constant values

        # TODO make all of the below lists instead of arrays? So we can have different sized entries.

        ground_truth_const = np.array([gt_df.iloc[II]["value"] for II in range(gt_df.shape[0])
                                        if gt_df.iloc[II]["data_type"] == "constant"])

        # _______ Then for time series (empty for one with no data, see has_no_data)
        def series_or_empty(II, key):
            row = gt_df.iloc[II]
            return np.array([]) if has_no_data(row) else np.array(row[key])

        ground_truth_series = [series_or_empty(II, "value") for II in range(gt_df.shape[0])
                                        if gt_df.iloc[II]["data_type"] == "series"]

        # _______ Then for frequency series
        ground_truth_amp = np.array([gt_df.iloc[II]["value"] for II in range(gt_df.shape[0])
                                        if gt_df.iloc[II]["data_type"] == "frequency"])

        # The distribution a data_item is compared against, for a cost that scores against one
        # (kernel_density_estimation, multimodal_gaussian, poisson_MLE) rather than against a
        # value/std. Such an item is an ordinary scalar observable.
        #
        # Full length over all data_items and indexed by row, like cost_type and the weight
        # vectors, so it stays correct when the per-type vectors are compacted to their own
        # index spaces (the #349 rule).
        # `.get`, not `[...]`: this function documents itself as a public entry point a
        # caller may hand a gt_df it built, and such a frame has only the columns the caller
        # wrote -- the schema adds `prob_dist_params`, so a bare read made that invitation
        # untrue for every hand-built frame.
        ground_truth_prob_dist_params = [
            gt_df.iloc[II].get("prob_dist_params") if isinstance(
                gt_df.iloc[II].get("prob_dist_params"), dict) else None
            for II in range(gt_df.shape[0])]


        # _______ and the phase of the freq data
        ground_truth_phase_list = []
        for II in range(gt_df.shape[0]):
            if gt_df.iloc[II]["data_type"] == "frequency":
                if "phase" not in gt_df.iloc[II].keys():
                    ground_truth_phase_list.append(None)
                else:
                    ground_truth_phase_list.append(gt_df.iloc[II]["phase"])
        ground_truth_phase = np.array(ground_truth_phase_list)

        # get the dt for the series data
        dt_list = []
        for II in range(gt_df.shape[0]):
            if gt_df.iloc[II]["data_type"] == "series":
                if "obs_dt" not in gt_df.iloc[II].keys():
                    raise ObsDataError(
                        f"series data item '{_obs_item_label(gt_df, II)}' has no 'obs_dt'. "
                        f"Every series item needs the sample spacing of its own data, in "
                        f"seconds, so the solver output can be compared with it.")
                dt_list.append(gt_df.iloc[II]["obs_dt"])

        # One entry per series, in order: plot_outputs indexes this by series_idx, so it
        # stays parallel to the series even where an entry belongs to one that is never
        # scored. The *guard* below is what skips those.
        obs_info["obs_dt"] = np.array(dt_list)

        # Only a series that will actually be compared constrains the solver's timestep. A
        # zero-weighted item is dropped from the cost, and one carrying no samples has
        # nothing to compare against, so neither can require anything of dt. SN_full's
        # obs_data ships eight such placeholders at obs_dt = 1e-4, and they were enough to
        # stop every evaluation of a study whose scored observables are all constants.
        culprits = [_obs_item_label(gt_df, II) for II in range(gt_df.shape[0])
                    if gt_df.iloc[II]["data_type"] == "series"
                    and _series_is_scored(gt_df, II)
                    and float(gt_df.iloc[II].get("obs_dt", np.inf)) < dt]
        if culprits:
            smallest = float(min(float(gt_df.iloc[II]["obs_dt"])
                                 for II in range(gt_df.shape[0])
                                 if gt_df.iloc[II]["data_type"] == "series"
                                 and _series_is_scored(gt_df, II)))
            raise ObsDataError(
                f"the solver timestep dt = {dt:g} s is coarser than the sample spacing "
                f"of the series data it has to be compared against: the smallest "
                f"'obs_dt' in obs_data.json is {smallest:g} s"
                + f", on {', '.join(culprits[:4])}"
                + (f" and {len(culprits) - 4} more" if len(culprits) > 4 else "")
                + f". Set dt to {smallest:g} or less in user_inputs.yaml, or resample "
                  f"the series data to {dt:g} s or coarser.")

        # The std for the different observables
        obs_info["std_const_vec"] = np.array([gt_df.iloc[II]["std"] for II in range(gt_df.shape[0])
                                       if gt_df.iloc[II]["data_type"] == "constant"])

        obs_info["std_series_vec"] = [series_or_empty(II, "std") for II in range(gt_df.shape[0])
                                        if gt_df.iloc[II]["data_type"] == "series"]

        obs_info["std_amp_vec"] = np.array([gt_df.iloc[II]["std"] for II in range(gt_df.shape[0])
                                        if gt_df.iloc[II]["data_type"] == "frequency"])

        # if len(ground_truth_series) > 0:
            # TODO what if we have ground truths of different size or sample rate?
            # ground_truth_series = np.stack(ground_truth_series)
            # removed because we have data of different sizes

        if len(ground_truth_amp) > 0:
            ground_truth_amp = np.stack(ground_truth_amp)

        if len(ground_truth_phase) > 0:
            ground_truth_phase = np.stack(ground_truth_phase)

        if rank == 0:
            np.save(os.path.join(output_dir, 'ground_truth_const.npy'), ground_truth_const)
            if len(ground_truth_series) > 0:
                np.save(os.path.join(output_dir, 'ground_truth_series.npy'), 
                        np.array(ground_truth_series, dtype=object), allow_pickle=True)
            if len(ground_truth_amp) > 0:
                np.save(os.path.join(output_dir, 'ground_truth_amp.npy'), ground_truth_amp)
            if len(ground_truth_phase) > 0:
                np.save(os.path.join(output_dir, 'ground_truth_phase.npy'), ground_truth_phase)

        obs_info["ground_truth_const"] = ground_truth_const
        obs_info["ground_truth_prob_dist_params"] = ground_truth_prob_dist_params
        obs_info["ground_truth_series"] = ground_truth_series
        obs_info["ground_truth_amp"] = ground_truth_amp
        obs_info["ground_truth_phase"] = ground_truth_phase

        # create a mapping between const_idx and the obs_idx
        const_count = 0
        series_count = 0
        freq_count = 0
        obs_info["const_idx_to_obs_idx"] = []
        obs_info["series_idx_to_obs_idx"] = []
        obs_info["freq_idx_to_obs_idx"] = []
        for obs_idx in range(obs_info["num_obs"]):
            if obs_info["data_types"][obs_idx] == "constant":
                obs_info["const_idx_to_obs_idx"].append(obs_idx)
                const_count += 1
            elif obs_info["data_types"][obs_idx] == "series":
                obs_info["series_idx_to_obs_idx"].append(obs_idx)
                series_count += 1
            elif obs_info["data_types"][obs_idx] == "frequency":
                obs_info["freq_idx_to_obs_idx"].append(obs_idx)
                freq_count += 1

        return obs_info

    def process_protocol_and_weights(self, gt_df, protocol_info, dt):
        """
        Calculates time totals, validates protocol labels/colors, and generates 
        the scaled weight maps for experiment/subexperiment cost calculation.
        """
        protocol = protocol_info
        df = gt_df
        
        # --- Protocol Info Preprocessing ---
        protocol['num_experiments'] = len(protocol["sim_times"])
        protocol['num_sub_per_exp'] = [len(protocol["sim_times"][exp_idx]) for exp_idx in range(protocol["num_experiments"])]
        protocol['num_sub_total'] = sum(protocol['num_sub_per_exp'])

        validate_params_to_change(protocol)
        
        protocol["total_sim_times_per_exp"] = []
        protocol["tSims_per_exp"] = []
        protocol["num_steps_total_per_exp"] = []

        for exp_idx in range(protocol['num_experiments']):
            total_sim_time = np.sum(protocol["sim_times"][exp_idx])
            num_steps_total = int(total_sim_time / dt)
            tSim_per_exp = np.linspace(0.0, total_sim_time, num_steps_total + 1)
            
            protocol["total_sim_times_per_exp"].append(total_sim_time)
            protocol["tSims_per_exp"].append(tSim_per_exp)
            protocol["num_steps_total_per_exp"].append(num_steps_total)
            
        # --- Protocol Info Validation ---
        N_exp = protocol['num_experiments']
        
        if "experiment_colors" not in protocol or protocol["experiment_colors"] is None:
            protocol["experiment_colors"] = ['r'] * N_exp
        elif len(protocol["experiment_colors"]) != N_exp:
            raise CAInputError('experiment_colors length does not match num_experiments')
            
        if "experiment_labels" not in protocol or protocol["experiment_labels"] is None:
            protocol["experiment_labels"] = [None] * N_exp
        elif len(protocol["experiment_labels"]) != N_exp:
            raise CAInputError('experiment_labels length does not match num_experiments')

        sub_labels = protocol.get("subexperiment_labels")
        if sub_labels is not None and (
                len(sub_labels) != N_exp
                or any(labels is not None and len(labels) != len(protocol["sim_times"][e])
                       for e, labels in enumerate(sub_labels))):
            raise CAInputError(
                f'protocol_info subexperiment_labels needs one list per experiment ({N_exp}) of '
                f'one label per sub-experiment (as many as its sim_times: '
                f'{protocol["num_sub_per_exp"]}), not {sub_labels}')
        
        if "experiment_ids" not in protocol or protocol["experiment_ids"] is None:
            protocol["experiment_ids"] = [None] * N_exp
        elif len(protocol["experiment_ids"]) != N_exp:
            raise CAInputError('experiment_ids length does not match num_experiments')

        # --- Weight Mapping Initialization ---
        
        # Ensure experiment_idx and subexperiment_idx exist in the DataFrame
        # IMPORTANT: These columns must be added safely if they don't exist
        df["experiment_idx"] = df.apply(lambda row: row.get("experiment_idx", 0), axis=1)
        df["subexperiment_idx"] = df.apply(lambda row: row.get("subexperiment_idx", 0), axis=1)

        # Initialize nested lists for weight maps (one list per data type)
        const_map = [[[] for _ in range(protocol['num_sub_per_exp'][exp_idx])] for exp_idx in range(N_exp)]
        series_map = [[[] for _ in range(protocol['num_sub_per_exp'][exp_idx])] for exp_idx in range(N_exp)]
        amp_map = [[[] for _ in range(protocol['num_sub_per_exp'][exp_idx])] for exp_idx in range(N_exp)]
        phase_map = [[[] for _ in range(protocol['num_sub_per_exp'][exp_idx])] for exp_idx in range(N_exp)]

        
        # --- Calculate Scaled Weight Maps ---
        
        for exp_idx in range(N_exp):
            for this_sub_idx in range(protocol['num_sub_per_exp'][exp_idx]):
                
                # Mask to find observations belonging to the current experiment/subexperiment
                mask = (df["experiment_idx"] == exp_idx) & (df["subexperiment_idx"] == this_sub_idx)
                
                # Iterate over all possible data types
                for data_type, weight_map in [
                    ("constant", const_map), ("series", series_map), ("frequency", amp_map)
                ]:
                    # Create the full weight vector (Weight if matched, 0.0 otherwise)
                    full_weights = np.where(mask & (df["data_type"] == data_type), df["weight"], 0.0)
                    weight_map[exp_idx][this_sub_idx] = full_weights
                
                # Handle phase map separately
                freq_mask = mask & (df["data_type"] == "frequency")
                # Use "phase_weight" if present, otherwise use "weight", or 0.0
                phase_weights = np.where(
                    freq_mask,
                    df.apply(
                        lambda row: row["phase_weight"] if row.get("phase_weight") is not None else row["weight"],
                        axis=1,
                    ),
                    0.0,
                )
                phase_map[exp_idx][this_sub_idx] = phase_weights

        # --- Experiments the cost uses ---
        # One no data_item belongs to only serves prediction items (validation), so the
        # calibration does not simulate it (cost_experiment_idxs). With no data_items at all
        # every experiment is kept, as before, for the analyses that need no data_item; a
        # calibration refuses such a file (CVS0DParamID._require_data_items).
        referenced = sorted({int(e) for e in df["experiment_idx"]}) if len(df) else []
        if referenced:
            protocol["cost_experiment_idxs"] = [e for e in range(N_exp) if e in referenced]
        else:
            protocol["cost_experiment_idxs"] = list(range(N_exp))
        not_fitted = [e for e in range(N_exp) if e not in protocol["cost_experiment_idxs"]]
        if not_fitted:
            from libcuflynx.utilities.mpi_utils import get_MPI
            if get_MPI().COMM_WORLD.Get_rank() == 0:
                print(f"experiment(s) {not_fitted} have no data_items: prediction/validation "
                      f"only, not simulated during calibration.")

        # --- Store Final Maps in protocol_info ---
        protocol["scaled_weight_const_from_exp_sub"] = const_map
        protocol["scaled_weight_series_from_exp_sub"] = series_map
        protocol["scaled_weight_amp_from_exp_sub"] = amp_map
        protocol["scaled_weight_phase_from_exp_sub"] = phase_map
        
        return protocol
    
    @staticmethod
    def _qname_to_vessel_and_param(qname):
        """Split a 'component/param' qname. rsplit so a component containing '/' still works."""
        if '/' not in qname:
            raise ValueError(
                f"params_for_id target {qname!r} is not a 'component/param' name. Targets are "
                f"full qualified names, e.g. 'aortic_root/C' or 'global/q_lv_init'.")
        vessel, param = qname.rsplit('/', 1)
        return vessel.strip(), param.strip()

    @classmethod
    def params_for_id_csv_to_json(cls, csv_text_or_path):
        """The params_for_id document of a params_for_id CSV (its path or text): what
        ``cuflynx-upgrade params-for-id`` writes (``utilities/params_for_id_file.csv_to_document``).
        Pure: no model, so a front-end can show a user's CSV as the JSON it converts to."""
        from libcuflynx.utilities.params_for_id_file import csv_to_document
        return csv_to_document(csv_text_or_path)

    @staticmethod
    def _lower_prior_names(doc):
        """``doc`` with each entry's (and the defaults') ``prior`` in lower case, the only
        spelling the schema has."""
        if not isinstance(doc, dict):
            return doc
        doc = copy.deepcopy(doc)
        for entry in ([doc.get('defaults')] + list(doc.get('params') or [])):
            if isinstance(entry, dict) and isinstance(entry.get('prior'), str):
                entry['prior'] = entry['prior'].strip().lower()
        return doc

    @classmethod
    def resolve_params_for_id_doc(cls, doc, modifier_funcs=None, source=''):
        """Validate a params_for_id document and fold `defaults` into each entry.

        Resolution is a shallow per-key override -- an entry's own key wins over `defaults`, which
        wins over whatever circulatory_autogen derives later (the prior machinery's default_expr).
        `prior_params` merges per key too, so a defaults block setting prior_std does not wipe an
        entry's prior_mean.

        ``modifier_funcs`` is the registry modifier entries validate against (operation names,
        declared inputs); defaults to the built-in + funcs_user registry. Pass
        ``get_modifier_funcs(external_path)`` to also accept externally-defined functions.
        ``source`` names the file in an error.
        """
        if modifier_funcs is None:
            modifier_funcs = get_modifier_funcs(None)
        # The schema owns the document's structure (keys, types, the version, the prior names
        # and each prior's settings); prior names are read in any case, so they are lowered first.
        doc = cls._lower_prior_names(doc)
        validate_schema(PARAMS_FOR_ID_SCHEMA, doc, source=source or 'params_for_id',
                        what='params_for_id file')
        params = doc['params']
        defaults = doc.get('defaults') or {}

        resolved = []
        seen_names = {}
        for idx, raw in enumerate(params):

            entry = {k: v for k, v in defaults.items() if k != 'prior_params'}
            entry.update({k: v for k, v in raw.items() if k != 'prior_params'})
            merged_prior = dict(defaults.get('prior_params') or {})
            merged_prior.update(raw.get('prior_params') or {})
            if merged_prior:
                entry['prior_params'] = merged_prior

            has_targets = entry.get('targets') is not None
            has_modifies = entry.get('modifies') is not None
            if has_targets and has_modifies:
                raise ValueError(
                    f'params_for_id entry {idx} sets both "targets" and "modifies". An entry is '
                    f'either a parameter (targets) or a modifier of parameters (modifies), not '
                    f'both.')
            if not has_targets and not has_modifies:
                raise ValueError(
                    f'params_for_id entry {idx} needs a non-empty "targets" list of '
                    f'component/param names (or "modifies" for a modifier entry).')

            key = 'modifies' if has_modifies else 'targets'
            names = entry.get(key)
            if isinstance(names, str):
                names = [names]
            if not names or not isinstance(names, list):
                raise ValueError(
                    f'params_for_id entry {idx} needs a non-empty "{key}" list of '
                    f'component/param names.')
            # a nested vessel written by its path (heart/lv/E) is the model's heart__lv/E
            names = [output_model_name(t) for t in names]
            for qname in names:
                cls._qname_to_vessel_and_param(qname)
            entry[key] = names

            if has_modifies:
                modifier = entry.get('modifier') or DEFAULT_PARAM_MODIFIER
                if modifier not in modifier_funcs:
                    raise ValueError(
                        f'params_for_id entry {idx} has unknown modifier {modifier!r}. '
                        f'Registered modifier functions: {sorted(modifier_funcs)} (the '
                        f'built-ins, plus any file named by modifier_funcs_external_path).')
                entry['modifier'] = modifier
                entry['inputs'] = cls._validate_modifier_inputs(
                    idx, modifier, modifier_funcs[modifier], entry.get('inputs'))
                # A multiplier range that straddles zero flips the sign of every target
                # somewhere inside it. That is legal arithmetic and almost never intended.
                try:
                    lo, hi = float(entry.get('min')), float(entry.get('max'))
                except (TypeError, ValueError):
                    lo = hi = None
                if lo is not None and modifier == 'scale' and lo <= 0 < hi:
                    warnings.warn(
                        f'params_for_id entry {idx} ({entry.get("name", "?")}) is a scale '
                        f'modifier with min={lo} and max={hi}, a range crossing zero. Every '
                        f'target changes sign inside it; scale bounds are multipliers, not '
                        f'physical values.')
            elif entry.get('modifier') is not None:
                raise ValueError(
                    f'params_for_id entry {idx} sets "modifier" but has no "modifies". '
                    f'modifier only applies to a modifier entry.')
            elif entry.get('inputs') is not None:
                raise ValueError(
                    f'params_for_id entry {idx} sets "inputs" but has no "modifies". '
                    f'inputs supply a modifier function\'s extra model constants.')

            entry.setdefault('name', entry[key][0])
            name = str(entry['name'])
            if name in seen_names:
                raise ValueError(
                    f'params_for_id entry {idx} reuses the name {name!r}, already used by entry '
                    f'{seen_names[name]}. Entry names identify a parameter and must be unique.')
            seen_names[name] = idx
            entry['name'] = name
            resolved.append(entry)

        cls._validate_modifier_relationships(resolved)
        return resolved

    @classmethod
    def _validate_modifier_inputs(cls, idx, modifier, fn, raw_inputs):
        """Normalise and validate a modifier entry's ``inputs`` against the function's
        declaration.

        The function declares each input's name and type on the decorator
        (``@modifier_func(inputs={'subtract': 'list'})``); the entry supplies the model
        qname(s) whose *default* values the function will receive: a single qname string for
        ``'float'``, a non-empty list of qnames for ``'list'``. Everything is checked here, at
        parse time, so a typo'd input never reaches a calibration as a silently-absent kwarg.
        """
        declared = dict(getattr(fn, 'modifier_inputs', {}) or {})
        raw_inputs = dict(raw_inputs or {})

        unknown = set(raw_inputs) - set(declared)
        if unknown:
            raise ValueError(
                f'params_for_id entry {idx}: modifier {modifier!r} does not take input(s) '
                f'{sorted(unknown)}. Declared inputs: {declared or "none"}.')
        missing = set(declared) - set(raw_inputs)
        if missing:
            raise ValueError(
                f'params_for_id entry {idx}: modifier {modifier!r} requires input(s) '
                f'{sorted(missing)} ({ {k: declared[k] for k in sorted(missing)} }), naming '
                f'the model constant(s) whose default values the function receives.')

        normalised = {}
        for name, kind in declared.items():
            value = raw_inputs[name]
            if kind == 'float':
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f'params_for_id entry {idx}: input {name!r} of modifier '
                        f'{modifier!r} is type "float" and takes a single component/param '
                        f'qname string, got {value!r}.')
                qnames = [output_model_name(value)]
                normalised[name] = qnames[0]
            else:  # 'list'
                if isinstance(value, str):
                    value = [value]
                if not isinstance(value, list) or not value:
                    raise ValueError(
                        f'params_for_id entry {idx}: input {name!r} of modifier '
                        f'{modifier!r} is type "list" and takes a non-empty list of '
                        f'component/param qnames, got {value!r}.')
                qnames = [output_model_name(q) for q in value]
                normalised[name] = qnames
            for qname in qnames:
                cls._qname_to_vessel_and_param(qname)
        return normalised

    @staticmethod
    def _validate_modifier_relationships(entries):
        """Cross-entry rules that only make sense once every entry is known.

        Both are refusals rather than warnings because both produce a calibration that runs,
        converges and means nothing.
        """
        free_owner = {}
        for entry in entries:
            for qname in entry.get('targets', []):
                free_owner.setdefault(qname, entry['name'])

        modifier_names = {e['name'] for e in entries if e.get('modifies')}

        # 3. Two modifiers on the same parameter multiply: p = theta_1 * theta_2 * baseline, so
        #    only the product is identifiable and each factor alone is meaningless -- the same
        #    flat ridge as rule 1, reached a different way.
        modified_by = {}
        for entry in entries:
            for qname in entry.get('modifies', []):
                if qname in modified_by:
                    raise ValueError(
                        f"params_for_id: '{qname}' is modified by both "
                        f"'{modified_by[qname]}' and '{entry['name']}'. Two modifiers on one "
                        f"parameter multiply, so only their product is identifiable and neither "
                        f"factor means anything on its own. Combine them into one modifier.")
                modified_by[qname] = entry['name']

        for entry in entries:
            modifies = entry.get('modifies')
            if not modifies:
                continue
            for qname in modifies:
                # 1. A modified parameter must not also be calibrated freely. (theta, p) and
                #    (theta*k, p/k) give an identical cost, so the optimiser wanders a flat
                #    ridge and both reported values are meaningless.
                if qname in free_owner:
                    raise ValueError(
                        f"params_for_id: '{qname}' is modified by '{entry['name']}' and is also "
                        f"a free parameter in entry '{free_owner[qname]}'. That is structurally "
                        f"unidentifiable -- scaling the modifier and dividing the free parameter "
                        f"by the same factor gives an identical cost, so neither value means "
                        f"anything. Remove one of the two entries.")
                # 2. One level, no chains: a modifier of a modifier has no defined baseline.
                if qname in modifier_names:
                    raise ValueError(
                        f"params_for_id: '{entry['name']}' modifies '{qname}', which is itself a "
                        f"modifier. Modifiers apply to model parameters only -- chains are not "
                        f"supported.")

    def get_param_id_info(self, params_for_id_path, idxs_to_ignore= None):
    
        if not params_for_id_path:
            print(f'params_for_id_path cannot be None, exiting')
            return None

        # JSON only: a CSV is refused, naming cuflynx-upgrade params-for-id
        from libcuflynx.utilities.params_for_id_file import read_params_for_id
        doc = read_params_for_id(params_for_id_path)
        entries = self.resolve_params_for_id_doc(
            doc, modifier_funcs=get_modifier_funcs(self.modifier_funcs_external_path),
            source=str(params_for_id_path))
        return self._build_param_id_info_from_entries(entries, idxs_to_ignore=idxs_to_ignore)

    def get_param_id_info_from_entries(self, params_for_id_entries, idxs_to_ignore=None):
        """
        Build param_id_info from a list/dict of parameter entries.
        Each entry should include: vessel_name, param_name, min, max. Entries in the form of a
        params_for_id file (``targets`` or ``modifies``), or the whole ``{"version", "params"}``
        document, are read as the file is.
        """
        if params_for_id_entries is None:
            print('params_for_id_entries cannot be None, exiting')
            return None

        # Allow callers to pass a dict wrapper
        if isinstance(params_for_id_entries, dict):
            if "params_for_id_path" in params_for_id_entries:
                return self.get_param_id_info(params_for_id_entries["params_for_id_path"],
                                              idxs_to_ignore=idxs_to_ignore)
            if "params" in params_for_id_entries:
                params_for_id_entries = params_for_id_entries["params"]

        if isinstance(params_for_id_entries, dict) and 'version' in params_for_id_entries:
            doc = params_for_id_entries
        elif isinstance(params_for_id_entries, list) and any(
                isinstance(entry, dict) and ('targets' in entry or 'modifies' in entry)
                for entry in params_for_id_entries):
            from libcuflynx.utilities.params_for_id_file import VERSION
            doc = {'version': VERSION, 'params': params_for_id_entries}
        else:
            doc = None
        if doc is not None:
            entries = self.resolve_params_for_id_doc(
                doc, modifier_funcs=get_modifier_funcs(self.modifier_funcs_external_path),
                source='params_for_id entries')
            return self._build_param_id_info_from_entries(entries, idxs_to_ignore=idxs_to_ignore)

        if not isinstance(params_for_id_entries, list):
            raise ValueError("params_for_id_entries must be a list of dicts or include params_for_id_path")

        input_params = pd.DataFrame(params_for_id_entries)
        return self._build_param_id_info_from_df(input_params, idxs_to_ignore=idxs_to_ignore)

    def _build_param_id_info_from_entries(self, entries, idxs_to_ignore=None):
        """Build param_id_info from resolved params_for_id entries (the canonical JSON shape).

        This is the single builder; the CSV and the programmatic dict API both convert to entries
        first. Output shape is unchanged from the CSV-driven builder it replaces -- param_names is
        still a list of qname lists, one per calibrated variable -- so every consumer, including
        #376's grouped set_param_vals and the Sobol split, keeps working untouched.
        """
        if not entries:
            raise ValueError("No parameter entries provided")

        if idxs_to_ignore is not None:
            ignore = set(idxs_to_ignore)
            entries = [e for i, e in enumerate(entries) if i not in ignore]
            if not entries:
                raise ValueError("No parameter entries provided")

        N_params = len(entries)
        param_id_info = {}
        # A modifier looks exactly like a grouped row to every consumer: one variable to the
        # sampler and to the optimiser, N parameters to set. The only difference is what value
        # each of the N receives, which is resolved when the values are expanded (see
        # expand_modifier_param_vals) rather than here.
        param_id_info["param_names"] = [
            list(e["modifies"]) if e.get("modifies") else list(e["targets"]) for e in entries]

        # Simplified names for the generator, per target rather than per entry. Deciding the whole
        # row from the first vessel meant a row mixing 'global' with named vessels emitted one gen
        # name and dropped the rest, while param_names kept all of them, so the two positional
        # lists stopped describing the same parameters (#350).
        param_names_for_gen = []
        for entry, qnames in zip(entries, param_id_info["param_names"]):
            gen = []
            for qname in qnames:
                vessel, param = self._qname_to_vessel_and_param(qname)
                # One statement of the rule (#210): param_name_for_gen is what tools import.
                gen.append(param_name_for_gen(vessel, param))
            param_names_for_gen.append(gen)

        def _numeric(key):
            out = np.empty(N_params, dtype=float)
            for II, entry in enumerate(entries):
                raw = entry.get(key)
                try:
                    out[II] = float(raw) if raw is not None and str(raw).strip() != '' else np.nan
                except (TypeError, ValueError):
                    out[II] = np.nan
            return out

        param_id_info["param_mins"] = _numeric("min")
        param_id_info["param_maxs"] = _numeric("max")

        def _plot_name(entry):
            raw = entry.get("name_for_plotting")
            if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == '':
                # A modifier falls back to its own name, not to one of the parameters it
                # modifies -- theta is its own quantity (dimensionless for scale) and labelling
                # it with a target's name would misreport what was calibrated.
                return entry["name"] if entry.get("modifies") else entry["targets"][0]
            return raw

        param_id_info["param_names_for_plotting"] = np.array(
            [_plot_name(entry) for entry in entries])

        param_id_info["param_prior_types"] = np.array([
            normalise_prior_type(entries[II].get("prior"), row_idx=II) for II in range(N_params)
        ])

        # normalise_prior_params takes anything with .get(), so the entry's prior_params mapping
        # is passed straight in -- the hyper-parameters live under their own key in JSON, but the
        # validation that owns which prior takes which is unchanged.
        # min/max travel with the hyper-parameters: normalise_prior_params checks a centre
        # declared `within_bounds` against the row's own range, and every prior is truncated to
        # [min, max], so a mean outside it describes a peak the sampler can never reach. Passing
        # prior_params alone silently disabled that check (#365).
        param_id_info["param_prior_params"] = [
            normalise_prior_params(
                param_id_info["param_prior_types"][II],
                {**dict(entries[II].get("prior_params") or {}),
                 'min': entries[II].get('min'), 'max': entries[II].get('max')},
                row_idx=II)
            for II in range(N_params)
        ]

        param_id_info["param_unbounded"] = np.array([
            _truthy_flag(entries[II].get(PARAM_UNBOUNDED_COLUMN)) for II in range(N_params)
        ])
        for II in range(N_params):
            if not param_id_info["param_unbounded"][II]:
                if not np.isfinite(param_id_info["param_mins"][II]) or \
                        not np.isfinite(param_id_info["param_maxs"][II]):
                    raise ValueError(
                        f"params_for_id row {II}: min and max are required unless "
                        f"'{PARAM_UNBOUNDED_COLUMN}' is set.")
                continue
            lo, hi = derive_bounds_from_prior(
                param_id_info["param_prior_types"][II],
                param_id_info["param_prior_params"][II],
                row_idx=II,
            )
            param_id_info["param_mins"][II] = lo
            param_id_info["param_maxs"][II] = hi

        param_id_info["param_names_for_gen"] = param_names_for_gen
        param_id_info["param_entry_names"] = [e["name"] for e in entries]

        # One display label per calibrated variable. A grouped row joins its qnames; a modifier
        # uses its own name. Downstream (the SALib problem, plots) reads this rather than
        # rebuilding it, so the two cannot drift.
        param_id_info["param_labels"] = [
            str(param_id_info["param_names_for_plotting"][II]) if entries[II].get("modifies")
            else '+'.join(param_id_info["param_names"][II])
            for II in range(N_params)
        ]

        # The modifier record downstream tools code against. `index` is a position in
        # param_names/param_labels and is computed *after* idxs_to_ignore filtering, so it is
        # always valid for the param_id_info it ships with -- but match on `name` if you carry a
        # modifier between two different builds. `baselines` is filled in once a simulation
        # helper is available (resolve_modifier_baselines); it is None until then rather than
        # absent, so a consumer can tell "not resolved yet" from "no baseline".
        param_id_info["modifiers"] = [
            {
                "index": II,
                "name": entries[II]["name"],
                "modifier": entries[II].get("modifier", DEFAULT_PARAM_MODIFIER),
                "targets": list(entries[II]["modifies"]),
                "baselines": None,
                # The model constants the modifier function's declared inputs name (qnames);
                # their default values land in `resolved_inputs` alongside the baselines.
                "inputs": dict(entries[II].get("inputs") or {}),
                "resolved_inputs": None,
                # Per-target affine coefficients of p_i = a_i*theta + b_i, probed at resolve
                # time: a_i is the gradient chain-rule weight, and inverting at the first
                # target's baseline gives theta's starting value.
                "affine": None,
                # The entry's `theta`: its nominal value in place of the identity.
                "theta": entries[II].get("theta"),
            }
            for II in range(N_params) if entries[II].get("modifies")
        ]
        # Recorded so resolve_modifier_baselines / expand_modifier_param_vals load the same
        # registry (including external functions) that the entries were validated against.
        param_id_info["modifier_funcs_external_path"] = getattr(
            self, 'modifier_funcs_external_path', None)

        return param_id_info

    def _build_param_id_info_from_df(self, input_params, idxs_to_ignore=None):
        """Adapter for the programmatic entries API (vessel_name / param_name dicts).

        The documented in-code form of params_for_id is a list of
        {vessel_name, param_name, min, max, name_for_plotting}, and vessel_name may be a list
        sharing one calibrated value. That is converted to canonical entries here so it goes
        through the same builder as the CSV and the JSON -- one code path, three front doors.
        """
        if input_params is None or getattr(input_params, 'empty', False):
            raise ValueError("No parameter entries provided")

        required_cols = {"vessel_name", "param_name", "min", "max"}
        missing = required_cols - set(input_params.columns)
        if missing:
            raise ValueError(f"params_for_id is missing required columns: {sorted(list(missing))}")

        def _vessels(val):
            if isinstance(val, list):
                return [str(v).strip() for v in val]
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return []
            return [v.strip() for v in str(val).strip().split() if v.strip()]

        def _present(value):
            if value is None:
                return False
            if isinstance(value, float) and np.isnan(value):
                return False
            return str(value).strip() != ''

        entries = []
        for II in range(input_params.shape[0]):
            row = input_params.iloc[II]
            vessels = _vessels(row["vessel_name"])
            param_name = str(row["param_name"]).strip()
            if not vessels or not param_name:
                raise ValueError(
                    f'params_for_id entry {II}: both vessel_name and param_name are required.')
            entry = {'targets': [f'{v}/{param_name}' for v in vessels]}
            entry['name'] = entry['targets'][0]
            for key in ('param_type', 'name_for_plotting', 'comment', 'prior', 'min', 'max'):
                if key in input_params.columns and _present(row.get(key)):
                    entry[key] = row[key]
            if PARAM_UNBOUNDED_COLUMN in input_params.columns \
                    and _present(row.get(PARAM_UNBOUNDED_COLUMN)):
                entry[PARAM_UNBOUNDED_COLUMN] = _truthy_flag(row[PARAM_UNBOUNDED_COLUMN])
            prior_params = {name: row[name] for name in PARAMS_FOR_ID_CSV_PRIOR_COLUMNS
                            if name in input_params.columns and _present(row.get(name))}
            if prior_params:
                entry['prior_params'] = prior_params
            entries.append(entry)

        # Names come from the first target here, so duplicates are possible in a way the JSON
        # front door forbids; de-duplicate positionally rather than refusing a form that has
        # always been legal.
        seen = {}
        for entry in entries:
            base = entry['name']
            if base in seen:
                seen[base] += 1
                entry['name'] = f'{base}#{seen[base]}'
            else:
                seen[base] = 0

        return self._build_param_id_info_from_entries(entries, idxs_to_ignore=idxs_to_ignore)

    def save_param_names(self, param_id_info, output_dir):
        """
        Saves the generated parameter names and generator names to CSV files.
        Requires the dictionary returned by _process_param_info.
        """
        if rank == 0:
            # 1. Save param_names (vessel_name/param_name format)
            param_names_path = os.path.join(output_dir, 'param_names.csv')
            with open(param_names_path, 'w', newline='') as f:
                wr = csv.writer(f)
                wr.writerows(param_id_info["param_names"])
            
            # 2. Save param_names_for_gen (simplified format)
            param_gen_path = os.path.join(output_dir, 'param_names_for_gen.csv')
            with open(param_gen_path, 'w', newline='') as f:
                wr = csv.writer(f)
                wr.writerows(param_id_info["param_names_for_gen"])

            # 3. Save the modifier records (see save_param_modifiers). At this point the
            #    baselines may still be None -- parsing happens before a simulation helper
            #    exists -- so the calibration run re-saves once they are resolved.
            save_param_modifiers(param_id_info, output_dir)

            # 4. Save the parameter bounds. best_param_vals_history.csv is NORMALISED, so
            #    without these it cannot be turned back into parameter values from the run
            #    directory alone -- which is what param_id.run_history.read_run_history needs
            #    in order not to require a live param_id_info (CUFLynx #210).
            from libcuflynx.param_id.run_history import save_param_bounds
            save_param_bounds(param_id_info, output_dir)
        return




