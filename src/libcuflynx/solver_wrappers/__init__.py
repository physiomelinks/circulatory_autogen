"""
Solver wrapper factory.

Provides access to the Myokit, libOpenCOR, SciPy, CasADi and other solvers through a common API.
"""
import os
import traceback

from libcuflynx.solver_wrappers.python_solver_helper import SimulationHelper as PythonSimulationHelper
from libcuflynx.parsers.solver_names import canonical_solver_name

#: Why each optional backend failed to import, keyed by backend name. A backend is optional
#: because it may genuinely not be installed -- but the import can also fail for reasons that
#: have nothing to do with installation, and those used to be indistinguishable: every failure
#: became a bare `None` and then the same "X is not available" message, whatever went wrong.
#: A real example is a fresh CI runner where two MPI ranks import myokit at once and race on
#: creating ~/.config/myokit/myokit.ini; the message said myokit was not installed, when it was.
#: Keeping the reason turns that into something a user can act on (see _unavailable_message).
BACKEND_IMPORT_ERRORS = {}


def _record_import_error(name, exc):
    BACKEND_IMPORT_ERRORS[name] = ''.join(
        traceback.format_exception_only(type(exc), exc)).strip()


#: The pip extra that installs each optional backend, for the message a user gets when it is
#: missing (#435). "CasADi is not available" is only half an answer when CasADi is an extra --
#: the actionable half is which extra. AADC has no extra: it is not on PyPI under a libcuflynx
#: extra.
BACKEND_EXTRAS = {
    'CasADi': 'casadi',
    'libOpenCOR': 'libopencor',
    'emulator': 'emulation',
}


def _install_hint(backend):
    """`pip install "libcuflynx[x]"` for a backend that has an extra, else ''."""
    extra = BACKEND_EXTRAS.get(backend)
    if not extra:
        return ''
    return f' Install it with `pip install "libcuflynx[{extra}]"`.'


def _unavailable_message(backend, solver):
    """The error for a solver whose backend did not import, naming the underlying cause.

    Three cases, because they have three different fixes. A missing package is an install, and
    the message ends with the command. An import that raised for some other reason is *not* an
    install, and saying so stops a user reinstalling a package that is already there. A backend
    that never recorded a reason at all falls back to the plain statement.
    """
    reason = BACKEND_IMPORT_ERRORS.get(backend)
    if not reason:
        return f"{backend} solver requested but {backend} is not available.{_install_hint(backend)}"
    if reason.startswith('ModuleNotFoundError'):
        return (f"{solver} solver requested but the {backend} backend is not installed: "
                f"{reason}.{_install_hint(backend)}")
    return (f"{solver} solver requested but the {backend} backend failed to import: {reason}. "
            f"If {backend} is installed, this is not an installation problem -- the import "
            f"itself raised, and that error is the one to fix.")


try:
    from libcuflynx.solver_wrappers.myokit_helper import SimulationHelper as MyokitSimulationHelper
except Exception as _exc:                                # noqa: BLE001 - reason is recorded
    MyokitSimulationHelper = None
    _record_import_error('Myokit', _exc)

# libopencor_helper imports without libOpenCOR and raises from require_libopencor() when the
# solver is selected, so this try/except only catches other import failures.
try:
    from libcuflynx.solver_wrappers.libopencor_helper import (
        LibOpenCORUnavailableError, SimulationHelper as LibOpenCORSimulationHelper,
        is_libopencor_available, require_libopencor)
except Exception as _exc:
    LibOpenCORSimulationHelper = None
    LibOpenCORUnavailableError = RuntimeError

    def is_libopencor_available():
        return False

    def require_libopencor(solver='CVODE_libopencor'):
        raise RuntimeError(_unavailable_message('libOpenCOR', solver))

    _record_import_error('libOpenCOR', _exc)

try:
    from libcuflynx.solver_wrappers.batched_c_helper import SimulationHelper as BatchedCSimulationHelper
    from libcuflynx.solver_wrappers.batched_c_helper import CVODESSimulationHelper as CVODESBatchedCSimulationHelper
except Exception as _exc:
    BatchedCSimulationHelper = CVODESBatchedCSimulationHelper = None
    _record_import_error('BE_batched_c', _exc)

try:
    from libcuflynx.solver_wrappers.casadi_python_solver_helper import SimulationHelper as CasADiPythonSimulationHelper
except Exception as _exc:
    CasADiPythonSimulationHelper = None
    _record_import_error('CasADi', _exc)

try:
    from libcuflynx.solver_wrappers.aadc_python_solver_helper import SimulationHelper as AadcPythonSimulationHelper
except Exception as _exc:
    AadcPythonSimulationHelper = None
    _record_import_error('AADC', _exc)

try:
    from libcuflynx.solver_wrappers.emulator_solver_helper import SimulationHelper as EmulatorSimulationHelper
except Exception as _exc:
    EmulatorSimulationHelper = None
    _record_import_error('emulator', _exc)

try:
    from libcuflynx.solver_wrappers.external_simulation_helper import SimulationHelper as ExternalSimulationHelper
except Exception as _exc:
    ExternalSimulationHelper = None
    _record_import_error('external', _exc)

# Not `from mpi4py import MPI`. This module picks a solver; it has no collectives
# to run. That import initialised MPI and registered an atexit MPI_Finalize for
# every consumer who merely wanted a forward solve -- and that finalise aborts on
# macOS when a NIC goes away, on machines with no MPI installed (#396).
# mpi_utils answers "is it installed" without opening it.
from libcuflynx.utilities.mpi_utils import mpi_available as _mpi_available

_MPI_AVAILABLE = _mpi_available()


def get_simulation_helper(model_path: str = None, solver: str = None,
                          model_type: str = None, dt: float = None, sim_time: float = None,
                          solver_info: dict = None, pre_time: float = 0.0,
                          use_emulator: bool = False, emulator_dir: str = None,
                          emulator_bundle=None, out_of_bounds: str = None):
    """Create a `SimulationHelper` for the requested solver.

    Returns the appropriate backend (Myokit, libOpenCOR, SciPy, CasADi, ...) based on
    ``solver`` and ``model_type``. All backends share the common
    [`SimulationHelper`][solver_wrappers.python_solver_helper.SimulationHelper]
    method surface.

    Args:
        model_path: Path to the generated model file.
        solver: Solver identifier. One of:

            - ``'CVODE_myokit'``: Myokit CVODE for CellML models (the default).
            - ``'CVODE_libopencor'``: libOpenCOR CVODE for CellML models. Needs the
              ``libopencor`` extra (Python 3.12 or later); raises
              `LibOpenCORUnavailableError` without it.
            - ``'BE_batched_c'``: generated C for CellML models, each block of independent
              states integrated on its own by adaptive backward Euler, on ``solver_info``
              ``threads`` threads (needs a C compiler and CMake).
            - ``'CVODES_batched_c'``: as ``'BE_batched_c'``, each block integrated by its own
              CVODES (also needs SUNDIALS 6 or later).
            - ``'solve_ivp'``: Python/SciPy solver for ``model_type='python'``
              (method set via ``solver_info``, e.g. RK45, BDF).
            - ``'casadi_integrator'``: CasADi integrator for
              ``model_type='casadi_python'`` (cvodes, idas, collocation, rk).
            - ``'external'``: a user-supplied solver class that does its own time
              stepping, for ``model_type='external_python'``.
            - ``'CVODE'``, ``'RK4'``, ``'explEul'``, ``'Heun'``, ``'midpoint'``: the generated
              C++ model's own solvers, for ``model_type='cpp'`` (states only;
              `libcuflynx.solver_wrappers.cpp_helper`).
        model_type: ``'cellml'``, ``'python'``, ``'casadi_python'``, ``'external_python'``
            or ``'cpp'``.
        dt: Output sampling step (s).
        sim_time: Logged simulation duration (s).
        solver_info: Solver config dict (e.g. ``MaximumStep``, ``method``).
        pre_time: Unlogged steady-state spin-up duration (s).
        use_emulator: Answer from a trained emulator instead of integrating (issue #333).
            ``solver`` keeps naming the *truth* solver -- the one an emulator was trained
            against, and the one to compare its answers with -- so this is a separate flag
            rather than another solver name.
        emulator_dir: Directory holding the trained emulator, when ``use_emulator``.
        emulator_bundle: An already-loaded ``EmulatorBundle``, used instead of reading
            ``emulator_dir``.
        out_of_bounds: What the emulator does off its training box: 'error', 'warn' or 'clip'.
            None (the default) takes what the emulator was trained with, else 'error'.

    Returns:
        SimulationHelper: The backend instance for the requested solver. When the generated
        model has python derivations (``<prefix>_python_derivations.json`` beside it), its
        ``set_param_vals`` also sets the outputs of those that read a parameter it set
        (`libcuflynx.derivations.runtime`), and its ``python_derivations`` holds them; any other
        helper is returned as the backend built it.

    Raises:
        ValueError: If the solver is unknown or incompatible with ``model_type``.
        RuntimeError: If the requested backend is not installed.
    """
    helper = _simulation_helper(model_path, solver, model_type, dt, sim_time, solver_info,
                                pre_time, use_emulator, emulator_dir, emulator_bundle,
                                out_of_bounds)
    if use_emulator:
        return helper
    # the model's python derivations run whenever a parameter they read is set
    from libcuflynx.derivations.runtime import attach_python_derivations
    return attach_python_derivations(helper, model_path)


def _simulation_helper(model_path, solver, model_type, dt, sim_time, solver_info, pre_time,
                       use_emulator, emulator_dir, emulator_bundle, out_of_bounds):
    if use_emulator:
        if EmulatorSimulationHelper is None:
            # Same reason-carrying message as every other backend (#410): "not
            # available" hides the difference between "autoemulate is missing"
            # and "the import itself raised", and only one of those is an install.
            raise RuntimeError(_unavailable_message('emulator', 'use_emulator'))
        return EmulatorSimulationHelper(emulator_dir, dt, sim_time, solver_info,
                                        pre_time=pre_time, bundle=emulator_bundle,
                                        out_of_bounds=out_of_bounds)

    # Define valid solver types
    cellml_solvers = ['CVODE_myokit', 'CVODE_libopencor', 'BE_batched_c', 'CVODES_batched_c']
    python_solvers = ['solve_ivp']
    solve_ivp_methods = ['RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA', 'RK4', 'forward_euler']
    casadi_solvers = ['casadi_integrator']
    aadc_solvers = ['aadc_semi_implicit']
    external_solvers = ['external']

    # cellml is the fall-through: nothing here tests for it.
    is_python_model = (model_type == 'python')
    is_casadi_python_model = (model_type == 'casadi_python')
    is_aadc_python_model = (model_type == 'aadc_python')
    is_external_model = (model_type == 'external_python')


    if model_type == 'cpp':
        from libcuflynx.parsers.PrimitiveParsers import SOLVER_SCHEMA
        from libcuflynx.solver_wrappers.cpp_helper import CppSimulationHelper
        cpp_solvers = SOLVER_SCHEMA['solvers_by_model_type']['cpp']
        solver = solver or (solver_info or {}).get('solver') or 'CVODE'
        if solver not in cpp_solvers:
            raise ValueError(f"Solver {solver} cannot run a cpp model: use one of {cpp_solvers}.")
        return CppSimulationHelper(model_path, dt, sim_time, {**(solver_info or {}), 'solver': solver},
                                   pre_time=pre_time)

    # Check for explicit solver specification with validation
    solver = canonical_solver_name(solver)
    if solver == 'CVODE_libopencor':
        if model_type not in (None, 'cellml'):
            raise ValueError("CVODE_libopencor runs CellML models (model_type 'cellml').")
        require_libopencor('CVODE_libopencor')
        if LibOpenCORSimulationHelper is None:
            raise RuntimeError(_unavailable_message('libOpenCOR', 'CVODE_libopencor'))
        return LibOpenCORSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
    elif solver == 'CVODE_myokit':
        if is_python_model:
            raise ValueError("CVODE_myokit solver cannot be used with Python models. Use a solve_ivp method instead.")
        if MyokitSimulationHelper is not None:
            return MyokitSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
        else:
            raise RuntimeError(_unavailable_message('Myokit', 'CVODE_myokit'))
    elif solver in ('BE_batched_c', 'CVODES_batched_c'):
        if is_python_model or is_casadi_python_model or is_aadc_python_model or is_external_model:
            raise ValueError(f"{solver} solver runs CellML models (model_type 'cellml').")
        if BatchedCSimulationHelper is None:
            raise RuntimeError(_unavailable_message('BE_batched_c', solver))
        if solver == 'BE_batched_c':
            return BatchedCSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
        return CVODESBatchedCSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
    elif solver in python_solvers:
        if not is_python_model:
            raise ValueError(f"solve_ivp method {solver} can only be used with Python models. Use CVODE_myokit or CVODE_libopencor for CellML models.")
        if not model_path.endswith('.py'):
            raise ValueError(f"model_path {model_path} does not end with .py, which is required for Python models")
        return PythonSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
    elif solver in casadi_solvers:
        if not is_casadi_python_model:
            raise ValueError(f"Solver {solver} can only be used for CasADi Python models.")
        if CasADiPythonSimulationHelper is not None:
            return CasADiPythonSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
        else:
            raise RuntimeError(_unavailable_message('CasADi', solver))
    elif solver in aadc_solvers:
        if not is_aadc_python_model:
            raise ValueError(f"Solver {solver} can only be used for AADC Python models (model_type='aadc_python').")
        if AadcPythonSimulationHelper is not None:
            return AadcPythonSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
        else:
            raise RuntimeError("AADC solver requested but aadc package is not installed. pip install aadc")
    elif solver in external_solvers:
        if not is_external_model:
            raise ValueError(f"Solver {solver} can only be used for external Python models (model_type='external_python').")
        if not model_path.endswith('.py'):
            raise ValueError(f"model_path {model_path} does not end with .py, which is required for external_python models (the file defining SIM_HELPER)")
        if ExternalSimulationHelper is None:
            raise RuntimeError(_unavailable_message('external', solver))
        # The user's class owns its own time stepping; this helper only wraps it in the shared
        # SimulationHelper surface.
        return ExternalSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
    elif solver is not None:
        # Unknown solver type
        raise ValueError(f"Unknown solver {solver}. Valid options are: {cellml_solvers} for CellML models, {python_solvers} for Python models, {casadi_solvers} for CasADi Python models, and {external_solvers} for external Python models.")

    # Backward compatibility logic
    if is_python_model:
        return PythonSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)
    # CellML models default to Myokit, as SOLVER_SCHEMA['default_solver_by_model_type'] does.
    if MyokitSimulationHelper is None:
        raise RuntimeError(_unavailable_message('Myokit', 'CVODE_myokit'))
    return MyokitSimulationHelper(model_path, dt, sim_time, solver_info, pre_time=pre_time)

def get_simulation_helper_from_inp_data_dict(inp_data_dict):
    """Create a `SimulationHelper` from a configuration dict.

    Convenience wrapper around
    [`get_simulation_helper`][solver_wrappers.get_simulation_helper] that reads
    ``model_path``, ``solver_info`` (and its ``solver``), ``model_type``, ``dt``,
    ``sim_time`` and ``pre_time`` from the dict -- and ``use_emulator`` plus
    ``emulator_settings``, so a configured emulator is picked up here too.

    Args:
        inp_data_dict: Configuration dict (see
            [`get_default_inp_data_dict`][utilities.utility_funcs.get_default_inp_data_dict]).

    Returns:
        SimulationHelper: The backend instance for the configured solver.
    """
    if inp_data_dict.get("sim_time") is None:
        from libcuflynx.errors import CAInputError
        raise CAInputError(
            "No simulation time: name an obs_data (param_id_obs_path) whose protocol_info gives "
            "pre_times and sim_times, or set sim_time (and pre_time) in the dict built in code.")
    emulator_settings = inp_data_dict.get("emulator_settings") or {}
    use_emulator = bool(inp_data_dict.get("use_emulator", False))
    emulator_dir = None
    if use_emulator:
        from libcuflynx.emulators.emulator_trainer import resolve_emulator_dir
        emulator_dir = resolve_emulator_dir(inp_data_dict)
    return get_simulation_helper(model_path=inp_data_dict["model_path"], solver=inp_data_dict["solver_info"]["solver"], model_type=inp_data_dict["model_type"], dt=inp_data_dict["dt"], sim_time=inp_data_dict["sim_time"], solver_info=inp_data_dict["solver_info"], pre_time=inp_data_dict["pre_time"],
                                 use_emulator=use_emulator, emulator_dir=emulator_dir,
                                 # None -> what the emulator was trained with.
                                 out_of_bounds=emulator_settings.get("out_of_bounds"))

__all__ = [
    "get_simulation_helper",
    "PythonSimulationHelper",
    "MyokitSimulationHelper",
    "BatchedCSimulationHelper",
    "CVODESBatchedCSimulationHelper",
    "LibOpenCORSimulationHelper",
    "LibOpenCORUnavailableError",
    "is_libopencor_available",
    "require_libopencor",
    "CasADiPythonSimulationHelper",
    "EmulatorSimulationHelper",
    "ExternalSimulationHelper",
]
