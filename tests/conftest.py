"""
Pytest configuration file for circulatory_autogen tests.

It provides fixtures for test data, configuration, and deterministic randomness.
"""
import os
import re
import sys



TEST_RESOURCES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_inputs', 'resources')

def _validate_aadc_license():
    """Record a throwaway AADC tape to force the licence check, and report whether
    it succeeded.

    This MUST run before ``mpi4py.MPI`` is imported. AADC validates its licence over
    the network via LicenseSpring/libcurl, and once MPI is loaded into the process the
    curl TLS backend can no longer be initialised ("Could not initialize curl TLS
    backend"), so every subsequent ``start_recording()`` raises ``RuntimeError: AADC
    License check failed`` — even with a perfectly valid licence. Validating here caches
    the licence while curl still works, and it stays usable for the rest of the session.
    """
    try:
        import aadc
        import numpy

        funcs = aadc.Functions()
        funcs.start_recording()
        x = aadc.idouble(2.0)
        x_arg = x.mark_as_input()
        y = x * x
        y_res = y.mark_as_output()
        funcs.stop_recording()
        aadc.evaluate(funcs, {y_res: [x_arg]}, {x_arg: numpy.array([3.0])},
                      aadc.ThreadPool(1))
        return True
    except ImportError:
        # aadc simply isn't installed -- the ordinary case on CI and for most contributors.
        return False
    except RuntimeError as exc:
        # Only an actual licence failure means "skip". Anything else raised by
        # start_recording/mark_as_input/evaluate is a genuine regression in the AADC tape
        # path, and swallowing it here would report the entire AADC suite as "skipped, no
        # Matlogica licence" with the run still green -- hiding exactly the breakage these
        # tests exist to catch.
        if 'License' in str(exc) or 'licence' in str(exc).lower():
            return False
        raise


# Whether AADC is installed *and* licensed. AADC's forward solves run unlicensed, but
# anything that records a tape (the gradients) does not, so licence-gated tests skip
# rather than fail. See the `aadc_licensed` fixture.
AADC_LICENSE_AVAILABLE = _validate_aadc_license()

import yaml
import shutil
import pytest
import numpy as np
import random
try:
    import fcntl
except ImportError:  # Windows, where the suite runs on one process and needs no lock
    fcntl = None
import io
import contextlib
import time
try:
    from mpi4py import MPI
except ModuleNotFoundError:
    MPI = None  # set below, once src/ is on sys.path

# Put this worktree's src/ first on sys.path so the suite exercises the libcuflynx in
# this tree rather than a copy pip happens to have installed elsewhere. This is the
# only sys.path surgery the package itself needs.
_TEST_ROOT = os.path.join(os.path.dirname(__file__), '..')
_SRC_DIR = os.path.join(_TEST_ROOT, 'src')
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
# Also put the repo root on sys.path so top-level packages (e.g. `benchmarks`, which
# test_param_id imports for the shared FitzHugh-Nagumo benchmark) are importable regardless of
# how pytest was invoked. Without this, `pytest tests/` in CI fails to even collect
# test_param_id with `ModuleNotFoundError: No module named 'benchmarks'`.
_ROOT_DIR = os.path.abspath(_TEST_ROOT)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def _launcher_reports_one_rank(env):
    """Whether the MPI launcher that started this process says the job has one rank."""
    sizes = [env[var] for var in ('PMI_SIZE', 'OMPI_COMM_WORLD_SIZE') if var in env]
    return bool(sizes) and all(size == '1' for size in sizes)


def _mpi_without_mpi4py(env=None):
    """``libcuflynx.utilities.mpi_utils``'s serial ``MPI`` for a run without mpi4py.

    mpi4py is the optional ``[mpi]`` extra, and a single-rank run (plain ``pytest`` or
    ``mpiexec -n 1``) needs none of it. A multi-rank launch, or one whose size is unknown,
    raises ``mpi_utils.MPI4PY_MISSING_MESSAGE``: every rank would otherwise run the whole
    suite as rank 0 of 1 and clear the others' shared result files.
    """
    from libcuflynx.utilities import mpi_utils

    env = os.environ if env is None else env
    if _launcher_reports_one_rank(env):
        env = {}
    return mpi_utils.get_MPI(env)


if MPI is None:
    MPI = _mpi_without_mpi4py()

from libcuflynx.scripts.script_generate_with_new_architecture import generate_with_new_architecture

# Store pytest config for hooks that need plugin access (xdist reports lack config)
_PYTEST_CONFIG = None
_AUTOGEN_RESULTS_FILE = os.path.join(os.path.dirname(__file__), "..", ".pytest_one_rank_results")
# Must match the autogen_status_file fixture: the completion counter that
# wait_for_autogen_if_needed blocks on.
_AUTOGEN_STATUS_FILE = os.path.join(os.path.dirname(__file__), "..", ".pytest_autogen_status")
_MISC_RESULTS_FILE = os.path.join(os.path.dirname(__file__), "..", ".pytest_misc_results")
_SOLVER_RESULTS_FILE = os.path.join(os.path.dirname(__file__), "..", ".pytest_solver_results")
_SESSION_START = None
_PARAM_ID_RESULTS_FILE = os.path.join(os.path.dirname(__file__), "..", ".pytest_param_id_results")
_TEST_OUTPUT_ROOT = os.path.join(os.path.dirname(__file__), "test_outputs")
# _AUTOGEN_CONFIGS = [
#     {"file_prefix": "3compartment", "input_param_file": "3compartment_parameters.json", "model_type": "cellml", "solver": "CVODE_myokit"},
#     {"file_prefix": "simple_physiological", "input_param_file": "simple_physiological_parameters.json", "model_type": "cellml", "solver": "CVODE_myokit"},
#     {"file_prefix": "test_fft", "input_param_file": "test_fft_parameters.json", "model_type": "cellml", "solver": "CVODE_myokit"},
# ]
_LOCK_FILE = os.path.realpath(os.path.join(_TEST_ROOT, ".pytest_param_id_lock"))
_PARAM_ID_TRIGGERS = ("test_param_id", "compare_optimisers", "test_sensitivity_analysis",
                      "test_UQ")


def _is_autogen_like_nodeid(nodeid: str) -> bool:
    return (
        "test_autogeneration" in nodeid
        or "interactive_tests/test_interactive_tutorial_notebooks" in nodeid
    )


def _is_misc_nodeid(nodeid: str) -> bool:
    return "test_omex_analysis_pipeline" in nodeid


def _mpi_rank_size():
    """Safely return (rank, size) even if MPI misbehaves."""
    try:
        comm = MPI.COMM_WORLD
        return comm.Get_rank(), comm.Get_size()
    except Exception:
        return 0, 1


def _sanitize_nodeid(nodeid: str) -> str:
    """Convert a pytest nodeid into a stable filesystem-safe name."""
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(nodeid)).strip("._")
    return sanitized or "unnamed_test"


def _is_one_rank_task(request) -> bool:
    return "one_rank_task" in getattr(request.node, "keywords", {})


def _prepare_persistent_test_dir(request):
    """
    Prepare a persistent per-test output directory.

    One-rank-distributed tests must not use global MPI barriers here because
    different ranks may be executing different tests at the same time. In that
    case the executing rank prepares its own directory locally. True all-rank
    MPI tests still use rank 0 plus a barrier so all ranks see the same path.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    test_dir = os.path.join(_TEST_OUTPUT_ROOT, _sanitize_nodeid(request.node.nodeid))
    use_local_setup = _is_one_rank_task(request)
    setup_rank = rank if use_local_setup else 0

    if rank == setup_rank:
        os.makedirs(_TEST_OUTPUT_ROOT, exist_ok=True)
        shutil.rmtree(test_dir, ignore_errors=True)
        os.makedirs(test_dir, exist_ok=True)

    if not use_local_setup:
        comm.Barrier()
    return test_dir


def _silence_non_root_output():
    """
    Avoid duplicate pytest banners/progress on non-root ranks.
    Terminalreporter is unregistered in pytest_configure; keep stdout/stderr
    intact so worker ranks can emit per-test diagnostics when needed.
    """
    rank, size = _mpi_rank_size()
    if size > 1 and rank != 0:
        return


_silence_non_root_output()


def _ansi(code):
    return f"\033[{code}m"


_BLUE = _ansi("34")
_GREEN = _ansi("32")
_RED = _ansi("31")
_RESET = _ansi("0")


def _load_base_inputs(user_inputs_dir):
    """Load base user inputs and strip overrides so defaults are used."""
    user_inputs_path = os.path.join(user_inputs_dir, 'user_inputs.yaml')

    if not os.path.exists(user_inputs_path):
        pytest.skip(f"User inputs file not found: {user_inputs_path}")

    with open(user_inputs_path, 'r') as file:
        inp_data_dict = yaml.load(file, Loader=yaml.FullLoader)

    # Remove user_input entries so they aren't passed to the generation script,
    # this ensures the default dirs are used
    for key in ['user_inputs_path_override', 'resources_dir', 'generated_models_dir', 'param_id_output_dir', 'param_id_obs_path']:
        if key in inp_data_dict:
            del inp_data_dict[key]
    inp_data_dict['resources_dir'] = TEST_RESOURCES_DIR

    return inp_data_dict


def _get_assigned_one_rank_rank(request):
    for key, val in getattr(request.node, "user_properties", []):
        if key == "one_rank_rank":
            return val
    return 0


def pytest_addoption(parser):
    parser.addoption(
        '--run-manual', action='store_true', default=False,
        help='also run the tests marked "manual" -- ones too slow for CI or for a normal local '
             'run, kept because they check something a faster test only approximates (e.g. the '
             'full-model UQ posterior recovery, ~80 min, whose emulated equivalents run in ~5).')
    parser.addoption(
        '--ci-shard', default=None, metavar='SUITE:GROUP[,GROUP...]',
        help='keep only the tests of these groups of tests/ci_shards.json; SUITE:rest is every '
             'collected test no group of SUITE names. Used by CI to split long jobs.')


def pytest_configure(config):
    """
    Register the runtime markers and silence the terminal on non-root MPI ranks.
    """
    global _PYTEST_CONFIG
    _PYTEST_CONFIG = config

    # Silence all terminal output on non-root MPI ranks to avoid repeated pytest
    # banners/progress. Failures still bubble up via process exit codes.
    rank, size = _mpi_rank_size()
    if size > 1 and rank != 0:
        tr = config.pluginmanager.get_plugin("terminalreporter")
        if tr:
            config.pluginmanager.unregister(tr)
        # Prevent later re-registration and suppress header/footer hooks
        config.pluginmanager.set_blocked("terminalreporter")

    # Keep runtime marker registration aligned with pyproject strict markers.
    config.addinivalue_line("markers", "need_libopencor: skipped unless libopencor is installed")
    config.addinivalue_line("markers", "solver: solver-focused tests")
    # Ensure pytest-xdist group marker is registered (also in pyproject for strict markers)
    config.addinivalue_line("markers", "xdist_group(name): serialize a group of tests under pytest-xdist")
    config.addinivalue_line("markers", "one_rank_rank(idx): rank assigned to run an autogeneration test")
    config.addinivalue_line("markers", "misc_task: marks a one-rank miscellaneous integration test")

    # CUFLYNX_REQUIRED_BACKENDS: a required backend's skip fails (tests/_required_backends.py).
    import _required_backends
    if not config.pluginmanager.is_registered(_required_backends):
        config.pluginmanager.register(_required_backends, 'cuflynx_required_backends')


def pytest_report_header(config):
    """The backends and versions this run used (tests/_backend_info.py)."""
    from _backend_info import header_lines
    return header_lines()


@pytest.fixture(scope='session', autouse=True)
def _record_backend_versions(record_testsuite_property):
    """The same versions as the header, as junit testsuite properties."""
    from _backend_info import backend_info
    for name, value in backend_info().items():
        record_testsuite_property(name, value or 'not installed')


def pytest_sessionstart(session):
    """Record session start time for aggregated summaries."""
    global _SESSION_START
    _SESSION_START = time.time()
    # Reset results file on rank 0
    rank = MPI.COMM_WORLD.Get_rank()
    if rank == 0 and os.path.exists(_AUTOGEN_RESULTS_FILE):
        try:
            os.remove(_AUTOGEN_RESULTS_FILE)
        except OSError:
            pass
    if rank == 0 and os.path.exists(_MISC_RESULTS_FILE):
        try:
            os.remove(_MISC_RESULTS_FILE)
        except OSError:
            pass
    if rank == 0 and os.path.exists(_SOLVER_RESULTS_FILE):
        try:
            os.remove(_SOLVER_RESULTS_FILE)
        except OSError:
            pass
    if rank == 0 and os.path.exists(_PARAM_ID_RESULTS_FILE):
        try:
            os.remove(_PARAM_ID_RESULTS_FILE)
        except OSError:
            pass


def _has_serial_marker(item):
    """Return True if item should be serialized across ranks/workers."""
    nodeid = item.nodeid
    return any(trigger in nodeid for trigger in _PARAM_ID_TRIGGERS)


def _is_param_id_related_nodeid(nodeid: str) -> bool:
    return any(trigger in nodeid for trigger in _PARAM_ID_TRIGGERS)


def pytest_runtest_setup(item):
    """
    Serialize param_id/comparison/SA tests so only one runs at a time across workers/ranks.
    Uses a filesystem lock to coordinate even when xdist or MPI are involved.
    """
    if not _has_serial_marker(item) or fcntl is None:
        return
    # Under MPI we need all ranks to enter the test concurrently; skip the lock when size>1
    comm = MPI.COMM_WORLD
    if comm.Get_size() > 1:
        return
    fh = open(_LOCK_FILE, "a+")
    fcntl.flock(fh, fcntl.LOCK_EX)
    item._param_id_lock_fh = fh
    if comm.Get_rank() == 0:
        print(f"[LOCK] Acquired for {item.nodeid}")


def pytest_runtest_teardown(item, nextitem):
    """Release the serialization lock."""
    fh = getattr(item, "_param_id_lock_fh", None)
    # If MPI size > 1 we skipped the lock entirely
    if fh:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
        comm = MPI.COMM_WORLD
        if comm.Get_rank() == 0:
            print(f"[LOCK] Released for {item.nodeid}")
        item._param_id_lock_fh = None

def pytest_runtest_logreport(report):
    """
    Ensure captured stdout from test_compare_optimisers is shown even when tests pass.
    Some runners/plugins keep capture enabled; this surfaces the comparison output.
    """
    if report.when != "call":
        # A test that is skipped or errors during setup -- by a fixture (e.g. aadc_licensed),
        # a skipif marker, or a broken fixture -- never reaches the "call" phase, so it would
        # never be written to the results file. It is still counted in the expected totals set
        # by pytest_collection_modifyitems, so pytest_terminal_summary would then block on
        # _wait_for_expected_result_count for its full 1800 s timeout waiting for a line that
        # can never arrive. Record it here instead.
        if not (report.when == "setup" and (report.skipped or report.failed)):
            return

        # The same applies to the autogen completion counter. track_autogen_completion is a
        # yield fixture, so a test skipped during setup never runs its teardown and never
        # appends its "done" line -- but it is still counted in ONE_RANK_TOTAL. That leaves
        # wait_for_autogen_if_needed short by one line, and its loop is unbounded, so the run
        # hangs forever. Write the line here for tests whose teardown won't.
        if "autogen_task" in getattr(report, "keywords", {}):
            try:
                with open(_AUTOGEN_STATUS_FILE, "a") as f:
                    f.write("done\n")
            except OSError:
                pass

    # Collect autogen outcomes for cross-rank aggregation
    if "one_rank_task" in getattr(report, "keywords", {}):
        assigned_rank = 0
        for name, value in getattr(report, "user_properties", []):
            if name == "one_rank_rank":
                assigned_rank = value
                break
        # capture minimal failure info
        msg = None
        if report.failed:
            # prefer longrepr text if available
            try:
                msg = str(report.longrepr)
            except Exception:
                msg = None
        # Persist to shared file for rank0 summary without MPI gather.
        # Do not emit immediate PASSED/FAILED lines here: we want only the
        # "[AUTOGEN] Starting ..." line before the captured test output.
        try:
            if "solver_task" in getattr(report, "keywords", {}):
                with open(_SOLVER_RESULTS_FILE, "a") as f:
                    if msg:
                        f.write(f"{report.nodeid}|{report.outcome}|{assigned_rank}|call|{msg}\n")
                    else:
                        f.write(f"{report.nodeid}|{report.outcome}|{assigned_rank}\n")
            elif "misc_task" in getattr(report, "keywords", {}):
                with open(_MISC_RESULTS_FILE, "a") as f:
                    if msg:
                        f.write(f"{report.nodeid}|{report.outcome}|{assigned_rank}|call|{msg}\n")
                    else:
                        f.write(f"{report.nodeid}|{report.outcome}|{assigned_rank}\n")
            elif "autogen_task" in getattr(report, "keywords", {}):
                with open(_AUTOGEN_RESULTS_FILE, "a") as f:
                    if msg:
                        f.write(f"{report.nodeid}|{report.outcome}|{assigned_rank}|call|{msg}\n")
                    else:
                        f.write(f"{report.nodeid}|{report.outcome}|{assigned_rank}\n")
        except Exception:
            pass

    # Collect param_id/comparison/sensitivity outcomes for summary aggregation.
    # These tests run under MPI; to avoid duplicate spam, only rank 0 records.
    try:
        nodeid = getattr(report, "nodeid", "")
        if nodeid and _is_param_id_related_nodeid(nodeid) and "one_rank_task" not in getattr(report, "keywords", {}):
            rank, size = _mpi_rank_size()
            if rank == 0:
                status = report.outcome
                # capture a small failure hint if available
                msg = None
                if getattr(report, "failed", False):
                    try:
                        msg = str(getattr(report, "longrepr", "")).strip()
                    except Exception:
                        msg = None
                try:
                    with open(_PARAM_ID_RESULTS_FILE, "a") as f:
                        if msg:
                            f.write(f"{nodeid}|{status}|{rank}|call|{msg}\n")
                        else:
                            f.write(f"{nodeid}|{status}|{rank}\n")
                except OSError:
                    pass
    except Exception:
        # Never fail the run due to reporting
        pass

    if report.passed and "test_compare_optimisers" in report.nodeid:
        # report in xdist may not carry config; use stored config instead
        global _PYTEST_CONFIG
        if _PYTEST_CONFIG is None:
            return
        tr = _PYTEST_CONFIG.pluginmanager.get_plugin("terminalreporter")
        if not tr:
            return

        # Debug marker to confirm hook execution
        tr.write_line("\n=== Comparison hook executed ===", yellow=True)

        # Prefer captured stdout if available
        cap = getattr(report, "capstdout", "")
        if cap:
            tr.write_line("\n=== Comparison output (captured) ===", yellow=True)
            tr.write(cap)

        # Always attempt to read the persisted comparison output file if present
        try:
            # temp_output_dir is unique per test instance; collect from report.user_properties if set
            out_file = None
            for name, value in getattr(report, "user_properties", []):
                if name == "comparison_output_file":
                    out_file = value
                    break
            if out_file and os.path.exists(out_file):
                with open(out_file, "r") as f:
                    contents = f.read()
                if contents:
                    tr.write_line("\n=== Comparison output (file) ===", yellow=True)
                    tr.write(contents)
        except Exception:
            # Do not fail the test if reading the file fails
            pass


def pytest_exception_interact(node, call, report):
    """
    When a test fails under MPI, abort all ranks to avoid deadlocks on barriers.
    """
    try:
        comm = MPI.COMM_WORLD
        if comm.Get_size() > 1:
            nodeid = getattr(report, "nodeid", "")
            if not _is_param_id_related_nodeid(nodeid):
                return
            # Emit the failure details from the rank that hit the error
            try:
                print(f"[MPI][Rank {comm.Get_rank()}] Test failure:"
                      "Exiting tests. When running with MPI the tests exit on "
                      "failure rather than continuing.")
                print(str(getattr(report, "longrepr", report)))
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                print("Dumping prior test results, since we can't have proper"
                      "test summary after failing in multi rank param_id or sensitivity analysis testing")
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                print('--------------------------------')
                if os.path.exists(_AUTOGEN_RESULTS_FILE):
                    try:
                        print("[MPI] Prior autogeneration results:")
                        with open(_AUTOGEN_RESULTS_FILE, "r") as f:
                            print(f.read())
                    except Exception:
                        pass
                if os.path.exists(_SOLVER_RESULTS_FILE):
                    try:
                        print("[MPI] Prior solver results:")
                        with open(_SOLVER_RESULTS_FILE, "r") as f:
                            print(f.read())
                    except Exception:
                        pass
                if os.path.exists(_PARAM_ID_RESULTS_FILE):
                    try:
                        print("[MPI] Prior param_id results:")
                        with open(_PARAM_ID_RESULTS_FILE, "r") as f:
                            print(f.read())
                    except Exception:
                        pass
            except Exception:
                pass
            comm.Abort(1)
    except Exception:
        # If MPI is not available or already finalized, do nothing.
        return


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """
    Attach per-phase reports to the item so fixtures can access the final outcome.
    Used by autogen_output_buffer to print a colored PASSED/FAILED status after
    emitting captured output (while keeping the log clean at test start).
    """
    outcome = yield
    rep = outcome.get_result()
    setattr(item, "rep_" + rep.when, rep)

@pytest.fixture(scope="session")
def project_root():
    """Fixture that returns the project root directory."""
    return os.path.join(os.path.dirname(__file__), '..')


@pytest.fixture(scope="session")
def configured_python_path():
    """
    The interpreter user_run_files/python_path.sh names, or None when it does not exist here.
    """
    root_dir = os.path.join(os.path.dirname(__file__), '..')
    python_path_file = os.path.join(root_dir, 'user_run_files', 'python_path.sh')
    
    if os.path.exists(python_path_file):
        try:
            # Read the shell script and extract the path
            with open(python_path_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    # Skip comments and empty lines
                    if line and not line.startswith('#') and 'python_path=' in line:
                        # Extract the path value
                        path = line.split('python_path=', 1)[1].strip()
                        # Remove quotes if present
                        path = path.strip('"\'')
                        if os.path.exists(path):
                            return path
        except Exception as e:
            pytest.skip(f"Could not read python_path.sh: {e}")
    
    return None


@pytest.fixture(scope="session")
def user_inputs_dir(project_root):
    """Fixture that returns the user inputs directory."""
    return os.path.join(project_root, 'user_run_files')


@pytest.fixture(scope="session")
def resources_dir():
    """The test models' resources (tests/test_inputs/resources)."""
    return TEST_RESOURCES_DIR


@pytest.fixture(scope="session")
def aadc_licensed():
    """Skip a test unless AADC is installed *and* licensed.

    AADC's forward solves run with a bare ``pip install aadc``, but anything that
    records a tape — the gradients, and the on-tape damping in ``method='semi_implicit'``
    — needs a Matlogica licence and otherwise raises ``RuntimeError: AADC License check
    failed``. Those tests skip rather than fail so an unlicensed environment (including
    CI) stays green.
    """
    pytest.importorskip("aadc")
    if not AADC_LICENSE_AVAILABLE:
        pytest.skip(
            "AADC is installed but not licensed: recording a tape raises 'AADC License "
            "check failed'. A Matlogica licence is needed to exercise the AADC gradient "
            "and tape-recording solve paths."
        )


@pytest.fixture
def skip_generated_model_checks(monkeypatch):
    """Generate CellML without the checks that run after the files are written.

    ``CVSCellMLGenerator.generate_files`` writes the model, then flattens and analyses it
    with libCellML (writing ``<prefix>_flat.cellml``) and compiles and runs it with Myokit.
    None of that changes the written files, and it is about three quarters of a
    generation: generic_junction_test_closed_loop takes 22 s locally and 88 s on CI, of
    which the analysis is 10 s and the Myokit build and run 6 s. For a test that
    compares the files two generations write, use this; generation then succeeds
    whenever the files are written.
    """
    import libcuflynx.generators.CVSCellMLGenerator as generator
    monkeypatch.setattr(generator, 'LIBCELLML_available', False)
    monkeypatch.setattr(generator.CVS0DCellMLGenerator, '_validate_with_myokit',
                        lambda self, cellml_path: (True, None))


@pytest.fixture(scope="function")
def base_user_inputs(user_inputs_dir):
    """
    Fixture that loads and returns base user inputs configuration.
    Removes path overrides to use default directories.
    """
    return _load_base_inputs(user_inputs_dir)


@pytest.fixture(scope="function")
def temp_output_dir(request):
    """
    Fixture that provides a persistent per-test output directory under tests/.
    """
    return _prepare_persistent_test_dir(request)


@pytest.fixture(scope="function")
def temp_generated_models_dir(request, temp_output_dir):
    """
    Fixture that provides a persistent generated-models directory under tests/.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    generated_dir = os.path.join(temp_output_dir, "generated_models")
    use_local_setup = _is_one_rank_task(request)
    setup_rank = rank if use_local_setup else 0
    if rank == setup_rank:
        os.makedirs(generated_dir, exist_ok=True)
    if not use_local_setup:
        comm.Barrier()
    return generated_dir


# Default parameters CSV per model prefix, used by generated_cellml_model_factory
# when the caller doesn't pass input_param_file explicitly.
_MODEL_INPUT_FILES = {
    "3compartment": "3compartment_parameters.json",
    "SN_simple": "SN_simple_parameters.json",
    "test_init_states": "test_init_states_parameters.json",
}


@pytest.fixture(scope="function")
def generated_cellml_model_factory(base_user_inputs, resources_dir, temp_generated_models_dir):
    """Generate (or copy a committed) CellML model into an isolated per-test directory.

    Shared by test_solvers.py and test_protocol_state_continuity.py. Copies from
    tests/generated_models/<prefix> when a committed model exists, otherwise runs
    autogeneration.
    """

    def _generate(file_prefix, input_param_file=None, solver="CVODE_myokit"):
        source_dir = os.path.join(_TEST_ROOT, "generated_models", file_prefix)
        target_dir = os.path.join(temp_generated_models_dir, file_prefix)
        source_cellml = os.path.join(source_dir, f"{file_prefix}.cellml")
        target_cellml = os.path.join(target_dir, f"{file_prefix}.cellml")

        if os.path.exists(source_cellml):
            shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
            return target_cellml

        input_param_file = input_param_file or _MODEL_INPUT_FILES[file_prefix]
        config = base_user_inputs.copy()
        config.update({
            "DEBUG": True,
            "file_prefix": file_prefix,
            "input_param_file": input_param_file,
            "model_type": "cellml",
            "solver": solver,
            "pre_time": 0.0,
            "sim_time": 0.1,
            "dt": 0.01,
            "plot_predictions": False,
            "do_uq": False,
            "resources_dir": resources_dir,
            "generated_models_dir": temp_generated_models_dir,
            "solver_info": {"MaximumStep": 0.001},
        })
        ok = generate_with_new_architecture(False, config)
        assert ok, f"Autogeneration failed for {file_prefix}"
        assert os.path.exists(target_cellml), f"Generated model not found: {target_cellml}"
        return target_cellml

    return _generate


@pytest.fixture(scope="function", autouse=True)
def set_random_seed():
    """
    Fixture that sets random seeds for deterministic tests.
    Applied automatically to all tests.
    """
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    yield
    # Reset seeds after test (though not strictly necessary)


@pytest.fixture(scope="function")
def test_model_configs():
    """
    Fixture that returns test model configurations for parametrized tests.
    Returns a list of tuples: (file_prefix, input_param_file, model_type, solver)
    """
    return [
        # CellML models
        ('ports_test', 'ports_test_parameters.json', 'cellml', 'CVODE_myokit'),
        ('3compartment', '3compartment_parameters.json', 'cellml', 'CVODE_myokit'),
        ('simple_physiological', 'simple_physiological_parameters.json', 'cellml', 'CVODE_myokit'),
        ('parasympathetic_model', 'parasympathetic_model_parameters.json', 'cellml', 'CVODE_myokit'),
        ('test_fft', 'test_fft_parameters.json', 'cellml', 'CVODE_myokit'),
        ('neonatal', 'neonatal_parameters.json', 'cellml', 'CVODE_myokit'),
        ('generic_junction_test_closed_loop', 'generic_junction_test_closed_loop_parameters.json', 'cellml', 'CVODE_myokit'),
        ('generic_junction_test2_closed_loop', 'generic_junction_test_closed_loop_parameters.json', 'cellml', 'CVODE_myokit'),
        ('generic_junction_test_open_loop', 'generic_junction_test_open_loop_parameters.json', 'cellml', 'CVODE_myokit'),
        ('generic_junction_test2_open_loop', 'generic_junction_test_open_loop_parameters.json', 'cellml', 'CVODE_myokit'),
        ('SN_simple', 'SN_simple_parameters.json', 'cellml', 'CVODE_myokit'),
        ('physiological', 'physiological_parameters.json', 'cellml', 'CVODE_myokit'),
        ('control_phys', 'control_phys_parameters.json', 'cellml', 'CVODE_myokit'),
        # CPP models
        ('aortic_bif_1d', 'aortic_bif_1d_parameters.json', 'cpp', 'RK4'),
    ]


def skip_without_libopencor(items):
    """Skip the ``need_libopencor`` tests when ``libopencor`` is not importable.

    libOpenCOR's wheels need Python 3.12 or later, so on older interpreters the
    CVODE_libopencor tests skip rather than fail.
    """
    import importlib.util
    if importlib.util.find_spec('libopencor') is not None:
        return
    skip = pytest.mark.skip(reason='needs libopencor: pip install "libcuflynx[libopencor]" '
                                   '(Python 3.12 or later)')
    for item in items:
        if 'need_libopencor' in item.keywords:
            item.add_marker(skip)


def drop_manual_tests(config, items):
    """Deselect the ``manual`` tests unless ``--run-manual`` was passed.

    Deselected rather than skipped so they leave the rank-assignment bookkeeping untouched --
    and because a permanently-skipped test in every run's summary is noise that stops being read.

    A module-level function rather than inline in the hook so it can be tested directly. Testing
    it by launching a nested pytest is not an option: ``pytest_configure`` deletes the shared
    ``.pytest_*_results`` files at session start, so an inner session wipes the outer run's
    accumulated results and the outer run then blocks in ``_wait_for_expected_result_count``
    for its full 1800 s timeout.
    """
    if config.getoption('--run-manual'):
        return
    manual = [item for item in items if 'manual' in item.keywords]
    if manual:
        items[:] = [item for item in items if item not in manual]
        config.hook.pytest_deselected(items=manual)


CI_SHARDS_FILE = os.path.join(os.path.dirname(__file__), 'ci_shards.json')


def load_ci_shards(path=CI_SHARDS_FILE):
    """The suites of ``tests/ci_shards.json``: {suite: {group: [entry, ...]}}."""
    import json
    with open(path) as f:
        return {suite: groups for suite, groups in json.load(f).items()
                if not suite.startswith('_')}


def ci_shard_entry_matches(entry, nodeid):
    """``tests/x.py`` matches every test in the file; ``tests/x.py::name`` matches the test
    function ``name`` and each of its parametrizations, and nothing that only starts with it."""
    if '::' not in entry:
        return nodeid.split('::', 1)[0] == entry
    return nodeid == entry or nodeid.startswith(entry + '[')


def select_ci_shard(config, items, shards=None):
    """Deselect every test outside ``--ci-shard SUITE:GROUP[,GROUP...]``.

    Runs before anything counts the collected one-rank tests, so the expected-result totals
    the session waits for at the end are those of the shard. Deselected rather than skipped,
    like ``drop_manual_tests``, and a module-level function for the same reason: it can be
    tested directly, without a nested pytest session.
    """
    spec = config.getoption('--ci-shard')
    if not spec:
        return
    suite, _, wanted = spec.partition(':')
    if shards is None:
        shards = load_ci_shards()
    if suite not in shards or not wanted:
        raise pytest.UsageError(
            f"--ci-shard {spec!r}: expected SUITE:GROUP[,GROUP...] with SUITE one of "
            f"{sorted(shards)}")
    groups = shards[suite]
    wanted = wanted.split(',')
    unknown = [g for g in wanted if g != 'rest' and g not in groups]
    if unknown:
        raise pytest.UsageError(
            f"--ci-shard {spec!r}: no group {unknown} in suite {suite!r}; "
            f"groups are {sorted(groups)} and 'rest'")

    def group_of(nodeid):
        for name, entries in groups.items():
            if any(ci_shard_entry_matches(e, nodeid) for e in entries):
                return name
        return 'rest'

    kept, deselected = [], []
    for item in items:
        (kept if group_of(item.nodeid) in wanted else deselected).append(item)
    if deselected:
        items[:] = kept
        config.hook.pytest_deselected(items=deselected)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """
    Ensure autogeneration tests run before param_id tests, which in turn run before others.
    This is useful when running the full suite so that generated assets exist before
    parameter ID tests execute.

    Runs after pytest's own -m/-k deselection, so the one-rank totals count only the tests
    that were kept. On more than one rank this hook drops the other ranks' one-rank tests
    from ``items``; a deselection after that never subtracted them, and rank 0 waited
    30 minutes per result file at the end of the run.
    """
    import os

    drop_manual_tests(config, items)
    select_ci_shard(config, items)
    skip_without_libopencor(items)

    autogen_items = [item for item in items if _is_autogen_like_nodeid(item.nodeid)]
    misc_items = [item for item in items if _is_misc_nodeid(item.nodeid)]
    solver_items = [item for item in items if "test_solvers" in item.nodeid]
    one_rank_items = autogen_items + solver_items + misc_items
    
    _set_expected_summary_totals(len(autogen_items), len(misc_items), len(solver_items))
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    assigned_counts = {}

    # Guard: if using more MPI ranks than autogen tests, nothing useful can be
    # scheduled on many ranks and output ordering/progress becomes confusing.
    # Exit early with a clear message rather than silently wasting ranks.
    if one_rank_items and size > len(one_rank_items):
        msg = (
            f"Requested {size} MPI rank(s) (-n {size}) but only {len(autogen_items)} "
            f"autogeneration test(s) were collected. Please rerun with -n <= {len(autogen_items)}."
        )
        # Exit on all ranks so mpiexec terminates cleanly.
        pytest.exit(msg, returncode=2)

    def sort_key(item):
        nodeid = item.nodeid
        # Highest priority: autogeneration tests
        if _is_autogen_like_nodeid(nodeid):
            return (0, nodeid)
        if _is_misc_nodeid(nodeid):
            return (0, nodeid)
        if "test_solvers" in nodeid:
            return (1, nodeid)
        # Next: param_id tests
        if "test_param_id" in nodeid:
            return (2, nodeid)
        # Next: optimiser comparison tests
        if "compare_optimisers" in nodeid:
            return (3, nodeid)
        # Ensure sensitivity analysis runs last
        if "test_sensitivity_analysis" in nodeid:
            return (4, nodeid)
        # Then everything else
        return (5, nodeid)

    items.sort(key=sort_key)

    # Mark param_id and comparison tests to run serially as one group under xdist
    for item in items:
        nodeid = item.nodeid
        # By file, not by substring of the node id: test_param_id_external_recovers_params
        # (in test_external_simulation_helper.py) needs no generated models.
        test_file = os.path.basename(nodeid.split("::")[0])
        if test_file == "test_param_id.py" or "compare_optimisers" in nodeid:
            item.add_marker(pytest.mark.xdist_group("param_id_serial"))
            item.add_marker(pytest.mark.need_autogen)
        if test_file == "test_sensitivity_analysis.py":
            item.add_marker(pytest.mark.xdist_group("param_id_serial"))
            item.add_marker(pytest.mark.need_autogen)
        if 'test_solvers' in nodeid:
            item.add_marker(pytest.mark.solver_task)
            item.add_marker(pytest.mark.one_rank_task)


    # Mark autogeneration tests so they record completion
    deselected = []
    for idx, item in enumerate(one_rank_items):
        assigned_rank = idx % max(size, 1)
        assigned_counts[assigned_rank] = assigned_counts.get(assigned_rank, 0) + 1
        if "test_solvers" in item.nodeid:
            item.add_marker(pytest.mark.solver_task)
            item.add_marker(pytest.mark.autogen_task)
        elif _is_misc_nodeid(item.nodeid):
            item.add_marker(pytest.mark.misc_task)
        else:
            item.add_marker(pytest.mark.autogen_task)
        item.add_marker(pytest.mark.one_rank_task)
        item.add_marker(pytest.mark.one_rank_rank(assigned_rank))
        # Store for runtime lookup
        item.user_properties.append(("one_rank_rank", assigned_rank))
        if size > 1 and assigned_rank != rank:
            deselected.append(item)

    if deselected:
        # Drop rank-mismatched autogen tests from this rank to avoid SKIPPED noise
        items[:] = [i for i in items if i not in deselected]

    if rank == 0 and autogen_items:
        summary = ", ".join(
            f"rank {r}: {assigned_counts.get(r, 0)}"
            for r in range(size)
        )
        print(f"[AUTOGEN] Distribution -> {summary}")


def pytest_deselected(items):
    """
    Keep summary wait totals aligned with pytest deselection (for example -k/-m
    filtering). Without this, rank 0 can wait for result-file entries from tests
    that never actually ran.
    """
    if not items:
        return

    autogen_deselected = sum(1 for item in items if _is_autogen_like_nodeid(item.nodeid))
    misc_deselected = sum(1 for item in items if _is_misc_nodeid(item.nodeid))
    solver_deselected = sum(1 for item in items if "test_solvers" in item.nodeid)

    autogen_total = max(0, int(os.environ.get("AUTOGEN_SUMMARY_TOTAL", "0")) - autogen_deselected)
    misc_total = max(0, int(os.environ.get("MISC_SUMMARY_TOTAL", "0")) - misc_deselected)
    solver_total = max(0, int(os.environ.get("SOLVER_SUMMARY_TOTAL", "0")) - solver_deselected)
    _set_expected_summary_totals(autogen_total, misc_total, solver_total)


@pytest.fixture(scope="session")
def autogen_status_file(project_root):
    """Path to the shared autogeneration completion tracker file."""
    return os.path.join(project_root, ".pytest_autogen_status")


@pytest.fixture(scope="function", autouse=True)
def track_autogen_completion(request, autogen_status_file):
    """
    For autogeneration tests, append a line to the status file on completion.
    Param/compare tests can wait on this file to ensure all autogen tests finished.
    """
    yield
    if "autogen_task" in request.node.keywords:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        assigned_rank = _get_assigned_one_rank_rank(request)
        if rank != assigned_rank:
            return
        # Append a line to indicate completion
        with open(autogen_status_file, "a") as f:
            f.write("done\n")


@pytest.fixture(scope="function", autouse=True)
def wait_for_autogen_if_needed(request, autogen_status_file):
    """
    Block param/compare tests until all autogeneration tests have completed.
    """
    if "need_autogen" not in request.node.keywords:
        return
    import time
    import os

    try:
        total = int(os.environ.get("ONE_RANK_TOTAL", "0"))
    except ValueError:
        total = 0

    if total == 0:
        # No autogen tests collected; nothing to wait for
        return

    # Bounded: this loop used to be `while True`, so a single missing completion line hung the
    # whole run forever (on CI that means the 6 hour job timeout, with no diagnostic). Time out
    # loudly instead -- the tests that follow will fail on their own if the models really are
    # missing, which is far easier to debug than a silent hang.
    deadline = time.time() + 600.0
    count = 0
    waited = 0.0
    while time.time() < deadline:
        if os.path.exists(autogen_status_file):
            try:
                with open(autogen_status_file, "r") as f:
                    count = sum(1 for _ in f)
                if count >= total:
                    return
            except OSError:
                pass
        time.sleep(0.1)
        waited += 0.1
        # Optional: log every ~10 seconds to show waiting
        rank, size = _mpi_rank_size()
        if size > 1 and rank != 0:
            continue
        if abs(waited - round(waited, 1)) < 1e-6 and int(waited) % 10 == 0 and waited > 0:
            print(f"Waiting for autogeneration to finish... ({waited:.1f}s)")

    print(
        f"ERROR: timed out after {waited:.0f}s waiting for autogeneration to finish "
        f"({count} of {total} completion lines in {autogen_status_file}). "
        f"A one-rank test was counted but never recorded its completion."
    )
    # Fail rather than continue. The tests that follow consume temp_generated_models_dir,
    # which is *persistent* (not tmp_path), so on a warm checkout they would happily run
    # against models generated by an earlier commit and report passed -- turning a missed
    # autogeneration into a green run. Absent models would have failed loudly; stale ones
    # do not, so the timeout itself has to be the failure.
    raise RuntimeError(
        f"Timed out after {waited:.0f}s waiting for autogeneration "
        f"({count} of {total} completion lines in {autogen_status_file}). Refusing to "
        f"continue: downstream tests would silently run against stale generated models.")


@pytest.fixture(scope="function", autouse=True)
def one_rank_rank_gate(request):
    """
    Ensure each autogen test runs only on its assigned rank.
    """
    if "one_rank_task" not in request.node.keywords:
        return
    if 'solver_task' in request.node.keywords:
        task_message_caps = "SOLVER"
        task_message_low = "solver"
    elif 'misc_task' in request.node.keywords:
        task_message_caps = "MISC"
        task_message_low = "misc"
    else:
        task_message_caps = "AUTOGEN"
        task_message_low = "autogen"
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assigned_rank = _get_assigned_one_rank_rank(request)

    # Announce start so concurrency across ranks is visible immediately.
    # Write to the original stdout to avoid pytest capture/xdist buffering, so the
    # "Starting" line appears before any later PASSED/FAILED reporting hooks.
    try:
        sys.__stdout__.write(f"\n{_BLUE}[{task_message_caps}] Starting {request.node.nodeid} on rank {rank}{_RESET}\n")
        sys.__stdout__.flush()
    except Exception:
        # Fall back to regular print if sys.__stdout__ isn't usable
        print(f"\n{_BLUE}[{task_message_caps}] Starting {request.node.nodeid} on rank {rank}{_RESET}", flush=True)

    if rank != assigned_rank:
        pytest.fail(f"{task_message_low} test assigned to rank {assigned_rank} reached rank {rank}")
    # Assigned rank proceeds without extra barriers to allow parallel autogen and solver tests


@pytest.fixture(scope="function", autouse=True)
def one_rank_output_buffer(request):
    """
    Buffer stdout/stderr for autogen tests and emit once after completion,
    emitted on the executing rank. Avoid cross-rank gathers because autogen
    tests only run on their assigned rank.
    """
    if "one_rank_task" not in request.node.keywords:
        # Still yield to satisfy pytest's expectation for generator fixtures.
        yield
        return
    if 'solver_task' in request.node.keywords:
        task_message_caps = "SOLVER"
        task_message_low = "solver"
    elif 'misc_task' in request.node.keywords:
        task_message_caps = "MISC"
        task_message_low = "misc"
    else:
        task_message_caps = "AUTOGEN"
        task_message_low = "autogen"
    comm = MPI.COMM_WORLD
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        yield
    captured = buf.getvalue()
    # Emit captured output first (no extra headers before it), then a short
    # completion line. This keeps the log clean: only the "[AUTOGEN] Starting ..."
    # line precedes the simulation/generation output.
    if captured:
        try:
            sys.__stdout__.write("\n" + captured.rstrip() + "\n")
            sys.__stdout__.flush()
        except Exception:
            print("\n" + captured.rstrip() + "\n", flush=True)
    # Print completion status (colored) after the captured output.
    rep = getattr(request.node, "rep_call", None)
    outcome = getattr(rep, "outcome", None) if rep is not None else None
    status = (outcome or "unknown").upper()
    color = _GREEN if outcome == "passed" else (_RED if outcome == "failed" else _RESET)
    try:
        sys.__stdout__.write(f"{color}[{task_message_caps}] Completed {request.node.nodeid} {status} on rank {comm.Get_rank()}{_RESET}\n")
        sys.__stdout__.flush()
    except Exception:
        print(f"[{task_message_caps}] Completed {request.node.nodeid} {status} on rank {comm.Get_rank()}", flush=True)


def pytest_report_teststatus(report, config):
    """
    Suppress the verbose word for autogen passes on rank 0 so pytest only shows
    the progress percent (no extra 'PASSED' from the root rank).
    """
    if report.when == "call" and "misc_task" in getattr(report, "keywords", {}):
        try:
            rank = MPI.COMM_WORLD.Get_rank()
        except Exception:
            rank = 0
        if rank == 0:
            nodeid = getattr(report, "nodeid", "")
            if report.outcome == "passed":
                return report.outcome, "P", f"PASSED[MISC] {nodeid} PASSED on rank {rank}"
            if report.outcome == "skipped":
                return report.outcome, "S", f"SKIPPED[MISC] {nodeid} SKIPPED on rank {rank}"
            return report.outcome, "F", f"FAILED[MISC] {nodeid} FAILED on rank {rank}"
    if report.when == "call" and "autogen_task" in getattr(report, "keywords", {}):
        try:
            rank = MPI.COMM_WORLD.Get_rank()
        except Exception:
            rank = 0
        if rank == 0 and report.outcome == "passed":
            return report.outcome, "", ""
    if report.when == "call" and _is_param_id_related_nodeid(getattr(report, "nodeid", "")):
        try:
            rank = MPI.COMM_WORLD.Get_rank()
        except Exception:
            rank = 0
        if rank == 0:
            nodeid = getattr(report, "nodeid", "")
            if report.outcome == "passed":
                return report.outcome, "P", f"PASSED[PARAM_ID] {nodeid} PASSED on rank {rank}"
            if report.outcome == "failed":
                # Keep status line single-line; full traceback is already in pytest output.
                full_msg = ""
                try:
                    full_msg = str(getattr(report, "longrepr", "")).strip()
                except Exception:
                    full_msg = ""
                first_line = full_msg.splitlines()[0] if full_msg else ""
                details = f" :: {first_line}" if first_line else ""
                return report.outcome, "F", f"FAILED[PARAM_ID] {nodeid} FAILED on rank {rank}{details}"
    if report.when == "call" and "solver_task" in getattr(report, "keywords", {}):
        try:
            rank = MPI.COMM_WORLD.Get_rank()
        except Exception:
            rank = 0
        if rank == 0:
            nodeid = getattr(report, "nodeid", "")
            if report.outcome == "passed":
                return report.outcome, "P", f"PASSED[SOLVER] {nodeid} PASSED on rank {rank}"
            else:
                return report.outcome, "F", f"FAILED[SOLVER] {nodeid} FAILED on rank {rank}"
    if report.when == "call" and report.outcome == "failed":
        nodeid = getattr(report, "nodeid", "")
        return report.outcome, "F", f"FAILED[TEST] {nodeid}"
    return None


def _read_results(path):
    results = []
    if not os.path.exists(path):
        return results
    try:
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) >= 2:
                    nodeid = parts[0]
                    status = parts[1]
                    results.append((nodeid, status))
    except OSError:
        return results
    return results


def _wait_for_expected_result_count(path, expected_count, timeout_seconds=1800.0):
    if expected_count <= 0:
        return
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if len(_read_results(path)) >= expected_count:
            return
        time.sleep(0.1)


def _set_expected_summary_totals(autogen_count: int, misc_count: int, solver_count: int):
    os.environ["ONE_RANK_TOTAL"] = str(autogen_count + solver_count)
    os.environ["AUTOGEN_SUMMARY_TOTAL"] = str(autogen_count)
    os.environ["MISC_SUMMARY_TOTAL"] = str(misc_count)
    os.environ["SOLVER_SUMMARY_TOTAL"] = str(solver_count)


def _should_wait_for_result_files(exitstatus, terminalreporter, config) -> bool:
    """
    Only wait for one-rank result files when pytest completed normal test
    execution. Collection/import/internal errors never produce those files and
    would otherwise stall the summary for the full timeout.

    ``--collect-only`` is the same trap wearing a clean exit status: collection
    still counts the one-rank tests into the *_SUMMARY_TOTAL environment
    variables, but no test runs, so nothing ever appends to the result files and
    the summary blocks for 1800 s per file -- 90 minutes to list the suite.
    """
    if config.getoption("collectonly", False):
        return False
    if terminalreporter.stats.get("error"):
        return False
    return exitstatus in (0, 1)


def _augment_terminal_stats(terminalreporter):
    class _DummyPassReport:
        def __init__(self, nodeid):
            self.nodeid = nodeid
            self.when = "call"
            self.outcome = "passed"
            self.passed = True
            self.failed = False
            self.skipped = False

    class _DummyFailReport:
        def __init__(self, nodeid, longrepr=None):
            self.nodeid = nodeid
            self.when = "call"
            self.outcome = "failed"
            self.passed = False
            self.failed = True
            self.skipped = False
            self.longrepr = longrepr
            self.head_line = nodeid
            self.sections = []
            self.location = (nodeid, 0, "dummy")
        def _get_verbose_word_with_markup(self, *args, **kwargs):
            return ("FAILED", {"red": True})
        def toterminal(self, tw):
            msg = self.longrepr or self.nodeid
            tw.line(str(msg))

    class _DummySkipReport:
        def __init__(self, nodeid):
            self.nodeid = nodeid
            self.when = "call"
            self.outcome = "skipped"
            self.passed = False
            self.failed = False
            self.skipped = True

    existing = set()
    for key in ("passed", "failed", "skipped", "error", "xfailed", "xpassed"):
        for rep in terminalreporter.stats.get(key, []):
            nodeid = getattr(rep, "nodeid", None)
            if nodeid:
                existing.add(nodeid)

    aggregated = []
    aggregated += _read_results(_AUTOGEN_RESULTS_FILE)
    aggregated += _read_results(_MISC_RESULTS_FILE)
    aggregated += _read_results(_SOLVER_RESULTS_FILE)
    aggregated += _read_results(_PARAM_ID_RESULTS_FILE)

    for nodeid, status in aggregated:
        if nodeid in existing:
            continue
        if status == "passed":
            terminalreporter.stats.setdefault("passed", []).append(_DummyPassReport(nodeid))
        elif status == "skipped":
            terminalreporter.stats.setdefault("skipped", []).append(_DummySkipReport(nodeid))
        else:
            terminalreporter.stats.setdefault("failed", []).append(_DummyFailReport(nodeid))
        existing.add(nodeid)

    terminalreporter._numcollected = max(getattr(terminalreporter, "_numcollected", 0), len(existing))


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """
    Augment terminal summary stats before pytest prints the short summary, then
    emit rank-0 aggregated summaries after pytest's own summary.
    """
    rank = MPI.COMM_WORLD.Get_rank()
    if rank == 0:
        _augment_terminal_stats(terminalreporter)
    yield

    if rank != 0:
        return

    if _should_wait_for_result_files(exitstatus, terminalreporter, config):
        _wait_for_expected_result_count(
            _AUTOGEN_RESULTS_FILE,
            int(os.environ.get("AUTOGEN_SUMMARY_TOTAL", "0")),
        )
        _wait_for_expected_result_count(
            _MISC_RESULTS_FILE,
            int(os.environ.get("MISC_SUMMARY_TOTAL", "0")),
        )
        _wait_for_expected_result_count(
            _SOLVER_RESULTS_FILE,
            int(os.environ.get("SOLVER_SUMMARY_TOTAL", "0")),
        )

    duration = time.time() - (_SESSION_START or time.time())

    # --- AUTOGEN summary (existing behavior, but don't return early if absent) ---
    autogen_results = []
    if os.path.exists(_AUTOGEN_RESULTS_FILE):
        try:
            with open(_AUTOGEN_RESULTS_FILE, "r") as f:
                for line in f:
                    parts = line.strip().split("|")
                    if len(parts) == 3:
                        nodeid, status, r = parts
                        autogen_results.append({"nodeid": nodeid, "status": status, "rank": int(r)})
                    elif len(parts) >= 5:
                        # extended format with failure info (nodeid|status|rank|phase|message)
                        nodeid, status, r, phase, msg = parts[0], parts[1], parts[2], parts[3], "|".join(parts[4:])
                        autogen_results.append({"nodeid": nodeid, "status": status, "rank": int(r), "phase": phase, "message": msg})
        except OSError:
            pass

    if autogen_results:
        autogen_results.sort(key=lambda r: r["nodeid"])
        passed = sum(1 for r in autogen_results if r["status"] == "passed")
        skipped = sum(1 for r in autogen_results if r["status"] == "skipped")
        failed = [r for r in autogen_results if r["status"] not in {"passed", "skipped"}]
        total = len(autogen_results)

        terminalreporter.write_line("")
        for res in autogen_results:
            line = f"[AUTOGEN] {res['nodeid']} {res['status'].upper()} on rank {res['rank']}"
            if "phase" in res:
                line += f" ({res['phase']})"
            terminalreporter.write_line(line)
            if res.get("message"):
                terminalreporter.write_line(f"[AUTOGEN OUTPUT] {res['message']}")

        terminalreporter.write_line(
            f"[AUTOGEN] Summary: {passed}/{total} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s"
        )
        footer_line = f"{passed} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s across ranks"
        terminalreporter.write_sep("=", footer_line)

    # --- MISC summary ---
    misc_results = []
    if os.path.exists(_MISC_RESULTS_FILE):
        try:
            with open(_MISC_RESULTS_FILE, "r") as f:
                for line in f:
                    parts = line.strip().split("|")
                    if len(parts) == 3:
                        nodeid, status, r = parts
                        misc_results.append({"nodeid": nodeid, "status": status, "rank": int(r)})
                    elif len(parts) >= 5:
                        nodeid, status, r, phase, msg = parts[0], parts[1], parts[2], parts[3], "|".join(parts[4:])
                        misc_results.append({"nodeid": nodeid, "status": status, "rank": int(r), "phase": phase, "message": msg})
        except OSError:
            pass

    if misc_results:
        misc_results.sort(key=lambda r: r["nodeid"])
        passed = sum(1 for r in misc_results if r["status"] == "passed")
        skipped = sum(1 for r in misc_results if r["status"] == "skipped")
        failed = [r for r in misc_results if r["status"] not in {"passed", "skipped"}]
        total = len(misc_results)

        terminalreporter.write_line("")
        for res in misc_results:
            line = f"[MISC] {res['nodeid']} {res['status'].upper()} on rank {res['rank']}"
            if "phase" in res:
                line += f" ({res['phase']})"
            terminalreporter.write_line(line)
            if res.get("message"):
                terminalreporter.write_line(f"[MISC OUTPUT] {res['message']}")

        terminalreporter.write_line(
            f"[MISC] Summary: {passed}/{total} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s"
        )
        footer_line = f"{passed} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s across ranks"
        terminalreporter.write_sep("=", footer_line)

    # --- SOLVER summary ---
    solver_results = []
    if os.path.exists(_SOLVER_RESULTS_FILE):
        try:
            with open(_SOLVER_RESULTS_FILE, "r") as f:
                for line in f:
                    parts = line.strip().split("|")
                    if len(parts) == 3:
                        nodeid, status, r = parts
                        solver_results.append({"nodeid": nodeid, "status": status, "rank": int(r)})
                    elif len(parts) >= 5:
                        nodeid, status, r, phase, msg = parts[0], parts[1], parts[2], parts[3], "|".join(parts[4:])
                        solver_results.append({"nodeid": nodeid, "status": status, "rank": int(r), "phase": phase, "message": msg})
        except OSError:
            pass

    if solver_results:
        solver_results.sort(key=lambda r: r["nodeid"])
        passed = sum(1 for r in solver_results if r["status"] == "passed")
        skipped = sum(1 for r in solver_results if r["status"] == "skipped")
        failed = [r for r in solver_results if r["status"] not in {"passed", "skipped"}]
        total = len(solver_results)

        terminalreporter.write_line("")
        for res in solver_results:
            line = f"[SOLVER] {res['nodeid']} {res['status'].upper()} on rank {res['rank']}"
            if "phase" in res:
                line += f" ({res['phase']})"
            terminalreporter.write_line(line)
            if res.get("message"):
                terminalreporter.write_line(f"[SOLVER OUTPUT] {res['message']}")

        terminalreporter.write_line(
            f"[SOLVER] Summary: {passed}/{total} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s"
        )
        footer_line = f"{passed} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s across ranks"
        terminalreporter.write_sep("=", footer_line)

    # --- PARAM_ID summary ---
    param_results = []
    if os.path.exists(_PARAM_ID_RESULTS_FILE):
        try:
            with open(_PARAM_ID_RESULTS_FILE, "r") as f:
                for line in f:
                    parts = line.strip().split("|")
                    if len(parts) == 3:
                        nodeid, status, r = parts
                        param_results.append({"nodeid": nodeid, "status": status, "rank": int(r)})
                    elif len(parts) >= 5:
                        nodeid, status, r, phase, msg = parts[0], parts[1], parts[2], parts[3], "|".join(parts[4:])
                        param_results.append({"nodeid": nodeid, "status": status, "rank": int(r), "phase": phase, "message": msg})
        except OSError:
            pass

    if param_results:
        param_results.sort(key=lambda r: r["nodeid"])
        passed = sum(1 for r in param_results if r["status"] == "passed")
        skipped = sum(1 for r in param_results if r["status"] == "skipped")
        failed = [r for r in param_results if r["status"] not in {"passed", "skipped"}]
        total = len(param_results)

        terminalreporter.write_line("")
        for res in param_results:
            line = f"[PARAM_ID] {res['nodeid']} {res['status'].upper()} on rank {res['rank']}"
            if "phase" in res:
                line += f" ({res['phase']})"
            terminalreporter.write_line(line)
            if res.get("message"):
                # Keep it compact; full traceback is already in pytest output.
                first_line = res["message"].splitlines()[0] if res["message"].splitlines() else res["message"]
                terminalreporter.write_line(f"[PARAM_ID OUTPUT] {first_line[:300]}")

        terminalreporter.write_line(
            f"[PARAM_ID] Summary: {passed}/{total} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s"
        )
        footer_line = f"{passed} passed, {skipped} skipped, {len(failed)} failed in {duration:.2f}s (param_id/comparison/SA)"
        terminalreporter.write_sep("=", footer_line)



def _needs_param_id_autogen(session_items):
    triggers = ("test_param_id", "compare_optimisers", "test_sensitivity_analysis")
    return any(any(trigger in item.nodeid for trigger in triggers) for item in session_items)


@pytest.fixture(scope="session", autouse=True)
def mpi_banner_and_prepare_autogen(request, user_inputs_dir):
    """
    Announce MPI rank usage once and pre-run minimal autogeneration for
    param_id/comparison/sensitivity tests on rank 0.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        print(f"[MPI] Running tests with {size} rank(s)")
    comm.Barrier()

    if not _needs_param_id_autogen(request.session.items):
        return

    # if rank == 0:
    #     base_inputs = _load_base_inputs(user_inputs_dir)
    #     for cfg in _AUTOGEN_CONFIGS:
    #         autogen_config = base_inputs.copy()
    #         autogen_config.update(cfg)
    #         generate_with_new_architecture(False, autogen_config)
    comm.Barrier()


@pytest.fixture(scope="function")
def minimal_param_id_config(base_user_inputs, resources_dir, temp_output_dir):
    """
    Fixture that returns a minimal parameter identification configuration.
    """
    config = base_user_inputs.copy()
    config.update({
        'model_type': 'cellml',
        'solver': 'CVODE_myokit',
        'param_id_method': 'genetic_algorithm',
        'pre_time': 1,
        'sim_time': 1,
        'dt': 0.01,
        'DEBUG': True,
        'do_uq': False,
        'plot_predictions': False,
        'solver_info': {
            'MaximumStep': 0.001,
        },
        'param_id_output_dir': temp_output_dir,
    })
    return config
