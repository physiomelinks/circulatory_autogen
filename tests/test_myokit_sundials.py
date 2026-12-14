"""A Myokit CVODE test skips where Myokit finds no SUNDIALS (tests/_myokit_sundials.py),
and fails again in a job that requires SUNDIALS (tests/_required_backends.py)."""
import os
import subprocess
import sys
import textwrap

import pytest

from _myokit_sundials import REASON, is_missing_sundials
from _required_backends import missing_backend

pytestmark = pytest.mark.unit

TESTS = os.path.dirname(os.path.abspath(__file__))

_GCC = ("Unable to compile.\nCompiler output:\n    /tmp/x/source.c:6:10: fatal error: "
        "sundials/sundials_config.h: No such file or directory")


@pytest.mark.parametrize('text, missing', [
    (_GCC, True),
    ("Unable to compile.\n/tmp/x/source.c:3:10: fatal error: 'cvode/cvode.h' file not found",
     True),
    ("Unable to compile.\nsource.c(5): fatal error C1083: Cannot open include file: "
     "'nvector/nvector_serial.h': No such file or directory", True),
    # another header, or another error about SUNDIALS, is not a missing SUNDIALS
    ("Unable to compile.\nsource.c:1:10: fatal error: Python.h: No such file or directory",
     False),
    ("Unable to compile.\nsource.c:40:5: error: 'CV_BDF' undeclared", False),
    ('CVODES_batched_c needs SUNDIALS 6 or later: sundials/sundials_config.h: No such file '
     'or directory', False),
    # the tail of a script's stderr: Myokit's source file, not its error
    ("make_synthetic_obs.py failed:\n  /tmp/tmpaxr3myokit/source.c:6:10: fatal error: "
     "sundials/sundials_config.h: No such file or directory", True),
    ("/tmp/build/model.c:6:10: fatal error: sundials/sundials_config.h: No such file or "
     "directory", False),
    ('the solution does not match the reference', False),
])
def test_only_a_missing_sundials_header_reads_as_a_missing_sundials(text, missing):
    assert is_missing_sundials(RuntimeError(text)) is missing


def test_the_compile_error_is_found_under_the_one_the_test_raised():
    try:
        try:
            raise RuntimeError(_GCC)
        except RuntimeError as exc:
            raise AssertionError('Myokit simulation failed') from exc
    except AssertionError as exc:
        assert is_missing_sundials(exc)


def test_the_skip_reason_names_sundials_as_the_missing_backend():
    assert missing_backend(REASON, ['myokit', 'casadi', 'mpi4py', 'cmake', 'sundials']) == 'sundials'
    assert missing_backend(REASON, ['sundials']) == 'sundials'
    assert missing_backend(REASON, ['myokit', 'cmake']) is None  # a job without SUNDIALS


_EXAMPLE = '''
import pytest
import _myokit_sundials

GCC = {gcc!r}

def test_cvode_myokit():
    _myokit_sundials.myokit_finds_sundials = lambda: {found}
    raise RuntimeError(GCC)

def test_another_failure():
    raise AssertionError('the solution does not match the reference')

@pytest.fixture
def simulation():
    _myokit_sundials.myokit_finds_sundials = lambda: {found}
    raise RuntimeError(GCC)

def test_with_a_fixture_that_compiles(simulation):
    pass
'''


def _run(tmp_path, required, found):
    (tmp_path / 'test_example.py').write_text(
        textwrap.dedent(_EXAMPLE.format(gcc=_GCC, found=found)))
    from libcuflynx.utilities.mpi_utils import launcher_environment

    env = dict(launcher_environment(os.environ),
               PYTHONPATH=TESTS + os.pathsep + os.environ.get('PYTHONPATH', ''),
               CUFLYNX_REQUIRED_BACKENDS=required)
    return subprocess.run(
        [sys.executable, '-m', 'pytest', '-p', '_required_backends', '-p', '_myokit_sundials',
         '-p', 'no:cacheprovider', '-rA', '--rootdir', str(tmp_path),
         str(tmp_path / 'test_example.py')],
        capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=120)


def test_without_sundials_the_cvode_test_skips_and_other_failures_stay(tmp_path):
    done = _run(tmp_path, '', found=False)
    skips = [line for line in done.stdout.splitlines() if line.startswith('SKIPPED [')]
    assert len(skips) == 2, done.stdout  # reported at each test's own line
    assert all(': SUNDIALS not found' in line for line in skips)
    assert 'FAILED test_example.py::test_another_failure' in done.stdout
    assert '1 failed, 2 skipped' in done.stdout


def test_a_job_that_requires_sundials_fails_the_skip(tmp_path):
    done = _run(tmp_path, 'myokit,sundials', found=False)
    assert 'FAILED test_example.py::test_cvode_myokit' in done.stdout, done.stdout
    assert 'ERROR test_example.py::test_with_a_fixture_that_compiles' in done.stdout
    assert "requires 'sundials'" in done.stdout
    assert '2 failed, 1 error' in done.stdout


def test_where_myokit_finds_sundials_the_compile_error_fails(tmp_path):
    done = _run(tmp_path, '', found=True)
    assert 'FAILED test_example.py::test_cvode_myokit' in done.stdout, done.stdout
    assert 'ERROR test_example.py::test_with_a_fixture_that_compiles' in done.stdout
    assert '2 failed, 1 error' in done.stdout
