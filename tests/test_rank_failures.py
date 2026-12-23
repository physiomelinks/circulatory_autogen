"""A test that fails only on MPI rank 1 is reported on stderr by tests/_rank_failures.py.

The ranks are launched here, not by the suite's own mpiexec: the plugin is what the suite's
reporting under mpiexec relies on, so it is checked from outside it.
"""
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from libcuflynx.utilities.mpi_utils import launcher_environment

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(os.path.dirname(TESTS_DIR), 'src')

pytestmark = pytest.mark.skipif(shutil.which('mpiexec') is None, reason='no mpiexec on PATH')

_TEST_FILE = textwrap.dedent('''
    import os
    import _rank_failures

    def test_passes_everywhere():
        pass

    def test_fails_on_rank_1():
        assert _rank_failures._rank() != 1, 'only rank 1 sees this'
''')


def _run_two_ranks(tmp_path, test_file):
    (tmp_path / 'test_ranks.py').write_text(test_file)
    env = dict(launcher_environment(os.environ),
               PYTHONPATH=os.pathsep.join([TESTS_DIR, SRC_DIR]))
    cmd = [shutil.which('mpiexec'), '--oversubscribe', '-n', '2', sys.executable, '-m', 'pytest',
           '-p', 'no:cacheprovider', '-p', 'no:xdist', '-p', '_rank_failures', '-q',
           '--rootdir', str(tmp_path), str(tmp_path / 'test_ranks.py')]
    return subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)


def test_a_failure_on_rank_1_is_printed_with_its_rank(tmp_path):
    proc = _run_two_ranks(tmp_path, _TEST_FILE)
    assert proc.returncode != 0
    assert '[rank 1] FAILED test_ranks.py::test_fails_on_rank_1 (call)' in proc.stderr
    assert 'only rank 1 sees this' in proc.stderr
    assert '[rank 1] pytest exit status 1' in proc.stderr
    assert '[rank 0]' not in proc.stderr
    assert 'test_passes_everywhere' not in proc.stderr


def test_nothing_is_printed_when_every_rank_passes(tmp_path):
    proc = _run_two_ranks(tmp_path, 'def test_passes():\n    pass\n')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '[rank ' not in proc.stderr
