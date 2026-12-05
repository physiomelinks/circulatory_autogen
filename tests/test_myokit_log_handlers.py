"""Compiling a Myokit simulation leaves no root-logger handler on a closed stream.

Myokit compiles inside its output capture, and setuptools' build configures the root logger
there, so without ``compile_simulation`` every later warning (matplotlib's PostScript one in
``plot_outputs``) printed "--- Logging error --- ValueError: I/O operation on closed file".
pytest's own root handlers would turn setuptools' ``basicConfig`` into a no-op, so the run
is a fresh process.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import libcuflynx
from libcuflynx.utilities.mpi_utils import LAUNCHER_ENV_VARS
from test_myokit_get_results import CELLML

pytestmark = pytest.mark.unit

SCRIPT = textwrap.dedent('''
    import logging, sys
    from libcuflynx.solver_wrappers import get_simulation_helper
    helper = get_simulation_helper(model_path=sys.argv[1], solver='CVODE_myokit',
                                   model_type='cellml', dt=0.1, sim_time=1.0, pre_time=0.0)
    helper.run()
    closed = [h for h in logging.getLogger().handlers
              if getattr(getattr(h, 'stream', None), 'closed', False)]
    print('closed handlers:', len(closed))
    logging.getLogger('probe').warning('a warning after the compile')
''')


def test_a_warning_after_a_myokit_compile_is_printed(tmp_path):
    model = tmp_path / 'shared.cellml'
    model.write_text(CELLML)
    script = tmp_path / 'compile_then_warn.py'
    script.write_text(SCRIPT)
    src = str(Path(libcuflynx.__file__).resolve().parents[1])  # the libcuflynx under test
    paths = [src, os.environ.get('PYTHONPATH')]
    # Without the launcher's variables the child does not start MPI outside any job.
    env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_ENV_VARS}
    env['PYTHONPATH'] = os.pathsep.join(filter(None, paths))
    run = subprocess.run([sys.executable, str(script), str(model)], capture_output=True,
                         text=True, timeout=300, cwd=tmp_path, env=env)
    assert run.returncode == 0, run.stderr
    assert 'closed handlers: 0' in run.stdout
    assert 'Logging error' not in run.stderr
    assert 'a warning after the compile' in run.stderr
