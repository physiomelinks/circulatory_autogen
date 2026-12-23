"""A run rewrites best_param_vals.npy / best_cost.npy on every improvement, and a stopped run's
best so far is read back from them: ``save_npy_atomic`` means a kill mid-save leaves the old
file or the new one, never a torn one."""
import inspect
import os
import random
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from libcuflynx.param_id import optimisers
from libcuflynx.param_id.optimisers import save_npy_atomic
from libcuflynx.utilities import atomic_files
from libcuflynx.utilities.mpi_utils import launcher_environment

pytestmark = pytest.mark.unit


def test_it_saves_as_np_save_does(tmp_path):
    save_npy_atomic(str(tmp_path / 'best_param_vals'), np.array([1.5, 2.0]))
    save_npy_atomic(str(tmp_path / 'best_cost.npy'), 0.25)
    assert np.load(tmp_path / 'best_param_vals.npy').tolist() == [1.5, 2.0]
    assert float(np.load(tmp_path / 'best_cost.npy')) == 0.25
    assert sorted(p.name for p in tmp_path.iterdir()) == ['best_cost.npy', 'best_param_vals.npy']


SAVE_LOOP = """
import os, sys
import types
import numpy as np
{helper}
atomic_files = types.SimpleNamespace(replace=replace)
{source}
path = os.path.join(sys.argv[1], 'best_param_vals')
save_npy_atomic(path, np.zeros(400))
print('saved', flush=True)
while True:
    save_npy_atomic(path, np.random.rand(400))
"""


def test_a_run_killed_while_saving_leaves_a_whole_file(tmp_path):
    """The optimisers' save loop, killed at random points: every kill leaves a file that loads
    whole (a plain np.save left a torn one in about one kill in eight)."""
    script = tmp_path / 'save_loop.py'
    script.write_text(SAVE_LOOP.format(
        helper=inspect.getsource(atomic_files),
        source=textwrap.dedent(inspect.getsource(optimisers.save_npy_atomic))))
    for k in range(40):
        out = tmp_path / str(k)
        out.mkdir()
        proc = subprocess.Popen([sys.executable, '-I', str(script), str(out)],
                                stdout=subprocess.PIPE, text=True,
                                env=launcher_environment(os.environ))
        assert proc.stdout.readline().strip() == 'saved'
        time.sleep(random.uniform(0, 0.02))
        proc.kill()
        proc.wait()
        proc.stdout.close()
        assert np.load(out / 'best_param_vals.npy').shape == (400,), f'kill {k} tore the file'
