"""atomic_files.replace: a rename Windows refuses while the target is open is retried."""
import os

import numpy as np
import pytest

from libcuflynx.utilities import atomic_files


def _refusing_replace(monkeypatch, refusals):
    """Make os.replace raise PermissionError (WinError 5) ``refusals`` times, then rename."""
    real = os.replace
    calls = []

    def fake(src, dst):
        calls.append((src, dst))
        if len(calls) <= refusals:
            raise PermissionError(13, 'Access is denied', dst)
        real(src, dst)

    monkeypatch.setattr(atomic_files.os, 'replace', fake)
    return calls


def test_a_briefly_refused_replace_is_retried(tmp_path, monkeypatch):
    calls = _refusing_replace(monkeypatch, refusals=2)
    src, dst = tmp_path / 'new', tmp_path / 'target'
    src.write_text('new')
    dst.write_text('old')
    atomic_files.replace(src, dst)
    assert len(calls) == 3
    assert dst.read_text() == 'new' and not src.exists()


def test_a_replace_that_stays_refused_raises(tmp_path, monkeypatch):
    calls = _refusing_replace(monkeypatch, refusals=10 ** 6)
    src = tmp_path / 'new'
    src.write_text('new')
    with pytest.raises(PermissionError):
        atomic_files.replace(src, tmp_path / 'target', timeout=0.1)
    assert len(calls) > 1


def test_save_npy_atomic_survives_a_refused_replace(tmp_path, monkeypatch):
    """The 0.9.0 crash: CMA-ES's best_param_vals.npy rewrite raised WinError 5 on Windows."""
    from libcuflynx.param_id.optimisers import save_npy_atomic
    _refusing_replace(monkeypatch, refusals=2)
    path = tmp_path / 'best_param_vals.npy'
    save_npy_atomic(path, np.arange(3.0))
    np.testing.assert_array_equal(np.load(path), np.arange(3.0))
    assert os.listdir(tmp_path) == ['best_param_vals.npy']
