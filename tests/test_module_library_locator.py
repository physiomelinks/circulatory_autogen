"""tests/_module_library.py finds the module library beside this repository under its name,
physiome-modules, or under its old folder name."""

import _module_library as ml


def _library(root, folder):
    modules = root / folder / 'modules'
    modules.mkdir(parents=True)
    return modules


def _beside(monkeypatch, tmp_path):
    monkeypatch.delenv(ml.ENV_DIR, raising=False)
    monkeypatch.setattr(ml, 'REPO_ROOT', tmp_path / 'circulatory_autogen')
    monkeypatch.setattr(ml, '_main_checkout', lambda: None)


def test_finds_the_old_folder_name(monkeypatch, tmp_path):
    _beside(monkeypatch, tmp_path)
    old = _library(tmp_path, 'circulatory-autogen-modules')
    assert ml.find_modules_dir() == old


def test_prefers_physiome_modules(monkeypatch, tmp_path):
    _beside(monkeypatch, tmp_path)
    _library(tmp_path, 'circulatory-autogen-modules')
    new = _library(tmp_path, 'physiome-modules')
    assert ml.find_modules_dir() == new


def test_nothing_beside(monkeypatch, tmp_path):
    _beside(monkeypatch, tmp_path)
    assert ml.find_modules_dir() is None
