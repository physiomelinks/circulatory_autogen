"""``os`` as Windows behaves for relative paths, for testing on any system what a module
writes on Windows: swap a module's ``os`` for ``WindowsOs()`` with monkeypatch."""
import ntpath
import os


class WindowsPath:
    """``os.path`` as Windows behaves for relative names: relative paths come back with
    ``\\``, and ``join`` keeps a ``/`` it is given, as Windows does. Absolute paths stay
    native, so the files are still written and read on this system."""
    sep = '\\'

    @staticmethod
    def _native(value):
        return value.replace('\\', '/') if isinstance(value, str) else value

    @classmethod
    def _windows(cls, value):
        return value if os.path.isabs(value) else value.replace('/', '\\')

    def __getattr__(self, name):
        found = getattr(os.path, name)
        return (lambda *a, **k: found(*map(self._native, a), **k)) if callable(found) else found

    def join(self, *parts):
        """As ``ntpath.join``: a ``/`` already in a relative part stays."""
        joined = os.path.join(*map(self._native, parts))
        return joined if os.path.isabs(joined) else ntpath.join(*parts)

    def relpath(self, *paths):
        return self._windows(os.path.relpath(*map(self._native, paths)))

    def normpath(self, value):
        return self._windows(os.path.normpath(self._native(value)))


class WindowsOs:
    """``os`` with ``WindowsPath`` as its ``path`` and ``\\`` as its ``sep``."""
    path, sep = WindowsPath(), '\\'

    def __getattr__(self, name):
        return getattr(os, name)
