"""Access to the data files shipped inside the ``libcuflynx`` package.

The CellML skeleton and units the generator starts from (``libcuflynx/generators/resources``)
and the other non-Python files that live inside the package are *package data*, not source, so they must be located
through :mod:`importlib.resources` rather than by walking up from ``__file__``. The
``__file__`` spelling only works when the package happens to be a plain directory sitting
next to the repo checkout; ``importlib.resources`` works for a normal wheel install, an
editable install and a zipimported distribution alike.

Two kinds of accessor are offered, because the consumers differ:

* :func:`package_data_file` (and its wrappers) returns a ``Traversable`` and is the right
  thing when a single file is read (``.read_text()`` / ``.open()``).
* :func:`package_data_dir` (and its wrappers) returns a **real filesystem directory path**.
  Several consumers need one: they mix its files into a single list with user-supplied
  paths, and hand the resulting strings to ``open()``, to ``shutil.copy2`` and to libCellML. Those cannot take a ``Traversable``.

:func:`package_data_dir` never stringifies a ``Traversable``: it goes through
:func:`importlib.resources.as_file`, whose context manager is held open for the life of the
process by a module-level :class:`~contextlib.ExitStack`. For a directory install (the
normal and the editable case) ``as_file`` yields the real directory and nothing is copied.
Only a zipimported distribution pays for an extraction, and only once.
"""

import atexit
import contextlib
import os
import pathlib
import shutil
import tempfile

# `files`/`as_file` are 3.9+, which is why pyproject declares requires-python = ">=3.9".
# The 3.7/3.8 fallback that used to sit here reached for `importlib_resources`, a package
# nothing declared as a dependency -- so on the interpreters it existed for, it raised.
from importlib.resources import as_file, files

# The package that owns the generator's CellML resources, and the data directory inside it.
GENERATOR_RESOURCES_ANCHOR = 'libcuflynx.generators'
GENERATOR_RESOURCES_DIRNAME = 'resources'

# Keeps whatever `as_file` handed us alive until interpreter shutdown. Entering the context
# per call and leaving it immediately would delete an extracted directory while the caller
# still holds paths into it.
_resource_stack = contextlib.ExitStack()
atexit.register(_resource_stack.close)

_materialised_dirs = {}


def package_data_file(anchor, *parts):
    """A single shipped data file, as an :class:`importlib.abc.Traversable`.

    Use ``.read_text()`` / ``.read_bytes()`` / ``.open()`` on the result; only reach for
    :func:`package_data_dir` when a real path is unavoidable.
    """
    resource = files(anchor)
    for part in parts:
        resource = resource / part
    return resource


def package_data_dir(anchor, dirname):
    """Real filesystem path of a data directory shipped inside a package."""
    key = (anchor, dirname)
    if key not in _materialised_dirs:
        _materialised_dirs[key] = _materialise(package_data_file(anchor, dirname))
    return _materialised_dirs[key]


def generator_resource(filename):
    """A file of ``libcuflynx/generators/resources`` (``base_script.cellml``, ``units.cellml``),
    as a ``Traversable``."""
    return package_data_file(GENERATOR_RESOURCES_ANCHOR, GENERATOR_RESOURCES_DIRNAME, filename)


def generator_resource_path(filename):
    """Real filesystem path of a file of ``libcuflynx/generators/resources``, for the consumers
    that pass a path on; prefer :func:`generator_resource` to read one."""
    return os.path.join(package_data_dir(GENERATOR_RESOURCES_ANCHOR, GENERATOR_RESOURCES_DIRNAME),
                        filename)


def generator_template(filename):
    """A Jinja2 template of the C++ generator (libcuflynx/generators/cpp/templates), as a
    ``Traversable``. The generator itself loads them with a Jinja2 loader; this is for reading one
    directly (e.g. to check it ships)."""
    return package_data_file('libcuflynx.generators.cpp', 'templates', filename)


def _materialise(traversable):
    try:
        return os.fspath(_resource_stack.enter_context(as_file(traversable)))
    except Exception:
        # `as_file` only learned to handle *directory* resources in Python 3.12, so on an
        # older interpreter a zipimported distribution lands here. Copy the (flat) directory
        # out by hand instead; it lives until interpreter shutdown, like the one `as_file`
        # would have produced.
        return _copy_out(traversable)


def _copy_out(traversable):
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix='libcuflynx-data-'))
    _resource_stack.callback(shutil.rmtree, tmpdir, ignore_errors=True)
    for entry in traversable.iterdir():
        if entry.is_file():
            (tmpdir / entry.name).write_bytes(entry.read_bytes())
    return os.fspath(tmpdir)
