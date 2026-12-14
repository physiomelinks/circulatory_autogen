"""Skip, rather than fail, a test that runs Myokit's CVODE on a machine without SUNDIALS.

``CVODE_myokit`` compiles each model with the system C compiler against SUNDIALS' headers.
Where Myokit finds no SUNDIALS, that compile stops at ``#include <sundials/...>`` and the
test errors with ``myokit.CompilationError`` -- in the test or a fixture it uses, in the cell
of a notebook it runs, or in the output of a script it runs. That is a backend the machine does not have, so the test skips, with a
reason that names SUNDIALS first: a CI job with ``sundials`` in ``CUFLYNX_REQUIRED_BACKENDS``
then fails it again (tests/_required_backends.py).

Both must hold: Myokit reports no SUNDIALS (``myokit.Sundials.version()`` is None, asked once
per session), and the error is Myokit's compile not finding a SUNDIALS header. Any other error,
or this one on a machine where Myokit does find SUNDIALS, still fails.

It is a plugin rather than part of conftest.py, like _required_backends.py; conftest.py
registers it.
"""
import functools
import re

import pytest

REASON = ("SUNDIALS not found, so Myokit's CVODE (CVODE_myokit) cannot compile the model: "
          "install SUNDIALS (Debian/Ubuntu: libsundials-dev; macOS: brew install sundials) "
          "or name it under [sundials] in ~/.config/myokit/myokit.ini")

# The compiler not finding a SUNDIALS header: gcc, clang and MSVC.
_SUNDIALS_HEADER = r"(?:sundials|cvodes?|nvector|sunlinsol|sunmatrix)[/\\][\w.]+\.h"
MISSING_HEADER = re.compile(
    rf"{_SUNDIALS_HEADER}'?:? (?:No such file or directory|file not found)"
    rf"|Cannot open include file: '{_SUNDIALS_HEADER}'")
# That it was Myokit's compile: its error, or the source file it compiles (in a temporary
# directory whose name ends in 'myokit'), which is all a script's tail of stderr may show.
MYOKIT_COMPILE = re.compile(r"Unable to compile|myokit[/\\]source\.c")


@functools.lru_cache(maxsize=None)
def myokit_finds_sundials():
    """Whether Myokit finds a SUNDIALS to compile against. Myokit compiles a tiny extension
    to read its version, once, and returns None when that fails."""
    try:
        import myokit
        return myokit.Sundials.version() is not None
    except Exception:  # noqa: BLE001 - no Myokit, or one that cannot ask: not our case
        return True


def _messages(exc):
    """The text of ``exc`` and of every exception it was raised from or during."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield str(exc)
        exc = exc.__cause__ or exc.__context__


def is_missing_sundials(exc):
    """Whether ``exc`` reads as Myokit failing to compile for want of a SUNDIALS header."""
    text = '\n'.join(_messages(exc))
    return MYOKIT_COMPILE.search(text) is not None and MISSING_HEADER.search(text) is not None


def _skip_if_missing_sundials():
    try:
        return (yield)
    except (Exception, pytest.fail.Exception) as exc:  # noqa: BLE001 - re-raised unless SUNDIALS
        if is_missing_sundials(exc) and not myokit_finds_sundials():
            pytest.skip(REASON)
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    """A fixture that builds a Myokit simulation."""
    return (yield from _skip_if_missing_sundials())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _skip_if_missing_sundials())
