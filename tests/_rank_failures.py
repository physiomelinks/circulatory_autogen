"""pytest plugin: each MPI rank other than 0 prints its own failures to stderr.

Under ``mpiexec`` the conftest removes the terminal reporter on ranks other than 0, so only rank
0's report is shown. A test that fails only on another rank then shows as a bare non-zero exit
code from that process. This plugin keeps a failing rank's failures and, at the end of the
session, writes each to stderr, which mpiexec forwards, as::

    [rank 1] FAILED tests/test_x.py::test_y (call)
    [rank 1]   <the failure's traceback, at most MAX_LINES lines>
    [rank 1] pytest exit status 1

The conftest registers it; ``-p _rank_failures`` loads it on its own (with ``tests/`` on the path).
The rank is read from the launcher's environment, so MPI is not imported here.
"""
import os
import sys

#: Traceback lines printed per failure.
MAX_LINES = 60

_RANK_VARS = ('OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'PMIX_RANK')

_failures = []


def _rank():
    for var in _RANK_VARS:
        if os.environ.get(var, '').isdigit():
            return int(os.environ[var])
    return 0


def _keep(report, when):
    if report.failed:
        _failures.append((report.nodeid or '<collection>', when, report.longreprtext))


def pytest_runtest_logreport(report):
    _keep(report, report.when)


def pytest_collectreport(report):
    _keep(report, 'collect')


def pytest_sessionfinish(session, exitstatus):
    rank = _rank()
    if rank == 0 or (not _failures and exitstatus in (0, 5)):
        return
    tag = f'[rank {rank}]'
    lines = []
    for nodeid, when, text in _failures:
        lines.append(f'{tag} FAILED {nodeid} ({when})')
        body = text.splitlines()
        if len(body) > MAX_LINES:
            body = [f'... {len(body) - MAX_LINES} lines cut ...'] + body[-MAX_LINES:]
        lines += [f'{tag}   {line}' for line in body]
    lines.append(f'{tag} pytest exit status {int(exitstatus)}')
    sys.stderr.write('\n'.join(lines) + '\n')
    sys.stderr.flush()
