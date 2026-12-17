"""Answer "which rank am I?" without opening MPI when there is only one.

Importing ``mpi4py`` calls ``MPI_Init_thread`` and registers an ``atexit`` hook
that calls ``MPI_Finalize``. Because circulatory_autogen imported it at module
scope in eighteen places, *any* import of CA opened MPI -- including a plain
forward solve, in a process nothing launched with ``mpiexec``, on a machine with
no MPI installed.

That is not merely wasteful. It aborts. Reported by a CUFLynx user closing the
app (#396)::

    Abort(808576911): Fatal error in internal_Finalize: Other MPI error
    MPIDI_OFI_mpi_finalize_hook(861):
    flush_send_queue(830)...........:
    MPIDI_OFI_handle_cq_error(593)..: OFI poll failed
    (default nic=en5: Input/output error)

MPI had opened a transport over a real NIC, and closing it failed because the
NIC had gone away -- a Wi-Fi drop, a VPN, a virtual adapter disappearing. The
user's summary was exactly right: if MPI is not in use, none of this should be
happening.

Two things here, and the distinction matters:

:func:`rank` / :func:`size` / :func:`is_root` answer the common question --
"which rank am I?" -- **without importing mpi4py at all** when no launcher
started this process. Code that only needs those (the solver wrappers, the
parsers) can then run entirely MPI-free.

:func:`configure_mpi4py` is for the code that genuinely does collectives
(``Bcast``, ``Scatterv``, ``Gatherv``) and therefore must have real MPI objects.
It cannot avoid initialising MPI, so it makes the *exit* safe instead: with no
launcher present it clears ``mpi4py.rc.finalize`` before the first import, so no
``MPI_Finalize`` is ever called. Skipping the finalise in a process that is
exiting is benign -- the OS reclaims the sockets -- and it is strictly safer than
aborting in it. Under ``mpiexec`` the ranks really are talking to each other and
Finalize does real work, so nothing is changed there.

:func:`get_MPI` closes the loop for the code that *does* run collectives. CA calls
``Bcast``/``Scatterv``/``Gatherv`` unconditionally, even at one rank, so those
modules could not simply skip MPI. At one rank every collective has a trivial
definition -- a broadcast from yourself is a no-op, a gather of one value is a
list of one -- so :class:`_SerialComm` supplies them and MPI is never opened.
Under a launcher ``get_MPI`` hands back the real ``mpi4py.MPI`` and nothing about
a multi-rank run changes.
"""

import os

#: Environment variables an MPI launcher sets in every rank it spawns. MPICH and
#: Microsoft MPI use the ``PMI_*`` family, Open MPI the ``OMPI_*`` one; Hydra
#: (MPICH's launcher) adds ``HYDRA_CONTROL_FD``.
#:
#: Probed from the environment rather than asked of MPI, because the answer is
#: needed *before* mpi4py is imported -- once it has been, MPI is initialised and
#: the atexit hook is registered, and the decision has already been made.
LAUNCHER_ENV_VARS = (
    'PMI_RANK',
    'PMI_SIZE',
    'PMI_FD',
    'HYDRA_CONTROL_FD',
    'OMPI_COMM_WORLD_RANK',
    'OMPI_COMM_WORLD_SIZE',
    'MPI_LOCALNRANKS',
)


#: the environment variables an MPI launcher sets for one job (by prefix), which
#: launcher_environment leaves out. A user's settings (OMPI_MCA_*, OMPI_ALLOW_*, PRTE_MCA_*,
#: HYDRA_*, I_MPI_*) are not among them; HYDRA_CONTROL_FD is the job's.
_JOB_ENV_PREFIXES = (
    'PMIX_', 'PMI_', 'HYDI_', 'OMPI_COMM_WORLD_', 'OMPI_APP_CTX_', 'OMPI_MCA_orte_',
    'OMPI_MCA_ess', 'OMPI_MCA_pmix', 'OMPI_MCA_shmem_RUNTIME_QUERY_hint',
    'OMPI_MCA_initial_wdir', 'OMPI_UNIVERSE_SIZE',
    'OMPI_NUM_APP_CTX', 'OMPI_FIRST_RANKS', 'OMPI_ARGV', 'OMPI_COMMAND', 'OMPI_FILE_LOCATION',
    'OPAL_OUTPUT_STDERR_FD', 'PRTE_LAUNCHED', 'MPI_LOCALNRANKS', 'MPI_LOCALRANKID',
    'HYDRA_CONTROL_FD')
#: of those, what a user sets and a launcher only passes on
_USER_ENV = ('OMPI_MCA_orte_tmpdir_base', 'OMPI_MCA_orte_default_hostfile',
             'OMPI_MCA_orte_rsh_agent')


def launcher_environment(environ):
    '''``environ`` without the variables an MPI launcher set for the job this process is in
    (it may be under mpiexec, or have initialised MPI as a singleton). Give it to a child
    process, or to a new mpiexec: one that inherits them joins this job and fails in MPI_Init,
    and this process then hangs in MPI_Finalize. The user's MPI settings stay.'''
    return {k: v for k, v in environ.items()
            if k in _USER_ENV or not k.startswith(_JOB_ENV_PREFIXES)}


def launched_by_mpiexec(env=None):
    """Whether an MPI launcher spawned this process."""
    source = os.environ if env is None else env
    return any(var in source for var in LAUNCHER_ENV_VARS)


def configure_mpi4py(env=None):
    """Make the exit safe before anything imports ``mpi4py``.

    Call at the top of a module that will import mpi4py for collectives. With no
    launcher present this clears ``rc.finalize``, so the process never calls
    ``MPI_Finalize`` -- which is where the macOS abort happens. Returns whether
    the guard was applied.

    A no-op once mpi4py has been imported, and harmless when it is absent.
    """
    if launched_by_mpiexec(env):
        return False
    try:
        import mpi4py
    except ImportError:
        return False
    mpi4py.rc.finalize = False
    return True


def mpi_is_live(MPI):
    """Whether MPI routines may be called on this ``mpi4py.MPI`` at all.

    ``MPI_Initialized`` and ``MPI_Finalized`` are the only two routines the
    standard permits before ``MPI_Init`` and after ``MPI_Finalize``. Calling any
    other one in that state is erroneous, and MPICH and Microsoft MPI both handle
    it by printing

        Attempting to use an MPI routine before initializing MPI

    and killing the process. That is *not* a Python exception -- a ``try/except``
    around the call cannot make it survivable -- so the question has to be asked
    first, which is what this is for.

    mpi4py being imported does not answer it. ``MPI4PY_RC_INITIALIZE=0`` (or
    ``mpi4py.rc.initialize = False``) loads the library and deliberately skips the
    init, so ``'mpi4py.MPI' in sys.modules`` can be true with MPI never opened.
    CUFLynx's release build sets exactly that while PyInstaller analyses the
    bundle -- PyInstaller imports every collected package in one isolated child to
    scan for DLLs, mpi4py.futures comes first and loads MPI uninitialised, and the
    child then died importing ``libcuflynx.solver_wrappers``, whose chain reaches
    ``PrimitiveParsers``' module-scope ``rank = mpi_utils.rank()``.
    """
    try:
        return bool(MPI.Is_initialized()) and not bool(MPI.Is_finalized())
    except Exception:
        return False


def _comm_or_none():
    """``MPI.COMM_WORLD`` if MPI is already in play, else None.

    Deliberately does not *cause* an import: it uses mpi4py only when a launcher
    started this process, or when something else has already imported it. Having
    been imported is not enough on its own -- see :func:`mpi_is_live` -- so the
    communicator is only handed back once MPI is confirmed open.
    """
    import sys

    launched = launched_by_mpiexec()
    if not launched and 'mpi4py.MPI' not in sys.modules:
        return None
    try:
        from mpi4py import MPI
    except Exception:
        return None
    # Imported is not open. A bare process whose MPI was never initialised really
    # is rank 0 of 1, so answering serially is right. A rank of a real job is not:
    # N ranks all believing they are rank 0 would overwrite each other's output,
    # so there the MPI error is left to stand rather than papered over.
    if not launched and not mpi_is_live(MPI):
        return None
    return MPI.COMM_WORLD


def rank():
    """This process's MPI rank, or 0 when it is not part of an MPI job."""
    comm = _comm_or_none()
    if comm is None:
        return 0
    try:
        return comm.Get_rank()
    except Exception:
        return 0


def size():
    """The number of ranks, or 1 when this is not part of an MPI job."""
    comm = _comm_or_none()
    if comm is None:
        return 1
    try:
        return comm.Get_size()
    except Exception:
        return 1


def is_root():
    """Whether this process should do the work exactly one rank should do."""
    return rank() == 0


def mpi_available():
    """Whether mpi4py can be imported at all.

    Answers "is the library installed", which is what the callers using this
    flag mean; it does not initialise MPI to find out.
    """
    import importlib.util

    return importlib.util.find_spec('mpi4py') is not None


#: What to say when real MPI is needed and mpi4py is not installed.
#:
#: mpi4py is an optional extra (#435): it is about 5 MB, but it needs a working MPI
#: toolchain present at *install* time, which is the commonest pip failure on
#: macOS and Windows -- and a serial calibration needs none of it. The cost of
#: that choice is this message: a multi-rank run must say which extra to install
#: rather than surfacing a bare ``ModuleNotFoundError: No module named 'mpi4py'``
#: from inside each rank, which says nothing about how to fix it.
MPI4PY_MISSING_MESSAGE = (
    'This run needs real MPI, but mpi4py is not installed. mpi4py is an optional '
    'extra because it requires an MPI toolchain (libopenmpi-dev / mpich) at install '
    'time, and a serial run needs none of it. Install it with:\n'
    '    pip install "libcuflynx[mpi]"\n'
    'and make sure an MPI toolchain is present first (Ubuntu: apt install '
    'libopenmpi-dev; macOS: brew install open-mpi). To run serially instead, launch '
    'without mpiexec -- one rank needs no MPI at all.')


def require_mpi4py():
    """Raise with the install command when real MPI is needed and mpi4py is absent.

    Called by :func:`get_MPI` on the one path that cannot fall back to the serial
    stub: a process an MPI launcher started, which really is one of several ranks
    and really does have to talk to the others.
    """
    if not mpi_available():
        raise ImportError(MPI4PY_MISSING_MESSAGE)


#: Where a launcher says how many ranks it started: MPICH/Hydra (PMI1/2), Open MPI, PMIx, and
#: Hydra's per-node count. Slurm's are read only under srun (see :func:`launched_size`).
LAUNCHER_SIZE_ENV_VARS = ('PMI_SIZE', 'OMPI_COMM_WORLD_SIZE', 'PMIX_SIZE', 'MPI_LOCALNRANKS')
#: SLURM_STEP_ID of a batch script's or extern step, which srun did not start
_SLURM_NON_SRUN_STEPS = ('batch', 'extern', '4294967291', '4294967292')


def launched_size(env=None):
    """The most ranks the launcher says it started, or None when it says nothing.

    Slurm's count is read only under srun (SLURM_STEP_ID set): sbatch sets SLURM_NTASKS for
    the whole allocation, and a batch script may run a serial python in it."""
    source = os.environ if env is None else env
    sizes = [source[var] for var in LAUNCHER_SIZE_ENV_VARS if var in source]
    if source.get('SLURM_STEP_ID', 'batch') not in _SLURM_NON_SRUN_STEPS:
        sizes.append(source.get('SLURM_STEP_NUM_TASKS', source.get('SLURM_NTASKS')))
    sizes = [int(s) for s in sizes if s is not None and s.strip().isdigit()]
    return max(sizes) if sizes else None


def refuse_lone_singleton(comm, env=None):
    """Raise when a launcher started several ranks but ``comm`` holds only this one.

    That is what an mpiexec from one MPI implementation does to an mpi4py built against
    another: every process comes up as a singleton, rank 0 of 1, and N copies of the run work
    as root at once in the same output directories."""
    started = launched_size(env)
    if started is None or started <= 1 or comm.Get_size() != 1:
        return
    raise RuntimeError(
        'The MPI launcher started %d ranks, but this process sees MPI.COMM_WORLD of size 1: '
        'mpiexec and mpi4py come from different MPI implementations, so every process came '
        'up alone as rank 0 and would run the whole job. Use the mpiexec of the MPI mpi4py '
        'uses (python -c "from mpi4py import MPI; print(MPI.Get_library_version())"; '
        'mpi4py.get_config() is empty for a binary wheel), or run on one core.' % started)


def run_on_root(comm, fn):
    """``fn()`` on rank 0; its result, or the exception it raised, on every rank.

    A collective that follows rank-0-only work must not be reached by some ranks only: if
    rank 0 raised, the others would wait for it forever. Here every rank leaves through the
    same bcast, and every rank re-raises rank 0's exception."""
    outcome = None
    if comm.Get_rank() == 0:
        try:
            outcome = ('ok', fn())
        except BaseException as exc:  # noqa: B902 - re-raised on every rank below
            outcome = ('error', exc)
    outcome = comm.bcast(outcome, root=0)
    if outcome[0] == 'error':
        raise outcome[1]
    return outcome[1]


# ---------------------------------------------------------------------------
# One rank, no MPI
# ---------------------------------------------------------------------------
class _SerialRequest(object):
    """Stand-in for ``MPI.Request``.

    Only ``Waitall`` is used, and only on the list of non-blocking sends this
    rank issued to *other* ranks. At one rank that list is always empty -- the
    loop that fills it is ``for other in range(num_procs): if other != rank``,
    which has no iterations. A non-empty list here would mean the caller sent a
    message with nobody to send it to, so it is an error rather than a no-op.
    """

    @staticmethod
    def Waitall(requests):
        if requests:
            raise RuntimeError(
                'serial MPI stub: Waitall got %d pending request(s); at one rank '
                'nothing can have been sent' % len(requests))


class _SerialComm(object):
    """``MPI.COMM_WORLD`` for a process that is the whole job.

    Every collective has a trivial one-rank definition: a broadcast from
    yourself leaves the buffer alone, a gather of your own value is a list of
    one, a scatter to yourself is a copy. Implemented rather than skipped
    because circulatory_autogen calls them unconditionally -- guarding every
    call site on ``size > 1`` would be a far larger and more error-prone change
    than defining the one-rank case once, here.
    """

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def Abort(self, errorcode=1):
        """Kill the job, as ``MPI_Abort`` does -- here the job is this process.

        The run scripts call ``comm.Abort()`` from their top-level exception
        handler. Real ``MPI_Abort`` never returns, so the handler that follows it
        is written as unreachable; a stub that merely returned would fall through
        and let a failed serial run exit 0. Raising ``SystemExit`` keeps both
        properties: the call does not return, and the exit status is non-zero.
        """
        raise SystemExit(errorcode)

    def Barrier(self):
        return None

    def barrier(self):
        return None

    def bcast(self, obj, root=0):
        return obj

    def Bcast(self, buf, root=0):
        # The root is this process, so the buffer already holds the value.
        return None

    def gather(self, obj, root=0):
        return [obj]

    def allgather(self, obj):
        return [obj]

    def Gatherv(self, sendbuf, recvbuf, root=0):
        """``Gatherv(send, [recv, counts, displs, datatype], root)``."""
        _copy_into(_buffer_of(recvbuf), _buffer_of(sendbuf))
        return None

    def Scatterv(self, sendbuf, recvbuf, root=0):
        """``Scatterv([send, counts, displs, datatype], recv, root)``."""
        _copy_into(_buffer_of(recvbuf), _buffer_of(sendbuf))
        return None

    def Allreduce(self, sendbuf, recvbuf, op=None):
        # Reducing one value over one rank is that value.
        _copy_into(_buffer_of(recvbuf), _buffer_of(sendbuf))
        return None

    def iprobe(self, source=None, tag=None):
        # Nobody else exists, so there is never a message waiting.
        return False

    def recv(self, source=None, tag=None):
        raise RuntimeError(
            'serial MPI stub: recv() with one rank would block forever; the '
            'caller should have found nothing to receive')

    def isend(self, obj, dest=None, tag=None):
        raise RuntimeError(
            'serial MPI stub: isend() to rank %r with one rank has no '
            'destination' % (dest,))


def _buffer_of(spec):
    """The array out of a bare buffer or an ``[buf, counts, displs, dtype]`` spec."""
    if isinstance(spec, (list, tuple)):
        return spec[0]
    return spec


def _copy_into(dest, src):
    """``dest[:] = src``, flattened, tolerating the shape differences CA relies on.

    The send and receive buffers of a one-rank Scatterv/Gatherv hold the same
    values but need not have the same shape -- circulatory_autogen scatters a
    flat population into a ``(n, num_params)`` receive buffer, for instance.
    """
    import numpy as np

    dest_arr = np.asarray(dest)
    src_flat = np.asarray(src).reshape(-1)
    n = min(dest_arr.size, src_flat.size)
    dest_arr.reshape(-1)[:n] = src_flat[:n]


class _SerialMPI(object):
    """``mpi4py.MPI`` for a process that is the whole job.

    The datatype and operation constants exist only so call sites that name them
    keep working; the one-rank collectives above never inspect them.
    """

    COMM_WORLD = _SerialComm()
    Request = _SerialRequest

    @staticmethod
    def Finalize():
        """No-op: nothing was initialised, so there is nothing to finalise.

        The run scripts end with ``MPI.Finalize()``. Without this the stub raised
        ``AttributeError`` *after* the work had completed successfully, so a
        one-rank ``cuflynx-param-id`` printed a traceback over a finished run.
        """
        return None

    DOUBLE = 'double'
    FLOAT = 'float'
    INT = 'int'
    LONG = 'long'
    BOOL = 'bool'
    C_BOOL = 'bool'

    SUM = 'sum'
    MIN = 'min'
    MAX = 'max'
    PROD = 'prod'
    LAND = 'land'
    LOR = 'lor'

    ANY_SOURCE = -1
    ANY_TAG = -1


def get_MPI(env=None):
    """The ``MPI`` module to use: the real one under a launcher, else the stub.

    Import this instead of ``from mpi4py import MPI`` in modules that run
    collectives. When no launcher started the process, nothing here imports
    mpi4py, so MPI is never initialised and there is no ``MPI_Finalize`` to
    abort in.

    mpi4py already being imported *and initialised* means MPI is open regardless,
    so the real module is handed back -- a stub would then be the odd one out.
    Imported but never initialised is a third state (``MPI4PY_RC_INITIALIZE=0``),
    and there the real module is the wrong answer: the first collective would kill
    the process, where the stub gives the one-rank result correctly.

    Under a launcher with mpi4py missing there is no honest fallback -- the stub
    would answer "rank 0 of 1" in every one of N ranks, and N duplicate runs
    silently overwriting each other's output is worse than a failure. So that
    case raises :data:`MPI4PY_MISSING_MESSAGE`, which names the extra to install.
    This is the single place the three ``mpiexec`` runners (param id, sensitivity
    analysis, emulator training) reach MPI, so guarding it here covers all of
    them without touching a shell script. For the same reason it refuses a launch whose ranks
    each came up alone (:func:`refuse_lone_singleton`).
    """
    import sys

    if launched_by_mpiexec(env):
        require_mpi4py()
        from mpi4py import MPI
        if mpi_is_live(MPI):
            refuse_lone_singleton(MPI.COMM_WORLD, env)
        return MPI
    if 'mpi4py.MPI' in sys.modules and mpi_is_live(sys.modules['mpi4py.MPI']):
        return sys.modules['mpi4py.MPI']
    return _SerialMPI
