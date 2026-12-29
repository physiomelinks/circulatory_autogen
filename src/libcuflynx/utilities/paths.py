"""Where libcuflynx reads user inputs from, and where it writes user outputs to.

Historically a dozen modules computed "the repo root" from their own location
(``os.path.join(os.path.dirname(__file__), '../../..')``) and hung ``resources/``,
``generated_models/``, ``param_id_output/`` and friends off it. That is correct only
while the code is being run out of a checkout. Once ``libcuflynx`` is installed, the
same expression resolves inside ``site-packages`` — which is a meaningless place to
look for a user's model inputs, and (worse) a writable one, so the mistake does not
even announce itself: it just scatters per-run artefacts through the installed
package (issue #431).

This module is the single answer to "which directory did you mean?", and it
distinguishes three questions that were previously conflated:

``package_dir()``
    The installed package itself. Read-only: package *data* lives here, nothing else.
``repo_root()``
    The circulatory_autogen checkout this source file lives in, or ``None`` when the
    package is installed rather than run from a checkout. Detected by markers on
    disk, never assumed.
``user_data_root()``
    The directory user inputs/outputs default under when the config names none: the
    checkout when there is one (so the developer workflow is unchanged), otherwise
    the process's current working directory. Overridable with ``$CUFLYNX_USER_DIR``.

Prefer a config-supplied path (``resources_dir``, ``generated_models_dir``,
``param_id_output_dir``, ``external_modules_dir``) over any of these. The defaults
here exist only for the case where the config supplies nothing.
"""

import os
import subprocess

__all__ = [
    'CUFLYNX_USER_DIR_ENV_VAR',
    'git_state',
    'package_dir',
    'repo_root',
    'user_data_root',
    'user_data_root_source',
    'missing_user_inputs_message',
    'default_resources_dir',
    'default_generated_models_dir',
    'default_param_id_output_dir',
    'default_sensitivity_outputs_dir',
    'default_user_inputs_dir',
    'default_module_config_user_dir',
    'default_funcs_user_dir',
]

# Set this to run against inputs/outputs somewhere other than the cwd without editing
# a config. It is the "explicit argument" escape hatch for a pip-installed run.
CUFLYNX_USER_DIR_ENV_VAR = 'CUFLYNX_USER_DIR'

# .../libcuflynx  (this file is .../libcuflynx/utilities/paths.py)
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# What has to be present next to a ``src/`` directory for it to be *this* project's
# checkout rather than an arbitrary directory that happens to sit above the package.
# Both must exist, so an install into ``<somewhere>/src/libcuflynx`` cannot be mistaken
# for a checkout.
_REPO_MARKERS = ('pyproject.toml', 'user_run_files')


def package_dir():
    """The installed ``libcuflynx`` package directory. For reading package data only."""
    return _PACKAGE_DIR


def git_state(path):
    """``{'commit', 'dirty'}`` of the git repository holding ``path``: its HEAD, and whether
    tracked files have changed. Both are None without a repository (or without git)."""
    unknown = {'commit': None, 'dirty': None}
    if not path or not os.path.isdir(path):
        return unknown
    try:
        commit = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, timeout=30)
        if commit.returncode != 0:
            return unknown
        status = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return unknown
    return {'commit': commit.stdout.strip(),
            'dirty': bool(status.stdout.strip()) if status.returncode == 0 else None}


def repo_root():
    """The circulatory_autogen checkout containing this source, or ``None``.

    ``None`` is the normal answer for a ``pip install libcuflynx``; a checkout (including
    an editable install, whose ``__file__`` still points into the working tree) answers
    with its root. Recomputed per call rather than cached at import so a test that
    relocates the tree is not answered from a stale value.
    """
    parent = os.path.dirname(_PACKAGE_DIR)
    if os.path.basename(parent) != 'src':
        return None
    candidate = os.path.dirname(parent)
    if all(os.path.exists(os.path.join(candidate, marker)) for marker in _REPO_MARKERS):
        return candidate
    return None


def user_data_root():
    """The directory user inputs/outputs default under. Never inside the package.

    ``$CUFLYNX_USER_DIR`` wins if set; then the checkout, if this is one; then the cwd.
    """
    override = os.environ.get(CUFLYNX_USER_DIR_ENV_VAR)
    if override:
        return os.path.abspath(os.path.expanduser(override))
    root = repo_root()
    if root is not None:
        return root
    return os.getcwd()


def user_data_root_source():
    """How :func:`user_data_root` chose its directory, as a phrase for a message."""
    if os.environ.get(CUFLYNX_USER_DIR_ENV_VAR):
        return f'${CUFLYNX_USER_DIR_ENV_VAR}'
    if repo_root() is not None:
        return 'the circulatory_autogen checkout libcuflynx runs from'
    return 'the current directory'


def missing_user_inputs_message(path):
    """One line for a default ``user_inputs.yaml`` that is not there: the user directory, how it
    was chosen, and the three ways to give a configuration."""
    return (f'No user_inputs.yaml at {path}. The user directory is {user_data_root()} '
            f'({user_data_root_source()}). Create user_run_files/user_inputs.yaml there, set '
            f'{CUFLYNX_USER_DIR_ENV_VAR} to the directory that holds one, or name a file with '
            f'--user-inputs PATH (from Python, pass inp_data_dict).')


def default_resources_dir():
    """Default ``resources_dir`` — model inputs, and where the dated run config is archived."""
    return os.path.join(user_data_root(), 'resources')


def default_generated_models_dir():
    """Default ``generated_models_dir`` — generation output."""
    return os.path.join(user_data_root(), 'generated_models')


def default_param_id_output_dir():
    """Default ``param_id_output_dir`` — calibration output."""
    return os.path.join(user_data_root(), 'param_id_output')


def default_sensitivity_outputs_dir():
    """Default parent of the per-model ``sa_options['output_dir']``."""
    return os.path.join(user_data_root(), 'sensitivity_outputs')


def default_user_inputs_dir():
    """Where ``user_inputs.yaml`` is looked for when no path override is given."""
    return os.path.join(user_data_root(), 'user_run_files')


def default_module_config_user_dir():
    """The user's own CellML modules, read beside the module library (physiome-modules).

    Callers must tolerate it not existing — usually it will not, and anything that writes into
    it has to create it first (see ``libcuflynx.scripts.generate_modules_files``).
    """
    return os.path.join(user_data_root(), 'module_config_user')


def default_funcs_user_dir():
    """The ``funcs_user/`` directory of user cost/operation/modifier funcs.

    Purely a user extension point: the built-in cost/operation/modifier funcs moved
    into ``libcuflynx.funcs`` (#433, done), and a user's own go in a file named by
    ``cost_funcs_external_path`` / ``operation_funcs_external_path`` /
    ``modifier_funcs_external_path``. Also the default location of an
    ``external_model_path`` (``funcs_user/{file_prefix}_model.py``). Callers must
    tolerate it not existing.
    """
    return os.path.join(user_data_root(), 'funcs_user')


def forward_slashes(relative, sep=os.sep):
    """A relative path as a file written for other systems holds it: with ``/``, which
    Windows reads too."""
    return relative.replace(sep, '/') if sep != '/' else relative


def portable_name(relative, base_dir):
    """A relative name read from a file, with ``/``. On Windows ``\\`` is a separator. Elsewhere
    it is read as ``/`` only when the name as written is not found under ``base_dir``, as
    ``\\`` is a legal character in a file name there (a name libcuflynx 0.9.3 or earlier wrote
    on Windows)."""
    relative = forward_slashes(relative, os.sep)
    if '\\' in relative and not os.path.lexists(os.path.join(base_dir, relative)):
        return relative.replace('\\', '/')
    return relative


def input_path(value, base_dir):
    """A path an input file names, relative to ``base_dir`` unless absolute; a relative name
    written on Windows is read as :func:`portable_name` reads it."""
    path = os.path.expanduser(str(value).strip())
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, portable_name(path, base_dir)))
