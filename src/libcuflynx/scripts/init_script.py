"""``cuflynx-init``: write a starter study into a directory.

The package ships no user inputs of its own, so after ``pip install libcuflynx`` there is
nothing for ``cuflynx-generate`` to read. This writes ``user_run_files/user_inputs.yaml`` and,
into ``resources/``, the 3compartment system model of the pinned module library release (module
array, parameters, params_for_id, obs_data; ``utilities/system_models.py``), from which every
stage command then runs unchanged.

Existing files are never overwritten unless ``--force`` is given.
"""
import argparse
import os
import shutil
import sys

from libcuflynx.errors import CAInputError
from libcuflynx.utilities.package_resources import package_data_file
from libcuflynx.utilities.paths import CUFLYNX_USER_DIR_ENV_VAR, user_data_root
from libcuflynx.utilities.system_models import pinned_library_root, system_model_files

#: The system model of the pinned library the starter runs.
STARTER_MODEL = '3compartment'
#: The starter's user inputs: the package's ``scripts/starter/user_inputs.yaml``.
USER_INPUTS = os.path.join('user_run_files', 'user_inputs.yaml')


def write_starter(directory, force=False, library_root=None):
    """Write the starter files under *directory*: the user inputs, and the 3compartment system
    model of the library at *library_root* (default: the pinned release) into ``resources/``.
    Return the paths written.

    Raises ``FileExistsError`` naming every file that is already there, before writing any,
    unless *force*.
    """
    directory = os.path.abspath(directory)
    yaml_path = os.path.join(directory, USER_INPUTS)
    copies = [(src, os.path.join(directory, 'resources', name)) for src, name in
              system_model_files(STARTER_MODEL, library_root or pinned_library_root())]
    existing = [path for path in [yaml_path] + [dest for _, dest in copies]
                if os.path.exists(path)]
    if existing and not force:
        raise FileExistsError(
            'cuflynx-init would overwrite ' + ', '.join(existing) + '. Choose another '
            'directory, or pass --force to replace them.')
    os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
    with open(yaml_path, 'wb') as f:
        f.write(package_data_file('libcuflynx.scripts', 'starter', 'user_inputs.yaml').read_bytes())
    os.makedirs(os.path.join(directory, 'resources'), exist_ok=True)
    for src, dest in copies:
        shutil.copyfile(src, dest)
    return [yaml_path] + [dest for _, dest in copies]


def next_steps(directory):
    """What to run after writing the starter into *directory*."""
    directory = os.path.abspath(directory)
    lines = []
    if os.path.abspath(user_data_root()) != directory:
        lines += [f'The user directory is {user_data_root()} here; point it at the study first:',
                  f'    export {CUFLYNX_USER_DIR_ENV_VAR}={directory}']
    elif os.path.abspath(os.getcwd()) != directory:
        lines += [f'    cd {directory}']
    lines += ['    cuflynx-generate                # generate the 3compartment model',
              '    mpiexec -n 2 cuflynx-param-id   # generate, then calibrate it',
              f'Edit {os.path.join(directory, "user_run_files", "user_inputs.yaml")} to change '
              'the model, solver or calibration.']
    return '\n'.join(lines)


def main(argv=None):
    """Entry point for the ``cuflynx-init`` command."""
    parser = argparse.ArgumentParser(
        description='Write a starter study: user_run_files/user_inputs.yaml and the '
                    '3compartment model\'s resources, ready for cuflynx-generate and '
                    'cuflynx-param-id.')
    parser.add_argument('directory', nargs='?', default='.',
                        help='where to write the study (default: the current directory)')
    parser.add_argument('--force', action='store_true',
                        help='replace starter files that are already there')
    args = parser.parse_args(argv)
    try:
        written = write_starter(args.directory, force=args.force)
    except (FileExistsError, CAInputError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1
    print('Wrote:\n' + '\n'.join(f'    {path}' for path in written))
    print('Next:\n' + next_steps(args.directory))
    return 0


if __name__ == '__main__':
    sys.exit(main())
