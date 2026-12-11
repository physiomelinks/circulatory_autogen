"""``cuflynx-modules``: the module libraries a study downloads, fetched ahead of use.

    cuflynx-modules fetch                      # the physiome-modules release libcuflynx pins
    cuflynx-modules fetch --config user_inputs.yaml   # and every release its module_library_dirs names
    cuflynx-modules fetch --url URL --sha256 HASH
    cuflynx-modules status [--config FILE]    # each library, whether it is downloaded, and where
    cuflynx-modules system-model NAME [--into DIR] [--library-dir DIR] [--force]
                                               # copy a library system model into resources

``--config`` takes a user_inputs yaml or a calibration workflow JSON: either one's
``module_library_dirs``. Generation downloads a library on first use anyway; fetch first on a
machine whose runs have no network (an HPC compute node shares the login node's cache).

``system-model`` copies system model NAME (``system_models/<category>/NAME/``) of the pinned
release, or of the library checkout ``--library-dir``, into ``--into`` (default: the user
directory's ``resources/``) as ``NAME_module_array.json``, ``NAME_parameters.json`` and, when it
has them, ``NAME_params_for_id.json`` and ``NAME_obs_data.json``. It overwrites nothing without
``--force``.
"""

import argparse
import json
import os
import sys

import yaml

from libcuflynx.errors import CAInputError
from libcuflynx.utilities import library_download
from libcuflynx.utilities.paths import user_data_root
from libcuflynx.utilities.system_models import copy_system_model


def _entries(args):
    '''(entries, base_dir): the libraries the arguments name, the pinned one first.'''
    entries = []
    if args.url or args.sha256:
        if not (args.url and args.sha256):
            raise CAInputError('--url and --sha256 go together')
        entries.append({'url': args.url, 'sha256': args.sha256})
    elif not args.config:
        pinned = library_download.pinned_release()
        if pinned is None:
            raise CAInputError(f'this libcuflynx pins no module library release yet '
                               f'({library_download.PIN_FILE}); name one with --url and --sha256')
        entries.append(pinned)
    base_dir = os.getcwd()
    if args.config:
        with open(args.config) as f:
            raw = json.load(f) if args.config.endswith('.json') else yaml.safe_load(f)
        dirs = (raw or {}).get('module_library_dirs') or []
        entries += dirs if isinstance(dirs, list) else [dirs]
        base_dir = os.path.dirname(os.path.abspath(args.config))
    return entries, base_dir


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='cuflynx-modules', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['fetch', 'status', 'system-model'])
    parser.add_argument('name', nargs='?', help='system-model: the system model to copy')
    parser.add_argument('--into', help='system-model: the resources directory to copy into '
                                       '(default: the user directory\'s resources/)')
    parser.add_argument('--library-dir', help='system-model: a library checkout (the folder '
                                              'holding system_models/) in place of the pinned '
                                              'release')
    parser.add_argument('--force', action='store_true',
                        help='system-model: replace files that are already there')
    parser.add_argument('--config', help='a user_inputs yaml or calibration workflow JSON')
    parser.add_argument('--url', help='a release archive to fetch (with --sha256)')
    parser.add_argument('--sha256', help="the archive's sha256")
    args = parser.parse_args(argv)
    if args.command == 'system-model':
        return _system_model(parser, args)
    try:
        entries, base_dir = _entries(args)
        for entry in entries:
            if args.command == 'fetch' and library_download.is_release(entry):
                library_download.library_dir(entry)
            status = library_download.library_status(entry, base_dir)
            state = 'downloaded' if status['downloaded'] else (
                'not downloaded' if status['kind'] == 'release' else 'missing')
            print(f"{status['source']}: {state}" + (f" ({status['path']})" if status['path'] else ''))
    except CAInputError as exc:
        print(f'cuflynx-modules: {exc}', file=sys.stderr)
        return 2
    return 0


def _system_model(parser, args):
    if not args.name:
        parser.error('system-model needs the name of a system model')
    into = args.into or os.path.join(user_data_root(), 'resources')
    try:
        written = copy_system_model(args.name, into, args.library_dir, force=args.force)
    except FileExistsError as exc:
        print(f'cuflynx-modules: would overwrite {exc}; pass --force to replace them',
              file=sys.stderr)
        return 1
    except CAInputError as exc:
        print(f'cuflynx-modules: {exc}', file=sys.stderr)
        return 2
    print('Wrote:\n' + '\n'.join(f'    {path}' for path in written))
    return 0


if __name__ == '__main__':
    sys.exit(main())
