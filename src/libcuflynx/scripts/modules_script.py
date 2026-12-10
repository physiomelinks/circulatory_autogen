"""``cuflynx-modules``: the module libraries a study downloads, fetched ahead of use.

    cuflynx-modules fetch                      # the physiome-modules release libcuflynx pins
    cuflynx-modules fetch --config user_inputs.yaml   # and every release its module_library_dirs names
    cuflynx-modules fetch --url URL --sha256 HASH
    cuflynx-modules status [--config FILE]    # each library, whether it is downloaded, and where

``--config`` takes a user_inputs yaml or a calibration workflow JSON: either one's
``module_library_dirs``. Generation downloads a library on first use anyway; fetch first on a
machine whose runs have no network (an HPC compute node shares the login node's cache).
"""

import argparse
import json
import os
import sys

import yaml

from libcuflynx.errors import CAInputError
from libcuflynx.utilities import library_download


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
    parser.add_argument('command', choices=['fetch', 'status'])
    parser.add_argument('--config', help='a user_inputs yaml or calibration workflow JSON')
    parser.add_argument('--url', help='a release archive to fetch (with --sha256)')
    parser.add_argument('--sha256', help="the archive's sha256")
    args = parser.parse_args(argv)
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


if __name__ == '__main__':
    sys.exit(main())
