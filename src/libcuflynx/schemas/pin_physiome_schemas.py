"""Pin a physiome_schemas version: copy a checkout's schemas into libcuflynx and record its tag.

Run from a libcuflynx source checkout, with a physiome_schemas checkout at the tag to pin::

    git -C ../physiome_schemas checkout v0.2.0
    python -m libcuflynx.schemas.pin_physiome_schemas ../physiome_schemas

It replaces ``src/libcuflynx/schemas/physiome_schemas/*.schema.json`` with the checkout's
``schemas/*.schema.json`` and writes the tag and commit to its ``pin.json``. The checkout's
HEAD must carry a ``v*`` tag and its ``schemas/`` must have no uncommitted changes.
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

from libcuflynx.schemas import PHYSIOME_SCHEMAS_DIR, PHYSIOME_SCHEMAS_PIN, source_schemas_dir


class PinError(ValueError):
    """A checkout that cannot be pinned."""


def _git(checkout, *args):
    result = subprocess.run(['git', *args], cwd=checkout, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def checkout_version(checkout):
    """``{"tag": ..., "commit": ...}`` of a physiome_schemas checkout's HEAD."""
    checkout = pathlib.Path(checkout)
    if not (checkout / 'schemas').is_dir():
        raise PinError(f'{checkout} has no schemas/ directory: is it a physiome_schemas '
                       f'checkout?')
    commit = _git(checkout, 'rev-parse', 'HEAD')
    if not commit:
        raise PinError(f'{checkout} is not a git checkout.')
    tags = (_git(checkout, 'tag', '--points-at', 'HEAD', '--list', 'v*') or '').split()
    if not tags:
        raise PinError(f'{checkout} HEAD ({commit[:12]}) has no v* tag: pin a released '
                       f'version, never a branch.')
    if _git(checkout, 'status', '--porcelain', '--', 'schemas'):
        raise PinError(f'{checkout}/schemas has uncommitted changes.')
    return {'tag': sorted(tags)[-1], 'commit': commit}


def pin(checkout, target):
    """Copy ``checkout``'s schemas into ``target`` (the vendored directory), replacing the
    schemas there, and write its pin file. Returns the version pinned."""
    version = checkout_version(checkout)
    target = pathlib.Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob('*.schema.json'):
        old.unlink()
    for new in sorted((pathlib.Path(checkout) / 'schemas').glob('*.schema.json')):
        shutil.copyfile(new, target / new.name)
    (target / PHYSIOME_SCHEMAS_PIN).write_text(json.dumps(version, indent=2) + '\n',
                                               encoding='utf-8')
    return version


def main(argv=None):
    parser = argparse.ArgumentParser(description='Copy a physiome_schemas checkout\'s schemas '
                                                 'into libcuflynx and pin its tag.')
    parser.add_argument('checkout', help='a physiome_schemas checkout at the tag to pin')
    args = parser.parse_args(argv)
    here = source_schemas_dir()
    if here is None:
        print('libcuflynx is not imported from a source checkout; run from one with its src '
              'on PYTHONPATH.')
        return 2
    try:
        version = pin(args.checkout, os.path.join(here, PHYSIOME_SCHEMAS_DIR))
    except PinError as exc:
        print(exc)
        return 1
    print(f'pinned physiome_schemas {version["tag"]} ({version["commit"]}) in '
          f'{os.path.join(here, PHYSIOME_SCHEMAS_DIR)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
