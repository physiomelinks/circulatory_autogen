'''Module libraries downloaded as release archives, checked and kept in the user cache.

A downloaded library is named by a **release**: ``{"url": ..., "sha256": ...}``, the archive
(``.tar.gz`` or ``.zip``) and the sha256 of its bytes. ``module_library_dirs`` takes a
release wherever it takes a directory; the first use downloads it, checks the sha256 and
unpacks it into ``<cache>/lib/<first 12 hex digits of the sha256>/``, without the archive's
top directory, and later uses read that folder without a network. ``cuflynx-modules fetch`` does the download ahead of time, for a machine
that runs offline (an HPC compute node).

libcuflynx pins one physiome-modules release (``module_library_pin.json`` beside this file;
:func:`pinned_release`). Its archive holds one top directory with ``modules/`` and
``physiome_modules_release.json``, which lists every file's sha256 and the libcuflynx the
library needs; both are checked when it is unpacked.

The cache is ``$CUFLYNX_CACHE_DIR`` if set, else the platform's user cache directory
(``$XDG_CACHE_HOME`` or ``~/.cache`` on Linux, ``~/Library/Caches`` on macOS,
``%LOCALAPPDATA%`` on Windows) under ``libcuflynx``. A release is unpacked into a temporary
folder and renamed into place, so ranks or processes fetching it at once never see half of
one.

The cache's paths are kept short because Windows refuses a path over 259 characters unless
long paths are turned on (off by default): under ``C:\\Users\\<20 characters>\\AppData\\Local``
the longest file of physiome-modules v2026.12.2 comes to 258.
'''

import atexit
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import warnings
import zipfile

from libcuflynx.errors import CAInputError
from libcuflynx.utilities.package_resources import package_data_file

PIN_FILE = 'module_library_pin.json'
RELEASE_FILE = 'physiome_modules_release.json'
CACHE_ENV = 'CUFLYNX_CACHE_DIR'
RELEASE_KEYS = ('url', 'sha256')
#: the folder of the cache that holds the releases, and the sha256 digits naming a release's
CACHE_FOLDER = 'lib'
SHA_DIGITS = 12
#: the folder the cache moved to in this process because its usual one could not be written
_PRIVATE_CACHE = []


class LibraryDownloadError(CAInputError):
    '''A release could not be downloaded (no network, or the url cannot be reached).'''


class PinnedLibraryUnavailableWarning(UserWarning):
    '''The pinned release is neither cached nor downloadable, and the model goes on without it.'''


def is_release(entry):
    '''Whether a ``module_library_dirs`` entry is a release (a dict) rather than a directory.'''
    return isinstance(entry, dict)


def check_release(release, where='module_library_dirs'):
    '''The release, with its sha256 lower-cased; refuses one without a url and a sha256.'''
    if not is_release(release) or set(release) - {'url', 'sha256', 'tag'} \
            or not all(isinstance(release.get(k), str) and release[k] for k in RELEASE_KEYS):
        raise CAInputError(f'{where}: a downloaded library is {{"url": ..., "sha256": ...}} '
                           f'(and optionally "tag"); got {release!r}')
    sha = release['sha256'].strip().lower()
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise CAInputError(f'{where}: sha256 {release["sha256"]!r} is not 64 hex digits')
    return dict(release, sha256=sha)


def read_pin():
    '''``module_library_pin.json``: the repository, tag, asset url and sha256 libcuflynx pins.'''
    return json.loads(package_data_file('libcuflynx.utilities', PIN_FILE).read_text())


def pinned_release():
    '''The physiome-modules release libcuflynx pins, as a release dict, or None while the pin
    names no tag.'''
    pin = read_pin()
    if not pin.get('tag'):
        return None
    return check_release({'url': pin['url'], 'sha256': pin['sha256'], 'tag': pin['tag']},
                         where=PIN_FILE)


def pinned_library_dir(optional=False):
    '''The modules folder of the pinned release, downloading it on first use, or None while
    libcuflynx pins none. With ``optional`` (the user gave a library of their own), a release
    that cannot be downloaded is a warning and None, not an error.'''
    pinned = pinned_release()
    if pinned is None:
        return None
    try:
        return library_dir(pinned)
    except LibraryDownloadError as exc:
        if not optional:
            raise
        warnings.warn(f'{exc}; going on with the module libraries given, without the pinned '
                      f'release', PinnedLibraryUnavailableWarning, stacklevel=2)
        return None


def cache_dir():
    '''The folder downloaded libraries are kept in.'''
    if _PRIVATE_CACHE:
        return _PRIVATE_CACHE[0]
    if os.environ.get(CACHE_ENV):
        root = os.environ[CACHE_ENV]
    elif sys.platform == 'win32':
        root = os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'libcuflynx')
    elif sys.platform == 'darwin':
        root = os.path.expanduser('~/Library/Caches/libcuflynx')
    else:
        root = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'),
                            'libcuflynx')
    return os.path.join(root, CACHE_FOLDER)


def _unpacked_dir(release):
    return os.path.join(cache_dir(), release['sha256'][:SHA_DIGITS])


def library_root(release):
    '''The unpacked release's top directory (the folder holding ``modules/``), or None when it
    is not downloaded.'''
    unpacked = _unpacked_dir(check_release(release))
    return unpacked if os.path.isdir(unpacked) else None


def modules_dir(root):
    '''The folder of a library's modules: ``<root>/modules`` when there is one, else ``root``.'''
    modules = os.path.join(root, 'modules')
    return modules if os.path.isdir(modules) else root


def is_downloaded(release):
    return library_root(release) is not None


def library_dir(release, download=True):
    '''The modules folder of a release, downloading it first when ``download`` and it is not in
    the cache yet. Without ``download``, a release that is not cached is an error naming
    ``cuflynx-modules fetch``.'''
    release = check_release(release)
    root = library_root(release)
    if root is None:
        if not download:
            raise CAInputError(f'module library {release["url"]} is not downloaded: run '
                               f'`cuflynx-modules fetch` on a machine with network access')
        root = fetch(release)
    return modules_dir(root)


def resolve_library_entry(entry, base_dir, where='module_library_dirs'):
    '''One ``module_library_dirs`` entry as a local directory: a release is downloaded (once)
    and its modules folder returned; a path is taken relative to ``base_dir``.'''
    if is_release(entry):
        return library_dir(check_release(entry, where))
    from libcuflynx.utilities.paths import input_path
    return input_path(entry, base_dir)


def _download(url, dest):
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(dest, 'wb') as out:
            shutil.copyfileobj(response, out)
    except OSError as exc:
        raise LibraryDownloadError(f'could not download module library {url}: {exc}') from exc


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe_member(name, url):
    parts = name.replace('\\', '/').split('/')
    if name.startswith(('/', '\\')) or '..' in parts or ':' in parts[0]:
        raise CAInputError(f'module library {url} has a file outside its folder: {name}')


def _strip_top(names):
    '''The member names without the archive's one top directory, when every member is inside
    one; None for a member that is that directory itself.'''
    parts = [n.replace('\\', '/').strip('/').split('/', 1) for n in names]
    tops = {p[0] for p in parts}
    if len(tops) != 1 or not any(len(p) == 2 for p in parts):
        return list(names)
    return [p[1] if len(p) == 2 else None for p in parts]


def _unpack(archive, dest, url):
    '''Unpacks ``archive`` into ``dest`` without its one top directory, so the cache's paths
    stay short.'''
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            for info in infos:
                _safe_member(info.filename, url)
            for info, name in zip(infos, _strip_top([i.filename for i in infos])):
                if name:
                    info.filename = name
                    z.extract(info, dest)
        return
    try:
        tar = tarfile.open(archive, 'r:*')
    except tarfile.TarError as exc:
        raise CAInputError(f'module library {url} is not a .tar.gz or .zip archive') from exc
    with tar:
        members = tar.getmembers()
        for m in members:
            _safe_member(m.name, url)
            if not (m.isfile() or m.isdir()):
                raise CAInputError(f'module library {url} has a link or special file: {m.name}')
        kept = []
        for m, name in zip(members, _strip_top([m.name for m in members])):
            if name:
                m.name = name
                kept.append(m)
        tar.extractall(dest, members=kept)


def _check_release_file(root, url):
    '''Checks every file ``physiome_modules_release.json`` lists against its sha256, and warns
    when the library needs another libcuflynx.'''
    path = os.path.join(root, RELEASE_FILE)
    if not os.path.isfile(path):
        return
    with open(path) as f:
        release = json.load(f)
    for rel, sha in (release.get('sha256') or {}).items():
        file = os.path.join(root, *rel.split('/'))
        if not os.path.isfile(file) or _sha256(file) != sha:
            raise CAInputError(f'module library {url}: {rel} is missing or does not match '
                               f'its sha256 in {RELEASE_FILE}')
    needs = release.get('libcuflynx')
    if needs:
        _warn_unless_satisfied(needs, url)


def _warn_unless_satisfied(needs, url):
    try:
        from importlib.metadata import version
        from packaging.specifiers import SpecifierSet
        installed = version('libcuflynx')
        ok = SpecifierSet(needs).contains(installed, prereleases=True)
    except Exception:   # no packaging, no installed metadata, or an unreadable requirement
        return
    if not ok:
        warnings.warn(f'module library {url} needs libcuflynx {needs}; this is {installed}')


def fetch(release):
    '''Downloads a release into the cache (if it is not there), checks it and returns its
    top directory.'''
    release = check_release(release)
    root = library_root(release)
    if root is not None:
        return root
    work = _download_folder()
    try:
        archive = os.path.join(work, 'archive')
        _download(release['url'], archive)
        got = _sha256(archive)
        if got != release['sha256']:
            raise CAInputError(f'module library {release["url"]}: sha256 {got} does not match '
                               f'the {release["sha256"]} it is pinned to')
        unpacked = os.path.join(work, 'u')
        _unpack(archive, unpacked, release['url'])
        os.remove(archive)
        _check_release_file(unpacked, release['url'])
        try:
            os.rename(unpacked, _unpacked_dir(release))
        except OSError:
            if not os.path.isdir(_unpacked_dir(release)):   # not another process's copy
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return library_root(release)


def _download_folder():
    """A new folder in the cache to download into. When the cache cannot be written (a
    read-only home), the cache moves for the rest of the process to a folder private to it
    (``tempfile.mkdtemp``, mode 0700, removed at exit), with a warning."""
    try:
        os.makedirs(cache_dir(), exist_ok=True)
        # '.f' and 8 random characters, then 'u': no longer than the release's own folder
        return tempfile.mkdtemp(prefix='.f', dir=cache_dir())
    except OSError as e:
        if _PRIVATE_CACHE:
            raise
        unwritable, reason = cache_dir(), e.strerror or e
    private = tempfile.mkdtemp(prefix='libcuflynx-cache-')
    atexit.register(shutil.rmtree, private, True)
    _PRIVATE_CACHE.append(os.path.join(private, CACHE_FOLDER))
    os.mkdir(cache_dir())
    warnings.warn(f'cannot write the module library cache {unwritable} ({reason}): this run '
                  f'downloads into {private}, which is removed when it ends. Set {CACHE_ENV} to a '
                  'writable folder to keep downloads between runs.')
    return tempfile.mkdtemp(prefix='.f', dir=cache_dir())


def library_status(entry, base_dir=None):
    '''What a front end shows beside a ``module_library_dirs`` entry: ``{"source", "kind"
    ("release" or "dir"), "downloaded" (a release: whether it is in the cache; a dir: whether
    it exists), "path"}`` (``path`` is None for a release not yet downloaded).'''
    if is_release(entry):
        release = check_release(entry)
        root = library_root(release)
        return {'source': release['url'], 'kind': 'release', 'downloaded': root is not None,
                'path': modules_dir(root) if root else None}
    path = resolve_library_entry(entry, base_dir or os.getcwd())
    return {'source': str(entry), 'kind': 'dir', 'downloaded': os.path.isdir(path), 'path': path}
