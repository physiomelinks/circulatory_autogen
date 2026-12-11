'''A module library's system models, copied into a study's resources directory.

physiome-modules keeps complete models under ``system_models/<category>/<name>/``: the module
array ``<name>_module_array.json``, its parameters ``parameterisations/default/default_parameters.json``,
and, when the model has them, ``<name>_params_for_id.json`` and ``<name>_obs_data.json``.
:func:`copy_system_model` writes them into a resources directory under the names libcuflynx
reads (``<name>_parameters.json`` for the parameters), so ``file_prefix: <name>`` and
``input_param_file: <name>_parameters.json`` run them. ``cuflynx-init`` uses it for the
3compartment starter, and ``cuflynx-modules system-model`` for any other.
'''

import glob
import os
import shutil

from libcuflynx.errors import CAInputError
from libcuflynx.utilities import library_download

SYSTEM_MODELS = 'system_models'
DEFAULT_PARAMETERS = os.path.join('parameterisations', 'default', 'default_parameters.json')


def pinned_library_root():
    '''The top directory of the pinned physiome-modules release (the folder holding
    ``modules/`` and ``system_models/``), downloading it on first use.'''
    pinned = library_download.pinned_release()
    if pinned is None:
        raise CAInputError(f'this libcuflynx pins no module library release '
                           f'({library_download.PIN_FILE}): name a library directory')
    library_download.library_dir(pinned)
    return library_download.library_root(pinned)


def system_model_dir(name, library_root):
    '''The directory of system model *name* in the library at *library_root*.'''
    found = glob.glob(os.path.join(glob.escape(library_root), SYSTEM_MODELS, '*', name))
    if len(found) != 1:
        known = sorted(os.path.basename(p) for p in
                       glob.glob(os.path.join(glob.escape(library_root), SYSTEM_MODELS, '*', '*'))
                       if os.path.isdir(p))
        raise CAInputError(f'{library_root} has {len(found) or "no"} system model {name!r}'
                           + (f'; it has: {", ".join(known)}' if known else ''))
    return found[0]


def system_model_files(name, library_root):
    '''``[(source path, file name in resources)]`` of system model *name*.'''
    model_dir = system_model_dir(name, library_root)
    files = [(os.path.join(model_dir, f'{name}_module_array.json'), f'{name}_module_array.json'),
             (os.path.join(model_dir, DEFAULT_PARAMETERS), f'{name}_parameters.json')]
    missing = [src for src, _ in files if not os.path.isfile(src)]
    if missing:
        raise CAInputError(f'system model {name!r} has no ' + ', '.join(missing))
    for suffix in ('_params_for_id.json', '_obs_data.json'):
        src = os.path.join(model_dir, name + suffix)
        if os.path.isfile(src):
            files.append((src, name + suffix))
    return files


def copy_system_model(name, resources_dir, library_root=None, force=False):
    '''Copy system model *name* of the library at *library_root* (default: the pinned release)
    into *resources_dir*; return the paths written.

    Raises ``FileExistsError`` naming every file already there, before writing any, unless
    *force*.
    '''
    files = system_model_files(name, library_root or pinned_library_root())
    targets = [(src, os.path.join(resources_dir, target)) for src, target in files]
    existing = [dest for _, dest in targets if os.path.exists(dest)]
    if existing and not force:
        raise FileExistsError(', '.join(existing))
    os.makedirs(resources_dir, exist_ok=True)
    for src, dest in targets:
        shutil.copyfile(src, dest)
    return [dest for _, dest in targets]
