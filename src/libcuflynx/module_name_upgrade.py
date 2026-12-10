'''
``cuflynx-upgrade module-names``: retype a model's modules the module library renamed.

The library's ``renames.json`` lists the ``(module_type, module_subtype)`` pairs it no longer has
and the version that replaces each. An entry with only ``from`` and ``to`` is a plain rename: the
same equations under a new name (``BVC_GI nn`` -> ``BVC_GI ArgusUNPUBLISHED_v01``), so only the
module array changes; instance names, and so parameter, obs_data and params_for_id names, stay.
Entries with a ``by`` are converted by that command (``cuflynx-upgrade junctions``), which renames
variables too: this one lists the instances that need it. Run it before ``junctions`` and
``heart``.
'''
from libcuflynx.errors import CAInputError
from libcuflynx.junction_upgrade import (RENAMES_FILE, _read_records, _write_records, entries_by,
                                         renames_files)


def plain_renames(module_library_dirs):
    '''{(type, version): (type, version)} of the plain renames in the libraries' renames.json;
    of two for one version the first library's is kept.'''
    return {key: tuple(entry['to']) for key, entry in entries_by(module_library_dirs, None).items()
            if isinstance(entry.get('to'), list)}


def _converted_by(module_library_dirs):
    '''{(type, version): command} of the entries another command converts.'''
    by = {}
    for _, doc in renames_files(module_library_dirs):
        for entry in doc.get('renames', []):
            if entry.get('by'):
                by.setdefault(tuple(entry['from']), entry['by'])
    return by


def upgrade_module_names(path, module_library_dirs, dry_run=False):
    '''Retype the records of the module array at ``path`` (JSON or CSV) whose version the
    libraries renamed; returns the changes. Instances that another command converts are listed,
    not changed.'''
    renames = plain_renames(module_library_dirs)
    if not renames:
        raise CAInputError(f'No renames in {RENAMES_FILE} of '
                           f'{", ".join(module_library_dirs) or "any module library"}. Give the '
                           'module library with --module-library-dir (its modules/ directory).')
    others = _converted_by(module_library_dirs)
    records = _read_records(path)
    changes, notes = [], []
    for record in records:
        key = (record.get('module_type'), record.get('module_subtype'))
        if key in renames:
            record['module_type'], record['module_subtype'] = renames[key]
            changes.append(f'{record.get("name")}: {" ".join(key)} -> {" ".join(renames[key])}')
        elif key in others:
            notes.append(f'{record.get("name")}: {" ".join(key)} is converted by {others[key]}')
    if changes:
        _write_records(path, records, dry_run)
    if changes or notes:
        print(f'{path}:\n  ' + '\n  '.join(changes + notes))
    return changes
