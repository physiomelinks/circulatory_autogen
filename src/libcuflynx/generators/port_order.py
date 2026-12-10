"""Which of a module's ports a neighbour connects to.

A module's ports of one ``port_type`` are taken by its neighbours in the order its module
array record lists them: the n-th of its ``out_instances`` that has a port of that type
takes the n-th exit port of the type, and the n-th of its ``inp_instances`` that has one
takes the n-th entrance port. A heart with entrance ports ``(v_ivc, u_ra)``,
``(v_svc, u_ra)`` and ``(v_pvn, u_la)``, all ``vessel_port``, connects its first vessel
input to ``v_ivc``, its second to ``v_svc`` and its third to ``v_pvn``, whatever those
inputs are called and wherever their rows are in the array. To leave a port of the type
unconnected while a later one is connected, list a module that sets it (such as
``zero_flow``) in its place. An unconnected port's boundary_condition variables are
parameters, listed in the generator's missing-parameters report.

Ports with ``multi_port`` take any number of neighbours and are not counted.

A connection that names ``port_types`` (``{"name": ..., "port_types": [...]}`` in the module
array) couples only those types, so for any other type it is not one of the neighbours counted:
a heart input that couples only a ``control_port`` leaves its ``vessel_port`` order alone.
"""

from libcuflynx.errors import CAInputError
from libcuflynx.generators.multi_port import is_multi_port


def single_ports_of_type(ports, port_type):
    """Indices into ``ports`` of the ports of ``port_type`` that take one connection."""
    return [i for i, port in enumerate(ports or [])
            if port.get('port_type') == port_type and not is_multi_port(port)]


def couples(port_types, neighbour, port_type):
    """Whether a module's connection to ``neighbour`` couples ``port_type``. ``port_types`` is
    the module's ``inp_port_types`` or ``out_port_types`` (``{neighbour: [port types]}`` for the
    connections that name them; None, or a missing frame cell, when none does)."""
    types = port_types.get(neighbour) if isinstance(port_types, dict) else None
    return types is None or port_type in types


def row_couples(row, neighbour, port_type):
    """Whether the connections between the module of ``row`` (a frame row: a Series or an
    itertuples tuple) and ``neighbour`` couple ``port_type``, on whichever of its lists names
    the neighbour."""
    def cell(key):
        return row.get(key) if hasattr(row, 'get') else getattr(row, key, None)
    return all(couples(cell(types_key), neighbour, port_type)
               for list_key, types_key in (('inp_instances', 'inp_port_types'),
                                           ('out_instances', 'out_port_types'))
               if neighbour in (cell(list_key) or []))


def neighbour_port_index(ports, neighbours, neighbour, port_type, neighbour_port_types,
                         port_types=None):
    """The index into ``ports`` (a module's entrance or exit ports) of the port of
    ``port_type`` that ``neighbour`` connects to, or None when that is not decided by order:
    the module has fewer than two single ports of the type, ``neighbour`` has no port of the
    type, or more neighbours have the type than the module has ports.

    ``neighbours`` is the module's inp_instances (for entrance ports) or out_instances (exit
    ports), in order; ``neighbour_port_types(name)`` the port types of that neighbour's ports
    facing the module (its exit and general ports for an input, entrance and general ports
    for an output); ``port_types`` the module's port types for those connections (``couples``):
    a neighbour whose connection does not couple ``port_type`` is not counted.
    """
    candidates = single_ports_of_type(ports, port_type)
    if len(candidates) < 2:
        return None
    ordered = [n for n in neighbours
               if port_type in neighbour_port_types(n) and couples(port_types, n, port_type)]
    if neighbour not in ordered:
        return None
    position = ordered.index(neighbour)
    if position >= len(candidates):
        return None
    return candidates[position]


def check_connection_port_types(module_df):
    """Raise CAInputError for a connection that names a port type that one of its two modules
    has no port of on the sides facing each other. ``module_df`` is the module array frame
    with each row's ports (from its module config)."""
    rows = {row['name']: row for _, row in module_df.iterrows()}

    def types(row, keys):
        return {p.get('port_type') for key in keys for p in (row.get(key) or [])
                if isinstance(p, dict)}

    for name, row in rows.items():
        for list_key, own_keys, other_keys in (
                ('out_instances', ('exit_ports', 'general_ports'),
                 ('entrance_ports', 'general_ports')),
                ('inp_instances', ('entrance_ports', 'general_ports'),
                 ('exit_ports', 'general_ports'))):
            named = row.get(list_key.split('_')[0] + '_port_types')
            for neighbour, wanted in (named.items() if isinstance(named, dict) else ()):
                if neighbour not in rows:
                    continue  # the generator reports an unknown instance
                shared = types(row, own_keys) & types(rows[neighbour], other_keys)
                missing = [t for t in wanted if t not in shared]
                if missing:
                    raise CAInputError(
                        f'"{name}" names port_types {missing} for "{neighbour}" in its '
                        f'{list_key}, but the facing ports of the two modules share only '
                        f'{sorted(shared) or "no port type"}.')
