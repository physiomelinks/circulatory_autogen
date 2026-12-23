'''PDE modules in the C++ generator (model_type cpp): a module config entry with
``"module_format": "pde"`` whose ``component_file`` is a PDE definition (``<name>_pde.json``).

Its ``variables_and_units`` lists every parameter of the definition and the point values on its
ports. A parameter listed as a ``boundary_condition`` is an in variable: the module connected to
it through a port sets it while the model runs (a stimulus from a 0D CellML module, say); with
nothing connected it is a parameter, as a CellML boundary_condition is. Every other parameter is
a ``constant`` or ``global_constant``. A port's variable is an in variable or one of the
definition's ``point_values``, which the connected module reads. Values come from the parameters
file (``<var>_<row>``) or the entry's ``default_parameterisation``, as for a CellML module, never
from the definition. Finite differences discretise it, so its domains are straight lines; a
rectangle (2D) is refused, as finite elements are not in the C++ generator. Its ``pde`` block says
how to discretise::

    "pde": {"method": "finite_difference", "nx": 100, "grid": "vertex",
            "schemes": {"c:1": {"offsets": [-1, 0]}}}

``nx`` is the number of equal cells along each domain (a count, or ``{domain: count}``); the
spacing follows from the domain's length, so every parameter, a length, a region's bound or a
point's coordinate included, can be set at run time. A module array record may hold its own
``pde`` block, whose keys replace its module type's (``{"nx": 49}`` for a longer instance).

Before the CellML model is written each PDE row gets a stub CellML component holding only those
variables (:func:`write_stubs`), so the CellML generator connects its ports like any module's.
The C++ model then holds the stub's point values as external variables, set from the PDE,
and the PDE's states after the CellML states, integrated together (:func:`collect`).
'''

import os
from dataclasses import dataclass

from libcuflynx.errors import CAInputError
from libcuflynx.generators.cpp.externals import ExternalSpec, ModelRef, flat_variable
from libcuflynx.pde.cvode import NodeCode
from libcuflynx.pde.definition import load_pde_definition
from libcuflynx.pde.fd import FiniteDifference

PDE_FORMAT = 'pde'
PORT_KINDS = ('entrance_ports', 'exit_ports', 'general_ports')
METHODS = ('finite_difference',)
CONSTANTS = ('constant', 'global_constant')
IN_VARIABLE = 'boundary_condition'


def pde_rows(vessels_df):
    '''The module-array rows of PDE modules, as (index, row).'''
    if 'module_format' not in vessels_df.columns:
        return []
    return [(k, row) for k, row in vessels_df.iterrows() if row['module_format'] == PDE_FORMAT]


def _port_variables(row):
    return [v for kind in PORT_KINDS if isinstance(row.get(kind), list)
            for port in row[kind] for v in port['variables']]


def _check_row(row, definition):
    where = f"PDE module '{row['name']}' ({row['module_type']} {row['module_subtype']})"
    points = {o.name for o in definition.point_values}
    listed = {entry[0]: entry for entry in row['variables_and_units']} \
        if isinstance(row['variables_and_units'], list) else {}
    for name, entry in listed.items():
        if name in definition.parameters:
            if entry[3] not in CONSTANTS + (IN_VARIABLE,):
                raise CAInputError(f'{where}: parameter {name!r} is listed as {entry[3]!r}; a PDE '
                                   f'parameter is a "constant", a "global_constant" or, set by a '
                                   f'module connected to it, a "boundary_condition".')
        elif name not in points:
            raise CAInputError(f'{where}: variables_and_units lists {name!r}, which is neither a '
                               f'parameter nor a point value of {definition.path} (a derived '
                               f'parameter is computed from the others, not listed).')
    for var in _port_variables(row):
        if var not in listed:
            raise CAInputError(f'{where}: port variable {var!r} is not in variables_and_units.')
        if var in definition.parameters and listed[var][3] != IN_VARIABLE:
            raise CAInputError(f'{where}: port variable {var!r} is a parameter listed as '
                               f'{listed[var][3]!r}; a parameter a module sets through a port is a '
                               f'"boundary_condition".')
    unlisted = [n for n in definition.parameters if n not in listed]
    if unlisted:
        raise CAInputError(f'{where}: variables_and_units does not list {", ".join(unlisted)} of '
                           f'{definition.path}. List every parameter (a "constant", or a '
                           f'"boundary_condition" for one a module sets): their values come from '
                           f'the parameters file.')
    options = row.get('pde') if isinstance(row.get('pde'), dict) else {}
    method = options.get('method', 'finite_difference')
    if method not in METHODS:
        raise CAInputError(f'{where}: pde.method is one of {", ".join(METHODS)}, not {method!r}.')
    old = sorted({'dx', 'minimum_cells'} & set(options))
    if old:
        raise CAInputError(f'{where}: pde.{" and pde.".join(old)} is replaced by pde.nx, the number '
                           f'of cells along each domain (a count, or {{domain: count}}).')
    nx = options.get('nx')
    domains = [d.name for d in definition.domains]
    counts = nx if isinstance(nx, dict) else {d: nx for d in domains}
    if sorted(counts) != sorted(domains) or not all(
            isinstance(n, int) and not isinstance(n, bool) and n >= 2 for n in counts.values()):
        raise CAInputError(f'{where}: pde.nx is the number of cells along each domain, 2 or more: '
                           f'a count, or {{domain: count}} for {", ".join(domains)}; not {nx!r}.')
    return points, listed, options


def in_variables(listed):
    '''The parameters a module sets: those listed as a boundary_condition.'''
    return [name for name, entry in listed.items() if entry[3] == IN_VARIABLE]


def _stub(component, entries, points):
    lines = ["<?xml version='1.0' encoding='UTF-8'?>",
             '<model name="pde_stubs" xmlns="http://www.cellml.org/cellml/1.1#" '
             'xmlns:cellml="http://www.cellml.org/cellml/1.1#">',
             f'    <component name="{component}">']
    for name, units, *_ in entries:
        interface = 'out' if name in points else 'in'
        lines.append(f'        <variable name="{name}" public_interface="{interface}" units="{units}"/>')
    lines += ['    </component>', '</model>', '']
    return '\n'.join(lines)


def write_stubs(vessels_df, out_dir):
    '''Write a stub CellML component for each PDE module type into ``out_dir`` and make its rows
    CellML rows of that component (the definition's path kept in a ``pde_definition`` column, its
    in variables in ``pde_in_variables``, separated by spaces).
    Returns the stub files written.'''
    rows = pde_rows(vessels_df)
    if not rows:
        return []
    for column in ('pde_definition', 'pde_in_variables'):
        if column not in vessels_df.columns:
            vessels_df[column] = None
    written = {}
    for k, row in rows:
        path = row['component_path']
        if not path or not os.path.exists(path):
            raise CAInputError(f"PDE module '{row['name']}': its component_file (the PDE definition) "
                               f"{path!r} does not exist.")
        definition = load_pde_definition(path)
        points, listed, _ = _check_row(row, definition)
        component = row['component_type']
        stub = os.path.join(out_dir, f'{component}_pde_stub.cellml')
        text = _stub(component, listed.values(), points)
        if written.get(stub, text) != text:
            raise CAInputError(f'PDE modules of component {component!r} list different variables.')
        written[stub] = text
        vessels_df.at[k, 'pde_definition'] = path
        vessels_df.at[k, 'pde_in_variables'] = ' '.join(in_variables(listed))
        vessels_df.at[k, 'module_format'] = 'cellml'
        vessels_df.at[k, 'component_path'] = os.path.realpath(stub)
    os.makedirs(out_dir, exist_ok=True)
    for stub, text in written.items():
        with open(stub, 'w') as f:
            f.write(text)
    return list(written)


@dataclass
class PdeModule:
    '''One PDE row of the model: its discretised system as C, the model variables its parameters
    and in variables come from, and where its point values go.'''
    row: str
    code: NodeCode
    offset: int  # its first state's place after the CellML states
    parameters: list  # ModelRef per parameter of the system
    in_variables: list  # ModelRef per in variable of the system
    out_specs: list  # ExternalSpec or None, per point value of the system

    def refs(self):
        return self.parameters + self.in_variables


def collect(vessels_df, flat_model, value_of):
    '''A :class:`PdeModule` per PDE row, discretised as its ``pde`` block says at the values
    ``value_of`` (a flat model variable -> its number) gives its parameters and in variables.'''
    modules, offset = [], 0
    for _, row in vessels_df.iterrows():
        path = row.get('pde_definition')
        if not isinstance(path, str):
            continue
        definition = load_pde_definition(path)  # its row was checked by write_stubs
        options = row['pde'] if isinstance(row.get('pde'), dict) else {}
        name = row['name']

        def ref(var):
            # the module component holds every stub variable, a connected in variable included
            return ModelRef(flat_variable(flat_model, f'{name}_module', var), f'{name}/{var}')
        definition = definition.with_values({v: value_of(ref(v).variable) for v in definition.parameters})
        discretiser = FiniteDifference.from_cells(definition, options['nx'], options.get('schemes'),
                                                  options.get('grid', 'vertex'))
        code = NodeCode(discretiser.discretise(in_variables=row['pde_in_variables'].split()))
        on_ports = set(_port_variables(row))
        parameters = [ref(str(s)) for s in code.parameters]
        inputs = [ref(str(s)) for s, _ in code.system.in_variables]
        out_specs = [ExternalSpec(ref(o.name), 'pde', initial=None, meta={'row': name})
                     if o.name in on_ports else None for o in code.system.point_values]
        modules.append(PdeModule(name, code, offset, parameters, inputs, out_specs))
        offset += code.size
    return modules


def context(modules):
    '''What the C++ templates print for the PDE modules.'''
    rows, names = [], []

    for k, m in enumerate(modules):
        ctx = m.code.context
        outs = [{'k': j, 'index': spec.ref.name, 'label': spec.ref.label}
                for j, spec in enumerate(m.out_specs) if spec is not None]
        rows.append(dict(ctx, k=k, row=m.row, offset=m.offset, size=m.code.size,
                         parameters=[r.cpp('s', 'v') for r in m.parameters],
                         in_variables=[r.cpp('s', 'v') for r in m.in_variables], outs=outs,
                         coupled=any(not r.constant for r in m.in_variables),
                         n_in_variable_rows=len(m.code.in_variable_rows),
                         initial_code=m.code.initial_code('y', 'M.p')))
        names += [f'{m.row}/{n}' for n in m.code.state_names()]
    return {'pde': rows, 'pde_state_names': names, 'pde_state_count': len(names)}
