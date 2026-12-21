'''PDE modules in the C++ generator (model_type cpp): a module config entry with
``"module_format": "pde"`` whose ``component_file`` is a PDE definition (``<name>_pde.json``).

The entry's ports name the definition's coupling variables (an in variable is set by the module
it is connected to, an out variable is read by it). Its ``variables_and_units`` lists every
parameter of the definition (a ``constant`` or ``global_constant``) and every in variable (a
``boundary_condition``, or a constant), and the out variables on its ports. Their values come from
the parameters file (``<var>_<row>``) or the entry's ``default_parameterisation``, as for a
CellML module, never from the definition: an in variable no module is connected to is a parameter,
as a CellML boundary_condition is. The domain lengths in those values set the node counts. Its
``pde`` block says how to discretise::

    "pde": {"method": "finite_difference", "dx": 0.01, "grid": "vertex", "minimum_cells": 3,
            "schemes": {"c:1": {"offsets": [-1, 0]}}}

Before the CellML model is written each PDE row gets a stub CellML component holding only those
variables (:func:`write_stubs`), so the CellML generator connects its ports like any module's.
The C++ model then holds the stub's out variables as external variables, set from the PDE,
and the PDE's states after the CellML states, integrated together (:func:`collect`).
'''

import os
from dataclasses import dataclass, field

from libcuflynx.errors import CAInputError
from libcuflynx.generators.cpp.externals import ExternalSpec, ModelRef, flat_variable
from libcuflynx.pde.cvode import NodeCode
from libcuflynx.pde.definition import load_pde_definition
from libcuflynx.pde.fd import FiniteDifference

PDE_FORMAT = 'pde'
PORT_KINDS = ('entrance_ports', 'exit_ports', 'general_ports')
METHODS = ('finite_difference',)
CONSTANTS = ('constant', 'global_constant')
IN_VARIABLE_TYPES = ('boundary_condition',) + CONSTANTS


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
    coupling = {p.name: p.direction for p in definition.coupling_variables}
    listed = {entry[0]: entry for entry in row['variables_and_units']} \
        if isinstance(row['variables_and_units'], list) else {}
    for var in _port_variables(row):
        if var not in coupling:
            raise CAInputError(f'{where}: port variable {var!r} is not a coupling variable of '
                               f'{definition.path} ({", ".join(coupling) or "it has none"}).')
        if var not in listed:
            raise CAInputError(f'{where}: port variable {var!r} is not in variables_and_units.')
    for name, entry in listed.items():
        if name not in coupling and name not in definition.parameters:
            raise CAInputError(f'{where}: variables_and_units lists {name!r}, which is neither a '
                               f'coupling variable '
                               f'nor a parameter of {definition.path} (a derived parameter is '
                               f'computed from the others, not listed).')
        if name in definition.parameters and entry[3] not in CONSTANTS:
            raise CAInputError(f'{where}: parameter {name!r} is listed as {entry[3]!r}; a PDE '
                               f'parameter is a "constant" or "global_constant".')
        if coupling.get(name) == 'in' and entry[3] not in IN_VARIABLE_TYPES:
            raise CAInputError(f'{where}: in variable {name!r} is listed as {entry[3]!r}; an in '
                               f'variable is a "boundary_condition" (a parameter when nothing is connected to '
                               f'it) or a constant.')
    unlisted = [n for n in definition.parameters if n not in listed] + \
        [p.name for p in definition.in_variables() if p.name not in listed]
    if unlisted:
        raise CAInputError(f'{where}: variables_and_units does not list {", ".join(unlisted)} of '
                           f'{definition.path}. List every parameter (a "constant") and in variable '
                           f'(a "boundary_condition"): their values come from the parameters file.')
    options = row.get('pde') if isinstance(row.get('pde'), dict) else {}
    method = options.get('method', 'finite_difference')
    if method not in METHODS:
        raise CAInputError(f'{where}: pde.method is one of {", ".join(METHODS)}, not {method!r}.')
    return coupling, listed, options


def _stub(component, entries, coupling):
    lines = ["<?xml version='1.0' encoding='UTF-8'?>",
             '<model name="pde_stubs" xmlns="http://www.cellml.org/cellml/1.1#" '
             'xmlns:cellml="http://www.cellml.org/cellml/1.1#">',
             f'    <component name="{component}">']
    for name, units, *_ in entries:
        interface = 'out' if coupling.get(name) == 'out' else 'in'
        lines.append(f'        <variable name="{name}" public_interface="{interface}" units="{units}"/>')
    lines += ['    </component>', '</model>', '']
    return '\n'.join(lines)


def write_stubs(vessels_df, out_dir):
    '''Write a stub CellML component for each PDE module type into ``out_dir`` and make its rows
    CellML rows of that component (the definition's path kept in a ``pde_definition`` column).
    Returns the stub files written.'''
    rows = pde_rows(vessels_df)
    if not rows:
        return []
    if 'pde_definition' not in vessels_df.columns:
        vessels_df['pde_definition'] = None
    written = {}
    for k, row in rows:
        path = row['component_path']
        if not path or not os.path.exists(path):
            raise CAInputError(f"PDE module '{row['name']}': its component_file (the PDE definition) "
                               f"{path!r} does not exist.")
        definition = load_pde_definition(path)
        coupling, listed, _ = _check_row(row, definition)
        component = row['component_type']
        stub = os.path.join(out_dir, f'{component}_pde_stub.cellml')
        text = _stub(component, listed.values(), coupling)
        if written.get(stub, text) != text:
            raise CAInputError(f'PDE modules of component {component!r} list different variables.')
        written[stub] = text
        vessels_df.at[k, 'pde_definition'] = path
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
    and in variables come from, and where its out variables go.'''
    row: str
    code: NodeCode
    offset: int  # its first state's place after the CellML states
    parameters: list  # ModelRef per parameter of the system
    in_variables: list  # ModelRef per in variable of the system
    out_specs: list  # ExternalSpec or None, per out variable of the system
    delayed: list = field(default_factory=list)  # out variables read with a delay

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
        inputs = list(definition.parameters) + [p.name for p in definition.in_variables()]
        definition = definition.with_values({v: value_of(ref(v).variable) for v in inputs})
        discretiser = FiniteDifference.from_spacing(
            definition, float(options.get('dx', 0.05)), options.get('minimum_cells', 3),
            options.get('schemes'), options.get('grid', 'vertex'))
        code = NodeCode(discretiser.discretise())
        on_ports = set(_port_variables(row))
        parameters = [ref(str(s)) for s in code.parameters]
        in_variables = [ref(str(s)) for s, _ in code.system.in_variables]
        out_specs = [ExternalSpec(ref(o.name), 'pde', initial=None, meta={'row': name})
                     if o.name in on_ports else None for o in code.system.out_variables]
        delayed = [k for k, o in enumerate(code.system.out_variables)
                   if out_specs[k] is not None and o.delay != 0]
        modules.append(PdeModule(name, code, offset, parameters, in_variables, out_specs, delayed))
        offset += code.size
    return modules


def context(modules, first_history):
    '''What the C++ templates print for the PDE modules; the delayed out variables' histories follow
    the modules' own delays, from ``first_history``.'''
    rows, names, history = [], [], first_history

    for k, m in enumerate(modules):
        ctx = m.code.context
        outs = []
        for j, spec in enumerate(m.out_specs):
            if spec is None:
                continue
            outs.append({'k': j, 'index': spec.ref.name, 'label': spec.ref.label,
                         'history': history if j in m.delayed else None})
            history += j in m.delayed
        rows.append(dict(ctx, k=k, row=m.row, offset=m.offset, size=m.code.size,
                         parameters=[r.cpp('s', 'v') for r in m.parameters],
                         in_variables=[r.cpp('s', 'v') for r in m.in_variables], outs=outs,
                         coupled=any(not r.constant for r in m.in_variables),
                         n_in_variable_rows=len(m.code.in_variable_rows),
                         initial_code=m.code.initial_code('y', 'M.p')))
        names += [f'{m.row}/{n}' for n in m.code.state_names()]
    return {'pde': rows, 'pde_state_names': names, 'pde_state_count': len(names),
            'n_histories': history}
