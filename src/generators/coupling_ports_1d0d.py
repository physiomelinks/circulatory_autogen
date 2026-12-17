'''
Which variables of a 0d module are exchanged with a 1d (FV) vessel coupled to it. Used by the C++ generator
(CVSCppGenerator.__append_1d_coupling(), which annotates these variables for the coupling) and by the model parser
(ModelParsers.__reduce_parameters_array(): the variable that the module receives is set by the 1d solver, so its
parameter is filled in when it is not in the parameters file). Having the rule in one place keeps the two consistent.
'''


class CouplingPortError(Exception):
    '''A configuration that cannot be coupled; the message says why.'''


def coupled_variables_1d0d(vessels_df, vessel_tup, side, vessel_1d):
    '''
    Find the variables of the 0d module vessel_tup that are exchanged with the 1d (FV) vessel vessel_1d, connected to one
    of its vessel_ports in its entrance_ports (side 'entrance') or exit_ports (side 'exit').

    vessels_df: vessel dataframe of the 0d model, with the 1d vessels coupled to 0d modules (vessel_type FV1D_vessel) and
                the ports of each module (columns entrance_ports, exit_ports, general_ports, from the module
                configuration), and inp_vessels/out_vessels as lists
    vessel_tup: row of vessels_df for the 0d module (from vessels_df.itertuples())

    Flow bc (the 0d module receives the flow from the 1d vessel): the module sends the pressure of the vessel_port,
    and the resistance of its FV_resistance_port if it has one (a resistance applied by the 1d solver only).
    Pressure bc (the module receives the pressure): the module sends the flow of the vessel_port, and no resistance.
    In each list of ports, the k-th FV_resistance_port belongs to the k-th vessel_port.

    Returns a dict with the names of the variables in the module:
      'bc': 'flow' or 'pressure', the condition that the module receives
      'received': variable that the module receives from the 1d solver
      'sent': variable that the module sends to the 1d solver
      'resistance': variable of the FV_resistance_port that the module sends (flow bc), or None
      'unused_resistance_port': True for a pressure bc at a side with FV_resistance_ports, which are then not used
    Raises CouplingPortError for a configuration that cannot be coupled.
    '''
    module = f"0d module {vessel_tup.name} (module_type {vessel_tup.module_type}, BC_type {vessel_tup.BC_type})"

    def error(message):
        raise CouplingPortError(f"coupling of the 1d vessel {vessel_1d} to the {side} of the {module}: {message}")

    def vessel_type_of(name):
        return vessels_df.loc[vessels_df["name"] == name, "vessel_type"].iloc[0]

    def is_multi_port(port):
        return port.get("multi_port") in (True, 'True')

    def takes_vessel_port(name):
        # As in the CellML generator (__write_module_mapping_for_row): a neighbour is connected to one of the
        # vessel_ports of this side of the module only if it has a vessel_port itself, in its entrance_ports or
        # general_ports (out_vessels) or in its exit_ports or general_ports (inp_vessels). The other neighbours
        # (e.g. baroreceptor, pressure_observer/flow_observer, material_prop_*, volume_sum) are connected through
        # other port types, and take none: they must not be counted.
        row = vessels_df.loc[vessels_df["name"] == name].iloc[0]
        own_ports = row["entrance_ports"] if side == 'exit' else row["exit_ports"]
        return any(port["port_type"] == "vessel_port" for port in list(own_ports) + list(row["general_ports"]))

    ports = vessel_tup.entrance_ports if side == 'entrance' else vessel_tup.exit_ports
    neighbours = list(vessel_tup.inp_vessels if side == 'entrance' else vessel_tup.out_vessels)
    vessel_ports = [port for port in ports if port["port_type"] == "vessel_port"]
    resistance_ports = [port for port in ports if port["port_type"] == "FV_resistance_port"]

    # which vessel_port of the module is connected to the 1d vessel
    if len(vessel_ports) == 0:
        error(f"the module has no vessel_port in its {side}_ports.")

    if vessel_tup.name == 'heart':
        # the vessel_port is found from the name of the 1d vessel ('aort': e.g. aorta_ascending, aortic_root,
        # aortic_arch_I)
        if side == 'exit':
            def matches(port):
                return (('aort' in vessel_1d and port["variables"][1] == 'u_root')
                        or ('par' in vessel_1d and port["variables"][1] == 'u_par'))
        else:
            def matches(port):
                return (('ivc' in vessel_1d and port["variables"][0] == 'v_ivc')
                        or ('svc' in vessel_1d and port["variables"][0] == 'v_svc')
                        or ('pvn' in vessel_1d and port["variables"][0] == 'v_pvn'))
        found = [k for k, port in enumerate(vessel_ports) if matches(port)]
        if len(found) != 1:
            error(f"{len(found)} vessel_ports of the heart match the name of the 1d vessel, instead of one "
                  "(exit: 'aort' (e.g. aorta, aortic_root, aortic_arch_I) -> u_root, 'par' -> u_par; "
                  "entrance: 'ivc', 'svc', 'pvn').")
        k = found[0]
    elif any(is_multi_port(port) for port in vessel_ports):
        #XXX TODO Extend: For now, coupling generator refuses to couple a 1D vessel to a multi-port side
        error("its vessel_port is a multi_port (junction module): coupling it to a 1d vessel is not supported.")
    elif len(vessel_ports) == 1:
        k = 0
    elif side == 'exit':
        # Several exit vessel_ports (e.g. split junction: v_out_1, v_out_2): the 1d vessel must get the one that
        # the CellML generator (__write_module_mapping_for_row) leaves to it. The CellML generator connects them
        # while processing the row of this module: it walks out_vessels in order and gives each one with a
        # vessel_port the next free exit vessel_port. A 1d out_vessel also takes one (no mapping is written for it,
        # but the port is marked as used), so the k-th out_vessel with a vessel_port gets the k-th exit
        # vessel_port: k = position of the 1d vessel among the out_vessels with a vessel_port.
        # Example: out_vessels = [z (0d), A_dn (1d)] -> z gets v_out_1, A_dn gets v_out_2 (k = 1).
        # Example: out_vessels = [baro (baroreceptor), A_dn (1d), z (0d)] -> A_dn gets v_out_1 (k = 0), z gets
        # v_out_2: baro takes no vessel_port, so k is not the position of A_dn in out_vessels.
        # If an out_vessel is a Min_/MinNout_ junction, the CellML generator does not mark the ports as used
        # (they are shared), so the rule does not hold.
        if any(vessel_type_of(name).startswith(("Min_", "MinNout_")) for name in neighbours):
            error("the module has several exit vessel_ports and one of its out_vessels is a Min_/MinNout_ "
                  "junction: which vessel_port is connected to the 1d vessel is not defined.")
        out_ports = [name for name in neighbours if vessel_type_of(name) == "FV1D_vessel" or takes_vessel_port(name)]
        k = out_ports.index(vessel_1d)
    else:
        # Several entrance vessel_ports (e.g. merge junction: v_in_1, v_in_2). The CellML generator connects them
        # while processing the rows of the upstream modules: each 0d inp_vessel with a vessel_port takes the first
        # free entrance vessel_port of this module (an inp_vessel without one, e.g. a controller, takes none).
        # The rows of the 1d vessels (module_format cpp) are skipped, so they never take one: the 0d inp_vessels
        # get the first ports, and the 1d vessels the ones after them, in the order of inp_vessels (the CellML
        # generator writes nothing for them, so this order is a choice made here).
        # k = (number of 0d inp_vessels with a vessel_port) + (position of this 1d vessel among the 1d inp_vessels).
        # Example: inp_vessels = [A_up (1d), z (0d)] -> z gets v_in_1, A_up gets v_in_2 (k = 1 + 0), which is
        # not the position of A_up in inp_vessels.
        # If an inp_vessel is a Nout_/MinNout_ junction, the CellML generator does not mark the ports as used
        # (they are shared), so the rule does not hold.
        if any(vessel_type_of(name).startswith(("Nout_", "MinNout_")) for name in neighbours):
            error("the module has several entrance vessel_ports and one of its inp_vessels is a Nout_/MinNout_ "
                  "junction: which vessel_port is connected to the 1d vessel is not defined.")
        inp_1d = [name for name in neighbours if vessel_type_of(name) == "FV1D_vessel"]
        inp_0d = [name for name in neighbours if vessel_type_of(name) != "FV1D_vessel" and takes_vessel_port(name)]
        k = len(inp_0d) + inp_1d.index(vessel_1d)

    if k >= len(vessel_ports):
        error(f"it would be connected to vessel_port {k+1}, but the module has only {len(vessel_ports)} vessel_ports "
              f"in its {side}_ports (check {'out' if side == 'exit' else 'inp'}_vessels in the vessel array).")

    if len(resistance_ports) not in (0, len(vessel_ports)):
        error(f"its {side}_ports have {len(resistance_ports)} FV_resistance_port(s) and {len(vessel_ports)} "
              "vessel_port(s): the k-th FV_resistance_port belongs to the k-th vessel_port, so there must be one for "
              "each vessel_port.")

    vessel_port = vessel_ports[k]
    bc = vessel_tup.BC_type[0] if side == 'entrance' else vessel_tup.BC_type[1]
    if bc == 'v': # flow bc: the module receives the flow, sends a pressure and a resistance
        return {'bc': "flow",
                'received': vessel_port["variables"][0],
                'sent': vessel_port["variables"][1],
                'resistance': resistance_ports[k]["variables"][0] if resistance_ports else None,
                'unused_resistance_port': False}
    elif bc == 'p': # pressure bc: the module receives the pressure, sends the flow
        return {'bc': "pressure",
                'received': vessel_port["variables"][1],
                'sent': vessel_port["variables"][0],
                'resistance': None,
                'unused_resistance_port': len(resistance_ports) > 0}
    else:
        error(f"unknown BC type {vessel_tup.BC_type} for a connection to a 1d vessel (expected 'v' or 'p' "
              f"for the {side}).")
