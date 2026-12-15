"""
Make the fully 1D counterpart of a hybrid (coupled 1D-0D) model: the same 1D network, run by the Python 1D solver alone,
with the 0D terminals of the hybrid model replaced by the RCR Windkessel terminals of the 1D solver, with the same
parameters. The two runs then solve the same model, and their differences are those of the 1D-0D coupling (with the
integration of the terminals by the 0D solver instead of the 1D solver), which tend to zero as the time step is refined.

The fully 1D run is made from the 1D input files that the generator wrote for the hybrid model (model_1d_config_path of
its user inputs file, and the files of its input folder); only the coupled ends of the 1D vessels change:
- each coupled end must be the outlet of one 1D vessel, coupled to a terminal module of the hybrid model with a vp BC
  whose proximal resistance the 1D solver applies (section 16.6 of the design document of the mass-conservative coupling):
  vp_R1CR2_wCont (R_T1, C_T, R_T2: the same model as the RCR terminal of the 1D solver), or vp_ZCIR_wCont and
  vp_R1CR2_wI (also an inertance I_T in series with the distal resistance, which the RCR terminal does not have: the
  script warns, with the time constant I_T/R_T2);
- in the 1D input files: node type -1 instead of 999 (coupled), the total resistance R_T1 + R_T2 and the compliance C_T in
  the vess file, [BCs] termType RCR with R_T_frac = R_T1/(R_T1 + R_T2) and Pout = u_out (the 1D solver takes one value of
  each for all the terminals: they must be the same in every terminal), [calibration] useImpedance 0, the RCR terminals
  integrated with the ODE solver of the 1D solver (RK4 for FVord 2, explicit Euler for FVord 1), and no coupling.
The resistances include Delta_R and R_local_multiplier (_wCont modules). The inflow, the discretisation, the time step
rules (CFL, output time step dtSample), the end time and the initial state are those of the hybrid model. Both runs then
take the same time steps if the maximum step of the 0D solver (MaximumStep) is not smaller than dtSample and the CFL step.
The RCR terminals start at the initial pressure of the 1D vessels (PiniA, ICtype 1): the script warns if the initial
pressure of a 0D terminal, u = (q_init - q_us)/C_T + u_ext, is different.

Usage:
    python make_fully_1d_reference.py <user inputs file of the hybrid model> [--out <run folder>] [--prefix <name>]
                                      [--overwrite]
By default, the run folder is that of the hybrid model (the folder of its input.ini) with every folder named after the
hybrid file prefix renamed, 'hybrid' replaced by '1d' (e.g. files_1d/aortic_bif_hybrid_v6/run000/ ->
files_1d/aortic_bif_1d_v6/run000/), and the network name (--prefix) is the file prefix renamed in the same way.
Run it with: python run1DBFmodel.py --initFile <run folder>/input.ini (the Python 1D solver, solver_1d_path).
"""
import argparse
import configparser
import csv
import os
import shutil
import sys

import numpy as np
import yaml

NAME = 'make_fully_1d_reference'
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
COUPLED_NODE = 999
TERMINAL_NODE = -1
# terminal modules whose proximal resistance the 1D solver applies: proximal and distal resistance, inertance
TERMINAL_MODULES = {'vp_R1CR2_wCont': ('R_T1', 'R_T2', None), 'vp_R1CR2_wI': ('R_T1', 'R_T2', 'I_T'),
                    'vp_ZCIR_wCont': ('Zc', 'R_T', 'I_T')}
VOLUME_SUM_VESSEL_TYPES = ('volume_sum', 'sum_blood_vol')
REL_TOL = 1.0e-9


def error(message):
    sys.exit(f"{NAME} :: ERROR: {message}")


def warning(message):
    print(f"{NAME} :: WARNING: {message}")


def read_user_inputs(path):
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        error(f"user inputs file {path} not found")
    with open(path) as f:
        inputs = yaml.safe_load(f)
    if inputs.get('user_inputs_path_override'):
        path = os.path.abspath(inputs['user_inputs_path_override'])
        with open(path) as f:
            inputs = yaml.safe_load(f)
    if 'file_prefix' not in inputs:
        error(f"file_prefix not found in {path}")
    return path, inputs, os.path.dirname(path)


def read_parameters(path):
    values = {}
    with open(path, newline='') as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0].strip() and row[0].strip() != 'variable_name':
                try:
                    values[row[0].strip()] = float(row[2])
                except ValueError:
                    pass
    return values


def read_vessel_array(path):
    vessels = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or '').strip() for k, v in row.items() if k is not None}
            if row.get('name'):
                vessels[row['name']] = {'BC_type': row['BC_type'], 'vessel_type': row['vessel_type'],
                                        'inp_vessels': row['inp_vessels'].split(),
                                        'out_vessels': row['out_vessels'].split()}
    return vessels


def renamed_path(path, prefix, new_prefix):
    return os.sep.join(new_prefix if part == prefix else part for part in path.split(os.sep))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('user_inputs', help='user inputs file of the hybrid model')
    parser.add_argument('--out', help='run folder of the fully 1D model')
    parser.add_argument('--prefix', help='network name of the fully 1D model')
    parser.add_argument('--overwrite', action='store_true', help='replace the run folder if it exists')
    args = parser.parse_args()

    path, inputs, base = read_user_inputs(args.user_inputs)
    prefix = inputs['file_prefix']
    if not inputs.get('couple_to_1d'):
        error(f"{path}: couple_to_1d is not true: {prefix} is not a hybrid model")
    rel = lambda p: os.path.abspath(os.path.join(base, str(p)))
    resources_dir = rel(inputs['resources_dir']) if inputs.get('resources_dir') else os.path.join(ROOT_DIR, 'resources')
    vessels = read_vessel_array(os.path.join(resources_dir, f'{prefix}_vessel_array.csv'))
    params = read_parameters(os.path.join(resources_dir, inputs.get('input_param_file') or f'{prefix}_parameters.csv'))
    if not inputs.get('model_1d_config_path'):
        error(f"{path}: model_1d_config_path not set")
    ini_path = rel(inputs['model_1d_config_path'])
    if not os.path.isfile(ini_path):
        error(f"1D input file {ini_path} not found: generate the hybrid model {prefix} first")
    new_prefix = args.prefix or (prefix.replace('hybrid', '1d') if 'hybrid' in prefix else prefix + '_1d')
    run_dir = os.path.abspath(args.out) if args.out else renamed_path(os.path.dirname(ini_path), prefix, new_prefix)
    if run_dir == os.path.dirname(ini_path):
        error(f"the run folder of the fully 1D model would be that of the hybrid model, {run_dir}: give --out")

    config = configparser.ConfigParser()
    config.optionxform = str # keep the case of the keys
    config.read(ini_path)
    get = lambda section, key, fallback=None: config.get(section, key, fallback=fallback)
    test_fold = get('network', 'testFold', os.path.dirname(ini_path) + '/')
    input_fold = get('network', 'inputFold', 'NA')
    input_dir = os.path.join(test_fold if input_fold == 'NA' else input_fold, get('network', 'inputFoldName', 'input_files'))
    vess_file, node_file, name_file = get('network', 'vessFile'), get('network', 'nodeFile'), get('network', 'nameFile')
    if int(get('network', 'gravity', '0')) != 0:
        error("gravity is on in the 1D model: the RCR terminals of the 1D solver include a gravity term that the 0D "
              "terminals do not have")
    vess = np.loadtxt(os.path.join(input_dir, vess_file), comments='#', ndmin=2)
    undetermined = [int(row[0]) for row in vess if int(row[-1]) not in (0, 1)]
    if undetermined:
        error(f"{os.path.join(input_dir, vess_file)}: the art/ven type (last column) of the vessels {undetermined} is not 0 "
              "or 1 (the 1D generator could not determine it from their names): set it in that file first")
    nodes = np.loadtxt(os.path.join(input_dir, node_file), comments='#', ndmin=2)
    with open(os.path.join(input_dir, vess_file)) as f:
        vess_header = f.readline().rstrip('\n')
    with open(os.path.join(input_dir, node_file)) as f:
        node_header = f.readline().rstrip('\n')
    names = {}
    with open(os.path.join(input_dir, name_file), newline='') as f:
        for row in csv.DictReader(f):
            names[int(row['vess_ID'])] = row['vess_name'].strip()

    # coupled ends: outlets of one 1D vessel, coupled to a terminal module
    p_ini = float(get('model', 'PiniA', '1e5')) # [dyne/cm2]
    terminals = [] # (vessel row, vessel, module, R1, R2, C, u_out, u_ext) in SI units
    for node in nodes:
        if int(node[1]) != COUPLED_NODE:
            continue
        node_id = int(node[0])
        inlets = [i for i in range(len(vess)) if int(vess[i, 1]) == node_id]
        outlets = [i for i in range(len(vess)) if int(vess[i, 2]) == node_id]
        if inlets or len(outlets) != 1:
            error(f"coupled node {node_id} is not the outlet of one 1D vessel (inlet of {len(inlets)} vessels, outlet of "
                  f"{len(outlets)}): only terminals at the outlets of 1D vessels can be replaced")
        row = outlets[0]
        vessel = names[int(vess[row, 0])]
        modules = [m for m in vessels[vessel]['out_vessels'] if m in vessels and vessels[m]['vessel_type'] != 'FV1D_vessel'
                   and not vessels[m]['vessel_type'].startswith(VOLUME_SUM_VESSEL_TYPES)]
        if len(modules) != 1:
            error(f"1D vessel {vessel}: {len(modules)} 0D modules at its outlet ({', '.join(modules)}): expected one terminal")
        module = modules[0]
        bc_type = vessels[module]['BC_type']
        if bc_type not in TERMINAL_MODULES:
            error(f"module {module} at the outlet of {vessel} has BC_type {bc_type}: the RCR terminal of the 1D solver "
                  f"replaces only {', '.join(TERMINAL_MODULES)}")
        downstream = [m for m in vessels[module]['out_vessels'] if m in vessels and
                      not vessels[m]['vessel_type'].startswith(VOLUME_SUM_VESSEL_TYPES)]
        if downstream:
            error(f"terminal {module} is connected to {', '.join(downstream)} at its outlet: the RCR terminal of the 1D "
                  "solver ends at a fixed pressure (its u_out must be a parameter)")
        r1_name, r2_name, i_name = TERMINAL_MODULES[bc_type]

        def value(name):
            key = f'{name}_{module}'
            if key not in params:
                error(f"parameter {key} not found in the parameters file of {prefix}")
            return params[key]

        r1, r2, c, u_out, u_ext = value(r1_name), value(r2_name), value('C_T'), value('u_out'), value('u_ext')
        if bc_type == 'vp_ZCIR_wCont':
            r2 = r2 - r1 # R_T is the total resistance, R_T2 = R_T - Zc
        if bc_type.endswith('_wCont'):
            delta, multiplier = value('Delta_R'), value('R_local_multiplier')
            r1, r2 = (r1 + delta*r1/(r1 + r2))*multiplier, (r2 + delta*r2/(r1 + r2))*multiplier
        if i_name is not None:
            inertance = value(i_name)
            warning(f"terminal {module} ({bc_type}) has an inertance I_T = {inertance:g} J s2/m6 in series with its distal "
                    f"resistance, which the RCR terminal of the 1D solver does not have (time constant I_T/R_T2 = "
                    f"{inertance/r2:.3g} s): the two models differ by it")
        u0 = (value('q_init') - value('q_us'))/c + u_ext
        if abs(u0*10. - p_ini) > REL_TOL*abs(p_ini):
            warning(f"terminal {module} starts at u = {u0:g} Pa, the RCR terminal at PiniA = {p_ini/10.:g} Pa (initial "
                    f"pressure of the 1D vessels): set q_init_{module} = q_us + C_T (PiniA - u_ext) = "
                    f"{value('q_us') + c*(p_ini/10. - u_ext):.10g} m3 for the same initial state")
        terminals.append((row, vessel, module, r1, r2, c, u_out, u_ext))
    if not terminals:
        error(f"no coupled node ({COUPLED_NODE}) in {os.path.join(input_dir, node_file)}")
    other = [m for m, r in vessels.items() if r['vessel_type'] not in ('FV1D_vessel', 'inlet_flow') and
             not r['vessel_type'].startswith(VOLUME_SUM_VESSEL_TYPES) and m not in [t[2] for t in terminals]]
    if other:
        error(f"0D modules of {prefix} that are not terminals at 1D outlets: {', '.join(other)}: the fully 1D model would "
              "not be the same model")

    # one R_T_frac and one outlet pressure for all the terminals (the 1D solver takes one value of each)
    fracs = [t[3]/(t[3] + t[4]) for t in terminals]
    p_outs = [t[6] - t[7] for t in terminals] # u_out - u_ext: the RCR terminal has no external pressure
    if max(fracs) - min(fracs) > REL_TOL*max(fracs):
        error("the terminals have different fractions R_T1/(R_T1 + R_T2) ("
              + ', '.join(f'{t[2]}: {f:.6g}' for t, f in zip(terminals, fracs))
              + "): the 1D solver takes one value of R_T_frac for all the RCR terminals")
    if max(p_outs) - min(p_outs) > REL_TOL*max(1., max(abs(p) for p in p_outs)):
        error("the terminals have different outlet pressures u_out - u_ext (" + ', '.join(
              f'{t[2]}: {p:g} Pa' for t, p in zip(terminals, p_outs)) + "): the 1D solver takes one Pout for all of them")
    if any(abs(t[7]) > 0. for t in terminals):
        warning("terminals with u_ext != 0: the RCR terminal has no external pressure; its pressure is u = u_C + u_ext and "
                "its outlet pressure Pout = u_out - u_ext, so that the flows are the same")

    # the run folder
    if os.path.exists(run_dir):
        if not args.overwrite:
            error(f"{run_dir} exists: give --overwrite to replace it")
        shutil.rmtree(run_dir)
    out_inputs = os.path.join(run_dir, 'input_files')
    os.makedirs(out_inputs)
    new_vess, new_node, new_name = (f'vess_{new_prefix}.txt', f'nodes_{new_prefix}.txt', f'names_{new_prefix}.csv')
    for row, vessel, module, r1, r2, c, u_out, u_ext in terminals:
        vess[row, 6] = (r1 + r2)*1.0e-5 # [Pa s/m3] -> [dyne s/cm5]
        vess[row, 7] = c*1.0e5 # [m3/Pa] -> [cm5/dyne]
    nodes[nodes[:, 1] == COUPLED_NODE, 1] = TERMINAL_NODE
    integer_columns = {0, 1, 2, vess.shape[1] - 1} # IDs, nodes and the art/ven type
    with open(os.path.join(out_inputs, new_vess), 'w') as f:
        f.write(vess_header + '\n')
        for row in vess:
            f.write(' '.join(str(int(x)) if j in integer_columns else f'{x:.18e}' for j, x in enumerate(row)) + ' \n')
    with open(os.path.join(out_inputs, new_node), 'w') as f:
        f.write(node_header + '\n')
        for row in nodes:
            f.write(' '.join(str(int(x)) if j < 2 else f'{x:.18e}' for j, x in enumerate(row)) + ' \n')
    shutil.copyfile(os.path.join(input_dir, name_file), os.path.join(out_inputs, new_name))

    fv_ord = int(get('numerics', 'FVord', '2'))
    config.set('network', 'networkName', new_prefix)
    config.set('network', 'testFold', run_dir + '/')
    config.set('network', 'inputFold', 'NA')
    config.set('network', 'inputFoldName', 'input_files')
    config.set('network', 'vessFile', new_vess)
    config.set('network', 'nodeFile', new_node)
    config.set('network', 'nameFile', new_name)
    for key in ('couple_to_0d', 'compute_tot_volume'):
        config.remove_option('network', key)
    config.set('BCs', 'nOut', str(len(terminals)))
    config.set('BCs', 'outflowIdxs', ' '.join(str(int(vess[t[0], 0])) for t in terminals))
    config.set('BCs', 'termType', 'RCR')
    config.set('BCs', 'R_T_frac', repr(fracs[0]))
    config.set('BCs', 'Pout', repr(p_outs[0]*10.)) # [Pa] -> [dyne/cm2]
    config.set('BCs', 'Qout', '0.0')
    if not config.has_section('calibration'):
        config.add_section('calibration')
    config.set('calibration', 'useImpedance', '0')
    config.set('numerics', 'ODEord', '4' if fv_ord == 2 else '1')
    config.set('numerics', 'ODEsolver', 'RK4' if fv_ord == 2 else 'explEul')
    pre_time = float(inputs.get('pre_time') or 0.)
    config.set('results', 'tSaveIni', repr(pre_time))
    with open(os.path.join(run_dir, 'input.ini'), 'w') as f:
        f.write(f"# fully 1D counterpart of the hybrid model {prefix}, made by src/utilities/{NAME}.py from\n"
                f"# {ini_path}: its 0D terminals replaced by RCR terminals of the 1D solver\n")
        config.write(f)

    print(f"{NAME}: fully 1D model {new_prefix} written to {run_dir}/, from {prefix}:")
    for row, vessel, module, r1, r2, c, u_out, u_ext in terminals:
        print(f"    outlet of {vessel}: RCR terminal for {module} ({vessels[module]['BC_type']}): R_T1 = {r1:.6g}, "
              f"R_T2 = {r2:.6g} Pa s/m3, C_T = {c:.6g} m3/Pa")
    print(f"    R_T_frac = {fracs[0]:.10g}, Pout = {p_outs[0]:g} Pa; ODE solver of the RCR terminals: "
          f"{config.get('numerics', 'ODEsolver')}")
    solver = inputs.get('solver_1d_path') or 'run1DBFmodel.py'
    print(f"run it with: python {solver} --initFile {os.path.join(run_dir, 'input.ini')}")


if __name__ == '__main__':
    main()
