'''
Created on 29/10/2021

@author: Finbar Argus, Gonzalo D. Maso Talou
'''


import sys
from parsers.PrimitiveParsers import CSVFileParser, JSONFileParser
from models.LumpedModels import CVS0DModel
from checks.LumpedModelChecks import LumpedCompositeCheck, LumpedBCVesselCheck, LumpedIDParamsCheck, LumpedPortVariableCheck
from generators.coupling_ports_1d0d import coupled_variables_1d0d, CouplingPortError
import pandas as pd
import numpy as np
import json
import re
import os

generator_resources_dir_path = os.path.join(os.path.dirname(__file__), '../generators/resources')
base_dir = os.path.join(os.path.dirname(__file__), '../..')
# vessel_type prefixes of the volume sum modules (e.g., sum_blood_vol(_2), volume_sum(_2)): they connect to the modules they
# sum through volume_ports only, never through a vessel_port
VOLUME_SUM_VESSEL_TYPES = ('volume_sum', 'sum_blood_vol')


class CSV0DModelParser(object):
    '''
    Creates a 0D model representation from a vessel and a parameter CSV files.
    '''
    def __init__(self, inp_data_dict, parameter_id_dir=None):
        
        self.vessel_filename = inp_data_dict['vessels_csv_abs_path']
        self.vessel_filename_0d = None
        self.vessel_filename_1d = None
        if (inp_data_dict['model_type'] == 'cpp' and inp_data_dict['couple_to_1d']):
            self.vessel_filename_0d = inp_data_dict['vessels_0d_csv_abs_path']
            self.vessel_filename_1d = inp_data_dict['vessels_1d_csv_abs_path']
            
        self.parameter_filename = inp_data_dict['parameters_csv_abs_path']
        self.external_modules_dir = inp_data_dict['external_modules_dir']
        self.parameter_id_dir = parameter_id_dir
        self.module_config_dir = generator_resources_dir_path
        self.module_config_user_dir = os.path.join(base_dir, 'module_config_user')
        self.csv_parser = CSVFileParser()
        self.json_parser = JSONFileParser()

        self.conn_1d_0d_info = None
        self.bc_modules_1d = None
        self.material_modules_1d = None

    @staticmethod
    def __exit_uncoupled_bc(name_0d, vessel_type_0d, BC_type_0d, vess1d, side_1d):
        # A 0d module next to a 1d vessel is coupled to it through a pressure or flow bc on that side: its BC_type must
        # start with pp, vp, pv or vv (e.g. not nn, as the boundary modules).
        before_after = "before the inlet" if side_1d == "inlet" else "after the outlet"
        print(f"ERROR :: the 0D module {name_0d} (vessel_type {vessel_type_0d}, BC_type {BC_type_0d}) {before_after} of 1D vessel "
              f"{vess1d} has no pressure or flow boundary condition on that side (its BC_type must start with pp, vp, pv or "
              f"vv to be coupled to a 1D vessel). A boundary condition of a 1D vessel is given by an inlet_flow or "
              f"inlet_pressure module before its inlet, or an outlet_flow or outlet_pressure module after its outlet.")
        sys.exit(1)

    def split_0d_1d_vessel_array(self):
        # read as the 0d vessel array is read (get_data_as_dataframe_multistrings() in PrimitiveParsers.py): the spaces
        # around the column names and the values are ignored, and so is a comma at the end of the rows (index_col=False)
        vessels_df = pd.read_csv(self.vessel_filename, header=0, dtype=str, na_filter=False, index_col=False)
        vessels_df = vessels_df.fillna('') # fields missing at the end of a row
        vessels_df = vessels_df.rename(columns=lambda x: x.strip())
        vessels_df = vessels_df.apply(lambda column: column.str.strip())
        missing_columns = [c for c in ('name', 'BC_type', 'vessel_type', 'inp_vessels', 'out_vessels') if c not in vessels_df.columns]
        if missing_columns:
            print(f"split_0d_1d_vessel_array :: ERROR: the vessel array {self.vessel_filename} has no column "
                  f"{', '.join(missing_columns)} (its columns: {', '.join(vessels_df.columns)})")
            sys.exit(1)

        def append_row(df, name, BC_type, vessel_type, inp_vessels, out_vessels):
            # new row of a vessel array, by column name: the other columns of the vessel array (if any) are kept, empty
            row = {column: '' for column in df.columns}
            row.update({'name': name, 'BC_type': BC_type, 'vessel_type': vessel_type, 'inp_vessels': inp_vessels,
                        'out_vessels': out_vessels})
            df.loc[len(df)] = pd.Series(row)
        
        vessels_rows_0d = []
        vessels_rows_1d = []
        for _, row in vessels_df.iterrows():
            if row["vessel_type"]=="FV1D_vessel":
                vessels_rows_1d.append(row)
            else:
                vessels_rows_0d.append(row)

        vessels_df_0d = pd.DataFrame(vessels_rows_0d, columns=vessels_df.columns)
        vessels_df_1d = pd.DataFrame(vessels_rows_1d, columns=vessels_df.columns)

        vessels_df_0d = vessels_df_0d.reset_index(drop=True)
        vessels_df_1d = vessels_df_1d.reset_index(drop=True)
        if vessels_df_1d.empty:
            print(f"split_0d_1d_vessel_array :: ERROR: couple_to_1d is True in the user inputs, but the vessel array "
                  f"{self.vessel_filename} has no 1D vessel (vessel_type FV1D_vessel): add the 1D vessels, or set "
                  "couple_to_1d: False for a 0D model")
            sys.exit(1)
        #XXX Bea: I think I need the code below for compatibility with Finbar's original code
        # where he was assuming that the names of 1d vessels connected to 0d modules were always of format "FV1D_#", or "FV1D_##", or "FV1D_###", etc
        # but still, I dont think this would always work
        # I think my code should now be more general, as it doesnt require 1D FV vessel names to be of that specific format
        # i.e., no need of a numeric index at the end of the vessel name
        # Only when all the 1d vessels are named FV1D_<n>: they are then ordered by n. Otherwise (e.g. FV1D_1 together with
        # vessels with other names), they keep the order of the vessel array.
        fv1d_numbers = vessels_df_1d['name'].str.extract(r'^FV1D_(\d+)$')[0]
        if fv1d_numbers.notna().all():
            vessels_df_1d['order'] = fv1d_numbers.astype(int)
            # sort by numeric suffix
            vessels_df_1d = vessels_df_1d.sort_values('order', kind='stable').drop(columns='order').reset_index(drop=True)
        
        
        #XXX Deal with volume_sum module (if present)
        # idxBVsum_list = vessels_df_0d.index[vessels_df_0d["vessel_type"]=='volume_sum']
        idxBVsum_list = vessels_df_0d.index[vessels_df_0d["vessel_type"].str.startswith(VOLUME_SUM_VESSEL_TYPES)]
        if len(idxBVsum_list)==0:
            print("NO volume_sum module found.")
            pass
        
        elif len(idxBVsum_list)>1:
            idxBVsumTot = -1
            for k in range(len(idxBVsum_list)):
                idxBVsum = idxBVsum_list[k]
                inp_vess_BVsum =  vessels_df_0d.at[idxBVsum,"inp_vessels"].split()
                out_vess_BVsum =  vessels_df_0d.at[idxBVsum,"out_vessels"].split()
                if len(inp_vess_BVsum)>0 and len(out_vess_BVsum)==0:
                    idxBVsumTot = idxBVsum
                    break
            print(f"Multiple volume_sum modules found. Total volume_sum module found with input modules : {vessels_df_0d.at[idxBVsumTot,'inp_vessels']}")
            N1d = vessels_df_1d.shape[0]
            if N1d>0:
                name_BVsumTot =  vessels_df_0d.at[idxBVsumTot,"name"]
                append_row(vessels_df_0d, 'volume_sum_1D', 'nn', 'FV1D_volume_sum', '', name_BVsumTot)

                for k in range(len(idxBVsum_list)):
                    idxBVsum = idxBVsum_list[k]
                    name_BVsum =  vessels_df_0d.at[idxBVsum,"name"]

                    inp_vess_BVsum =  vessels_df_0d.at[idxBVsum,"inp_vessels"].split()
                    inp_vess_BVsum_new = []

                    for i in range(len(inp_vess_BVsum)):
                        inp_vess = inp_vess_BVsum[i]
                        inp_vess_is_0d = -1
                        for j in range(vessels_df_0d.shape[0]):
                            if vessels_df_0d.at[j,"name"]==inp_vess:
                                inp_vess_is_0d = 1
                                break
                        if inp_vess_is_0d==1:
                            inp_vess_BVsum_new.append(inp_vess)
                        else:
                            for j in range(vessels_df_1d.shape[0]):
                                if vessels_df_1d.at[j,"name"]==inp_vess:
                                    out_vess_1d =  vessels_df_1d.at[j,"out_vessels"].split()
                                    if name_BVsum in out_vess_1d:
                                        out_vess_1d = [out_vess for out_vess in out_vess_1d if out_vess != name_BVsum]
                                        vessels_df_1d.at[j,"out_vessels"] = ' '.join(out_vess_1d)
                                        break

                    if idxBVsum == idxBVsumTot:
                        inp_vess_BVsum_new.append('volume_sum_1D')
                    vessels_df_0d.at[idxBVsum,"inp_vessels"] = ' '.join(inp_vess_BVsum_new)

                idxBVsum_drop = []
                for k in range(len(idxBVsum_list)):
                    idxBVsum = idxBVsum_list[k]
                    name_BVsum =  vessels_df_0d.at[idxBVsum,"name"]
                    inp_vess_BVsum =  vessels_df_0d.at[idxBVsum,"inp_vessels"].split()

                    if len(inp_vess_BVsum)==0:
                        inp_vess_BVsumTot =  vessels_df_0d.at[idxBVsumTot,"inp_vessels"].split()
                        inp_vess_BVsumTot = [inp_vess for inp_vess in inp_vess_BVsumTot if inp_vess != name_BVsum]
                        vessels_df_0d.at[idxBVsumTot,"inp_vessels"] = ' '.join(inp_vess_BVsumTot)
                        idxBVsum_drop. append(idxBVsum)

                if len(idxBVsum_drop)>0:
                    vessels_df_0d = vessels_df_0d.drop(index=idxBVsum_drop).reset_index(drop=True)

        elif len(idxBVsum_list)==1:
            idxBVsum = idxBVsum_list[0]
            print(f"volume_sum module found with input modules : {vessels_df_0d.at[idxBVsum,'inp_vessels']}")
            N1d = vessels_df_1d.shape[0]
            if N1d>0:
                name_BVsum =  vessels_df_0d.at[idxBVsum,"name"]
                append_row(vessels_df_0d, 'volume_sum_1D', 'nn', 'FV1D_volume_sum', '', name_BVsum)

                inp_vess_BVsum =  vessels_df_0d.at[idxBVsum,"inp_vessels"].split()
                inp_vess_BVsum_new = []

                for i in range(len(inp_vess_BVsum)):
                    inp_vess = inp_vess_BVsum[i]
                    inp_vess_is_0d = -1
                    for j in range(vessels_df_0d.shape[0]):
                        if vessels_df_0d.at[j,"name"]==inp_vess:
                            inp_vess_is_0d = 1
                            break
                    if inp_vess_is_0d==1:
                        inp_vess_BVsum_new.append(inp_vess)
                    else:
                        for j in range(vessels_df_1d.shape[0]):
                            if vessels_df_1d.at[j,"name"]==inp_vess:
                                out_vess_1d =  vessels_df_1d.at[j,"out_vessels"].split()
                                if name_BVsum in out_vess_1d:
                                    out_vess_1d = [out_vess for out_vess in out_vess_1d if out_vess != name_BVsum]
                                    vessels_df_1d.at[j,"out_vessels"] = ' '.join(out_vess_1d)
                                    break

                inp_vess_BVsum_new.append('volume_sum_1D')
                vessels_df_0d.at[idxBVsum,"inp_vessels"] = ' '.join(inp_vess_BVsum_new)


        # Vessel-property modules of the 1d vessels (vessel_type material_prop_..., e.g. K_tube_<vessel>): the tube law of a
        # 1d vessel is managed by the 1d solver, which takes its wall properties from the parameters of the module
        # K_tube_<vessel> (E_K_tube_<vessel> and h_0_K_tube_<vessel>, see Python1DModelFilesGenerator.py; its wall viscosity
        # K_m_K_tube_<vessel> is not used, the 1d solver has no wall viscosity model), and from the global constants of its wave speed law for a material_prop_..._fromPWV module (see
        # generate1DPythonSimInitFile()). This module is
        # removed from the vessel lists and from the 0d model, and must be named K_tube_<vessel>, in the out_vessels of
        # the vessel, with BC_type nn and the vessel as inp_vessels. Recognised by its name (K_tube_...) or by its
        # vessel_type, so that a vessel-property module named otherwise gets this message, not the ones of the 0d
        # modules coupled to the 1d vessel below.
        # material_modules_1d: 1d vessel name -> vessel_type of its vessel-property module (for the 1d generator)
        def is_vessel_property_module(name):
            rows = vessels_df_0d[vessels_df_0d["name"]==name]
            return len(rows) > 0 and str(rows["vessel_type"].iloc[0]).startswith("material_prop")
        vessel_property_modules_to_drop = []
        self.material_modules_1d = {}
        for i in range(vessels_df_1d.shape[0]):
            vess1d = vessels_df_1d.at[i,"name"]
            for column in ("inp_vessels", "out_vessels"):
                kept = []
                for name in vessels_df_1d.at[i,column].split():
                    if not (name.startswith("K_tube_") or is_vessel_property_module(name)):
                        kept.append(name)
                        continue
                    rows = vessels_df_0d[vessels_df_0d["name"]==name]
                    if len(rows) == 0:
                        print(f"ERROR: entry for {name} module coupled to FV1D_vessel {vess1d} NOT found. Check your vessel array file.")
                        sys.exit(1)
                    problems = []
                    if name != f"K_tube_{vess1d}":
                        problems.append(f"it must be named K_tube_{vess1d}")
                    if column != "out_vessels":
                        problems.append(f"it must be in the out_vessels of {vess1d}, not in its inp_vessels")
                    if rows["BC_type"].iloc[0] != "nn":
                        problems.append(f"its BC_type must be nn, not {rows['BC_type'].iloc[0]}")
                    if rows["inp_vessels"].iloc[0].split()[:1] != [vess1d]:
                        problems.append(f"its inp_vessels must be {vess1d}")
                    if problems:
                        print(f"ERROR :: {name} (vessel_type {rows['vessel_type'].iloc[0]}) is a vessel-property module of 1D "
                              f"vessel {vess1d}, whose wall properties the 1D solver takes from the parameters "
                              f"E_K_tube_{vess1d} and h_0_K_tube_{vess1d}: {'; '.join(problems)}. Check your vessel array file.")
                        sys.exit(1)
                    print(f"WARNING: found {name} module coupled to FV1D_vessel {vess1d}. Removing it for now as tube law of 1D vessels is completely managed in 1D model solver.")
                    vessel_property_modules_to_drop.append(name)
                    self.material_modules_1d[vess1d] = str(rows["vessel_type"].iloc[0])
                vessels_df_1d.at[i,column] = ' '.join(kept)
        if vessel_property_modules_to_drop:
            vessels_df_0d = vessels_df_0d[~vessels_df_0d["name"].isin(vessel_property_modules_to_drop)].reset_index(drop=True)
        # a vessel-property module of a 1d vessel that the vessel does not list would stay in the 0d model
        names_1d_vessels = set(vessels_df_1d["name"])
        for j in range(vessels_df_0d.shape[0]):
            if str(vessels_df_0d.at[j,"vessel_type"]).startswith("material_prop"):
                vessels_of_module = [v for v in vessels_df_0d.at[j,"inp_vessels"].split() if v in names_1d_vessels]
                if vessels_of_module:
                    name = vessels_df_0d.at[j,"name"]
                    print(f"ERROR :: {name} (vessel_type {vessels_df_0d.at[j,'vessel_type']}) is a vessel-property module of 1D "
                          f"vessel {vessels_of_module[0]}, which does not list it: name it K_tube_{vessels_of_module[0]} and add "
                          f"it to the out_vessels of {vessels_of_module[0]}. Check your vessel array file.")
                    sys.exit(1)


        self.conn_1d_0d_info = {}
        N1d0d = 0
        # Boundary modules (inlet_flow, inlet_pressure, outlet_flow, outlet_pressure) next to a 1d vessel are replaced by
        # boundary conditions of the 1d solver. They are dropped from vessels_df_0d after the loop below (not inside it),
        # so that the rows of vessels_df_0d keep their labels 0..n-1 while new rows are appended with loc[len(...)].
        boundary_modules_to_drop = []
        # the boundary modules replaced by boundary conditions of the 1d solver, for the 1d generator (values of the
        # boundary conditions, see generate1DPythonSimInitFile()): (1d vessel name, 'inlet'/'outlet') -> module
        self.bc_modules_1d = {}

        # For now, only one-1d-to-one-0d (or multiple-1d-to-one-0d) connections are allowed and implemented
        #XXX TODO Make this more general
        names_1d = set(vessels_df_1d["name"])
        names_0d = set(vessels_df_0d["name"])
        def is_boundary_module(name, boundary_types):
            # boundary module (e.g. inlet_flow): replaced below by a boundary condition of the 1d solver
            rows = vessels_df_0d[vessels_df_0d["name"]==name]
            return (len(rows) > 0 and rows["vessel_type"].iloc[0].startswith(boundary_types)
                    and rows["BC_type"].iloc[0].startswith("nn"))

        for i in range(vessels_df_1d.shape[0]):
            vess1d = vessels_df_1d.at[i,"name"]
            inp_vessels = vessels_df_1d.at[i,"inp_vessels"].split()
            out_vessels = vessels_df_1d.at[i,"out_vessels"].split()

            # A 1d vessel end can be next to one 0d module only: the 1d solver has one node, and so at most one 1d-0d
            # connection, per vessel end (other 1d vessels can share that node). A boundary module becomes the boundary
            # condition of the 1d vessel end, so it must be alone at that end.
            for side, listed, boundary_types in (("inlet", inp_vessels, ("inlet_flow","inlet_pressure")),
                                                 ("outlet", out_vessels, ("outlet_flow","outlet_pressure"))):
                listed_0d = [name for name in listed if name not in names_1d and name in names_0d]
                boundary = [name for name in listed_0d if is_boundary_module(name, boundary_types)]
                if len(boundary) > 0 and len(listed) > 1:
                    print(f"ERROR :: the {side} of 1D vessel {vess1d} is next to the boundary module {boundary[0]} and to "
                          f"{', '.join(name for name in listed if name != boundary[0])}: a boundary module must be alone at a "
                          f"1D vessel end, as it becomes the boundary condition of that end.")
                    sys.exit(1)
                if len(listed_0d) > 1:
                    print(f"ERROR :: the {side} of 1D vessel {vess1d} is next to the 0D modules {', '.join(listed_0d)}: "
                          f"a 1D vessel end can be next to one 0D module only (one 1d-0d connection per vessel end). "
                          f"Put a single 0D module (e.g. a 0D junction) between {vess1d} and {', '.join(listed_0d)}.")
                    sys.exit(1)

            if len(inp_vessels)>0:
                for inp_vess in inp_vessels:
                    idx1d = vessels_df_1d.index[vessels_df_1d["name"]==inp_vess]
                    if len(idx1d)==1:
                        pass
                    elif len(idx1d)==0:
                        idx0d = vessels_df_0d.index[vessels_df_0d["name"]==inp_vess]
                        if len(idx0d)==1:
                            idx0d_int = idx0d[0]
                            if (vessels_df_0d.at[idx0d_int,"vessel_type"].startswith(("inlet_flow","inlet_pressure"))
                                    and vessels_df_0d.at[idx0d_int,"BC_type"].startswith("nn")):

                                    if vessels_df_0d.at[idx0d_int,"vessel_type"].startswith("inlet_flow"):
                                        vessels_df_1d.at[i,"inp_vessels"] = 'input_flow_BC'
                                    elif vessels_df_0d.at[idx0d_int,"vessel_type"].startswith("inlet_pressure"):
                                        vessels_df_1d.at[i,"inp_vessels"] = 'input_pressure_BC'

                                    self.bc_modules_1d[(vessels_df_1d.at[i,"name"], 'inlet')] = {
                                        'name': inp_vess, 'vessel_type': vessels_df_0d.at[idx0d_int,"vessel_type"],
                                        'BC_type': vessels_df_0d.at[idx0d_int,"BC_type"]}
                                    boundary_modules_to_drop.append(inp_vess)

                            else:
                                # inp_vessels_0d = vessels_df_0d.at[idx0d[0],"inp_vessels"].split()
                                out_vessels_0d = vessels_df_0d.at[idx0d_int,"out_vessels"].split()
                                BC_type_0d = vessels_df_0d.at[idx0d_int,"BC_type"]
                                BC_type_1d = vessels_df_1d.at[i,"BC_type"]
                                if vess1d in out_vessels_0d:
                                    port_0d = -1 
                                    if BC_type_0d.startswith(("pp","vp")):
                                        bc_0d = 1 # pressure bc
                                        port_0d = 0 # flow port
                                        # if BC_type_1d=="nn":
                                        #     BC_type_1d = "vv"
                                    elif BC_type_0d.startswith(("pv","vv")):
                                        bc_0d = 0 # flow bc
                                        port_0d = 1 # pressure port
                                        # if BC_type_1d=="nn":
                                        #     BC_type_1d = "pv" 
                                    else: # e.g. nn: no pressure or flow bc on the side of the 1d vessel
                                        self.__exit_uncoupled_bc(inp_vess, vessels_df_0d.at[idx0d_int,"vessel_type"], BC_type_0d,
                                                                 vess1d, "inlet")
                                    self.conn_1d_0d_info[str(N1d0d+1)] = {"vess1d_idx": i,
                                                                        "vess1d_name": vess1d,
                                                                        "vess1d_bc_in0_or_out1": 0,
                                                                        "vess0d_name": inp_vess, # replaced by vess0d_idx after the loop
                                                                        "vess0d_idx": -1,
                                                                        "cellml_idx": -1,
                                                                        "cellml_bc_in0_or_out1": 1,
                                                                        "cellml_bc_flow0_or_press1": bc_0d,
                                                                        "port_idx": -1,
                                                                        "port_flow0_or_press1": port_0d,
                                                                        "port_state0_or_var1": -1,
                                                                        "R_T_variable_idx": -1}
                                        
                                    found_idx1d = -1
                                    for j in range(vessels_df_0d.shape[0]):
                                        if vessels_df_0d.at[j,"name"]==vess1d:
                                            found_idx1d = j
                                            break
                                    if found_idx1d == -1:
                                        append_row(vessels_df_0d, vess1d,
                                                   BC_type_1d,
                                                   vessels_df_1d.at[i,"vessel_type"],
                                                   vessels_df_1d.at[i,"inp_vessels"],
                                                   '')
                                    else:
                                        if vessels_df_0d.at[found_idx1d,"inp_vessels"]=='':
                                            vessels_df_0d.at[found_idx1d,"inp_vessels"] = vessels_df_1d.at[i,"inp_vessels"]

                                    N1d0d += 1
                                else:
                                    print(f"ERROR :: {inp_vess} found in inp_vessels of 1D vessel {vess1d}, but {vess1d} not found in out_vessels_0d of 0D vessel {inp_vess}")
                                    sys.exit(1)
                        elif len(idx0d)==0:
                            print(f"ERROR :: no index found for {inp_vess} in 1D or 0D vessel array")
                            sys.exit(1)
                        elif len(idx0d)>1:
                            print(f"ERROR :: more than one index found for {inp_vess} in 0D vessel array")
                            sys.exit(1)
                    else: # TODO
                        print(f"ERROR :: more than one index found for {inp_vess} in 1D vessel array")
                        sys.exit(1)

            if len(out_vessels)>0:
                for out_vess in out_vessels:
                    idx1d = vessels_df_1d.index[vessels_df_1d["name"]==out_vess]
                    if len(idx1d)==1:
                        pass
                    elif len(idx1d)==0:
                        idx0d = vessels_df_0d.index[vessels_df_0d["name"]==out_vess]
                        if len(idx0d)==1:
                            idx0d_int = idx0d[0]
                            if (vessels_df_0d.at[idx0d_int,"vessel_type"].startswith(("outlet_flow","outlet_pressure"))
                                    and vessels_df_0d.at[idx0d_int,"BC_type"].startswith("nn")):

                                    if vessels_df_0d.at[idx0d_int,"vessel_type"].startswith("outlet_flow"):
                                        vessels_df_1d.at[i,"out_vessels"] = 'output_flow_BC'
                                    elif vessels_df_0d.at[idx0d_int,"vessel_type"].startswith("outlet_pressure"):
                                        vessels_df_1d.at[i,"out_vessels"] = 'output_pressure_BC'

                                    self.bc_modules_1d[(vessels_df_1d.at[i,"name"], 'outlet')] = {
                                        'name': out_vess, 'vessel_type': vessels_df_0d.at[idx0d_int,"vessel_type"],
                                        'BC_type': vessels_df_0d.at[idx0d_int,"BC_type"]}
                                    boundary_modules_to_drop.append(out_vess)
                            
                            else:
                                inp_vessels_0d = vessels_df_0d.at[idx0d_int,"inp_vessels"].split()
                                # out_vessels_0d = vessels_df_0d.at[idx0d[0],"out_vessels"].split()
                                BC_type_0d = vessels_df_0d.at[idx0d_int,"BC_type"]
                                BC_type_1d = vessels_df_1d.at[i,"BC_type"]
                                if vess1d in inp_vessels_0d:
                                    port_0d = -1
                                    if BC_type_0d.startswith(("pp","pv")):
                                        bc_0d = 1 # pressure bc
                                        port_0d = 0 # flow port
                                        # if BC_type_1d=="nn":
                                        #     BC_type_1d = "vv"
                                    elif BC_type_0d.startswith(("vp","vv")):
                                        bc_0d = 0 # flow bc
                                        port_0d = 1 # pressure port 
                                        # if BC_type_1d=="nn":
                                        #     BC_type_1d = "vp"
                                    else: # e.g. nn: no pressure or flow bc on the side of the 1d vessel
                                        self.__exit_uncoupled_bc(out_vess, vessels_df_0d.at[idx0d_int,"vessel_type"], BC_type_0d,
                                                                 vess1d, "outlet")
                                    self.conn_1d_0d_info[str(N1d0d+1)] = {"vess1d_idx": i,
                                                                        "vess1d_name": vess1d,
                                                                        "vess1d_bc_in0_or_out1": 1,
                                                                        "vess0d_name": out_vess, # replaced by vess0d_idx after the loop
                                                                        "vess0d_idx": -1,
                                                                        "cellml_idx": -1,
                                                                        "cellml_bc_in0_or_out1": 0,
                                                                        "cellml_bc_flow0_or_press1": bc_0d,
                                                                        "port_idx": -1,
                                                                        "port_flow0_or_press1": port_0d,
                                                                        "port_state0_or_var1": -1,
                                                                        "R_T_variable_idx": -1}
                                    
                                    found_idx1d = -1
                                    for j in range(vessels_df_0d.shape[0]):
                                        if vessels_df_0d.at[j,"name"]==vess1d:
                                            found_idx1d = j
                                            break
                                    if found_idx1d == -1:
                                        append_row(vessels_df_0d, vessels_df_1d.at[i,"name"],
                                                   BC_type_1d,
                                                   vessels_df_1d.at[i,"vessel_type"],
                                                   '',
                                                   vessels_df_1d.at[i,"out_vessels"])
                                    else:
                                        if vessels_df_0d.at[found_idx1d,"out_vessels"]=='':
                                            vessels_df_0d.at[found_idx1d,"out_vessels"] = vessels_df_1d.at[i,"out_vessels"]
                                    
                                    N1d0d += 1
                                else: 
                                    print(f"ERROR :: {out_vess} found in out_vessels of 1D vessel {vess1d}, but {vess1d} not found in inp_vessels_0d of 0D vessel {out_vess}")
                                    sys.exit(1)
                        elif len(idx0d)==0:
                            print(f"ERROR :: no index found for {out_vess} in 1D or 0D vessel array")
                            sys.exit(1)
                        elif len(idx0d)>1:
                            print(f"ERROR :: more than one index found for {out_vess} in 0D vessel array")
                            sys.exit(1)
                    else:
                        print(f"ERROR :: more than one index found for {out_vess} in 1D vessel array")
                        sys.exit(1)

        # Drop the boundary modules replaced by 1d boundary conditions, and only then set the index of the 0d module of
        # each connection: vess0d_idx is the position of the module in the final vessels_df_0d, which is written to
        # vessel_filename_0d and read back by the generators (they compare it with the row positions of that file).
        # Setting it during the loop would leave it one row off for the modules below a dropped one.
        vessels_df_0d = vessels_df_0d[~vessels_df_0d["name"].isin(boundary_modules_to_drop)].reset_index(drop=True)
        position_0d = {name: k for k, name in enumerate(vessels_df_0d["name"])}
        for conn in self.conn_1d_0d_info.values():
            # pop() method removes an item from a collection and returns its value,
            # so that the name is not written to the json file,
            # and the index is used instead by the generators
            conn["vess0d_idx"] = position_0d[conn.pop("vess0d_name")]

        print(f"Number of one-to-one 1D-0D connections: {N1d0d}")
        if N1d0d == 0:
            # the coupled solvers need at least one: the 0d solver sends the times of its evaluations (and, with no
            # connection at all, its time steps) with the values of the one-to-one connections
            print(f"split_0d_1d_vessel_array :: ERROR: no 0D module is coupled to a 1D vessel in {self.vessel_filename} "
                  "(every end of the 1D vessels is a 1D junction or a boundary condition of the 1D solver). NOTE: a coupled "
                  "model without one-to-one 1D-0D connections (with no connection at all, or only global ones such as "
                  "the volume sum) is not implemented yet: couple at least one 0D module to the inlet or outlet of a 1D "
                  "vessel")
            sys.exit(1)
        N1d0d_one_to_one = N1d0d
        
        # Then, add 'global' connections, such as the one for volume sum
        # here we could add other 'special' global connections
        # we are assuming that all these special connections are stored at the of the self.conn_1d_0d_info structure and corresponding file
        for i in range(vessels_df_0d.shape[0]):
            if vessels_df_0d.at[i,"vessel_type"]=='FV1D_volume_sum':
                # sumBV0d = vessels_df_0d.at[i,"out_vessels"].split()[0]
                # idx0d = vessels_df_0d.index[vessels_df_0d["name"]==sumBV0d]
                self.conn_1d_0d_info[str(N1d0d+1)] = {"vess1d_idx": -1,
                                                    "vess1d_bc_in0_or_out1": -1,
                                                    "vess0d_idx": i,
                                                    "cellml_idx": -1,
                                                    "cellml_bc_in0_or_out1": -1,
                                                    "cellml_bc_flow0_or_press1": -1,
                                                    "port_idx": -1,
                                                    "port_flow0_or_press1": -1,
                                                    "port_state0_or_var1": -1,
                                                    "R_T_variable_idx": -1,
                                                    "port_volume_sum": 1}
                N1d0d += 1
        
        print(f"Number of global 1D-0D connections: {N1d0d - N1d0d_one_to_one}")
        # if N1d0d>0:
        #     print(self.conn_1d_0d_info)
        
        # <file_prefix>_coupler1d0d_unfinished.json, next to the split vessel arrays (folder of the generated model)
        idx_last = self.vessel_filename.rfind("vessel_array")
        json_filename = os.path.join(os.path.dirname(self.vessel_filename_0d),
                                     os.path.basename(self.vessel_filename[:idx_last]) + "coupler1d0d_unfinished.json")
        with open(json_filename, "w") as f:
            # vess1d_name is used only by the generators (the coupler reads this file as integer values only)
            json.dump({k: {kk: vv for kk, vv in conn.items() if kk != "vess1d_name"}
                       for k, conn in self.conn_1d_0d_info.items()}, f, indent=4)

        # print("0D vessel array", vessels_df_0d.head())
        # print("1D vessel array", vessels_df_1d.head())
        # print("\n")
        
        vessels_df_0d.to_csv(self.vessel_filename_0d, index=None, header=True) # or index=False
        vessels_df_1d.to_csv(self.vessel_filename_1d, index=None, header=True)



    def load_model(self):
        # TODO if file ending is csv. elif file ending is json
        # TODO create a json_parser
        if self.vessel_filename_0d is None:
            vessels_df = self.csv_parser.get_data_as_dataframe_multistrings(self.vessel_filename, True)
        else:
            self.split_0d_1d_vessel_array()
            vessels_df = self.csv_parser.get_data_as_dataframe_multistrings(self.vessel_filename_0d, True)
        

        # TODO remove the below:
        #  Temporarily we add a pulmonary system if there isnt one defined, this should be defined by
        #   the user but we include this to improve backwards compatitibility.

        # TODO This should check if the vessel_type is heart, not the name
        #  we should be able to call the heart module whatever we want
        if len(vessels_df.loc[vessels_df["name"] == 'heart']) == 1:
            # volume sum modules in the outputs of the heart (e.g. a total blood volume): they take its volume_port, not
            # a vessel_port, so they are not a pulmonary artery and do not count as a second output
            vessel_types = dict(zip(vessels_df["name"], vessels_df["vessel_type"]))
            heart_volume_sums = [name for name in vessels_df.loc[vessels_df["name"] == 'heart'].out_vessels.values[0]
                                 if str(vessel_types.get(name, '')).startswith(VOLUME_SUM_VESSEL_TYPES)]
            if len(vessels_df.loc[vessels_df["name"] == 'heart'].out_vessels.values[0]) - len(heart_volume_sums) < 2:
                # if the heart only has one output we assume it doesn't have an output to a pulmonary artery
                # add pulmonary vein and artery to df, summed in the volume sums of the heart (without them, a total
                # blood volume would miss the pulmonary volume, and would not be constant)
                vessels_df.loc[vessels_df.index.max()+1] = ['par', 'vp', 'arterial_simple', ['heart'], ['pvn'] + heart_volume_sums]
                vessels_df.loc[vessels_df.index.max()+1] = ['pvn', 'vp', 'arterial_simple', ['par'], ['heart'] + heart_volume_sums]
                # add pulmonary artery (par) to output of heart and pvn to input (after the volume sums: the vessel_ports
                # of the heart go to its vessel outputs in their order, aorta first, and a volume sum takes none)
                vessels_df.loc[vessels_df["name"] == 'heart'].out_vessels.values[0].append('par')
                vessels_df.loc[vessels_df["name"] == 'heart'].inp_vessels.values[0].append('pvn')
                for name in heart_volume_sums:
                    vessels_df.loc[vessels_df["name"] == name].inp_vessels.values[0].extend(['par', 'pvn'])
                print("No pulmonary artery in the outputs of the heart: the pulmonary circulation (par, pvn) is added"
                      + (f", and summed in {', '.join(heart_volume_sums)}" if heart_volume_sums else ""))
        elif len(vessels_df.loc[vessels_df["name"] == 'heart']) == 0:
            pass
        else:
            print('cannot have 2 hearts or more, we dont model octopii')
            sys.exit(1)


        module_df = self.json_parser.json_to_dataframe_with_user_dir(self.module_config_dir, self.module_config_user_dir, self.external_modules_dir)
        
        # Check for repeated entries of vessel_type and BC_type in module_df
        duplicates = module_df[module_df.duplicated(subset=["vessel_type", "BC_type"], keep=False)]
        if not duplicates.empty:
            print("ERROR: Repeated entries of vessel_type and BC_type found in module_config.json:")
            print(duplicates)
            sys.exit(1)
         
        # add module info to each row of vessel array
        self.json_parser.append_module_config_info_to_vessel_df(vessels_df, module_df)

        ports_columns = ["entrance_ports", "exit_ports", "general_ports"]
        for col in ports_columns:
            vessels_df[col] = vessels_df[col].apply(lambda x: [] if x == "None" else x)

        # TODO change to using a pandas dataframe
        parameters_array_orig = self.csv_parser.get_data_as_nparray(self.parameter_filename, True)
        # Reduce parameters_array so that it only includes the required parameters for
        # this vessel_array.
        # This will output True if all the required parameters have been defined and
        # False if they have not.
        # TODO change reduce_parameters_array to be automatic with respect to the modules
        parameters_array = self.__reduce_parameters_array(parameters_array_orig, vessels_df)
        # this vessel_array
        if self.parameter_id_dir:
            param_id_name_and_vals, param_id_date = self.csv_parser.get_param_id_params_as_lists_of_tuples(
                self.parameter_id_dir)
        else:
            param_id_name_and_vals = None
            param_id_date= None

        model_0D = CVS0DModel(vessels_df,parameters_array,
                              param_id_name_and_vals=param_id_name_and_vals,
                              param_id_date=param_id_date)

        # get the allowable types from the modules_config.json file
        model_0D.possible_vessel_BC_types = list(set(list(zip(module_df["vessel_type"].to_list(), module_df["BC_type"].to_list()))))
        
        if self.parameter_id_dir:
            check_list = [LumpedBCVesselCheck(), LumpedPortVariableCheck(), LumpedIDParamsCheck()]
        else:
            check_list = [LumpedBCVesselCheck(), LumpedPortVariableCheck()]

        checker = LumpedCompositeCheck(check_list=check_list)
        checker.execute(model_0D)

        return model_0D

    def __reduce_parameters_array(self, parameters_array_orig, vessels_df):
        # TODO get the required params from the BG modules
        #  maybe have a config file for each module that specifies the cellml model and the required constants
        required_params = []
        # parameters of the variables that the 1d solver sets in the coupled run (see below), filled in when they are not
        # in the parameters file
        params_set_by_1d = []
        num_params = 0
        # Add pulmonary parameters # TODO put this into the for loop when pulmonary vessels are modules
        # TODO include units and model_environment in the appended item so they can be included
        for vessel_tup in vessels_df.itertuples():
            # TODO check that removing this doesn't break anything
            # elif vessel_tup.vessel_type == 'terminal' or vessel_tup.vessel_type == 'terminal2':
            #     str_addon = re.sub('_T$', '', f'_{vessel_tup.name}')
            #     module = 'systemic'
            str_addon = f'_{vessel_tup.name}'
            # add str_addon to param name from module_config if constant
            if (vessel_tup.variables_and_units is None 
                or vessel_tup.variables_and_units=='None' 
                or len(vessel_tup.variables_and_units) == 0):
                continue

            required_params += [(vessel_tup.variables_and_units[i][0] + str_addon,
                                 vessel_tup.variables_and_units[i][1],vessel_tup.variables_and_units[i][3])  for
                                   i in range(len(vessel_tup.variables_and_units)) if
                                   vessel_tup.variables_and_units[i][3] in ['constant']]
            
            # add parameter if it is set as boundary_condition
            required_params += [(vessel_tup.variables_and_units[i][0] + str_addon,
                                 vessel_tup.variables_and_units[i][1],vessel_tup.variables_and_units[i][3])  for
                                   i in range(len(vessel_tup.variables_and_units)) if
                                   vessel_tup.variables_and_units[i][3] in ['boundary_condition']]

            # q_sum of the volume_sum_1D module (added by the parser when a volume_sum module has 1d vessels as inputs) is
            # the blood volume of the 1d vessels: in the coupled run the 1d solver sets it at the start and after every
            # coupling step, so its value in the parameters file is never used. If it is not in the parameters file, it
            # is filled in below instead of being marked EMPTY_MUST_BE_FILLED.
            if vessel_tup.vessel_type == 'FV1D_volume_sum':
                params_set_by_1d += [vessel_tup.variables_and_units[i][0] + str_addon for
                                     i in range(len(vessel_tup.variables_and_units)) if
                                     vessel_tup.variables_and_units[i][3] in ['boundary_condition']]

            # dont add str_addon if global_constant
            required_params += [(vessel_tup.variables_and_units[i][0],
                                 vessel_tup.variables_and_units[i][1],vessel_tup.variables_and_units[i][3])  for
                                i in range(len(vessel_tup.variables_and_units)) if
                                vessel_tup.variables_and_units[i][3] in ['global_constant']]
            # new_global_params = [(vessel_tup.variables_and_units[i][0],
            #                      vessel_tup.variables_and_units[i][1], module)  for
            #                      i in range(len(vessel_tup.variables_and_units)) if
            #                      vessel_tup.variables_and_units[i][3] == 'global_constant' and
            #                      vessel_tup.variables_and_units[i][0] not in required_params]
            # required_params += new_global_params
        # The below params are no longer in the params files.
        # # append global parameters
        # required_params.append([f'beta_g', 'dimensionless', 'systemic'])
        # required_params.append([f'gain_int', 'dimensionless', 'systemic'])
        # num_params += 2

        # The variable that a 0d module coupled to a 1d vessel receives from the 1d solver (the pressure or the flow of its
        # vessel_port at the side of the 1d vessel, see coupled_variables_1d0d(), which the C++ generator also uses) is
        # set by the 1d solver after every coupling step (and is 0 until the first exchange), so its value in the
        # parameters file is never used. If it is a boundary condition (no 0d module sets it) that is not in the
        # parameters file, it is filled in below, as q_sum of the volume_sum_1D module. As in the C++ generator
        # (annotate_cellml()), the 1d vessels coupled to 0d modules are the rows of vessel_type FV1D_vessel.
        names_1d = set(vessels_df.loc[vessels_df["vessel_type"] == "FV1D_vessel", "name"])
        for vessel_tup in vessels_df.itertuples():
            if (vessel_tup.vessel_type == "FV1D_vessel" or vessel_tup.variables_and_units is None
                    or vessel_tup.variables_and_units == 'None' or len(vessel_tup.variables_and_units) == 0):
                continue
            for side, neighbours in (("exit", vessel_tup.out_vessels), ("entrance", vessel_tup.inp_vessels)):
                for vessel_1d in neighbours:
                    if vessel_1d not in names_1d:
                        continue
                    try:
                        coupled = coupled_variables_1d0d(vessels_df, vessel_tup, side, vessel_1d)
                    except CouplingPortError as e:
                        print(f"__reduce_parameters_array :: ERROR: {e}")
                        sys.exit(1)
                    if [coupled['received'], 'boundary_condition'] in [[variable[0], variable[3]] for variable
                                                                         in vessel_tup.variables_and_units]:
                        params_set_by_1d.append(coupled['received'] + f'_{vessel_tup.name}')

        required_params_unique = []
        for entry in required_params:
            if entry not in required_params_unique:
                required_params_unique.append(entry)
        required_params = np.array(required_params_unique)

        parameters_list = []

        for idx, param_tuple in enumerate(required_params):
            actually_exit = False
            try:
                new_entry = parameters_array_orig[np.where(parameters_array_orig["variable_name"] ==
                                                                       param_tuple[0])][0]
                new_entry = [item for item in new_entry]
                if new_entry[1] != param_tuple[1]:
                    print('')
                    print(f'ERROR: units of {new_entry[1]} in parameters.csv file does not \n'
                          f'match with units of {param_tuple[1]} in module_config.json file \n'
                          f'for param {new_entry[0]}, exiting \n')
                    print('')
                    actually_exit = True
                    sys.exit(1)

                new_entry.insert(2, param_tuple[2])
                parameters_list.append(new_entry)
                # overwrite 2 index with local or global, it doesn't matter where the
            except:
                if param_tuple[0] in params_set_by_1d and not actually_exit:
                    new_entry = [param_tuple[0], param_tuple[1], param_tuple[2], '0.0', 'set_by_1d_solver']
                    print(f'{param_tuple[0]} is not in the parameters file: set to 0.0, since the 1d solver sets it '
                          f'in the coupled run')
                else:
                    # the other entries apart from name in this row are left empty
                    new_entry = ([param_tuple[0], param_tuple[1], param_tuple[2],
                                         'EMPTY_MUST_BE_FILLED', 'EMPTY_MUST_BE_FILLED'])
                parameters_list.append(new_entry)
                if actually_exit:
                    sys.exit(1)
        if len(parameters_list) == 0:
            return np.empty((len(parameters_list)),
                                    dtype=[('variable_name', 'U80'), ('units', 'U80'),('const_type', 'U80'),
                                           ('value', 'U80'), ('data_reference', 'U80')])
        elif len(set([len(a) for a in parameters_list])) != 1:
            print('parameters rows are of non consistent length, exiting')
            sys.exit(1)
        parameters_array = np.empty((len(parameters_list)),
                                    dtype=[('variable_name', 'U80'), ('units', 'U80'),('const_type', 'U80'),
                                           ('value', 'U80'), ('data_reference', 'U80')])
        parameters_array['variable_name'] = np.array(parameters_list)[:,0]
        parameters_array['units'] = np.array(parameters_list)[:,1]
        parameters_array['const_type'] = np.array(parameters_list)[:,2]
        parameters_array['value'] = np.array(parameters_list)[:,3]
        parameters_array['data_reference'] = np.array(parameters_list)[:,4]
        return parameters_array





