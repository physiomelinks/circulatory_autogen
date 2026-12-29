'''
@author: Finbar J. Argus
'''

import copy
import numpy as np
import os
import sys
import math as math
import time
import matplotlib
from libcuflynx.errors import CAInputError
from libcuflynx.utilities.mpl_backend import use_agg_unless_interactive
use_agg_unless_interactive()
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
from libcuflynx.utilities import cuflynx_study
from libcuflynx.parsers.PrimitiveParsers import scriptFunctionParser
# Not `from mpi4py import MPI`: that import initialises MPI and registers an
# atexit MPI_Finalize, and with no launcher present that finalise is what aborts
# on macOS when a NIC goes away (#396). get_MPI hands back the real
# mpi4py.MPI under mpiexec -- a multi-rank run is unchanged -- and a one-rank
# stub otherwise, so a serial run never opens MPI at all.
from libcuflynx.utilities.mpi_utils import get_MPI as _get_MPI

MPI = _get_MPI()
import re
from numpy import genfromtxt
from importlib import import_module
import csv
from datetime import date
# from skopt import gp_minimize, Optimizer
from libcuflynx.parsers.PrimitiveParsers import CSVFileParser
import pandas as pd
import json
import math
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser, check_dt_solver_and_max_step
from libcuflynx.parsers.PrimitiveParsers import analysis_options

#: the local SA's signed relative coefficients, d ln(feature) / d ln(param), rows labelled as
#: the Sobol indices' outputs
LOCAL_SIGNED_FILE = 'local_sensitivity_signed.csv'


def sa_method_choices():
    """The sensitivity-analysis ``method`` values, read from the discoverable schema
    (``ANALYSIS_OPTIONS['sensitivity_analysis']`` in parsers.PrimitiveParsers) rather than
    hardcoded, so the dispatch, its error message and the docs stay in step with CUFLynx."""
    for opt in analysis_options('sensitivity_analysis'):
        if opt['name'] == 'method':
            return list(opt.get('choices', []))
    return []
import warnings
warnings.filterwarnings( "ignore", module = "matplotlib/..*" )
from libcuflynx.sensitivity_analysis.sobolSA import sobol_SA
from libcuflynx.param_id import prediction_features
from libcuflynx.sensitivity_analysis.sobol_ranking import rank_sobol_parameters

GREEN = '\033[92m'
CYAN = '\033[36m'
RED = '\033[31m'
# ANSI escape code to reset the color back to the terminal's default
RESET = '\033[0m'

class SensitivityAnalysis():
    """Variance-based (Sobol) global sensitivity analysis for a 0D model.

    Wraps the Sobol SA manager and coordinates loading observation data,
    selecting parameters, running the analysis, and ranking the most impactful
    parameters. Construct from a config dict with
    [`init_from_dict`][sensitivity_analysis.sensitivityAnalysis.SensitivityAnalysis.init_from_dict].

    Typical flow::

        sa = SensitivityAnalysis.init_from_dict(inp)
        sa.set_ground_truth_data(obs_data_dict)
        sa.set_params_for_id(params_for_id_dict)
        sa.run_sensitivity_analysis(sa_options)
        top = sa.choose_most_impactful_params_sobol(top_n=5, index_type='ST')

    Args:
        model_path: Path to the generated model file.
        model_type: ``'cellml'``, ``'python'`` or ``'casadi_python'``.
        file_name_prefix: Model name prefix.
        sa_options: SA options dict (``method``, ``sample_type``,
            ``num_samples``, ``output_dir``).
        DEBUG: Enable debug behaviour.
        param_id_output_dir: Root output directory.
        resources_dir: Directory holding input resources.
        model_out_names: Optional explicit list of model output variable names.
        solver_info: Solver config dict.
        dt: Output sampling step (s).
        optimiser_options: Options dict (used if a nominal calibration is run).
        param_id_obs_path: Optional path to an ``obs_data.json``.
        params_for_id_path: Optional path to a ``{prefix}_params_for_id.json``.
    """
    def __init__(self, model_path, model_type, file_name_prefix, sa_options, DEBUG=False,
                 param_id_output_dir=None, resources_dir=None, model_out_names=[],
                 solver_info={}, dt=0.01, optimiser_options={}, param_id_obs_path=None, params_for_id_path=None,
                 operation_funcs_external_path=None, cost_funcs_external_path=None,
                 modifier_funcs_external_path=None,
                 use_emulator=False, emulator_dir=None, emulator_settings=None):

        self.model_path = model_path
        self.model_type = model_type
        self.file_name_prefix = file_name_prefix
        self.DEBUG = DEBUG
        self.param_id_output_dir = param_id_output_dir
        self.resources_dir = resources_dir
        self.model_out_names = model_out_names
        self.solver_info = solver_info
        check_dt_solver_and_max_step(solver_info, model_type)
        self.dt = dt
        self.optimiser_options = optimiser_options
        self.param_id_obs_path = param_id_obs_path
        self.params_for_id_path = params_for_id_path
        self.sa_options = sa_options
        # Optional external user-func files (issue #303), threaded into the Sobol manager and the
        # local-sensitivity engine so their operation/cost dicts merge them alongside the built-ins.
        self.operation_funcs_external_path = operation_funcs_external_path
        self.cost_funcs_external_path = cost_funcs_external_path
        self.modifier_funcs_external_path = modifier_funcs_external_path
        # The Sobol manager's constructor arguments: SA_manager builds it on first use, so a
        # local run never parses for it, writes its param-name files or samples a design.
        self._sobol_kwargs = dict(
            param_id_path=self.param_id_obs_path, params_for_id_path=self.params_for_id_path,
            verbose=False, use_MPI=True, model_type=self.model_type,
            operation_funcs_external_path=operation_funcs_external_path,
            cost_funcs_external_path=cost_funcs_external_path,
            modifier_funcs_external_path=modifier_funcs_external_path,
            use_emulator=use_emulator, emulator_dir=emulator_dir,
            emulator_settings=emulator_settings)
        self._sobol_manager = None
        self._user_operation_funcs = []

        # For the local (derivative-based) method, which -- unlike Sobol -- runs through a
        # backend-agnostic param-id engine (mirroring IdentifiabilityAnalysis), not the Sobol
        # sampling manager. Populated lazily by run_local_sensitivity from the stashes below.
        self._inp_data_dict = None
        self._obs_data_dict = None
        self._params_for_id = None
        self._local_engine = None
        self._prediction_engine = None
        self.local_sensitivities = None
        # What the study manifest records about this run's config. init_from_dict replaces it
        # with the whole parsed config, which also carries pre/sim times and the study name.
        self._study_inp = cuflynx_study.study_inputs(
            param_id_output_dir=param_id_output_dir, file_prefix=file_name_prefix,
            model_path=model_path, param_id_obs_path=param_id_obs_path,
            params_for_id_path=params_for_id_path,
            operation_funcs_external_path=operation_funcs_external_path,
            cost_funcs_external_path=cost_funcs_external_path,
            modifier_funcs_external_path=modifier_funcs_external_path,
            solver_info=solver_info, dt=dt, use_emulator=use_emulator, emulator_dir=emulator_dir)

    @classmethod
    def init_from_dict(cls, inp_data_dict):
        """Build a `SensitivityAnalysis` from a configuration dict.

        ``file_prefix`` is accepted as an alias for ``file_name_prefix``.

        Args:
            inp_data_dict: Configuration dict (see
                [`get_default_inp_data_dict`][utilities.utility_funcs.get_default_inp_data_dict]).

        Returns:
            SensitivityAnalysis: A configured instance.
        """
        # parse the user inputs dictionary; the parser edits the dict it is given, so a copy
        yaml_parser = YamlFileParser()
        inp_data_dict = yaml_parser.parse_user_inputs_file(copy.deepcopy(inp_data_dict))
        # Only pass kwargs that exist in inp_data_dict
        arg_options = [
            'model_path', 'model_type', 'file_name_prefix', 'sa_options', 'DEBUG', 'param_id_output_dir',
            'resources_dir', 'model_out_names', 'solver_info',
            'dt', 'optimiser_options', 'param_id_obs_path', 'params_for_id_path',
            'operation_funcs_external_path', 'cost_funcs_external_path',
            'modifier_funcs_external_path', 'use_emulator', 'emulator_settings',
        ]
        kwargs = {key: inp_data_dict[key] for key in arg_options if key in inp_data_dict}

        # Support common naming used elsewhere
        if 'file_name_prefix' not in kwargs and 'file_prefix' in inp_data_dict:
            kwargs['file_name_prefix'] = inp_data_dict['file_prefix']

        if kwargs.get('use_emulator'):
            from libcuflynx.emulators.emulator_trainer import resolve_emulator_dir
            kwargs['emulator_dir'] = resolve_emulator_dir(inp_data_dict)

        sa = cls(**kwargs)
        # Keep the parsed config so the local method can build a param-id engine from it.
        sa._inp_data_dict = inp_data_dict
        sa._study_inp = {**inp_data_dict, 'emulator_dir': kwargs.get('emulator_dir')}
        return sa

    @property
    def SA_manager(self):
        """The Sobol sampling manager (``sobol_SA``), built on first use from the constructor's
        arguments and whatever the setters were given. Only the Sobol method needs it."""
        if self._sobol_manager is None:
            manager = sobol_SA(self.model_path, self.model_out_names, self.solver_info,
                               self.sa_options, self.dt, self.output_dir, **self._sobol_kwargs)
            for func in self._user_operation_funcs:
                manager.add_user_operation_func(func)
            if self._obs_data_dict is not None:
                manager.set_ground_truth_data(self._obs_data_dict)
            if self._params_for_id is not None:
                manager.set_params_for_id(self._params_for_id)
            self._sobol_manager = manager
        return self._sobol_manager

    @SA_manager.setter
    def SA_manager(self, manager):
        self._sobol_manager = manager

    @property
    def output_dir(self):
        """``sa_options['output_dir']``, made if it does not exist."""
        os.makedirs(self.sa_options['output_dir'], exist_ok=True)
        return self.sa_options['output_dir']

    def _record_in_study(self, method):
        """Declare this analysis's output directory in the study manifest (rank 0)."""
        cuflynx_study.update_study(self._study_inp, 'sensitivity',
                                   {'dir': self.output_dir, 'method': method})

    @classmethod
    def init_from_all_dicts(cls, inp_data_dict, obs_data_dict, params_for_id_dict, sa_options):
        """Build a fully-configured `SensitivityAnalysis` from the four input dicts (issue #369:
        without the decorator this was an instance method, so calling it on the class -- its only
        sensible use -- raised a TypeError)."""
        sa = cls.init_from_dict(inp_data_dict)
        sa.set_ground_truth_data(obs_data_dict)
        sa.set_params_for_id(params_for_id_dict)
        sa.set_sa_options(sa_options)
        return sa

    def add_user_operation_func(self, func):
        """Register a custom feature-extraction function (see
        [`CVS0DParamID.add_user_operation_func`][param_id.paramID.CVS0DParamID.add_user_operation_func])."""
        self._user_operation_funcs.append(func)
        if self._sobol_manager is not None:
            self._sobol_manager.add_user_operation_func(func)

    def set_sa_options(self, sa_options):
        """Set/update the sensitivity-analysis options dict.

        Args:
            sa_options: e.g. ``method`` (see ``sa_method_choices()`` / the sensitivity_analysis
                schema), ``sample_type``, ``num_samples``, ``output_dir``.
        """
        self.sa_options = sa_options
        if self._sobol_manager is not None:
            self._sobol_manager.set_sa_options(sa_options)

    def set_ground_truth_data(self, obs_data_dict):
        """Set the observation data defining the outputs of interest.

        Args:
            obs_data_dict: Observation data dict (see
                [`ObsDataCreator`][utilities.obs_data_helpers.ObsDataCreator]).
        """
        self._obs_data_dict = obs_data_dict
        if self._sobol_manager is not None:
            self._sobol_manager.set_ground_truth_data(obs_data_dict)

    def set_params_for_id(self, params_for_id_dict):
        """Set which parameters to vary and their bounds.

        Args:
            params_for_id_dict: List of parameter entries (see
                [`CVS0DParamID.set_params_for_id`][param_id.paramID.CVS0DParamID.set_params_for_id]).
        """
        self._params_for_id = params_for_id_dict
        if self._sobol_manager is not None:
            self._sobol_manager.set_params_for_id(params_for_id_dict)

    def set_model_out_names(self, obs_data_dict):
        """Derive and store the model output variable names from the obs data."""
        # TODO fix for arbitrary number of operands
        # mohammad must have done this already.
        self.model_out_names = []
        for item in obs_data_dict["data_items"]:
            if len(item["operands"]) > 1:
                raise CAInputError(f'more than one operand for {item["data_item_name"]}: '
                                   'sensitivity analysis supports one')
            self.model_out_names.append(item["operands"][0])

    def run_sensitivity_analysis(self, sa_options=None):
        """Run the sensitivity analysis, dispatching by ``method``.

        Args:
            sa_options: Optional options dict; if omitted, the options set at
                construction (or via ``set_sa_options``) are used. ``method`` is one of the
                values declared for ``sa_options.method`` in the sensitivity_analysis schema
                (``ANALYSIS_OPTIONS`` in parsers.PrimitiveParsers) -- see ``sa_method_choices()``.
        """
        if sa_options is None:
            sa_options = self.sa_options
        else:
            self.set_sa_options(sa_options)

        # Dispatch by naming convention: method 'x' -> self.run_x_sensitivity. The valid set is
        # the schema's method choices, so adding a method is: declare it in ANALYSIS_OPTIONS and
        # define run_<method>_sensitivity -- nothing here is hardcoded.
        method = sa_options['method']
        if method not in sa_method_choices():
            raise CAInputError(f'sensitivity analysis method {method!r} not recognised; '
                               f'valid methods are {sa_method_choices()}')
        handler = getattr(self, f'run_{method}_sensitivity', None)
        if handler is None:
            raise NotImplementedError(f'sensitivity method {method!r} is in the schema but no '
                                      f'run_{method}_sensitivity handler is defined')
        handler(sa_options)

    def run_sobol_sensitivity(self, sa_options=None):
        """Run Sobol SA and (on rank 0) save indices and plots.

        Computes first-order (S1), total (ST) and second-order (S2) Sobol
        indices. Ground-truth data and parameters for id must be set first.

        Args:
            sa_options: Optional options dict (see ``set_sa_options``).
        """
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        output_dir = self.SA_manager.output_dir

        self.SA_manager.set_sa_options(sa_options)

        if self.SA_manager.gt_df is None or self.SA_manager.param_id_info is None:
            raise RuntimeError('set the ground truth data and params for id before running '
                               'sobol sensitivity analysis')

        # the progress file is done only once the indices, samples and plots are written
        S1_all, ST_all, S2_all = self.SA_manager.run(finish_progress=False)

        if rank == 0:
            print(f"{GREEN}Sensitivity analysis completed successfully :){RESET}")
            print(f'{CYAN}saving results in {output_dir}{RESET}')
            try:
                self.SA_manager.save_sobol_indices(S1_all, ST_all, S2_all)
                self.SA_manager.save_sobol_samples_and_outputs()
                self.SA_manager.plot_sobol_first_order_idx(S1_all, ST_all)
                self.SA_manager.plot_sobol_S2_idx(S2_all)
                self.SA_manager.plot_sobol_heatmap(S1_all, ST_all)
            except BaseException:
                self.SA_manager.progress.finish('failed')
                raise
            self.SA_manager.progress.finish()
            self._record_in_study('sobol')

    def _build_local_engine(self):
        """Build (once) a param-id engine for the local method.

        Local SA is derivative-based and backend-agnostic, so -- unlike Sobol, which runs
        through the ``sobol_SA`` sampling manager -- it goes through a ``CVS0DParamID`` engine
        and its ``get_observable_sensitivities`` accessor, exactly as ``IdentifiabilityAnalysis``
        wraps the engine for the Hessian. ``do_ad`` is forced on so the analytic sensitivity
        path (CasADi jacobian / Myokit CVODES) is used. The ground truth and params for id are
        those set on this object, else the files the config names (``param_id_obs_path``,
        ``params_for_id_path``), which the engine reads itself.
        """
        if self._local_engine is not None:
            return self._local_engine
        inp = self._inp_data_dict or {}
        given = {'obs': self._obs_data_dict is not None or bool(inp.get('param_id_obs_path')),
                 'params': self._params_for_id is not None or bool(inp.get('params_for_id_path'))}
        if self._inp_data_dict is None or not all(given.values()):
            raise RuntimeError(
                "Local SA needs the config, ground-truth data and params for id: build via "
                "init_from_dict and call set_ground_truth_data / set_params_for_id first, or "
                "name param_id_obs_path and params_for_id_path in the config.")
        self._local_engine = self._new_local_engine(self._obs_data_dict)
        return self._local_engine

    def _new_local_engine(self, obs_data_dict):
        from libcuflynx.param_id.paramID import CVS0DParamID
        inp = dict(self._inp_data_dict)
        inp['do_ad'] = True  # local SA is derivative-based
        engine = CVS0DParamID.init_from_dict(inp)
        if obs_data_dict is not None:
            engine.set_ground_truth_data(obs_data_dict)
        if self._params_for_id is not None:
            engine.set_params_for_id(self._params_for_id)
        return engine

    def run_local_sensitivity(self, sa_options=None):
        """Run local (derivative-based) sensitivity analysis.

        Computes d(observable feature)/d(param) at the nominal parameter values -- the analytic,
        single-solve counterpart to the sampling-based Sobol SA -- via the backend-agnostic
        ``ParamID.get_observable_sensitivities`` (CasADi jacobian for casadi_python;
        Myokit CVODES sensitivities for cellml + CVODE_myokit). On rank 0 it saves to CSV the
        absolute matrix (``local_sensitivity_absolute.csv``, dY/dp), the unsigned relative one
        (``local_sensitivity_relative.csv``, |p| dY/dp / |Y|, 0.0 where Y = 0) and the signed
        relative one (``LOCAL_SIGNED_FILE``, ``local_sensitivity_signed.csv``:
        d ln Y / d ln p = (p / Y) dY/dp, NaN where Y = 0, where it is undefined). The first two
        label their rows by the param-id engine's observable label; the signed file labels them
        as the Sobol indices do (``sobolSA.output_labels``), so the two can share one heatmap.
        Every file has an ``output`` column and one column per parameter (its entry label). The
        result is also available via ``get_local_sensitivities()``.

        Args:
            sa_options: Optional options dict (see ``set_sa_options``).
        """
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        if sa_options is not None:
            self.set_sa_options(sa_options)

        from libcuflynx.parsers.PrimitiveParsers import (apply_modifier_identity_nominals,
                                              param_entry_labels)

        engine = self._build_local_engine().param_id
        # One column per calibrated variable (theta). Labels, not first-member qnames: a
        # grouped or modifier entry's sensitivity is d/dtheta over all its members, and the
        # arms key their result dicts the same way -- a mismatched key here would silently
        # read 0.0 for every grouped column.
        param_names = param_entry_labels(engine.param_id_info)
        first_member_names = [n[0] if isinstance(n, list) else n
                              for n in engine.param_id_info["param_names"]]
        # The nominal is the model's value at each first member (every member of a group gets
        # it) and at every target of a modifier (its baselines): one with no value in the
        # CellML would be analysed at 0.
        unset_inputs_of = getattr(engine.sim_helper, 'unset_inputs_of', None)
        if unset_inputs_of is not None:
            checked = list(first_member_names)
            for mod in engine.param_id_info.get("modifiers") or []:
                checked += mod["targets"]
            without_value = {n: unset_inputs_of(n) for n in dict.fromkeys(checked)}
            without_value = {n: u for n, u in without_value.items() if u}
            if without_value:
                raise CAInputError(
                    'local sensitivity is taken at the model\'s parameter values, and these have '
                    'no value in the CellML (no initial_value and no equation): '
                    + '; '.join(f'{n} (uses {", ".join(q.replace(".", "/") for q in u)})' for n, u in without_value.items())
                    + '. Give each an initial_value in the CellML, or use the sobol method, '
                    'which samples between the bounds.')
        nominal = engine.sim_helper.get_init_param_vals(first_member_names)
        nominal = np.asarray(
            [float(v[0]) if isinstance(v, (list, tuple, np.ndarray)) else float(v)
             for v in nominal], dtype=float)
        # A modifier's slot is theta, not a model value: evaluate at the operation's
        # identity (scale -> 1.0), where every target sits at its resolved baseline.
        apply_modifier_identity_nominals(engine.param_id_info, nominal)

        # The nominal features (Y, for the relative coefficients) before the sensitivities:
        # CasADi's arm leaves the simulation helper symbolic.
        feat_val = self._nominal_feature_values(engine, nominal)

        # 'auto' (the default) keeps the backend's own sensitivity; 'FD' opts into
        # central finite differences, the only local SA available on a backend with no
        # analytic arm (issue #338).
        sens = engine.get_observable_sensitivities(  # {obs_label: {param: d(feat)/dp}}
            nominal,
            gradient_method=(self.sa_options or {}).get('gradient_method'),
            fd_rel_step=(self.sa_options or {}).get('fd_rel_step'))
        # CasADi's arm leaves the simulation helper symbolic (AD mode); the prediction rows'
        # nominal run below needs it numeric again.
        if hasattr(engine.sim_helper, 'reset_and_clear'):
            engine.sim_helper.reset_and_clear()

        # sa_options.include_prediction_items: the prediction items with an operation become
        # extra rows, labelled by data_item_name, after the data_item features.
        prediction_rows = []
        if prediction_features.include_prediction_items(self.sa_options):
            psens, pnominal, prediction_rows = self._prediction_feature_sensitivities(
                engine, nominal, sens)
            sens = dict(sens)
            sens.update(psens)
            feat_val.update({name: float(v) for name, v in pnominal.items()})

        output_names = list(sens.keys())
        n_out, n_par = len(output_names), len(param_names)
        absolute = np.zeros((n_out, n_par))
        relative = np.zeros((n_out, n_par))
        signed = np.full((n_out, n_par), np.nan)
        for i, oname in enumerate(output_names):
            y = feat_val.get(oname, np.nan)
            fmag = abs(y) if np.isfinite(y) else 0.0
            for jj, pname in enumerate(param_names):
                raw = sens[oname].get(pname, 0.0)
                # None means the arm could not produce this one -- an FD parameter whose
                # perturbed runs did not converge. NaN, not 0.0: zero is a real answer
                # ("this parameter does not matter") and would be indistinguishable from
                # a failed evaluation in the saved CSV.
                if raw is None:
                    absolute[i, jj] = relative[i, jj] = np.nan
                    continue
                d = float(raw)
                absolute[i, jj] = d
                relative[i, jj] = d * abs(nominal[jj]) / fmag if fmag > 1e-30 else 0.0
                # d ln Y / d ln p is undefined at Y = 0: NaN there
                if fmag > 1e-30:
                    signed[i, jj] = d * nominal[jj] / y

        self.local_sensitivities = {
            'param_names': list(param_names),
            'output_names': output_names,
            'nominal_param_vals': list(nominal),
            'absolute': absolute,     # d(feature)/d(param)
            'relative': relative,     # dimensionless |p| * d(feature)/d(param) / |feature|
            'signed': signed,         # d ln(feature) / d ln(param), NaN where feature = 0
            # the rows' labels in the Sobol indices' form, for the signed file
            'signed_output_names': self._sobol_form_labels(engine, output_names,
                                                           prediction_rows),
            'nominal_feature_vals': [feat_val.get(o, np.nan) for o in output_names],
            'raw': sens,
        }
        if prediction_features.include_prediction_items(self.sa_options):
            # which rows are prediction features, by output name
            self.local_sensitivities['prediction_feature_names'] = prediction_rows
        if rank == 0:
            out_dir = self.output_dir
            print(f"{GREEN}Local sensitivity analysis completed successfully :){RESET}")
            print(f'{CYAN}saving results in {out_dir}{RESET}')
            for key in ('relative', 'absolute'):
                df = pd.DataFrame(self.local_sensitivities[key],
                                  index=output_names, columns=param_names)
                df.index.name = 'output'
                df.to_csv(os.path.join(out_dir, f'local_sensitivity_{key}.csv'))
            df = pd.DataFrame(self.local_sensitivities['signed'],
                              index=self.local_sensitivities['signed_output_names'],
                              columns=param_names)
            df.index.name = 'output'
            df.to_csv(os.path.join(out_dir, LOCAL_SIGNED_FILE))
            self._record_in_study('local')
        return self.local_sensitivities

    def _prediction_feature_sensitivities(self, engine, nominal, data_sens):
        """d(prediction feature)/d(param) for the prediction items with an operation.

        By the same arm as the data_item rows (see ``_analytic_prediction_sensitivities``),
        and by central finite differences (``fd_rel_step``, default 1e-3; 2M extra simulations)
        with ``gradient_method: FD``, over an emulator (which then must have been trained with
        include_prediction_items), or when that arm cannot handle the prediction features.
        Returns ``(sensitivities, nominal values, row names)``.
        """
        info = engine.prediction_info
        indices = prediction_features.prediction_feature_indices(
            info, engine.operation_funcs_dict, context='the local sensitivity analysis')
        self._local_prediction_indices = list(indices)
        if not indices:
            return {}, {}, []
        names = prediction_features.prediction_feature_names(info, indices)
        if getattr(engine, 'emulates_features', False):
            from libcuflynx.emulators.emulator_bundle import fingerprint
            prediction_features.check_emulator_has_features(
                engine.sim_helper.bundle, names,
                fingerprint(engine.param_id_info, engine.obs_info, engine.protocol_info,
                            engine.model_path, prediction_info=info,
                            prediction_indices=indices),
                min_r2=engine._use_time_setting('min_r2', 0.9))
        method = (self.sa_options or {}).get('gradient_method')
        psens = None
        if not getattr(engine, 'emulates_features', False) and str(method or '').upper() != 'FD':
            # The nominal features before the analytic arm: CasADi's leaves the simulation
            # helper symbolic.
            _, values = prediction_features.simulate_features(engine, nominal, info, indices)
            if values is None:
                raise RuntimeError('Local sensitivity nominal simulation failed to converge.')
            pnominal = dict(zip(names, values))
            psens = self._analytic_prediction_sensitivities(engine, info, indices, nominal, method)
        if psens is None:
            # the same step the FD arm of the data_item rows reads
            fd_rel_step = (self.sa_options or {}).get('fd_rel_step') or 1e-3
            psens, pnominal = prediction_features.feature_sensitivities(
                engine, nominal, info, indices, h=float(fd_rel_step))
        # A prediction's name is unique among data_item_names, but a data_item's *label* is
        # free text; never let a prediction row overwrite a data_item row.
        rows, out, values = [], {}, {}
        for name in names:
            row = name if name not in data_sens else f'{name} [prediction]'
            rows.append(row)
            out[row] = psens[name]
            values[row] = pnominal[name]
        return out, values, rows

    def _analytic_prediction_sensitivities(self, engine, info, indices, nominal, method):
        """The prediction features' sensitivities by the engine's own analytic arm.

        The arms (CasADi jacobian, Myokit CVODES sensitivities) differentiate the data_items'
        features -- not through the cost, but only for the variables the data_items name. So
        the prediction features are written as the data_items of a second engine (each over
        its own experiment and sub-experiment, value and std placeholders the arms do not
        read) and differentiated by the same code. An operation_kwargs reference to an earlier
        prediction feature becomes one to an earlier data_item, which resolves the same way.
        Returns None, after a warning, when the arm cannot take them (Myokit's needs every
        feature in one and the same sub-experiment); the caller then uses finite differences.
        """
        from libcuflynx.param_id import prediction_features
        if self._prediction_engine is None:
            segments = prediction_features.feature_segments(info, indices, engine.protocol_info)
            obs_data = self._obs_data_dict
            if obs_data is None:  # the engine read the file the config names
                with open(self._inp_data_dict['param_id_obs_path'], encoding='utf-8-sig') as rf:
                    obs_data = json.load(rf)
            raw = obs_data['prediction_items']
            items = [dict({k: v for k, v in raw[i].items() if k != 'obs_dt'},
                          experiment_idx=exp, subexperiment_idx=sub, data_type='constant',
                          value=0.0, std=1.0, weight=1.0)
                     for i, (exp, sub) in zip(indices, segments)]
            self._prediction_engine = self._new_local_engine(
                dict(obs_data, data_items=items, prediction_items=[]))
        view = self._prediction_engine.param_id
        try:
            sens = view.get_observable_sensitivities(nominal, gradient_method=method)
        except NotImplementedError as error:
            warnings.warn(f'{error} The prediction features\' local sensitivities are computed '
                          f'by central finite differences instead.', stacklevel=3)
            return None
        names = view.obs_info['data_item_names']
        return {str(names[i]): sens[view._observable_label(i)]
                for i in view.obs_info['const_idx_to_obs_idx']}

    def _nominal_feature_values(self, engine, nominal):
        """Each feature at the nominal params, from its own experiment and sub-experiment,
        keyed by observable label, for the relative coefficients; empty when the nominal run
        fails (the coefficients are then 0.0 in the unsigned file and NaN in the signed one)."""
        try:
            _, operands_list, _ = engine.get_cost_obs_and_pred_from_params(nominal)
            obs_info, num_sub = engine.obs_info, engine.protocol_info['num_sub_per_exp']
            segments = engine.obs_output_dicts_per_segment(operands_list)
            values = {}
            for k, obs_i in enumerate(obs_info['const_idx_to_obs_idx']):
                exp = int(obs_info['experiment_idxs'][obs_i])
                flat = sum(num_sub[:exp]) + int(obs_info['subexperiment_idxs'][obs_i])
                values[engine._observable_label(obs_i)] = float(segments[flat]['const'][k])
            return values
        except Exception:
            return {}

    def _sobol_form_labels(self, engine, output_names, prediction_rows):
        """The label of each local SA row (``output_names``) as the Sobol indices name that
        observable (``sobolSA.output_labels``): ``"<item_name_for_plotting> (Exp<e>, Sub<s>)"``,
        made unique over the Sobol outputs as there, so a Sobol column and a signed row of one
        observable have one label."""
        from libcuflynx.param_id import prediction_features
        from libcuflynx.sensitivity_analysis.sobolSA import observable_indices, output_labels
        obs_info = engine.obs_info
        pred_indices = list(getattr(self, '_local_prediction_indices', None) or [])
        pred_labels, pred_ops = [], []
        if pred_indices:
            pred_labels = prediction_features.labels_with_segments(
                engine.prediction_info, pred_indices, engine.protocol_info)
            operations = (engine.prediction_info or {}).get('operations') or []
            pred_ops = [operations[i] for i in pred_indices]
        labels, sources = output_labels(obs_info, observable_indices(obs_info), pred_labels,
                                        pred_ops)
        by_obs = {index: label for label, (kind, index) in zip(labels, sources)
                  if kind == 'data_item'}
        by_prediction = dict(zip(prediction_rows, [label for label, (kind, _) in
                                                   zip(labels, sources)
                                                   if kind == 'prediction_item']))
        by_local = {engine._observable_label(i): i for i in obs_info['const_idx_to_obs_idx']}
        out, taken = [], set(labels)
        for name in output_names:
            if name in by_prediction:
                out.append(by_prediction[name])
            elif name in by_local and by_local[name] in by_obs:
                out.append(by_obs[by_local[name]])
            elif name in by_local:
                # an item the Sobol analysis does not report (zero weight): the same form,
                # made unique against the other rows
                base = label = output_labels(obs_info, [by_local[name]])[0][0]
                ops = obs_info.get('operations') or []
                if label in taken and by_local[name] < len(ops) and ops[by_local[name]]:
                    base = label = f'{base} [{ops[by_local[name]]}]'
                k = 2
                while label in taken:
                    label, k = f'{base} #{k}', k + 1
                taken.add(label)
                out.append(label)
            else:
                out.append(name)
        return out

    def get_local_sensitivities(self):
        """Return the last local-sensitivity result (or None if not run yet).

        A dict with ``param_names``, ``output_names``, ``absolute``, ``relative`` and
        ``signed`` matrices ([n_output x n_param]), ``signed_output_names`` (the rows in the
        Sobol label form), ``nominal_param_vals``, ``nominal_feature_vals`` and the ``raw``
        {observable: {param: d(feature)/d(param)}}. This
        is the accessor external tools (e.g. CUFLynx) read to obtain the local sensitivities.
        """
        return self.local_sensitivities


    def choose_most_impactful_params_sobol(self, top_n=5, index_type='ST', criterion='max', threshold=0.01, use_threshold=False):
        """
        Ranks and returns parameters based on Sobol indices.
        
        Args:
            top_n (int): Max number of parameters to return.
            index_type (str): 'ST' or 'S1'.
            criterion (str or func): 'max', 'mean', or custom lambda.
            threshold (float): Minimum score required. Only applied if use_threshold=True.
            use_threshold (bool): Whether to reject parameters below the threshold.
        """
        comm = MPI.COMM_WORLD
        if comm.Get_rank() != 0:
            return None

        indices_dict = self.SA_manager.load_sobol_indices()
        if not indices_dict or index_type.upper() not in indices_dict:
            print(f"{RED}ERROR: Index type '{index_type}' not found.{RESET}")
            return []

        try:
            top_items = rank_sobol_parameters(indices_dict, top_n, index_type, criterion,
                                              threshold if use_threshold else None)
        except ValueError as exc:
            print(f"{RED}ERROR: {exc}{RESET}")
            return []
        top_params = [item[0] for item in top_items]
        status_msg = (f"filtered by threshold >= {threshold}" if use_threshold
                      else "unfiltered")

        if not top_params:
            print(f"{RED}No parameters found for criterion '{criterion}' ({status_msg}).{RESET}")
            return []

        print(f"{GREEN}Selected {len(top_params)} parameters (Criteria: {criterion}, Mode: {status_msg}):{RESET}")
        for i, (p, score) in enumerate(top_items):
            print(f"  {i+1}. {p:<35} | Score: {score:.4f}")
            
        return top_params

