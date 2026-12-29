'''
@author: Mohammad H. Shafieizadegan
@ reference: https://salib.readthedocs.io/en/latest/index.html
'''

import json
import os
import re
import sys


def sanitize_for_filename(name):
    """Turn a display label (e.g. a name_for_plotting like ``u_{A_{R}}`` or an output name with
    spaces/commas) into a safe filename stem: any run of characters outside ``[A-Za-z0-9.-]``
    collapses to a single ``_``, then leading/trailing ``_`` are stripped. Without this, LaTeX-ish
    names produced paths with ``{}``, spaces and backslashes that fail to write on Windows
    (issue #167)."""
    safe = re.sub(r'[^A-Za-z0-9.-]+', '_', str(name))
    return safe.strip('_') or 'output'
import math as math
from libcuflynx.solver_wrappers import get_simulation_helper
from libcuflynx.protocol_runners.protocol_executor import ProtocolExecutor
from SALib.sample import saltelli
# The Sobol *sampler* and the Sobol *analyzer* are different SALib modules that share the name
# `sobol`. Import the sampler under a distinct name so it does not shadow (or get shadowed by)
# the analyzer below -- `sample_type: sobol` previously called SALib.analyze.sobol.sample(),
# which does not exist, so it raised AttributeError.
from SALib.sample import sobol as sobol_sampler
import pandas as pd
from SALib.analyze import sobol
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from libcuflynx.parsers.PrimitiveParsers import (expand_modifier_param_vals,
                                                 resolve_modifier_baselines)
from libcuflynx.parsers.PrimitiveParsers import scriptFunctionParser
from libcuflynx.param_id.operation_funcs import resolve_operation_kwargs, validate_operation_kwargs
# Not `from mpi4py import MPI`: that import initialises MPI and registers an
# atexit MPI_Finalize, and with no launcher present that finalise is what aborts
# on macOS when a NIC goes away (#396). get_MPI hands back the real
# mpi4py.MPI under mpiexec -- a multi-rank run is unchanged -- and a one-rank
# stub otherwise, so a serial run never opens MPI at all.
from libcuflynx.utilities.mpi_utils import get_MPI as _get_MPI

MPI = _get_MPI()
from libcuflynx.parsers.PrimitiveParsers import CSVFileParser, ObsAndParamDataParser
from libcuflynx.sensitivity_analysis.sobol_ranking import read_sobol_indices
import csv
from tqdm import tqdm  # make sure tqdm is installed
from libcuflynx.utilities.obs_data_helpers import obs_item_names, obs_item_labels
from libcuflynx.param_id import prediction_features
from libcuflynx.utilities.progress import (ProgressFile, RankReports, write_atomic,
                                           write_json_atomic)
from libcuflynx.utilities.paperPlotSetup import paper_style

#: The file naming every Sobol output column, written only with include_prediction_items so
#: a reader (CUFLynx) can tell a prediction feature from a data_item feature.
SOBOL_OUTPUT_FEATURES_FILE = 'sobol_output_features.json'
#: The SALib problem of a Sobol run and what each output column is (with its obs_data std and
#: weight), written beside the samples and outputs so a later analysis (a PCA parameter
#: reduction) can recompute Sobol indices of any function of the outputs.
SOBOL_PROBLEM_FILE = 'sobol_problem.json'
#: The files a Sobol run writes while it runs, beside its progress.json
#: (libcuflynx.utilities.progress):
#:
#: * ``sobol_design.npy`` -- the design (samples x parameters) in run order, written before the
#:   first simulation; ``sobol_design_params.json`` names its columns (``names``, ``bounds``,
#:   ``num_samples``, ``sample_type``, ``rows``);
#: * ``sobol_sample_status.npy`` -- one int8 per design row (SAMPLE_NOT_RUN, SAMPLE_OK,
#:   SAMPLE_FAILED), rewritten as the ranks report and kept after the run. A failed sample is
#:   one with an output that is not finite: fill_failed_outputs fills it before the indices
#:   are computed, so the outputs CSV no longer shows which they were.
SOBOL_DESIGN_FILE = 'sobol_design.npy'
SOBOL_DESIGN_PARAMS_FILE = 'sobol_design_params.json'
SOBOL_SAMPLE_STATUS_FILE = 'sobol_sample_status.npy'
SAMPLE_NOT_RUN, SAMPLE_OK, SAMPLE_FAILED = 0, 1, 2
#: S1 and ST with their confidence intervals at increasing numbers of base samples, written at
#: the end of a run (sobol_convergence).
SOBOL_CONVERGENCE_FILE = 'sobol_convergence.json'
#: The base-sample counts of the convergence file, as fractions of num_samples, and the fewest
#: base samples a prefix is analysed at.
CONVERGENCE_FRACTIONS = (8, 4, 2, 1)
CONVERGENCE_MIN_SAMPLES = 4
#: Seed of the bootstrap of a prefix's confidence intervals, so the file is reproducible. The
#: full run's intervals are those of the indices' own analysis.
CONVERGENCE_SEED = 1


def _row_ok(row):
    """Whether every output of one sample is finite."""
    try:
        return bool(np.all(np.isfinite(np.asarray(row, dtype=float))))
    except (TypeError, ValueError):
        return True
#: The local derivatives a Sobol run takes for a PCA reduction's redundancy check
#: (run_local_jacobian), as sa_options keys with their defaults:
#:
#: * ``jacobian_points`` -- how many Saltelli base points (the rows starting each block of
#:   2M + 2) to differentiate at; 0 skips the derivatives;
#: * ``jacobian_location`` -- ``base_points``, or ``centre`` for one point at the centre of the
#:   box (the geometric mean of bounds that share a sign, else the midpoint);
#: * ``jacobian_scheme`` -- ``central`` (2 runs per parameter and point) or ``forward`` (1);
#: * ``jacobian_step`` -- the step, in ln(parameter), or, for bounds that straddle 0, as a
#:   fraction of the parameter's range;
#: * ``jacobian_check_steps`` -- also differentiate with half the step, so the reduction can
#:   leave out points where the two disagree (``redundancy_converged_only``).
#:
#: The defaults cost 4 x jacobian_points x M runs (two steps, central), about
#: 2 x jacobian_points / num_samples of the Sobol run (5.8% for 12 parameters at num_samples
#: 256). The study in benchmarks/param_reduction/compare_redundancy.py chose them, with the
#: reduction's defaults ``redundancy_statistic: median`` and ``redundancy_converged_only: true``:
#: on the Goodwin oscillator, whose ai, Ai and ki are an exact scaling symmetry, the derivatives
#: at a minority of points do not settle as the step shrinks; leaving those points out, the
#: median keeps one of the three (4 parameters, the Fisher count). A step of 1e-2 rather than
#: 1e-3 keeps solver noise (which grows as 1/step) out of the derivatives of stiff models.
JACOBIAN_DEFAULTS = {'jacobian_points': 8, 'jacobian_location': 'base_points',
                     'jacobian_scheme': 'central', 'jacobian_step': 1e-2,
                     'jacobian_check_steps': True}


def jacobian_options(sa_options):
    """The JACOBIAN_DEFAULTS keys of ``sa_options``, defaults filled in, checked."""
    options = {key: (sa_options or {}).get(key, default)
               for key, default in JACOBIAN_DEFAULTS.items()}
    points = options['jacobian_points']
    if isinstance(points, bool) or not isinstance(points, (int, np.integer)) or points < 0:
        raise ValueError(f'sa_options.jacobian_points is a whole number, 0 or more, not '
                         f'{points!r}.')
    for key, choices in (('jacobian_location', ('base_points', 'centre')),
                         ('jacobian_scheme', ('central', 'forward'))):
        if options[key] not in choices:
            raise ValueError(f'sa_options.{key} is one of {list(choices)}, not '
                             f'{options[key]!r}.')
    step = options['jacobian_step']
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not 0 < step < 1:
        raise ValueError(f'sa_options.jacobian_step is a number between 0 and 1, not '
                         f'{step!r}.')
    if not isinstance(options['jacobian_check_steps'], bool):
        raise ValueError(f'sa_options.jacobian_check_steps is true or false, not '
                         f'{options["jacobian_check_steps"]!r}.')
    return dict(options, jacobian_points=int(points), jacobian_step=float(step))


class sobol_SA():

    """
        A class for performing sensitivity analysis
        How to use:
        1. Initialize the class with the model path, output names, solver info, sensitivity analysis configuration, protocol info, time step, and save path.
        2. Call the `run` method with a feature extractor function and any additional arguments needed by that function.
        3. The 'run' method will generate sobol indices
        4. You can plot the results using the `plot_sobol_first_order_idx` and `plot_sobol_S2_idx` methods.
    """

    def _is_rank0(self):
        try:
            return MPI.COMM_WORLD.Get_rank() == 0
        except Exception:
            return True

    def _rank0_print(self, *args, **kwargs):
        if self._is_rank0():
            print(*args, **kwargs)

    def __init__(self, model_path, model_out_names, solver_info, SA_info, dt, sa_output_dir,
                 param_id_path = None, params_for_id_path=None, use_MPI = False, verbose=False,
                 sim_time=2.0, pre_time=20.0, model_type=None,
                 operation_funcs_external_path=None, cost_funcs_external_path=None,
                 modifier_funcs_external_path=None,
                 use_emulator=False, emulator_dir=None, emulator_settings=None):

        """
        Initializes the Sensitivity_analysis class.
        Parameters:
            model_path (str): Path to the model file.
            model_out_names (list): Names of the model outputs to be analyzed.
            solver_info (dict): Solver configuration parameters.
            SA_info (dict): Configuration for sensitivity analysis, including sample type, number of samples,
                           parameter names, and their bounds.
            protocol_info (dict): Information about the simulation protocol, including simulation times and pre-times.
            dt (float): Time step for the simulation.
            save_path (str): Directory where results will be saved.
            verbose (bool): If True, prints additional information during execution.
            model_type (str): Type of the model (e.g., "casadi_python", "numpy").
        """

        self.model_path = model_path
        self.output_dir = None
        self.verbose = verbose
        self.set_output_dir(sa_output_dir)

        self.solver_info = solver_info
        self.SA_info = SA_info
        self.sample_type = self.SA_info["sample_type"]
        # Prediction items with an operation as extra outputs (sa_options.include_prediction_items).
        self.include_prediction_items = prediction_features.include_prediction_items(SA_info)
        self.jacobian = jacobian_options(SA_info)
        self._prediction_indices_cache = None
        self.prediction_info = None
        self.num_params = None
        self.protocol_info = None
        self.dt = dt

        self.model_type = model_type
        # The features are computed from numeric traces (get_results), for every model type, so
        # the operation funcs are the numpy ones; the casadi ones would return 1x1 matrices.
        self.sfp = scriptFunctionParser(
            operation_funcs_external_path=operation_funcs_external_path,
            cost_funcs_external_path=cost_funcs_external_path)
        self.modifier_funcs_external_path = modifier_funcs_external_path
        self.operation_funcs_dict = self.sfp.get_operation_funcs_dict("numpy")

        # Emulator mode (#333). `solver_info['solver']` still names the truth solver -- the one
        # the emulator was trained against -- so this is its own flag rather than a solver name.
        self.use_emulator = bool(use_emulator)
        self.emulator_dir = emulator_dir
        self.emulator_settings = dict(emulator_settings or {})

        self.obs_and_param_parser = None
        self.gt_df = None
        self.obs_info = None
            

        if param_id_path is not None:
            self.obs_and_param_parser = ObsAndParamDataParser(
                modifier_funcs_external_path=getattr(self, 'modifier_funcs_external_path', None))
            parsed_data = self.obs_and_param_parser.parse_obs_data_json(
                param_id_obs_path=param_id_path)
            self.gt_df = parsed_data["gt_df"]
            self.protocol_info = parsed_data["protocol_info"]
            # Reported as extra outputs when sa_options.include_prediction_items is set: the
            # prediction items with an operation (see _prediction_indices).
            self.prediction_info = parsed_data["prediction_info"]

            self.obs_info = self.obs_and_param_parser.process_obs_info(gt_df=self.gt_df, output_dir=self.output_dir, dt=self.dt)
            # Fail fast on a stale obs_data.json rather than part-way through the SA sweep (#304).
            validate_operation_kwargs(self.obs_info, self.operation_funcs_dict)
            validate_operation_kwargs(self.prediction_info, self.operation_funcs_dict)
            self.protocol_info = self.obs_and_param_parser.process_protocol_and_weights(
                gt_df=self.gt_df,
                protocol_info=self.protocol_info,
                dt=self.dt
            )

        if self.protocol_info is None:
            self.protocol_info = {
                "pre_times": [pre_time],
                "sim_times": [[sim_time]],
                "params_to_change": [[None]]
            }

        # set up the simulation helper
        if self.protocol_info['sim_times'][0][0] is not None:
            self.sim_time = self.protocol_info['sim_times'][0][0]
        else:
            # set temporary sim time, just to initialise the sim_helper
            self.sim_time = 0.001
        if self.protocol_info['pre_times'][0] is not None:
            self.pre_time = self.protocol_info['pre_times'][0]
        else:
            # set temporary pre time, just to initialise the sim_helper
            self.pre_time = 0.001

        # The simulation helper is built lazily (see the sim_helper property): constructing it
        # compiles the model, and nothing else in __init__ needs it.
        self._sim_helper = None
        self._protocol_executor_obj = None
        if self.sim_time is not None and self.pre_time is not None:
            self.n_steps = int(self.sim_time/self.dt)


        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.num_procs = self.comm.Get_size()
        self.use_mpi = use_MPI

        self.params_for_id_path = params_for_id_path
        self.param_id_info = None
        if self.params_for_id_path:
            self.param_id_info = self.obs_and_param_parser.get_param_id_info(self.params_for_id_path)
            self.obs_and_param_parser.save_param_names(self.param_id_info, self.output_dir)
            # self.__set_and_save_param_names()

        if self.param_id_info is not None:
            self.SA_info = self._create_SA_info(self.sample_type, self.SA_info["num_samples"])
    

    def add_user_operation_func(self, func):
        self.operation_funcs_dict = self.sfp.add_user_operation_func(self.operation_funcs_dict, func)
        
    def set_ground_truth_data(self, obs_data_dict):
        if self.rank == 0:
            print(f'Setting ground truth data: {obs_data_dict}')
        if self.obs_and_param_parser is None:
            self.obs_and_param_parser = ObsAndParamDataParser(
                modifier_funcs_external_path=getattr(self, 'modifier_funcs_external_path', None))
        parsed_data = self.obs_and_param_parser.parse_obs_data_json(
            obs_data_dict=obs_data_dict)
        self.gt_df = parsed_data["gt_df"]
        self.protocol_info = parsed_data["protocol_info"]
        self.prediction_info = parsed_data["prediction_info"]
        self._prediction_indices_cache = None

        self.obs_info = self.obs_and_param_parser.process_obs_info(gt_df=self.gt_df, output_dir=self.output_dir, dt=self.dt)
        validate_operation_kwargs(self.obs_info, self.operation_funcs_dict)
        validate_operation_kwargs(self.prediction_info, self.operation_funcs_dict)
        self.protocol_info = self.obs_and_param_parser.process_protocol_and_weights(
            gt_df=self.gt_df,
            protocol_info=self.protocol_info,
            dt=self.dt
        )
        if self._sim_helper is not None:
            self._sim_helper.set_protocol_info(self.protocol_info)
            self._prepare_helper(self._sim_helper)
        if self.rank == 0:
            print(f'Ground truth data set: {self.obs_info}')
    
    def set_params_for_id(self, params_for_id_dict):
        if self.rank == 0:
            print(f'Setting params for id: {params_for_id_dict}')
        if self.obs_and_param_parser is None:
            self.obs_and_param_parser = ObsAndParamDataParser(
                modifier_funcs_external_path=getattr(self, 'modifier_funcs_external_path', None))
        self.param_id_info = self.obs_and_param_parser.get_param_id_info_from_entries(params_for_id_dict)
        self.obs_and_param_parser.save_param_names(self.param_id_info, self.output_dir)
        self.SA_info = self._create_SA_info(self.sample_type, self.SA_info["num_samples"])
        if self._sim_helper is not None:
            self._refuse_input_and_output(self._sim_helper)
            self._prepare_helper(self._sim_helper, warm_up=False)
        if self.rank == 0:
            print(f'Params for id set: {self.param_id_info["param_names"]}')

    def set_sa_options(self, sa_options):
        self.SA_info = self._create_SA_info(sa_options['sample_type'], sa_options['num_samples'])
        self.set_output_dir(sa_options['output_dir'])
        self.include_prediction_items = prediction_features.include_prediction_items(sa_options)
        self.jacobian = jacobian_options(sa_options)
        self._prediction_indices_cache = None

    # ------------------------------------------------------------ prediction features

    def _prediction_indices(self):
        """The prediction items reported as extra outputs: none unless
        ``sa_options.include_prediction_items``, and then those with an operation. The others
        are named in a warning, once."""
        if not self.include_prediction_items:
            return []
        if self._prediction_indices_cache is None:
            self._prediction_indices_cache = prediction_features.prediction_feature_indices(
                self.prediction_info, self.operation_funcs_dict,
                context='the sensitivity analysis')
        return list(self._prediction_indices_cache)

    def _prediction_names(self):
        return prediction_features.prediction_feature_names(
            self.prediction_info, self._prediction_indices())

    def _prediction_labels(self):
        """``"<data_item_name> (Exp<e>, Sub<s>)"`` per prediction feature: the Sobol column
        form, with the sub-experiment the operation is reduced over."""
        return prediction_features.labels_with_segments(
            self.prediction_info, self._prediction_indices(), self.protocol_info)

    def _prediction_plot_names(self):
        segments = prediction_features.feature_segments(
            self.prediction_info, self._prediction_indices(), self.protocol_info)
        return [rf"{name} - experiment{exp}, subexperiment{sub}"
                for name, (exp, sub) in zip(self._prediction_names(), segments)]

    def _create_SA_info(self, sample_type, num_samples):
        
        # Use param_id_info to build SA_info dynamically
        if not hasattr(self, "param_id_info") or not self.param_id_info:
            raise ValueError("param_id_info is not set. Please run __set_and_save_param_names() first.")

        # A params_for_id row naming several vessels means "one calibrated value drives all of
        # these", so it is *one* variable to the sampler and must be set on *every* member.
        # Those are two different things and need two different lists (issue #355):
        #   param_names   -- kept grouped, handed to set_param_vals, which broadcasts the shared
        #                    sampled value across the group
        #   param_labels  -- flattened to one name per variable, for the SALib problem and plots
        # Collapsing to the first name for both is what made a grouped SA vary one vessel while
        # calibration varied all of them, silently answering a different question.
        grouped_names = list(self.param_id_info["param_names"])
        SA_info = {
            "sample_type": sample_type,
            "param_names": grouped_names,
            # param_id_info already computes one label per variable, and knows that a modifier
            # is labelled by its own name rather than a join of the parameters it modifies.
            "param_labels": list(self.param_id_info.get("param_labels") or
                                 ['+'.join(n) if isinstance(n, (list, tuple)) else n
                                  for n in grouped_names]),
            "num_samples": num_samples,
            "param_mins": list(self.param_id_info["param_mins"]),
            "param_maxs": list(self.param_id_info["param_maxs"])
        }

        # if self.verbose:
        #     print("Sensitivity Analysis Configuration:")
        #     print(json.dumps(SA_info, indent=4))

        self.num_params = len(SA_info["param_labels"])

        return SA_info

    def _param_labels(self):
        """One display label per sampled variable.

        Derived from param_names when 'param_labels' is absent, so an SA_info built by hand or
        loaded from an older run still works -- the key was added with grouped-parameter support
        (issue #355) and SA_info is a semi-public structure.
        """
        labels = self.SA_info.get("param_labels")
        if labels is not None:
            return labels
        return ['+'.join(n) if isinstance(n, (list, tuple)) else n
                for n in self.SA_info["param_names"]]


    @property
    def sim_helper(self):
        """The simulation helper, built on first use.

        Building it compiles the model, so it is deferred until something actually simulates
        -- see __init__. The first access applies the same `update_times` the eager
        construction did, so a caller cannot tell the difference.
        """
        if self._sim_helper is None:
            helper = self.initialise_sim_helper()
            self._refuse_input_and_output(helper)
            # The helper needs the protocol to run one: a params_to_change entry may name a
            # protocol trace by string, and resolving that name is the helper's job. Without
            # this, an obs_data whose protocol drives a variable from a measured waveform --
            # any AP-clamp or voltage-clamp study -- fails on the first sample with
            # "params_to_change entry is a string trace key, but protocol_traces not found in
            # protocol_info", after the whole design has been generated. param_id and
            # ProtocolRunner have always set it; sensitivity analysis was the one path that
            # did not.
            helper.set_protocol_info(self.protocol_info)
            self._prepare_helper(helper)
            if self.sim_time is not None and self.pre_time is not None:
                helper.update_times(self.dt, 0.0, self.sim_time, self.pre_time)
            if getattr(helper, 'emulates_features', False):
                self._configure_emulator(helper)
            self._sim_helper = helper
        return self._sim_helper

    def _refuse_input_and_output(self, helper):
        """CAInputError when params_for_id samples a python derivation's output together with
        an input it is derived from: the derivation sets the output again on every run, so its
        indices would read 0 (as a calibration refuses it, #1088)."""
        from libcuflynx.derivations.runtime import refuse_input_and_output
        refuse_input_and_output(getattr(self, 'param_id_info', None),
                                getattr(helper, 'python_derivations', None))

    def _prepare_helper(self, helper, warm_up=True):
        """Resolve the modifiers' baselines, then apply the protocol's offline_pre_time and its
        guard, as param_id does. The baselines come from the model's defaults, so a modifier
        scales the model's own value even after samples have written parameters."""
        from libcuflynx.protocol_runners.offline_warm_up import apply_offline_pre_time
        param_id_info = getattr(self, 'param_id_info', None)
        resolve_modifier_baselines(param_id_info, helper)
        apply_offline_pre_time(helper, self.protocol_info, param_id_info, warm_up=warm_up)

    def _configure_emulator(self, helper):
        """Validate the emulator against this analysis, and map its outputs to the data_items.

        Sobol reads a surrogate ``num_samples*(2M+2)`` times without ever touching the model,
        so an emulator trained against different bounds, observables or protocol would produce
        a complete, plausible set of indices for a different problem (#333).
        """
        # Zero-weighted non-scalars (a recorded trace carried only to be plotted) are not in the
        # cost, so the emulator is never asked for them. Same rule as the trainer and paramID.
        from libcuflynx.emulators.emulator_bundle import fingerprint, weighted_non_scalar_obs
        bad = weighted_non_scalar_obs(self.obs_info)
        if bad:
            raise ValueError(
                f'use_emulator is set, but obs_data.json has data_type(s) '
                f'{sorted(set(bad.values()))} at data_item index(es) {sorted(bad)}. The emulator '
                f'predicts scalar data_item features only.')
        helper.bundle.check_matches(
            fingerprint(self.param_id_info, self.obs_info, self.protocol_info, self.model_path))
        min_r2 = helper.bundle.use_time_setting('min_r2', 0.9, self.emulator_settings)
        helper.bundle.check_quality(min_r2)
        indices = self._prediction_indices()
        if indices:
            # The emulator must have been trained with include_prediction_items, for these
            # same prediction items; otherwise say to retrain rather than answer about others.
            prediction_features.check_emulator_has_features(
                helper.bundle, self._prediction_names(),
                fingerprint(self.param_id_info, self.obs_info, self.protocol_info,
                            self.model_path, prediction_info=self.prediction_info,
                            prediction_indices=indices),
                min_r2=min_r2)
        helper.set_obs_map(self.obs_info['const_idx_to_obs_idx'],
                           num_obs=len(self.obs_info['operations']))

    @sim_helper.setter
    def sim_helper(self, value):
        # Assignable so a caller can inject or replace the helper (and so any existing
        # `self.sim_helper = ...` keeps working).
        self._sim_helper = value

    @property
    def _protocol_executor(self):
        """Bound to the helper, so it must not be built before it (it would pin a None)."""
        if self._protocol_executor_obj is None:
            self._protocol_executor_obj = ProtocolExecutor(self.sim_helper,
                                                          self.operation_funcs_dict)
        return self._protocol_executor_obj

    @_protocol_executor.setter
    def _protocol_executor(self, value):
        self._protocol_executor_obj = value

    def has_built_sim_helper(self):
        """True once the model has actually been compiled for this object.

        Exposed for tests (and for anyone counting compiles): the whole point of the laziness
        is that a local sensitivity analysis leaves this False.
        """
        return self._sim_helper is not None

    def initialise_sim_helper(self):
        solver = None
        if isinstance(self.solver_info, dict):
            solver = self.solver_info.get("solver")
        # Honour the configured model_type (e.g. casadi_python); only fall back to
        # inferring it from the file extension when it wasn't supplied.
        model_type = self.model_type
        if model_type is None:
            model_type = "python" if str(self.model_path).endswith(".py") else "cellml"
        return get_simulation_helper(
            model_path=self.model_path,
            solver=solver,
            model_type=model_type,
            dt=self.dt,
            sim_time=self.sim_time,
            solver_info=self.solver_info,
            pre_time=self.pre_time,
            use_emulator=self.use_emulator,
            emulator_dir=self.emulator_dir,
            # None -> what the emulator was trained with (the helper reads it).
            out_of_bounds=self.emulator_settings.get('out_of_bounds'),
        )

    def set_output_dir(self, path):
        
        self.output_dir = path
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def generate_samples(self):

        problem = {
            'num_vars': self.num_params,
            'names': self._param_labels(),
            'bounds': list(zip(self.SA_info["param_mins"], self.SA_info["param_maxs"]))
        }
        self.problem = problem

        self.num_samples = self.SA_info["num_samples"]

        if self.SA_info["sample_type"] == "saltelli":
            samples = saltelli.sample(problem, self.num_samples, calc_second_order=True)  # Enable second-order interactions
        elif self.SA_info["sample_type"] == "sobol":
            samples = sobol_sampler.sample(problem, self.num_samples, calc_second_order=True)  # Enable second-order interactions
        else:
            raise ValueError(f"Unsupported sample type: {self.SA_info['sample_type']}")
        
        return samples
    
    def run_model_and_get_results(self, param_vals):
        self.sim_helper.set_param_vals(
            self.SA_info["param_names"],
            expand_modifier_param_vals(self.param_id_info, param_vals))
        self.sim_helper.reset_states()
        success = self.sim_helper.run()
        if not success:
            print(f"[MPI Rank {self.rank}] Failed to converge for params: {param_vals}")
            self.sim_helper.reset_and_clear()  # the next sample starts from the model's values
            return None

        operands = self.sim_helper.get_results(self.obs_info["operands"])

        self.sim_helper.reset_and_clear()
        # t = self.sim_helper.tSim - self.pre_time
        # return y, t
        return operands
    
    def _start_sample_status(self, samples):
        """On rank 0, write the design and its column names, and a status file with no sample
        run."""
        if self.rank != 0 or not self.progress.active:
            return
        samples = np.asarray(samples, dtype=float)
        write_atomic(os.path.join(self.output_dir, SOBOL_DESIGN_FILE),
                     lambda tmp: np.save(tmp, samples))
        write_json_atomic(os.path.join(self.output_dir, SOBOL_DESIGN_PARAMS_FILE), {
            'names': [str(name) for name in self._param_labels()],
            'bounds': [[float(lo), float(hi)] for lo, hi in
                       zip(self.SA_info['param_mins'], self.SA_info['param_maxs'])],
            'num_samples': int(self.SA_info['num_samples']),
            'sample_type': self.SA_info['sample_type'], 'rows': int(len(samples))})
        self.sample_status = np.full(len(samples), SAMPLE_NOT_RUN, dtype=np.int8)
        self._save_sample_status()

    def _save_sample_status(self):
        status = self.sample_status
        write_atomic(os.path.join(self.output_dir, SOBOL_SAMPLE_STATUS_FILE),
                     lambda tmp: np.save(tmp, status))

    def _item_reports(self, phase):
        """The RankReports that counts the items of progress phase ``phase`` and, for the
        Sobol samples themselves, records each one's status. None with no progress file."""
        progress = getattr(self, 'progress', None)
        if phase is None or progress is None:
            return None
        track_status = phase == 'sampling' and getattr(self, 'sample_status', None) is not None

        def on_report(indices, ok):
            if track_status:
                self.sample_status[indices] = np.where(ok, SAMPLE_OK, SAMPLE_FAILED)
            wrote = progress.advance(phase, done=len(indices),
                                     failed=int(np.count_nonzero(~ok)))
            if wrote and track_status:
                self._save_sample_status()

        return RankReports(getattr(self, 'comm', None), on_report)

    def _outputs_counted_in(self, phase, samples):
        """generate_outputs_mpi(samples), its rows counted in progress phase ``phase``."""
        self._progress_phase = phase
        try:
            return self.generate_outputs_mpi(samples)
        finally:
            self._progress_phase = None

    def generate_outputs_mpi(self, samples):
        """The outputs of every row of ``samples``, run in one block per MPI rank and gathered
        on rank 0 (None on the others). Within run, the rows count towards a phase of the
        progress file (_outputs_counted_in)."""
        reports = self._item_reports(getattr(self, '_progress_phase', None))

        
        # Split samples across ranks
        n_samples = len(samples)
        samples_per_rank = n_samples // self.num_procs
        remainder = n_samples % self.num_procs

        if self.rank < remainder:
            start = self.rank * (samples_per_rank + 1)
            end = start + samples_per_rank + 1
        else:
            start = self.rank * samples_per_rank + remainder
            end = start + samples_per_rank

        local_samples = samples[start:end]

        self._rank0_print(f"[MPI Rank {self.rank}] Starting samples {start}:{end} (total {len(local_samples)})")

        local_outputs = []

        # Create a single progress bar for rank 0 only to avoid noisy output from all ranks
        emulates_features = bool(getattr(self.sim_helper, 'emulates_features', False))

        # Prediction features (include_prediction_items): their operands are recorded in the
        # same protocol run, after the data_items' -- except over an emulator, which predicts
        # the features themselves and only answers for the data_item operands.
        pred_indices = self._prediction_indices()
        pred_names = self._prediction_names()
        result_variables = self.obs_info["operands"]
        if pred_indices and not emulates_features:
            result_variables = list(self.obs_info["operands"]) + \
                prediction_features.result_variables(self.prediction_info, pred_indices)
        # Only the experiments the data_items use, plus -- for the prediction features -- any
        # validation-only experiment one is measured in (None: every experiment, as before).
        from libcuflynx.parsers.PrimitiveParsers import cost_experiment_idxs
        run_exps = set(cost_experiment_idxs(self.protocol_info))
        if pred_indices and not emulates_features:
            run_exps |= set(prediction_features.feature_experiments(
                self.prediction_info, pred_indices, self.protocol_info))
        num_experiments = len(self.protocol_info['sim_times'])
        exp_indices = None if run_exps == set(range(num_experiments)) else sorted(run_exps)

        with tqdm(total=len(local_samples), desc=f"Rank {self.rank}", position=self.rank, leave=True, disable=self.rank != 0) as pbar:
            for param_vals in local_samples:

                if emulates_features:
                    # The emulator's input is theta itself, before the expansion below turns a
                    # modifier's single slot into one value per model parameter.
                    self.sim_helper.set_theta(param_vals)

                # Delegate the multi-experiment / multi-subexperiment loop to
                # ProtocolExecutor.  continue_on_failure=True preserves existing
                # behaviour: failed sub-experiments produce None entries rather
                # than aborting the whole sample.
                _success, operands_outputs_dict, _, _ = self._protocol_executor.run_protocol(
                    self.protocol_info,
                    id_param_names=self.param_id_info["param_names"],
                    id_param_vals=expand_modifier_param_vals(self.param_id_info, param_vals),
                    result_variables=result_variables,
                    exp_indices=exp_indices,
                    continue_on_failure=True,
                )
                if not _success:
                    self._rank0_print(
                        f"[MPI Rank {self.rank}] Simulation failed for params: {param_vals}"
                    )

                if emulates_features:
                    # The emulator predicts each data_item's feature directly, so the operation
                    # must not run again: it would reduce an already-reduced scalar, and
                    # max_minus_min of one value is zero.
                    row = self._emulated_row()
                    if pred_indices:
                        row += list(self.sim_helper.get_predicted_prediction_features(pred_names))
                    local_outputs.append(row)
                    if reports is not None:
                        reports.add(start + len(local_outputs) - 1, _row_ok(row))
                    pbar.update(1)
                    continue

                # One table per sample. It is what an operation_kwargs reference to another
                # data_item resolves against; carried across samples, a forward reference would
                # read the previous sample's value instead of failing (#466).
                self.temp_results = {}
                features = []
                for j in self._observable_indices():
                    func = self.operation_funcs_dict[self.obs_info["operations"][j]]
                    exp_idx = self.obs_info["experiment_idxs"][j]
                    subexp_idx = self.obs_info["subexperiment_idxs"][j]
                    operands_outputs = operands_outputs_dict.get((exp_idx, subexp_idx), None)
                    if operands_outputs is not None:
                        key_idxt = obs_item_names(self.obs_info)[j]
                        # Shared operation_kwargs contract (#304): same validation and
                        # earlier-observable substitution as the param-id path.
                        kwargs = resolve_operation_kwargs(
                            self.obs_info["operation_kwargs"][j],
                            func,
                            operation_name=self.obs_info["operations"][j],
                            data_item_name=key_idxt,
                            temp_results=self.temp_results,
                            num_operands=len(operands_outputs[j]),
                            known_item_names=set(obs_item_names(self.obs_info)),
                        )
                        feature = func(*operands_outputs[j], **kwargs)
                        self.temp_results[key_idxt] = feature
                        if feature is None or (isinstance(feature, (float, int))
                                               and not np.isfinite(feature)):
                            feature = np.nan   # filled per output in sobol_index
                        features.append(feature)
                    else:
                        features.append(np.nan)

                if pred_indices:
                    predicted = prediction_features.features_from_segments(
                        self.prediction_info, pred_indices, self.operation_funcs_dict,
                        self.protocol_info, operands_outputs_dict,
                        offset=len(self.obs_info["operands"]))
                    # a failed segment is filled as the data_items' are, in sobol_index
                    features.extend(value if np.isfinite(value) else np.nan
                                    for value in predicted)

                local_outputs.append(features)
                if reports is not None:
                    reports.add(start + len(local_outputs) - 1, _row_ok(features))
                pbar.update(1)

        self._rank0_print(f"[MPI Rank {self.rank}] Finished processing samples {start}:{end}")
        if reports is not None:
            # rank 0 waits here for the other ranks' last reports, as it would in the gather
            reports.close()

        # Gather results at rank 0
        all_outputs = self.comm.gather(local_outputs, root=0)

        if self.rank == 0:
            outputs = [item for sublist in all_outputs for item in sublist]
            outputs = np.array(outputs)
            self._rank0_print(f"[MPI Rank 0] Gathered and flattened all outputs. Total outputs: {outputs.shape}")
            return outputs
        else:
            return None

    def fill_failed_outputs(self, outputs):
        """``outputs`` with each non-finite value (a failed simulation or feature) replaced by
        the mean of that output over the samples where it is finite (0 when it is finite in
        none). SALib needs every Saltelli row, so a failed sample cannot be dropped; filling it
        with a typical value shrinks the indices toward zero by about the failed fraction.
        Records the count in ``self.failed_samples`` and warns when there are any."""
        outputs = np.array(outputs, dtype=float)
        bad = ~np.isfinite(outputs)
        self.failed_samples = int(bad.any(axis=1).sum())
        if not self.failed_samples:
            return outputs
        with np.errstate(invalid='ignore'):
            means = np.nanmean(np.where(bad, np.nan, outputs), axis=0)
        outputs[bad] = np.take(np.nan_to_num(means), np.nonzero(bad)[1])
        import warnings
        warnings.warn(f'{self.failed_samples} of {len(outputs)} Sobol samples have outputs that '
                      f'failed; each is filled with that output\'s mean over the samples that '
                      f'ran, which biases the indices toward zero.', stacklevel=2)
        return outputs

    def sobol_index(self, outputs):

        if self.rank !=0:
            return None, None, None
        
        outputs = np.array(outputs)
        
        # Ensure outputs are numeric scalars; SALib expects 1D numeric Y per output.
        if outputs.dtype == object:
            def _coerce_scalar(val):
                if isinstance(val, (list, tuple, np.ndarray)):
                    arr = np.asarray(val)
                    if arr.size != 1:
                        raise TypeError(
                            "Sobol outputs must be scalar per sample/output; "
                            f"got array-like with size={arr.size} and dtype={arr.dtype}."
                        )
                    val = arr.item()
                return float(val)

            try:
                outputs = np.array([[_coerce_scalar(v) for v in row] for row in outputs], dtype=float)
            except Exception as e:
                raise TypeError(
                    "Sobol outputs are not numeric scalars. "
                    "Check your operation functions or operands; they may return lists/arrays "
                    "instead of a single number."
                ) from e
    
        if outputs.ndim == 1:
            outputs = outputs[:, np.newaxis]  # convert to (n_samples, 1)
        outputs = self.fill_failed_outputs(outputs)
        # kept for save_sobol_samples_and_outputs
        self.outputs = outputs

        n_outputs = outputs.shape[1]
        S1_all = np.zeros((n_outputs, self.num_params))
        ST_all = np.zeros((n_outputs, self.num_params))
        S2_all = np.zeros((n_outputs, self.num_params, self.num_params))

        # change names to series here as SALib has an issue with lists https://github.com/SALib/SALib/issues/671
        self.problem['names'] = pd.Series(self.problem['names'])

        # the confidence half-widths of S1 and ST, for sobol_convergence
        self.sobol_confidence = {'S1': np.zeros_like(S1_all), 'ST': np.zeros_like(ST_all)}
        for i in range(n_outputs):
            Si = sobol.analyze(self.problem, outputs[:,i], print_to_console=self.verbose)
            S1_all[i, :] = Si['S1']
            ST_all[i, :] = Si['ST']
            S2_all[i, :] = np.array(Si['S2'])
            self.sobol_confidence['S1'][i, :] = Si['S1_conf']
            self.sobol_confidence['ST'][i, :] = Si['ST_conf']

        return S1_all, ST_all, S2_all

    def sobol_convergence(self, S1_all, ST_all):
        """S1 and ST with their confidence half-widths at increasing numbers of base samples:
        ``{"n": [...], "outputs": {output: {"S1": {parameter: [[value, conf], ...]},
        "ST": {...}}}}``, one ``[value, conf]`` per entry of ``n``. ``n`` is num_samples over
        CONVERGENCE_FRACTIONS, from CONVERGENCE_MIN_SAMPLES up: the first ``n`` blocks of
        2M + 2 rows of a Saltelli design are the design of ``n`` base samples, so each is the
        analysis the run would have given had it stopped there (on the filled outputs of the
        whole run). The last entry is the run's own analysis. A value that is not finite is
        null."""
        outputs = np.asarray(self.outputs, dtype=float)
        n_total = int(self.num_samples)
        block = len(outputs) // n_total
        counts = sorted({n_total // k for k in CONVERGENCE_FRACTIONS
                         if n_total // k >= CONVERGENCE_MIN_SAMPLES} | {n_total})
        names, _ = self._output_columns(outputs.shape[1])
        params = [str(label) for label in self._param_labels()]

        def number(value):
            value = float(value)
            return value if np.isfinite(value) else None

        table = {name: {'S1': {p: [] for p in params}, 'ST': {p: [] for p in params}}
                 for name in names}
        for n in counts:
            for i, name in enumerate(names):
                if n == n_total:
                    values = {'S1': S1_all[i], 'ST': ST_all[i],
                              'S1_conf': self.sobol_confidence['S1'][i],
                              'ST_conf': self.sobol_confidence['ST'][i]}
                else:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        values = sobol.analyze(self.problem, outputs[:n * block, i],
                                               seed=CONVERGENCE_SEED)
                for index in ('S1', 'ST'):
                    for j, p in enumerate(params):
                        table[name][index][p].append(
                            [number(values[index][j]), number(values[f'{index}_conf'][j])])
        return {'n': counts, 'outputs': table}

    def save_sobol_convergence(self, S1_all, ST_all):
        """Write sobol_convergence as SOBOL_CONVERGENCE_FILE; returns its path."""
        path = os.path.join(self.output_dir, SOBOL_CONVERGENCE_FILE)
        write_json_atomic(path, self.sobol_convergence(S1_all, ST_all))
        return path

    @paper_style()
    def plot_sobol_first_order_idx(self, S1_all, ST_all):

        if self.rank !=0:
            return
        
        """
        Plot first-order and total-order Sobol indices for multiple outputs.

        Parameters:
            S1_all (np.ndarray): First-order Sobol indices, shape (n_outputs, n_params)
            ST_all (np.ndarray): Total-order Sobol indices, shape (n_outputs, n_params)
        """
        n_outputs = S1_all.shape[0]
        x = np.arange(self.num_params)

        for i in range(n_outputs):
            S1 = S1_all[i]
            ST = ST_all[i]
            output_name = self._plot_output_name(i, n_outputs)
            # output_name = self.obs_info["item_names_for_plotting"][i] if hasattr(self, "obs_info") else f"Output_{i}"

            # Set figure width adaptively based on number of parameters (xticks)
            fig_width = max(12, 1.0 * len(self._param_labels()))
            plt.figure(figsize=(fig_width, 5))
            plt.bar(x - 0.2, S1, width=0.4, label='First-order', color='blue', alpha=0.7)
            plt.bar(x + 0.2, ST, width=0.4, label='Total-order', color='red', alpha=0.7)

            plt.xticks(x, self._param_labels(), rotation=45, fontsize=8)
            plt.ylabel('Sensitivity Index')
            plt.title(rf'Sobol Sensitivity - {output_name}')
            plt.legend()
            plt.tight_layout()

            file_name = f"{sanitize_for_filename(output_name)}_n{self.num_samples}_First_order_idx.png"
            plt.savefig(os.path.join(self.output_dir, file_name))
            plt.clf()
            plt.close()

    @paper_style()
    def plot_sobol_S2_idx(self, S2_all):
        """
        Plot second-order Sobol interaction indices for multiple outputs.

        Parameters:
            S2_all (np.ndarray): Second-order indices, shape (n_outputs, n_params, n_params)
        """

        if self.rank !=0:
            return
        
        n_outputs = S2_all.shape[0]
        for i in range(n_outputs):
            S2 = S2_all[i]
            output_name = self._plot_output_name(i, n_outputs)

            # plt.figure(figsize=(6, 5))
            fig_width = max(6, 1.0 * len(self._param_labels()))
            plt.figure(figsize=(fig_width, fig_width))
            sns.heatmap(S2, annot=True, fmt=".2f", xticklabels=self._param_labels(), yticklabels=self._param_labels(), cmap="coolwarm")
            plt.title(rf"2nd order Sobol Indices - {output_name}")
            plt.tight_layout()

            filename = f"{sanitize_for_filename(output_name)}_n{self.num_samples}_2nd_order_idx.png"
            plt.savefig(os.path.join(self.output_dir, filename))
            plt.clf()
            plt.close()

    def _plot_output_name(self, i, n_outputs):
        """The plot title / file stem of output ``i``: a data_item's, or -- for the last
        outputs, with include_prediction_items -- a prediction feature's data_item_name."""
        pred_names = self._prediction_plot_names()
        first_pred = n_outputs - len(pred_names)
        if pred_names and i >= first_pred:
            return pred_names[i - first_pred]
        return rf"{obs_item_labels(self.obs_info)[i]} - experiment{self.obs_info['experiment_idxs'][i]}, subexperiment{self.obs_info['subexperiment_idxs'][i]}"

    def get_sobol_output_labels(self, num_labels):
        """
        Generates a list of output labels for Sobol sensitivity analysis plots.

        Labels are generated based on whether plotting information exists in self.obs_info
        
        Args:
            self (object): The instance containing the obs_info dictionary.
            sobol_indices (np.ndarray): Array used for determining the number of labels.
            S1_all (np.ndarray): Array used for determining the number of labels (often has same shape as sobol_indices).

        Returns:
            list: A list of formatted label strings.
        """
        
        end_range = num_labels

        has_plotting_info = (
            hasattr(self, "obs_info") and 
            self.obs_info and 
            bool(obs_item_labels(self.obs_info))
        )
        
        if has_plotting_info:
            # Use a rich label format with experimental details
            def generate_label(i):
                name = obs_item_labels(self.obs_info)[i]
                # Use .get() with a default for slightly more robustness
                exp_idx = self.obs_info.get('experiment_idxs', ['?'])[i]
                sub_idx = self.obs_info.get('subexperiment_idxs', ['?'])[i]
                # The rf"..." is used to render text as LaTeX/Math Text
                return rf"{name} (Exp{exp_idx}, Sub{sub_idx})"
        else:
            # Use a generic label format
            def generate_label(i):
                return f"feature_{i}"

        pred_labels = self._prediction_labels()
        num_data = end_range - len(pred_labels)
        output_labels = [generate_label(i) for i in range(num_data)] + pred_labels

        return output_labels
    
    @paper_style()
    def plot_sobol_heatmap(self, S1_all, ST_all):
        
        if self.rank != 0:
            return
        
        """
        Generates 2D heatmaps for first-order (S1) and total-order (ST) Sobol indices.
        
        The heatmaps show:
        Y-axis: Input Parameters (self._param_labels())
        X-axis: Model Outputs (concatenated names from self.obs_info)
        Color: Sobol Index Value
        
        Parameters:
            S1_all (np.ndarray): First-order Sobol indices, shape (n_outputs, n_params)
            ST_all (np.ndarray): Total-order Sobol indices, shape (n_outputs, n_params)
        """
        
        print("\nGenerating Sobol Index Heatmaps...")
        
        # 1. Define Axis Labels
        output_labels = self.get_sobol_output_labels(S1_all.shape[0])

        param_labels = [rf"{name}" for name in self.param_id_info["param_names_for_plotting"]]

        # Current shape: (n_outputs, n_params) -> Desired shape: (n_params, n_outputs)
        S1_heatmap_data = S1_all.T
        ST_heatmap_data = ST_all.T
        
        # Define the title prefix using the total sample count (N * (D+2))
        total_samples = S1_all.shape[1] * (S1_all.shape[0] + 2) if hasattr(self, 'num_params') else 'N/A'
        title_prefix = f"Sobol Indices (N={self.num_samples*(self.num_params+2)})"
        
        def create_heatmap(data, index_type):
            
            df_data = pd.DataFrame(data, index=param_labels, columns=output_labels)
            
            fig_width = max(10, len(output_labels) * 0.5) 
            fig_height = max(6, len(param_labels) * 0.5)
            
            plt.figure(figsize=(fig_width, fig_height))
            
            sns.heatmap(
                df_data,
                annot=True,               # Annotate with the index values
                fmt=".2f",                # Format annotations to 2 decimal places
                cmap="viridis",           # Good colormap for continuous data
                linewidths=0.5,           # Lines between cells
                linecolor='lightgray',
                cbar_kws={'label': f'{index_type} Index Value'}
            )

            plt.title(f'{title_prefix} - {index_type}', fontsize=14)
            plt.xlabel('Model Output', fontsize=12)
            plt.ylabel('Input Parameter', fontsize=12)
            
            plt.xticks(rotation=45, ha='right', fontsize=8) 
            plt.yticks(rotation=0, fontsize=8) 
            
            plt.tight_layout()
            
            file_name = f"{index_type.replace('-', '_')}_Sobol_Heatmap.png"
            save_path = os.path.join(self.output_dir, file_name)
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close()
            print(f"Saved {index_type} heatmap to {save_path}")

        create_heatmap(S1_heatmap_data, 'First-Order ($S_1$)')
        create_heatmap(ST_heatmap_data, 'Total-Order ($S_T$)')

    def _emulated_row(self):
        """One sample's outputs from the emulator, in the order the solver path produces them.

        ``get_predicted_features`` answers for every data_item (nan where the emulator has no
        feature). The solver path reduces only ``_observable_indices()``, and the labels are
        built from those, so the emulator row has to be the same subset: passing the full
        vector put item k's sensitivity under the label of the k-th *reported* item, and
        dropped every output past the number of labels.
        """
        predicted = np.asarray(self.sim_helper.get_predicted_features(), dtype=float)
        return [float(predicted[j]) for j in self._observable_indices()]

    def _observable_indices(self):
        """The data_items this analysis reports on (``observable_indices``)."""
        return observable_indices(self.obs_info)

    @staticmethod
    def _uniquify_output_names(labels, ops):
        """Labels made unique (``uniquify_output_names``)."""
        return uniquify_output_names(labels, ops)

    def _output_columns(self, n_outputs):
        """``(output_names, sources)`` of the ``n_outputs`` Sobol outputs: the column names the
        indices and outputs CSVs use, and ``(kind, index)`` per column, kind one of
        ``'data_item'``, ``'cost'`` and ``'prediction_item'`` (``output_labels``)."""
        # The same indices the feature loop used, so a label always names the output
        # beside it. Building these from range(len(names)) instead would shift every
        # column by one for each item the loop skipped.
        reported = self._observable_indices()
        # Prediction features (include_prediction_items) are the last outputs, labelled by
        # their data_item_name in the same "(Exp, Sub)" form.
        pred_labels = self._prediction_labels()
        n_data_outputs = n_outputs - len(pred_labels)
        pred_ops = (self.prediction_info or {}).get('operations') or []
        return output_labels(self.obs_info, reported[:n_data_outputs], pred_labels,
                             [pred_ops[i] for i in self._prediction_indices()],
                             cost=n_data_outputs > len(reported[:n_data_outputs]))

    def save_sobol_indices(self, S1_all, ST_all, S2_all):
        if self.rank != 0:
            return

        """
        Save all Sobol indices to single CSV files (one for S1/ST, one for S2).

        Parameters:
            S1_all (np.ndarray): First-order Sobol indices, shape (n_outputs, n_params)
            ST_all (np.ndarray): Total-order Sobol indices, shape (n_outputs, n_params)
            S2_all (np.ndarray): Second-order Sobol indices, shape (n_outputs, n_params, n_params)
        """
        n_outputs = S1_all.shape[0]
        param_names = self._param_labels()
        output_names, sources = self._output_columns(n_outputs)
        if self._prediction_labels():
            self._save_output_features(output_names, sources)

        # --- Save S1/ST indices ---
        df_Sobol = pd.DataFrame({'Parameter': param_names})
        for i, out_name in enumerate(output_names):
            df_Sobol[f"S1_{out_name}"] = S1_all[i]
            df_Sobol[f"ST_{out_name}"] = ST_all[i]
        file_name = f"all_outputs_n{self.num_samples}_Sobol_indices.csv"
        df_Sobol.to_csv(os.path.join(self.output_dir, file_name), index=False)

        # --- Save S2 indices ---
        # For each output, flatten S2 into a DataFrame with MultiIndex columns
        s2_dict = {}
        for i, out_name in enumerate(output_names):
            # S2_all[i]: (n_params, n_params)
            s2_flat = pd.DataFrame(
                S2_all[i],
                index=param_names,
                columns=param_names
            )
            # Rename columns to include output name
            s2_flat.columns = [f"{out_name}__{col}" for col in s2_flat.columns]
            s2_dict[out_name] = s2_flat

        # Concatenate all S2 DataFrames horizontally
        df_S2 = pd.concat([s2_dict[out_name] for out_name in output_names], axis=1)
        df_S2.index.name = "Parameter"
        file_name_S2 = f"all_outputs_n{self.num_samples}_Sobol_2nd_order_indices.csv"
        df_S2.to_csv(os.path.join(self.output_dir, file_name_S2))

    def _save_output_features(self, output_names, sources):
        """``sobol_output_features.json``: what each output column is, so a reader can tell
        the prediction features from the data_item features without parsing labels. Written
        only with include_prediction_items (without it every column is a data_item)."""
        item_names = obs_item_names(self.obs_info)
        pred_names = self._prediction_names()
        segments = prediction_features.feature_segments(
            self.prediction_info, self._prediction_indices(), self.protocol_info)
        records = []
        for out_name, (kind, idx) in zip(output_names, sources):
            record = {'output': out_name, 'kind': kind, 'data_item_name': None,
                      'experiment_idx': None, 'subexperiment_idx': None}
            if kind == 'data_item':
                record.update(data_item_name=str(item_names[idx]),
                              experiment_idx=int(self.obs_info['experiment_idxs'][idx]),
                              subexperiment_idx=int(self.obs_info['subexperiment_idxs'][idx]))
            elif kind == 'prediction_item':
                record.update(data_item_name=pred_names[idx],
                              experiment_idx=segments[idx][0],
                              subexperiment_idx=segments[idx][1])
            records.append(record)
        with open(os.path.join(self.output_dir, SOBOL_OUTPUT_FEATURES_FILE), 'w') as f:
            json.dump({'outputs': records}, f, indent=1)

    def save_sobol_samples_and_outputs(self):
        """Write the samples and outputs of the last :meth:`run`, in Saltelli order, so a later
        analysis can compute Sobol indices of any function of the outputs:

        * ``all_outputs_n<N>_Sobol_samples.csv`` -- one column per parameter label;
        * ``all_outputs_n<N>_Sobol_outputs.csv`` -- one column per output, named as in the
          indices CSV;
        * ``all_outputs_n<N>_Sobol_local_jacobian.csv`` -- after :meth:`run_local_jacobian`, one
          row per step, point and parameter (columns ``step``, ``point``, the point's row in the
          samples or -1 for the centre, and ``Parameter``): each output's derivative there,
          scaled to the parameter's prior range;
        * ``sobol_problem.json`` -- the SALib problem (``names``, ``bounds``), ``num_samples``,
          ``sample_type``, ``calc_second_order``, ``failed_samples`` (see
          :meth:`fill_failed_outputs`), the local Jacobian's options (JACOBIAN_DEFAULTS),
          ``points`` (rows), ``bases``, ``steps`` and ``failed_points`` (rows where a run
          failed), and
          per output its ``kind`` and, for a constant data_item, its obs_data ``std`` and
          ``weight`` (None otherwise).

        Returns the paths written (None on ranks other than 0)."""
        if self.rank != 0:
            return None
        outputs = np.asarray(self.outputs, dtype=float)
        samples = np.asarray(self.samples, dtype=float)
        output_names, sources = self._output_columns(outputs.shape[1])
        stem = os.path.join(self.output_dir, f"all_outputs_n{self.num_samples}_Sobol")
        paths = {'sobol_samples': f'{stem}_samples.csv', 'sobol_outputs': f'{stem}_outputs.csv',
                 'sobol_problem': os.path.join(self.output_dir, SOBOL_PROBLEM_FILE)}
        jacobian = getattr(self, 'local_jacobian', None)
        if jacobian is not None:
            paths['sobol_local_jacobian'] = f'{stem}_local_jacobian.csv'
            labels = list(self._param_labels())
            n_steps, n_points = jacobian.shape[:2]
            table = pd.DataFrame(jacobian.reshape(-1, jacobian.shape[3]), columns=output_names)
            table.insert(0, 'Parameter', labels * (n_steps * n_points))
            table.insert(0, 'point', np.tile(np.repeat(self.local_jacobian_rows, len(labels)),
                                             n_steps))
            table.insert(0, 'step', np.repeat(self.local_jacobian_steps, n_points * len(labels)))
            table.to_csv(paths['sobol_local_jacobian'], index=False)
        pd.DataFrame(samples, columns=self._param_labels()).to_csv(paths['sobol_samples'],
                                                                   index=False)
        pd.DataFrame(outputs, columns=output_names).to_csv(paths['sobol_outputs'], index=False)

        def scalar(value):
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            return value if np.isfinite(value) else None

        records = []
        for name, (kind, idx) in zip(output_names, sources):
            record = {'output': name, 'kind': kind, 'std': None, 'weight': None}
            if kind == 'data_item' and self.gt_df is not None:
                row = self.gt_df.iloc[idx]
                record['std'] = scalar(row.get('std'))
                weight = scalar(row.get('weight'))
                record['weight'] = 1.0 if weight is None else weight
            records.append(record)
        problem = {'names': list(self._param_labels()),
                   'bounds': [[float(lo), float(hi)] for lo, hi in
                              zip(self.SA_info['param_mins'], self.SA_info['param_maxs'])],
                   'num_samples': int(self.num_samples), 'sample_type': self.SA_info['sample_type'],
                   'calc_second_order': True,
                   'failed_samples': int(getattr(self, 'failed_samples', 0)), 'outputs': records}
        if jacobian is not None:
            problem['local_jacobian'] = {
                **self.jacobian,
                'points': [int(r) for r in self.local_jacobian_rows],
                'bases': self.local_jacobian_bases.tolist(),
                'steps': [float(h) for h in self.local_jacobian_steps],
                'failed_points': [int(r) for k, r in enumerate(self.local_jacobian_rows)
                                  if not np.all(np.isfinite(jacobian[:, k]))]}
        with open(paths['sobol_problem'], 'w') as f:
            json.dump(problem, f, indent=1)
        return paths

    def load_sobol_indices(self):
        """
        Loads S1 and ST indices from the saved CSV file and returns them as a dictionary.
        Returns:
            dict: { 'S1': {out_name: {param: val}}, 'ST': {out_name: {param: val}} }
        """
        file_name = f"all_outputs_n{self.num_samples}_Sobol_indices.csv"
        return read_sobol_indices(os.path.join(self.output_dir, file_name))
 
    def local_jacobian_points(self, samples):
        """``(rows, bases)``: where run_local_jacobian differentiates. With
        ``jacobian_location: base_points``, the first ``jacobian_points`` Saltelli base points
        (the rows of ``samples`` starting each block of 2M + 2, which come from a Sobol sequence
        and so spread over the box) and their rows; with ``centre``, the centre of the box
        (the geometric mean of bounds that share a sign, else the midpoint), row -1."""
        samples = np.asarray(samples, float)
        if not self.jacobian['jacobian_points']:
            return np.array([], dtype=int), np.zeros((0, samples.shape[1]))
        if self.jacobian['jacobian_location'] == 'centre':
            lows, highs = self._bounds()
            centre = np.where(lows * highs > 0, np.sign(highs) * np.sqrt(np.abs(lows * highs)),
                              0.5 * (lows + highs))
            return np.array([-1]), centre[None, :]
        block = 2 * samples.shape[1] + 2
        rows = np.arange(min(self.jacobian['jacobian_points'], len(samples) // block)) * block
        return rows, samples[rows]

    def stepped(self, base, i, step):
        """``base`` with parameter ``i`` moved by ``step`` (negative: down): times
        ``exp(step)``, or, when its bounds straddle 0, plus ``step * (max - min)``."""
        lows, highs = self._bounds()
        point = np.array(base, dtype=float)
        if lows[i] * highs[i] > 0:
            point[i] *= np.exp(step)
        else:
            point[i] += step * (highs[i] - lows[i])
        return point

    def _bounds(self):
        return (np.asarray(self.SA_info['param_mins'], float),
                np.asarray(self.SA_info['param_maxs'], float))

    def range_units(self):
        """Each parameter's prior range in the coordinate run_local_jacobian steps in:
        ``ln(max / min)`` when the bounds share a sign, else ``max - min`` (a step of
        ``h * (max - min)`` is then ``h`` of it)."""
        lows, highs = self._bounds()
        same_sign = lows * highs > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(same_sign, np.abs(np.log(np.abs(highs / lows))), 1.0)

    def jacobian_steps(self):
        h = self.jacobian['jacobian_step']
        return [h, h / 2] if self.jacobian['jacobian_check_steps'] else [h]

    def run_local_jacobian(self, samples, outputs):
        """Local derivatives of the outputs for a PCA reduction's redundancy check, where
        local_jacobian_points says, by ``jacobian_scheme`` differences of ``jacobian_step``
        (and half of it with ``jacobian_check_steps``), spread over the ranks as the samples
        are. ``outputs`` are the Sobol run's own (NaN where a run failed): a forward difference
        at a base point uses them, so it costs ``jacobian_points * M`` runs per step, central
        ones twice that. Each derivative is scaled to the parameter's whole prior range (times
        range_units), so it reads as the change in each output if the slope there held across
        the range.

        Kept on rank 0 as ``self.local_jacobian`` (steps x points x parameters x outputs, NaN
        where a run failed), with ``self.local_jacobian_rows``, ``self.local_jacobian_bases``
        and ``self.local_jacobian_steps`` for :meth:`save_sobol_samples_and_outputs`. A PCA
        parameter reduction compares these effects point by point to tell parameters that move
        the data the same way (a product, a ratio) apart: local derivatives keep that exact,
        which finite jumps between Saltelli samples do not."""
        rows, bases = self.local_jacobian_points(samples)
        self.local_jacobian = None
        if not len(rows):
            return None
        n_params = bases.shape[1]
        central = self.jacobian['jacobian_scheme'] == 'central'
        steps = self.jacobian_steps()
        signs = (1, -1) if central else (1,)
        points = [self.stepped(base, i, sign * h)
                  for h in steps for base in bases for i in range(n_params) for sign in signs]
        need_base = not central and rows[0] < 0
        if need_base:
            points = list(bases) + points
        progress = getattr(self, 'progress', None)
        if progress is not None:
            progress.phase('local_jacobian', len(points))
        results = self._outputs_counted_in('local_jacobian', np.array(points))
        if self.rank != 0:
            return None
        results = np.asarray(results, dtype=float)
        if need_base:
            base_out, results = results[:len(bases)], results[len(bases):]
        else:
            base_out = np.asarray(outputs, dtype=float)[rows] if not central else None
        results = results.reshape(len(steps), len(bases), n_params, len(signs), -1)
        units = self.range_units()[None, None, :, None]
        h = np.array(steps)[:, None, None, None]
        if central:
            jacobian = (results[..., 0, :] - results[..., 1, :]) / (2 * h)
        else:
            jacobian = (results[..., 0, :] - base_out[None, :, None, :]) / h
        self.local_jacobian = jacobian * units
        self.local_jacobian_rows, self.local_jacobian_bases = rows, bases
        self.local_jacobian_steps = steps
        return self.local_jacobian

    def run(self, finish_progress=True):
        """The Sobol indices ``(S1, ST, S2)`` on rank 0 (None on the others), after the Saltelli
        samples and the local Jacobian (run_local_jacobian) have run, spread over the MPI ranks;
        one process runs them all.

        Rank 0 writes the run's progress.json (kind ``sobol``; phases ``sampling``,
        ``local_jacobian`` when there are derivatives to take, and ``analysis``), the design
        and each sample's status as the ranks report it (SOBOL_DESIGN_FILE,
        SOBOL_SAMPLE_STATUS_FILE), and at the end SOBOL_CONVERGENCE_FILE. The progress file's
        state is ``done`` when this returns; a caller that writes the results afterwards
        passes ``finish_progress=False`` and calls ``self.progress.finish()`` once they are
        written (``finish('failed')`` if that fails), so ``done`` means the files are there."""
        # Every rank builds its helper to run its samples, and checks the parameters on every
        # run, not only when the helper is built: a refused setup (#1088) stops here, before
        # the design or the progress file is written, however often run() is called.
        self._refuse_input_and_output(self.sim_helper)
        samples = self.generate_samples()
        self.samples = samples
        self.progress = progress = ProgressFile(getattr(self, 'output_dir', None), 'sobol',
                                                getattr(self, 'comm', None))
        try:
            self._start_sample_status(samples)
            progress.phase('sampling', len(samples))
            outputs = self._outputs_counted_in('sampling', samples)
            self.run_local_jacobian(samples, outputs)
            if self.rank != 0:
                return None, None, None
            progress.phase('analysis', 1, state='running')
            indices = self.sobol_index(outputs)
            if progress.active:
                self.save_sobol_convergence(indices[0], indices[1])
            progress.update('analysis', done=1)
        except BaseException:
            progress.finish('failed')
            raise
        if finish_progress:
            progress.finish()
        return indices


def observable_indices(obs_info):
    """The data_items a sensitivity analysis reports on, by index into ``obs_info``.

    An item with no operation, or with zero weight, is not an observable here.
    A recorded trace carried for plotting is both: there is no scalar to reduce
    it to, and nothing is fitted to it, so its "sensitivity" would not be a
    number anyone should read. Skipped before the model is asked for it rather
    than computed and dropped afterwards -- reducing a trace costs the same as
    reducing a real observable, and every sample pays it.
    """
    operations = obs_info.get('operations') or []
    # Each weight vector is indexed by position among items of its own data_type, not
    # by data_item: map every weight back through its *_idx_to_obs_idx. Indexing
    # weight_const_vec by data_item index reads another item's weight whenever a
    # non-constant precedes a constant -- in a joint obs_data that reported other
    # datasets' zero-weighted items and dropped weighted ones.
    weighted = {}
    for kind in ('const', 'series', 'amp', 'phase'):
        weights = obs_info.get('weight_%s_vec' % kind)
        idx_map = obs_info.get('%s_idx_to_obs_idx' % kind)
        if weights is None or idx_map is None:
            continue
        for weight, obs_idx in zip(weights, idx_map):
            weighted[int(obs_idx)] = bool(np.any(np.asarray(weight, dtype=float)))
    keep = []
    for index, operation in enumerate(operations):
        if operation is None:
            continue
        if not weighted.get(index, True):
            continue
        keep.append(index)
    return keep


def uniquify_output_names(labels, ops):
    """Return labels guaranteed unique so each Sobol output keeps its own
    column. pandas assigns DataFrame columns by label, so a repeated label
    would let a later data_item silently overwrite an earlier one and the
    outputs would collapse to one-per-name (issue #240). Repeated labels are
    first distinguished by their operation, then by a ' #k' suffix."""
    counts = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    stage1 = [
        f"{lab} [{ops[i]}]" if counts[lab] > 1 and ops[i] else lab
        for i, lab in enumerate(labels)
    ]
    seen, out = {}, []
    for lab in stage1:
        if lab in seen:
            seen[lab] += 1
            out.append(f"{lab} #{seen[lab]}")
        else:
            seen[lab] = 1
            out.append(lab)
    return out


def output_labels(obs_info, indices, prediction_labels=(), prediction_ops=(), cost=False):
    """``(labels, sources)``: the Sobol output label of each data_item in ``indices``
    (``"<item_name_for_plotting> (Exp<e>, Sub<s>)"``), then ``"Cost"`` with ``cost``, then
    ``prediction_labels``; made unique by ``uniquify_output_names``. ``sources`` is
    ``(kind, index)`` per label, kind ``'data_item'``, ``'cost'`` or ``'prediction_item'``.

    The local sensitivity analysis labels its signed rows with this too, so a Sobol index and a
    local coefficient of one observable have one label.
    """
    names = obs_item_labels(obs_info)
    exps = obs_info['experiment_idxs']
    subs = obs_info['subexperiment_idxs']
    ops = obs_info.get('operations') or []
    labels, label_ops, sources = [], [], []
    for i in indices:
        labels.append(f"{names[i]} (Exp{exps[i]}, Sub{subs[i]})")
        label_ops.append(ops[i] if i < len(ops) else None)
        sources.append(('data_item', i))
    if cost:
        labels.append("Cost")
        label_ops.append(None)
        sources.append(('cost', None))
    for k, label in enumerate(prediction_labels):
        labels.append(label)
        label_ops.append(prediction_ops[k] if k < len(prediction_ops) else None)
        sources.append(('prediction_item', k))
    return uniquify_output_names(labels, label_ops), sources
