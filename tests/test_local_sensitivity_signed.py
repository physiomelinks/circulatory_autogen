"""The local sensitivity analysis's signed relative coefficients, d ln Y / d ln p, and their row
labels, which are the Sobol indices' so one heatmap can show both."""
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from libcuflynx.param_id.paramID import observable_labels
from libcuflynx.sensitivity_analysis.sensitivityAnalysis import (LOCAL_SIGNED_FILE,
                                                                 SensitivityAnalysis)
from libcuflynx.sensitivity_analysis.sobolSA import observable_indices, sobol_SA

_AFFINE = os.path.join(os.path.dirname(__file__), 'test_inputs', 'affine_native.cellml')
K, B, C = 2.0, 3.0, 6.0
OBS_INFO = {'num_obs': 3, 'item_names_for_plotting': ['dec', 'inc', 'zero'],
            'experiment_idxs': [0, 0, 1], 'subexperiment_idxs': [0, 0, 0],
            'operations': ['max', 'max', 'mean'], 'weight_const_vec': [1.0, 1.0, 1.0],
            'const_idx_to_obs_idx': [0, 1, 2]}


class _Engine:
    """A model with three scalar features of k and b: ``dec = C / k`` (decreasing in k),
    ``inc = -b k`` (negative, its magnitude increasing in k and b) and ``zero = 0``."""
    obs_info = OBS_INFO
    param_id_info = {'param_names': [['A/k'], ['A/b']], 'param_labels': ['A/k', 'A/b']}
    protocol_info = {'num_sub_per_exp': [1, 1]}
    sim_helper = SimpleNamespace(get_init_param_vals=lambda names: [K, B])

    def _observable_label(self, i):
        return observable_labels(self.obs_info)[i]

    def get_cost_obs_and_pred_from_params(self, p, reset=True):
        return None, [p, p], None

    def obs_output_dicts_per_segment(self, operands_list):
        return [{'const': [C / k, -b * k, 0.0]} for k, b in operands_list]

    def get_observable_sensitivities(self, p, gradient_method=None, fd_rel_step=None):
        k, b = p
        rows = [{'A/k': -C / k ** 2, 'A/b': 0.0}, {'A/k': -b, 'A/b': -k},
                {'A/k': 0.0, 'A/b': 0.0}]
        return {self._observable_label(i): row for i, row in enumerate(rows)}


def _analysis(out_dir):
    sa = SensitivityAnalysis.__new__(SensitivityAnalysis)
    sa.sa_options = {'method': 'local', 'output_dir': str(out_dir)}
    sa._local_engine = SimpleNamespace(param_id=_Engine())
    sa._record_in_study = lambda method: None
    sa.local_sensitivities = None
    return sa


@pytest.mark.unit
def test_the_signed_coefficient_is_negative_for_a_decreasing_output(tmp_path):
    local = _analysis(tmp_path).run_local_sensitivity()
    signed = pd.read_csv(os.path.join(tmp_path, LOCAL_SIGNED_FILE), index_col='output')
    assert list(signed.columns) == ['A/k', 'A/b']
    # d ln(C/k) / d ln k = -1
    assert signed.loc['dec (Exp0, Sub0)', 'A/k'] == pytest.approx(-1.0)
    # d ln(-bk) / d ln k = +1: the unsigned file, |p| dY/dp / |Y|, says -1 for a negative Y
    assert signed.loc['inc (Exp0, Sub0)'].tolist() == pytest.approx([1.0, 1.0])
    assert local['relative'][1].tolist() == pytest.approx([-1.0, -1.0])
    assert signed.loc['dec (Exp0, Sub0)', 'A/b'] == 0.0
    # undefined where the feature is 0: NaN, where the unsigned file says 0.0
    assert signed.loc['zero (Exp1, Sub0)'].isna().all()
    assert np.all(local['relative'][2] == 0.0)
    assert local['nominal_feature_vals'] == pytest.approx([C / K, -B * K, 0.0])


@pytest.mark.unit
def test_the_signed_rows_have_the_sobol_outputs_labels(tmp_path):
    local = _analysis(tmp_path).run_local_sensitivity()
    sobol = SimpleNamespace(obs_info=OBS_INFO, prediction_info=None,
                            _observable_indices=lambda: observable_indices(OBS_INFO),
                            _prediction_labels=lambda: [], _prediction_indices=lambda: [])
    columns, _ = sobol_SA._output_columns(sobol, 3)
    assert local['signed_output_names'] == columns
    signed = pd.read_csv(os.path.join(tmp_path, LOCAL_SIGNED_FILE), index_col='output')
    assert list(signed.index) == columns


@pytest.mark.unit
def test_an_item_named_in_two_experiments_keeps_the_sobol_label(tmp_path):
    """One name in two experiments: the engine's label is ``y [exp 1, sub 0]``, the Sobol
    output's ``y (Exp1, Sub0)``; the signed row has the Sobol one."""
    obs_info = dict(OBS_INFO, item_names_for_plotting=['y', 'zero', 'y'])

    class Engine(_Engine):
        pass
    Engine.obs_info = obs_info
    sa = _analysis(tmp_path)
    sa._local_engine = SimpleNamespace(param_id=Engine())
    local = sa.run_local_sensitivity()
    sobol = SimpleNamespace(obs_info=obs_info, prediction_info=None,
                            _observable_indices=lambda: observable_indices(obs_info),
                            _prediction_labels=lambda: [], _prediction_indices=lambda: [])
    columns, _ = sobol_SA._output_columns(sobol, 3)
    assert local['output_names'][2] == 'y [exp 1, sub 0]'
    assert local['signed_output_names'] == columns == ['y (Exp0, Sub0)', 'zero (Exp0, Sub0)',
                                                       'y (Exp1, Sub0)']


@pytest.mark.unit
def test_items_sharing_a_label_experiment_and_sub_experiment_keep_their_own_rows(tmp_path):
    """Two items with one item_name_for_plotting in one experiment and sub-experiment, differing
    by operation (#1121): each keeps its own row in all three local sensitivity files, with its
    own coefficients, instead of the second overwriting the first."""
    obs_info = dict(OBS_INFO, item_names_for_plotting=['x', 'x', 'zero'],
                    operations=['min', 'max', 'mean'])

    class Engine(_Engine):
        pass
    Engine.obs_info = obs_info
    sa = _analysis(tmp_path)
    sa._local_engine = SimpleNamespace(param_id=Engine())
    local = sa.run_local_sensitivity()
    assert local['output_names'][:2] == ['x [exp 0, sub 0] [min]', 'x [exp 0, sub 0] [max]']
    for key in ('absolute', 'relative', 'signed'):
        table = pd.read_csv(os.path.join(tmp_path, f'local_sensitivity_{key}.csv'),
                            index_col='output')
        assert len(table) == 3 and table.index.is_unique, key
    signed = pd.read_csv(os.path.join(tmp_path, LOCAL_SIGNED_FILE), index_col='output')
    assert list(signed.index[:2]) == ['x (Exp0, Sub0) [min]', 'x (Exp0, Sub0) [max]']
    assert signed.iloc[0, 0] == pytest.approx(-1.0)  # dec = C / k
    assert signed.iloc[1].tolist() == pytest.approx([1.0, 1.0])  # inc = -b k


@pytest.mark.unit
def test_a_zero_weight_item_sharing_a_label_gets_its_own_signed_row(tmp_path):
    """Two items "x" in one experiment and sub-experiment, the second with weight 0, which the
    Sobol analysis does not report (#1121): the weighted item keeps the Sobol label, and the
    zero-weight one gets its operation, so no two signed rows share a label."""
    obs_info = dict(OBS_INFO, item_names_for_plotting=['x', 'x', 'zero'],
                    operations=['min', 'max', 'mean'], weight_const_vec=[1.0, 0.0, 1.0])

    class Engine(_Engine):
        pass
    Engine.obs_info = obs_info
    sa = _analysis(tmp_path)
    sa._local_engine = SimpleNamespace(param_id=Engine())
    local = sa.run_local_sensitivity()
    assert local['signed_output_names'] == ['x (Exp0, Sub0)', 'x (Exp0, Sub0) [max]',
                                            'zero (Exp1, Sub0)']
    signed = pd.read_csv(os.path.join(tmp_path, LOCAL_SIGNED_FILE), index_col='output')
    assert signed.index.is_unique
    assert signed.loc['x (Exp0, Sub0)', 'A/k'] == pytest.approx(-1.0)  # dec = C / k, weighted


@pytest.mark.integration
@pytest.mark.solver
@pytest.mark.parametrize('solver, gradient_method', [
    ('CVODE_myokit', 'FD'), ('casadi_integrator', 'FD'), ('casadi_integrator', 'auto')])
def test_each_row_is_relative_to_its_own_sub_experiments_value(solver, gradient_method, tmp_path):
    """Several experiments and sub-experiments, each with its own c1, against the exact
    solution: dx/dt = -theta c1 x from x(0) = 2, so at the end of a sub-experiment
    d ln x / d ln theta = -theta S, with S the sum of c1 dt over the experiment so far."""
    out = str(tmp_path)
    model_dir = tmp_path / 'affine'
    model_dir.mkdir()
    model_type, solver_info = 'cellml', {'rtol': 1e-10, 'atol': 1e-12}
    if solver == 'casadi_integrator':
        pytest.importorskip('casadi')
        from libcuflynx.generators.PythonGenerator import PythonGenerator
        PythonGenerator(_AFFINE, output_dir=str(model_dir), module_name='affine',
                        casadi_compat=True).generate()
        model_type = 'casadi_python'
        solver_info = {'method': 'cvodes', 'reltol': 1e-10, 'abstol': 1e-12}
    else:
        pytest.importorskip('myokit')
        shutil.copy(_AFFINE, model_dir / 'affine.cellml')
    sim_times, c1 = [[1.0, 0.5, 2.0], [1.5, 1.0]], [[0.7, 1.5, 0.2], [0.4, 1.1]]
    segments = [(exp, sub) for exp, row in enumerate(c1) for sub in range(len(row))]
    obs = {'protocol_info': {'pre_times': [0.0, 0.0], 'sim_times': sim_times,
                             'params_to_change': {'affine/c1': c1}},
           'data_items': [{'data_item_name': f'x{exp}{sub}', 'data_type': 'constant',
                           'operation': 'min', 'operands': ['affine/x'], 'unit': 'dimensionless',
                           'weight': 1.0, 'value': 1.0, 'std': 0.1, 'experiment_idx': exp,
                           'subexperiment_idx': sub, 'plot_type': 'horizontal'}
                          for exp, sub in segments]}
    params = {'version': 1, 'params': [{'name': 'theta', 'targets': ['affine/theta'],
                                        'min': 0.2, 'max': 5.0}]}
    paths = {}
    for name, doc in (('obs', obs), ('params', params)):
        paths[name] = os.path.join(out, f'{name}.json')
        with open(paths[name], 'w') as f:
            json.dump(doc, f)
    sa_options = {'method': 'local', 'output_dir': out, 'gradient_method': gradient_method}
    sa = SensitivityAnalysis.init_from_dict({
        'file_prefix': 'affine', 'input_param_file': 'unused.json', 'model_type': model_type,
        'solver': solver, 'solver_info': dict(solver_info, solver=solver), 'dt': 0.01,
        'pre_time': 0.0, 'sim_time': 1.0, 'param_id_method': 'sp_minimize',
        'do_ad': solver == 'casadi_integrator', 'param_id_obs_path': paths['obs'],
        'params_for_id_path': paths['params'], 'param_id_output_dir': out,
        'resources_dir': out, 'generated_models_dir': out, 'sa_options': sa_options})
    sa.run_local_sensitivity()

    exponent = np.array([np.dot(c1[exp][:sub + 1], sim_times[exp][:sub + 1])
                         for exp, sub in segments])
    expected = {'signed': -exponent, 'relative': -exponent,
                'absolute': -exponent * 2.0 * np.exp(-exponent)}
    for kind, values in expected.items():
        table = pd.read_csv(os.path.join(out, f'local_sensitivity_{kind}.csv'), index_col=0)
        np.testing.assert_allclose(table.iloc[:, 0], values, rtol=1e-4, err_msg=kind)
