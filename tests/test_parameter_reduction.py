"""Parameter reduction from a Sobol analysis (sensitivity_analysis/parameter_reduction.py).

The Sobol runs here are of analytic functions, sampled and analysed with SALib directly and
saved in the layout sobolSA writes, so no model is simulated.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from SALib.analyze import sobol
from SALib.sample import saltelli

from libcuflynx.parsers.PrimitiveParsers import analysis_options
from libcuflynx.sensitivity_analysis.parameter_reduction import (
    PATH_OPTIONS, REDUCTIONS, ParamReduction, PCASobolReduction, SobolReduction,
    SensitivityFilesError,
    run_param_reduction, sobol_run_files)
from libcuflynx.sensitivity_analysis.sobolSA import jacobian_options
from libcuflynx.utilities.mpi_utils import launcher_environment
from libcuflynx.utilities.params_for_id_file import write_params_for_id

PARAMS = ['m/A', 'm/B', 'm/C', 'm/D']


def _toy_outputs(x):
    """A and B enter only as their product; C on its own; D far below the noise."""
    a, b, c, d = x.T
    return {'y1': (a * b, 0.05), 'y2': (2 * a * b + c, 0.1), 'y3': (c, 0.05),
            'y4': (0.01 * d, 0.1)}


def _write_sobol_run(directory, outputs_of=_toy_outputs, params=PARAMS, n=256, std_scale=1.0,
                     with_samples=True, with_jacobian=True, bounds=None, jacobian=None):
    """A Sobol run of ``outputs_of`` in ``directory``, in sobolSA's file layout, with the local
    Jacobian sobolSA.run_local_jacobian saves (forward differences at the first
    ``jacobian_points`` Saltelli base points, by default), made by sobolSA's own methods with
    the sa_options ``jacobian``."""
    os.makedirs(directory, exist_ok=True)
    bounds = bounds or [[1.0, 2.0]] * len(params)
    problem = {'num_vars': len(params), 'names': params, 'bounds': bounds}
    samples = saltelli.sample(problem, n, calc_second_order=True)
    outputs = outputs_of(samples)
    stem = os.path.join(directory, f'all_outputs_n{n}_Sobol')
    table = pd.DataFrame({'Parameter': params})
    for name, (values, _) in outputs.items():
        result = sobol.analyze(dict(problem, names=pd.Series(params)), values,
                               calc_second_order=True)
        table[f'S1_{name}'], table[f'ST_{name}'] = result['S1'], result['ST']
    table.to_csv(f'{stem}_indices.csv', index=False)
    if with_samples:
        columns = list(outputs)
        values = np.column_stack([outputs[k][0] for k in columns])
        pd.DataFrame(samples, columns=params).to_csv(f'{stem}_samples.csv', index=False)
        pd.DataFrame(values, columns=columns).to_csv(f'{stem}_outputs.csv', index=False)
        meta = {}
        if with_jacobian:
            sa = _bare_sobol_sa(*zip(*bounds), lambda x: [outputs_of(x[None, :])[k][0][0]
                                                           for k in columns])
            sa.jacobian = jacobian_options(jacobian)
            j = sa.run_local_jacobian(samples, values)
            rows, steps = sa.local_jacobian_rows, sa.local_jacobian_steps
            frame = pd.DataFrame(j.reshape(-1, len(columns)), columns=columns)
            frame.insert(0, 'Parameter', params * (len(steps) * len(rows)))
            frame.insert(0, 'point', np.tile(np.repeat(rows, len(params)), len(steps)))
            frame.insert(0, 'step', np.repeat(steps, len(rows) * len(params)))
            frame.to_csv(f'{stem}_local_jacobian.csv', index=False)
            meta = {'local_jacobian': {'points': rows.tolist(), 'steps': steps}}
        with open(os.path.join(directory, 'sobol_problem.json'), 'w') as f:
            json.dump({'names': params, 'bounds': bounds, 'num_samples': n,
                       'sample_type': 'saltelli', 'calc_second_order': True, **meta,
                       'outputs': [{'output': k, 'kind': 'data_item',
                                    'std': None if std is None else std * std_scale,
                                    'weight': 1.0} for k, (_, std) in outputs.items()]}, f)
    return directory


def _params_for_id(path, params=PARAMS):
    write_params_for_id(path, [{'targets': [p], 'min': 1.0, 'max': 2.0,
                                'name_for_plotting': p.split('/')[1]} for p in params])
    return path


@pytest.mark.unit
def test_pca_keeps_one_of_two_parameters_that_move_the_data_together(tmp_path):
    run = _write_sobol_run(str(tmp_path / 'sa'))
    source = _params_for_id(str(tmp_path / 'params_for_id.json'))

    pca = PCASobolReduction()
    kept = pca.reduce(run, source, str(tmp_path / 'pca' / 'kept.json'))
    names = [row['parameter'] for row in kept]
    # two informative modes: A*B and C. One of A and B, never both; never D.
    assert len(names) == 2 and 'm/C' in names
    assert len({'m/A', 'm/B'} & set(names)) == 1
    assert [row['mode'] for row in kept] == sorted(row['mode'] for row in kept)
    report = json.loads((tmp_path / 'pca' / 'param_reduction.json').read_text())
    assert report['n_informative_modes'] == 2
    for name in ('pca_modes.csv', 'pca_mode_sobol_indices.csv'):
        assert (tmp_path / 'pca' / name).is_file()

    # Top-N by max ST over the raw outputs keeps D, which alone drives y4 although y4 moves
    # by a tenth of its noise, ahead of A*B, the largest effect on the data.
    simple = [row['parameter'] for row in SobolReduction(n_params=2).reduce(
        run, source, str(tmp_path / 'simple' / 'kept.json'))]
    assert set(simple) == {'m/C', 'm/D'}


@pytest.mark.unit
def test_a_reduction_names_a_nested_vessels_parameters_by_their_path(tmp_path):
    """Sobol names a nested vessel's parameter by its model name (h__lv/C); the reduction
    reports it as the params_for_id writes it (h/lv/C), which add_reduction takes back."""
    model_names = ['m/A', 'm/B', 'h__lv/C', 'h__lv/D']
    run = _write_sobol_run(str(tmp_path / 'sa'), params=model_names)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'),
                            ['m/A', 'm/B', 'h/lv/C', 'h/lv/D'])
    kept = SobolReduction(n_params=2).reduce(run, source, str(tmp_path / 'out' / 'kept.json'))
    assert {row['parameter'] for row in kept} == {'h/lv/C', 'h/lv/D'}
    report = json.loads((tmp_path / 'out' / 'param_reduction.json').read_text())
    assert {row['parameter'] for row in report['selected']} == {'h/lv/C', 'h/lv/D'}
    for names in (['h/lv/C', 'm/A'], ['h__lv/C', 'm/A']):
        out = str(tmp_path / 'by_hand' / 'kept.json')
        assert ParamReduction.write_params_for_id(source, out, names) == 2


@pytest.mark.unit
def test_a_mode_inside_the_noise_is_not_informative(tmp_path):
    source = _params_for_id(str(tmp_path / 'params_for_id.json'))
    quiet = _write_sobol_run(str(tmp_path / 'quiet'), std_scale=1e3)
    with pytest.raises(ValueError, match='kept no parameter'):
        PCASobolReduction().reduce(quiet, source, str(tmp_path / 'out' / 'kept.json'))
    # the noise floor is the option: lowered, the same modes count again
    kept = PCASobolReduction(min_mode_std=1e-4).reduce(quiet, source,
                                                       str(tmp_path / 'out' / 'kept.json'))
    assert 'm/C' in [row['parameter'] for row in kept]


@pytest.mark.unit
def test_with_one_output_the_mode_indices_are_the_output_indices(tmp_path):
    run = _write_sobol_run(str(tmp_path / 'sa'),
                           outputs_of=lambda x: {'y': (x[:, 0] + 0.5 * x[:, 2] ** 2, 0.01)})
    files = sobol_run_files(run)
    PCASobolReduction().select(files, str(tmp_path))
    modes = pd.read_csv(tmp_path / 'pca_mode_sobol_indices.csv').set_index('Parameter')
    raw = pd.read_csv(files['indices']).set_index('Parameter')
    # a mode score is an affine function of the one output, so the indices are the same
    assert modes['ST_mode_1'].to_numpy() == pytest.approx(raw['ST_y'].to_numpy(), abs=1e-9)
    assert modes['S1_mode_1'].to_numpy() == pytest.approx(raw['S1_y'].to_numpy(), abs=1e-9)


@pytest.mark.unit
def test_a_pca_reduction_needs_the_saved_samples(tmp_path):
    run = _write_sobol_run(str(tmp_path / 'sa'), with_samples=False)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'))
    with pytest.raises(SensitivityFilesError, match='rerun the Sobol analysis'):
        PCASobolReduction().reduce(run, source, str(tmp_path / 'out' / 'kept.json'))
    # the sobol method reads only the indices
    assert SobolReduction(n_params=1).reduce(run, source, str(tmp_path / 'out' / 'kept.json'))


@pytest.mark.unit
def test_options_are_the_param_reduction_options_descriptors():
    descriptors = {o['name']: o for o in analysis_options('param_reduction')}
    # every option is read by a method, or says where to read and write
    read = set().union(*(cls.OPTIONS for cls in REDUCTIONS.values())) | {'method'}
    assert set(descriptors) == read | set(PATH_OPTIONS)
    assert descriptors['method']['choices'] == list(REDUCTIONS)
    # each method's defaults are the descriptors'
    pca = ParamReduction.from_options({})
    assert isinstance(pca, PCASobolReduction)
    for name in PCASobolReduction.OPTIONS:
        assert getattr(pca, name) == descriptors[name]['default']
    sobol_defaults = ParamReduction.from_options({'method': 'sobol', 'n_params': 2}).as_dict()
    for name in ('index_type', 'criterion', 'threshold'):
        assert sobol_defaults[name] == descriptors[name]['default']
    # round trip, and the paths are ignored
    options = {'method': 'pca', 'n_params': 3, 'index_type': 'S1', 'min_mode_std': 2.0,
               'variance_fraction': 0.9, 'min_index': 0.1, 'redundancy_check': False,
               'redundancy_statistic': 'rms', 'redundancy_converged_only': True,
               'redundancy_convergence_tol': 0.2}
    assert ParamReduction.from_options(dict(options, sensitivity_dir='x')).as_dict() == options
    # an option of the other method at its default is fine (a filled-in form); changed, not
    assert ParamReduction.from_options({'method': 'pca', 'criterion': 'max'})
    with pytest.raises(ValueError, match="criterion is not read by method 'pca'"):
        ParamReduction.from_options({'method': 'pca', 'criterion': 'mean'})
    with pytest.raises(ValueError, match='has no'):
        ParamReduction.from_options({'top_n': 3})
    with pytest.raises(ValueError, match='method is one of'):
        ParamReduction.from_options({'method': 'svd'})


@pytest.mark.unit
def test_run_param_reduction_writes_into_its_output_dir(tmp_path):
    run = _write_sobol_run(str(tmp_path / 'sa'))
    source = _params_for_id(str(tmp_path / 'params_for_id.json'))
    inp = {'sa_options': {'output_dir': run}, 'params_for_id_path': source,
           'param_reduction_options': {'method': 'pca'}}
    kept = run_param_reduction(inp)
    out = tmp_path / 'sa' / 'param_reduction'
    assert (out / 'reduced_params_for_id.json').is_file()
    assert json.loads((out / 'param_reduction.json').read_text())['selected'] == kept


_RAISING_REDUCTION_SCRIPT = '''
import sys
from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
from libcuflynx.sensitivity_analysis import parameter_reduction
from libcuflynx.sensitivity_analysis.sensitivityAnalysis import SensitivityAnalysis
from libcuflynx.scripts import sensitivity_analysis_run_script as script

class _Agent:
    def run_sensitivity_analysis(self):
        pass

def _boom(inp):
    raise ValueError('reduction failed on rank 0')

YamlFileParser.parse_user_inputs_file = lambda self, inp, **kw: inp
SensitivityAnalysis.init_from_dict = staticmethod(lambda inp: _Agent())
parameter_reduction.run_param_reduction = _boom
rank = script.MPI.COMM_WORLD.Get_rank()
try:
    script.run_SA({'do_param_reduction': True})
except ValueError as exc:
    print(f'RANK{rank} RAISED {exc}', flush=True)
    sys.exit(0)
print(f'RANK{rank} NO ERROR', flush=True)
'''


@pytest.mark.unit
def test_a_failing_reduction_raises_on_every_rank_instead_of_hanging_them(tmp_path):
    """run_SA reduces on rank 0; if that raises, the other ranks must raise too, not wait at
    a barrier for a rank that has left. A hang fails the test by the timeout."""
    import subprocess
    import sys
    script = tmp_path / 'run.py'
    script.write_text(_RAISING_REDUCTION_SCRIPT)
    env = dict(launcher_environment(os.environ), OMP_NUM_THREADS='1')
    try:
        proc = subprocess.run(['mpiexec', '-n', '2', sys.executable, str(script)], env=env,
                              capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail('a rank hung after the reduction failed on rank 0')
    for rank in (0, 1):
        assert f'RANK{rank} RAISED reduction failed on rank 0' in proc.stdout, \
            proc.stdout + proc.stderr


@pytest.mark.unit
def test_default_has_no_relative_cut_so_a_resolved_small_mode_is_kept(tmp_path):
    # C moves the data 5.8 noise stds but is ~0.2% of the scaled variance next to A*B
    params = ['m/A', 'm/B', 'm/C']

    def outputs(x):
        a, b, c = x.T
        return {'y1': (a * b, 0.005), 'y3': (c, 0.05)}

    run = _write_sobol_run(str(tmp_path / 'sa'), outputs_of=outputs, params=params)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params=params)
    assert PCASobolReduction().variance_fraction == 1.0
    kept = [r['parameter'] for r in PCASobolReduction().reduce(
        run, source, str(tmp_path / 'default' / 'kept.json'))]
    assert 'm/C' in kept and len({'m/A', 'm/B'} & set(kept)) == 1
    cut = [r['parameter'] for r in PCASobolReduction(variance_fraction=0.99).reduce(
        run, source, str(tmp_path / 'cut' / 'kept.json'))]
    assert 'm/C' not in cut and len(cut) == 1


@pytest.mark.unit
def test_top_n_keeps_both_parameters_of_a_product_and_pca_keeps_one(tmp_path):
    # E adds a small term to y4: above its noise, but ST_E far below A's and B's.
    params = ['m/A', 'm/B', 'm/C', 'm/E']

    def outputs(x):
        a, b, c, e = x.T
        return {'y1': (a * b, 0.05), 'y2': (2 * a * b + c, 0.1), 'y3': (c, 0.05),
                'y4': (c + 0.5 * e, 0.1)}

    run = _write_sobol_run(str(tmp_path / 'sa'), outputs_of=outputs, params=params)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params=params)
    # top-3 by max ST keeps both A and B (each ranks above E) and C, leaving E out
    top = [r['parameter'] for r in SobolReduction(n_params=3).reduce(
        run, source, str(tmp_path / 'top' / 'kept.json'))]
    assert set(top) == {'m/A', 'm/B', 'm/C'}
    # PCA sees A and B as one mode (A*B), keeps C, and keeps E, whose term in y4 is a mode of its
    # own above the noise floor (mode std 1.3 against 1): one of A and B, C and E.
    pca = [r['parameter'] for r in PCASobolReduction().reduce(
        run, source, str(tmp_path / 'pca' / 'kept.json'))]
    assert len(pca) == 3 and {'m/C', 'm/E'} <= set(pca) and len({'m/A', 'm/B'} & set(pca)) == 1


TIMES = np.linspace(0.0, 6.0, 30)


def _time_course(x):
    """A time course in which only a / c and b matter: (a / c) sin(b t), std 0.05."""
    a, b, c = x.T
    return {f'y(t={t:.2f})': ((a / c) * np.sin(b * t), 0.05) for t in TIMES}


@pytest.mark.unit
def test_a_time_course_keeps_one_parameter_of_a_ratio_with_the_redundancy_check(tmp_path):
    params = ['m/a', 'm/b', 'm/c']
    run = _write_sobol_run(str(tmp_path / 'sa'), outputs_of=_time_course, params=params)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params)

    kept = PCASobolReduction().reduce(run, source, str(tmp_path / 'pca' / 'kept.json'))
    names = [row['parameter'] for row in kept]
    # b, and one of a and c: a / c is one direction however many modes it drives
    assert 'm/b' in names and len(names) == 2
    report = json.loads((tmp_path / 'pca' / 'param_reduction.json').read_text())
    left = [n for n in ('m/a', 'm/c') if n not in names][0]
    assert report['unexplained_effects'][left] < 1e-6 * report['effects'][left]
    assert report['n_informative_modes'] > len(params)

    # one parameter per informative mode keeps all three: there are more modes than parameters
    every = PCASobolReduction(redundancy_check=False).reduce(
        run, source, str(tmp_path / 'per_mode' / 'kept.json'))
    assert {row['parameter'] for row in every} == set(params)


@pytest.mark.unit
def test_the_redundancy_check_needs_the_local_jacobian(tmp_path):
    run = _write_sobol_run(str(tmp_path / 'sa'), with_jacobian=False)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'))
    with pytest.raises(SensitivityFilesError, match='local_jacobian'):
        PCASobolReduction().reduce(run, source, str(tmp_path / 'out' / 'kept.json'))
    assert PCASobolReduction(redundancy_check=False).reduce(
        run, source, str(tmp_path / 'out' / 'kept.json'))



def _bare_sobol_sa(mins, maxs, model):
    """A sobol_SA over ``mins``/``maxs`` whose simulations are ``model(point)`` on one process,
    without building a model."""
    from libcuflynx.sensitivity_analysis.sobolSA import sobol_SA
    sa = sobol_SA.__new__(sobol_SA)
    sa.SA_info = {'param_mins': list(mins), 'param_maxs': list(maxs)}
    sa.rank, sa.num_procs, sa.use_mpi = 0, 1, False
    sa.jacobian = jacobian_options({})
    sa.generate_outputs_mpi = lambda points: np.array([model(p) for p in points])
    sa._sim_helper = SimpleNamespace()   # built, and with no python derivations
    return sa


LINEAR = (lambda p: [3 * p[0] + 5 * p[2], np.log(p[1])])
MINS, MAXS = [-1.0, 0.5, -3.0], [1.0, 2.0, 1.0]


def _linear_run(jacobian, n=16):
    sa = _bare_sobol_sa(MINS, MAXS, LINEAR)
    sa.jacobian = jacobian_options(jacobian)
    samples = saltelli.sample({'num_vars': 3, 'names': list('abc'),
                               'bounds': list(zip(MINS, MAXS))}, n, calc_second_order=True)
    outputs = np.array([LINEAR(p) for p in samples])
    return sa, sa.run_local_jacobian(samples, outputs)


@pytest.mark.unit
@pytest.mark.parametrize('jacobian', [
    {'jacobian_points': 4},
    {'jacobian_points': 4, 'jacobian_scheme': 'forward', 'jacobian_step': 1e-2},
    {'jacobian_points': 4, 'jacobian_check_steps': False},
    {'jacobian_location': 'centre'},
    {'jacobian_location': 'centre', 'jacobian_scheme': 'forward'}])
def test_the_local_jacobian_is_scaled_to_each_range_for_every_scheme(jacobian):
    """Each derivative times the parameter's range: in ln(parameter), or, for bounds that
    straddle 0, in the parameter itself; at the base points (rows starting each block of
    2M + 2) or the centre (row -1), by central or forward differences, at one or two steps."""
    sa, j = _linear_run(jacobian)
    centre = jacobian.get('jacobian_location') == 'centre'
    assert list(sa.local_jacobian_rows) == ([-1] if centre else [0, 8, 16, 24])
    assert j.shape == (2 if jacobian.get('jacobian_check_steps', True) else 1,
                       1 if centre else 4, 3, 2)
    for block in j.reshape(-1, 3, 2):   # linear in p0, p2 and in ln p1: the same everywhere
        assert block[0] == pytest.approx([3 * 2, 0], abs=1e-9)        # 3 * (1 - -1)
        assert block[1] == pytest.approx([0, np.log(4)], abs=1e-9)    # ln 2 - ln 0.5
        assert block[2] == pytest.approx([5 * 4, 0], abs=1e-9)        # 5 * (1 - -3)
    if centre:
        assert sa.local_jacobian_bases[0] == pytest.approx([0.0, 1.0, -1.0])


@pytest.mark.unit
def test_a_sobol_run_on_one_process_saves_the_local_jacobian():
    """The redundancy check, on by default, needs the local Jacobian, so every Sobol run makes
    it, with or without use_MPI."""
    sa = _bare_sobol_sa([0.5, 0.5], [2.0, 2.0], lambda p: [p[0] * p[1]])
    # a step of 1e-3: a central difference of exp in ln p is off by step**2 / 6
    sa.jacobian = jacobian_options({'jacobian_step': 1e-3})
    samples = np.array([[1.0, 1.0]] * 6 + [[2.0, 0.5]] * 6)
    sa.generate_samples = lambda: samples
    sa.sobol_index = lambda outputs: ('S1', 'ST', 'S2')
    assert sa.run() == ('S1', 'ST', 'S2')
    assert list(sa.local_jacobian_rows) == [0, 6]
    # d(p0 p1)/d ln p0 = p0 p1, times ln 4
    assert sa.local_jacobian[0, :, 0, 0] == pytest.approx([np.log(4), np.log(4)], rel=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize('bad', [{'jacobian_points': -1}, {'jacobian_points': 2.5},
                                 {'jacobian_points': True}, {'jacobian_location': 'middle'},
                                 {'jacobian_scheme': 'backward'}, {'jacobian_step': 0},
                                 {'jacobian_step': 1.5}, {'jacobian_check_steps': 'yes'}])
def test_the_jacobian_options_are_checked(bad):
    assert jacobian_options({}) == {'jacobian_points': 8, 'jacobian_location': 'base_points',
                                    'jacobian_scheme': 'central', 'jacobian_step': 1e-2,
                                    'jacobian_check_steps': True}
    with pytest.raises(ValueError, match=list(bad)[0]):
        jacobian_options(bad)


@pytest.mark.unit
def test_the_redundancy_statistic_and_converged_points(tmp_path):
    """rms counts every point, median needs most; redundancy_converged_only leaves out the
    points whose derivatives at the step and half of it disagree, and needs both steps."""
    params = ['m/a', 'm/b', 'm/c']

    def outputs(x):
        a, b, c = x.T
        return {'y1': (a * b, 0.05), 'y2': (a * b, 0.05), 'y3': (c, 0.05)}

    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params=params)
    run = _write_sobol_run(str(tmp_path / 'sa'), outputs_of=outputs, params=params,
                           jacobian={'jacobian_check_steps': True})
    for options in ({}, {'redundancy_statistic': 'rms'},
                    {'redundancy_converged_only': True}):
        kept = [r['parameter'] for r in PCASobolReduction(**options).reduce(
            run, source, str(tmp_path / 'out' / 'kept.json'))]
        assert 'm/c' in kept and len(kept) == 2, options
    report = json.loads((tmp_path / 'out' / 'param_reduction.json').read_text())
    assert report['unconverged_points'] == [] and report['jacobian_points_used'] == 8

    # rough in a above 1.75 (a ripple finer than the step): the derivatives there change
    # between the step and half of it, so those points are left out, and a and b are one
    # parameter again at the others
    def rough(x):
        a, b, c = x.T
        ripple = np.where(a > 1.75, 0.2 * np.sin(4000 * a), 0.0)
        return {'y1': (a * b, 0.05), 'y2': (a * b + ripple, 0.05), 'y3': (c, 0.05)}

    run = _write_sobol_run(str(tmp_path / 'rough'), outputs_of=rough, params=params,
                           jacobian={'jacobian_check_steps': True, 'jacobian_step': 1e-3})
    samples = pd.read_csv(os.path.join(run, 'all_outputs_n256_Sobol_samples.csv'))
    rows = [8 * k for k in range(8) if samples.iloc[8 * k]['m/a'] > 1.75]
    assert rows                                     # the design has such points
    every = PCASobolReduction(redundancy_statistic='rms', redundancy_converged_only=False).reduce(
        run, source, str(tmp_path / 'r1' / 'kept.json'))
    assert {'m/a', 'm/b'} <= {r['parameter'] for r in every}
    with pytest.warns(UserWarning, match='left out'):
        kept = PCASobolReduction().reduce(
            run, source, str(tmp_path / 'r2' / 'kept.json'))
    assert len({'m/a', 'm/b'} & {r['parameter'] for r in kept}) == 1
    report = json.loads((tmp_path / 'r2' / 'param_reduction.json').read_text())
    assert report['unconverged_points'] == rows

    one_step = _write_sobol_run(str(tmp_path / 'sa1'), outputs_of=outputs, params=params,
                                jacobian={'jacobian_check_steps': False})
    with pytest.raises(SensitivityFilesError,
                       match='jacobian_check_steps: true, or set redundancy_converged_only: false'):
        PCASobolReduction().reduce(one_step, source, str(tmp_path / 'out1' / 'kept.json'))
    kept = PCASobolReduction(redundancy_converged_only=False).reduce(
        one_step, source, str(tmp_path / 'out2' / 'kept.json'))
    assert 'm/c' in [r['parameter'] for r in kept] and len(kept) == 2


@pytest.mark.unit
def test_median_and_rms_differ_on_a_parameter_that_matters_at_few_points():
    """A parameter unexplained at one point of eight: rms keeps it, median does not."""
    by_point = np.zeros((8, 2, 1))
    by_point[:, 0, 0] = 10.0             # a: 10 noise stds everywhere
    by_point[0, 1, 0] = 5.0              # b: 5 at one point only, in its own direction
    by_point = np.concatenate([by_point, np.zeros((8, 2, 1))], axis=2)
    by_point[0, 1] = [0.0, 5.0]
    names = ['a', 'b']
    kept = {s: [r['parameter'] for r in PCASobolReduction(redundancy_statistic=s)
                .choose_independent(by_point, [0, 1], names, np.ones(2), [0, 1])[0]]
            for s in ('rms', 'median')}
    assert kept == {'rms': ['a', 'b'], 'median': ['a']}


@pytest.mark.unit
def test_a_parameter_flat_at_the_centre_of_its_range_is_kept(tmp_path):
    """p^2 on [-1, 1] has slope 0 at the centre of its box but moves the data far above the
    noise elsewhere; derivatives at several points see it. a and b enter only as a * b, so one
    of them is kept."""
    params = ['m/p', 'm/a', 'm/b']

    def outputs(x):
        p, a, b = x.T
        return {'y1': (p ** 2, 0.05), 'y2': (a * b, 0.05), 'y3': (a * b + p ** 2, 0.1)}

    run = _write_sobol_run(str(tmp_path / 'sa'), outputs_of=outputs, params=params,
                           bounds=[[-1.0, 1.0], [1.0, 2.0], [1.0, 2.0]])
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params=params)
    kept = [r['parameter'] for r in PCASobolReduction().reduce(
        run, source, str(tmp_path / 'pca' / 'kept.json'))]
    assert 'm/p' in kept and len(kept) == 2 and len({'m/a', 'm/b'} & set(kept)) == 1


@pytest.mark.unit
def test_a_redundancy_whose_coefficients_vary_over_the_box_keeps_one_parameter(tmp_path):
    """The data depend on a + b only. In ln(parameter), b's effect is a's times b / a, which
    changes from point to point: explained at each point, so one of a and b is kept, although
    the two effects stacked over the points are not parallel."""
    params = ['m/a', 'm/b', 'm/c']

    def outputs(x):
        a, b, c = x.T
        return {f'y(t={t:.2f})': ((a + b) * np.exp(-c * t), 0.05) for t in TIMES}

    run = _write_sobol_run(str(tmp_path / 'sa'), outputs_of=outputs, params=params)
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params=params)
    kept = [r['parameter'] for r in PCASobolReduction().reduce(
        run, source, str(tmp_path / 'pca' / 'kept.json'))]
    assert 'm/c' in kept and len(kept) == 2 and len({'m/a', 'm/b'} & set(kept)) == 1


# --------------------------------------------------------------------------------------------
# which of several redundant parameters is kept: the one the Sobol indices rank highest
# --------------------------------------------------------------------------------------------

def _steep_outputs(x):
    """A and B both move y1 and nothing else, so one of them is redundant. A's effect is
    steep near the top of its range and small elsewhere; B's is linear. At most points B has
    the larger local effect, and over the whole box A moves y1 twice as far (40 against 20
    noise stds). C alone moves y2."""
    a, b, c = (x - 1.0).T
    return {'y1': (40.0 * a ** 4 + 20.0 * b, 1.0), 'y2': (5.0 * c, 1.0)}


def _best_fit_cost(outputs_of, free, truth, nominal, bounds):
    """The gaussian_MLE cost of the best fit of the parameters ``free`` (indices) to noiseless
    data made at ``truth``, the others held at ``nominal``, from a grid of starts."""
    from scipy.optimize import least_squares

    def values(x):
        return np.array([column[0] / std for column, std in outputs_of(x[None, :]).values()])

    data = values(np.asarray(truth, dtype=float))

    def residuals(theta):
        x = np.array(nominal, dtype=float)
        x[free] = theta
        return values(x) - data

    low, high = np.array(bounds, dtype=float)[free].T
    costs = [least_squares(residuals, low + f * (high - low), bounds=(low, high)).cost
             for f in (0.1, 0.5, 0.9)]
    return min(costs) / len(data)


@pytest.mark.unit
def test_of_two_redundant_parameters_the_one_with_the_higher_sobol_index_is_kept(tmp_path):
    """The local effects say which parameters are redundant; the Sobol indices, over the whole
    box, say which of them matters most. A parameter kept for its larger local effect at the
    median point can be the one that cannot reach the data."""
    params = ['m/A', 'm/B', 'm/C']
    run = _write_sobol_run(str(tmp_path / 'sa'), _steep_outputs, params=params,
                           jacobian={'jacobian_points': 8, 'jacobian_scheme': 'central'})
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params)
    kept = PCASobolReduction().reduce(run, source, str(tmp_path / 'pca' / 'kept.json'))
    report = json.loads((tmp_path / 'pca' / 'param_reduction.json').read_text())

    # the case is the one meant: B has the larger local effect, A the higher Sobol index
    indices = pd.read_csv(tmp_path / 'sa' / 'all_outputs_n256_Sobol_indices.csv',
                          index_col='Parameter')
    assert report['effects']['m/B'] > report['effects']['m/A']
    assert indices.loc['m/A', 'ST_y1'] > 2 * indices.loc['m/B', 'ST_y1']

    assert {row['parameter'] for row in kept} == {'m/A', 'm/C'}
    assert report['unexplained_effects']['m/B'] < 1.0

    # In a calibration: data made where y1 is high is fitted by A and C, B at its nominal
    # value, and is out of reach of B and C with A at its nominal value.
    bounds, nominal, truth = [[1.0, 2.0]] * 3, [1.5, 1.5, 1.5], [1.95, 1.5, 1.3]
    with_kept = _best_fit_cost(_steep_outputs, [0, 2], truth, nominal, bounds)
    with_other = _best_fit_cost(_steep_outputs, [1, 2], truth, nominal, bounds)
    assert with_kept < 1e-12
    assert with_other > 1.0


@pytest.mark.unit
def test_a_redundant_parameter_is_not_kept_for_its_index_alone(tmp_path):
    """The Sobol index orders the parameters that still add to the fit; it does not bring back
    one whose effect the kept parameters explain."""
    run = _write_sobol_run(str(tmp_path / 'sa'))
    source = _params_for_id(str(tmp_path / 'params_for_id.json'))
    kept = PCASobolReduction(n_params=4).reduce(run, source, str(tmp_path / 'pca' / 'kept.json'))
    names = [row['parameter'] for row in kept]
    assert len(names) == 2 and 'm/C' in names and len({'m/A', 'm/B'} & set(names)) == 1
    scores = [row['score'] for row in kept]
    assert scores == sorted(scores, reverse=True)


_THREE_COMPARTMENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_inputs',
                                  'pca_reduction_3compartment')


@pytest.mark.unit
@pytest.mark.parametrize('n_params, expected', [
    (None, ['aortic_root/C', 'global/q_lv_init']),
    (3, ['aortic_root/C', 'global/q_lv_init']),
    (1, ['aortic_root/C']),
])
def test_the_3compartment_sobol_run_keeps_the_parameters_its_indices_rank_highest(
        tmp_path, n_params, expected):
    """A saved Sobol run of the 3compartment model (64 samples; q_lv_init, aortic_root/C,
    E_lv_A, E_lv_B against five features). Two modes are above the noise. q_lv_init and
    E_lv_B both drive the first (ST 0.61 and 0.34) and are redundant in the two; their local
    effects are within 3% (23.7 and 24.3), and the reduction kept E_lv_B for that."""
    params = ['global/q_lv_init', 'aortic_root/C', 'global/E_lv_A', 'global/E_lv_B']
    source = _params_for_id(str(tmp_path / 'params_for_id.json'), params)
    # the saved run has derivatives at one step, so every point is used
    kept = PCASobolReduction(n_params=n_params, redundancy_converged_only=False).reduce(
        _THREE_COMPARTMENT, source, str(tmp_path / 'pca' / 'kept.json'))
    assert [row['parameter'] for row in kept] == expected
    report = json.loads((tmp_path / 'pca' / 'param_reduction.json').read_text())
    assert report['n_informative_modes'] == 2
    mode_indices = pd.read_csv(tmp_path / 'pca' / 'pca_mode_sobol_indices.csv',
                               index_col='Parameter')
    # each informative mode's highest-index parameter is kept
    if n_params != 1:
        for mode in (1, 2):
            assert mode_indices[f'ST_mode_{mode}'].idxmax() in expected
        assert report['unexplained_effects']['global/E_lv_B'] < 1e-9
