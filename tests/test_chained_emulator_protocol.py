"""A chained emulator on Simple_ODE_Benchmark (dx/dt = -x + p, dy/dt = -3y + q) through a
protocol of three experiments and three sub-experiment types, compared with the model run on
the same protocol.

Each type emulator is replaced by the exact solution of its sub-experiment (an oracle), so
any difference from the model comes from the chaining: which type answers which
sub-experiment, the inputs it is given, the states carried from one sub-experiment to the
next, the pre_time start states, and the time-valued features put back on the protocol
clock."""

import copy
import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS_PARAMS = os.path.join(ROOT, 'tests', 'test_inputs',
                            'Simple_ODE_Benchmark_steps_params_for_id.json')
DT = 0.01
# q in the types that hold it fixed, and their fixed durations
FIXED = {'baseline': {'benchmark/q': 1.0, 'sim_times': 1.0},
         'washout': {'benchmark/q': 0.0}}


def _items(subs):
    """mean x, max y and y's first peak time for each (experiment, sub, type)."""
    items = []
    for e, s, sub_type in subs:
        for op, operands, unit in (('mean', ['benchmark/x'], 'dimensionless'),
                                   ('max', ['benchmark/y'], 'dimensionless'),
                                   ('first_peak_time', ['time', 'benchmark/y'], 'second')):
            items.append({'data_item_name': f'{op} {operands[-1]} {sub_type} e{e} s{s}',
                          'data_type': 'constant', 'operation': op, 'operands': operands,
                          'unit': unit, 'value': 1.0, 'std': 0.1, 'weight': 1.0,
                          'plot_type': 'horizontal', 'experiment_idx': e,
                          'subexperiment_idx': s})
    return items


RANGES = {
    'baseline': {'pre_times': {'min': 1.0, 'max': 3.0}},
    'step': {'sim_times': {'min': 0.5, 'max': 3.5},
             'params_to_change': {'benchmark/q': {'min': 0.0, 'max': 6.0}}},
    'washout': {'sim_times': {'min': 0.5, 'max': 2.5}},
}


def _doc(pre_times, sim_times, types, q):
    subs = [(e, s, t) for e, row in enumerate(types) for s, t in enumerate(row)]
    return {'protocol_info': {'pre_times': pre_times, 'sim_times': sim_times,
                              'subexperiment_types': types,
                              'params_to_change': {'benchmark/q': q},
                              'emulator_ranges': copy.deepcopy(RANGES)},
            'data_items': _items(subs)}


# training: one experiment visiting every type, each type after each other
TRAIN = _doc([2.0], [[1.0, 2.0, 1.5, 3.0, 1.0, 1.0]],
             [['baseline', 'step', 'washout', 'step', 'baseline', 'washout']],
             [[1.0, 3.0, 0.0, 5.0, 1.0, 0.0]])
# calibration: three experiments of other lengths, pre_times, step levels and orders
CALIBRATION = _doc(
    [1.5, 2.5, 2.0],
    [[1.0, 2.5, 1.5, 1.0, 1.0], [1.0, 2.0, 3.0], [1.0, 0.8, 1.7, 0.7]],
    [['baseline', 'step', 'washout', 'step', 'baseline'],
     ['baseline', 'washout', 'step'],
     ['baseline', 'step', 'step', 'washout']],
    [[1.0, 4.0, 0.0, 2.0, 1.0], [1.0, 0.0, 5.5], [1.0, 0.5, 3.0, 0.0]])


def _write(doc, directory, name):
    path = os.path.join(directory, name)
    with open(path, 'w') as f:
        json.dump(doc, f)
    return path


def _config(base_user_inputs, resources_dir, output_dir, models_dir, obs_path):
    from libcuflynx.parsers.PrimitiveParsers import YamlFileParser
    config = base_user_inputs.copy()
    config.update({
        'file_prefix': 'Simple_ODE_Benchmark',
        'input_param_file': 'Simple_ODE_Benchmark_parameters.json',
        'model_type': 'cellml', 'solver': 'CVODE_myokit',
        'pre_time': 2.0, 'sim_time': 1.0, 'dt': DT,
        'solver_info': {'MaximumStep': DT},
        'DEBUG': True, 'do_uq': False, 'do_ia': False, 'plot_predictions': False,
        'param_id_obs_path': obs_path, 'params_for_id_file': STEPS_PARAMS,
        'param_id_output_dir': output_dir, 'resources_dir': resources_dir,
        'generated_models_dir': models_dir,
    })
    return YamlFileParser().parse_user_inputs_file(
        config, obs_path_needed=True, do_generation_with_fit_parameters=False)


def _exact(sub_type, inputs):
    """(mean x, max y, first peak time of y from the start, end x, end y) of one
    sub-experiment, from the closed-form solution sampled every DT."""
    p = inputs['benchmark/p']
    x0, y0 = inputs['start benchmark_module/x'], inputs['start benchmark_module/y']
    q = inputs.get('benchmark/q', FIXED.get(sub_type, {}).get('benchmark/q'))
    d = inputs.get('sim_times', FIXED.get(sub_type, {}).get('sim_times'))
    t = np.linspace(0.0, d, int(round(d / DT)) + 1)
    x = p + (x0 - p) * np.exp(-t)
    y = q / 3 + (y0 - q / 3) * np.exp(-3 * t)
    # x and y are monotone, so first_peak_time finds no peak and gives the end time
    return np.array([x.mean(), y.max(), d, x[-1], y[-1]])


def _oracle(bundle, x_scaled):
    """EmulatorBundle._predict_scaled answered by _exact, from the bundle's own labels."""
    x_scale, y_scale = bundle.meta['x_scale'], bundle.meta['y_scale']
    xs = np.asarray(x_scaled) * np.asarray(x_scale['span']) + np.asarray(x_scale['shift'])
    labels = list(bundle.param_entry_labels)
    # the types' inputs tell them apart: step has q and sim_times, washout sim_times only
    sub_type = ('step' if 'benchmark/q' in labels else
                'washout' if 'sim_times' in labels else 'baseline')
    ys = np.array([_exact(sub_type, dict(zip(labels, row))) for row in xs])
    return (ys - np.asarray(y_scale['shift'])) / np.asarray(y_scale['span'])


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.one_rank_task
@pytest.mark.parametrize('offline_pre_time', [
    None,
    pytest.param(10.0, marks=pytest.mark.xfail(
        strict=True, reason='training applies offline_pre_time, calibration with the chained '
                            'emulator does not (ParamID._chained_model_helper)')),
])
def test_a_chained_protocol_of_three_types_matches_the_model(
        base_user_inputs, resources_dir, temp_output_dir, temp_generated_models_dir,
        monkeypatch, offline_pre_time):
    from libcuflynx.emulators.emulator_bundle import EmulatorBundle
    from libcuflynx.emulators.emulator_trainer import EmulatorTrainer
    from libcuflynx.param_id.fd_backend import observable_features
    from libcuflynx.param_id.paramID import CVS0DParamID
    from libcuflynx.scripts.script_generate_with_new_architecture import \
        generate_with_new_architecture
    from test_chained_emulator import _least_squares_fit

    train, calibration = copy.deepcopy(TRAIN), copy.deepcopy(CALIBRATION)
    if offline_pre_time is not None:
        train['protocol_info']['offline_pre_time'] = offline_pre_time
        calibration['protocol_info']['offline_pre_time'] = offline_pre_time
    train_path = _write(train, temp_output_dir, 'train_obs_data.json')
    cal_path = _write(calibration, temp_output_dir, 'calibration_obs_data.json')
    config = _config(base_user_inputs, resources_dir, temp_output_dir,
                     temp_generated_models_dir, train_path)
    emulator_dir = os.path.join(temp_output_dir, 'chained')
    settings = {'emulator_dir': emulator_dir, 'num_train_samples': 8, 'random_seed': 1,
                'test_fraction': 0.25, 'min_r2': -1e9, 'out_of_bounds': 'warn'}
    config.update({'do_emulation': True, 'emulator_settings': settings})
    assert generate_with_new_architecture(False, config)
    trainer = EmulatorTrainer.init_from_dict(config)
    monkeypatch.setattr(trainer, 'fit', _least_squares_fit)
    monkeypatch.setattr('libcuflynx.emulators.emulator_trainer.require_autoemulate', lambda: None)
    chained = trainer.train()
    assert sorted(chained.types) == ['baseline', 'step', 'washout']
    monkeypatch.setattr(EmulatorBundle, '_predict_scaled', _oracle)

    def features(use_emulator):
        cal = _config(base_user_inputs, resources_dir, temp_output_dir,
                      temp_generated_models_dir, cal_path)
        cal.update({'use_emulator': use_emulator, 'emulator_settings': settings})
        pid = CVS0DParamID.init_from_dict(cal).param_id
        assert getattr(pid.sim_helper, 'is_chained', False) == use_emulator
        theta = np.array([2.5])
        return pid, observable_features(pid, theta), observable_features(pid, theta)

    pid, chain, again = features(True)
    _, model, _ = features(False)
    names = [pid.obs_info['data_item_names'][i] for i in pid.obs_info['const_idx_to_obs_idx']]
    assert len(names) == 12 * 3              # 12 sub-experiments, 3 features each
    # a second evaluation starts from the same pre_time states as the first
    np.testing.assert_array_equal(chain, again)
    # the oracle samples on the output grid, the model is CVODE with MaximumStep DT
    for name, got, want in zip(names, chain, model):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg=name)

    # the check sees a chain that does not carry the states: every sub-experiment started
    # from its experiment's pre_time states instead
    from libcuflynx.emulators.chained_emulator import ChainedEmulator

    def uncarried(self, theta, start_state, segments, out_of_bounds='error'):
        return [self.step(t, theta, inputs, start_state, out_of_bounds)[0]
                for t, inputs in segments]
    monkeypatch.setattr(ChainedEmulator, 'run_experiment', uncarried)
    _, broken, _ = features(True)
    wrong = [n for n, got, want in zip(names, broken, model)
             if not np.isclose(got, want, rtol=1e-5, atol=1e-6)]
    assert len(wrong) > 10
