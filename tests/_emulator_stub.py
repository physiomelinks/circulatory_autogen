"""A stub emulator bundle for tests: an emulator with no autoemulate and no training.

``write_bundle(config)`` writes, into ``config['emulator_settings']['emulator_dir']``, a bundle
whose fingerprint matches the config's obs_data, protocol and params_for_id, so a calibration
with ``use_emulator: true`` accepts it. Its model is a ``LinearStub``. ``config`` is a parsed
user_inputs dict (``YamlFileParser().parse_user_inputs_file``).
"""
import os

import numpy as np

from libcuflynx.emulators.emulator_bundle import EmulatorBundle, fingerprint
from libcuflynx.param_id.paramID import emulated_feature_labels
from libcuflynx.parsers.PrimitiveParsers import ObsAndParamDataParser, param_entry_labels


class LinearStub:
    """features = x @ w, where x is the unit-box theta the bundle hands over."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.weights


def parse_infos(config):
    """obs_info / protocol_info / param_id_info, via the same parser CVS0DParamID uses."""
    # process_obs_info writes the ground-truth npys, so it needs somewhere to write them.
    scratch = os.path.join(config['emulator_settings']['emulator_dir'], '_parsed')
    os.makedirs(scratch, exist_ok=True)
    parser = ObsAndParamDataParser()
    parsed = parser.parse_obs_data_json(
        param_id_obs_path=config['param_id_obs_path'],
        model_type=config['model_type'], method=config['solver_info'].get('method'))
    obs_info = parser.process_obs_info(gt_df=parsed['gt_df'], output_dir=scratch,
                                       dt=config['dt'])
    protocol_info = parser.process_protocol_and_weights(
        gt_df=parsed['gt_df'], protocol_info=parsed['protocol_info'], dt=config['dt'])
    param_id_info = parser.get_param_id_info(config['params_for_id_path'])
    return obs_info, protocol_info, param_id_info


def write_bundle(config, weights=None, feature_r2=None, fingerprint_override=None,
                  param_maxs=None):
    """Write a stub bundle that matches this config, the way training would."""
    obs_info, protocol_info, param_id_info = parse_infos(config)
    if param_maxs is not None:
        param_id_info['param_maxs'] = np.asarray(param_maxs, dtype=float)
    labels = emulated_feature_labels(obs_info)
    num_params = len(param_id_info['param_names'])

    if weights is None:
        # Something varying in every parameter, so a finite-difference gradient is non-trivial.
        weights = np.arange(1, num_params * len(labels) + 1, dtype=float).reshape(
            num_params, len(labels))
    digest = fingerprint(param_id_info, obs_info, protocol_info)
    if fingerprint_override is not None:
        digest = {'inputs_sha256': fingerprint_override}

    meta = {
        'param_entry_labels': param_entry_labels(param_id_info),
        'param_mins': [float(v) for v in param_id_info['param_mins']],
        'param_maxs': [float(v) for v in param_id_info['param_maxs']],
        'param_names': [[str(n) for n in entry] for entry in param_id_info['param_names']],
        'param_defaults': {str(name): 1.0
                           for entry in param_id_info['param_names'] for name in entry},
        'feature_labels': labels,
        'feature_r2': list(feature_r2) if feature_r2 else [0.99] * len(labels),
        'feature_rmse': [0.01] * len(labels),
        'x_scale': {'shift': [float(v) for v in param_id_info['param_mins']],
                    'span': [float(hi - lo) for lo, hi in zip(param_id_info['param_mins'],
                                                              param_id_info['param_maxs'])]},
        'y_scale': {'shift': [0.0] * len(labels), 'span': [1.0] * len(labels)},
        'fingerprint': digest,
    }
    bundle = EmulatorBundle(LinearStub(weights), meta)
    bundle.save(config['emulator_settings']['emulator_dir'])
    return bundle, obs_info, param_id_info
