"""The emulator artefact and its refusal rules (issue #333).

An emulator that is merely inaccurate is not the danger -- it is an emulator that is
inaccurate, out of its training range, or fitted against a different model, and answers anyway.
Every test here is about one of those refusals firing, and firing with a message that names
what is wrong. They use a stub predictor, so the whole seam is covered without autoemulate (and
therefore without torch) being installed.
"""
import json
import os

import numpy as np
import pytest

from _emulator_stub import LinearStub

from libcuflynx.emulators.emulator_bundle import (EmulatorBoundsError, EmulatorBundle,
                                       EmulatorQualityError, USE_TIME_SETTINGS, fingerprint)
from libcuflynx.param_id.paramID import ParamID
from libcuflynx.parsers.PrimitiveParsers import ANALYSIS_OPTIONS, YamlFileParser, gradient_sources

pytestmark = pytest.mark.unit


def make_bundle(tmp_path=None, feature_r2=(0.99, 0.98), mins=(0.0, 0.0), maxs=(1.0, 1.0),
                fingerprint_value='abc123', x_span=(1.0, 1.0), y_span=(1.0, 1.0)):
    meta = {
        'param_entry_labels': ['alpha', 'beta'],
        'param_mins': list(mins),
        'param_maxs': list(maxs),
        'param_names': [['comp/alpha'], ['comp/beta']],
        'param_defaults': {'comp/alpha': 0.5, 'comp/beta': 0.5},
        'feature_labels': ['max (max comp/x)', 'mean (mean comp/y)'],
        'feature_r2': list(feature_r2),
        'feature_rmse': [0.01, 0.02],
        'x_scale': {'shift': [0.0, 0.0], 'span': list(x_span)},
        'y_scale': {'shift': [0.0, 0.0], 'span': list(y_span)},
        'fingerprint': {'inputs_sha256': fingerprint_value},
    }
    model = LinearStub([[2.0, 0.0], [0.0, 3.0]])
    return EmulatorBundle(model, meta)


def test_predict_inverts_the_stored_scaling():
    """The transforms live in the bundle, not in the fitting code.

    CA parameters span orders of magnitude and autoemulate works in float32, so the scaling is
    not optional -- and an emulator reloaded without it would predict in the wrong units while
    looking entirely healthy.
    """
    bundle = make_bundle(mins=(0.0, 0.0), maxs=(10.0, 10.0),
                         x_span=(2.0, 4.0), y_span=(10.0, 100.0))
    # scale_x halves/quarters the input, the stub doubles/triples, unscale_y multiplies back
    features = bundle.predict(np.array([2.0, 4.0]))
    assert features == pytest.approx([2.0 / 2.0 * 2.0 * 10.0, 4.0 / 4.0 * 3.0 * 100.0])


class DistributionStub:
    """A probabilistic emulator: predict returns a distribution, not an array.

    ``.mean`` is a property here, exactly as it is on a torch distribution -- as opposed to a
    tensor or ndarray, where ``.mean`` is a method.
    """

    class _Gaussian:
        def __init__(self, values):
            self.mean = values

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

    def predict(self, x):
        return self._Gaussian(np.asarray(x, dtype=float) @ self.weights)


def test_a_probabilistic_emulator_is_read_through_its_mean():
    """Every Gaussian process -- autoemulate's default -- returns a distribution.

    Taking ``.mean`` off it by truthiness would grab the *method* on a plain tensor and turn
    every prediction into a bound method, so the distinction has to be by callability.
    """
    bundle = make_bundle()
    bundle.model = DistributionStub([[2.0, 0.0], [0.0, 3.0]])
    assert bundle.predict(np.array([0.5, 0.5])) == pytest.approx([1.0, 1.5])
    # ... and the deterministic (array-returning) emulator still works
    bundle.model = LinearStub([[2.0, 0.0], [0.0, 3.0]])
    assert bundle.predict(np.array([0.5, 0.5])) == pytest.approx([1.0, 1.5])


def test_a_low_r2_emulator_is_refused_by_name():
    bundle = make_bundle(feature_r2=(0.99, 0.42))
    bundle.check_quality(0.4)   # the threshold is the user's, so a lenient one still passes
    with pytest.raises(EmulatorQualityError) as excinfo:
        bundle.check_quality(0.9)
    message = str(excinfo.value)
    # Naming the feature is the point: "the emulator is bad" is not actionable.
    assert 'mean (mean comp/y)' in message
    assert '0.42' in message


def test_nan_r2_counts_as_unusable():
    """A feature that could not be scored is not a feature that scored well."""
    bundle = make_bundle(feature_r2=(0.99, float('nan')))
    with pytest.raises(EmulatorQualityError):
        bundle.check_quality(0.9)


def test_out_of_box_evaluation_is_refused_by_default():
    bundle = make_bundle(mins=(0.0, 0.0), maxs=(1.0, 1.0))
    with pytest.raises(EmulatorBoundsError) as excinfo:
        bundle.predict(np.array([1.5, 0.5]))
    message = str(excinfo.value)
    assert 'alpha' in message and '1.5' in message
    assert 'beta' not in message, 'only the offending parameter should be named'


def test_out_of_box_policies_warn_and_clip():
    bundle = make_bundle()
    warned = bundle.predict(np.array([1.5, 0.5]), out_of_bounds='warn')
    assert warned[0] == pytest.approx(3.0), 'warn must still extrapolate, not clip'
    clipped = bundle.predict(np.array([1.5, 0.5]), out_of_bounds='clip')
    assert clipped[0] == pytest.approx(2.0), 'clip must evaluate at the boundary'


def test_a_stale_emulator_is_refused():
    """Changed bounds, observables, protocol or model => a different theta -> features map.

    Nothing about the emulator itself changes when those do, which is exactly why this has to
    be checked rather than noticed.
    """
    bundle = make_bundle(fingerprint_value='abc123')
    bundle.check_matches({'inputs_sha256': 'abc123'})
    with pytest.raises(EmulatorQualityError, match='stale'):
        bundle.check_matches({'inputs_sha256': 'deadbeef'})


def test_changed_parameters_or_observables_are_refused():
    bundle = make_bundle()
    with pytest.raises(EmulatorQualityError, match='trained for parameters'):
        bundle.check_matches({}, param_entry_labels=['alpha', 'gamma'])
    with pytest.raises(EmulatorQualityError, match='trained for observables'):
        bundle.check_matches({}, feature_labels=['something else'])


def test_fingerprint_changes_with_bounds_observables_and_protocol():
    param_id_info = {'param_names': [['comp/alpha']], 'param_mins': np.array([0.0]),
                     'param_maxs': np.array([1.0])}
    obs_info = {'operands': [['comp/x']], 'operations': ['max'], 'operation_kwargs': [None],
                'data_types': ['constant'], 'experiment_idxs': [0], 'subexperiment_idxs': [0]}
    protocol_info = {'pre_times': [0.0], 'sim_times': [[5]], 'params_to_change': {}}

    base = fingerprint(param_id_info, obs_info, protocol_info)
    widened = dict(param_id_info, param_maxs=np.array([2.0]))
    assert fingerprint(widened, obs_info, protocol_info) != base
    reoperated = dict(obs_info, operations=['min'])
    assert fingerprint(param_id_info, reoperated, protocol_info) != base
    relengthened = dict(protocol_info, sim_times=[[10]])
    assert fingerprint(param_id_info, obs_info, relengthened) != base
    # ... and is stable for an unchanged setup, or every run would look stale
    assert fingerprint(param_id_info, obs_info, protocol_info) == base
    # another subject's values and weights on the same features use the same emulator
    # (a workflow step on "emulator_from" with its own obs_data)
    other_subject = dict(obs_info, ground_truth_const=[7.0], std_const_vec=[0.5],
                         weight_const_vec=[0.0])
    assert fingerprint(param_id_info, other_subject, protocol_info) == base


_FINGERPRINT_INPUTS = (
    {'param_names': [['comp/alpha']], 'param_mins': np.array([0.0]),
     'param_maxs': np.array([1.0])},
    {'operands': [['comp/x']], 'operations': ['max'], 'operation_kwargs': [None],
     'data_types': ['constant'], 'experiment_idxs': [0], 'subexperiment_idxs': [0]},
    {'pre_times': [0.0], 'sim_times': [[5]], 'params_to_change': {}},
)


def test_fingerprint_changes_with_derived_series_and_not_without_them():
    """An edited derived series changes what an item reading it means; a protocol without
    derived series keeps the digest bundles were trained with."""
    param_id_info, obs_info, protocol_info = _FINGERPRINT_INPUTS
    base = fingerprint(param_id_info, obs_info, protocol_info)
    assert fingerprint(param_id_info, obs_info, dict(protocol_info, derived_series=[])) == base
    peak = [{'name': 'peak', 'operation': 'max', 'operands': ['comp/x']}]
    with_peak = fingerprint(param_id_info, obs_info, dict(protocol_info, derived_series=peak))
    assert with_peak != base
    trough = [dict(peak[0], operation='min')]
    assert fingerprint(param_id_info, obs_info,
                       dict(protocol_info, derived_series=trough)) != with_peak


def _generated_python_model(tmp_path, prefix):
    from libcuflynx.generators.PythonGenerator import PythonGenerator
    cellml = os.path.join(os.path.dirname(__file__), 'test_inputs', 'scaling_native.cellml')
    return PythonGenerator(cellml, output_dir=str(tmp_path / prefix), module_name=prefix,
                           casadi_compat=True).generate()


def test_a_python_model_under_another_file_name_is_the_same_model(tmp_path):
    """One CellML generated under two prefixes is one model to an emulator.

    The generated ``<prefix>.py`` names ``<prefix>_utilities.py``, so its bytes differ by
    prefix; a workflow step and a later run name the same model differently.
    """
    trained = fingerprint(*_FINGERPRINT_INPUTS, _generated_python_model(tmp_path, 'surrogate-1'))
    other_path = _generated_python_model(tmp_path, 'another_prefix')
    live = fingerprint(*_FINGERPRINT_INPUTS, other_path)
    assert live['model_sha256'] != trained['model_sha256']
    assert live['model_content_sha256'] == trained['model_content_sha256']
    bundle = make_bundle()
    bundle.meta['fingerprint'] = trained
    bundle.check_matches(live)

    # the utilities file holds much of the generated code: a change there is a change of model
    with open(other_path[:-len('.py')] + '_utilities.py', 'a', encoding='utf-8') as file:
        file.write('\nSTATE_COUNT = STATE_COUNT\n')
    with pytest.raises(EmulatorQualityError, match='model_content_sha256 has changed'):
        bundle.check_matches(fingerprint(*_FINGERPRINT_INPUTS, other_path))

    # ... and so is a change in the model file itself
    live_path = _generated_python_model(tmp_path, 'edited')
    with open(live_path, 'a', encoding='utf-8') as file:
        file.write('\n# edited\n')
    with pytest.raises(EmulatorQualityError, match='model_content_sha256 has changed'):
        bundle.check_matches(fingerprint(*_FINGERPRINT_INPUTS, live_path))


def test_a_bundle_without_a_content_digest_is_checked_on_the_model_file(tmp_path):
    """A bundle stored with ``model_sha256`` alone keeps the check it was trained with."""
    model = tmp_path / 'model.cellml'
    model.write_text('<model/>')
    trained = fingerprint(*_FINGERPRINT_INPUTS, str(model))
    assert trained['model_content_sha256'] == trained['model_sha256']
    bundle = make_bundle()
    bundle.meta['fingerprint'] = {key: value for key, value in trained.items()
                                  if key != 'model_content_sha256'}
    bundle.check_matches(fingerprint(*_FINGERPRINT_INPUTS, str(model)))
    model.write_text('<model name="other"/>')
    with pytest.raises(EmulatorQualityError, match='model_sha256 has changed'):
        bundle.check_matches(fingerprint(*_FINGERPRINT_INPUTS, str(model)))


def test_error_stats_carry_more_than_r2(tmp_path):
    """R2 alone cannot rank features by how badly the emulator does on them.

    A feature can score well and still read systematically high (bias), and RMSE
    in one feature's units says nothing against another's (nrmse does). The table
    an Analysis view draws needs all of them.
    """
    bundle = make_bundle()
    bundle.meta.update({
        'feature_mae': [0.02, 0.30],
        'feature_bias': [0.00, -0.25],
        'feature_max_abs_error': [0.05, 0.90],
        'feature_nrmse': [0.01, 0.18],
    })
    rows = bundle.error_stats()
    assert [r['label'] for r in rows] == bundle.feature_labels
    assert rows[1]['bias'] == pytest.approx(-0.25)
    assert rows[1]['nrmse'] == pytest.approx(0.18)
    # Ranking by nrmse is what makes "which feature is worst" answerable across
    # features measured in different units.
    worst = max(rows, key=lambda r: r['nrmse'])
    assert worst['label'] == bundle.feature_labels[1]


def test_error_stats_report_a_missing_statistic_as_none(tmp_path):
    """None, not nan: an older bundle has no value for a statistic added later,
    which is a different thing from one that could not be computed."""
    bundle = make_bundle()
    rows = bundle.error_stats()
    assert rows[0]['r2'] == pytest.approx(0.99)
    assert rows[0]['bias'] is None


def test_a_statistic_that_could_not_be_computed_is_saved_as_null(tmp_path):
    """A feature with no spread has nrmse nan; the metadata file is strict JSON, so it holds
    null, which error_stats reads as None (issue #774)."""
    bundle = make_bundle()
    bundle.meta['feature_nrmse'] = [float('nan'), 0.1]
    bundle.meta['feature_r2'] = [np.float64('nan'), 0.99]
    bundle.save(str(tmp_path))
    text = (tmp_path / 'emulator_metadata.json').read_text()
    assert 'NaN' not in text
    json.loads(text, parse_constant=lambda name: pytest.fail(f'{name} in the metadata'))
    rows = EmulatorBundle.load(str(tmp_path)).error_stats()
    assert rows[0]['nrmse'] is None and rows[0]['r2'] is None
    assert rows[1]['nrmse'] == pytest.approx(0.1)


def test_held_out_points_round_trip_and_carry_a_signed_residual(tmp_path):
    """The points are the part statistics cannot replace.

    A parity plot and a residual-against-parameter plot answer *where* the
    emulator goes wrong, which is what decides whether the region a study cares
    about is one of the good ones. A consumer cannot recompute them without the
    emulator, the simulator and the split -- i.e. without being CA.
    """
    validation = {
        'theta': np.array([[0.1, 0.2], [0.5, 0.6]]),
        'y_true': np.array([[1.0, 2.0], [3.0, 4.0]]),
        'y_pred': np.array([[1.1, 2.0], [2.7, 4.4]]),
    }
    bundle = make_bundle()
    bundle.validation = validation
    bundle.save(str(tmp_path))
    assert os.path.isfile(tmp_path / 'emulator_validation.npz')

    reloaded = EmulatorBundle.load(str(tmp_path))
    points = reloaded.error_points()
    assert points['theta'] == pytest.approx(validation['theta'])
    assert points['y_true'] == pytest.approx(validation['y_true'])
    # Sign convention fixed here so every consumer agrees: prediction minus truth,
    # so a positive residual means the emulator reads high.
    assert points['residual'][0][0] == pytest.approx(0.1)
    assert points['residual'][1][0] == pytest.approx(-0.3)
    # Labelled, so a plot can name its axes without re-deriving them.
    assert points['feature_labels'] == reloaded.feature_labels
    assert points['param_entry_labels'] == reloaded.param_entry_labels


def test_a_bundle_without_held_out_points_says_so(tmp_path):
    """An emulator trained before this existed is still a usable emulator."""
    bundle = make_bundle()
    bundle.save(str(tmp_path))
    assert not os.path.isfile(tmp_path / 'emulator_validation.npz')
    assert EmulatorBundle.load(str(tmp_path)).error_points() is None


def test_bundle_round_trips_through_disk(tmp_path):
    bundle = make_bundle()
    bundle.x_train = np.array([[0.1, 0.2], [0.3, 0.4]])
    bundle.y_train = np.array([[0.2, 0.6], [0.6, 1.2]])
    bundle.save(str(tmp_path))

    assert os.path.isfile(tmp_path / 'emulator_metadata.json')
    reloaded = EmulatorBundle.load(str(tmp_path))
    assert reloaded.feature_labels == bundle.feature_labels
    assert reloaded.predict(np.array([0.5, 0.5])) == pytest.approx(bundle.predict([0.5, 0.5]))
    # The design is kept so the emulator can be refitted or extended without re-simulating --
    # the expensive half of training is the runs, not the fit.
    assert reloaded.x_train == pytest.approx(bundle.x_train)


def test_loading_from_an_empty_directory_says_how_to_train_one(tmp_path):
    with pytest.raises(FileNotFoundError, match='run_emulator_training'):
        EmulatorBundle.load(str(tmp_path))


def test_metadata_missing_a_required_key_is_rejected():
    with pytest.raises(ValueError, match='missing'):
        EmulatorBundle(LinearStub([[1.0]]), {'param_entry_labels': ['a']})


def test_user_inputs_defaults_match_the_schema(base_user_inputs, resources_dir):
    """The parser's fill-ins and the advertised defaults are the same numbers.

    A settings form shows the schema's default; the run uses the parser's. If they disagree,
    the form tells the user something the run does not do.
    """
    parsed = _parse(base_user_inputs, resources_dir)
    assert parsed['do_emulation'] is False
    assert parsed['use_emulator'] is False
    # A run that trains is given every default; the use-time ones are saved with the emulator.
    trains = _parse(base_user_inputs, resources_dir, do_emulation=True)
    for descriptor in ANALYSIS_OPTIONS['emulation']['options']:
        assert trains['emulator_settings'][descriptor['name']] == descriptor['default'], (
            f"emulator_settings.{descriptor['name']} default disagrees with the schema")
        if descriptor['name'] in USE_TIME_SETTINGS:
            assert USE_TIME_SETTINGS[descriptor['name']] == descriptor['default']
        else:
            assert parsed['emulator_settings'][descriptor['name']] == descriptor['default']


def _parse(base_user_inputs, resources_dir, **over):
    config = base_user_inputs.copy()
    config.update({'resources_dir': resources_dir})
    for key in ('emulator_settings', 'do_emulation', 'use_emulator'):
        config.pop(key, None)
    config.update(over)
    return YamlFileParser().parse_user_inputs_file(
        config, obs_path_needed=False, do_generation_with_fit_parameters=False)


def test_a_run_that_only_uses_an_emulator_takes_its_trained_settings(
        base_user_inputs, resources_dir):
    """The parser filled min_r2 0.9 (and out_of_bounds, fd_rel_step) into every run, so the
    emulator's own were never read: an emulator trained at min_r2 -1000 was refused at 0.9 by
    every calibration, SA and UQ run on it. Through the real parser, not a stub."""
    parsed = _parse(base_user_inputs, resources_dir, use_emulator=True)
    assert not set(USE_TIME_SETTINGS) & set(parsed['emulator_settings'])
    bundle = _bundle_trained_with(min_r2=-1000.0, out_of_bounds='clip')
    pid = _UseTimeStub(parsed['emulator_settings'], bundle)
    assert pid._use_time_setting('min_r2', 0.9) == -1000.0
    assert bundle.use_time_setting('out_of_bounds', 'error', parsed['emulator_settings']) == 'clip'
    assert bundle.use_time_setting('fd_rel_step', 1e-3, parsed['emulator_settings']) == 1e-3


def test_gradient_menu_over_an_emulator_offers_finite_differences_only():
    """The analytic arms differentiate the real model, which an emulator run is not evaluating.

    Offering AD there would mean the optimiser descends a different function than the cost it
    reports, so the menu a front-end builds must not contain it.
    """
    for model_type in ('cellml', 'casadi_python', 'aadc_python', 'python'):
        values = [s['value'] for s in gradient_sources(model_type, use_emulator=True)]
        assert values == ['FD'], f'{model_type} offered {values} over an emulator'
    # ... and the ordinary menu is untouched
    assert 'AD' in [s['value'] for s in gradient_sources('casadi_python')]


# ---------------------------------------------------------------------------
# Use-time settings come from the emulator, not from a schema default
# ---------------------------------------------------------------------------
# Most of emulator_settings only matters while training, and only training is
# handed it. min_r2, fd_rel_step and out_of_bounds are the exceptions: they are
# read again when a calibration / SA / UQ run *evaluates* the emulator, and such
# a run is configured by its own settings, which need say nothing about
# emulation. Reading a schema default there told a user who had set
# `min_r2: 0.88` that they were refused at "the configured min_r2 of 0.9".
class _UseTimeStub:
    """The three attributes :meth:`_use_time_setting` touches, and nothing else."""

    def __init__(self, run_settings, bundle):
        self.emulator_settings = dict(run_settings)
        self.sim_helper = type('H', (), {'bundle': bundle})()

    _use_time_setting = ParamID._use_time_setting


def _bundle_trained_with(**settings):
    bundle = make_bundle()
    bundle.meta['settings'] = dict(settings)
    return bundle


@pytest.mark.unit
def test_a_run_that_says_nothing_about_emulation_gets_the_trained_settings():
    """The reported bug: min_r2 0.88 at training, refused at 0.9 by a calibration."""
    bundle = _bundle_trained_with(min_r2=0.88, fd_rel_step=1e-2, out_of_bounds='warn')
    pid = _UseTimeStub({}, bundle)
    assert pid._use_time_setting('min_r2', 0.9) == 0.88
    assert pid._use_time_setting('fd_rel_step', 1e-3) == 1e-2
    # ... and the emulator that was accepted at training is accepted here.
    bundle.check_quality(pid._use_time_setting('min_r2', 0.9))


@pytest.mark.unit
def test_an_explicit_run_setting_still_wins():
    """One run may accept a worse emulator without retraining it."""
    bundle = _bundle_trained_with(min_r2=0.99)
    assert _UseTimeStub({'min_r2': 0.5}, bundle)._use_time_setting('min_r2', 0.9) == 0.5


@pytest.mark.unit
def test_the_default_is_used_only_when_neither_says_anything():
    assert _UseTimeStub({}, make_bundle())._use_time_setting('min_r2', 0.9) == 0.9
    # A bundle from a CA that predates saved settings has no 'settings' block at all.
    assert 'settings' not in make_bundle().meta


@pytest.mark.unit
def test_out_of_bounds_defaults_to_what_the_emulator_was_trained_with(tmp_path):
    """Passed through the helper rather than _use_time_setting, because the bundle
    is not loaded until the helper loads it."""
    from libcuflynx.solver_wrappers.emulator_solver_helper import SimulationHelper as EmulatorHelper

    bundle = _bundle_trained_with(out_of_bounds='clip')
    helper = EmulatorHelper(str(tmp_path), bundle=bundle, out_of_bounds=None)
    assert helper.out_of_bounds == 'clip'
    # An explicit choice still overrides it.
    assert EmulatorHelper(str(tmp_path), bundle=bundle, out_of_bounds='error').out_of_bounds == 'error'
    # And a bundle with no saved settings keeps the historical default.
    plain = EmulatorHelper(str(tmp_path), bundle=make_bundle(), out_of_bounds=None)
    assert plain.out_of_bounds == 'error'
