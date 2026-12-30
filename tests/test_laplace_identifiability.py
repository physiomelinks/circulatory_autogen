"""Unit tests for the Laplace approximation's gradient-source Hessian (Fisher information) and
its condition-number guard (issue #293 follow-up). These exercise the numerics with a mock
param-id engine, so no model/calibration is needed."""
import os
from unittest import mock

import numpy as np
import pytest

from libcuflynx.identifiabilty_analysis.identifiabilityAnalysis import IdentifiabilityAnalysis
from libcuflynx.parsers.PrimitiveParsers import scriptFunctionParser
from libcuflynx.utilities import utility_funcs
from libcuflynx.utilities.utility_funcs import (CurvatureFit, extract_hessian_from_samples,
                                                  _param_fit_scale)


class _MockParamId:
    """Minimal stand-in exposing exactly what _fisher_information_matrix / run_laplace read."""

    def __init__(self, sens, param_names, labels, stds, model_type='casadi_python',
                 solver='casadi_integrator'):
        self.model_type = model_type
        self.solver_info = {'solver': solver}
        self._sens = sens                 # {obs_label: {param_name: d(feature)/d(param)}}
        self._labels = labels             # obs_idx -> label
        self.param_id_info = {'param_names': [[p] for p in param_names]}
        self.obs_info = {
            'const_idx_to_obs_idx': list(range(len(stds))),
            'std_const_vec': np.asarray(stds, dtype=float),
        }
        self.cost_type = 'gaussian_MLE'
        self.cost_funcs_dict = scriptFunctionParser().get_cost_funcs_dict('numpy')

    def _observable_label(self, obs_idx):
        return self._labels[obs_idx]

    def get_observable_sensitivities(self, param_vals):
        return self._sens


def _make_ia(param_id, best, tmp):
    ia = object.__new__(IdentifiabilityAnalysis)
    ia.param_id = param_id
    ia.best_param_vals = np.asarray(best, dtype=float)
    ia.file_name_prefix = 'mock'
    ia.param_id_output_dir = os.path.join(tmp, 'param_id_output')  # save dir is its parent (tmp)
    ia.rank = 0
    ia.covariance_matrix_Laplace = None
    ia.mean_Laplace = None
    return ia


def _well_conditioned_pid():
    # J = [[2,1],[0,3]], std = [1,2] -> FIM = [[4,2],[2,3.25]]
    sens = {'obsA': {'p0': 2.0, 'p1': 1.0}, 'obsB': {'p0': 0.0, 'p1': 3.0}}
    return _MockParamId(sens, ['p0', 'p1'], ['obsA', 'obsB'], [1.0, 2.0])


def test_fisher_information_matrix_matches_J_T_W_J(tmp_path):
    ia = _make_ia(_well_conditioned_pid(), [1.0, 1.0], str(tmp_path))
    fim = ia._fisher_information_matrix('AD')
    expected = np.array([[4.0, 2.0], [2.0, 3.25]])
    assert np.allclose(fim, expected), fim


def test_fisher_information_matrix_keeps_items_sharing_a_label(tmp_path):
    """Two items "x" in one experiment and sub-experiment, min and max (#1121): each keeps its
    own sensitivity row, so the FIM is J^T W J over both, not one row counted twice."""
    from libcuflynx.param_id.paramID import observable_labels
    labels = observable_labels({'num_obs': 2, 'item_names_for_plotting': ['x', 'x'],
                                'experiment_idxs': [0, 0], 'subexperiment_idxs': [0, 0],
                                'operations': ['min', 'max']})
    sens = dict(zip(labels, [{'p0': 2.0, 'p1': 1.0}, {'p0': 0.0, 'p1': 3.0}]))
    ia = _make_ia(_MockParamId(sens, ['p0', 'p1'], labels, [1.0, 2.0]), [1.0, 1.0],
                  str(tmp_path))
    assert np.allclose(ia._fisher_information_matrix('AD'), [[4.0, 2.0], [2.0, 3.25]])


def test_laplace_writes_inverse_fim_when_well_conditioned(tmp_path):
    ia = _make_ia(_well_conditioned_pid(), [1.0, 1.0], str(tmp_path))
    ia.run_laplace_approximation({'method': 'Laplace', 'gradient_source': 'AD'})
    fim = np.array([[4.0, 2.0], [2.0, 3.25]])
    assert np.allclose(ia.covariance_matrix_Laplace, np.linalg.inv(fim))
    cov = np.load(os.path.join(str(tmp_path), 'mock_laplace_covariance.npy'))
    assert np.allclose(cov, np.linalg.inv(fim)) and np.all(np.isfinite(cov))


def test_laplace_succeeds_on_wide_magnitude_but_identifiable_params(tmp_path):
    # J columns spanning ~16 orders of magnitude (as 3compartment's parameters do) but with
    # *independent* (diagonal) sensitivities: the parameters are perfectly identifiable, only
    # differently scaled. The raw FIM = diag(1e16, 1e-16) has condition number 1e32, so the old
    # code aborted; Jacobi normalisation removes the scaling and it now succeeds with the correct
    # covariance = inv(FIM) = diag(1e-16, 1e16). This is the core of the #293 fix.
    sens = {'obsA': {'p0': 1e8, 'p1': 0.0}, 'obsB': {'p0': 0.0, 'p1': 1e-8}}
    pid = _MockParamId(sens, ['p0', 'p1'], ['obsA', 'obsB'], [1.0, 1.0])
    ia = _make_ia(pid, [1.0, 1.0], str(tmp_path))
    ia.run_laplace_approximation({'method': 'Laplace', 'gradient_source': 'AD'})
    fim = np.array([[1e16, 0.0], [0.0, 1e-16]])
    cov = ia.covariance_matrix_Laplace
    assert np.allclose(cov, np.linalg.inv(fim), rtol=1e-9) and np.all(np.isfinite(cov))
    # p0 is tightly constrained (tiny variance), p1 barely constrained (huge variance) -- a real,
    # correct answer, not the massively-inflated garbage the un-normalised inverse produced.
    assert cov[0, 0] == pytest.approx(1e-16, rel=1e-9)
    assert cov[1, 1] == pytest.approx(1e16, rel=1e-9)
    saved = np.load(os.path.join(str(tmp_path), 'mock_laplace_covariance.npy'))
    assert np.allclose(saved, cov)


def test_laplace_raises_on_genuinely_correlated_params(tmp_path):
    # Two observables whose sensitivity rows are parallel (obsB = 2 * obsA), so the parameters
    # only ever appear in a fixed linear combination: genuinely (jointly) non-identifiable. The
    # FIM stays singular *after* normalisation (unit-diagonal, off-diagonal == 1), so this must
    # still raise -- normalisation fixes scaling, not real correlation.
    sens = {'obsA': {'p0': 1.0, 'p1': 2.0}, 'obsB': {'p0': 2.0, 'p1': 4.0}}
    pid = _MockParamId(sens, ['p0', 'p1'], ['obsA', 'obsB'], [1.0, 1.0])
    ia = _make_ia(pid, [1.0, 1.0], str(tmp_path))
    with pytest.raises(RuntimeError, match="ill-conditioned"):
        ia.run_laplace_approximation({'method': 'Laplace', 'gradient_source': 'AD'})
    assert not os.path.exists(os.path.join(str(tmp_path), 'mock_laplace_covariance.npy'))


def test_laplace_raises_on_information_less_parameter(tmp_path):
    # p1 has zero sensitivity in every observable, so the FIM diagonal for p1 is 0: that parameter
    # carries no information and its variance is undefined (Jacobi scaling would divide by zero).
    # Must raise a clear non-identifiability error rather than produce nan/inf.
    sens = {'obsA': {'p0': 2.0, 'p1': 0.0}, 'obsB': {'p0': 1.0, 'p1': 0.0}}
    pid = _MockParamId(sens, ['p0', 'p1'], ['obsA', 'obsB'], [1.0, 1.0])
    ia = _make_ia(pid, [1.0, 1.0], str(tmp_path))
    with pytest.raises(RuntimeError, match="non-positive diagonal|no.*curvature"):
        ia.run_laplace_approximation({'method': 'Laplace', 'gradient_source': 'AD'})
    assert not os.path.exists(os.path.join(str(tmp_path), 'mock_laplace_covariance.npy'))


def test_laplace_invert_tolerates_mildly_indefinite_hessian(tmp_path, capsys):
    # A slightly negative curvature (FD / optimiser noise at a rough optimum, e.g. the test_fft and
    # 3compartment debug calibrations) must still give a finite covariance -- the plain inverse
    # always did -- rather than aborting the whole identifiability run. C == inv(P) exactly; the
    # non-positive variance is flagged, not fatal.
    ia = _make_ia(_well_conditioned_pid(), [1.0, 1.0], str(tmp_path))
    precision = np.array([[-2.0, 0.1], [0.1, 3.0]])  # indefinite but well-conditioned
    cov, cond = ia._invert_precision_normalised(precision, 'FD')
    assert np.allclose(cov, np.linalg.inv(precision))
    assert np.all(np.isfinite(cov)) and np.isfinite(cond)
    assert cov[0, 0] < 0  # negative variance for the negative-curvature parameter
    assert 'non-positive variance' in capsys.readouterr().out


def test_laplace_invert_flags_indefinite_covariance_with_positive_variances(tmp_path, capsys):
    # every variance positive, yet one eigenvalue negative: a diagonal check would miss it
    ia = _make_ia(_well_conditioned_pid(), [1.0, 1.0], str(tmp_path))
    precision = np.linalg.inv(np.array([[1.0, 2.0], [2.0, 1.0]]))
    cov, _ = ia._invert_precision_normalised(precision, 'FD')
    assert np.all(np.diag(cov) > 0)
    assert 'not positive definite (negative curvature along parameter index(es) [0]' in \
        capsys.readouterr().out


def test_negative_curvature_finds_the_unconstrained_parameters():
    from libcuflynx.identifiabilty_analysis.identifiabilityAnalysis import negative_curvature
    assert negative_curvature(np.diag([1e-3, 2e-4, 5e-2])) == []
    # the CUFLynx SN_simple Laplace step's diagonal
    assert negative_curvature(np.diag([-1.87e-3, -5.31e-10, 9.52e-9])) == [0, 1]
    # positive variances, indefinite along a - c (an eigenvector weighting a most)
    cov = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [2.0, 0.0, 1.5]])
    assert negative_curvature(cov) == [0]


def test_negative_curvature_accepts_a_valid_covariance_of_widely_spread_scales():
    # a correlated, well-conditioned correlation matrix, standard deviations over 16 decades
    # (an SI compliance beside a resistance): its smallest eigenvalue is far below the
    # roundoff of its largest, so an unscaled eigenvalue check calls it indefinite
    from libcuflynx.identifiabilty_analysis.identifiabilityAnalysis import negative_curvature
    correlation = np.array([[1.0, 0.6, 0.3, -0.2], [0.6, 1.0, 0.4, 0.1],
                            [0.3, 0.4, 1.0, 0.5], [-0.2, 0.1, 0.5, 1.0]])
    rng = np.random.default_rng(0)
    for _ in range(50):
        std = 10.0 ** rng.uniform(-8, 8, size=4)
        assert negative_curvature(correlation * np.outer(std, std)) == []


def test_laplace_invert_raises_on_zero_curvature(tmp_path):
    # Exactly-zero curvature is genuinely information-less (infinite variance): still a hard error.
    ia = _make_ia(_well_conditioned_pid(), [1.0, 1.0], str(tmp_path))
    precision = np.array([[2.0, 0.0], [0.0, 0.0]])
    with pytest.raises(RuntimeError, match="no.*curvature"):
        ia._invert_precision_normalised(precision, 'FD')


def _quadratic_samples_and_losses(center, scale, H_true, half_frac=0.02, n=40, seed=0):
    """Latin-hypercube-ish samples of an *exact* quadratic loss 0.5 (p-c)^T H_true (p-c), with each
    parameter perturbed by ``half_frac`` of its scale. Returns (samples, losses)."""
    center = np.asarray(center, float)
    scale = np.asarray(scale, float)
    rng = np.random.default_rng(seed)
    z = (rng.random((n, center.size)) - 0.5) * 2 * half_frac  # normalised perturbations
    samples = center + z * scale
    d = samples - center
    losses = 0.5 * np.einsum('ni,ij,nj->n', d, H_true, d)
    return samples, losses


def test_hessian_fit_normalised_recovers_wide_magnitude_curvature():
    # Parameters spanning 16 orders of magnitude (as 3compartment's do). The true Hessian is O(1)
    # in scale-normalised coordinates but spans ~1e32 in raw space. Fitting in normalised
    # coordinates recovers it exactly; the raw-space fit cannot (its design matrix is singular to
    # working precision), which is what produced the indefinite, non-positive-diagonal Hessian.
    center = np.array([1e-8, 1e8])
    scale = np.array([1e-8, 1e8])
    H_norm = np.array([[2.0, 0.5], [0.5, 3.0]])
    H_true = H_norm / np.outer(scale, scale)  # [[2e16, 0.5], [0.5, 3e-16]]
    samples, losses = _quadratic_samples_and_losses(center, scale, H_true)

    H_fit = extract_hessian_from_samples(samples, losses, scale=scale, center=center)
    assert np.allclose(H_fit, H_true, rtol=1e-6), H_fit
    # Diagonal is correctly positive (identifiable), unlike the raw-space fit.
    assert H_fit[0, 0] > 0 and H_fit[1, 1] > 0

    H_raw = extract_hessian_from_samples(samples, losses)  # no normalisation
    # The large-magnitude curvature (2e16) is not recoverable in raw space.
    assert not np.isclose(H_raw[0, 0], H_true[0, 0], rtol=1e-2)


def test_param_fit_scale_uses_ranges_then_falls_back():
    class _PidWithBounds:
        param_id_info = {'param_mins': np.array([1e8, 1e-9]),
                         'param_maxs': np.array([5e8, 5e-8])}

    scale = _param_fit_scale(_PidWithBounds(), np.array([1.5e8, 1e-8]))
    assert np.allclose(scale, [4e8, 4.9e-8])

    # No bounds -> fall back to |best|; zeros -> 1 (never divide by zero).
    class _PidNoBounds:
        param_id_info = {}

    scale2 = _param_fit_scale(_PidNoBounds(), np.array([3.0, 0.0]))
    assert np.allclose(scale2, [3.0, 1.0])


def test_laplace_gradient_source_not_available_for_model(tmp_path):
    # AD is not a valid source for cellml + CVODE_libopencor (only FD is). Must raise clearly.
    pid = _well_conditioned_pid()
    pid.model_type = 'cellml'
    pid.solver_info = {'solver': 'CVODE_libopencor'}
    ia = _make_ia(pid, [1.0, 1.0], str(tmp_path))
    with pytest.raises(ValueError, match="not available"):
        ia.run_laplace_approximation({'method': 'Laplace', 'gradient_source': 'AD'})


class _LogPosterior:
    """``z = 8 + k q^2`` against one datum (only ``k q^2`` is identified, #944), plus Gaussian
    data on ``k`` and on a third parameter when their sds are given."""

    cost_type = 'gaussian_MLE'

    def __init__(self, output_dir, k_sd=None, third_sd=None):
        self.cost_funcs_dict = scriptFunctionParser().get_cost_funcs_dict('numpy')
        self.best_param_vals = np.array([2.974265219, 1.017803742, 1.0][:3 if third_sd else 2])
        n = len(self.best_param_vals)
        self.param_id_info = {'param_mins': np.full(n, 0.1), 'param_maxs': np.full(n, 10.0)}
        self.output_dir, self.k_sd, self.third_sd = output_dir, k_sd, third_sd
        self.calls = 0

    def get_lnlikelihood_lnprior_from_params(self, p):
        self.calls += 1
        misfit = ((8 + p[1] * p[0] ** 2 - 17.00375) / 0.12503891) ** 2
        if self.k_sd:
            misfit += ((p[1] - self.best_param_vals[1]) / self.k_sd) ** 2
        if self.third_sd:
            misfit += ((p[2] - self.best_param_vals[2]) / self.third_sd) ** 2
        return -0.5 * misfit

    def exact_precision(self):
        q, k = self.best_param_vals[:2]
        J = np.array([2 * k * q, q ** 2]) / 0.12503891
        return np.outer(J, J) + np.diag([0, 1 / self.k_sd ** 2])


def _laplace_covariance(posterior, tmp_path, seed):
    """``seed`` places the first fit's samples and draws the posterior's noise."""
    np.random.seed(seed)
    ia = _make_ia(posterior, posterior.best_param_vals, str(tmp_path))
    with mock.patch.object(utility_funcs, 'LATIN_HYPERCUBE_SEED', seed):
        ia.run_laplace_approximation({'method': 'Laplace'})
    return ia, np.load(os.path.join(str(tmp_path), 'mock_laplace_covariance.npy'))


@pytest.mark.parametrize('seed', range(8))
def test_laplace_reports_no_sd_for_parameters_the_data_cannot_identify(tmp_path, capsys, seed):
    # the parabola fitted in the +-2% box has a positive curvature along the flat direction for
    # half of these seeds, from the cost's higher-order terms (#944)
    _, cov = _laplace_covariance(_LogPosterior(str(tmp_path)), tmp_path, seed)
    assert np.all(np.isnan(cov))
    assert 'index(es) [0, 1] are not identified' in capsys.readouterr().out


@pytest.mark.parametrize('seed', range(8))
def test_laplace_keeps_the_sd_of_the_parameter_that_is_identified(tmp_path, seed):
    _, cov = _laplace_covariance(_LogPosterior(str(tmp_path), third_sd=0.05), tmp_path, seed)
    assert np.all(np.isnan(cov[:2])) and np.all(np.isnan(cov[:, :2]))
    assert np.sqrt(cov[2, 2]) == pytest.approx(0.05, rel=0.1)


@pytest.mark.parametrize('seed', range(8))
def test_laplace_resolves_a_weak_curvature_on_a_narrow_ridge(tmp_path, seed):
    # identified, but too weakly for the +-2% box to tell from the cost's higher-order terms
    posterior = _LogPosterior(str(tmp_path), k_sd=0.1)
    _, cov = _laplace_covariance(posterior, tmp_path, seed)
    exact = np.linalg.inv(posterior.exact_precision())
    assert np.sqrt(np.diag(cov)) == pytest.approx(np.sqrt(np.diag(exact)), rel=0.1)


class _Residuals(_LogPosterior):
    """Gaussian data with unit sds on ``residuals(p)``, and noise in the log-posterior."""

    def __init__(self, output_dir, residuals, best, upper, noise=0.0):
        super().__init__(output_dir)
        self.best_param_vals = np.array(best, dtype=float)
        self.param_id_info = {'param_mins': np.zeros(len(best)),
                              'param_maxs': np.array(upper, dtype=float)}
        self.residuals, self.noise = residuals, noise

    def get_lnlikelihood_lnprior_from_params(self, p):
        return -0.5 * np.sum(self.residuals(p) ** 2) + self.noise * np.random.normal()

    def exact_sds(self):
        J = np.array([(self.residuals(self.best_param_vals + e)
                       - self.residuals(self.best_param_vals - e)) / 2e-5
                      for e in 1e-5 * np.eye(len(self.best_param_vals))])
        return np.sqrt(np.diag(np.linalg.inv(J @ J.T)))


@pytest.mark.parametrize('noise', [0.0, 1e-4, 1e-2])
def test_an_unused_parameter_leaves_the_sd_of_the_other_alone(tmp_path, noise):
    posterior = _Residuals(str(tmp_path), lambda p: np.array([(p[0] - 4) / 0.05]), [4, 2],
                           [10, 10], noise)
    for seed in range(20):
        _, cov = _laplace_covariance(posterior, tmp_path, seed)
        assert np.sqrt(cov[0, 0]) == pytest.approx(0.05, rel=0.1), seed
        assert np.isnan(cov[1, 1]), seed


def test_strongly_correlated_parameters_get_their_exact_sds(tmp_path):
    # two decays and an offset, with sds from 1% to 21% of the range
    t = np.linspace(0.1, 4, 12)

    def output(p):
        return p[0] * np.exp(-p[1] * t) + p[2] * np.exp(-p[3] * t) + p[4]
    best = [3, 2, 2, 0.3, 0.5]
    posterior = _Residuals(str(tmp_path), lambda p: (output(p) - output(best)) / 0.02, best,
                           [10, 10, 10, 2, 2])
    exact = posterior.exact_sds()
    for seed in range(20):
        _, cov = _laplace_covariance(posterior, tmp_path, seed)
        assert np.sqrt(np.diag(cov)) == pytest.approx(exact, rel=0.05), seed


@pytest.mark.parametrize('sd, best, unused_best', [(1e-5, 4, 2), (4, 5, 5), (0.05, 0, 0)])
def test_the_sd_does_not_depend_on_its_size_or_on_a_bound(tmp_path, sd, best, unused_best):
    # far narrower than the first fit's box, nearly as wide as the range, and at a bound, where
    # no sample may be outside; the unused parameter makes the first fit insufficient
    class Bounded(_Residuals):
        param_norm_obj = type('Norm', (), {'unnormalise': staticmethod(lambda x: 10 * x)})

        def get_lnlikelihood_lnprior_from_params(self, p):
            inside = np.all((p >= 0) & (p <= 10))
            return super().get_lnlikelihood_lnprior_from_params(p) if inside else -np.inf
    posterior = Bounded(str(tmp_path), lambda p: np.array([(p[0] - best) / sd]),
                        [best, unused_best], [10, 10])
    for seed in range(5):
        _, cov = _laplace_covariance(posterior, tmp_path, seed)
        assert np.sqrt(cov[0, 0]) == pytest.approx(sd, rel=0.05), seed
        assert np.isnan(cov[1, 1]), seed


def test_no_sd_is_reported_when_it_depends_on_a_parameter_not_identified():
    # the precision [[1, 0.9], [0.9, 0.5]] has a negative direction: the first parameter's sd
    # with the second one fixed says nothing about its own
    precision = np.array([[1.0, 0.9], [0.9, 0.5]])
    fit = CurvatureFit(-precision, lambda u: 1e-3 * (u @ u), np.ones(2), margin=3)
    cov, unidentified = fit.covariance()
    assert unidentified == [0, 1] and np.all(np.isnan(cov))


def test_a_repeated_laplace_approximation_gives_the_same_covariance(tmp_path):
    covariances = []
    for _ in range(2):
        posterior = _LogPosterior(str(tmp_path), k_sd=0.002)
        ia = _make_ia(posterior, posterior.best_param_vals, str(tmp_path))
        ia.run_laplace_approximation({'method': 'Laplace'})
        covariances.append(np.load(str(tmp_path / 'mock_laplace_covariance.npy')))
    assert np.all(np.isfinite(covariances[0]))
    assert np.array_equal(*covariances)


def test_laplace_samples_once_when_the_first_fit_identifies_every_parameter(tmp_path):
    posterior = _LogPosterior(str(tmp_path), k_sd=0.002)
    _laplace_covariance(posterior, tmp_path, 0)
    assert posterior.calls == 30


@pytest.mark.parametrize('identified, left_out', [([1, 2], ['q']), ([2], ['q', 'k']),
                                                  ([], ['q', 'k', 'r'])])
def test_the_laplace_corner_plot_leaves_out_parameters_not_identified(tmp_path, capsys,
                                                                      identified, left_out):
    pytest.importorskip('corner')
    ia = _make_ia(None, [1.0, 2.0, 3.0], str(tmp_path))
    ia.mean_Laplace = np.array([1.0, 2.0, 3.0])
    cov = np.full((3, 3), np.nan)
    cov[np.ix_(identified, identified)] = 0.01 * np.eye(len(identified))
    ia.covariance_matrix_Laplace = cov
    ia.plot_laplace_results(['q', 'k', 'r'], str(tmp_path))
    assert f'left out of the Laplace corner plot: {left_out}' in capsys.readouterr().out
    assert os.path.exists(str(tmp_path / 'mock_laplace_corner_plot.pdf')) == bool(identified)
