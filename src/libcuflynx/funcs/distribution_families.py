"""
Distributions over a population of measurements: one value per cell (or subject) of one feature.

A distribution is a plain dict, ``{"family": <name in FAMILIES>, <parameters>}``, so it is an
obs_data item's ``prob_dist_params`` as it stands. The ``distribution_MLE`` cost scores a model's
output against it. This is not model calibration: no model runs here.

* ``gaussian`` -- ``mean``, ``sd``.
* ``poisson`` -- ``mean``.
* ``negative_binomial`` -- ``mean``, ``shape`` (variance ``mean + mean**2 / shape``).
* ``poisson_mixture`` -- ``w``, ``mean1``, ``mean2``: ``w Pois(mean1) + (1 - w) Pois(mean2)``.
* ``rate_histogram`` -- the count in ``window_s`` seconds of a cell whose rate (Hz) follows
  ``p_silent`` at 0 and ``bins`` ``[[low, high, probability], ...]``, uniform within each bin;
  ``floor`` keeps every count possible.

``estimate`` gives the maximum likelihood distribution of a family, ``leave_one_out`` how well the
family predicts a cell it was not given, and ``default_count_family`` the family used when none
is named.
"""
import numpy as np
from scipy.special import gammaln, ndtri

#: a count family's smallest mean, so a sample of silent cells does not rule out a spike
MIN_MEAN = 0.05
#: the number of cells from which the default count family is the two-Poisson mixture
MIXTURE_MIN_CELLS = 10
_NB_SHAPES = np.geomspace(0.05, 200.0, 400)
_EM_ITERATIONS = 500


def _poisson(y, mean):
    return y * np.log(mean) - mean - gammaln(y + 1)


def _negative_binomial(y, mean, shape):
    return (gammaln(y + shape) - gammaln(shape) - gammaln(y + 1)
            + shape * np.log(shape / (shape + mean)) + y * np.log(mean / (shape + mean)))


def _poisson_mixture(y, w, mean1, mean2):
    return np.logaddexp(np.log(w) + _poisson(y, mean1), np.log1p(-w) + _poisson(y, mean2))


def _gaussian(y, mean, sd):
    return -0.5 * ((y - mean) / sd) ** 2


def _rate_histogram(y, window_s, p_silent, bins, floor=1e-4):
    def at_integer(k):
        mass = p_silent if k == 0 else 0.0
        for low, high, probability in bins:
            overlap = min((k + 0.5) / window_s, high) - max((k - 0.5) / window_s, low)
            if overlap > 0:
                mass += probability * overlap / (high - low)
        return np.log(mass + floor)

    def at(value):
        k = int(np.floor(value))
        return (1 - (value - k)) * at_integer(k) + (value - k) * at_integer(k + 1)
    return np.vectorize(at, otypes=[float])(y)


#: family -> (log probability, its required parameters, whether it describes a count)
FAMILIES = {
    'gaussian': (_gaussian, ('mean', 'sd'), False),
    'poisson': (_poisson, ('mean',), True),
    'negative_binomial': (_negative_binomial, ('mean', 'shape'), True),
    'poisson_mixture': (_poisson_mixture, ('w', 'mean1', 'mean2'), True),
    'rate_histogram': (_rate_histogram, ('window_s', 'p_silent', 'bins'), True),
}
_OPTIONAL = {'rate_histogram': ('floor',)}
#: the families ``estimate`` can choose between for a spike count
COUNT_FAMILIES = ('poisson', 'negative_binomial', 'poisson_mixture')


def _family(name):
    if name not in FAMILIES:
        raise ValueError(f'unknown distribution family {name!r}: use one of {", ".join(FAMILIES)}')
    return FAMILIES[name]


def _is_finite(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and bool(np.isfinite(value)))


def check_distribution(distribution):
    """Raise ValueError unless ``distribution`` names a family and has usable parameters."""
    if not isinstance(distribution, dict) or 'family' not in distribution:
        raise ValueError('a distribution is a dict with a "family" (one of '
                         f'{", ".join(FAMILIES)}) and its parameters')
    family = distribution['family']
    _, required, _ = _family(family)
    given = set(distribution) - {'family'}
    missing = set(required) - given
    unknown = given - set(required) - set(_OPTIONAL.get(family, ()))
    if missing or unknown:
        raise ValueError(f'a {family} distribution takes {", ".join(required)}'
                         + (f'; missing: {", ".join(sorted(missing))}' if missing else '')
                         + (f'; unknown: {", ".join(sorted(unknown))}' if unknown else ''))
    numbers = {k: distribution[k] for k in given - {'bins'}}
    if 'bins' in distribution:
        try:
            bins = [(low, high, probability) for low, high, probability in distribution['bins']]
        except (TypeError, ValueError):
            raise ValueError(f'{family}: bins is a list of [low, high, probability], got '
                             f'{distribution["bins"]!r}') from None
        numbers.update({f'bins[{i}]': number for i, row in enumerate(bins) for number in row
                        if not _is_finite(number)})
    for key, number in numbers.items():
        if not _is_finite(number):
            raise ValueError(f'{family}: {key} must be a finite number, got {number!r}')
    positive = [k for k in ('sd', 'shape', 'mean1', 'mean2', 'window_s', 'floor') if k in distribution]
    if family in ('poisson', 'negative_binomial'):
        positive.append('mean')
    for key in positive:
        if not float(distribution[key]) > 0:
            raise ValueError(f'{family}: {key} must be > 0, got {distribution[key]!r}')
    if family == 'poisson_mixture' and not 0 < float(distribution['w']) < 1:
        raise ValueError(f'poisson_mixture: w must be between 0 and 1, got {distribution["w"]!r}')
    if family == 'rate_histogram':
        for low, high, _ in bins:
            if not 0 <= low < high:
                raise ValueError(f'rate_histogram: a bin runs from a rate >= 0 up to a higher '
                                 f'one, got [{low!r}, {high!r}]')
        probabilities = [distribution['p_silent']] + [probability for _, _, probability in bins]
        if min(probabilities) < 0 or abs(sum(probabilities) - 1) > 1e-6:
            raise ValueError(f'rate_histogram: p_silent and the bins\' probabilities are >= 0 and '
                             f'add up to 1, got {probabilities} (sum {sum(probabilities):g})')


def log_probability(distribution, y):
    """The log probability of ``y`` under ``distribution``. A Gaussian's leaves out its constant,
    as gaussian_MLE does. A count may be non-integer (an emulator gives the expected count): the
    count families are smooth between integers, and a negative count is scored as 0."""
    check_distribution(distribution)
    logp, _, is_count = FAMILIES[distribution['family']]
    y = np.asarray(y, dtype=float)
    if is_count:
        y = np.maximum(y, 0.0)
    return logp(y, **{k: v for k, v in distribution.items() if k != 'family'})


def central_interval(distribution, level):
    """``(low, high)``, the central ``level`` interval of a value drawn from ``distribution``:
    its ``(1 - level) / 2`` and ``(1 + level) / 2`` quantiles, whole numbers for a count."""
    check_distribution(distribution)
    tails = np.array([(1 - level) / 2, (1 + level) / 2])
    if distribution['family'] == 'gaussian':
        low, high = distribution['mean'] + distribution['sd'] * ndtri(tails)
        return float(low), float(high)
    if distribution['family'] == 'rate_histogram':
        # floor keeps every count possible, so its counts end at the fastest bin's
        rates = [high for _, high, _ in distribution['bins']] or [0.0]
        counts = np.arange(int(np.ceil(max(rates) * distribution['window_s'])) + 1)
        cumulative = np.cumsum(np.exp(log_probability(distribution, counts)))
        cumulative /= cumulative[-1]
    else:
        n = 64
        cumulative = np.zeros(1)
        while cumulative[-1] < tails[1]:
            n *= 2
            cumulative = np.cumsum(np.exp(log_probability(distribution, np.arange(n))))
    low, high = np.searchsorted(cumulative, tails)
    return float(low), float(high)


# Estimation. Each takes samples (rows, cells) and returns its parameters, each (rows, 1), so
# leave_one_out estimates every reduced sample at once.

def _estimate_poisson(x):
    return {'mean': np.maximum(x.mean(1, keepdims=True), MIN_MEAN)}


def _estimate_negative_binomial(x):
    mean = _estimate_poisson(x)['mean']
    log_likelihood = np.stack([_negative_binomial(x, mean, r).sum(1) for r in _NB_SHAPES], 1)
    return {'mean': mean, 'shape': _NB_SHAPES[log_likelihood.argmax(1)][:, None]}


def _estimate_poisson_mixture(x):
    """Expectation-maximisation from three starts, keeping the likeliest."""
    mean = _estimate_poisson(x)['mean']
    low = np.maximum(x.min(1, keepdims=True), MIN_MEAN)
    high = np.maximum(x.max(1, keepdims=True), 2 * MIN_MEAN)
    results = []
    for w0, a, b in ((0.5, low, high), (0.8, mean * 0.5, high), (0.3, mean * 0.5, mean * 1.5)):
        w, a = np.full_like(mean, w0), np.maximum(a, MIN_MEAN)
        for _ in range(_EM_ITERATIONS):
            log_a = np.log(w) + _poisson(x, a)
            in_a = np.exp(log_a - np.logaddexp(log_a, np.log1p(-w) + _poisson(x, b)))
            n_a, n_b = in_a.sum(1, keepdims=True), (1 - in_a).sum(1, keepdims=True)
            w = np.clip(n_a / x.shape[1], 0.01, 0.99)
            a = np.maximum((in_a * x).sum(1, keepdims=True) / np.maximum(n_a, 1e-9), MIN_MEAN)
            b = np.maximum(((1 - in_a) * x).sum(1, keepdims=True) / np.maximum(n_b, 1e-9), MIN_MEAN)
        results.append((w, a, b))
    best = np.stack([_poisson_mixture(x, *r).sum(1) for r in results]).argmax(0)
    return {name: np.stack([r[i] for r in results])[best, np.arange(len(x))]
            for i, name in enumerate(('w', 'mean1', 'mean2'))}


_COUNT_ESTIMATORS = {'poisson': _estimate_poisson, 'negative_binomial': _estimate_negative_binomial,
                     'poisson_mixture': _estimate_poisson_mixture}


def _values(values, count=False):
    x = np.asarray(values, dtype=float).reshape(-1)
    if not x.size or not np.all(np.isfinite(x)):
        raise ValueError('a distribution is estimated from one finite value per cell, at least one')
    if count and (np.any(x < 0) or np.any(x != np.round(x))):
        raise ValueError(f'a count distribution is estimated from whole numbers >= 0, got {x.tolist()}')
    return x


def default_count_family(n_cells):
    """``negative_binomial`` below :data:`MIXTURE_MIN_CELLS` cells, ``poisson_mixture`` from there:
    the mixture's three parameters predict unseen cells worse when only a few cells inform them."""
    return 'poisson_mixture' if n_cells >= MIXTURE_MIN_CELLS else 'negative_binomial'


def estimate(family, values, *, within_sd=0.0, min_sd=0.0):
    """The maximum likelihood distribution of a count family, or a Gaussian, for ``values``, one
    per cell.

    A Gaussian's sd combines the spread between the cells with ``within_sd``, a cell's own
    variation, and is never below ``min_sd``: a few cells do not show a population's width.
    """
    if family == 'gaussian':
        x = _values(values)
        between = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
        sd = max(float(np.hypot(between, within_sd)), float(min_sd))
        if sd <= 0:
            raise ValueError('the values have no spread: give min_sd (or within_sd) for the '
                             "Gaussian's sd")
        return {'family': family, 'mean': float(x.mean()), 'sd': sd}
    if family not in _COUNT_ESTIMATORS:
        raise ValueError(f'cannot estimate a {family!r} distribution with estimate(): use one of '
                         f'gaussian, {", ".join(COUNT_FAMILIES)}'
                         + (', or estimate_rate_histogram' if family == 'rate_histogram' else ''))
    x = _values(values, count=True)
    params = _COUNT_ESTIMATORS[family](x[None])
    return {'family': family, **{k: float(v[0, 0]) for k, v in params.items()}}


def leave_one_out(family, values):
    """The mean log probability of each cell's count under the ``family`` estimated from the other
    cells: higher predicts unseen cells better. None with fewer than 3 cells."""
    if family not in _COUNT_ESTIMATORS:
        raise ValueError(f'leave_one_out compares count families: {", ".join(COUNT_FAMILIES)}')
    x = _values(values, count=True)
    if x.size < 3:
        return None
    others = np.stack([np.delete(x, i) for i in range(x.size)])
    params = _COUNT_ESTIMATORS[family](others)
    return float(np.mean(FAMILIES[family][0](x[:, None], **params)))


def estimate_rate_histogram(cells_per_bin, silent_cells, edges_hz, window_s, *, pseudocount=0.5):
    """The ``rate_histogram`` of cells sorted by firing rate: ``silent_cells`` that never fire and
    ``cells_per_bin`` in each bin between ``edges_hz``. ``pseudocount`` cells are added to every
    category, so a rate no recorded cell showed is unlikely, not impossible."""
    cells = np.asarray(cells_per_bin, dtype=float) + pseudocount
    edges = np.asarray(edges_hz, dtype=float)
    if edges.size != cells.size + 1 or np.any(np.diff(edges) <= 0):
        raise ValueError(f'{cells.size} bins need {cells.size + 1} increasing edges, got {edges.tolist()}')
    silent = float(silent_cells) + pseudocount
    total = silent + cells.sum()
    if not total > 0:
        raise ValueError('no cells to estimate a rate histogram from')
    return {'family': 'rate_histogram', 'window_s': float(window_s), 'p_silent': silent / total,
            'bins': [[float(a), float(b), float(n / total)]
                     for a, b, n in zip(edges[:-1], edges[1:], cells)]}
