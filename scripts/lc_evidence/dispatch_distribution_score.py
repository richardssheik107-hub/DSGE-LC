"""#644. Whole-window proper scores on the original equal-weight branches."""
from math import fsum
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT / 'references/lc_evidence_dispatch_distribution_20261228.json'
FILES = [REG, Path(__file__).resolve()]
N = 22
SIZES = (64, 512)
EPS = read(REG)['threshold']


def _norm(delta):
    return np.hypot.reduce(delta, axis=-1)


def _point(delta):
    return np.r_[_norm(delta), np.abs(delta)]


def _columns(x):
    return np.array([fsum(column) for column in x.T])


def _monthly(sample, observed, pairs):
    n = len(sample)
    weighted_error = sample/n - observed/n
    first = np.r_[fsum(_norm(weighted_error)), _columns(np.abs(weighted_error))]

    # Each unordered pair contributes twice to the double expectation. The
    # half-factor cancels this duplication, and diagonal distances are zero.
    weighted_pair = sample/(n*n)
    i, j = pairs
    energy_spread = fsum(_norm(weighted_pair[i] - weighted_pair[j]))
    # In each sorted column exactly k*(n-k) unordered pairs span gap k.
    # Adjacent gaps avoid subtraction of sums at the original price level.
    gaps = np.diff(np.sort(weighted_pair, axis=0), axis=0)
    k = np.arange(1, n)
    marginal_spread = _columns(gaps * (k*(n-k))[:, None])
    # These scores are nonnegative analytically; zero absorbs roundoff at a tie.
    empirical = np.maximum(first - np.r_[energy_spread, marginal_spread], 0.)
    return empirical, _point(_columns(weighted_error)), _point(observed)


def score(samples, actual):
    """Return population energy, four CRPS means, and strict wins by date."""
    outcomes = np.asarray(actual)
    require(isinstance(samples, (list, tuple)) and len(samples) == N
            and outcomes.shape == (N, 4) and outcomes.dtype.kind in 'fiu' and np.isfinite(outcomes).all(),
            'Complete real scores on the 22-date window')
    pairs = {n: np.triu_indices(n, k=1) for n in SIZES}
    scores = np.empty((N, 3, 5))
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        for j, (x, y) in enumerate(zip(samples, outcomes, strict=True)):
            require(isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == 4 and x.shape[0] in SIZES
                    and x.dtype.kind in 'fiu' and np.isfinite(x).all(), 'Complete finite 64- or 512-branch sample')
            scores[j] = _monthly(x.astype(np.float64, copy=False), y.astype(np.float64, copy=False), pairs[len(x)])
        totals = [list(map(float, _columns(a/N))) for a in scores.transpose(1, 0, 2)]
        wins = (scores[:, 1:] - scores[:, :1] > EPS).sum(axis=0).tolist()
    return dict(distribution=totals[0], mean=totals[1], zero=totals[2],
                beats_mean=wins[0], beats_zero=wins[1])
