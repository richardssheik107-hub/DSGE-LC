"""#687. Bound the upper-price comparison error on an original #682 suffix."""
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import dispatch_storage_block as storage
from .record import require


FILES = [*storage.FILES, Path(__file__).resolve()]
K = storage.CHILDREN


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def _sum(a, round_out):
    total = a[:, 0]
    for column in range(1, K):
        total = round_out(total+a[:, column])
    return total


def _exact_margin(a, k, b, weights, layer, node):
    """Check a rounding-ambiguous edge using the fixed binary64 weights."""
    k, b = Fraction(float(k)), Fraction(float(b))

    def pivot(j, i):
        diagonal = b+k
        for c, weight in enumerate(weights[j][i]):
            gain = k if j+1 == len(weights) else k*(1-k/pivot(j+1, K*i+c))
            diagonal += Fraction(float(weight))*gain
        return diagonal

    exact = Fraction(float(a))-k/pivot(layer, node)
    require(exact >= 0, 'A future storage price coefficient can have the wrong sign')
    rounded = float(exact)
    return float(_down(rounded)) if Fraction(rounded) > exact else rounded


def _recurrence(a, k, b, weights, stock_error, row_error):
    pivot_min, margin = np.inf, np.inf
    child_pivots = child_errors = None
    for j in range(len(weights)-1, -1, -1):
        w = weights[j]
        if child_pivots is None:
            # A fixed terminal contributes to the discount-weighted diagonal,
            # but its displacement and Euler-row contribution are both zero.
            pivots = np.maximum(k, _down(_down(b+k)+_sum(_down(k*w), _down)))
            errors = np.zeros(len(w))
        else:
            d = child_pivots.reshape(-1, K)
            ratio = _up(k/d)
            edge_margin = _down(a-ratio).ravel()
            for node in np.flatnonzero(edge_margin < 0.):
                edge_margin[node] = _exact_margin(a, k, b, weights, j+1, int(node))
            margin = min(margin, float(edge_margin.min()))

            # Equivalent to b+k(1+sum w) - sum w*k^2/d, without subtraction
            # between the original diagonal and a nearly equal total correction.
            gain = np.maximum(0., _down(1.-ratio))
            pivots = np.maximum(k, _down(_down(b+k)+_sum(_down(_down(k*w)*gain), _down)))
            frontier = _up(_up(k*w)*stock_error)
            retained = _up(_up(w*ratio)*_up(row_error+child_errors.reshape(-1, K)))
            errors = _sum(np.maximum(frontier, retained), _up)
        require(np.isfinite(pivots).all() and (pivots > 0.).all()
                and np.isfinite(errors).all() and (errors >= 0.).all(),
                'Finite positive pure adjustment pivots and finite error bounds')
        pivot_min = min(pivot_min, float(pivots.min()))
        child_pivots, child_errors = pivots, errors
    require(np.isfinite(margin) and margin >= 0., 'Nonnegative future storage price margin')
    return child_errors, margin, pivot_min


def bounds(m, levels):
    """Return the per-root native error bound, minimum price margin and pivot.

    Levels are the original parent-major dictionaries for one arm, including
    the fixed terminal. The retained collateral pair represents two equal
    weights. Intermediate prices are not used to compute the certificate.
    """
    rows = storage._levels(levels)
    p = m.p
    a, b, share, u = p.inventory_survival, p.storage_quadratic, m.share, m.u
    require(np.isfinite([a, b, share, u, m.factor, m.c0.spot, m.c0.q,
                         m.qref, m.pref, p.beta, p.gamma[1]]).all()
            and 0. < a <= 1. and 0. < share <= 1. and u >= 0.
            and min(b, m.factor, m.c0.spot, m.c0.q, m.qref, m.pref, p.beta, p.gamma[1]) > 0.,
            'Positive finite adjustment, scale and producer discount inputs')
    if hasattr(m, 'prob'):
        require(np.array_equal(m.prob, np.full(2*K, 1./(2*K))), 'Original equally weighted collateral pairs')
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
            k = float(m.factor*m.c0.spot/m.c0.q)
            require(np.isfinite(k) and k > share*(1.-share)*a*u, 'Strict storage neighbour monotonicity')
            weights = [p.beta/K*(r['producer'][:, None]/c['producer'].reshape(-1, K))**p.gamma[1]
                       for r, c in zip(rows[:-1], rows[1:], strict=True)]
            require(all(np.isfinite(w).all() and (w > 0.).all() for w in weights),
                    'Finite positive frozen producer weights')
            stock_error = _up((2.*storage.RAW)*min(1., m.qref))
            row_error = _up((2.*storage.RAW)*min(1., m.pref))
            return _recurrence(a, k, b, weights, stock_error, row_error)
    except FloatingPointError as error:
        raise ValueError('Finite storage envelope coefficients') from error
