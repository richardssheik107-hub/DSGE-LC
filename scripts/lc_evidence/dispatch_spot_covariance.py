"""#672. Equal-month population covariance of paired price and output changes.

Each month receives mass 1/22 split equally across its own addresses. Between
centers the month means, within centers each address on its own month, and
mixed centers every address on the grand mean. Contributions are signed
covariances, not causal effects or fractions of a possibly zero total.
"""
from math import fsum
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
N = 22
ADD_TOL = 1.e-10
COV_TOL = 1.e-12
SIGN_TOL = 1.e-12


def _real(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu', 'Real paired arrays with matching dimensions')
    a = a.astype(float, copy=False)
    require(np.isfinite(a).all(), 'Finite observations on the full panel')
    return a


def _labels(rows):
    require(isinstance(rows[0], dict) and rows[0] and all(type(k) is str and k.strip() for k in rows[0]),
            'Nonempty named components')
    require(all(isinstance(r, dict) and r.keys() == rows[0].keys() for r in rows),
            'Same named components each month')
    return tuple(sorted(rows[0]))


def _terms(parts, keys, series):
    matrix = np.column_stack([_real(parts[k], series.shape) for k in keys])
    require(np.max(abs(matrix.sum(1)-series)) <= ADD_TOL,
            'Each branch must reconstruct its own log change')
    return matrix


def bounds(cov):
    """Absolute tolerances on sums of price, quantity and all cross terms.

    For residuals eP=sum(p_i)-P and eQ=sum(q_j)-Q, each centered RMS
    is at most ADD_TOL under each of the three variance decompositions.
    Cauchy-Schwarz bounds Cov(eP,Q), Cov(P,eQ) and Cov(eP,eQ) separately.
    """
    c = _real(cov, (2, 2))
    require((np.diag(c) >= 0.).all(), 'Nonnegative price and quantity variances')
    p, q = np.sqrt(np.diag(c)).tolist()
    return dict(price=COV_TOL+ADD_TOL*q, quantity=COV_TOL+ADD_TOL*p,
                cross=COV_TOL+ADD_TOL*(p+q)+ADD_TOL**2)


def _gram(centered):
    return (centered.T @ centered)/len(centered)


def _moments(means, within):
    return _gram(means-means.mean(0)), within.mean(0)


def _summary(c, price, quantity):
    """Covariance bilinearity by side and by each price/quantity pair."""
    require(np.isfinite(c).all() and (np.diag(c) >= 0.).all(), 'Finite population covariance')
    i = slice(2, 2+len(price))
    j = slice(2+len(price), None)
    pq = float(c[0, 1])
    left, right, cross = c[i, 1], c[0, j], c[i, j]
    limits = bounds(c[:2, :2])
    for label, values in (('price', left), ('quantity', right), ('cross', cross.flat)):
        require(abs(fsum(values)-pq) <= limits[label], 'Covariance total mismatch on '+label)
    for rows, terms, spread in ((cross, left, np.sqrt(np.diag(c)[i])),
                                (cross.T, right, np.sqrt(np.diag(c)[j]))):
        require(all(abs(fsum(row)-term) <= COV_TOL+ADD_TOL*sd
                    for row, term, sd in zip(rows, terms, spread, strict=True)),
                'Cross contributions must reproduce each marginal contribution')
    return dict(cov=c[:2, :2].tolist(), pq=pq,
                price=dict(zip(price, left.tolist(), strict=True)),
                quantity=dict(zip(quantity, right.tolist(), strict=True)),
                cross={k: dict(zip(quantity, row.tolist(), strict=True))
                       for k, row in zip(price, cross, strict=True)})


def _stability(full, samples):
    if isinstance(full, dict):
        return {k: _stability(v, [row[k] for row in samples]) for k, v in full.items()}
    positive = sum(v > SIGN_TOL for v in samples)
    negative = sum(v < -SIGN_TOL for v in samples)
    zero = len(samples)-positive-negative
    same = positive if full > SIGN_TOL else negative if full < -SIGN_TOL else zero
    return dict(positive=positive, negative=negative, zero=zero, same=same,
                minimum=min(samples), maximum=max(samples))


def decompose(market, prices, quantities):
    """Return aggregate B, W, mixture, and 22 delete-one-month sign summaries.

    Inputs have aligned rows within each month. Market columns are log changes
    in spot, output and inventory, then log F/P. Only the first two enter the
    2x2 matrices. A cross row is indexed by price name then quantity name.
    The caller authenticates the calendar and the order of signed addresses.
    """
    require(len(market) == len(prices) == len(quantities) == N, 'All 22 paired months')
    p, q = _labels(prices), _labels(quantities)
    panel = []
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for table, a, b in zip(market, prices, quantities, strict=True):
            rows = np.asarray(table)
            require(rows.ndim == 2 and len(rows) > 0, 'Nonempty market month')
            x = _real(rows, (len(rows), 4))
            panel.append(np.column_stack((x[:, :2], _terms(a, p, x[:, 0]), _terms(b, q, x[:, 1]))))
        means = np.stack([x.mean(0) for x in panel])
        within = np.stack([_gram(x-mu) for x, mu in zip(panel, means, strict=True)])
        B, W = _moments(means, within)
        center = means.mean(0)
        mixed = np.mean([_gram(x-center) for x in panel], axis=0)
        require(np.max(abs(B+W-mixed)) <= COV_TOL,
                'Direct equal-month covariance must equal between plus within')
        out = dict(n=N, sign_tol=SIGN_TOL, between=_summary(B, p, q),
                   within=_summary(W, p, q), mixed=_summary(mixed, p, q))
        samples = dict(between=[], within=[])
        for drop in range(N):
            keep = np.arange(N) != drop
            b, w = _moments(means[keep], within[keep])
            samples['between'].append(_summary(b, p, q))
            samples['within'].append(_summary(w, p, q))
        out['leave_one_out'] = {
            name: {k: _stability(out[name][k], samples=[r[k] for r in rows])
                   for k in ('pq', 'price', 'quantity', 'cross')}
            for name, rows in samples.items()}
    return out
