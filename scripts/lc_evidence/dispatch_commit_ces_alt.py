"""Independent CES resource replay through the final-output/revenue ratio."""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
BRANCHES = 72


def _log_nonnegative(values):
    return np.log(values, out=np.full_like(values, -np.inf, dtype=float), where=values > 0.)


def _log_excess_output(log_z, labor_share):
    """Find log(r-1) from z = (1+t)**(1-n) * t**n, with t = r-1."""
    n = labor_share
    # n*u + (1-n)*log(1+exp(u)) differs from n*u+(1-n)*max(u,0)
    # by a nonnegative amount at most (1-n)*log(2).
    shifted = log_z - (1.-n)*np.log(2.)
    left = np.minimum(shifted, shifted/n)
    right = np.minimum(log_z, log_z/n)
    for _ in range(60):
        mid = left + .5*(right-left)
        value = n*mid + (1.-n)*np.logaddexp(0., mid)
        below = value < log_z
        left = np.where(below, mid, left)
        right = np.where(below, right, mid)
    return left + .5*(right-left)


def net(p, P, f):
    """Return the labor-layer net resource maximum at each supplied (P, f).

    Both inputs give rows of the 72 signed branch addresses. The output uses
    the production intervals p['lo'] and p['hi'] and contains no acceptance
    tolerance. The solve is for Y/R, with wages recovered afterward.
    """
    P, f = np.asarray(P), np.asarray(f)
    require(P.ndim == 2 and P.shape[1] == BRANCHES and P.shape == f.shape
            and np.isrealobj(P) and np.isrealobj(f),
            'Price and flexible receipts must both have shape (n, 72)')
    P, f = P.astype(float, copy=False), f.astype(float, copy=False)
    require(np.isfinite(P).all() and np.isfinite(f).all() and (P > 0.).all() and (f > 0.).all(),
            'Finite positive prices and flexible receipts')

    scalars = [np.asarray(p[name], dtype=float) for name in ('n', 'h', 's', 'al', 'k', 'star')]
    require(all(value.ndim == 0 and np.isfinite(value) for value in scalars),
            'Finite scalar CES and receiving parameters')
    n, h, s, al, k, star = (float(value) for value in scalars)
    require(n > 0. and h > 0. and s > 0. and n+s < 1. and al > 0. and min(k, star) >= 0.,
            'Original CES, labor and receiving domains')
    t0, B, material, fixed, lo, hi = [
        np.broadcast_to(np.asarray(p[name], dtype=float), P.shape)
        for name in ('t0', 'resource', 'per', 'base', 'lo', 'hi')
    ]
    require(all(np.isfinite(value).all() for value in (t0, B, material, fixed, lo, hi))
            and (material > 0.).all() and (fixed >= 0.).all()
            and (lo >= 0.).all() and (hi >= lo).all(),
            'Finite CES scales and ordered production limits')

    with np.errstate(over='raise', invalid='raise', under='ignore'):
        above = np.maximum(f-star, 0.)
        log_f = np.log(f)
        log_receive_price = np.logaddexp(np.log(P), _log_nonnegative(k) + _log_nonnegative(above))
        log_revenue = log_receive_price + log_f - np.log(s)
        log_z = h*(n*t0 - B + (1.-n)*log_revenue - s*log_f)
        log_t = _log_excess_output(log_z, n)
        log_y = log_revenue + np.logaddexp(0., log_t)
        log_w = t0 + np.logaddexp(0., -log_t)/h
        log_other_labor = log_revenue + np.logaddexp(np.log(n), log_t) - log_w

        # At an interior maximum, N + Q/al = sqrt(w / (al * material)).
        # Use expm1 for the positive difference when this target is near N.
        log_al = np.log(al)
        log_labor_target = .5*(log_w - log_al - np.log(material))
        positive_gap = -np.expm1(np.minimum(log_other_labor-log_labor_target, 0.))
        log_stationary = log_al + log_labor_target + _log_nonnegative(positive_gap)
        Q = np.clip(np.exp(np.minimum(log_stationary, _log_nonnegative(hi))), lo, hi)
        worker = np.exp(log_w - np.logaddexp(log_other_labor, _log_nonnegative(Q)-log_al))
        bill = (.5*k*above)*above
        result = np.exp(log_y)-worker-material*Q-fixed-bill
    require(np.isfinite(result).all(), 'Finite original-unit net resource result')
    return result
