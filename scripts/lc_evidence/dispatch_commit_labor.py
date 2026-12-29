"""Nine-branch CES and worker net output with analytic level derivatives."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_ces_alt as replay
from .record import require


FILES = [*replay.FILES, Path(__file__).resolve()]
BRANCHES = 9


def _log_ratio_excess(log_z, n):
    """Newton from an upper bound for the convex log-ratio equation."""
    value = np.minimum(log_z, log_z/n)
    for _ in range(10):
        soft = np.logaddexp(0., value)
        slope = n + (1.-n)*np.exp(value-soft)
        step = (n*value + (1.-n)*soft - log_z)/slope
        value -= step
        if np.all(np.abs(step) <= 8.*np.finfo(float).eps*(1.+np.abs(value))):
            return value
    return replay._log_excess_output(log_z, n)


def labor(p, P, f, Q):
    """Return (Y-cW, d/dP, d/df, d/dQ) for nine positive level inputs.

    Plant and receiving bills are excluded. At f == star the derivative
    uses the left branch. On the right, its limiting df equals df_left+k*dP.
    """
    P, f, Q = (np.asarray(x, dtype=float) for x in (P, f, Q))
    require(P.shape == f.shape == Q.shape == (BRANCHES,) and
            all(np.isfinite(x).all() and (x > 0.).all() for x in (P, f, Q)),
            'Nine finite positive model prices, receipts and outputs')
    n, h, s, al, k, star = (float(p[name]) for name in ('n', 'h', 's', 'al', 'k', 'star'))
    require(min(n, h, s, al) > 0. and n+s < 1. and min(k, star) >= 0. and
            np.isfinite((n, h, s, al, k, star)).all(),
            'Original CES, labor and receiving domains')
    t0, log_b = (np.asarray(p[name], dtype=float) for name in ('t0', 'resource'))
    require(t0.shape == log_b.shape == (BRANCHES,) and
            np.isfinite(t0).all() and np.isfinite(log_b).all(),
            'Nine finite branch-specific CES scales')

    with np.errstate(over='raise', invalid='raise', under='ignore'):
        v = P+k*np.maximum(f-star, 0.)
        log_f = np.log(f)
        log_R = np.log(v)+log_f-np.log(s)
        log_z = h*(n*t0 - log_b + (1.-n)*log_R - s*log_f)
        # With t = Y/R - 1, z = (1+t)**(1-n) * t**n.
        log_t = _log_ratio_excess(log_z, n)
        soft = np.logaddexp(0., log_t)
        log_w = t0 + np.logaddexp(0., -log_t)/h
        Y = np.exp(log_R+soft)
        log_N = log_R+np.logaddexp(np.log(n), log_t)-log_w
        log_total_labor = np.logaddexp(log_N, np.log(Q)-np.log(al))
        cw = np.exp(log_w-log_total_labor)

        # Elasticities of Y/R, Y-(1-n)R over R, and the wage with respect to z.
        share = np.exp(log_t-soft)
        slope = n+(1.-n)*share
        y_elasticity = share/slope
        wage_decline = np.exp(-soft)/(h*slope)
        other_share = np.exp(log_N-log_total_labor)
        response_R = Y+cw*other_share
        response_z = Y*y_elasticity+cw*(wage_decline+other_share*(wage_decline+y_elasticity/slope))

        dP = (response_R+h*(1.-n)*response_z)/v
        df = (response_R+h*(1.-n-s)*response_z)/f + (f > star)*k*dP
        dQ = cw*np.exp(-np.log(al)-log_total_labor)
        result = Y-cw, dP, df, dQ
    require(all(np.isfinite(x).all() for x in result), 'Finite CES levels and derivatives')
    return result
