"""#800. Parent order screen for accepted, physically interchangeable receipts.

The pooled technology changes marginal use only. This is conditional on
the archived contract calendar, charge spreads, spot prices and buyer SDF.
A zero value at zero flexible receipts is a favorable limiting bound, not
a proposed feasible consumption or production decision.
"""
from math import fsum
from pathlib import Path

import numpy as np

from . import dispatch_commit_order as order
from .record import require


FILES = [*order.FILES, Path(__file__).resolve()]
CHECK = 1.e-10


def _support(mask, lower, shape):
    mask = np.asarray(mask)
    bound = order._vector(lower, shape, 'Finite receipt lower bounds in model units')
    require(mask.shape == shape and mask.dtype.kind == 'b' and (bound >= 0.).all(),
            'Boolean interior mask and nonnegative receipt floor')
    return mask | (bound > 0.), bound


def _queue(z, v1, v2, service):
    """Reconstruct queue shadows from E20, then evaluate the original raw E05."""
    late, r, a = z['late'], z['pickup_r'], z['loss']
    k, e, h = z['adjustment_c'], z['advance_share'], z['storage_linear']
    w = z['prob']*z['M_D']
    w1 = z['prob1']*z['M_D1']
    A = 1.+a*r/late
    B = -r-(1.-late)*a*r/late
    advance1 = z['point1']-z['share']*service+h
    q0 = w@(A*v1-(1.-e)*z['point1'])-e/a*z['advance']
    q1 = (w1*(A*v2-(1.-e)*z['point2'])).sum(axis=1)-e/a*advance1
    payoff = late*q1+k*(z['C1']-z['C'])+B*v1-r*h
    return float(k*(z['C']-z['Cprev'])-(1.-late)*q0-w@payoff)


def _minimum(interior, all_zero, tol, savings):
    """Smallest count that can cover the deficit before any feasibility checks."""
    if interior >= -tol:
        return 0
    if all_zero < -tol:
        return 73
    gain = sorted(savings, reverse=True)
    for n in range(1, 72):
        if fsum([interior, tol, *gain[:n]]) >= 0.:
            return n
    return 72


def bounds(z, must1, must2, lower1, lower2):
    """Use one #789 parent. Masks and lower bounds have 8 and 8x8 entries.

    A strictly positive floor forces an interior branch even without a mask.
    The interior, all_zero and resource cases use zero quantity floors.
    The tight case additionally uses the supplied physical lower bounds.
    min_zero counts both dates among all 72 branches without imposing masks;
    73 denotes failure even with every branch released.
    """
    pos1, lo1 = _support(must1, lower1, (8,))
    pos2, lo2 = _support(must2, lower2, (8, 8))
    base = order.identity(z)
    w, w1 = order._weights(z)
    late, a, r = z['late'], z['loss'], z['pickup_r']
    share, star, k = z['share'], z['flex_star'], z['flex_k']
    p1, p2 = z['P1'], z['P2']
    f1, f2 = z['flex1'], z['flex2']
    require(star >= 0. and (f1 > 0.).all() and (f2 > 0.).all(),
            'Original D receipts must be interior on both dates')
    weight1 = (1.-late-r)*w
    weight2 = (late+a*r)*w[:, None]*w1
    charge = late*z['advance_share']/a*share*w

    def urgency(f):
        return z['u']*np.maximum(share*(z['q_point1']+f)-a*z['free_prev1'], 0.)

    def marginal(p, f):
        return p+k*np.maximum(f-star, 0.)

    old1 = order._value(z, f1, '1')
    old2 = order._value(z, f2, '2')
    old_u = urgency(f1)
    errors = [base['error']]

    def evaluate(v1, v2, u1):
        direct = _queue(z, v1, v2, u1)
        changed = (base['xi']-weight1@(v1-old1)-np.sum(weight2*(v2-old2))
                   -charge@(u1-old_u))
        errors.append(float(abs(direct-changed)))
        return direct

    evaluate(old1, old2, old_u)
    pooled = evaluate(marginal(p1, f1), marginal(p2, f2), old_u)
    zero_u = urgency(np.zeros(8))
    interior = evaluate(p1, p2, zero_u)
    all_zero = evaluate(np.zeros(8), np.zeros((8, 8)), zero_u)
    resource = evaluate(np.where(pos1, p1, 0.), np.where(pos2, p2, 0.), zero_u)
    tight = evaluate(np.where(pos1, marginal(p1, lo1), 0.),
                     np.where(pos2, marginal(p2, lo2), 0.), urgency(lo1))

    # A zero can at most save its entire positive-branch price coefficient.
    # No U1 saving is counted twice: the starting bound already uses U1(0).
    savings = np.r_[weight1*p1, (weight2*p2).ravel()]
    free = np.r_[~pos1, (~pos2).ravel()]
    errors.extend([abs(all_zero-interior-fsum(savings)),
                   abs(resource-interior-fsum(savings[free]))])
    require(np.isfinite(errors).all() and max(errors) <= CHECK and
            pooled <= interior+CHECK and interior <= resource+CHECK and
            tight <= resource+CHECK and resource <= all_zero+CHECK,
            'Queue and coefficient order bounds agree, with nested relaxations')
    return dict(xi=base['xi'], tol=base['tol'], pooled=pooled, interior=interior,
                all_zero=all_zero, resource=resource, tight=tight,
                min_zero=_minimum(interior, all_zero, base['tol'], savings),
                available_zero=int(free.sum()), error=float(max(errors)))
