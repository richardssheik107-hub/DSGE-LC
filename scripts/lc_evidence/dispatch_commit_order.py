"""#790. Necessary order condition at one signed #789 parent, in model units.

The first two decision layers obey both queue and order equations. Only
the second successor's pickup value and point price enter the last term.
The charge schedule is held fixed by assumption, not by production bounds.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
TOL = 1.e-8
K = 4


def _vector(x, shape, name):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(), name)
    return a.astype(float, copy=False)


def _weights(z):
    w = _vector(z['prob']*z['M_D'], (8,), 'Downstream pricing mass')
    w1 = _vector(z['prob1']*z['M_D1'], (8, 8), 'Successor downstream pricing mass')
    require((w > 0.).all() and (w1 > 0.).all(), 'Strictly positive downstream weights')
    return w, w1


def _value(z, f, suffix):
    price = z['P'+suffix]
    picked = z['picked'+suffix]
    require((picked > 0.).all() and (price > 0.).all(), 'Positive pickup and real spot')
    marginal = price+z['flex_k']*np.maximum(f-z['flex_star'], 0.)
    return (z['alpha_c']/z['alpha_s'])*marginal*f/picked


def eval_order(z, f1, f2):
    """Eliminate queue shadows without normalizing the two downstream SDFs.

    Only first-date flexible quantities change the advance-price term.
    The present stock carried to that date and all original contracts,
    pickups, spot prices, processing charges and pricing kernels are fixed.
    """
    f1 = _vector(f1, (8,), 'First flexible receipts')
    f2 = _vector(f2, (8, 8), 'Second flexible receipts')
    require((f1 >= 0.).all() and (f2 >= 0.).all(), 'Nonnegative flexible receipts')
    a, e = z['loss'], z['advance_share']
    l, r = z['late'], z['pickup_r']
    d, h, k = z['share'], z['storage_linear'], z['adjustment_c']
    require(0. < l < 1. and 0. <= r < 1.-l and 0. < a <= 1. and 0. < e < 1.
            and min(z['alpha_c'], z['alpha_s']) > 0. and min(d, h, k, z['u'], z['flex_k']) >= 0.,
            'Original D cohort and charge domains')
    w, w1 = _weights(z)
    v1 = _value(z, f1, '1')
    v2 = _value(z, f2, '2')
    urgency = z['u']*np.maximum(d*(z['q_point1']+f1)-a*z['free_prev1'], 0.)
    advance = z['point1']-d*urgency+h
    now = k*(z['C']-z['Cprev'])+(1.-l)*e/a*z['advance']
    first = ((1.-l)*(1.-e)*z['point1']+l*e/a*advance+r*h
             -k*(z['C1']-z['C'])-(1.-l-r)*v1)
    second = l*(1.-e)*z['point2']-(l+a*r)*v2
    xi = float(now+w @ (first+(w1*second).sum(axis=1)))
    require(np.isfinite(xi), 'Finite eliminated order condition')
    return xi


def identity(z):
    """Audit E05 + (1-late) E20 + late E[M_D E20'] on the original receipts."""
    w, _ = _weights(z)
    l = z['late']
    tau5 = TOL*min(1., float(z['spotref']))
    tau20 = TOL*min(1., float(z['pref']))
    e5, e20 = float(z['E05']), float(z['E20'])
    successor = _vector(z['E201'], (8,), 'First-layer raw queue residual')
    require(tau5 > 0. and tau20 > 0. and abs(e5) <= tau5 and
            max(abs(e20), np.max(abs(successor))) <= tau20,
            'Original raw and scaled E05/E20 tolerances separately')
    xi = eval_order(z, z['flex1'], z['flex2'])
    reference = e5+(1.-l)*e20+l*(w @ successor)
    error = float(abs(xi-reference))
    tol = float(tau5+((1.-l)+l*w.sum())*tau20)
    require(error <= 1.e-10 and abs(xi) <= tol, 'Eliminated order identity and tolerance')
    return dict(xi=xi, tol=tol, error=error)


def envelopes(z, s, upper1, upper2):
    """Outer lines for V alone, before multiplication by any Euler coefficient.

    Rows 0:8 are first siblings; 8:16 are the eight children of sibling s.
    On [0,upper] the linear piece supports the convex function from below.
    The other three supports are right tangents at the kink, the original
    quantity (if above the kink), and the upper endpoint (if above the kink).
    Using the right derivative at the kink for repeated rows keeps K fixed.
    The upper chord has zero intercept, including a zero-width interval.
    """
    require(type(s) is not bool and isinstance(s, (int, np.integer)) and 0 <= s < 8,
            'One selected first sibling')
    upper = np.concatenate((_vector(upper1, (8,), 'First physical shipment bounds'),
                            _vector(upper2, (8,), 'Second physical shipment bounds')))

    def both(key):
        return np.concatenate((_vector(z[key+'1'], (8,), key),
                               _vector(z[key+'2'][s], (8,), key)))

    old, p, picked = both('flex'), both('P'), both('picked')
    star, k = z['flex_star'], z['flex_k']
    require((upper >= old).all() and (old >= 0.).all() and (p > 0.).all()
            and (picked > 0.).all() and min(z['alpha_c'], z['alpha_s']) > 0.
            and min(star, k) >= 0., 'Physical bounds cover original quantities')
    scale = (z['alpha_c']/z['alpha_s'])/picked
    anchor = np.maximum(star, np.column_stack((np.full(16, star), old, upper)))
    right = p[:, None]+k*(2.*anchor-star)
    slope = scale[:, None]*np.column_stack((p, right))
    constant = -scale[:, None]*k*np.column_stack((np.zeros(16), anchor**2))
    high = scale*(p+k*np.maximum(upper-star, 0.))
    result = dict(lo_slope=slope, lo_constant=constant,
                  hi_slope=high, hi_constant=np.zeros(16))
    require(slope.shape == constant.shape == (16, K)
            and all(np.isfinite(a).all() for a in result.values()), 'Finite envelope coefficients')
    return result
