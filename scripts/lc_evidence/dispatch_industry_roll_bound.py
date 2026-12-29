"""Necessary two-month spot, basis and same-code repricing bounds.

The financial owner's normalized pricing weights on the second-month
branches are fixed. Conditional on two-sided trading, fixed subsequent
spot payoffs and unchanged normalized financial weights at each child,
both the archived and replacement near quotes lie within 1e-8 of the
same conditional mark. This is an outer bound, not a new allocation.
"""
from decimal import Decimal as D, Inexact, localcontext
from math import inf, nextafter
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
EPS, BAND, TOL = map(D.from_float, (1.e-10, .01, 1.e-8))
ZERO, ONE = D(0), D(1)


def _data(x, shape):
    v = np.asarray(x)
    require(v.shape == shape and v.dtype.kind in 'fiu' and np.isfinite(v).all(),
            'Finite real input with the registered shape')
    return tuple(D.from_float(float(a)) for a in v.flat)


def _market(x):
    """Closure of #662 sign and magnitude, including its flat category."""
    if x > EPS:
        return max(x-BAND, EPS), x+BAND
    if x < -EPS:
        return x-BAND, min(x+BAND, -EPS)
    return -EPS, EPS


def _exp(x, up):
    if not x:
        return ONE
    # Decimal exp is correctly rounded to nearest. Enclose it by the two
    # adjacent numbers. All additions and products outside here are exact.
    with localcontext() as ctx:
        ctx.prec = 42
        ctx.traps[Inexact] = False
        v = x.exp()
        return v.next_plus() if up else v.next_minus()


def _float(x, up):
    y = float(x)
    if (D.from_float(y) < x if up else D.from_float(y) > x):
        return nextafter(y, inf if up else -inf)
    return y


def _move(lo, hi, others_lo, others_hi, w, total, low, high, open_min):
    """x=F2_t occurs in both numerator and denominator, never separately.

    The attainable positive (x,H1) set is convex. It intersects the ratio
    band iff its ratio range reaches both sides. Cross multiply using the
    original total probability mass. H1 may differ from its mark by TOL.
    """
    if lo > hi or hi <= 0:
        return False
    # Reach x/H1 <= high with the largest possible denominator. If its
    # linear slope is negative this condition holds for every positive x.
    if total*lo > high*(w*lo+others_hi+total*TOL):
        return False
    # Reach x/H1 >= low with the smallest denominator. Either endpoint
    # may be best, in particular if almost all the mass is on t.
    def surplus(x):
        return total*x-low*(w*x+others_lo-total*TOL)
    right, left = surplus(hi), surplus(lo)
    if max(right, left) > 0:
        return True
    # A tight lower-return equality cannot witness feasibility if it
    # needs any unrealized quote to be exactly zero. The outer exclusion
    # test may still retain this boundary.
    return not open_min and (right == 0 or (lo > 0 and left == 0))


def bounds(opening, spot, basis, move, forward, weights, t, *, p2=None):
    """Price-only relaxation at one address, in real model units.

    opening is P0. spot contains two observed log changes, basis the
    second log premium, move the observed real log(F2_t/H1). The latter
    gets a magnitude band only. forward holds the eight old F2 levels,
    weights their positive first-date financial masses, t the realized
    child. Optional p2 fixes its second spot level (no new choice of P0).

    Boolean fields mean not excluded, with the shared P1 condition in
    all three tests. lower/upper bracket the minimum joint radius d for
    independent boxes [F2_i exp(-d)-2*TOL, F2_i exp(d)+2*TOL] on the
    positive domain. None denotes no finite certificate on that side.
    No coordinate of a saved witness is silently treated as a new solve.
    """
    require(isinstance(t, (int, np.integer)) and not isinstance(t, (bool, np.bool_))
            and 0 <= t < 8, 'One realized index from zero to seven')
    p0, b, r = (_data(v, ())[0] for v in (opening, basis, move))
    g1, g2 = _data(spot, (2,))
    f, w = (_data(v, (8,)) for v in (forward, weights))
    fixed = None if p2 is None else _data(p2, ())[0]
    require(min(p0, *f, *w) > 0 and (fixed is None or fixed > 0),
            'Positive prices and pricing weights')
    with localcontext() as ctx:
        ctx.prec = 4096
        ctx.traps[Inexact] = True
        total = sum(w)
        rest = [i for i in range(8) if i != t]
        first, second = _market(g1), _market(g2)
        bl, bh = _market(b)

        def window(outer):
            # P1 occurs with opposite signs in the two increments. Every
            # value in the summed interval has a common intermediate P1.
            l = p0*_exp(first[0]+second[0], not outer)
            h = p0*_exp(first[1]+second[1], outer)
            ok = fixed is None or l <= fixed <= h
            lower = (l if fixed is None else fixed)*_exp(bl, not outer)
            upper = (h if fixed is None else fixed)*_exp(bh, outer)
            return (ok, lower, upper, _exp(r-BAND, not outer), _exp(r+BAND, outer), l, h)

        wide, narrow = window(True), window(False)

        def test(radius, outer):
            ok, bmin, bmax, low, high, _, _ = wide if outer else narrow
            if not ok:
                return False, False, False
            down = _exp(-radius, not outer)
            up = _exp(radius, outer)
            l = [max(ZERO, x*down-2*TOL) for x in f]
            h = [x*up+2*TOL for x in f]
            terms = (sum(w[i]*l[i] for i in rest), sum(w[i]*h[i] for i in rest),
                     w[t], total, low, high, not outer and any(l[i] == 0 for i in rest))
            left, right = max(bmin, l[t]), min(bmax, h[t])
            return (left <= right, _move(l[t], h[t], *terms),
                    _move(left, right, *terms))

        a, m, joint = test(ZERO, True)
        result = dict(basis=a, move=m, joint=joint, lower=0., upper=None,
                      p2_lo=_float(wide[-2], False), p2_hi=_float(wide[-1], True),
                      spot_ok=wide[0])
        if not wide[0] or not narrow[0]:
            return result
        if test(ZERO, False)[2]:
            result['upper'] = 0.
            return result
        # Even as d increases indefinitely, other prices must be positive.
        # If the lower return threshold already requires zero or negative
        # remaining mass at both basis endpoints, no finite box works.
        if max(total*x-wide[3]*(w[t]*x-total*TOL) for x in wide[1:3]) <= 0:
            return result
        lo, hi = 0., 1.
        while not test(D.from_float(hi), False)[2]:
            if not test(D.from_float(hi), True)[2]:
                lo = hi
            if hi >= 2048.:
                result['lower'] = lo
                return result
            hi *= 2.
        # Keep the rejected side for the lower bound and the witnessed
        # side for the upper. Never classify unresolved rounding as failure.
        while hi-lo > 1.e-11:
            mid = (lo+hi)/2
            d = D.from_float(mid)
            if not test(d, True)[2]:
                lo = mid
            elif test(d, False)[2]:
                hi = mid
            else:
                break
        result.update(lower=lo, upper=hi)
        return result
