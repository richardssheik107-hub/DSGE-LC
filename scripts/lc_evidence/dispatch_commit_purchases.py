"""#791. Fixed-order marginal values with both shipment layers free."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_order as order
from .record import require

FILES = [*order.FILES, Path(__file__).resolve()]
K = 4


def lines(z, upper1, upper2):
    """Return unweighted lines for V, original values and positive deduction weights.

    First eight rows refer to children i. Row 8 + 8*i + j refers to grandchild
    (i,j). For changed receipts, subtract coef @ (V - original) and
    service @ (U1 - U1_old) from the original Xi. All levels are in real
    model units. U2 is absent from the eliminated parent purchase condition.
    """
    def join(first, second):
        a = order._vector(first, (8,), 'Eight first-layer levels')
        b = order._vector(second, (8, 8), 'Eight-by-eight second-layer levels')
        return np.concatenate((a, b.ravel(order='C')))

    def levels(key):
        return join(z[key+'1'], z[key+'2'])

    cap = join(upper1, upper2)
    f, p, picked = levels('flex'), levels('P'), levels('picked')
    k, star = z['flex_k'], z['flex_star']
    require((cap >= f).all() and (f >= 0.).all() and (p > 0.).all() and (picked > 0.).all()
            and k >= 0. and star >= 0. and z['alpha_c'] > 0. and z['alpha_s'] > 0.,
            'Positive price and pickup, physical shipment bounds cover original levels')
    scale = (z['alpha_c']/z['alpha_s'])/picked

    def unit(x):
        return scale*(p+k*np.maximum(x-star, 0.))

    # Affine segment, right derivative at the kink, original and cap tangents.
    # Below the kink the last two repeat the kink's right support as in #790.
    at = np.maximum(star, np.column_stack((np.full_like(f, star), f, cap)))
    slope = np.empty((72, K))
    constant = np.zeros_like(slope)
    slope[:, 0] = scale*p
    slope[:, 1:] = scale[:, None]*(p[:, None]+k*(2.*at-star))
    constant[:, 1:] = -scale[:, None]*k*at**2

    late, r, a = z['late'], z['pickup_r'], z['loss']
    e, share = z['advance_share'], z['share']
    require(0. < late < 1. and 0. <= r < 1.-late and 0. < a <= 1.
            and 0. < e < 1. and share >= 0., 'Dated order and pickup fractions')
    w, child = order._weights(z)
    coef = join((1.-late-r)*w, (late+a*r)*w[:, None]*child)
    service = late*e/a*share*w
    result = dict(lo_slope=slope, lo_constant=constant, hi_slope=unit(cap),
                  hi_constant=np.zeros_like(f), coef=coef, original=unit(f)*f, service=service)
    require((coef > 0.).all() and all(np.isfinite(x).all() for x in result.values()),
            'Finite supports and positive order-value weights')
    return result
