"""#796. Replay one first-month seller and purchase order at changed prices."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_children as children
from .record import require


FILES = [*children.FILES, Path(__file__).resolve()]
TOL = 1.e-8


def _level(x, shape, name):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(), name)
    return float(a) if shape == () else a.astype(float, copy=False)


def replay(z, s, p1, p2, f1, f2, I, J):
    """First child s and its eight direct successors, in #789 model units.

    I and J are ending free inventory levels. Keep the actual quoted spot
    levels, receipts and stocks supplied by the caller without clipping.
    Physical admissibility and seller complementarity are separate checks.
    At zero stock only the lower bound on the seller gradient is required.

    Original contracts, gross processing spreads, pickup and pricing kernels
    stay fixed. At the following (possibly terminal) date, spot and physical
    flows are unchanged. The previous inventory change survives into ending
    stock there. No fixed terminal control vector or new solve is assumed.
    """
    require(isinstance(s, (int, np.integer)) and not isinstance(s, (bool, np.bool_))
            and 0 <= s < 8, 'A single first-month sibling')
    p1, f1, I = (_level(x, (), 'Scalar first-month level') for x in (p1, f1, I))
    p2, f2, J = (_level(x, (8,), 'Eight second-month levels') for x in (p2, f2, J))
    terms = children.changes(z)
    a, d, u = z['loss'], z['share'], z['u']
    late, r, e = z['late'], z['pickup_r'], z['advance_share']
    k, b, h = z['k_stock'], z['storage_quadratic'], z['storage_linear']
    require(min(u, k, b, h, z['flex_k'], z['flex_star']) >= 0.
            and min(z['alpha_c'], z['alpha_s']) > 0., 'Service and use parameters')

    def first(key):
        return _level(z[key+'1'][s], (), key+'1')

    def second(key):
        return _level(z[key+'2'][s], (8,), key+'2')

    prob = _level(z['prob1'][s], (8,), 'Conditional probabilities')
    owner = prob*_level(z['M_I1'][s], (8,), 'Producer SDF')
    buyer = prob*_level(z['M_D1'][s], (8,), 'Buyer SDF')
    picked = second('picked')
    require((owner > 0.).all() and (picked > 0.).all(), 'Positive owner mass and pickups')
    opening = first('free_prev')
    U1 = u*max(d*(first('q_point')+f1)-a*opening, 0.)
    U2 = u*np.maximum(d*(second('q_point')+f2)-a*I, 0.)

    # Raw E18, using the physical branch probabilities and the unnormalized
    # producer SDF. Neither the forward quote nor a normalized mean enters.
    holding = p1-d*U1+h+b*I+k*(I-opening)
    payoff = a*(p2+(1.-d)*U2)+k*(J-I)
    g = float(holding-owner@payoff)

    def value(price, receipt):
        marginal = price+z['flex_k']*np.maximum(receipt-z['flex_star'], 0.)
        return z['alpha_c']/z['alpha_s']*marginal*receipt/picked

    V2 = value(p2, f2)
    dv = V2-value(second('P'), second('flex'))
    du1, du2 = U1-first('U'), U2-second('U')
    dp1, dp2 = p1-first('P'), p2-second('P')
    # At fixed charge, the point price moves one-for-one with spot.
    # The advance also moves with urgency. Preserve both raw E20 errors
    # for the reconstruction; their allowed changes enter H_tol.
    da1, da2 = dp1-d*du1, dp2-d*du2
    A = 1.+a*r/late
    B = -r-(1.-late)*a*r/late
    dr1 = buyer@(A*dv-(1.-e)*dp2)-e/a*da1
    dr2 = -e/a*da2
    updated5 = first('E05')-(1.-late)*dr1-buyer@(late*dr2+B*dv)
    H = float(updated5+(1.-late)*first('E20'))

    # Independent reduction to #792 signed changes plus the two direct
    # price terms. The V2 change above already includes the price-flow product.
    pieces = np.array([terms['constant'][s], terms['U1'][s]*du1,
                       terms['U2'][s]@du2, terms['V2'][s]@dv,
                       (1.-late)*e/a*dp1,
                       ((1.-late)*(1.-e)+late*e/a)*(buyer@dp2)])
    require(np.isfinite([g, H, U1]).all() and np.isfinite(U2).all() and np.isfinite(V2).all()
            and np.isfinite(pieces).all() and abs(H-pieces.sum()) <= 1.e-10,
            'Raw queue changes and reduced order formula agree')
    return dict(g=g, H=H, g_tol=float(TOL*min(1., z['pref'])), H_tol=float(terms['tol'][s]),
                U1=float(U1), U2=U2, V2=V2)
