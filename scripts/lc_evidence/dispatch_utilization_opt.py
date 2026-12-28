"""#711. Conditional discounted activation costs with fixed tolling."""
from pathlib import Path

import numpy as np

from .record import require


HERE = Path(__file__).resolve().parent
FILES = [Path(__file__).resolve(), HERE/'record.py', HERE/'live_cap_book.py']
TOL = 1.e-8
FIELDS = ('q target toll a prev_a K own_share ded weight slope toll_slope u scale eta chi '
          'future0 future1 lambda_own lambda_toll r0 mu b').split()


def _array(y, key, shape):
    x = np.asarray(y[key])
    require(x.shape == shape and x.dtype.kind in 'fiu', f'Real line values for {key}')
    x = x.astype(float, copy=False)
    require(np.isfinite(x).all(), f'Finite line values for {key}')
    return x


def solve(y):
    """Solve one bounded, strictly convex minimization per line and history.

    Inputs and all output arrays have shape (n, 3). ``ded`` is the dedicated
    share by line. ``derivative`` and ``kkt`` are in objective units;
    ``old_entry`` and ``old_residual`` use the original per-share units.
    Infeasible lines have NaNs in the target optimum fields. Optional
    ``entry`` checks the recorded original current-period marginal.
    """
    shape = np.shape(y['q'])
    require(len(shape) == 2 and shape[0] > 0 and shape[1] == 3, 'Nonempty N by 3 line data')
    z = {key: _array(y, key, shape) for key in FIELDS}
    q, target, toll = (z[key] for key in ('q', 'target', 'toll'))
    a, prev, K = (z[key] for key in ('a', 'prev_a', 'K'))
    own, ded, weight = (z[key] for key in ('own_share', 'ded', 'weight'))
    slope, toll_slope, u = (z[key] for key in ('slope', 'toll_slope', 'u'))
    scale, eta, chi, f0, f1 = (z[key] for key in ('scale', 'eta', 'chi', 'future0', 'future1'))
    r0, mu, b = (z[key] for key in ('r0', 'mu', 'b'))
    positive = (a, K, own, ded, weight, slope, toll_slope, u, scale, r0, mu, b)
    nonnegative = (q, target, toll, prev, chi, f0, f1)
    require(all((v > 0.).all() for v in positive) and all((v >= 0.).all() for v in nonnegative)
            and (eta > 1.).all() and (u <= 1.).all(), 'Positive line parameters and strictly convex cost')
    require(np.allclose(toll_slope, mu*b/r0, rtol=1.e-12, atol=0.), 'Original toll curvature')
    max_own, max_toll = u*own, u*ded
    require((a <= K+TOL).all() and (q <= max_own*a+TOL).all()
            and (toll <= max_toll*a+TOL).all(), 'Feasible original line allocation')

    const = -mu*r0*b/(1.+b)
    linear = own*(const+.5*slope*r0**2) + ded*(const+.5*toll_slope*r0**2)
    own_coeff, toll_coeff = slope/own, toll_slope/ded

    def rates(activity, volume):
        active = activity > 0.
        s = np.divide(volume, activity, where=active, out=np.zeros_like(activity))
        t = np.divide(toll, activity, where=active, out=np.zeros_like(activity))
        return s, t

    def derivative(activity, volume):
        s, t = rates(activity, volume)
        adjustment = (activity-prev)/K + f0*activity-f1
        return linear - .5*(own_coeff*s**2+toll_coeff*t**2) + weight*(
            scale*(activity/K)**(eta-1.) + chi*adjustment)

    def cost(activity, volume):
        s, t = rates(activity, volume)
        adjust = (activity-prev)**2/K + f0*activity**2-2.*f1*activity
        return .5*(own_coeff*volume*s+toll_coeff*toll*t) + linear*activity + weight*(
            scale*K/eta*(activity/K)**eta + .5*chi*adjust)

    dual = u*(own*z['lambda_own']+ded*z['lambda_toll'])/weight
    old_derivative = derivative(a, q)
    old_residual = old_derivative/weight-dual
    old_entry = old_residual-chi*(f0*a-f1)

    # Independent current-period identity from the original expanded bill,
    # including the contribution of each active slot to each cap constraint.
    def entry(volume, share, curvature):
        r = volume/(a*share)
        gap = r-r0
        bill_per_cap = mu*r0/(1.+b)+mu*gap+.5*curvature*gap**2
        return share*(bill_per_cap-r*(mu+curvature*gap))

    original = (entry(q, own, slope)+entry(toll, ded, toll_slope))/weight - dual + (
        scale*(a/K)**(eta-1.)+chi*(a-prev)/K)
    require(np.allclose(old_entry, original, rtol=1.e-11, atol=TOL), 'Original activation marginal identity')
    old_entry_error = old_entry-original
    if 'entry' in y:
        expected = _array(y, 'entry', shape)
        old_entry_error = old_entry-expected
        require(np.allclose(old_entry, expected, rtol=0., atol=TOL), 'Recorded original activation marginal')

    lower = np.maximum(target/max_own, toll/max_toll)
    feasible = (target <= max_own*K) & (toll <= max_toll*K)
    # When a rounded capacity product is attained exactly, division can
    # differ from K by one ulp. Keep the endpoint in the bounded domain.
    lower = np.where(feasible, np.minimum(lower, K), lower)
    dlow, dhigh = derivative(lower, target), derivative(K, target)
    require(np.isfinite(dlow).all() and np.isfinite(dhigh).all(), 'Finite target endpoint derivatives')
    left, right = lower.copy(), K.copy()
    interior = feasible & (lower < K) & (dlow < 0.) & (dhigh > 0.)
    while True:
        mid = left+.5*(right-left)
        moving = interior & (left < mid) & (mid < right)
        if not moving.any():
            break
        negative = derivative(mid, target) < 0.
        left = np.where(moving & negative, mid, left)
        right = np.where(moving & ~negative, mid, right)

    at_left = np.abs(derivative(left, target)) < np.abs(derivative(right, target))
    opt = np.where(interior, np.where(at_left, left, right), np.where(dlow >= 0., lower, K))
    d = derivative(opt, target)
    kkt = np.where(opt == lower, np.maximum(-d, 0.), np.abs(d))
    kkt = np.where(opt == K, np.maximum(d, 0.), kkt)
    kkt = np.where(lower == K, 0., kkt)
    return dict(a_star=np.where(feasible, opt, np.nan), lower=lower, feasible=feasible,
                derivative=np.where(feasible, d, np.nan), kkt=np.where(feasible, kkt, np.nan),
                lower_derivative=dlow, upper_derivative=dhigh,
                old_derivative=old_derivative, old_entry=old_entry, old_residual=old_residual,
                old_entry_error=old_entry_error, linear=linear,
                cost_star=np.where(feasible, cost(opt, target), np.nan), old_cost=cost(a, q))
