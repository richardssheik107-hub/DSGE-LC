"""#711. Route-level activation cost differences at fixed continuation choices."""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _real(value, shapes):
    x = np.asarray(value)
    require(x.shape in shapes and x.dtype.kind in 'fiu' and np.isfinite(x).all(),
            'Finite quantities with the stated history and route axes')
    return x.astype(float, copy=False)


def _power_gap(change, eta):
    """(1+change)**eta - 1 - eta*change, retaining second-order small moves."""
    near = abs(change)*eta < .001
    gap = np.empty_like(change)
    s = change[near]
    term = .5*eta*(eta-1.)*s**2
    gap[near] = term
    for j in range(3, 7):
        term = term*((eta-j+1.)/j)*s
        gap[near] += term
    far = change[~near]
    gap[~near] = (1.+far)**eta-1.-eta*far
    return gap


def parts(y, star):
    """Decompose F(target,star)-F(q,a)-(old own MC + own dual)*(target-q).

    F includes both processing bills and weighted operating and adjustment
    costs. Material cost linear in volume cancels against its tangent. The
    fixed future activation square cancels from the two dated values of F.
    The original entry is the current, share-normalized marginal condition
    including both capacity multipliers, before future adjustment. Neither
    feasibility nor zero residuals are assumed for the decomposition.
    """
    require(isinstance(y, dict) and np.ndim(y['q']) == 2 and len(y['q']) > 0,
            'Nonempty route panel')
    n = len(y['q'])
    shape = (n, 3)

    def field(key):
        return _real(y[key], (shape,))

    def route(key):
        return _real(y[key], ((3,), (1, 3), shape))

    def column(key):
        return _real(y[key], ((n,), (n, 1))).reshape(n, 1)

    def scalar(key):
        return float(_real(y[key], ((),)))

    q, target, toll, a, previous = map(field, ('q', 'target', 'toll', 'a', 'prev_a'))
    lam, psi, entry, future1 = map(field, ('lambda_own', 'lambda_toll', 'entry', 'future1'))
    star = _real(star, (shape,))
    K, future0 = map(column, ('K', 'future0'))
    own, ded, weight, slope = map(route, ('own_share', 'ded', 'weight', 'slope'))
    u, scale, eta, chi, r0, mu, b, ts = map(
        scalar, ('u', 'scale', 'eta', 'chi', 'r0', 'mu', 'b', 'toll_slope'))
    require(min(v.min() for v in (K, a, star, own, ded, weight, slope)) > 0.
            and min(u, r0, mu, b, ts) > 0. and eta > 1.
            and min(scale, chi, future0.min(), q.min(), target.min(), toll.min()) >= 0.,
            'Positive divisors and convex costs')
    require(np.allclose(weight, own+ded, atol=1.e-12, rtol=0.)
            and np.isclose(ts, mu*b/r0, atol=1.e-12, rtol=1.e-12),
            'Original own and dedicated shares and toll slope')

    def cell(volume, capacity, curvature):
        gap = volume/capacity-r0
        marginal = mu+curvature*gap
        bill = capacity*(mu*r0/(1.+b)+mu*gap+.5*curvature*gap**2)
        return bill, marginal, (bill-volume*marginal)/capacity

    # Rebuild the original entry independently, including its share units.
    before, mc, own_entry = cell(q, a*own, slope)
    booked, _, toll_entry = cell(toll, a*ded, ts)
    operating = scale*K*(a/K)**eta/eta
    rebuilt = ((own*own_entry+ded*toll_entry-u*(own*lam+ded*psi))/weight
               +eta*operating/a+chi*(a-previous)/K)
    require(np.allclose(entry, rebuilt, rtol=1.e-11, atol=1.e-10),
            'Original activation entry differs from direct processing and line costs')

    da, dq = star-a, target-q
    out = dict(
        own=.5*slope*own*star*(target/(own*star)-q/(own*a))**2,
        toll=.5*ts*ded*star*(toll/(ded*star)-toll/(ded*a))**2,
        operating=weight*operating*_power_gap(da/a, eta),
        current=.5*weight*chi*da**2/K,
        future=.5*weight*chi*future0*da**2,
        rents=lam*(u*own*da-dq)+psi*u*ded*da,
        residual=weight*(entry+chi*(a*future0-future1))*da)
    out['total'] = sum(out.values())

    # Independent check by evaluating the two primitive costs at their levels.
    def lines(active):
        op = scale*K*(active/K)**eta/eta
        now = (active-previous)**2/K
        later = active**2*future0-2.*active*future1
        return weight*(op+.5*chi*(now+later))

    old_cost = before+booked+lines(a)
    new_cost = cell(target, star*own, slope)[0]+cell(toll, star*ded, ts)[0]+lines(star)
    direct = new_cost-old_cost-(mc+lam)*dq
    require(all(t.shape == shape and np.isfinite(t).all() for t in (*out.values(), direct))
            and np.allclose(out['total'], direct, rtol=1.e-10, atol=1.e-10),
            'Route cost decomposition must match the original nonlinear bills')
    return out
