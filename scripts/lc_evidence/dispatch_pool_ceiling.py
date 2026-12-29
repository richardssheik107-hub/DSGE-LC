"""Lower bound on the parent pooled order residual at the installed limits.

Use the same 8 + 64 branches as #800. Gross flows and free stocks are in
#789 units; both #758 levels divide by the same preceding parent's output.
Each marginal value can take its own most favorable upper endpoint. These
endpoints need not be attainable together.
"""
from pathlib import Path

import numpy as np

from . import dispatch_pool_order as pool
from .record import require

FILES = [*pool.FILES, Path(__file__).resolve()]
CHECK = 1.e-10


def _caps(z, stage, depth):
    """Return installed production and an independent increment from D."""
    suffix, shape = str(depth), (8,)*depth
    unit = float(z['Q'])

    def get(key, routes=False):
        size = shape+(3,) if routes else shape
        return pool.order._vector(stage[key], size, key+' at level '+suffix)*unit

    own, installed = get('own', True), get('installed', True)
    toll = get('toll')
    require((installed >= own-CHECK).all() and (toll >= 0.).all(),
            'Installed self-operated capacity and original toll work')
    for field, key in [('q', 'Q'), ('batch', 'batch'), ('flex', 'flex'), ('free', 'free')]:
        require(np.max(abs(get(field)-z[key+suffix])) <= CHECK,
                'Both dates must use parent output units for '+field)
    cap = toll+installed.sum(axis=-1)
    gain = (installed-own).sum(axis=-1)
    require(np.max(abs(cap-z['Q'+suffix]-gain)) <= CHECK,
            'Original production plus unused slots matches installed bound')
    return cap, gain


def ceiling(z, first, second, floor1):
    """Return two lower bounds to compare with +tol, and check both derivations.

    The first ceiling on second shipments allows zero first receipts. The
    second uses a proven first receipt floor in original units. A zero floor
    always remains zero. V at a zero receipt is at most P, which is the
    interior continuation used for a lower bound on Xi.
    """
    floor = pool.order._vector(floor1, (8,), 'First resource floor')
    require((floor >= 0.).all() and np.isfinite(z['Q']) and z['Q'] > 0.,
            'Nonnegative receipt floors and positive parent output')
    base = pool.order.identity(z)
    q1, gain1 = _caps(z, first, 1)
    q2, gain2 = _caps(z, second, 2)
    a, d, k, star = z['loss'], z['share'], z['flex_k'], z['flex_star']
    require(star >= 0. and np.max(abs(z['free_prev1']-z['free'])) <= CHECK,
            'Original common free stock and nonnegative fee threshold')

    # Use the batch invoiced for current manufacture. Neither paid pickup
    # nor the reserved stock is an additional source of free material.
    raw = a*z['free']+q1-z['batch1']
    other = z['flex1']+z['free1']+gain1
    err1 = float(np.max(abs(raw-other)))
    require(err1 <= CHECK and np.min(raw-z['flex1']) >= -CHECK,
            'First-date free balance and original shipment coverage')
    cap1 = np.maximum.reduce((raw, other, z['flex1']))
    conflicts = int(np.count_nonzero(floor > cap1))
    # Report contradictory floors separately. Relax such a floor down
    # to cap1 rather than infer negative stock or negative second receipts.
    minimum = np.minimum(floor, cap1)

    def value(p, f):
        return p+k*np.maximum(f-star, 0.)

    v1 = value(z['P1'], cap1)
    u1 = z['u']*np.maximum(d*(z['q_point1']+cap1)-a*z['free'], 0.)
    old_u = z['u']*np.maximum(d*(z['q_point1']+z['flex1'])-a*z['free'], 0.)
    old1 = pool.order._value(z, z['flex1'], '1')
    old2 = pool.order._value(z, z['flex2'], '2')
    w, w1 = pool.order._weights(z)
    late, r = z['late'], z['pickup_r']
    delta1 = (1.-late-r)*(v1-old1)+late*z['advance_share']/a*d*(u1-old_u)
    errors = [base['error'], err1]

    def lower(at_least):
        # Maximum carry is cap1 minus the smallest first receipt. The
        # v1 and U1 terms above still allow the *largest* first receipt.
        carry = cap1-at_least
        second_raw = a*carry[:, None]+q2-z['batch2']
        via_d = (z['flex2']+z['free2']+gain2
                 +a*(carry-z['free1'])[:, None])
        errors.append(float(np.max(abs(second_raw-via_d))))
        cap2 = np.maximum(np.maximum(second_raw, via_d), 0.)
        v2 = value(z['P2'], cap2)
        direct = pool._queue(z, v1, v2, u1)
        delta2 = (late+a*r)*(w1*(v2-old2)).sum(axis=1)
        shifted = float(base['xi']-w@(delta1+delta2))
        errors.append(abs(direct-shifted))
        return min(direct, shifted)

    free = lower(np.zeros(8))
    constrained = lower(minimum)
    require(np.isfinite(errors).all() and max(errors) <= CHECK
            and free <= constrained+CHECK, 'Free-flow and order lower bounds reconcile')
    return dict(lower=free, lower_floor=constrained, tol=base['tol'],
                error=float(max(errors)), floor_conflicts=conflicts)
