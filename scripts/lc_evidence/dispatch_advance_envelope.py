"""#664. Buyer derivatives one date before an anticipated postponement right.

The target's exercise and its two multipliers are held fixed when taking
partial derivatives of the Lagrangian. Only the right's upper constraint
depends on the order placed today. The target and its repayment date must
be audited separately to establish stationarity of exercise itself.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _real(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real data for every ordered address')
    return a.astype(float, copy=False)


def _peak(*values):
    peaks = [float(np.max(np.abs(a))) for a in values]
    require(np.isfinite(peaks).all(), 'Finite envelope errors')
    return max(peaks)


def _date(m, row, first, older, exercise):
    """Reprice from the booked cohorts and independently reconstruct pickup."""
    p, r, a, l = m.p, m.pickup_r, m.loss, m.late
    shape = first.shape

    def get(k):
        return _real(row[k], shape)

    c, ds, spot, pb, nd = map(get, ('c', 'ds', 'spot', 'pb', 'nd'))
    cons = _real(row['consumption'], (*shape, 4))[:, 2]
    due = (1.-l)*first+l*older
    fresh = (1.-m.e)*due-exercise
    pickup = fresh + m.e*due - r*first + a*r*older
    require(min(u.min() for u in (c, first, older, ds, spot, pb, nd, cons, pickup)) > 0.,
            'Positive orders, inputs, quotes and downstream consumption')
    factor = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*ds**p.alpha_s
    output = factor*pickup**p.alpha_c
    unit = p.alpha_c*pb*output/pickup
    point = spot+m.tau*get('charge')
    advance = point-m.share*get('U')+p.storage_linear
    excess = np.maximum(ds-m.c0.flexible, 0.)
    flex = spot+m.flex_k*excess
    bill = p.storage_linear*r*first+.5*m.flex_k*excess**2
    # Coordinate conversion uses beta, not the consumption-specific SDF.
    shadow = get('shadow_due')+p.beta*a*r*unit/l
    checks = dict(
        advance_clock=_peak(get('due')-due, get('physical_delivery')-ds-due+exercise,
                            np.minimum(fresh, 0.)),
        advance_pickup=_peak(get('held')-r*first, get('held_old')-r*older,
                             get('picked')-pickup, get('gate_out')-ds-pickup),
        advance_prices=_peak(get('point_price')-point, get('advance_price')-advance,
                             get('flex_price')-flex),
        advance_costs=_peak(get('dispatch_bill')-bill, get('ac')-.5*p.adjustment_c*(c-first)**2),
        advance_inputs=_peak(get('yb')-output, p.alpha_s*pb*output/ds-flex),
        advance_shadow=_peak(get('queue_shadow')-shadow))
    return c, cons, unit, point, advance, shadow, pb*factor, checks


def audit(t, x, z, f, raw, scaled):
    """Compare both supplied (n,32) equations against all 16 flat children.

    The two arrays already include the envelope term. Errors measure
    disagreement with the equations, including away from a solution.
    The current node has no exercise or repayment. xi uses quantity units
    divided by qref and both nonnegative multipliers use price units.
    """
    n, m = len(x), t.m
    p, l, a, r = m.p, m.late, m.loss, m.pickup_r
    require(n > 0 and np.array_equal(m.prob, np.full(16, 1./16.))
            and l == m.e == .25 and r == .09375 and 0. < a == p.inventory_survival <= 1.
            and 0. <= m.tau <= 1. and m.flex_k >= 0. and p.storage_linear >= 0.
            and min(p.beta, p.gamma[2], m.c0.spot, m.c0.flexible, m.qref, m.pref) > 0.,
            'Signed two-lot BOTH experiment and original equal probabilities')
    x = _real(x, (n, 27))
    raw, scaled = (_real(v, (n, 32)) for v in (raw, scaled))
    prev = x[:, 5]
    older = (x[:, 19]-(1.-l)*prev)/l
    zero = np.zeros(n)
    c, now, _, _, advance, R, _, errors = _date(m, z, prev, older, zero)
    errors['advance_timing'] = _peak(*(_real(z.get(k, zero), (n,)) for k in ('defer', 'backlog')),
                                     _real(f['backlog'], (16*n,)))

    def flat(k):
        return _real(f[k], (16*n,))

    first, second = np.repeat(c, 16), np.repeat(prev, 16)
    share = (1.-l)*(1.-m.e)
    cap = share*first
    xi = flat('xi')
    move = np.clip(m.qref*xi, 0., cap)
    lower = m.pref*np.maximum(-xi, 0.)
    upper = m.pref*np.maximum(xi-cap/m.qref, 0.)
    errors['advance_projection'] = _peak(flat('defer')-move, flat('mu_upper')-upper,
                                         flat('mu_lower')-lower)
    errors['advance_complement'] = _peak(flat('defer')*flat('mu_lower'),
                                         (cap-flat('defer'))*flat('mu_upper'),
                                         xi-flat('defer')/m.qref-(flat('mu_upper')-flat('mu_lower'))/m.pref)
    nxt, later, unit, point, _, R1, sales, child = _date(m, f, first, second, move)
    errors.update({k:max(v, errors[k]) for k,v in child.items()})
    sdf = p.beta*(np.repeat(now, 16)/later)**p.gamma[2]

    def expect(v):
        return (sdf*v).reshape(n, 16).mean(1)

    shift = a*r/l
    queue = R + m.e*advance/a - expect((1.+shift)*unit-(1.-m.e)*point)
    future_cost = ((r+(1.-l)*shift)*unit+r*p.storage_linear
                   -p.adjustment_c*(nxt-first)-l*R1)
    order = p.adjustment_c*(c-prev)-(1.-l)*R+expect(future_cost)-share*expect(upper)
    errors.update(advance_order_raw=_peak(raw[:, 5]-order),
                  advance_queue_raw=_peak(raw[:, 20]-queue),
                  advance_order_scaled=_peak(scaled[:, 5]-order/m.c0.spot),
                  advance_queue_scaled=_peak(scaled[:, 20]-queue/m.pref))

    # Independent complex steps on price-taking cost less revenue. C and
    # L' are separate coordinates. A change in C at fixed L' displaces the
    # older cohort. Exercise stays fixed even where the cap is attained.
    def derivative(dc, dl):
        h = 1.e-20
        order0 = c + 1j*h*dc
        due1 = (1.-l)*c+l*prev + 1j*h*dl
        cost = (.5*p.adjustment_c*(order0-prev)**2 + m.e*advance*due1/a
                +R*(due1-(1.-l)*order0-l*prev))
        cohort, due = np.repeat(order0, 16), np.repeat(due1, 16)
        old = (due-(1.-l)*cohort)/l
        pickup = due-move-r*cohort+a*r*old
        cost1 = (.5*p.adjustment_c*(nxt-cohort)**2+r*p.storage_linear*cohort
                 +point*((1.-m.e)*due-move)-sales*pickup**p.alpha_c-l*R1*cohort
                 +upper*(move-share*cohort)-lower*move)
        future = (later**(-p.gamma[2])*cost1.imag/h).reshape(n, 16).mean(1)
        return cost.imag/h+p.beta*future/now**(-p.gamma[2])

    errors['advance_partial'] = _peak(derivative(1., 0.)-order, derivative(0., 1.)-queue)
    return errors
