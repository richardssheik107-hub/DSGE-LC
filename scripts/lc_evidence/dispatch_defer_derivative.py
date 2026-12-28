"""Two-date, price-taking audit of a one-time right to postpone unmade units.

The buyer pays the point quote at actual manufacture. The signed derivative
is of cost less benefit with respect to the postponed quantity at the root.
The second date must restore the entire amount in every successor.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _real(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'One finite real observation at every address')
    return a.astype(float, copy=False)


def _peak(*values):
    peaks = [float(np.max(np.abs(v))) for v in values]
    require(np.isfinite(peaks).all(), 'Finite errors in the two-date audit')
    return max(peaks)


def _amount(value, layout):
    a = np.asarray(value)
    if a.ndim == 0:
        a = np.broadcast_to(a, layout)
    return _real(a, layout)


def _bounds(m, x, z, G):
    n = len(x)
    require(n > 0, 'At least one root')
    x = _real(x, (n, 27))
    cap = (1.-m.e)*(1.-m.late)*x[:, 5]
    require(np.isfinite(cap).all() and cap.min() > 0., 'Positive unmade first lot')
    return _amount(z['defer'], (n,)), cap, _real(G, (n,))


def faces(m, x, z, G, tol=1.e-8):
    """Quantity face masks for reporting. Check feasibility and the KKT errors separately."""
    move, cap, _ = _bounds(m, x, z, G)
    require(np.isfinite(tol) and tol >= 0. and (cap > 2.*tol).all(),
            'Distinct quantity faces required for reporting')
    lower, upper = move <= tol, cap-move <= tol
    return dict(lower=lower, interior=~(lower | upper), upper=upper)


def _kkt(m, x, z, G):
    move, cap, g = _bounds(m, x, z, G)
    room = cap-move
    # The lower and upper multipliers have opposite signs. Test each
    # independently before checking the projection in common units.
    lower = np.maximum(g, 0.)
    upper = np.maximum(-g, 0.)
    q, hi, price = move/m.qref, cap/m.qref, g/m.pref
    projection = q-np.clip(q-price, 0., hi)
    return dict(defer_box=_peak(np.minimum(move, 0.), np.minimum(room, 0.)),
                defer_lower=_peak(np.minimum(move, lower), move*lower),
                defer_upper=_peak(np.minimum(room, upper), room*upper),
                defer_kkt=_peak(np.maximum(move-cap, np.minimum(move, g))),
                defer_kkt_scaled=_peak(projection))


def _date(m, values, layout, c1, c2, carried, move):
    """Rebuild the pickup from original orders, keeping paid and unmade lots apart."""
    p = m.p
    shape = c1.shape

    def get(key):
        read = _amount if key in ('defer', 'backlog') else _real
        return read(values[key], layout).reshape(shape)

    consumption = _real(values['consumption'], (*layout, 4)).reshape(*shape, 4)[..., 2]
    L = (1.-m.late)*c1+m.late*c2
    held, old = m.pickup_r*c1, m.pickup_r*c2
    fresh = (1.-m.e)*L+carried-move
    picked = fresh+m.e*L-held+m.loss*old
    spot, ds, nd, pb, yb = map(get, ('spot', 'ds', 'nd', 'pb', 'yb'))
    require(min(a.min() for a in (c1, c2, consumption, ds, nd, pb, yb, picked,
                                  get('picked'), spot)) > 0., 'Interior consumption and inputs')
    point = spot+m.tau*get('charge')
    flex = spot+m.flex_k*np.maximum(ds-m.c0.flexible, 0.)
    g = p.alpha_c*pb*yb/get('picked')-get('point_price')
    # Hold prices, labor and all unrelated controls fixed. Differentiate a
    # marginal unit of manufacture, either alone or replacing a flexible unit.
    # The positive-part square is C1 even at the flexible threshold.
    h = 1.e-20
    factor = p.ab*p.fixed_factor**p.phi*nd**p.labor_share

    def derivative(replace):
        s = ds-1j*h*replace
        output = factor*s**p.alpha_s*(picked+1j*h)**p.alpha_c
        excess = np.where(ds > m.c0.flexible, s-m.c0.flexible, 0.)
        net = pb*output-spot*s-point*(fresh+1j*h)-.5*m.flex_k*excess**2
        return net.imag/h

    alone, joint = derivative(0.), derivative(1.)
    errors = dict(
        defer_clock=_peak(get('due')-L),
        defer_reversal=_peak(get('backlog')-carried, get('defer')-move),
        defer_cohort=_peak(get('held')-held, get('held_old')-old, get('picked')-picked,
                           np.minimum(fresh, 0.)),
        defer_price=_peak(get('point_price')-point, get('flex_price')-flex),
        defer_technology=_peak(yb-factor*ds**p.alpha_s*picked**p.alpha_c),
        defer_flex=_peak(p.alpha_s*pb*yb/ds-flex),
        defer_partial=_peak(g-alone, joint-alone))
    return g, joint, consumption, errors


def audit(t, x, z, f):
    """Return (G, peak errors) for signed roots and their 8 or 16 ordered children.

    The children may be flat or parent-major. G = g_now - E_D[g_next]
    in original price units. At zero, interior and cap it must respectively
    be nonnegative, zero and nonpositive. All returned errors are nonnegative.
    """
    n, m = len(x), t.m
    require(n > 0, 'Nonempty signed roots')
    x = _real(x, (n, 27))
    p = m.p
    require(0. < m.late < 1. and 0. <= m.e < 1. and 0. < m.loss == p.inventory_survival <= 1.
            and 0. <= m.pickup_r <= m.e*(1.-m.late) and 0. <= m.tau <= 1.
            and m.flex_k >= 0. and min(p.beta, p.gamma[2], m.qref, m.pref, m.c0.flexible) > 0.,
            'Contract shares, survival, discounting and units')
    layout = np.shape(f['due'])
    count = np.size(f['due'])//n
    require(count in (8, 16) and layout in ((n, count), (n*count,)),
            'Full original eight or sixteen successors per root')
    weights = _real(t.prob if count == 8 else m.prob, (count,))
    require(np.array_equal(weights, np.full(count, 1./count)), 'Original equal probabilities')
    current = _real(z['c'], (n,))
    move = _amount(z['defer'], (n,))
    c1 = x[:, 5]
    c2 = (x[:, 19]-(1.-m.late)*c1)/m.late
    g, partial, now, errors = _date(m, z, (n,), c1, c2, np.zeros(n), move)

    def repeat(a):
        return np.broadcast_to(a[:, None], (n, count))

    next_g, next_partial, later, next_errors = _date(
        m, f, layout, repeat(current), repeat(c1), repeat(move), np.zeros((n, count)))
    for key, value in next_errors.items():
        errors[key] = max(errors[key], value)
    sdf = p.beta*(now[:, None]/later)**p.gamma[2]
    G = g-(sdf*next_g)@weights
    # Independently weight the successor derivatives in consumption utility units.
    independent = partial-p.beta*(later**(-p.gamma[2])*next_partial).mean(1)/now**(-p.gamma[2])
    errors['defer_derivative'] = _peak(G-independent)
    errors.update(_kkt(m, x, z, G))
    return G, errors
