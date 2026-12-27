"""Independent marginal checks for contract pickup and flexible inputs."""
from pathlib import Path

import numpy as np

from .record import require

FILES = [Path(__file__).resolve()]


def _real(value, shape):
    value = np.asarray(value)
    require(value.shape == shape and value.dtype.kind in 'fiu' and np.isfinite(value).all(),
            'One finite real value per dispatch node and field')
    return value


def _peak(*errors):
    require(all(np.isfinite(e).all() for e in errors), 'Finite dispatch marginal errors')
    return max(float(np.max(np.abs(e))) for e in errors)


def _terms(m, z, c1, c2):
    """Cohorts entering at their first and second dates. Prices are taken as given."""
    p, a, l, r = m.p, m.loss, m.late, m.pickup_r
    get = lambda k: _real(z[k], c2.shape)
    consumption = _real(z['consumption'], (*c2.shape, 4))[..., 2]
    spot, ds, pb, yb = map(get, ('spot', 'ds', 'pb', 'yb'))
    picked = (1.-l-r)*c1 + (l+a*r)*c2
    require(min(t.min() for t in (picked, ds, consumption, pb, yb)) > 0.,
            'Positive contract, flexible input and downstream marginal values')
    unit = p.alpha_c*pb*yb/picked
    point = spot + m.tau*get('charge')
    advance = point - m.share*get('U') + p.storage_linear
    # Only the conversion from the legacy shadow coordinate uses unconditional beta.
    shadow = get('shadow_due') + p.beta*a*r*unit/l
    extra = np.maximum(ds-m.c0.flexible, 0.)
    price = spot + m.flex_k*extra
    cost = p.storage_linear*r*c1 + .5*m.flex_k*extra**2
    c = get('c')
    errors = dict(
        dispatch_pickup=_peak(get('picked')-picked, get('held')-r*c1, get('held_old')-r*c2,
                              get('due')-((1.-l)*c1+l*c2)),
        dispatch_prices=_peak(get('flex_price')-price, get('point_price')-point,
                              get('advance_price')-advance),
        dispatch_shadow=_peak(get('queue_shadow')-shadow),
        dispatch_costs=_peak(get('dispatch_bill')-cost, get('ac')-.5*p.adjustment_c*(c-c1)**2),
        dispatch_flex=_peak(p.alpha_s*pb*yb/ds-price))
    return c, consumption, unit, point, advance, shadow, errors


def check(m, x, z, f, eq, scaled):
    """Rebuild rows 5 and 20, including off-solution nodes, on all sixteen signs.

    Returned errors measure discrepancies with the supplied rows. Their magnitudes
    do not certify that the supplied dynamic rows are themselves zero.
    """
    n = len(x)
    require(n > 0 and isinstance(scaled, (bool, np.bool_)), 'Nonempty tree and explicit scaling')
    x = _real(x, (n, 27))
    eq = _real(eq, (n, 26))
    p, a, l, r = m.p, m.loss, m.late, m.pickup_r
    require(np.array_equal(m.prob, np.full(16, 1./16.)) and
            0. < a == p.inventory_survival <= 1. and 0. < l < 1. and 0. <= m.e <= 1.
            and 0. <= r <= m.e*(1.-l) and m.flex_k >= 0. and p.storage_linear >= 0.
            and min(m.c0.spot, m.pref, m.c0.flexible, p.beta) > 0.,
            'Original equal-probability kernel, two dates and positive scales')
    c1 = x[:, 5]
    c2 = (x[:, 19]-(1.-l)*c1)/l
    c, cons, _, _, advance, shadow, errors = _terms(m, z, c1, c2)
    next_c, next_cons, unit, point, _, next_shadow, future = _terms(
        m, f, c[:, None], np.broadcast_to(c1[:, None], (n, 16)))
    errors = {key: max(value, future[key]) for key, value in errors.items()}
    discount = p.beta*(cons[:, None]/next_cons)**p.gamma[2]

    # Perturb next due at fixed order. A marginal due unit adds 1/l older orders.
    older = a*r/l
    future_value = unit + older*unit - (1.-m.e)*point
    queue = shadow + m.e*advance/a - np.mean(discount*future_value, axis=1)
    # Perturb the order holding next due fixed. The older cohort then falls.
    displaced = r + (1.-l)*older
    cost = displaced*unit + r*p.storage_linear
    saving = p.adjustment_c*(next_c-c[:, None]) + l*next_shadow
    order = p.adjustment_c*(c-c1) - (1.-l)*shadow + np.mean(discount*(cost-saving), axis=1)
    errors.update(dispatch_order=_peak(eq[:, 5]-order/(m.c0.spot if scaled else 1.)),
                  dispatch_queue=_peak(eq[:, 20]-queue/(m.pref if scaled else 1.)))
    return errors
