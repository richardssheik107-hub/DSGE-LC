"""Independent seller stock floor for a fixed schedule of customer orders.

The buffer is a claim inside inv. Neither today's prepaid stock nor a new
invoice enters the seller's inventory Euler derivative when orders are fixed.
"""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]


def _peak(*rows):
    peaks = [float(np.max(np.abs(row))) for row in rows]
    require(np.isfinite(peaks).all(), 'Finite seller-floor errors')
    return max(peaks)


def assess(m, x, z, delta):
    """Return normalized and original-unit KKT rows, errors and quantity slack.

    Supply the unprojected marginal price G as delta. Merge the returned stock
    key in place of the old zero-floor validity test before aggregating maxima.
    """
    n = len(x)
    require(n > 0 and x.shape == (n, 27) and x.dtype.kind in 'fiu'
            and np.isfinite(x).all(), 'Original finite seller states')
    def vector(row):
        v = np.asarray(row)
        require(v.shape == (n,) and v.dtype.kind in 'fiu' and np.isfinite(v).all(),
                'One finite real value per seller node')
        return v.astype(float, copy=False)

    I, C, due, client, earmarked, physical = (vector(z[k]) for k in
        ('inv', 'c', 'due_next', 'client', 'earmarked', 'physical'))
    G = vector(delta)
    rho, tau, e, late, a = m.guard_rho, m.tau, m.e, m.late, m.loss
    qref, pref = m.qref, m.pref
    require(np.isfinite([rho, tau, e, late, a, qref, pref]).all()
            and all(0. <= r <= 1. for r in (rho, tau, e, late))
            and 0. < a <= 1. and min(qref, pref) > 0., 'Shares, survival and row units')
    scheduled = (1.-late)*C + late*x[:, 5]
    require(min(C.min(), x[:, 5].min(), scheduled.min()) > 0., 'Positive contracted cohorts')
    B = rho*(1.-tau)*(1.-e)*scheduled/a
    slack = I-B
    q, g = slack/qref, G/pref
    normalized = np.minimum(q, g)
    raw = np.where(q < g, slack, G)

    # Check nesting on the common dimensionless scale. The old raw value
    # can be either a quantity or a price. Never divide it blindly by pref.
    old_stock = I/qref
    old_normalized = np.minimum(old_stock, g)
    old_raw = np.where(old_stock < g, I, G)
    nested_raw = np.where(q < old_normalized, slack, old_raw)

    # At the delivery date the two prepaid components survive first. Of
    # the balance only the seller's own part is subject to the floor.
    prepaid = a*(earmarked+client)
    customer_late = tau*(1.-e)*due
    seller_late = due-prepaid-customer_late
    covered = a*B
    errors = dict(
        stock=_peak(np.minimum(slack, 0.), np.minimum(G, 0.), np.minimum(slack, G), slack*G),
        guard_schedule=_peak(due-scheduled),
        guard_share=_peak(covered-rho*seller_late),
        guard_prepaid=_peak(a*earmarked-(1.-tau)*e*due, a*client-tau*e*due),
        guard_partition=_peak(np.minimum(seller_late-covered, 0.), np.minimum(covered, 0.),
                              physical-(slack+B+earmarked+client)),
        guard_projection=_peak(normalized-np.minimum(old_normalized, q), raw-nested_raw))
    require(np.isfinite(normalized).all() and np.isfinite(raw).all(), 'Finite seller KKT rows')
    return normalized, raw, errors, slack
