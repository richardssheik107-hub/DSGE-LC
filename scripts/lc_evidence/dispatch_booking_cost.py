"""#703. A one-date cost of deviating from previously booked flexible receipts."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import dispatch_model, live_cap
from .record import require


FILES = list(dict.fromkeys([*dispatch_model.FILES, *live_cap.FILES, Path(__file__).resolve()]))
_MARKER = '_dispatch_booking_active'


def _adapt(m, z, h):
    """Apply the incremental D bill to the completed BOTH allocation once."""
    p = m.p
    gap = z['ds']-h
    marginal = m.u*gap
    cost = .5*m.u*gap**2
    price = z['flex_price']+marginal
    require(np.isfinite(price).all() and (price.real > 0.).all()
            and (z['flex_price'].real > 0.).all(), 'Positive marginal receiving price')

    # pb*yb = flex_price*ds/alpha_s. At fixed controls, ds and the paid
    # pickup do not change. Demand labor scales linearly with revenue, so
    # yb and pb scale with complementary exponents. Unit ratios preserve
    # the original levels exactly wherever booked and actual receipts agree.
    ratio = price/z['flex_price']
    revenue_delta = marginal*z['ds']/p.alpha_s
    hours_delta = p.labor_share*revenue_delta/z['w']
    downstream = ratio**p.labor_share
    relative_price = ratio**(1.-p.labor_share)
    output_scale = downstream*relative_price**p.epsilon
    n0 = z['n0']*output_scale
    labor_delta = hours_delta+(n0-z['n0'])
    worker = z['w']*labor_delta
    buyer = revenue_delta-z['w']*hours_delta-cost
    bond = z['bond_price']
    z['next_bonds'][:, 0] += worker/bond
    z['next_bonds'][:, 2] += buyer/bond
    z['next_bonds'][:, 3] -= (worker+buyer)/bond
    z['raw_bond_sum'] += (worker+buyer)/bond
    shadow_delta = p.beta*m.loss*m.pickup_r/m.late*p.alpha_c*revenue_delta/z['picked']
    z.update(nd=z['nd']+hours_delta, nw=z['nw']+labor_delta, n0=n0,
             yb=z['yb']*downstream, pb=z['pb']*relative_price,
             output=z['output']*output_scale, y0=z['y0']*output_scale,
             queue_shadow=z['queue_shadow']+shadow_delta,
             flex_price=price, dispatch_bill=z['dispatch_bill']+cost,
             booked=h, booking_cost=cost)
    return z


@contextmanager
def installed(t, h):
    """Install for one target batch, with h in physical units, one entry per row.

    Pass the original 27 state columns to t.allocation. The original recovery
    and capacity dispatch run first. dispatch_bill includes booking_cost and
    the old receiving charges. Neither the sales price nor the producer's
    transfers use the additional marginal cost.
    """
    m = t.m
    require(_MARKER not in vars(t), 'Booking costs cannot nest')
    require(t.clock is m and (m.ns, m.nu, t.nu) == (27, 26, 32)
            and 'recover' in vars(m) and 'conditions' in vars(m)
            and m.pickup_r == .5*m.e*(1.-m.late) and m.flex_k == m.u
            and m.title_excluded == 0. and not hasattr(m, 'guard_rho'),
            'Install the original BOTH arm first')
    booked = np.asarray(h)
    require(booked.ndim == 1 and booked.size and booked.dtype.kind in 'fiuc'
            and np.isfinite(booked).all() and (booked.real >= 0.).all(),
            'Finite nonnegative booked quantities')
    source = t.allocation
    previous = vars(t).get('allocation')

    def allocation(x, v):
        require(x.shape == (len(booked), 27) and v.shape == (len(booked), 32),
                'One original state and control per booking')
        # h alone may carry a complex-step perturbation. The bond arrays
        # created by the original recovery must then also be complex.
        dtype = np.result_type(x, v, booked, float)
        z = source(x.astype(dtype, copy=False), v.astype(dtype, copy=False))
        return _adapt(m, z, booked)

    try:
        setattr(t, _MARKER, True)
        t.allocation = allocation
        yield t
    finally:
        if previous is None:
            vars(t).pop('allocation', None)
        else:
            t.allocation = previous
        vars(t).pop(_MARKER, None)
