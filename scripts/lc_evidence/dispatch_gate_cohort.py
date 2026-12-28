"""#671. Dispatch bands with dated orders, paid custody and advance production.

Amounts use the arm's own parent Q throughout. These are physical necessary
conditions. There is no route, ore, labor supply, finance or price optimization.
"""
from pathlib import Path

import numpy as np

from . import dispatch_gate_bound as gate
from .record import require


FILES = [*gate.FILES, Path(__file__).resolve()]
ARMS = ('D', 'S', 'A', 'A0')
MODES = ('rights', 'exercise', 'booked')
A, E, L, R = gate.SURVIVAL, .25, .25, .09375


def _same(*errors):
    require(all(np.isfinite(e).all() and np.max(np.abs(e)) <= 1.e-10 for e in errors),
            'Same #668 plant, title, production and pickup accounts')


def _orders(z, arm, mode):
    """Recover orders from paid quantities and the two advance reserves."""
    prior, less_old, seller0, free0, plant, less, seller, free = z[:, :8].T
    b, g, picked, flex, q, stock, loss = z[:, 8:].T
    old, held = prior-less_old, plant-less
    c2, c1 = old/R, held/R
    reserve0, reserve = less_old-free0, less-free
    due = (1.-L)*c1+L*c2
    c = (A*reserve/E-L*c1)/(1.-L)
    # The two parts of advance manufacture each account for half the reserve.
    _same(prior-b, plant-stock, loss-(1.-A)*b, g-picked-flex, stock-q-A*b+g,
          A*reserve0-E*due, seller0-free0-.5*reserve0, seller-free-.5*reserve)
    require(min(y.min() for y in (b, stock, picked, flex, q, c1, c2, c)) > 0.
            and min(free0.min(), free.min()) >= -1.e-8, 'Positive signed cohorts and physical levels')
    cap = (1.-E)*(1.-L)*c1 if arm in ('S', 'A') else np.zeros_like(c1)
    original = due-held+A*old
    implied = original-picked
    require((implied >= -1.e-8).all() and (implied <= cap+1.e-8).all(),
            'Implied deferral must respect rights on this arm')
    exercise = np.clip(implied, 0., cap)
    fresh = (1.-E)*due-exercise
    require((fresh > 0.).all() and (q > fresh+reserve).all(),
            'Positive fresh and unassigned production in the submitted arm')

    # Maximizing permitted postponement relaxes both Q and G floors. Reducing
    # the new order relaxes both Q and closing plant stock floors. Thus the
    # same choices (or limits) give the three lower bounds simultaneously.
    allowed = cap if mode == 'rights' else exercise
    reserve_min = reserve if mode == 'booked' else E*L*c1/A
    fresh_min = (1.-E)*due-allowed
    pick_min = original-allowed
    return dict(c1=c1, c2=c2, c=c, cap=cap, exercise=exercise, allowed=allowed,
                held=held, reserve_min=reserve_min, fresh_min=fresh_min, pick_min=pick_min,
                q_floor=fresh_min+reserve_min, stock_floor=held+reserve_min, gate_floor=pick_min)


def bounds(z, truth, arm, mode):
    """Intersect #669 sign and proximity bands with the original order accounts.

    z is a full monthly #668 matrix of 15 columns. rights allows the entire
    one-time right on S and A. exercise fixes the submitted postponement.
    booked additionally fixes the current order. G and Q are strictly above
    their floors because flexible receipt and unassigned production are
    positive. Stock may equal its floor only for booked (zero free inventory).
    Positive Q implies positive production labor Q/al. The #659 residual is
    .75*flex+.25*fresh and is strictly positive under these restrictions.

    q_ok, stock_ok and gate_ok check the floors one at a time on the original
    market bands. feasible applies all three jointly. On feasible rows,
    gate_lo and gate_hi bound total dispatch, lo and hi its change relative
    to the signed arm. fixed allows unchanged dispatch. Prices enter neither
    the set nor these tests.
    """
    require(arm in ARMS and mode in MODES, 'Registered arm and order restriction')
    z = np.asarray(z)
    require(z.ndim == 2 and len(z) > 0, 'One monthly matrix')
    z = gate.bands._finite(z, (len(z), 15), 'All #668 title and dispatch columns')
    truth = gate.bands._finite(truth, (4,), 'One P, Q, stock and basis target')
    b, g = z[:, 8:10].T
    out = _orders(z, arm, mode)
    qmin, smin, gmin = (out[k+'_floor'] for k in ('q', 'stock', 'gate'))
    lower, upper, left, right = gate.bands._log_band(truth[[1, 2]])
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        q0, i0 = np.exp(lower)
        q1, i1 = np.exp(upper)
        s0, s1 = b*i0, b*i1
        uncut_hi = q1+b*(A-i0)
    require(0. < q0 <= q1 < np.inf and (s0 > 0.).all() and (s1 >= s0).all()
            and np.isfinite([s0, s1, uncut_hi]).all(), 'Finite positive Q and stock bands')

    booked = mode == 'booked'
    q_ok = q1 > qmin
    stock_ok = (s1 > smin) | ((s1 == smin) & booked & right[1])
    gate_ok = uncut_hi > gmin
    # Q and I have independent lower endpoints, which enter opposite
    # dispatch corners. On ties both lower endpoint rules must be satisfied.
    qlo = np.maximum(q0, qmin)
    qclosed = (q0 > qmin) & left[0]
    sclosed = ((s0 < smin) | left[1]) & ((s0 > smin) | booked)
    with np.errstate(over='ignore', invalid='ignore'):
        corner = qlo+b*(A-i1)
        hi = np.where(smin > s0, q1+(A*b-smin), uncut_hi)
        lo = np.maximum(corner, gmin)
    require(np.isfinite([corner, lo, hi, hi-g, lo-g]).all(), 'Finite dispatch endpoints')
    lc = (corner > gmin) & qclosed & right[1]
    uc = sclosed & right[0]
    feasible = q_ok & stock_ok & gate_ok & ((lo < hi) | ((lo == hi) & lc & uc))
    fixed = feasible & ((g > lo) | ((g == lo) & lc)) & ((g < hi) | ((g == hi) & uc))
    out.update(q_ok=q_ok, stock_ok=stock_ok, gate_ok=gate_ok, gate_lo=lo, gate_hi=hi,
               lo=lo-g, hi=hi-g, lower_closed=lc, upper_closed=uc, feasible=feasible, fixed=fixed)
    return out
