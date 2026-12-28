"""#685. Production plans, dated order cohorts and dispatch in native model units."""
from pathlib import Path

import numpy as np

from . import dispatch_carry_states as carry
from .record import require


FILES = [*carry.FILES, Path(__file__).resolve()]
FIELDS = ('prev_q', 'q', 'current_plan', 'next_plan', 'c', 'prev_c', 'gate', 'delay',
          'now_batch', 'now_unassigned', 'known_batch', 'later_batch', 'next_unassigned',
          'committed_pickup', 'expected_gate')
same = carry.titles._same


def _forecast(p, producer, following, plan, output):
    """Check the plan FOC before and after normalizing the producer SDF."""
    w = p.beta*(producer[:, None]/following.reshape(-1, 8))**p.gamma[1]
    require(np.isfinite(w).all() and w.min() > 0. and plan.min() > 0.,
            'Positive producer discounts and production plans')
    q = output.reshape(w.shape)
    gap = (w*(plan[:, None]-q)).mean(1)
    weights = w/w.sum(1, keepdims=True)
    require(np.max(np.abs(gap)) <= 1.e-8 and
            np.max(np.abs(plan-(weights*q).sum(1))) <= 1.e-8,
            'Production plan must forecast its own eight successors')
    return weights


def _orders(t, parent, here, following):
    x, z = here
    _, f = following
    m = t.m
    a, e, l, r = m.loss, m.e, m.late, m.pickup_r
    c, prior, plan = z['c'], x[:, 5], z['planned']
    delay = z.get('defer', np.zeros_like(c))
    due = (1.-l)*c+l*prior
    # The deferred lot is still unmade. It returns whole, whereas an old
    # paid lot survives storage and leaves the plant without new production.
    pickup = due-r*c+a*z['held']+delay
    known = (1.-e)*due+delay+e*l*c/a
    later = e*(1.-l)*f['c']/a
    batch = np.repeat(known, 8)+later
    same(z['due_next']-due, z['batch_new']-((1.-e)*z['due']-delay+e*due/a),
         z['q']-z['batch_new']-z['unassigned'], z['gate_out']-z['ds']-z['picked'],
         f['picked']-np.repeat(pickup, 8), f['gate_out']-f['picked']-f['ds'],
         f['batch_new']-batch, f['q']-batch-f['unassigned'],
         f['gate_out']+f['plant_stock']-f['q']-a*np.repeat(z['plant_stock'], 8))
    require(min(known.min(), pickup.min(), later.min()) > 0. and
            min(z['unassigned'].min(), f['unassigned'].min()) >= -1.e-8,
            'Positive contracted quantities and feasible unassigned production')
    weights = _forecast(m.p, z['consumption'][:, 1], f['consumption'][:, 1], plan, f['q'])

    def expected(values):
        return (weights*values.reshape(weights.shape)).sum(1)

    new, free, gate = expected(later), expected(f['unassigned']), expected(f['gate_out'])
    same(expected(f['batch_new'])-known-new, gate-pickup-expected(f['ds']))
    require(np.max(np.abs(plan-known-new-free)) <= 1.e-8,
            'Known production, future bookings and unassigned output must reproduce the plan')
    values = (parent['q'], z['q'], x[:, 17], plan, c, prior, z['gate_out'], delay,
              z['batch_new'], z['unassigned'], known, new, free, pickup, gate)
    return {k: carry.titles._real(y, (len(x),)).copy() for k, y in zip(FIELDS, values, strict=True)}


def extract(t, x, v, j, prob, X, V, U, W, Z, Y):
    """One vector per field and arm, in the target's original 8**j address order.

    The inherited plan uses the original parent information set. Only the
    next plan and dispatch forecast incorporate a surprise or withdrawal.
    """
    paths = carry.levels(t, x, v, j, prob, X, V, U, W, Z, Y, extra=_orders)
    out = {arm: row for arm, (_, _, _, row) in paths.items()}
    for arm, surprise in (('D', 'S'), ('A', 'A0')):
        parent, target, _, row = paths[arm]
        plan = row['current_plan'][::8]
        same(row['current_plan']-np.repeat(plan, 8),
             *(row[k]-out[surprise][k] for k in ('prev_q', 'prev_c', 'current_plan')))
        _forecast(t.m.p, parent['producer'][::8], target['producer'], plan, row['q'])
    return out
