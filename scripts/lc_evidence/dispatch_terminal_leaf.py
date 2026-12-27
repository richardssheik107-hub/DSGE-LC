"""#638. Independent #422 worker-floor audit at a dispatch terminal node only."""
from pathlib import Path

import numpy as np

from . import dispatch_leaf as base
from .record import require


FILES = [*base.FILES, Path(__file__).resolve()]
accounts, production, credit, peak = base.accounts, base.production, base.credit, base.peak
WORKER_KEYS = ('worker_leaf_error', 'worker_leaf_scaled', 'worker_cash', 'worker_absorption',
               'worker_control', 'worker_budget', 'worker_row')


def _worker(m, x, v, y, z, target):
    """Recover the worker's available consumption and the financier's log gap.

    The worker's debt is a face value. Independent cash verification uses
    the dated wage, labor and incoming bond, with no receipt from futures.
    The financier may absorb more than the policy target at the worker floor.
    """
    q, w = y[:, 6], y[:, 3]
    worker, financier = z['consumption'][:, 0], z['consumption'][:, 3]
    face = z['next_bonds'][:, 0]
    floor, unit = m.p.debt_floors[0], m.c0.output
    reference = m.positive_anchor[10]*np.exp(target)
    require(min(q.min(), w.min(), worker.min(), financier.min(), reference.min(), unit) > 0.,
            'Positive worker and financier consumption, prices and normalization')
    room = face-floor
    cash = x[:, 11] + w*z['nw'] - worker
    surplus = cash-q*floor
    absorption = np.log(financier/reference)
    # The submitted residual uses face debt and the log control difference.
    # Reconstruct it from the worker's budget and actual F consumption.
    projection = np.minimum(surplus/q/unit, absorption)
    errors = dict(worker_leaf_error=credit.stock.validity(room, absorption),
                  worker_leaf_scaled=peak(np.minimum(room/unit, absorption)),
                  worker_cash=peak(room-surplus/q),
                  worker_absorption=peak(np.minimum(financier-reference, 0.),
                                         np.minimum(surplus, 0.)),
                  worker_control=peak(worker-y[:, 7], financier-y[:, 10],
                                      q-z['bond_price'], w-z['w'],
                                      absorption-(v[:, 10]-target),
                                      projection-np.minimum(room/unit, v[:, 10]-target)),
                  worker_budget=peak(cash-q*face,
                                     x[:, 11]+z['w']*z['nw']-worker-z['bond_price']*face))
    return projection, errors


def leaf(t, x, v, z):
    """Audit all 32 rows on the submitted dispatch leaf, in both unit systems."""
    m = t.m
    require(t.closure == 'worker' and m.npositive == 24 and t.nu == 32
            and np.array_equal(t.fixed, np.delete(np.arange(26), [3, 4, 7]))
            and list(t.fixed[6:8]) == [9, 10], 'Worker and downstream terminal rows')
    require(x.shape == (len(v), 27) and v.shape == (len(x), 32) and len(x) > 0
            and all(np.isrealobj(u) and np.isfinite(u).all() for u in (x, v)),
            'Finite real dispatch leaf')
    y = m.positive_anchor*np.exp(v[:, :24])
    dual = v[:, 26:]*m.c0.spot
    h = production.target(t, x, y[:, 4])
    target_q = m.positive_anchor[0]*np.exp(h[:, 0])
    target_a = m.positive_anchor[19:22]*np.exp(h[:, 19:22])
    actual = production.marginal(m, x, y, y[:, 0], y[:, 19:22], dual)
    goal = production.marginal(m, x, y, target_q, target_a, np.zeros_like(dual))
    slope = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+slope*y[:, 0])-(goal['mc']+goal['credit']+slope*target_q)
    aerr = actual['entry']-goal['entry']
    delta = v[:, :26]-np.column_stack((h, np.broadcast_to(t.h[:2], (len(x), 2))))
    delta[:, 0] = qerr/m.c0.spot
    delta[:, 19:22] = aerr/m.marginal_scale
    delta[:, 9], errors = credit.terminal(m, z, h[:, 9], accounts.capacity(m, x, z))
    delta[:, 10], worker = _worker(m, x, v, y, z, h[:, 10])
    gap = delta[:, 17].copy()
    delta[:, 17] = np.minimum(gap, z['inv']/m.qref)
    edge, inv = credit.stock.projected(h[:, 17], m.positive_anchor[17], m.qref)

    ledger = accounts.detail(t, x, z)
    clear, resource = base._static(m, x, y, z, ledger)
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix, m.ded*m.mix]
    cells = np.minimum(actual['gap']/slots, dual/m.c0.spot)
    fixed = delta[:, t.fixed]
    reported = np.column_stack((clear, fixed, cells))
    normalized = reported.copy()
    normalized[:, :3] /= np.array([1., m.c0.wage, m.c0.output])
    raw = t.residual(x, v, scaled=False)
    scaled = t.residual(x, v, scaled=True)
    require(raw.shape == scaled.shape == reported.shape == (len(x), 32), 'Complete terminal system')
    errors.update(**worker, worker_row=peak(raw[:, 10]-delta[:, 10], scaled[:, 10]-delta[:, 10]),
                  leaf_inventory=credit.stock.validity(z['inv'], gap),
                  leaf_target=peak(z['inv']-inv, v[:, 17]-np.maximum(h[:, 17], edge)),
                  leaf_holdings=peak(z['h']-t.h), leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:, 9]-delta[:, 9], scaled[:, 9]-delta[:, 9]),
                  leaf_raw=peak(raw, reported), leaf_scaled=peak(scaled, normalized),
                  leaf_match=peak(raw-reported, scaled-normalized),
                  leaf_quantity=peak(qerr), leaf_quantity_scaled=peak(delta[:, 0]),
                  leaf_activity=peak(aerr), leaf_activity_scaled=peak(delta[:, 19:22]),
                  leaf_balance=peak(actual['bill'], goal['bill']),
                  leaf_fee=peak(z['fee']-actual['gross'], z['fee']-m.share*z['U']-actual['net']),
                  leaf_cells=credit.stock.validity(actual['gap'], dual),
                  leaf_resources=peak(resource, clear[:, 2], ledger['acc']))
    return errors
