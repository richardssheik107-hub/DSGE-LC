"""#712. Physical differences along the same two realized dates."""
from pathlib import Path

import numpy as np

from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_linked_20261228.json'
RULE = read(REG)
FILES = [Path(__file__).resolve(), REG]
TOL, EPS = RULE['tolerance'], RULE['direction']
# Registered #607 BOTH calendar: one month of carry for the paid first lot.
EARLY, LATE, CARRY, SURVIVAL = .25, .25, .09375, .99
LEVELS = ('q', 'orders', 'plan', 'picked', 'flex', 'gate')
FIELDS = (*LEVELS, 'prev_q', 'physical', 'prev_physical', 'free', 'prev_free')


def _column(data, name, shape):
    v = np.asarray(data[name])
    require(v.shape == shape and v.dtype.kind in 'fiu' and np.isfinite(v).all(),
            f'Finite aligned two-date {name}')
    return v.astype(float, copy=False)


def _same(left, right, label):
    require(np.allclose(left, right, atol=TOL, rtol=0.), label)


def _rows(data, shape):
    z = {k: _column(data, k, shape) for k in FIELDS}
    for k in ('q', 'physical', 'free'):
        _same(z[k][:, 0], z['prev_'+k][:, 1], f'Natural two-date {k} carry')
    _same(z['gate'], z['picked']+z['flex'], 'Total pickup accounting')
    change = z['physical']-z['prev_physical']
    _same(change, z['q']-z['gate']-(1.-SURVIVAL)*z['prev_physical'], 'Plant stock-flow balance')

    # Protected plant stock consists of the prepared next due and this
    # period's held paid first lot. Their distinct dates identify each order.
    next_weight = EARLY*(1.-LATE)/SURVIVAL
    old_weight = EARLY*LATE/SURVIVAL+CARRY
    before = (z['physical']-z['free']-next_weight*z['orders'])/old_weight
    older = (z['prev_physical']-z['prev_free']-next_weight*before)/old_weight
    _same(before[:, 1], z['orders'][:, 0], 'Inherited order at the second date')
    _same(older[:, 1], before[:, 0], 'Inherited earlier order at the second date')
    require((before >= -TOL).all() and (older >= -TOL).all(), 'Nonnegative dated order lots')
    if 'held' in data:
        _same(_column(data, 'held', shape), CARRY*before, 'Paid inventory carry')
    recent = (1.-LATE-CARRY)*before
    older = (LATE+SURVIVAL*CARRY)*older
    _same(z['picked'], recent+older, 'Pickup from the two contract dates')

    return dict(**{k: z[k] for k in LEVELS}, execution=z['q']-z['plan'], change=change,
                recent=recent, older=older)


def compare(a, b, d):
    """Pair path rows positionally using D's prior-Q denominator at both dates.

    Each input must already be in its signed native path order. The reported
    reversal mass excludes differences within EPS of zero at either date.
    """
    shape = np.shape(d['prev_q'])
    require(len(shape) == 2 and shape[0] > 0 and shape[1] == 2, 'Nonempty two-date histories')
    den = _column(d, 'prev_q', shape)[:, :1]
    require((den > 0.).all(), 'Positive common original denominator')
    x, y, _ = (_rows(z, shape) for z in (a, b, d))
    report = {}
    for key in x:
        delta = (x[key]-y[key])/den
        require(np.isfinite(delta).all(), f'Finite paired difference for {key}')
        first, second = delta.T
        reverse = ((first > EPS) & (second < -EPS)) | ((first < -EPS) & (second > EPS))
        report[key] = dict(mean0=float(first.mean()), mean1=float(second.mean()),
                           abs0=float(np.abs(first).mean()), abs1=float(np.abs(second).mean()),
                           abs_sum=float(np.abs(first+second).mean()), reverse=float(reverse.mean()))
    return report
