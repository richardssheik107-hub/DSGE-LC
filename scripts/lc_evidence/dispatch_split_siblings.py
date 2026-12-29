"""#785. Matching demand siblings in two accepted, fully signed cohorts.

The caller verifies A/B, the calendar and address order before invoking this
diagnostic. A crossed price response is an accounting contrast only. It does
not satisfy a new equilibrium or define an additional acceptance test.
"""
from math import fsum
from pathlib import Path

import numpy as np

from . import dispatch_buffer_metrics as metrics, dispatch_split_audit as audit
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_split_demand_20261229.json'
FILES = list(dict.fromkeys([*metrics.FILES, *audit.FILES, REG, Path(__file__).resolve()]))
SHAPE = (6, 64, 28)
EPS = 1.e-8
TOL = 1.e-10


def _arms(data):
    """Last column is the current forward in the units of E[P'] - F."""
    require(isinstance(data, np.ndarray) and data.shape == SHAPE and
            data.dtype.kind == 'f' and data.dtype.itemsize >= 8 and np.isfinite(data).all(),
            'Six complete months, eight parents, eight children and 28 finite columns')
    values = data.reshape(6, 8, 8, 28)

    def field(key):
        return values[..., metrics.INDEX[key]]

    r, b = field('spot'), field('basis')
    f, premium = values[..., -1], field('premium')
    mu = f+premium
    require(np.isfinite(mu).all() and (f > 0.).all() and (mu > 0.).all(),
            'Current real forward and arithmetic expected successor price must be positive')
    log_f, log_mu = np.log(f), np.log(mu)
    log_p = log_f-b
    w = np.log1p(premium/f)
    for common in (log_p-r, field('plan'), field('prior_basis')):
        require(np.max(np.ptp(common, axis=2)) <= TOL,
                'All eight siblings inherit one parent price, plan and prior basis')

    def delta(a):
        return a[:, :, 4:]-a[:, :, :4]

    def centered(a):
        # #781 uses one all-address mean per month, not a separate mean per parent.
        means = [fsum(row.ravel())/64 for row in a]
        return a-np.asarray(means)[:, None, None]

    dp, db, dm, dw = map(delta, (r, b, log_mu, w))
    errors = np.maximum(abs(delta(log_p)-dp), abs(db-(dm-dp-dw)))
    require(np.max(errors) <= TOL, 'Same-parent growth and exact log spread decomposition')
    pp = (centered(r) > 0.) & (centered(b) > 0.)
    return pp, db, dp, dm, dw, errors


def _summary(old, new, mask):
    before, db0, dp0, _, dw0, err0 = (a[mask] for a in old)
    after, db1, _, dm1, _, err1 = (a[mask] for a in new)
    gained = after & ~before
    high = gained[:, :, 4:]
    turn = high & (db0 <= 0.) & (db1 > 0.)
    # Use only the new expectation response, holding the original spot
    # and log pricing wedge responses fixed within the original sibling pair.
    crossed = dm1-dp0-dw0
    enough = turn & (crossed > EPS)
    nonpositive = turn & (crossed <= 0.)
    uncertain = turn & (crossed > 0.) & (crossed <= EPS)

    def count(a):
        return int(np.count_nonzero(a))

    def months(a):
        return count(np.any(a, axis=(1, 2)))

    require(count(turn) == count(enough)+count(nonpositive)+count(uncertain),
            'Partition of the demand-sign turns')
    return dict(pairs=int(turn.size), old_pp=count(before), new_pp=count(after),
                gained=count(gained), gained_high=count(high), turn=count(turn),
                sufficient=count(enough), nonpositive=count(nonpositive),
                uncertain=count(uncertain),
                max_T_bp=float(1.e4*np.max(crossed[turn])) if turn.any() else None,
                turn_months=months(turn), sufficient_months=months(enough),
                max_identity_error=float(max(np.max(err0), np.max(err1))))


def calculate(old, new):
    """Aggregate only. Rows are in registered day, original pair, KEPT order.

    A gain is a new ++ branch relative to that arm's own month means, at
    an address that was not ++ in D. It is not a hit against observed data.
    """
    spec = read(REG)
    days = spec['dates']
    focus = np.array([d in spec['focus'] for d in days])
    contrast = np.array([d in spec['contrast'] for d in days])
    require(spec['id'] == 785 and len(set(days)) == len(days) == 6
            and spec['pairs'] == list(range(8)) and support_order()
            and spec['limits']['tol'] == EPS and len(metrics.FIELDS) == 27
            and focus.sum() == 4 and np.array_equal(contrast, ~focus),
            'Registered six months, fixed groups and paired demand signs')
    before, after = _arms(old), _arms(new)
    return {name: _summary(before, after, mask) for name, mask in
            [('all', np.ones(6, dtype=bool)), ('focus', focus), ('contrast', contrast)]}


def support_order():
    """Check the registered kernel. Input rows must retain signed archive order."""
    signs = audit.KEPT
    return (signs.shape == (8, 4) and np.all(signs[:4, 0] == -1.)
            and np.all(signs[4:, 0] == 1.) and np.array_equal(signs[:4, 1:], signs[4:, 1:]))
