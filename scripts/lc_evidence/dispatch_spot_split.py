"""#672. Additive level accounts expressed as exact branchwise log changes."""
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
SURVIVAL = .99
TOL = 1.e-10
PRICE_ROW_TOL = 1.e-8
PRICE_RESIDUAL = 'price_row_residual'
TITLES = {'free': 'inv', 'client': 'client', 'earmarked': 'earmarked', 'held': 'held'}


def _vector(value, key, n=None):
    a = np.asarray(value)
    require(a.ndim == 1 and a.size > 0 and (n is None or len(a) == n)
            and a.dtype.kind in 'fiu' and np.isfinite(a).all(), 'Finite branch vector for ' + key)
    return a.astype(float, copy=False)


def _check(a, b, label):
    require(np.allclose(a, b, rtol=0., atol=TOL), label)


def _log_parts(old, new, parts, label):
    require((old > 0.).all() and (new > 0.).all(), 'Positive ' + label + ' levels')
    delta = new - old
    _check(sum(parts.values()), delta, label + ' level contributions do not add up')

    # log1p preserves small relative changes. Differences of logs stay
    # accurate for large changes in either direction.
    log_change = np.log(new) - np.log(old)
    near = abs(delta) <= .5 * old
    log_change[near] = np.log1p(delta[near] / old[near])
    scale = np.divide(delta, log_change, out=old.copy(), where=log_change != 0.)
    result = {key: value / scale for key, value in parts.items()}
    _check(sum(result.values()), log_change, label + ' log contributions do not add up')
    return result


def _price(p0, p1, t0, t1):
    require(isinstance(t0, dict) and isinstance(t1, dict) and t0 and t0.keys() == t1.keys()
            and PRICE_RESIDUAL not in t0 and all(isinstance(k, str) and k for k in t0),
            'Same named level price terms')
    old, new = ({k: _vector(value, k, len(p0)) for k, value in terms.items()} for terms in (t0, t1))
    r0, r1 = p0 - sum(old.values()), p1 - sum(new.values())
    require(max(abs(r0).max(), abs(r1).max()) <= PRICE_ROW_TOL,
            'Production price row exceeds the original tolerance')
    parts = {key: new[key] - old[key] for key in old}
    parts[PRICE_RESIDUAL] = r1 - r0
    return _log_parts(p0, p1, parts, 'Price')


def _physical(row, n):
    fields = ('q', 'gate', 'ds', 'picked', 'plant_stock', 'previous_stock', *TITLES.values())
    z = {key: _vector(row[key], key, n) for key in fields}
    _check(z['gate'], z['ds'] + z['picked'], 'Plant gate must equal flexible dispatch plus pickup')
    _check(z['plant_stock'], sum(z[key] for key in TITLES.values()), 'Plant stock titles do not add up')
    _check(z['q'], z['gate'] + z['plant_stock'] - SURVIVAL * z['previous_stock'],
           'Production, shipments and physical stock do not balance')
    return z


def split(before, after):
    """Return price and shipment-based quantity contributions by named component.

    Keep the production equation residual as a separate numerical term.
    Both dates use native model levels on the same histories. previous_stock
    is independently supplied at both dates, including the pre-opening stock
    if the prior period is the first node. Stock components are closing levels.
    The quantity account separates the target change by title, subtracts the
    previous physical stock change and adds the increase in storage loss.
    """
    p0 = _vector(before['spot'], 'spot')
    p1 = _vector(after['spot'], 'spot', len(p0))
    b, a = (_physical(z, len(p0)) for z in (before, after))
    _check(a['previous_stock'], b['plant_stock'], 'Stock is not inherited on the same histories')
    _check(_vector(after['previous_q'], 'previous_q', len(p0)), b['q'],
           'Production is not inherited on the same histories')
    previous_change = b['plant_stock'] - b['previous_stock']
    physical = dict(flex=a['ds'] - b['ds'], picked=a['picked'] - b['picked'])
    physical.update({name: a[key] - b[key] for name, key in TITLES.items()})
    physical.update(prior_stock_change=-previous_change,
                    storage_loss_change=(1. - SURVIVAL) * previous_change)
    return dict(price=_price(p0, p1, before['terms'], after['terms']),
                quantity=_log_parts(b['q'], a['q'], physical, 'Quantity'))


def production_split(before, after):
    """Return a parallel quantity account based on manufacturing, not outflows."""
    q0 = _vector(before['q'], 'q')
    q1 = _vector(after['q'], 'q', len(q0))
    _check(_vector(after['previous_q'], 'previous_q', len(q0)), q0,
           'Production is not inherited on the same histories')
    b0, b1 = (_vector(z['batch_new'], 'batch_new', len(q0)) for z in (before, after))
    u0, u1 = (_vector(z['unassigned'], 'unassigned', len(q0)) for z in (before, after))
    _check(b0 + u0, q0, 'Prior manufacturing batch and unassigned production do not add up')
    _check(b1 + u1, q1, 'Current manufacturing batch and unassigned production do not add up')
    return _log_parts(q0, q1, dict(batch=b1 - b0, unassigned=u1 - u0), 'Manufacturing')
