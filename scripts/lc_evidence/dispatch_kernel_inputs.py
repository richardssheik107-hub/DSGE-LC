"""#788. Read the original D prices and all three conditional pricing kernels."""
from pathlib import Path

import numpy as np

from . import (dispatch_carry_cap_inputs as finance, dispatch_financing_release as release,
               dispatch_settlement_rows as rows)
from .record import ROOT, read, require


FILES = list(dict.fromkeys([*finance.FILES, *release.FILES, release.PUBLIC,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_kernel_inputs.py']))
ledger = release.ledger
pricing = rows.risk.screen.risk
TOL = ledger.TOL
STATE_TOL = 1.e-11


def _close(actual, expected, tolerance=STATE_TOL):
    require(np.allclose(actual, expected, rtol=0., atol=tolerance),
            'Original signed pricing values or inherited coordinates disagree')


def _normalized(p, current, future):
    """Check native collateral twins before summing their conditional weights."""
    n = len(current['forward'])
    require(n > 0, 'At least one signed pricing address')
    spot = rows.real(future['spot'], (16*n,)).reshape(n, 8, 2)
    consume = rows.real(future['consumption'], (16*n, 4)).reshape(n, 8, 2, 4)
    now = rows.real(current['consumption'], (n, 4))
    require(min(spot.min(), consume.min(), now.min(), p.beta) > 0., 'Finite positive pricing inputs')
    _close(spot[:, :, 0], spot[:, :, 1])
    _close(consume[:, :, 0], consume[:, :, 1])
    values, _, raw = pricing.pricing(p, current, future)
    _close(raw[:, ::2], raw[:, 1::2])
    raw_eight = raw.reshape(n, 8, 2, 3).sum(2)
    require(np.isfinite(raw_eight).all() and raw_eight.min() > 0., 'Strictly positive original SDF')
    weights = raw_eight/raw_eight.sum(1, keepdims=True)
    _close(weights.sum(1), 1.)
    _close(values, np.einsum('ns,nsi->ni', spot[:, :, 1], weights))
    return values, weights, raw_eight


def _collateral(full):
    """Test each replayed sign, including the tighter requirement."""
    kappa = full['collateral']
    require(np.isfinite(kappa).all() and (kappa[::2] > 0.).all()
            and (kappa[1::2] > kappa[::2]).all(), 'Retain both ordered collateral signs')
    margin = full['bond_price']*full['next_bonds'][:, 3]-kappa*full['spot']*abs(full['h'][:, 2])
    require(np.isfinite(margin).all() and margin.min() > 0., 'Strict collateral slack on both native signs')


def _positions(t, z, values):
    h, quote, spot = (z[key] for key in ('h', 'forward', 'spot'))
    gap = values-quote[:, None]
    require((gap[:, 0] < 0.).all() and (gap[:, 1] > 0.).all(), 'Strict I < quote < D valuations')
    _close(values[:, 2], quote, TOL)
    _close(h, np.array([-t.volume, t.volume, 0.]), TOL)
    _close(h.sum(1), 0., 1.e-12)
    require((np.abs(h[:, 2]) < t.volume-TOL).all(), 'Financial position strictly interior')
    direct, checks = pricing.intervals(h, values, quote, t.volume, t.unit)
    _close(direct/np.array([t.m.c0.spot, t.m.c0.q, t.m.c0.q]), 0., TOL)
    require(all(error <= rows.risk.screen.ck.threshold(name) for name, error in checks.items()),
            'Original position inequalities and projected clearing')
    return (values[:, 2]-values[:, 0])/spot, (values[:, 1]-values[:, 2])/spot


def _extract(t, states, controls, j, saved):
    m = t.m
    require(j in (1, 2) and len(states) == len(controls) == 5 and t.ix == 1 and t.mode == 'near'
            and not t.extra and m.pickup_r == .09375 and m.flex_k == m.u and m.title_excluded == 0.
            and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(t.prob, np.full(8, .125))
            and np.array_equal(m.eps, rows.sequence.contingent.SIGNS), 'Original D states and shock law')
    previous = t.allocation(states[j-1], controls[j-1])
    natives, current = rows._successors(t, states[j-1], previous, states[j], controls[j])
    future, retained = rows._successors(t, states[j], current, states[j+1], controls[j+1])
    _collateral(natives)
    _collateral(future)
    for columns, field in ((slice(11, 14), 'next_bonds'), (slice(14, 16), 'h')):
        inherited = current[field][:, :columns.stop-columns.start]
        _close(states[j+1][:, columns], np.repeat(inherited, 8, axis=0))
    _close(states[j+1][:, 16], np.repeat(current['forward'], 8))
    _close(current['h'][:, :2], controls[j][:, 24:26])

    values, weights, raw_eight = _normalized(m.p, current, future)
    lower, upper = _positions(t, current, values)
    book = ledger._ledger(m, states[j], current, future, np.full(3, t.volume))
    _close(lower, book['margin_I'])
    _close(upper, book['margin_D'])
    require((book['ordered'] == 1.).all() and (book['tied'] == 0.).all(), 'Strict original #728 margins')
    for column, field in (('P', 'spot'), ('F', 'forward'), ('Q', 'q'), ('bond', 'bond_price')):
        _close(saved[column], current[field])
    _close(saved['volume'], t.volume)
    _close(saved['unit'], t.unit)
    _close(saved['P2'], retained['spot'].reshape(-1, 8))
    _close(saved['Q2'], retained['q'].reshape(-1, 8))
    _close(saved['M'], 8.*raw_eight[:, :, 0])
    _close(saved['mass'], raw_eight[:, :, 0].sum(1))
    _close(saved['position'], current['h'][:, 0])
    _close(saved['value'], values[:, 0])
    _close(saved['w'], weights[:, :, 0])
    return values, weights, book


def load(study, lab, edition):
    """Yield (month, untouched #760 rows, owner values, normalized owner weights)."""
    study, lab = Path(study).resolve(), Path(lab).resolve()
    require(edition in ('A', 'B') and not study.is_relative_to(ROOT) and not lab.is_relative_to(ROOT),
            'Signed private study and lab')
    public = read(release.PUBLIC)
    release.verify(public)
    reference = public['arms']['D']
    stream = release.solve.inputs.stream(study/'交付与存量_20261226', study/'交付与货权_20261227',
                                        edition, 0, 1)
    books = []
    dimensions = []
    for day, saved in finance.load(lab, edition):
        values, weights, monthly = [], [], []
        layer = 2 if day == '2026-03' else 1
        width = 8**layer
        for pair in range(8):
            stamp, index, j, t, (x, v), seal, _, _ = next(stream)
            require((stamp, index, j) == (day, pair, layer) and seal['id'] == 607
                    and seal['arm'] == 'both' and seal['rule'] == 'i1_near'
                    and seal['sign'] == 2*pair+1, 'Original signed D address and layer')
            start = pair*width
            block = {k: a[start:start+width] for k, a in saved.items()}
            with finance.prior.archive.market.model.installed(t, 'both'):
                value, weight, book = _extract(t, x, v, j, block)
            values.append(value)
            weights.append(weight)
            monthly.append(book)
        books.append(release.combine(monthly))
        dimensions.append((day, 8*width))
        yield day, saved, np.concatenate(values), np.concatenate(weights)
    require(next(stream, None) is None and tuple(d for d, _ in dimensions) == finance.DAYS
            and sum(n for _, n in dimensions) == 1856, 'Complete original monthly address roster')
    reconstructed = ledger.aggregate(books)
    for key in ('months', 'addresses', 'counts'):
        require(reconstructed[key] == reference[key], 'Reproduce original #728 finance counts')
    for key in ('means', 'minima', 'maxima'):
        _close([reconstructed[key][field] for field in ledger.FIELDS],
               [reference[key][field] for field in ledger.FIELDS], TOL)
