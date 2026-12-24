"""Independent ratios of segment means for the fixed nonnegative survey map.

--local BASE NIGHT ROOT OUT uses the archived articles and all signed first/long
R6 histories. No policy is refitted or evaluated.
"""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import stock_months as sm
from scripts.lc_evidence.record import check_hashes, read, require, rows
from tests import test_lc_execution as news, test_lc_joint_comparison as history
from tests.test_lc_market_candidates import STARTS, CASES, SPEC
from tests.test_lc_output_scope import DATES

NAMES = ['free', 'new', 'old', 'constant']


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=0., atol=2.e-12, equal_nan=False)


def survey(ratios):
    """Pair the deletion across periods before forming a ratio. Use calendar labels."""
    def one(omit, triple):
        means = []
        for period in (news.EARLY, news.PRIMARY):
            values = []
            for t in period:
                prev = news.changed(t)
                touched = {news.changed(prev), prev, t} if triple else {prev}
                if omit not in touched:
                    values.append(ratios[prev])
            means.append(sum(values)/len(values))
        return [*means, means[1]/means[0]]

    result = dict(full=list(map(float, one(None, True))))
    for mode in ('triples', 'single'):
        grid = [one(k, mode == 'triples') for k in [None, *DATES]]
        result[mode] = [[float(op(column)) for column in zip(*grid, strict=True)] for op in (min, max)]
    result['lower'] = min(result[k][0][2] for k in ('triples', 'single'))
    result['upper'] = max(result[k][1][2] for k in ('triples', 'single'))
    return result


def observed(base, night):
    domestic, inventory = news.production(base, night), news.inventory(base, night)
    months = DATES[1:-1]
    require(len(months) == 24 and months[0] == '2024-06' and months[-1] == '2026-05',
            'Lagged coverage dates')
    rates = {t: Fraction(inventory[t][0])/domestic[t]['q'][0] for t in months}
    require(min(rates.values()) > 0, 'Positive survey quantities')
    return survey(rates)


def identity(q, g, weights):
    """The convex weights are proportional to early contributions, not raw coefficients."""
    require(np.all(q > 0) and np.all(g > 0) and np.all(weights >= 0) and np.any(weights > 0),
            'Positive denominators and nontrivial nonnegative measures')
    terms = g/q[:, :, None]
    first = terms[:, :14].sum(axis=1)/14
    last = terms[:, 14:].sum(axis=1)/10
    r = last/first
    share = first*weights
    share /= share.sum(axis=1, keepdims=True)
    near(share.sum(axis=1), np.ones(len(q)))
    # Unequal time-invariant stock and output unit conversions must cancel.
    direct = (11.*(g @ weights))/(3.*q)
    measured = direct[:, 14:].mean(1)/direct[:, :14].mean(1)
    near(measured, (r*share).sum(1))
    require(np.all((r.min(1) <= measured+1.e-12) & (measured <= r.max(1)+1.e-12)), 'Cone bounds')
    return r


def windows(z, design):
    # The original archive is time-major. Compare on explicit (path,start) identifiers.
    addresses = [(p, t) for p in range(SPEC[design][0]) for t in STARTS[design]]
    p, start = np.asarray(addresses).T
    span = start[:, None]+np.arange(26)
    t, i = span[:, 1:-1], p[:, None]
    q = z['q'][t, i]
    x = z['state']
    free = z['physical'][t, i]-z['client'][t, i]-z['earmarked'][t, i]
    near(free, z['inv'][t, i])
    # Maturing stock is split between the two vintages of purchase commitments.
    current = x[t+1, i, 5]
    lag = z['c'][t-1, i]
    near(current, z['c'][t, i])
    near(lag, x[t, i, 5])
    due = x[t+1, i, 19]
    near(due, .75*current+.25*lag)
    new = (due-.25*lag)/3.96
    old = (due-.75*current)/3.96
    near(free+new+old, z['physical'][t, i])
    r = identity(q, np.stack([free, new, old, np.ones_like(q)], axis=2),
                 np.array([.7, 2.5, 0., .01]))
    return addresses, r, ~z['passed'][span, i].all(axis=1)


def public(v):
    check_hashes(v, sm.FILES)
    require(v['plan'] == sm.PLAN == read(sm.DOC) and v['names'] == NAMES
            and set(v['local_sha256']) == {'bounds.csv'} and sm.sb.STARTS == STARTS,
            'Registered basis and dates')
    prior = read(sm.sb.OUT)['observed']
    ref = v['observed']
    near(ref['full'][:2], np.array(prior['full'])[:2, 5])
    near(ref['full'][2], ref['full'][1]/ref['full'][0])
    for j, key in enumerate(('low', 'high')):
        near(ref['triples'][j][:2], np.array(prior[key])[:2, 5])
    for k in ('triples', 'single'):
        lo, hi = map(np.asarray, ref[k])
        require((lo > 0).all() and (lo <= ref['full']).all() and (hi >= ref['full']).all()
                and lo[0]*hi[2] <= hi[1]+1.e-13 and hi[0]*lo[2] >= lo[1]-1.e-13,
                'Common deletion inside independent endpoint bounds')
    require(ref['lower'] == min(ref[k][0][2] for k in ('triples', 'single')) and
            ref['upper'] == max(ref[k][1][2] for k in ('triples', 'single')), 'Sensitivity union')
    for key, c in zip(CASES, v['cases'], strict=True):
        s, label, d = key
        low, high = map(np.asarray, (c['low'], c['high']))
        require((c['s'], c['label'], c['design']) == key and low.shape == high.shape == (4,)
                and np.all(low <= high) and 0 < c['min'] == low.min() and high.max() == c['max']
                and c['n'] == SPEC[d][0]*len(STARTS[d]) and 0 <= c['flagged'] <= c['n']
                and 0 <= c['overlap'] <= c['n'], 'Whole paired sample')
        if c['min'] > ref['upper'] or c['max'] < ref['lower']:
            require(c['overlap'] == 0, 'Disjoint intervals')
    require(sum(c['n'] for c in v['cases']) == 2112, 'All histories')


def local(base, night, root, out):
    v = read(sm.OUT)
    public(v)
    require(v == read(out/'audit.json'), 'Private and public summaries')
    ref = observed(base, night)
    for k in ref:
        near(v['observed'][k], ref[k])
    entries = rows(out/'bounds.csv', v['local_sha256']['bounds.csv'])
    lookup = {(int(r['s']), r['label'], r['design'], int(r['path']), int(r['start'])): r for r in entries}
    require(len(lookup) == len(entries) == 2112, 'No missing or duplicate rows')
    panel = sm.sb.mc.rj.validate(read(sm.sb.mc.rj.OUT))['cases']
    for key, c, r in zip(CASES, v['cases'], panel, strict=True):
        require(history.key(r) == ('ratio', *key), 'Frozen R6 only')
        z, _ = history.archive(root, r)
        ids, matrix, flags = windows(z, key[2])
        matched = [lookup.pop((*key, *addr)) for addr in ids]
        near([[float(x[k]) for k in NAMES] for x in matched], matrix)
        near(c['low'], matrix.min(axis=0))
        near(c['high'], matrix.max(axis=0))
        hit = ~((matrix > ref['upper']).all(1) | (matrix < ref['lower']).all(1))
        for name, indicator in [('overlap', hit), ('flagged', flags)]:
            np.testing.assert_array_equal([int(x[name]) for x in matched], indicator.astype(int))
            require(c[name] == int(indicator.sum()), 'Counts')
    require(not lookup, 'Every row verified')
    lower = min(c['min'] for c in v['cases'])
    print('Verified 24 survey ratios, both omissions and 2112 windows. Necessary relative decline:',
          max(0., 1.-ref['upper']/lower))


class StockMonths(unittest.TestCase):
    def test_certificate(self):
        public(read(sm.OUT))

    def test_paired_omissions(self):
        rng = np.random.default_rng(282)
        q = rng.integers(5, 30, (1, 25))
        h = rng.integers(1, 12, (1, 26))
        target = survey({t: Fraction(int(h[0, i+1]), int(q[0, i])) for i, t in enumerate(DATES[1:-1])})
        rec = sm.reference(q, h)
        for k in target:
            near(rec[k], target[k])
        self.assertNotAlmostEqual(rec['full'][0], h[0, 1:15].sum()/q[0, :14].sum())

    def test_nonnegative_basis(self):
        rng = np.random.default_rng(482)
        q = rng.uniform(1., 5., (11, 24))
        g = rng.uniform(1., 10., (11, 24, 4))
        g[..., 3] = 1.
        a, lo, hi = sm.bounds(q, g)
        for weights in [*np.eye(4), np.array([6., .1, 0., 3.])]:
            near(a, identity(q, g, weights))
        near(a[:, 3], (1./q[:, 14:]).mean(1)/(1./q[:, :14]).mean(1))
        near(a.min(1), lo)
        near(a.max(1), hi)
        g[0, 1, 3] = 0.
        self.assertRaises(ValueError, sm.bounds, q, g)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 6, 'Use --local BASE NIGHT ROOT OUT')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
