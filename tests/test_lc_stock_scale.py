"""Check the two-period log identity and the dates of all ten year-on-year comparisons.

--local BASE NIGHT ROOT OUT reconstructs observed quantities and signed first/long
windows without evaluating a policy. 'same' matches counts, not monthly sequences.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import stock_scale as ss
from scripts.lc_evidence.record import check_hashes, read, require, rows
from tests import test_lc_market_candidates as paths, test_lc_output_scope as survey

NAMES = ['months', 'stock', 'production', 'aggregation']
MEASURES = ['domestic', 'primary', 'four']
MONTHS = survey.DATES[1:-1]
LATE = [MONTHS.index(t) for t in MONTHS if t >= '2025-08']
LAG = [MONTHS.index(str(int(MONTHS[j][:4])-1)+MONTHS[j][4:]) for j in LATE]


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=2.e-12, equal_nan=False)


def calendar(h, q):
    # Strict increase. Compare levels on month names rather than matching the
    # first ten observations of each period. Ties remain in the denominator.
    return np.stack([np.count_nonzero(v[:, LATE] > v[:, LAG], axis=1)
                     for v in (h/q, h, q)], axis=1)


def split(h, q, omit=None):
    def levels(months):
        take = [i for i, t in enumerate(MONTHS) if t in months and omit not in
                (survey.shift(t, -1), t, survey.shift(t, 1))]
        stock, output = h[:, take], q[:, take]
        coverage = stock/output
        eq = coverage.mean(axis=1)
        weighted = np.sum(coverage*output, axis=1)/output.sum(axis=1)
        return np.column_stack((eq, stock.mean(1), output.mean(1), eq/weighted))

    before = levels(MONTHS[:14])
    after = levels(MONTHS[14:])
    result = np.log(after/before)
    near(result[:, 0], result[:, 1]-result[:, 2]+result[:, 3])
    return result


def observations(base, night):
    # Domestic observations are drawn from the releases. Keep the three primary
    # routes and the recycling-inclusive total as separate denominators.
    levels, stocks = survey.reconstruct(base, night)
    h = np.array([[float(stocks[m]) for m in MONTHS]])
    out = {}
    for k, measure in enumerate(MEASURES):
        q = np.array([[float((levels[t][0], sum(levels[t][1:4]), sum(levels[t][1:]))[k])
                       for t in MONTHS]])
        a = np.vstack([split(h, q, omit) for omit in [None, *survey.DATES]])
        out[measure] = dict(full=a[0], low=a.min(0), high=a.max(0), higher=calendar(h, q)[0])
    return out


def public(v):
    check_hashes(v, ss.FILES)
    require(v['plan'] == read(ss.DOC) == ss.PLAN and v['names'] == NAMES
            and set(v['observed']) == set(MEASURES) and set(v['local_sha256']) == {'shifts.csv'},
            'Published design')
    prev = read(ss.sm.OUT)
    obs = v['observed']
    ref = obs['domestic']
    near(np.exp(ref['full'][0]), prev['observed']['full'][2])
    for i, key in enumerate(('low', 'high')):
        near(np.exp(ref[key][0]), prev['observed']['triples'][i][2])
    for r in obs.values():
        total, stock, production, term = r['full']
        near(total, stock-production+term)
        for k in ('low', 'full', 'high'):
            near(r[k][1], ref[k][1])
        require(len(r['higher']) == 3 and all(0 <= n <= 10 for n in r['higher'])
                and all(a <= b <= c for a, b, c in zip(r['low'], r['full'], r['high'], strict=True)),
                'Observed ranges and signs')
    keys = [k+(w,) for k in paths.CASES for w in paths.WEIGHTS]
    require([paths.key(c) for c in v['cases']] == keys, 'All six policies on both tapes')
    for c, b in zip(v['cases'], [r for r in prev['cases'] for _ in paths.WEIGHTS], strict=True):
        n = c['n']
        require(all(c[k] == b[k] for k in ('s', 'label', 'design', 'flagged', 'n'))
                and 0 <= c['same'] <= n and len(c['hits']) == 4
                and b['min']-1.e-12 <= np.exp(c['low'][0]) <= np.exp(c['high'][0]) <= b['max']+1.e-12,
                'Coverage bound and counts')
        for j, hits in enumerate(c['hits']):
            lo, hi = c['low'][j], c['high'][j]
            require(lo <= hi and 0 <= hits <= n, 'Extrema')
            if lo > ref['high'][j] or hi < ref['low'][j]:
                require(hits == 0, 'Separated component')
            if ref['low'][j] <= lo <= hi <= ref['high'][j]:
                require(hits == n, 'Covered component')


def local(base, night, root, out):
    v = read(ss.OUT)
    public(v)
    require(v == read(out/'audit.json'), 'Local summary')
    actual = observations(base, night)
    for name in MEASURES:
        for k, value in actual[name].items():
            near(v['observed'][name][k], value)
    target = actual['domestic']
    records = rows(out/'shifts.csv', v['local_sha256']['shifts.csv'])
    lookup = {(paths.key(row), int(row['path']), int(row['start'])): row for row in records}
    require(len(lookup) == len(records) == 6336, 'Unique windows')
    summary = {paths.key(c): c for c in v['cases']}
    parents = ss.sb.mc.rj.validate(read(ss.sb.mc.rj.OUT))['cases']
    for key, case in zip(paths.CASES, parents, strict=True):
        d = key[2]
        require((case['s'], case['label'], case['design']) == key, 'Frozen rule')
        z = paths.archive(root, case)
        addresses = [(i, t) for i in range(paths.SPEC[d][0]) for t in paths.STARTS[d]]
        p, start = np.asarray(addresses).T
        t = start[:, None]+np.arange(26)
        flags = ~z['passed'][p[:, None], t].all(1)
        ids = p[:, None], t[:, 1:-1]
        q = z['q'][ids]
        for w in paths.WEIGHTS:
            h = z['inv'][ids]+w*(z['earmarked'][ids]+z['client'][ids])
            a, years = split(h, q), calendar(h, q)
            case_key = (*key, w)
            detail = [lookup.pop((case_key, i, j)) for i, j in addresses]
            near([[float(r[k]) for k in NAMES] for r in detail], a)
            np.testing.assert_array_equal([[int(r['up_'+k]) for k in NAMES[:3]] for r in detail], years)
            np.testing.assert_array_equal([int(r['flagged']) for r in detail], flags.astype(int))
            c = summary[case_key]
            near(c['low'], a.min(0))
            near(c['high'], a.max(0))
            outside = (a < target['low']) | (a > target['high'])
            np.testing.assert_array_equal(c['hits'], len(a)-outside.sum(0))
            require(c['same'] == np.count_nonzero((years == target['higher']).all(1))
                    and c['flagged'] == flags.sum(), 'Counts, not calendar-pattern equality')
    require(not lookup, 'Every row')
    print('Three actual series, 26 original-month deletions and all 6336 window mappings verified')


class StockScale(unittest.TestCase):
    def test_public(self):
        public(read(ss.OUT))

    def test_same_months_and_ties(self):
        self.assertEqual(LAG, list(range(2, 12)))
        self.assertEqual(LATE, list(range(14, 24)))
        h = np.ones((1, 24))
        q = np.ones_like(h)
        h[:, [0, 1, 12, 13]] = 10.
        h[:, 14] = 2.
        q[:, 15] = 2.
        h[:, 16] = q[:, 16] = 2.
        np.testing.assert_array_equal(calendar(h, q), [[1, 2, 2]])
        np.testing.assert_array_equal(ss.calendar(h, q), calendar(h, q))

    def test_log_identity_and_omissions(self):
        rng = np.random.default_rng(284)
        q = rng.uniform(1., 8., (3, 24))
        h = rng.uniform(2., 4., (3, 24))
        for j, month in enumerate([None, *survey.DATES], -1):
            keep = (np.arange(24) > j) | (np.arange(24)+2 < j)
            near(split(h, q, month), ss.split(h, q, keep))
        k = np.ones(24, bool)
        near(ss.split(h, q, k), ss.split(11*h, 5*q, k))
        near(ss.split(2*q, q, k)[:, [0, 3]], 0.)
        self.assertGreater(abs(ss.split(h, q, k)[:, 3]).max(), 1.e-4)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 6, 'Use --local BASE NIGHT ROOT OUT')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
