"""Independent material-balance scores and same-calendar omissions, section 281.

--local BASE NIGHT ROOT OUT reads the original survey tonnages and signed R6
blocks. All windows, including flagged ones, enter the paired counts.
"""
from itertools import product
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import stock_balance as sb
from scripts.lc_evidence.record import check_hashes, read, require, rows
from tests import test_lc_execution as releases, test_lc_market_candidates as paths
from tests.test_lc_output_scope import DATES

NAMES = 'output accumulation remainder current minus_prior mean_months'.split()
PERIODS = ('early', 'late', 'shift')
COLUMNS = [k+'_'+v for k, v in product(PERIODS, NAMES)]
TARGETS = (range(2, 16), range(16, 26))


def near(a, b, tol=2.e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0., equal_nan=False)


def support(drop):
    # The triplet for target t uses stocks t-2, t-1, t and quantities t-1, t.
    return [[t for t in period if drop not in (t-2, t-1, t)] for period in TARGETS]


def scores(q, h, keep):
    """A time grid is indexed in stock months. Domestic output begins one month later."""
    t = np.asarray(keep)
    prior, current = q[:, t-2], q[:, t-1]
    first, old, now = h[:, t-2], h[:, t-1], h[:, t]
    lag = (old-first)/first
    y = (current-prior)/prior
    b = (now-old)/prior
    prev = (old-first)/prior
    # Reconstruct the remainder directly from both flows and stock levels.
    rem = ((current+old-now)-(prior+first-old))/prior
    values = np.stack([lag, y, b-prev, rem, b, -prev], axis=-1)
    centered = values-values.mean(1, keepdims=True)
    cov = centered.transpose(0, 2, 1) @ centered/(len(t)-1)
    den = np.sqrt(cov[:, 0, 0]*cov[:, 1, 1])
    require((den > 0).all(), 'Variable production and lagged stock')
    results = np.column_stack((cov[:, 0, 1:]/den[:, None], (old/prior).mean(1)))
    near(results[:, 0], results[:, 1]+results[:, 2])
    near(results[:, 1], results[:, 3]+results[:, 4])
    return results


def paired(q, h, drop=None):
    early, late = [scores(q, h, keep) for keep in support(drop)]
    return np.stack([early, late, late-early], axis=1)


def envelope(q, h):
    # One deletion applies to both periods, including the July and August 2025 overlap.
    samples = np.stack([paired(q, h, d)[0] for d in [None, *range(26)]])
    return dict(full=samples[0], low=samples.min(0), high=samples.max(0))


def observations(base, night):
    # Re-extract the dated domestic production survey and factory stock articles used in #259.
    # #259 stops one month earlier for stocks, so also inspect the final article body.
    domestic = releases.production(base, night)
    stocks = {k: v[0] for k, v in releases.inventory(base, night).items()}
    article = read(sb.ex.sf.REG)['monthly'][DATES[-1]]
    page = releases.article(night/'调查延续A/原件'/article['file'], article['sha256'], article['seen_label'])
    text = ''.join(''.join(p.text_content() for p in page.xpath('//*[@id="article-content"]/p')).split())
    amount, = re.findall(r'2026年0?6月，中国冶炼厂家碳酸锂月度库存量为(\d+)吨', text)
    stocks[DATES[-1]] = int(amount)
    require(sorted(domestic) == DATES[1:] and sorted(stocks) == DATES, '25 production, 26 inventory levels')
    q = np.array([[float(domestic[t]['q'][0]) for t in DATES[1:]]])
    h = np.array([[stocks[t] for t in DATES]], dtype=float)
    require(min(h.min(), q.min()) > 0., 'Positive survey tonnage')
    return envelope(q, h)


def check_counts(values, flags, ref, item):
    n = len(flags)
    require(values.shape == (n, 3, 6) and np.isfinite(values).all(), 'All windows and fields')
    near(item['median'], np.median(values, axis=0))
    np.testing.assert_array_equal(item['negative'], (values < 0).sum(0))
    valid = set(range(n))
    accepted = []
    for j in range(3):
        common = valid.copy()
        for k in range(6):
            x = values[:, j, k]
            failed = set(np.flatnonzero(x < ref['low'][j, k])) | set(np.flatnonzero(x > ref['high'][j, k]))
            require(item['in_range'][j][k] == n-len(failed), 'Marginal count')
            if k < 3:
                common -= failed
        require(len(common) == item['joint'][j], 'Three material-balance columns jointly')
        accepted.append(common)
    both = accepted[0] & accepted[1]
    bad = set(np.flatnonzero(flags))
    counts = dict(n=n, flagged=len(bad), both=len(both), both_and_shift=len(both & accepted[2]),
                  flags_in_both=len(bad & both))
    require(all(item[k] == x for k, x in counts.items()), 'Same-window counts and flags')


def public(v):
    check_hashes(v, sb.FILES)
    require(v['plan'] == read(sb.DOC) == sb.PLAN and v['names'] == NAMES
            and v['starts'] == paths.STARTS and sb.PLAN['weights'] == paths.WEIGHTS
            and sb.PLAN['months'] == [DATES[0], DATES[-1]] and sb.PLAN['periods'] == [14, 10]
            and set(v['local_sha256']) == {'windows.csv'}, 'Fixed grid and months')
    obs = v['observed']
    low, high, full = (np.asarray(obs[k]) for k in ['low', 'high', 'full'])
    require(full.shape == low.shape == high.shape == (3, 6) and np.all((low <= full) & (full <= high)),
            'Inclusive full-plus-omissions envelope')
    near(full[2], full[1]-full[0])
    near(full[:, 0], full[:, 1]+full[:, 2])
    near(full[:, 1], full[:, 3]+full[:, 4])
    ex = read(sb.ex.OUT)['panels']
    near(full[:2, 0], [ex[t]['raw']['total'] for t in ('early', 'primary')])
    require(np.all(low[2] >= low[1]-high[0]-1.e-12) and np.all(high[2] <= high[1]-low[0]+1.e-12),
            'Same-month shifts lie within independent endpoint ranges')
    expected = [case+(w,) for case in paths.CASES for w in paths.WEIGHTS]
    require([paths.key(c) for c in v['cases']] == expected, 'All policies, histories and stock measures')
    for c in v['cases']:
        d = c['design']
        n = paths.SPEC[d][0]*len(paths.STARTS[d])
        hits, neg, joint = [np.array(c[k]) for k in ('in_range', 'negative', 'joint')]
        require(n == c['n'] and hits.shape == neg.shape == (3, 6)
                and np.all((hits >= 0) & (hits <= n) & (neg >= 0) & (neg <= n))
                and np.all(joint <= hits[:, :3].min(1)) and np.all(joint >= hits[:, :3].sum(1)-2*n)
                and max(0, joint[0]+joint[1]-n) <= c['both'] <= min(joint[:2])
                and max(0, c['both']+joint[2]-n) <= c['both_and_shift'] <= min(c['both'], joint[2])
                and max(0, c['both']+c['flagged']-n) <= c['flags_in_both'] <= min(c['flagged'], c['both']),
                'Marginals, joint and paired counts')
    require(sum(c['n'] for c in v['cases']) == 6336, 'Complete overlapping windows')


def local(base, night, root, out):
    v = read(sb.OUT)
    public(v)
    require(v == read(out/'audit.json'), 'Published and private audit match')
    ref = observations(base, night)
    for k in ref:
        near(ref[k], v['observed'][k])
    records = rows(out/'windows.csv', v['local_sha256']['windows.csv'])
    require(len(records) == 6336 and list(records[0]) == 's label design weight start path flagged'.split()
            + COLUMNS, 'Signed window table')
    table = {(paths.key(r), int(r['path']), int(r['start'])): r for r in records}
    require(len(table) == len(records), 'Distinct window addresses')
    reports = {paths.key(c): c for c in v['cases']}
    histories = sb.mc.rj.validate(read(sb.mc.rj.OUT))['cases']
    for (s, label, d), case in zip(paths.CASES, histories, strict=True):
        require((case['s'], case['label'], case['design']) == (s, label, d), 'Paired R6 rule')
        z = paths.archive(root, case)
        # Path-major order, distinct from the start-major CSV. All 26 level dates enter flags.
        ids = list(product(range(paths.SPEC[d][0]), paths.STARTS[d]))
        i, first = np.array(ids).T
        t = first[:, None] + np.arange(26)
        index = (i[:, None], t)
        flags = np.logical_not(z['passed'][index].all(axis=1))
        q = z['q'][index][:, 1:]
        for w in paths.WEIGHTS:
            stock = z['inv'][index] + w*(z['client'][index]+z['earmarked'][index])
            a = paired(q, stock)
            key = s, label, d, w
            matched = [table.pop((key, p, b)) for p, b in ids]
            np.testing.assert_array_equal([int(r['flagged']) for r in matched], flags.astype(int))
            near([[float(r[k]) for k in COLUMNS] for r in matched], a.reshape(len(ids), -1))
            check_counts(a, flags, ref, reports[key])
        print(s, label, d, len(ids)*3, 'paired windows checked', flush=True)
    require(not table, 'Every row checked')
    print('Verified 25 production and 26 stock observations, 26 common deletions and 6336 model windows')


class StockBalance(unittest.TestCase):
    def test_public(self):
        public(read(sb.OUT))

    def test_same_month_deletion_and_decomposition(self):
        self.assertEqual([len(z) for z in support(14)], [12, 9])
        self.assertEqual([len(z) for z in support(15)], [13, 8])
        self.assertEqual(support(25)[1], list(range(16, 25)))
        rng = np.random.default_rng(281)
        q = rng.uniform(10., 15., (1, 25))
        h = rng.uniform(1., 3., (1, 26))
        direct = envelope(q, h)
        supplied = sb.estimate(q, h)
        for k in direct:
            near(direct[k], supplied[k])
        near(direct['full'][0, 5], (h[0, 1:15]/q[0, :14]).mean())
        near(direct['full'][1, 5], (h[0, 15:25]/q[0, 14:24]).mean())
        near(direct['full'][0, 0], np.corrcoef(np.diff(h[0, :15])/h[0, :14],
                                               np.diff(q[0, :15])/q[0, :14])[0, 1])

    def test_intersections_include_flagged_windows(self):
        a = np.ones((4, 3, 6))
        a[0, 0, 0] = -2.
        a[1, 1, 1] = 2.
        a[2, 2, 2] = 2.
        a[3, :, 3:] = 5.
        flags = np.array([True, False, True, False])
        target = dict(low=-np.ones((3, 6)), high=np.ones((3, 6)))
        c = sb.summarize(a, flags, target)
        check_counts(a, flags, target, c)
        self.assertEqual((c['both'], c['both_and_shift'], c['flags_in_both']), (2, 1, 1))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 6, 'Use --local BASE NIGHT ROOT OUT')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
