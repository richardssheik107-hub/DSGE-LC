"""Independent date masks and OLS projection audit. No equilibrium computation.

python -B -X utf8 -W error -m tests.test_lc_sc_plan_signal --local BASE NIGHT DAY OUT
"""
from calendar import monthrange
from collections import defaultdict
from datetime import datetime
from math import isclose, log, sqrt
from pathlib import Path
from statistics import fmean
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_plan_signal as s
from scripts.lc_evidence.record import VERIFY, digest, mapped, read, require, rows


DATES = [f'{year}-{m:02}' for year in (2024, 2025, 2026) for m in range(1, 13)
         if (2024, 6) <= (year, m) <= (2026, 6)]
WINDOWS = dict(all=DATES[1:], early=DATES[1:15], late=DATES[15:])
COMMON = ['2025-10', '2026-01', '2026-02', '2026-03', '2026-04', '2026-05']


def near(a, b):
    require(isclose(float(a), float(b), rel_tol=0., abs_tol=2.e-11), 'Numerical audit')


def public():
    require(s.OUT.is_file(), 'Missing 303 certificate')
    v = s.validate(read(s.OUT))
    require(digest(s.DOC, True) == 'b45b14dc2c59dea5841f0121d5d4c9c1fa1d21de3887b4bfeda7674a97518be1'
            and s.WINDOWS == WINDOWS and s.NAMES == ['py', 'pg', 'yg', 'aligned', 'residual'],
            'Frozen signal design')
    require(v['counts'] == dict(levels=25, links=240, groups=168, scores=12928)
            and sum(a['valid'] for a in v['groups']) == 11464, 'Full design including short rows')
    keys = ['prior', 'both_legs', 'before_month', 'within_month', 'start_known', 'same_day']
    for key, values in [('all', [23, 22, 3, 20, 0, 1]), ('early', [13, 12, 0, 13, 0, 1]),
                        ('late', [10, 10, 3, 7, 0, 0])]:
        require([v['clocks'][key][9][k] for k in keys] == values, 'Day-ten coverage')
    require([q['prior'] for q in v['clocks']['all']] == [6, 8, 9, 9, 12, 15, 19, 20, 23, 23],
            'Strict release chronology')
    older = read(s.gr.OUT)
    for b in v['groups']:
        if (b['window'], b['subset'], b['price']) == ('all', 'all', 'real'):
            ref, = [c for c in older['cases'] if (c['route'], c['span'], c['sensitivity']) ==
                    (b['route'], 'all', '')]
            near(b['ranks'][9][0], ref['panel']['P']['primary'][0 if b['unit'] == 'monthly' else 6])
    return v


def signals(base, night, day, tables):
    """Check against frozen plans, route totals from 291 and the other quote record."""
    def levels(p):
        return mapped(rows(p), 'month')
    a = levels(base/'生产决策_20261220/Mysteel/monthly.csv')
    b = levels(night/'排产延续A/核验/monthly.csv')
    src = {**a, **b}
    require([r['month'] for r in tables['overlap.csv']] == ['2025-08', '2025-09']
            and a['2025-09']['plan_reported'] > b['2025-09']['plan_reported'], 'Archive ordering')
    prior = read(VERIFY/'lc_evidence_sc_feed_20261225.json')
    prod = mapped(rows(day/'精矿A/核验/monthly.csv', prior['local_sha256']['monthly.csv']), 'month')
    amount = {}
    for t, level in zip(DATES, tables['levels.csv'], strict=True):
        require(level['month'] == t and level['release'] == src[t]['plan_reported'] and
                level['raw_sha256'] == src[t]['plan_sha256'], 'Original release')
        v = [float(prod[t][k+'_t']) for k in ['sc', 'mica', 'salt']]
        amount[t] = dict(sc=v[0], primary=sum(v), plan=float(src[t]['planned_t']),
                         days=monthrange(int(t[:4]), int(t[5:]))[1])
        for key, field in [('sc', 'sc_t'), ('primary', 'primary_t'), ('plan', 'planned_t'), ('days', 'days')]:
            near(amount[t][key], level[field])
    cpi = mapped([r for r in rows(s.pl.ex.qc.q.lo.NBS)
                  if r['series'] == 'CPI' and r['measure'] == 'mom'], 'month')
    quotes = {(r['month'], int(r['key'])): r for r in rows(night/'报价时点E/links.csv')
              if r['kind'] == 'rank' and r['quote'] == 'settlement' and int(r['key']) <= 10}
    records = {(r['month'], int(r['rank'])): r for r in tables['links.csv']}
    result = {}
    require(len(records) == len(tables['links.csv']) == 240, 'No duplicate spot rows')
    for u, t in zip(DATES, DATES[1:]):
        release, old = [datetime.fromisoformat(src[x]['plan_reported']).date() for x in (t, u)]
        for k in range(1, 11):
            x, p, r = quotes[t, k], quotes[u, k], records[t, k]
            start, end = [datetime.fromisoformat(a['current']).date() for a in (p, x)]
            require(start.isoformat() == r['previous'] and end.isoformat() == r['current']
                    and cpi[t]['release_date'] == r['current_cpi'] > r['current']
                    and r['release'] == src[t]['plan_reported'], 'Quote and CPI dates')
            prior = max(old, release) < end
            flags = dict(all=True, prior=prior, both_legs=prior and old < start,
                         before_month=prior and release.isoformat()[:7] < t,
                         within_month=prior and release.isoformat()[:7] == t,
                         start_known=max(old, release) < start, common=t in COMMON)
            require(all(r[key] == str(value) for key, value in flags.items()) and
                    r['order'] == ('prior' if prior else 'same_day' if release == end else 'late')
                    and r['future_range_ok'] == x['range_ok'], 'Availability masks')
            vals = {key: log(amount[t][key])-log(amount[u][key]) for key in amount[t]}
            vals['nominal'] = float(x['spot']) - float(p['spot'])
            vals['real'] = vals['nominal'] - log(float(cpi[t]['comparison_index'])/100)
            for key in ['primary', 'sc', 'plan']:
                vals[key+'_daily'] = log(amount[t][key]/amount[t]['days']) - log(amount[u][key]/amount[u]['days'])
            for col, value in vals.items():
                near(r[col], value)
            result[t, k] = {**flags, **vals}
    return result


def independent(x):
    """Covariance of separate OLS fitted values and residuals, retaining original norms."""
    p, y, g = zip(*x)
    def dot(a, b):
        return sum(i*j for i, j in zip(a, b, strict=True))
    def center(a):
        m = fmean(a)
        return [i-m for i in a]
    def fitted(a):
        beta = dot(center(a), center(g))/dot(center(g), center(g))
        intercept = fmean(a)-beta*fmean(g)
        return [intercept+beta*i for i in g]
    def norms(a, b):
        return sqrt(dot(center(a), center(a))*dot(center(b), center(b)))
    ph, yh = fitted(p), fitted(y)
    ep, ey = [[a-b for a, b in zip(full, fit)] for full, fit in ((p, ph), (y, yh))]
    scale = norms(p, y)
    return [dot(center(p), center(y))/scale, dot(center(p), center(g))/norms(p, g),
            dot(center(y), center(g))/norms(y, g), dot(center(ph), center(yh))/scale, dot(ep, ey)/scale]


def local(base, night, day, out):
    report = public()
    require(read(out/'audit.json') == report, 'Full report identity')
    tables = {k: rows(out/k, h) for k, h in report['local_sha256'].items()}
    raw = signals(base, night, day, tables)
    detail = defaultdict(dict)
    def key(item):
        return tuple(item[name] for name in ('window', 'subset', 'price', 'route', 'unit'))
    for r in tables['scores.csv']:
        cell = (int(r['rank']), r['omit'])
        require(cell not in detail[key(r)], 'Duplicate deletion')
        detail[key(r)][cell] = r
    checked = short = 0
    for group in report['groups']:
        w, f, price, route, unit = key(group)
        suffix = '_daily' if unit == 'daily' else ''
        tests = detail[key(group)]
        every, last = [], []
        for k in range(1, 11):
            sample = {t: raw[t, k] for t in WINDOWS[w] if raw[t, k][f]}
            for omitted in ['', *sample]:
                q = [(z[price], z[route+suffix], z['plan'+suffix]) for t, z in sample.items() if t != omitted]
                row = tests.pop((k, omitted))
                require(int(row['n']) == len(q), 'Matched records')
                if len(q) < 4:
                    require(row['status'] == 'short' and all(not row[name] for name in s.NAMES),
                            'Never score short sample')
                    short += 1
                    continue
                expected = independent(q)
                require(row['status'] == 'ok', 'Unexpected invalid data')
                for j, name in enumerate(s.NAMES):
                    near(expected[j], row[name])
                    if omitted == '':
                        near(group['ranks'][k-1][j], expected[j])
                every.append(expected)
                if k == 10 and omitted:
                    last.append(expected)
                checked += 1
        require(not tests, 'No additional tests')
        for block, name in ((last, 'omit10'), (every, 'sensitivity')):
            if block:
                for j, cells in enumerate(zip(*block)):
                    near(min(cells), group[name][0][j])
                    near(max(cells), group[name][1][j])
            else:
                require(group[name] is None, 'Unsupported range')
    require((checked, short) == (11464, 1464), 'Every score and every exclusion')
    print('240 timed pairs, 11464 OLS checks, 1464 short results, 168 sets of ranges verified')


class Signal(unittest.TestCase):
    def test_public(self):
        public()

    def test_dates(self):
        def order(stamp):
            return s.ordering('2025-11-08 14:00', stamp, '2025-11-06', '2025-12-09', '2025-12')
        self.assertFalse(order('2025-12-09 00:01')['prior'])
        self.assertFalse(order('2025-12-11 15:10')['prior'])
        self.assertTrue(order('2025-11-30 23:59')['before_month'])
        self.assertTrue(order('2025-12-01 00:00')['within_month'])
        self.assertFalse(order('2025-12-08 08:00')['both_legs'])

    def test_scale(self):
        z = np.array([[1, 9, 2], [3, 3, 6], [2, 6, 4], [4, 0, 8]], dtype=float)
        state, score = s.score(z)
        self.assertEqual(state, 'ok')
        np.testing.assert_allclose(score, [-1, 1, -1, -1, 0], rtol=0., atol=1.e-13)
        self.assertEqual(s.score(z[:3]), ('short', None))
        z[:, -1] = 1
        self.assertEqual(s.score(z), ('constant_or_invalid', None))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
