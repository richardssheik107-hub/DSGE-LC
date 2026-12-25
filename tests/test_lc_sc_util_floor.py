"""Independent #307 audit. No model or minimizer replay in --local.

Use high-precision logs of ratios, exact integer variance identities and
threshold cuts (rather than the production endpoint dynamic program).
The local test checks every deletion, every quote bound and every window.
"""
from calendar import monthrange
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import json
from math import log
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_util_floor as s
from scripts.lc_evidence.record import digest, mapped, read, require, rows
from tests import test_lc_reported_market as market, test_lc_sc_market as hist


DATES = market.DATES
DAYS = [monthrange(*map(int, t.split('-')))[1] for t in DATES]
U = 10**18
RULES = list(product(('primary', 'sc'), ('main', 'wide'),
                     ('free', 'month_nondecreasing', 'day_nondecreasing')))


def near(a, b, tol=2.e-12):
    np.testing.assert_allclose(a, b, rtol=0., atol=tol, equal_nan=False)


def design():
    require(digest(s.DOC, True) == '803e2e060959186bfd3c357149c33cf7e89b1434f0a75495a1d88194f7e2b3fc'
            and s.DATES == DATES and s.DAYS == DAYS and s.DESIGN == RULES and s.GUARD == 2
            and s.UNITS == U and s.sm.CONFIG == hist.CASES and s.PREVIEW == hist.CASES[:9], 'Frozen plan')


def public():
    design()
    require(s.OUT.is_file() and s.sm.OUT.is_file(), 'Final twelve-policy certificates required')
    v = s.validate(read(s.OUT))
    require(not v['preview'] and len(v['cases']) == 24 and
            set(v['local_sha256']) == {'bounds.csv', 'windows.csv', 'covariance.csv'}, 'Complete publication')
    upstream = read(s.sm.OUT)['targets']
    for route, limits in v['floors'].items():
        require(v['pooled'][route]['n'] == 4224, 'Each stock mapping uses the same windows')
        for view in ('monthly', 'daily'):
            ref = upstream[route+'_'+view]
            near(v['raw'][route][view], [ref[k][8] for k in ('main', 'low', 'high')])
        for band in ('main', 'wide'):
            for kind in ('full', 'relaxed'):
                lower = limits[band+'_free'][kind][0]
                for rule in ('month_nondecreasing', 'day_nondecreasing'):
                    h = limits[band+'_'+rule][kind]
                    require(h is None or h[1] >= lower, 'Adding order cannot lower the optimum')
                require(limits['wide_free'][kind][0] <= limits['main_free'][kind][1], 'Nested intervals')
    return v


def cut(coeff, lo, hi, ordered):
    """Minimizing path using layer-cake integration of optimal suffixes.

    For an ordered sequence, for any threshold v the coordinates >= v form a
    suffix. Box constraints restrict the suffix start. A nested sequence of
    optimal cuts attains the integrated lower bound point by point.
    """
    if not ordered:
        return [l if a >= 0 else h for a, l, h in zip(coeff, lo, hi, strict=True)]
    n = len(coeff)
    points = sorted(set(lo+hi))
    path = [points[0]]*n
    suffix = [0]*(n+1)
    for j in range(n-1, -1, -1):
        suffix[j] = suffix[j+1]+coeff[j]
    prev = 0
    for v in points[1:]:
        start = max((i+1 for i, h in enumerate(hi) if h < v), default=0)
        stop = min((i for i, l in enumerate(lo) if l >= v), default=n)
        k = min(range(start, stop+1), key=suffix.__getitem__)
        require(prev <= k, 'Nested suffix witnesses')
        path[k:] = [v]*(n-k)
        prev = k
    require(all(l <= z <= h for z, l, h in zip(path, lo, hi, strict=True)), 'Support attained')
    return path


def logs(values, divisor):
    with localcontext() as ctx:
        ctx.prec = 90
        return [int(((Decimal(str(a))/b).ln()*U).to_integral_value())
                for a, b in zip(values, divisor, strict=True)]


def verify_proof(r, y, lo, hi, A, ordered):
    w = json.loads(r['witness'])
    require((not ordered or sorted(w) == w) and all(type(v) is int and a+2 <= v <= b-2
            for v, a, b in zip(w, lo, hi, strict=True)), 'Inward log intervals')
    M = A.astype(object)
    m = len(M)
    diff = M@(np.array(y, dtype=object)-w)
    residual = m*diff-sum(diff)
    cost = sum(residual*residual)//m
    g = list(-2*(M.T @ residual))
    z = cut(g, [a-2 for a in lo], [b+2 for b in hi], ordered)
    err = sum(c*(v-t)+abs(2*c) for c, v, t in zip(g, w, z, strict=True))
    require(cost == int(r['objective']) and err == int(r['tangent_loss']) and err >= 0, 'Tangent identity')
    a, b = map(float, (r['lower'], r['upper']))
    # Check rounding directions in rational arithmetic, not just printed decimals.
    norm = m*(m-1)*U*U
    require(0 <= a <= b <= a+1.e-9 and Fraction(a)**2*norm <= max(0, cost-err)
            and (Fraction(b)-Fraction(6, U))**2*norm >= cost, 'Certified floating enclosure')
    near(np.std(np.asarray(diff, float)/U, ddof=1), b, 5.e-15)


def prices(row, p, y, lo, hi, A, ordered):
    c = A.T @ (p-p.mean())
    # Maximize the denominator contrast to minimize the load contrast.
    lower, upper = [[x/U for x in v] for v in (lo, hi)]
    for field, a, delta in [('low', -c, -1.e-12), ('high', c, 1.e-12)]:
        x = cut(a, lower, upper, ordered)
        rate = A @ (np.array(y, float)/U - x)
        near(np.cov(p, rate, ddof=1)[0, 1]+delta, float(row[field]), 5.e-14)


def inputs(base, night, archive):
    first, q, _ = market.real_quantities(base, night)
    early = mapped(s.sm.t.rs.os.costs.panel(base), 'month')
    late = mapped(market.load_table(night/'后期核验A', s.sm.t.rm.ls.late.OUT, 'levels.csv'), 'month')
    chart = mapped(market.load_table(archive, s.sm.t.growth.CAP, 'monthly.csv'), 'month')
    quantity = {'primary': [], 'sc': []}
    for t in DATES:
        data, suffix = (late, '') if t in late else (early, '_t')
        cell = [float(data[t][k+suffix]) for k in ('sc', 'mica', 'salt')]
        require(sum(cell) == q[t], 'No recycled tonnes')
        quantity['primary'].append(sum(cell))
        quantity['sc'].append(cell[0])
    links = market.load_table(night/'报价时点E', s.sm.t.rm.qc.OUT, 'links.csv')
    quotes = {}
    for rank in range(1, 15):
        src = [r for r in links if r['kind'] == 'rank' and int(r['key']) == rank and
               r['quote'] == 'settlement' and r['month'] in DATES[1:]]
        require([r['month'] for r in src] == DATES[1:], 'All spot dates')
        quotes[rank] = np.array([float(r['spot'])-float(r['old_spot'])-
                                 log(float(first[t]['cpi'])/float(first[u]['cpi']))
                                 for r, u, t in zip(src, DATES[:-1], DATES[1:], strict=True)])
    return quantity, chart, quotes


def history(v, archive, base, night, tab):
    quantity, cap, price = inputs(base, night, archive)
    bounds = iter(tab['bounds.csv'])
    cov = iter(tab['covariance.csv'])
    num = 0
    for route, band, mode in RULES:
        Q = np.array(quantity[route])
        summary = v['floors'][route][band+'_'+mode]
        suffix = '_wide' if band == 'wide' else ''
        ordered = mode != 'free'
        candidates, tested, monthly, daily = [], [], [], []
        for omit in ['', *DATES]:
            key = (route, band, mode, omit)
            retained = [j for j, t in enumerate(DATES) if t != omit]
            keep = market.omit(omit)
            A = np.diff(np.eye(22, dtype=int), axis=0)[keep][:, retained]
            r = next(bounds)
            require((r['route'], r['band'], r['constraint'], r['omit']) == key and
                    int(r['n']) == len(keep) and np.all(abs(A).sum(1) == 2), 'Dates, no bridging')
            monthly.append(np.std(A @ np.log(Q[retained]), ddof=1))
            daily.append(np.std(A @ np.log((Q/DAYS)[retained]), ddof=1))
            near([float(r['monthly']), float(r['daily'])], [monthly[-1], daily[-1]])
            div = [DAYS[i] if mode == 'day_nondecreasing' else 1 for i in retained]
            lo, hi = [[cap[DATES[i]][route+'_'+bound+suffix] for i in retained] for bound in ('low', 'high')]
            if r['earlier']:
                j, k = [retained.index(DATES.index(r[t])) for t in ('earlier', 'later')]
                require(ordered and j < k and Decimal(lo[j])*div[k] > Decimal(hi[k])*div[j]
                        and not any(r[c] for c in ('lower', 'upper', 'witness')), 'Dated infeasibility')
                if not omit:
                    require(summary['conflict'] == [r['earlier'], r['later']] and summary['full'] is None,
                            'Full sample infeasible')
                continue
            num += 1
            y, low, high = [logs(src, div) for src in (Q[retained], lo, hi)]
            verify_proof(r, y, low, high, A, ordered)
            candidates.append((float(r['lower']), float(r['upper']), omit))
            if not omit:
                near(summary['full'], candidates[-1][:2])
            for rank in range(1, 15):
                c = next(cov)
                require((c['route'], c['band'], c['constraint'], c['omit']) == key
                        and int(c['rank']) == rank, 'Same price support')
                prices(c, price[rank][keep], y, low, high, A, ordered)
                interval = [float(c['low']), float(c['high'])]
                if rank == 10 and not omit:
                    near(summary['tenth'], interval)
                tested.append((rank, omit, *interval))
        for k, vals in [('daily', daily), ('monthly', monthly)]:
            near(v['raw'][route][k], [vals[0], min(vals), max(vals)])
        require(summary['feasible'] == len(candidates), 'All feasible cases')
        if candidates:
            near(summary['relaxed'], [min(a) for a in list(zip(*candidates))[:2]])
            near(summary['gap'], max(h-l for l, h, t in candidates))
            require(min(candidates, key=lambda r: r[1])[2] == summary['omit'], 'Minimizing omission')
        for k, group in [('all_signs', tested), ('tenth_signs', [r for r in tested if r[0] == 10]),
                         ('full_signs', [r for r in tested if not r[1]])]:
            counts = [len(group), sum(x[2] > 0 for x in group), sum(x[3] < 0 for x in group),
                      sum(x[2] <= 0 <= x[3] for x in group)]
            require(counts == summary[k], 'Sign envelope')
    require(not list(bounds) and not list(cov), 'No unused optimizations')
    return num


def check_window(row, x, bad, floors):
    require(row['n'] == len(x) and row['bad'] == int(sum(bad)), 'Flagged cases included')
    near([row[k] for k in ('minimum', 'median', 'maximum')], [min(x), np.median(x), max(x)])
    for k, val in floors.items():
        for i, span in enumerate(('full', 'relaxed')):
            r = row['bounds'][k][i]
            if val[span] is None:
                require(r is None, 'No comparison when infeasible')
                continue
            lo, hi = val[span]
            below = [j for j, t in enumerate(x) if t < lo]
            require(r[:3] == [len(below), sum(bool(bad[i]) for i in below), sum(lo <= t <= hi for t in x)],
                    'Every excluded or unresolved point')
            near(r[3], lo/max(x))


def local(base, night, archive, folder, out, preview=False):
    design()
    v = read(out/'audit.json')
    if preview:
        s.validate(v, True)
    else:
        require(public() == v, 'Matching public record')
    tab = {k: rows(out/k, h) for k, h in v['local_sha256'].items()}
    valid = history(v, archive, base, night, tab)
    panel = iter(tab['windows.csv'])
    stats = iter(v['cases'])
    pooled = {'primary': [], 'sc': []}
    for group, label in (hist.CASES[:9] if preview else hist.CASES):
        path = folder/group/label
        meta = read(path/'summary.json')
        require(digest(path/'windows.npz') == meta['sha'], 'Same policy archive')
        with np.load(path/'windows.npz', allow_pickle=False) as z:
            bad = z['flags']
            for route in pooled:
                result = next(stats)
                require((result['group'], result['label'], result['route'], result['source']) ==
                        (group, label, route, meta['sha']), 'Policy identity')
                x = z[route+'_load_0'][:, market.LABELS.index('sd_q')]
                np.testing.assert_array_equal(x, z[route+'_load_1'][:, 8])
                for i, value in enumerate(x):
                    r = next(panel)
                    require((r['group'], r['label'], r['route'], int(r['index']), r['failed'],
                             float(r['sd_q'])) == (group, label, route, i, str(bool(bad[i])), value),
                            'No row filtered or reordered')
                check_window(result, x, bad, v['floors'][route])
                pooled[route].extend(zip(x, bad, strict=True))
    require(not list(stats) and not list(panel), 'All archived windows')
    for route, values in pooled.items():
        x, bad = zip(*values)
        check_window(v['pooled'][route], x, bad, v['floors'][route])
    print('Preview' if preview else 'Complete', valid, 'certified minima,', 276-valid, 'infeasible,',
          len(tab['covariance.csv']), 'covariance intervals,', len(tab['windows.csv']), 'SD rows.')


class Floor(unittest.TestCase):
    def test_public(self):
        public()

    def test_plan(self):
        design()

    def test_ordered_contrast(self):
        lo, hi = [0, 2, 1, 1], [4, 5, 4, 7]
        all_paths = [u for u in product(*(range(l, h+1) for l, h in zip(lo, hi)))
                     if list(u) == sorted(u)]
        for a in product((-3, 0, 2), repeat=4):
            best = min(sum(x*y for x, y in zip(a, u)) for u in all_paths)
            self.assertEqual(s.linear(a, lo, hi, True), best)
            self.assertEqual(sum(x*y for x, y in zip(a, cut(a, lo, hi, True))), best)

    def test_shared_level(self):
        # Each individual load change admits zero. Jointly, the first two
        # changes must sum to >= .9, and the third is at most .1.
        y = [U//10, U, 11*U//10, 11*U//10]
        best, conflict = s.minimize(y, [0]*4, [U//10, U, U//10, U//10], [(0, 1), (1, 2), (2, 3)], False)
        expected = np.std([.45, .45, .1], ddof=1)
        self.assertIsNone(conflict)
        self.assertLessEqual(best['lower'], expected)
        self.assertGreaterEqual(best['upper'], expected)
        self.assertLess(best['upper']-best['lower'], 1.e-9)

    def test_mean_and_order(self):
        y = [0, U, 2*U, 3*U]
        pairs = [(0, 1), (1, 2), (2, 3)]
        best, _ = s.minimize(y, [0]*4, [U]*4, pairs, True)
        self.assertEqual(best['lower'], 0.)
        self.assertLess(best['upper'], 1.e-12)
        answer, conflict = s.minimize(y, [0, 2*U, 0, 0], [U, 3*U, U, U], pairs, True)
        self.assertIsNone(answer)
        self.assertEqual(conflict, (1, 2))

    def test_flags(self):
        result = s.evaluate([.1, .2, .3], [True, False, False], {'a': dict(full=[.2, .21], relaxed=None)})
        self.assertEqual(result['bounds']['a'][0][:3], [1, 1, 1])
        self.assertIsNone(result['bounds']['a'][1])


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:7]), preview=sys.argv[7:] == ['--preview'])
    else:
        unittest.main()
