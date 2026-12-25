"""Independent monthly-flow LP for #316. Does not use segment inequalities in the LP.

python -B -X utf8 -W error -m tests.test_lc_sc_buffer_floor --local DAY OUT
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import sc_buffer_floor as s
from scripts.lc_evidence.record import months, read, require, rows

CAL = months('2025-03', '2026-06')
TARGET = CAL[3:]
SCALE = 10000.
EPS = 1.e-5


def monthly_lp(paths, goal='stock', theta=1., alpha=0., cap=None):
    """Each path has its own acceptance and closing stocks. Only the three scalars are shared."""
    count = sum(map(len, paths))
    cols = 2*count+3
    # Unknowns x (inflows accepted), s (closing stocks), theta, alpha, B
    eq, eq_b = np.zeros((count, cols)), np.zeros(count)
    le = np.zeros((2*count, cols))
    k = 0
    for path in paths:
        for t, (q, m, h) in enumerate(path):
            eq[k, k], eq[k, count+k], eq[k, -2] = 1, -1, -float(h)/SCALE
            if t:
                eq[k, count+k-1] = 1
            eq_b[k] = float(q)/SCALE
            le[k, k], le[k, -3] = 1, -float(m)/SCALE
            le[count+k, count+k], le[count+k, -1] = 1, -1
            k += 1
    bounds = [(0, None)]*(2*count)
    bounds += [(0, 1) if goal == 'theta' else (float(theta),)*2,
               (0, None) if goal == 'alpha' else (float(alpha),)*2,
               (0, None if cap is None else float(cap)/SCALE)]
    cost = np.zeros(cols)
    cost[{'theta': -3, 'alpha': -2, 'stock': -1}[goal]] = -1 if goal == 'alpha' else 1
    # Reuse the process-wide HiGHS scheduler. Overriding its thread count
    # after another LP initialized it can return status 4 before any solve.
    result = linprog(cost, A_ub=le, b_ub=np.zeros(2*count), A_eq=eq, b_eq=eq_b, bounds=bounds,
                     method='highs-ds', options=dict(primal_feasibility_tolerance=1.e-9,
                                                     dual_feasibility_tolerance=1.e-9))
    if result.status == 2:
        return None
    require(result.success and np.max(np.abs(eq@result.x-eq_b)) < 1.e-8
            and np.max(le@result.x) < 1.e-8, 'Uncertified monthly LP')
    return float(result.fun)*dict(theta=1., alpha=-1., stock=SCALE)[goal]


def near(x, y, tol=EPS):
    require(x is not None and y is not None and abs(float(x)-float(y)) < tol, 'LP versus exact accounts')


def in_band(x, band, tol=EPS):
    require(band[0]-tol <= float(x) <= band[1]+tol, 'Outside certificate')


class Flows(unittest.TestCase):
    def test_after_another_solver_client(self):
        prior = linprog([1.], bounds=(1., 2.))
        self.assertTrue(prior.success)
        self.assertIsNone(monthly_lp([[(5, 4, 1), (3, 20, 1)]]))
        near(monthly_lp([[(1, 2, 1), (2, 1, 1)]]), 1)

    def test_no_borrowing(self):
        path = [(5, 4, 1), (3, 20, 1)]
        self.assertIsNone(s.floor_stock(s.segments(path), F(1), F(0)))
        self.assertIsNone(monthly_lp([path]))
        self.assertIsNone(monthly_lp([path], goal='stock', cap=1.e6))
        with self.assertRaises(ValueError):
            s.floor_stock(s.segments(path), F(6, 5), F(0))
        with self.assertRaises(ValueError):
            s.limits(s.segments(path), -1)

    def test_multi_month(self):
        # A surplus in month one may be partly diverted. Neither individual draw is sufficient.
        path = [(1, 10, 2), (4, 2, 1), (4, 1, 1), (1, 6, 2)]
        cuts = s.segments(path)
        B, spans, witness = s.floor_stock(cuts, F(1), F(0))
        self.assertEqual(B, 5)
        self.assertEqual(spans, [(1, 2)])
        self.assertEqual([v[3] for v in witness], [5, 3, 0, 0])
        self.assertEqual(sum(row[4] for row in witness), 9)
        self.assertIsNone(monthly_lp([path], cap=4.999))
        near(monthly_lp([path]), B)
        for cap in (None, 5, 6, 9):
            th, a = s.limits(cuts, cap)
            near(monthly_lp([path], goal='alpha', cap=cap), a, 1.e-10)
            near(monthly_lp([path], goal='theta', cap=cap), th, 1.e-10)

    def test_tie_and_separate_paths(self):
        a = [(2, 8, 2), (5, 2, 1), (3, 3, 1)]
        b = [(1, 10, 1), (3, 4, 1), (5, 1, 1)]
        self.assertEqual(s.floor_stock(s.segments(a), F(1), F(0))[1], [(1, 1), (1, 2)])
        near(monthly_lp([a, b]), 4)
        self.assertIsNone(monthly_lp([a, b], cap=3))
        near(monthly_lp([a, b], goal='alpha'), min(monthly_lp([v], goal='alpha') for v in (a, b)))
        self.assertEqual(s.band(F(1, 3), scale=10**6), [.333333, .333334])

    def test_late_supply_does_not_fix_earlier_tight_prefix(self):
        path = [(2, 3, 2), (3, 1, 1), (1, 8, 1)]
        self.assertIsNone(monthly_lp([path], cap=100))
        self.assertIsNone(s.floor_stock(s.segments(path), F(1), F(0)))
        # If the first two months exactly balance, the stock after month one is still necessary.
        path[0] = (2, 4, 2)
        near(monthly_lp([path]), 2)
        near(monthly_lp([path], goal='alpha'), 0)
        self.assertEqual(s.floor_stock(s.segments(path), F(1), F(0))[0], 2)


class Certificate(unittest.TestCase):
    def test_public(self):
        j = s.validate(read(s.OUT))
        self.assertEqual(s.DATES, TARGET)
        self.assertEqual(set(j['local_sha256']), {'paths.csv', 'cuts.csv'})
        self.assertEqual(j['counts'], {'cuts': 1456, 'months': 1040})
        for panel in j['bands']:
            for side in ('adverse', 'favorable'):
                self.assertEqual(panel[side]['prefixes'], [[3, '2025-09']])
                self.assertEqual(panel[side]['storage'], [[3, '2026-05', '2026-05']])
            self.assertEqual([v['zero_reported'][0] for v in panel['lags']], [2050, 14050, 15050, 15495])
            self.assertEqual([v['buffer_at_vertices_t'][0] for v in panel['lags']],
                             [[1545, 2555], [13545, 14555], [14545, 15555], [14990, 16000]])
            self.assertEqual([v['survey'][0]['source'] for v in panel['lags']],
                             ['2026-04', '2026-02', '2026-02', '2026-02'])
            self.assertEqual(panel['lags'][0]['adverse']['tight'][0],
                             [['2026-04', '2026-04'], ['2026-04', '2026-05']])
        wide = j['bands'][1]
        self.assertEqual(wide['adverse']['alpha_max'], [.049034, .049035])
        self.assertEqual(wide['adverse']['capacity'], [[16000, 16000], [17073, 17074], [17360, 17361]])
        self.assertEqual(wide['lags'][1]['adverse']['own_tight'][1], [['2026-03', '2026-06']])
        bad = deepcopy(j)
        bad['bands'][1]['adverse']['storage'] = []
        with self.assertRaises(ValueError):
            s.validate(bad)


def gather(day):
    def table(folder, cert, name):
        return rows(day/folder/name, read(cert)['local_sha256'][name])
    schedule = table('精矿A/核验B', s.feed.OUT, 'screen.csv')
    flows = {(int(v['lag']), v['target']): v for v in schedule}
    key = 'EA20261128'
    bars = {v['month']: v for v in table('转产A/核验', s.switch.OUT, 'bars.csv') if v['issue'] == key}
    balance = {v['month']: F(v['hydroxide_supply']) for v in table('精矿A/核验B', s.feed.OUT, 'monthly.csv')}
    stock = {v['month']: v for v in table('原料库存A/核验B', s.stock.OUT, 'monthly.csv')}
    require(len(flows) == len(schedule) == 52 and read(s.switch.REF)['charts']['primary'] == key, 'Source count')
    paths = {}
    for pt in (.12, .5):
        for side in (-1, 0, 1):
            for lag in range(4):
                path = []
                for k, t in enumerate(TARGET):
                    bar, v = bars[t], flows[lag, t]
                    require(v['arrival'] == CAL[k+3-lag], 'Arrival month')
                    # Start from the original two plotted components, not the joint column of checks.csv.
                    direct = F(bar['smelt'])+side*2*F(str(pt))*F(bar['smelt_scale'])
                    residual = (balance[t]-F(bar['caustic'])
                                +side*(F(1, 2)+2*F(str(pt))*F(bar['caustic_scale'])))
                    h = (min if side > 0 else max)(direct, residual) if side else F(0)
                    path.append((F(v['output_t'])+5*side, F(v['lce_t'])-side*F(v['lce_half_t']), h))
                paths[pt, side, lag] = path
    return paths, stock


def audit_cuts(path, key, intervals):
    # Compare all 91 archived windows with direct sums from the input files.
    for i, start in enumerate(TARGET):
        for j in range(i, len(TARGET)):
            r = intervals[key+(start, TARGET[j])]
            require(int(r['prefix']) == int(i == 0), 'Opening condition')
            for k, field in enumerate(('tonnes_q', 'import_lce', 'smelted_oh')):
                near(F(r[field]), sum(row[k] for row in path[i:j+1]), 1.e-8)


def audit_path(path, key, j, snapshots, theta, alpha, expected_spans):
    cap = monthly_lp([path], theta=theta, alpha=alpha)
    # The computed capacity must be tight. Check by shrinking only the storage bound.
    require(cap > 0 and monthly_lp([path], theta=theta, alpha=alpha, cap=cap-1) is None, 'Slack storage')
    level, peak, levels, gaps = F(0), F(0), [], []
    for t, (q, m, h) in zip(TARGET, path, strict=True):
        row = snapshots[key+(j, t)]
        th, a, b, op, x, d, cl, div = (F(row[c]) for c in
            ('theta', 'alpha', 'capacity', 'opening', 'used', 'demand', 'closing', 'diverted'))
        near(th, theta, 1.e-10)
        near(a, alpha, 1.e-10)
        near(cap, b)
        near(q+h*a, d, 1.e-8)
        require(level == op and op+x == d+cl and x+div == m*th and min(x, div, cl) >= 0 and cl <= b,
                'Stock-flow identity')
        level, peak = cl, max(peak, cl)
        levels.append(cl)
        gaps.append(d-th*m)
    require(level == 0 and peak == b, 'Terminal surplus and attained bound')
    # Identify all reserve exhaustion intervals independently of the archived cuts.
    active = [[TARGET[i], TARGET[k]] for i in range(1, 13) for k in range(i, 13)
              if levels[i-1] == b and levels[k] == 0 and sum(gaps[i:k+1]) == b]
    require(active == expected_spans, 'Critical duration or tie changed')
    return b


def audit_region(paths, info):
    # Shared scalars with four independent calendars. Check the interior as well as all vertices.
    th = monthly_lp(paths, goal='theta')
    a = monthly_lp(paths, goal='alpha')
    in_band(th, info['theta_min'], 1.e-10)
    in_band(a, info['alpha_max'], 1.e-10)
    require(monthly_lp(paths, theta=th-1.e-5) is None and monthly_lp(paths, alpha=a+1.e-5) is None,
            'Prefix bound is not sharp')
    capacities = [monthly_lp(paths, theta=x, alpha=y) for x, y in [(1, 0), (th, 0), (1, a)]]
    for v, band in zip(capacities, info['capacity'], strict=True):
        in_band(v, band)
    near(monthly_lp(paths, theta=(2+th)/3, alpha=a/3), sum(capacities)/3)
    mid = monthly_lp(paths, theta=(1+th)/2, alpha=a/2)
    near(mid, (capacities[1]+capacities[2])/2)
    require(monthly_lp(paths, theta=(1+th)/2-1.e-5, alpha=a/2) is None, 'Prefix cut')
    # Positive headroom midway between zero extra use and the maximum common burden.
    near(monthly_lp(paths, goal='alpha', cap=(capacities[0]+capacities[2])/2), a/2, 1.e-9)
    near(monthly_lp(paths, goal='theta', cap=(capacities[0]+capacities[1])/2), (1+th)/2, 1.e-9)
    return th, a


def check_calendar(row, r, stocks, lag):
    t, i = r['month'], TARGET.index(r['month'])
    z = stocks[t]
    require(i and row['zero_dates'] == [[t, t]] and r['before'] == TARGET[i-1]
            and r['source'] == CAL[3+i-lag] and r['mixed'] == z['mixed_sign']
            and r['mixed_wide'] == z['wide_sign'] and r['external'] == z['ms_sign']
            and r['external_checked'] == (z['ms_checked'] == 'True'), 'Survey alignment')


def local(day, out):
    result = s.validate(read(s.OUT))
    require(result == read(out/'audit.json'), 'Certificate mismatch')
    paths, stocks = gather(day)
    def table(name):
        return rows(out/name, result['local_sha256'][name])
    def key(r):
        return float(r['pt']), int(r['side']), int(r['lag'])
    cuts = {(*key(r), r['start'], r['end']): r for r in table('cuts.csv')}
    snaps = {(*key(r), int(r['vertex']), r['month']): r for r in table('paths.csv')}
    require(len(cuts) == 1456 and len(snaps) == 1040, 'Duplicate or missing records')
    for panel in result['bands']:
        pt = panel['pt']
        common = {}
        for side, name in ((-1, 'favorable'), (1, 'adverse')):
            family = [paths[pt, side, lag] for lag in range(4)]
            common[side] = audit_region(family, panel[name])
        th, a = common[1]
        for lag, row in enumerate(panel['lags']):
            nominal = paths[pt, 0, lag]
            printed = monthly_lp([nominal])
            in_band(printed, row['zero_reported'])
            check_calendar(row, row['survey'][0], stocks, lag)
            peak = F(row['zero_reported'][0])
            require([[t, t] for t, (q, m, _) in zip(TARGET, nominal, strict=True) if q-m == peak]
                    == row['zero_dates'], 'Reported peak dates')
            stress = [paths[pt, 1, lag]]
            own_th, own_a = monthly_lp(stress, goal='theta'), monthly_lp(stress, goal='alpha')
            in_band(own_th, row['own']['theta_min'], 1.e-10)
            in_band(own_a, row['own']['alpha_max'], 1.e-10)
            vertices = [(1, 0), (th, 0), (1, a), (own_th, 0), (1, own_a)]
            ranges = row['buffer_at_vertices_t']+row['own']['buffer_at_limits_t']
            for side, name in ((-1, 'favorable'), (1, 'adverse')):
                k = pt, side, lag
                path = paths[k]
                audit_cuts(path, k, cuts)
                limit = monthly_lp([path], goal='alpha')
                near(limit, row['alpha_range'][int(side < 0)], .000001001)
                prefix = np.cumsum([float(q-m)+limit*float(h) for q, m, h in path])
                require([TARGET[i] for i in np.where(abs(prefix) < EPS)[0]] == row[name]['prefix'],
                        'Binding prefix date')
                spans = row[name]['tight'] + row[name]['own_tight']
                for j, (x, y) in enumerate(vertices):
                    B = audit_path(path, k, j, snaps, x, y, spans[j])
                    require(0 <= side*(F(ranges[j][int(side > 0)])-B) < 1, 'Non-outward rounding')
                    if side > 0 and j < 3:
                        in_band(B, row['adverse_vertex_t'][j])
                        require(all(v in spans[j] for v in row['persistent']), 'No shared tight interval')
                require(monthly_lp([path], cap=0) is None, 'No carry fails')
                if side > 0:
                    near(monthly_lp([path], theta=(th+2)/3, alpha=a/3),
                         sum(F(snaps[k+(i, TARGET[0])]['capacity']) for i in range(3))/3)
        print(f'{pt} pt: 4 lags, two corners, exact witnesses, finite-capacity LP and survey dates verified.')
    print('Reconstructed all 1,456 cuts and 1,040 monthly balances.')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
