"""Portable checks on public quantities, tight bounds and the event chronology."""

from copy import deepcopy
from fractions import Fraction
from itertools import product
import unittest

from scripts.lc_evidence import restart_event as ev


class RestartEventTests(unittest.TestCase):
    def test_published_record(self):
        v = ev.validate(ev.read(ev.OUT))
        r = v['results']
        self.assertEqual(r['national']['change'], 7741)
        self.assertEqual(r['national']['announced_change'], 3600)
        self.assertEqual(r['national']['surprise'], 4141)
        self.assertEqual(r['national']['parallel_change'], 3000)
        self.assertEqual(v['table_sizes'], {'bounds.csv':45, 'existence_only.csv':31, 'sources.csv':20})
        self.assertIsNone(r['routes']['recycle']['operating'])
        self.assertEqual([k for k in ev.ROUTES[:3] if r['routes'][k]['operating']
                          ['monthly_constant_possible']], ['sc','salt'])
        self.assertFalse(any(r['routes'][k]['operating']['daily_constant_possible']
                             for k in ev.ROUTES[:3]))

    def test_prior_only(self):
        sources = ev.read(ev.REF)['sources']
        self.assertEqual(sources['mysteel2306.pdf']['role'], 'file_creation_only')
        self.assertEqual(sources['tq0608.html']['role'], 'prior_secondary')
        self.assertEqual(sources['tq0831.pdf']['role'], 'follow_up')
        for key in ('TH2310.pdf','SMM2306.html','mysteel2306.pdf','mica0630.pdf'):
            records = deepcopy(sources)
            records[key]['role'] = 'prior'
            with self.assertRaises(ValueError):
                ev.timeline(records)

    def test_all_subsets_by_small_exhaustive_search(self):
        # The integer simplex has integer vertices for these three floors.
        prior = [31, 31, 31, 31]
        actual = [31, 32, 33, 35]
        forecast = 127
        for case in ('monthly','daily'):
            floor = 30 if case=='daily' else 31
            budgets = [x for x in product(range(floor, forecast-3*floor+1), repeat=4)
                       if sum(x)==forecast]
            table, _ = ev.route_bounds(prior,actual,forecast,case)
            for g in table:
                members = [ev.ROUTES.index(k) for k in g['subset'].split('+')]
                nets = [sum(actual[i]-x[i] for i in members) for x in budgets]
                self.assertEqual([min(nets),max(nets)], [g['min_net'],g['max_net']])
                self.assertEqual(g['sufficient'], any(all(
                    (x[i]<=actual[i] if i in members else x[i]==actual[i]) for i in range(4))
                    for x in budgets))

    def test_timing_and_group_assumptions(self):
        f = ev.read(ev.OUT)['facts']
        s = ev.analyze(f)[0]['cases']
        self.assertEqual(s['nonnegative']['possible_singles'], list(ev.ROUTES))
        self.assertFalse(s['daily']['possible_singles'])
        self.assertFalse(s['monthly']['possible_singles'])
        self.assertEqual(s['monthly']['sufficient_pairs'], ['mica+recycle', 'salt+recycle'])
        self.assertEqual(s['daily']['sufficient_pairs'],
                         ['sc+recycle','mica+salt','mica+recycle','salt+recycle'])
        self.assertEqual(s['monthly']['net_ranges']['sc+mica'], [-303.,3297.])
        self.assertEqual(s['monthly']['net_ranges']['salt+recycle'], [844.,4444.])
        self.assertAlmostEqual(s['daily']['net_ranges']['salt+recycle'][0], 844-19771/31)
        self.assertLess(s['nonnegative']['net_ranges']['salt+recycle'][0], 0)

    def test_constructive_allocations(self):
        f = ev.read(ev.OUT)['facts']
        for case, factor in ev.FLOORS.items():
            _, proofs = ev.route_bounds(*f['q'], f['plan'], case)
            for g in proofs:
                plans = [Fraction(g[k+'_planned']) for k in ev.ROUTES]
                self.assertEqual(sum(plans), 36982)
                for i,k in enumerate(ev.ROUTES):
                    self.assertGreaterEqual(plans[i], factor*f['q'][0][i])
                    self.assertEqual(plans[i]+Fraction(g[k+'_error']), f['q'][1][i])
                    if k not in g['subset'].split('+'):
                        self.assertEqual(plans[i], f['q'][1][i])

    def test_ore_only_break_even(self):
        daily = ev.mineral_test(19771, 18055, 36982, 'daily')
        self.assertAlmostEqual(daily['shift_to_break_even'], 213.1)
        self.assertLess(ev.mineral_test(19557, 18055, 36982, 'daily')['min_other_net'], 0)
        self.assertGreater(ev.mineral_test(19558, 18055, 36982, 'daily')['min_other_net'], 0)
        self.assertEqual(ev.mineral_test(18927,18055,36982,'monthly')['min_other_net'], 0)

    def test_rounding_and_bad_inputs(self):
        d = ev.rate_check(8452,10489,37,43)
        self.assertGreater(d['residual_bounds'][0], 380)
        self.assertLess(d['residual_bounds'][1], 858)
        for a, b in product([36.5,37.,37.5], [42.5,43.,43.5]):
            actual = (a+b)*(10489/b-8452/a)/2
            self.assertLessEqual(d['residual_bounds'][0]-1e-8, actual)
            self.assertGreaterEqual(d['residual_bounds'][1]+1e-8, actual)
        with self.assertRaises(ValueError):
            ev.rate_check(12,15,0,1)
        with self.assertRaises(ValueError):
            ev.route_bounds([2]*4,[4]*4,7,'monthly')

    def test_tampered_summary(self):
        report = ev.read(ev.OUT)
        report['results']['cases']['daily']['sufficient_pairs'].append('sc+mica')
        with self.assertRaises(ValueError):
            ev.validate(report)


if __name__=='__main__':
    unittest.main()
