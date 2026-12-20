"""Synthetic route calendars and public aggregate checks, without the source workbooks."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import route_calendar as rc


class RouteCalendar(unittest.TestCase):
    def setUp(self):
        self.dates = rc.months('2023-01', '2025-04')
        self.days = rc.calendar_days(self.dates)
        rng = np.random.default_rng(65)
        self.levels = rng.uniform(50, 120, size=(28, 3))
        self.prices = {}
        for kind in ('average', 'last'):
            g = rng.normal(size=28)
            self.prices[kind] = (g[1:].copy(), g[:-1].copy())

    def test_leap_year_and_calendar_gaps(self):
        self.assertEqual(self.days[1::12].tolist(), [28, 29, 28])
        with self.assertRaises(ValueError):
            rc.calendar_days(self.dates[:2]+self.dates[3:])

    def test_log_mean_equal_total_and_opposing_flows(self):
        levels = [[2., 7., 1.], [3., 4., 3.], [6., 8., 6.]]
        q, pieces = rc.split(levels)
        np.testing.assert_allclose(q, [0., np.log(2.)])
        np.testing.assert_allclose(pieces[0], [.1, -.3, .2])
        np.testing.assert_allclose(pieces[1], np.log(2.)*np.array([.3, .4, .3]))
        np.testing.assert_allclose(rc.split(np.asarray(levels)*1000)[1], pieces)
        for bad in (0, np.nan, np.inf):
            other = deepcopy(levels)
            other[1][0] = bad
            with self.assertRaises(ValueError):
                rc.split(other)

    def test_masks_preserve_original_growth_and_lag(self):
        result, detail = rc.compare(self.levels, self.dates, self.prices)
        self.assertEqual(len(detail['delete_one.csv']), 2*2*2*27)
        self.assertEqual(len(detail['contributions.csv']), 2*2*2*27)
        outside = np.array([int(m[-2:]) > 3 for m in self.dates[1:]])
        for name, prices in self.prices.items():
            z = result[name]['outside_q1']
            self.assertEqual(z['n'], 19)
            for key, levels in [('monthly', self.levels), ('daily', self.levels/self.days[:, None])]:
                total = levels.sum(1)
                q = np.diff(np.log(total))
                # Equivalent Divisia formula via route and aggregate logarithmic means.
                ratios = np.diff(levels, axis=0)/np.diff(np.log(levels), axis=0)
                weight = ratios/(np.diff(total)/q)[:, None]
                change = weight*np.diff(np.log(levels), axis=0)
                for clock, p in zip(rc.CLOCKS, prices):
                    self.assertAlmostEqual(z[key][clock]['total'], np.corrcoef(q[outside], p[outside])[0, 1])
                    for j, route in enumerate(rc.ROUTES):
                        cov = np.cov(p[outside], change[outside, j], ddof=1)[0, 1]
                        denominator = np.std(p[outside], ddof=1)*np.std(q[outside], ddof=1)
                        self.assertAlmostEqual(z[key][clock][route], cov/denominator)
                    selected = [r for r in detail['delete_one.csv'] if
                                (r['price'], r['volume'], r['clock']) == (name, key, clock)]
                    for r in selected:
                        mask = np.array(self.dates[1:]) != r['omitted']
                        self.assertAlmostEqual(r['total'], np.corrcoef(p[mask], q[mask])[0, 1])

    def test_duration_and_rescaling_are_distinct(self):
        z = rc.measures(self.levels, self.days)
        days_change = np.diff(np.log(self.days))
        np.testing.assert_allclose(z['monthly'][0]-z['daily'][0], days_change, atol=1e-13)
        prices = self.prices['average']
        r, _ = rc.sample(z, prices, np.ones(27, dtype=bool))
        for label, price in zip(rc.CLOCKS, prices):
            effect = r['bridge'][label]
            raw = np.cov(price, days_change)[0, 1]/np.std(price, ddof=1)/r['monthly']['sd']
            self.assertAlmostEqual(effect['calendar'], raw)
            self.assertAlmostEqual(effect['difference'], effect['rescaling']-raw)
        constant = rc.measures(self.levels, np.full(28, 30))
        np.testing.assert_allclose(constant['daily'][1], constant['monthly'][1], atol=1e-13)

    def test_inconsistent_price_lag_or_constant_quantity(self):
        self.prices['last'][0][3] += .3
        with self.assertRaises(ValueError):
            rc.compare(self.levels, self.dates, self.prices)
        with self.assertRaises(ValueError):
            rc.contribution(np.arange(4), np.ones(4), np.zeros((4, 3)))

    def test_public_comparison_to_64c_and_tampering(self):
        original = rc.validate(rc.read(rc.OUT))
        mean = original['cases']['average']
        self.assertAlmostEqual(mean['full']['monthly']['now']['total'], .46390613933)
        self.assertAlmostEqual(mean['full']['daily']['lag']['total'], .47586154237)
        self.assertEqual(mean['leave']['monthly']['now']['total']['positive'], 27)
        for table, key in [('monthly', 'sc'), ('bridge', 'calendar')]:
            altered = deepcopy(original)
            altered['cases']['last']['full'][table]['now'][key] += .01
            with self.assertRaises(ValueError):
                rc.validate(altered)


if __name__ == '__main__':
    unittest.main()
