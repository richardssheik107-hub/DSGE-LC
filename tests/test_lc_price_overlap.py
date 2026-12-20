"""Small exact quote histories and the public 54e accounting identities."""
import unittest

import numpy as np

from scripts.lc_evidence import price_overlap as p


class PriceOverlap(unittest.TestCase):
    def setUp(self):
        self.prices = [np.array(x, float) for x in
                       ([98, 102], [103, 100, 111], [103], [101, 115], [99, 107, 112], [105, 116])]
        self.cpi = np.array([101, 102, 103, 104, 101, 100])
        self.q = np.array([.1, -.3, .2, .04])

    def rule(self, k=0):
        return p.decompose(self.prices, 95, self.cpi, k)

    def test_mean_reconstruction_and_first_quote_boundary(self):
        x = self.rule()
        s = [u.mean() for u in self.prices]
        np.testing.assert_allclose(x['price'], np.diff(np.log(s/self.cpi)), atol=1e-13)
        self.assertLess(x['error'].max(), 1e-13)
        daily = np.diff(np.log([102, 103, 100, 111]))
        np.testing.assert_allclose(x['dates'][0, 2:5], daily*[1, 2/3, 1/3])
        np.testing.assert_allclose(x['dates'][1, 2:5], daily*[0, 1/3, 2/3])
        # With one valid quote, no part of that monthly return is carried forward.
        self.assertEqual(x['dates'][2, 5], 0)
        self.assertGreater(abs(x['pieces'][:, 2]).max(), 0)
        alt = p.decompose(self.prices, 120, self.cpi, 0)
        np.testing.assert_array_equal(alt['dates'], x['dates'])

    def test_individual_pairs_and_price_quantity_associations(self):
        for rule in (0, 1):
            s = self.rule(rule)
            r = p.account(s, self.q)
            self.assertLess(p.level_check(self.prices, 95, self.cpi, rule, self.q, r), 1e-12)
            actual = np.zeros(3)
            for i, month in enumerate(s['month']):
                for j, other in enumerate(s['month']):
                    k = 0 if i == j else 1 if month == other else 2
                    actual[k] += np.cov(s['dates'][1:, i], s['dates'][:-1, j])[0, 1]
            np.testing.assert_allclose(actual/np.var(self.q, ddof=1),
                                       [r['parts'][k] for k in p.DAILY], atol=1e-13)
            for key, x in [('now', s['price'][1:]), ('lag', s['price'][:-1])]:
                self.assertAlmostEqual(np.corrcoef(x, self.q)[0, 1], sum(r[key]['terms'].values()))
            self.assertAlmostEqual(r['cov'], np.cov(s['price'][1:], s['price'][:-1])[0, 1]
                                   /np.var(self.q, ddof=1))
            self.assertAlmostEqual(r['cov'], sum(r['parts'].values()))

    def test_last_quote_centering_does_not_create_raw_overlap(self):
        x = self.rule(1)
        v = p.account(x, self.q)
        self.assertEqual(v['before_center']['same_date'], 0.)
        self.assertEqual(v['before_center']['within_month'], 0.)
        self.assertEqual(v['parts']['jensen'], 0.)
        returns = np.diff(np.log(np.r_[95, np.concatenate(self.prices)]))
        # Only complete interior quote months occur in both windows.
        overlap = (x['month'] >= 2) & (x['month'] < len(self.prices)-1)
        correction = np.sum(returns[overlap]**2)/(len(self.q)*np.sum((self.q-self.q.mean())**2))
        self.assertGreater(correction, 0.)
        self.assertAlmostEqual(v['parts']['same_date'], -correction)

    def test_no_re_differencing_when_deleting_a_pair(self):
        x = self.rule()
        omit, totals = p.sensitivity(x, self.q, 'average')
        for i, row in enumerate(omit):
            keep = np.arange(len(self.q)) != i
            cross = np.cov(x['price'][1:][keep], x['price'][:-1][keep])[0, 1]
            self.assertAlmostEqual(row['cov'], cross/np.var(self.q[keep], ddof=1))
        self.assertEqual(totals['cov']['positive'], sum(r['cov'] > 0 for r in omit))

    def test_invalid_clock_or_dates_and_zero_scale(self):
        for rule, group in [(2, [100]), (1, []), (0, [0., 4.]), (0, [np.nan])]:
            with self.assertRaises(ValueError):
                p.decompose([group, *self.prices[1:]], 100, self.cpi, rule)
        for x in (self.q[:-1], np.ones_like(self.q)):
            with self.assertRaises(ValueError):
                p.account(self.rule(), x)

    def test_public_calendar_and_tamper_detection(self):
        a = p.validate(p.read(p.OUT))
        mean, close = a['clocks']['average'], a['clocks']['last']
        self.assertEqual((a['quotes'], mean['n']), (584, 27))
        self.assertAlmostEqual(mean['cov'], .486591055839)
        self.assertAlmostEqual(close['cov'], .465827932043)
        self.assertEqual(mean['delete_one']['excluding_diagonal']['positive'], 27)
        self.assertAlmostEqual(mean['parts']['same_date'], .030921862926)
        mean['subtract']['same_date'] = 0.
        with self.assertRaises(ValueError):
            p.validate(a)


if __name__ == '__main__':
    unittest.main()
