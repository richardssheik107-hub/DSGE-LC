"""Portable tests, no reads of individual market or report rows."""
import copy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import spring_restart as sr


class SpringRestartTest(unittest.TestCase):
    def test_cross_month_calendar(self):
        self.assertEqual(sr.previous('2026-01'), '2025-12')
        self.assertEqual(sr.days('2024-02'), 29)
        self.assertEqual([sr.holiday(m) for m in ('2025-01', '2025-02', '2026-02')], [4, 4, 9])
        with self.assertRaises(ValueError):
            sr.calendar_change(['2025-02'], 1.1)

    def test_exposure_cancels_at_endpoints(self):
        for x in np.linspace(0, 1, 11):
            h25 = sr.calendar_change(['2025-01', '2025-02', '2025-03'], x)
            h26 = sr.calendar_change(['2026-02', '2026-03'], x)
            self.assertAlmostEqual(h25.sum(), 0)
            self.assertAlmostEqual(h26.sum(), 0)
            self.assertLessEqual(h25[1], sr.calendar_change(['2025-02'])[0]+1.e-12)

    def test_rounding_extremes(self):
        x, y = np.array([-1., 3., 7.]), np.array([0., 2., -1.])
        a, b = x-1, x+3
        covs = [sr.cov(np.array(vals), y) for vals in product(*zip(a, b))]
        np.testing.assert_allclose(sr.interval_cov(a, b, y), [min(covs), max(covs)])

    def test_public_reconciliation(self):
        r = sr.read(sr.CAT/'summary.json')
        sr.verify(r)
        bad = copy.deepcopy(r)
        bad['samples']['all']['model_plan'] += .01
        with self.assertRaises(ValueError):
            sr.verify(bad)
        self.assertEqual([r['samples'][k]['n'] for k in ('all', 'regular', 'q1', 'rest')], [22, 20, 6, 16])
        self.assertEqual(set(r['arms']), {'D', 'S', 'A', 'A0'})
        self.assertEqual(r['evidence']['disclosures'],
                         dict(downstream_only=True, planned_calendar_days=46, days_to_reopen=41))
        self.assertFalse(r['evidence']['weekly']['y2026']['feb19_observed'])
        self.assertAlmostEqual(sum(r['evidence']['weekly']['y2025']['rebound_mix'].values()), 1., places=6)

    def test_separate_information_dates(self):
        refs = sr.mapped(sr.rows(sr.CAT/'sources.csv'), 'id')
        self.assertLess(refs['lfp1']['issue'], '2026-02-24')
        self.assertGreater(refs['lfp1done']['issue'], '2026-02-24')
        self.assertNotIn('halt25', refs)
        self.assertIn('不采用', refs['h1']['event'])


if __name__ == '__main__':
    unittest.main()
