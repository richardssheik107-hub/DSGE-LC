import unittest

import numpy as np

from scripts.lc_evidence import dispatch_quote_report as report


class TestQuoteReport(unittest.TestCase):
    def test_sign_not_large(self):
        y = np.full((3,4),.02)
        before = np.full((3,5),.003)
        a = before.copy()
        a[2,1] *= -1.
        m = report.screening(y,before,before,a)
        self.assertEqual(m['output_hits'],[3,3,2])
        self.assertFalse(m['difference'])
        self.assertEqual(m['tangent_disagreements'],1)
        self.assertEqual(m['tangent_max_abs'][1],.006)

    def test_prior_plan_not_primary(self):
        y = np.full((3,4),.01)
        before = np.full((3,5),.02)
        after = before.copy()
        after[0,4] *= -1
        self.assertFalse(report.screening(y,before,after,after)['difference'])
        after[0,2] += .012
        self.assertTrue(report.screening(y,before,after,after)['difference'])

    def test_no_missing_opening(self):
        data = report.read(report.PUBLIC)
        self.assertTrue(report.verify(data)['changed'])
        data['accepted']-=1
        with self.assertRaisesRegex(ValueError,'incomplete group'):
            report.verify(data)

    def test_calendar(self):
        self.assertEqual(report.DAYS,('2024-10','2025-05','2026-03'))
        self.assertEqual(len(report.case.signature()),64)
        a = np.ones((2,5))
        with self.assertRaisesRegex(ValueError,'three logged controls'):
            report.screening(a[:,:4],a,a,a)
