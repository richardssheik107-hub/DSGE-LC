"""Public checks on the finite invoice counterexamples; no private tape required."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import feed_invoice_path as audit
from scripts.lc_evidence.record import read


class InvoiceStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = audit.validate(read(audit.OUT))
        cls.old = read(audit.bound.OUT)['cases']

    def test_linear_crossing_and_chronology(self):
        signs = np.array(list(product([-1., 1.], repeat=4)))
        for key, case in self.v['cases'].items():
            r = self.old[key]
            q = np.asarray(r['terms'])
            for tag, test in case['paths'].items():
                n = test['n']
                rows = q[:n][::-1]*signs[test['tape']]
                self.assertLessEqual(rows.max(), 0.)
                net = r['ref']-r['storage']+rows.sum()
                self.assertAlmostEqual(net, test['linear_endpoint'], places=12)
                self.assertLess(net, 0.)
                if tag == 'crossing':
                    self.assertGreaterEqual(net-rows[0].sum(), 0.)
                else:
                    self.assertEqual(test['tape'], [1]*10+[3]*8+[11, 9])

    def test_fixed_policy_endpoints(self):
        cases = list(self.v['cases'].values())
        self.assertEqual([r['paths']['crossing']['n'] for r in cases], [14, 15, 15, 16])
        paths = [s for r in cases for s in r['paths'].values()]
        self.assertEqual(sum(s['passed'] for s in paths), 140)
        self.assertLess(max(s['peak'] for s in paths), 5.37e-9)
        self.assertGreater(min(s['min_gap'] for s in paths), .01989)
        for r in cases:
            first, late = r['paths']['crossing'], r['paths']['common']
            self.assertGreater(first['min_without_fee'], 0.)
            self.assertEqual(late['negative'], 1)
            self.assertLess(late['last_without_fee'], 0.)
            self.assertAlmostEqual(late['last_without_fee'], late['min_without_fee'], places=12)
        np.testing.assert_allclose([r['paths']['common']['last_without_fee'] for r in cases],
                                   [-.000102437925, -.000073560997, -.000085230557, -.000050350301],
                                   atol=1.e-11, rtol=0.)

    def test_reject_changed_tape_or_residual(self):
        for field, value in [('tape', [1]*20), ('peak', 1.1e-8), ('passed', 19)]:
            bad = deepcopy(self.v)
            next(iter(bad['cases'].values()))['paths']['common'][field] = value
            with self.assertRaises(ValueError):
                audit.validate(bad)


if __name__ == '__main__':
    unittest.main()
