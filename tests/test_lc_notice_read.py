"""Test dated information, individual branches and the saved aggregate report."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import notice_read as nr
from scripts.lc_evidence.record import read


class News(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        key = nr.nt.PLAN['roles']['reference']
        m = cls.m = nr.fa.fj.model(nr.fa.fj.CASES[key])
        m.base = m.center.copy()

    def test_grouping_and_event_clock(self):
        m = self.m
        x = m.base[None].copy()
        v = np.zeros((9, 26))
        v[:, 0] = np.arange(9)*.0005
        top, children = nr.choices(m, v)
        self.assertAlmostEqual(top[0][0, 0], m.c0.q)
        for j, eps in enumerate(m.eps):
            group = 1+np.dot((eps[:3]+1)/2, [4, 2, 1])
            self.assertAlmostEqual(children[0][j, 0], m.c0.q*(1.+group*.0005))
        z, y, event = nr.tree(m, x, 'both_known', v)
        self.assertEqual(y.shape, (1, 16, m.ns))
        np.testing.assert_array_equal(z['availability'], m.usable)
        self.assertEqual(z['window'][0], 0.)
        np.testing.assert_allclose(event['availability'][:, 1], m.usable*.85)
        np.testing.assert_allclose(event['window'], m.c0.q*.20)
        np.testing.assert_allclose(y[0, :, 18], z['inv'][0])
        np.testing.assert_allclose(y[0, :, 17], z['planned'][0])
        np.testing.assert_allclose(children[1].sum(1), 0.)

    def test_surprise_keeps_prior_decision_and_beliefs(self):
        m = self.m
        x = m.base[None].copy()
        x[0, :4] += m.eps[0]*m.p.shock_scales
        grid = np.zeros((9, 26))
        z, y, normal = nr.tree(m, x, 'base_known', grid)
        _, _, hit = nr.tree(m, x, 'regular_surprise', grid)
        expected = nr.ca.audit(m, x, z, y, normal)[0]['raw']['stock_interior']
        wrong = nr.ca.audit(m, x, z, y, hit)[0]['raw']['stock_interior']
        self.assertGreater(abs(expected-wrong), .001)
        for mode, want in [('known', wrong), ('surprise', expected)]:
            _, belief = nr.information('regular_'+mode, hit, normal)
            row = nr.ca.audit(m, x, z, y, belief)[0]
            self.assertAlmostEqual(row['raw']['stock_interior'], want)

    def test_untouched_residuals_and_coverage(self):
        report = nr.validate(read(nr.OUT))
        self.assertEqual(len(report['groups'])*len(nr.TAGS), 28)
        item = report['groups']['reference_0']['results']['both_surprise']
        copy = deepcopy(item)
        copy['lock'] = 1.e-7
        self.assertFalse(nr.passed(copy))
        copy = deepcopy(item)
        copy['terminal']['slack'] = -.01
        self.assertFalse(nr.passed(copy))
        copy = deepcopy(item)
        copy['probes']['peak'] = 2.e-8
        self.assertFalse(nr.passed(copy))
        for key, val in [('info', 'both_surprise'), ('passed', not item['passed'])]:
            bad = deepcopy(report)
            bad['groups']['reference_0']['results']['both_surprise'][key] = val
            with self.assertRaises(ValueError):
                nr.validate(bad)
        bad = deepcopy(report)
        bad['groups']['reference_0']['results']['both_known']['event']['n'] -= 1
        with self.assertRaises(ValueError):
            nr.validate(bad)


if __name__ == '__main__':
    unittest.main()
