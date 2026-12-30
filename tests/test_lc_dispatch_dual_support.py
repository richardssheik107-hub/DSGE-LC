"""The relaxed #999 support bound must survive degenerate price geometries."""
import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import dispatch_dual_support as model
from scripts.lc_evidence.record import read


class QuoteSupport(unittest.TestCase):
    def setUp(self):
        self.u = np.zeros(6)
        self.v = np.zeros(6)
        self.v[5] = .08  # unconstrained starting point in the outer check only

    def test_singleton_duplicates_and_collinear(self):
        for xy in ([[0.,0.]],[[0.,0.]]*8,[[x,x] for x in (-.5,.5,.25,-.25)]):
            r = model.outer(np.array(xy),self.u,self.v)
            self.assertTrue(r['possible'])
            self.assertLess(r['width'],1.e-10)

    def test_same_spot_error_closed_and_open_gap(self):
        z = np.array([[-.03,.03],[-.032,.032],[-.04,.03]])
        self.assertTrue(model.outer(z,self.u,self.v)['possible'])
        z[0,1] += .0001
        r = model.outer(z,self.u,self.v)
        np.testing.assert_array_equal(r['single'],[0.,0.])
        self.assertFalse(r['possible'])
        self.assertAlmostEqual(r['shift'],.00005,places=9)

    def test_different_weights_per_leg_are_not_executable(self):
        # The mean log quote is zero. The level hull lies strictly above the box.
        z = np.array([[-.4,.4],[.4,-.4],[.5,.5]])
        r = model.outer(z,self.u,self.v)
        self.assertFalse(r['possible'])
        np.testing.assert_array_equal(r['single'],[0.,0.])
        self.assertGreater(r['width'],.01)

    def test_branch_and_repricing_must_match(self):
        a = np.zeros((8,6))
        b = np.zeros((8,8,6))
        b[:4,:,2] = .02
        b[4:,:,5] = .03
        s = model.paths(np.zeros((8,2)),a,b,self.u,self.u)
        self.assertEqual(s['codes']['hits'],32)
        self.assertEqual(s['material']['hits'],32)
        self.assertEqual(s['joint']['hits'],0)
        self.assertAlmostEqual(s['joint']['width'],.02)

    def test_real_arms_relaxation_and_tampering(self):
        r = read(model.PUBLIC)
        self.assertTrue(model.verify(r))
        for d,z in r['cases'].items():
            for q in z.values():
                self.assertFalse(q['close']['two_levels']['possible'])
                self.assertTrue(q['settle']['two_levels']['possible'])
                self.assertEqual(q['settle']['january']['possible'],d=='2026-02')
                for mark in model.MARKS:
                    self.assertEqual(q[mark]['paths']['free_spot']['hits'],0)
                    self.assertEqual(q[mark]['paths']['material']['hits'],0)
        for k in ('january','two_levels'):
            x = deepcopy(r)
            x['cases']['2026-02']['dual']['settle'][k]['possible'] = False
            with self.assertRaises(ValueError):
                model.verify(x)


if __name__=='__main__':
    unittest.main()
