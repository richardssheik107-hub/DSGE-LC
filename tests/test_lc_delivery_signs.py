"""Independent calendar and covariance examples, no protected source data."""
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import delivery_signs as s


def example(layers=2,scale=2.):
    rows = np.array(list(product((-1.,1.),repeat=3*layers)))
    p,q = rows[:,0],rows[:,-3]
    levels = np.column_stack((scale*p,-scale*p,q,q))
    changes = np.column_stack((q-scale*p,q+scale*p,p+q,p-q))
    z = s.changes(changes,levels)
    z.update(split_average=[0.]*4,split_cov=[[0.,0.],[0.,1.-scale**2]])
    return z


class Tests(unittest.TestCase):
    def test_new_basis(self):
        s.check_order()
        z = example()
        np.testing.assert_allclose(z['terms'],[-4.,1.,0.,0.],atol=1.e-13)
        self.assertAlmostEqual(z['parts']['first'],-4.)
        self.assertAlmostEqual(z['parts']['last'],1.)
        self.assertAlmostEqual(z['parts']['interaction'],0.)
        self.assertAlmostEqual(z['single']['1_demand'],-4.)
        self.assertAlmostEqual(z['single']['2_demand'],1.)

    def test_identical_child_opposite_response(self):
        x,y = example(scale=0.),example(scale=2.)
        self.assertEqual(x['directions'],[1.,0.,0.])
        self.assertEqual(y['directions'],[0.,1.,0.])
        self.assertAlmostEqual(x['cov'][0][1],1.)
        self.assertAlmostEqual(y['cov'][0][1],-3.)

    def test_equal_dates_not_equal_row_counts(self):
        a,b = '2026-02',s.news.DELAYED
        z = {a:example(2,0.),b:example(3,2.)}
        obs = {d:dict(spot=1.,primary=-1.,steel=1.,prev=0.,g=0.,stock=0.,basis=0.) for d in z}
        out = s.aggregate(z,obs,[a,b])
        self.assertAlmostEqual(out['model']['total'][0][1],-1.)
        self.assertAlmostEqual(out['model']['single']['last']['demand'],1.)
        self.assertEqual(out['model']['branch_direction'],[.5,.5,0.])
        self.assertEqual(out['market']['steel']['direction'],[1.,0.,0.])
        self.assertEqual(out['market']['primary']['direction'],[0.,1.,0.])
        self.assertEqual(s.erase(z,obs,[a,b],'span')[a]['included'],[])

    def test_product_not_individual_dead_band(self):
        # Two non-zero signs whose product would be classified as zero.
        z = s.direction(np.array([[1.e-6,-1.e-6],[0.,1.],[1.e-11,1.],[2.,3.]]))
        np.testing.assert_allclose(z,[.25,.25,.5])

    def test_shared_month_clock(self):
        days = ['2025-10','2025-11','2025-12','2026-01','2026-02','2026-03']
        both = {k:s.deletion.dependencies(days[-1],k) for k in ('span','adjacent')}
        self.assertEqual(both['span'],set(days[-4:]))
        self.assertEqual(both['adjacent'],set(days[-2:]))

    def test_mismatch(self):
        with self.assertRaises(AssertionError):
            s.changes(np.ones((64,2)),np.ones((64,4)))
