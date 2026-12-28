import unittest
import numpy as np
from scripts.lc_evidence import (dispatch_draw_release as d, dispatch_forward_release as f,
                                 dispatch_spread_release as s)


class DrawPanel(unittest.TestCase):
    def test_couplings_and_overlap(self):
        z=np.array([1.,-1.]*32)
        y=np.array([1.,-1.]*4).repeat(8)
        a=d.analytic([np.column_stack([z,z]),np.column_stack([y,y])],[2,3])
        self.assertAlmostEqual(a['calendar'],0.)
        self.assertAlmostEqual(a['independent'],.5)
        self.assertAlmostEqual(a['rank']['sum'],0.)
        self.assertEqual(a['local_interval'],[0.,1.])
        self.assertEqual(a['any_interval'],[0.,1.])

    def test_direction_and_distance_use_one_row(self):
        x=np.array([[.2,.3,.4,.5],[.1,.2,.3,.4]])
        truth=np.array([[.2,.3,.4,.5],[.1,.2,.4,.5]])
        stock,builds,events=d.events([x,x],truth)
        self.assertTrue(builds.all() and all(k.all() for k in stock))
        self.assertTrue(events[0].any())
        self.assertFalse(events[1].any())

    def test_plan_clock(self):
        rows=dict(q=np.array([1.,2.,1.]),current_plan=np.ones(3),
                  next_plan=np.array([1.,2.,1.]))
        m=f.compare(f.plans(rows))
        self.assertAlmostEqual(m['cov'][0],m['sd'][0]**2)
        self.assertAlmostEqual(m['cov'][1],0.)

    def test_rounding_uses_same_address(self):
        x=np.array([[.011,-.1,-.111],[.02,.1,.08]])
        z=np.array([.011,.1,.08])
        np.testing.assert_array_equal(s.hits(x,z,z,.001),[[1,1,1,0],[1,1,1,0]])
        x=np.array([[.004,.004,0.]])
        z=np.zeros(3)
        np.testing.assert_array_equal(s.hits(x,z,z,.01),[[1,1,1,1],[0,0,1,0]])
