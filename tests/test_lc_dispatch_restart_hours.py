from copy import deepcopy
import unittest
import numpy as np

from scripts.lc_evidence import dispatch_restart_hours as h
from tests.test_lc_dispatch_restart_joint import fixture


class Hours(unittest.TestCase):
    def test_merge_and_round(self):
        v=[[19.,19.17],[19.17,19.24],[20.01,20.71]]
        self.assertEqual(h.publish_bands(v,True),[[19.,19.3],[20.,20.8]])
        self.assertEqual(h.publish_bands(v,False),[[19.,19.2],[20.1,20.7]])
        with self.assertRaises(ValueError):
            h.bands([[25.,22.]])

    def test_ratio(self):
        v=np.array([[120.,30.,45.],[125.,35.,41.]])
        ref=h.composition(v,0.)
        self.assertGreater(ref,h.composition(v,.5))
        self.assertAlmostEqual(ref,h.composition(v*np.array([[3.],[.7]]),0.))

    def test_center_and_edges(self):
        b,c,a=fixture()
        b.qband=c.qband=[.9,1.1]
        mid,r,_,_,radius,*rest=h.inside(a,b,c,23.8,24.2,[.8,1.21])
        self.assertLess(23.8,mid)
        self.assertLess(mid,24.2)
        for days in (23.8,24.,24.2):
            h.capacity(b,a,h.clock(days))
            v=h.solve(b,a)
            self.assertTrue(np.all(abs(v.y-r.y)<=r.dy))
            change=v.Q-r.Q
            x=change[:8].repeat(8)
            y=change[8:]
            np.testing.assert_array_less(abs(np.r_[x,-x,y-.9*x,1.1*x-y,y,-y]),radius)
        with self.assertRaises(ValueError):
            h.inside(a,b,c,24.,23.,[.8,1.21])

    def test_public_decisions(self):
        o=h.read(h.PUBLIC)
        self.assertTrue(h.verify(o))
        for field,change in [('linear',.01),('separate',[False,True]),('inner',[[19.,27.]])]:
            u=deepcopy(o)
            u['result'][field]=change
            with self.assertRaises(ValueError):
                h.verify(u)
