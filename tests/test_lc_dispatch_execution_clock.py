import unittest
import numpy as np

from scripts.lc_evidence import dispatch_execution_clock as m


class TestSharedClock(unittest.TestCase):
    def test_overlap_and_gap(self):
        draw=np.arange(8,dtype=float)
        first=np.tile(draw,8)
        second=np.repeat(draw,8)
        a=m.collect(first,first,first)
        b=m.collect(second,second,second)
        mean,shared=m.cross([a,b],[1,2])
        np.testing.assert_allclose(mean+shared,0.,atol=1.e-10)
        _,gap=m.cross([a,b],[1,3])
        self.assertAlmostEqual(gap[0],5000*draw.var())

    def test_double_inheritance(self):
        first=np.arange(64,dtype=float)
        second=np.repeat(first,8)
        a=m.collect(first,first,first)
        b=m.collect(second,second,second)
        _,v=m.cross([a,b],[3,4])
        self.assertAlmostEqual(v[0],0.,places=9)

    def test_random(self):
        r=np.random.default_rng(765)
        a=[m.collect(*r.normal(size=(3,n))) for n in (64,512,64,64)]
        for q,h,e in m.cross(a,[10,11,12,15]):
            self.assertAlmostEqual(q,h+e)

    def test_bad(self):
        for n,days in [(512,[2,2]),(63,[2,3])]:
            with self.assertRaises(ValueError):
                m.cross([np.ones((n,4))]*2,days)
