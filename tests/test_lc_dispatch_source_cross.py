import unittest
import numpy as np
from scripts.lc_evidence import dispatch_source_cross as s


def fixture(output):
    q=np.array(output)
    v=np.array([1.,q[0],.3,.3,q[1],.3])
    b=np.full((1,2),.3)
    return (dict(q=q[None,:],prev_physical=b,physical=b,free=.5*b,batch=.4+0*b,
                 picked=.4+0*b,flex=.597+0*b), (v,v-.0001,v+.0001))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset=getattr(_Highs,'resetGlobalScheduler',None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset,True)

    def test_mixing_precedes_normalization(self):
        raw=(np.array([10,1,12,1,4,.5,5,.5]),np.array([12,1,15,1,5,.5,6,.5]))
        other=tuple(3*r for r in raw)
        boxes=s.crossed(raw,other)
        np.testing.assert_allclose(boxes['SS'],boxes['TT'])
        np.testing.assert_allclose(boxes['ST'][0],[1,1.2,1.2,1.5,1.5,1.8])
        np.testing.assert_allclose(boxes['TS'][0],[1,1.2,4/30,5/30,1.5,.2])
        self.assertAlmostEqual(boxes['ST'][1][2],1.05)
        self.assertAlmostEqual(boxes['TS'][2][2],.15)

    def test_separate_stages(self):
        for y,sign,expected in [((1.05,.98),(1,-1,1),2),
                                ((1.05,.98),(1,1,1),1),
                                ((.35,1.),(0,0,0),0)]:
            x,box=fixture(y)
            z=s.status(x,box,sign)
            self.assertEqual(z[:,0].tolist(),[expected,expected])
            self.assertTrue(s.independent(x,box,sign,z)[0]>=expected)

    def test_cumulative_direction(self):
        x,box=fixture((1.05,.98))
        for last,expected in ((-1,1),(0,2)):
            sign=(1,-1,last)
            z=s.status(x,box,sign)
            s.independent(x,box,sign,z)
            self.assertEqual(z[0,0],expected)

    def test_non_additive(self):
        x,box=fixture((1.,1.))
        for v in box:
            v[5]=.05
        self.assertEqual(s.protected(x,box)[0],2)
        self.assertEqual(s.status(x,box,(1,1,1))[1,0],0)

    def test_mixed_histories(self):
        code=np.array([[2,2,1],[1,2,2],[2,2,0],[0,2,1]])
        hist=s.patterns(code)
        self.assertEqual(hist,{'2120':1,'2222':1,'1201':1})
        pairs=s.tabulate(hist)
        self.assertEqual(pairs['SS_TT'],[[0,0,0],[0,1,0],[1,0,1]])
        self.assertEqual(pairs['ST_TS'][2],[1,0,1])
        self.assertEqual(len(pairs),6)

    def test_observation_box_relaxation(self):
        x,box=fixture((1.05,.98))
        mid=box[0]
        wide=(mid,mid-.02,mid+.02)
        sign=(1,1,1)
        z=s.status(x,wide,sign)
        self.assertEqual(z[:,0].tolist(),[1,2])
        self.assertEqual(s.independent(x,wide,sign,z)[0],2)

    def test_window_weight(self):
        sample={'a':{k:{'2222':3} for k in s.MODES},'b':{k:{'1111':1} for k in s.MODES}}
        v=s.summarize(sample)['rounded']['totals']['SS']
        self.assertEqual(v['count'],[0,1,3])
        self.assertEqual(v['weight'],[0,.5,.5])
        self.assertEqual(v['windows'],1)
