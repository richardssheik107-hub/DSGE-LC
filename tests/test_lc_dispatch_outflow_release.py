import unittest
import numpy as np

from scripts.lc_evidence import dispatch_outflow_release as out


class Exits(unittest.TestCase):
    def test_physical_balance_and_signed_change(self):
        z=dict(q=np.array([2.,4.]),prev_q=np.array([2.,3.]),physical=np.array([.99,1.99]),
               prev_physical=np.array([1.,1.]),picked=np.array([1.,1.]),flex=np.array([1.,2.]),
               gate=np.array([2.,3.]))
        d=dict(z,q=z['q']*2,prev_q=z['prev_q']+.1,flex=z['flex']+z['q'],gate=z['gate']+z['q'])
        for kind in out.TYPES:
            a,b=out.ratio(z,kind),out.ratio(d,kind)
            delta=out.change(a,b)
            np.testing.assert_allclose(delta[:,0],0.)
            np.testing.assert_allclose(delta[:,2],0.)
            np.testing.assert_allclose(delta[:,4],a[0]-b[0])
            np.testing.assert_allclose(out.change(b,a),-delta)
            self.assertTrue(np.all(delta[:,3]>0))
        np.testing.assert_allclose(out.ratio(z,'current')[0],[1.005,.7525])
        with self.assertRaises(AssertionError):
            out.ratio(dict(z,physical=z['physical']-.01),'current')

    def test_branch_holes_are_not_support(self):
        obs=np.repeat(np.array([[1.,.999,1.001]]),4,axis=0)
        data=[]
        for y in ([.9,1.1],[.9,.95],[1.1,1.2],[1.005,1.2]):
            x=np.asarray(y)
            data.append((x,np.column_stack([x,np.zeros((2,2))]),np.ones(2)))
        score=out.score(data,data,obs,np.ones(4,bool),.01)
        self.assertEqual((score['any_hit'],score['above'],score['below']),(1,1,1))
        self.assertEqual(score['mass'],.125)
        self.assertEqual(set(score['change'].values()),{0.})
