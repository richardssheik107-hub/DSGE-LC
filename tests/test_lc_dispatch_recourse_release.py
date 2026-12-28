import unittest
import numpy as np
from scripts.lc_evidence import dispatch_recourse_release as rec


class ContinuedStock(unittest.TestCase):
    def test_worst_branch_and_terminal_absorption(self):
        o=np.full(8,2.)
        a=u=np.full((8,2),2.)
        room=np.zeros_like(u)
        b=np.full_like(a,2.)
        f=np.full(8,2.)
        f[-1]=1.
        out=rec.per_pair(o,a,u,room,b,f)
        np.testing.assert_equal(out[:,0],1.)
        np.testing.assert_equal(out[:,1],.5)
        np.testing.assert_equal(out[:,2],[.5]*7+[.25])
        np.testing.assert_equal(out[:,3],.25)
        np.testing.assert_equal(out[:,4],0.)
        self.assertEqual(rec.per_pair(o,a,u,u,b,f)[:,4].sum(),8)

    def test_touching_zero_excludes_the_endpoint(self):
        o=np.full(8,2.)
        u=np.ones((8,2))
        b=np.full_like(u,2.)
        out=rec.per_pair(o,u,u,0.*u,b,o)
        np.testing.assert_equal(out[:,3],1.)
        np.testing.assert_equal(out[:,4],0.)
