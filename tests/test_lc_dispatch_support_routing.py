import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_routing as s


class Lots(unittest.TestCase):
    @staticmethod
    def panel(n=3,change=1.):
        i,c = .2,.4
        w,reserve = .09375*c,.25*c/.99
        stock,gate = i+reserve+w,c-.01*w
        batch = .75*c+reserve
        f = 1.-batch-.01*i
        v = np.array([[1.,stock,stock,gate,f,i,w,w,reserve,batch,f]]*n)
        return v,np.array([[[change-.01,.99],[change+.01,1.01]]]*n)

    def test_same_history(self):
        v,_ = self.panel()
        panel = [v[i:i+1].repeat(8**i,axis=0) for i in range(3)]
        joined = s.join(panel)
        s.book.eq(joined,np.tile(v,(64,1,1)))
        panel[-1][9,5] += .01
        with self.assertRaises(ValueError):
            s.join(panel)

    def test_original(self):
        for n in (2,3):
            for rule in s.lots.VARIANTS:
                v,bands = self.panel(n)
                z = s.lots.solve(v,bands,rule)
                out,runs,_,_ = s.lots.replay(v,bands,rule,z)
                self.assertEqual(runs,1)
                self.assertLessEqual(out.max(),s.EPS)

    def test_added_and_cut(self):
        for target,rate in ((1,1.15),(2,.95)):
            v,bands = self.panel(3,rate)
            for mode in s.lots.VARIANTS:
                z = s.lots.solve(v,bands,mode)
                out,runs,_,_ = s.lots.replay(v,bands,mode,z)
                self.assertEqual(runs,3)
                self.assertGreater(out[target,0],.01)
                self.assertLessEqual(out[3-target,1],s.EPS)

    def test_cannot_make_batch(self):
        v,bands = self.panel(3,.5)
        z = s.lots.solve(v,bands,'open')
        self.assertIsNone(s.lots.replay(v,bands,'open',z)[0])
        z[0,1:] = 0.
        with self.assertRaises(ValueError):
            s.lots.replay(v,bands,'open',z)

    def test_late_loss_and_advance(self):
        v,bands = self.panel(2)
        y = np.ones(2)
        f = v[:,4]
        m = .08
        assign = np.array([[0.,0.],[f[0]-m,m],[m,f[1]-m]])
        zero = np.zeros(2)
        # Swapping two equal quantities leaves the first gate unchanged, but only the
        # deferred lot loses units in the warehouse.
        inv = v[:,5]+[0.,.01*m]
        z = np.r_[y,inv,v[:,7],zero,zero,zero,assign.ravel()]
        self.assertLess(s.lots.physical(v,bands,'open',z),s.EPS)
        z[3] -= .01*m
        with self.assertRaises(ValueError):
            s.lots.physical(v,bands,'open',z)

    def test_no_ghost_backlog(self):
        v,bands = self.panel(2)
        f = v[:,4]
        zero = np.zeros(2)
        assign = np.array([[0.,0.],[f[0]-.25,.25],[.25,f[1]-.25]])
        z = np.r_[np.ones(2),v[:,5]+[0.,.0025],v[:,7],zero,zero,zero,assign.ravel()]
        with self.assertRaises(ValueError):
            s.lots.physical(v,bands,'open',z)

    def test_wrong_dual(self):
        v,bands = self.panel(2,1.25)
        z = s.lots.solve(v,bands,'open')
        z[0,z.shape[1]//2:] = 0.
        with self.assertRaises(ValueError):
            s.lots.replay(v,bands,'open',z)

    def test_published(self):
        s.verify(s.read(s.PUBLIC))
