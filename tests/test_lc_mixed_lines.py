import unittest

import numpy as np

from scripts.lc_evidence import mixed_lines as m


class MixedLines(unittest.TestCase):
    def setUp(self):
        self.obj = m.mr.Margins(m.mr.design('214_buffer'))
        self.w = self.obj.shares
        self.poly = m.matrix(self.obj,self.w,'III')

    def test_rates(self):
        obj = self.obj
        a,t,y,h = 1/obj.r0,obj.ded,.002,.001
        x = np.array([a,t,y,h])
        rate = obj.r0+(h-obj.expo*y)/obj.slopes/a
        for s in (-.07,.03):
            w = self.w+np.array([-s,s,0.])
            Q = (w-obj.ded*obj.mix)*a*rate+obj.mix*t
            np.testing.assert_allclose((self.poly[2]+s*self.poly[3])@x,Q,atol=1.e-13)
            self.assertAlmostEqual(Q[2],(self.poly[2]@x)[2])
            self.assertGreater(abs(Q.sum()-(self.poly[2]@x).sum()),1.e-9)

    def test_exact_and_hull(self):
        obj = self.obj
        for shift in [-.07,.07]:
            x = np.array([1/obj.r0,obj.ded,0.,0.])
            s = self.w+shift*np.array([-1.,1.,0.])
            v = (s,s)
            e,w = m.physical(obj,self.w,v,None,x,shift)
            self.assertLess(e,1.e-10)
            self.assertGreater(m.physical(obj,self.w,v,w/2,x,shift)[0],0.)
            for i,j in [(shift,shift),(-.09,.09),(-.07,.07)]:
                _,_,gap,check = m.hull(obj.usable,self.poly,v,w+1.e-8,i,j)
                self.assertLess(max(check,gap),1.e-8)

    def test_disallowed_conversion(self):
        self.assertTrue(np.allclose(self.poly[3][2],0.))
        x = np.array([1/self.obj.r0,self.obj.ded,0.,0.])
        e,_ = m.physical(self.obj,self.w,(np.zeros(3),np.ones(3)),None,x,.99)
        self.assertGreater(e,.1)

    def test_limits(self):
        q = np.array([10000.,2700.,9200.])
        lo,hi = m.intervals(q)
        r = q.copy()
        r[1] += 5
        r[[0,2]] -= 5
        self.assertAlmostEqual(hi[1],r[1]/q.sum())
        self.assertTrue((lo<hi).all())
        v = (r/r.sum())[:,None]
        G,d = m.common_total(v,(lo,hi),.2,np.array([.2]))
        self.assertLess((G[:,0]-d).max(),1.e-13)

    def test_common_denominator(self):
        # Each individual coordinate lies in its own favorable box, but the
        # high and low extrema cannot come from one triple of rounded volumes.
        q = np.array([1.e4,1.e4,1.e4])
        p = np.array([10005./29995,9995./30005])
        v = np.r_[p,1-p.sum()][:,None]
        G,d = m.common_total(v,m.intervals(q),None,np.zeros(1))
        self.assertGreater((G[:,0]-d).max(),1.e-7)
        # Positive shares plus a transfer limit can also conflict jointly.
        G,d = m.common_total(np.ones((3,1))/3,m.intervals(q),.2,np.array([.2002]))
        self.assertGreater((G[:,0]-d).max(),1.e-7)

    def test_audit(self):
        v = m.validate(m.read(m.OUT))
        self.assertEqual(list(v['results']),m.mr.MAIN)
        for u in v['results'].values():
            for x in u['extension'].values():
                self.assertEqual(x['pending'],0)
