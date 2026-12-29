import unittest
import numpy as np

from scripts.lc_evidence import (dispatch_hours as tech, dispatch_hours_bound as relaxed,
    dispatch_hours_local as local, dispatch_hours_condition as conditional,
    dispatch_hours_audit as accounting)


class Hours(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(accounting.exposure_check()['exposure'],0)
        for x in (np.ones(8),np.full(8,-.01),np.zeros(7),np.full(8,np.nan)):
            with self.assertRaises(ValueError):
                tech.exposure(x,.5)

    def test_innovation_timing(self):
        a = tech.exposure(np.eye(8)[3]*.08,.5)
        self.assertEqual(np.count_nonzero(tech.at(a,1)<1),1)
        self.assertEqual(np.count_nonzero(tech.at(a,2)<1),8)
        self.assertEqual(np.count_nonzero(tech.at(a,3)<1),64)
        self.assertAlmostEqual(tech.at(a,3)[3*64+42,0],.98)
        self.assertTrue(np.all(tech.at(a,4)==1))

    def test_addresses(self):
        for i in range(24):
            a = local.pulse(i)
            self.assertEqual(a.sum(),1)
            h = tech.at(a,i//8+1)[:,0]
            self.assertEqual(np.flatnonzero(h==0)[0],(i%8)*(8**(i//8)))

    def test_joint_not_marginal(self):
        v = np.zeros((8,3,2))
        v[0,:,0] = 1.
        v[0,:,1] = -1.
        for i in range(2):
            self.assertEqual(relaxed.support(v,(-1.)**i*np.eye(2)[i]),1.)
        lo,hi,_ = relaxed.closest(v,np.array([.1,-.5]))
        self.assertAlmostEqual(lo,.2)
        self.assertAlmostEqual(hi,.2)

    def test_common_notice(self):
        x = np.zeros((24,1))
        x[0],x[1] = .2,-.2
        v = relaxed.cone(x)
        self.assertAlmostEqual(relaxed.support(v,np.ones(1)),.2)
        self.assertAlmostEqual(relaxed.support(v.sum(0,keepdims=True),np.ones(1)),0.)

    def test_must_carry(self):
        z = np.zeros((24,1))
        z[0],z[8],z[16] = -.2,.3,-.4
        self.assertAlmostEqual(relaxed.support(relaxed.cone(z),np.ones(1)),.1)
        with self.assertRaises(ValueError):
            relaxed.cone(z[:-1])

    def test_quadratic_certificate(self):
        a = np.array([[0.,1.,-1.],[1.,-3.,2.],[0.,.2,1.]])
        np.testing.assert_allclose(conditional._peak(a),[.25,1.,1.2])

    def test_tradeoff(self):
        base = np.zeros((8,13))
        base[:,1] = .1
        g = np.zeros((24,8,13))
        g[:8,:,1] = -.1
        g[0,:,8] = 1.
        raw = [dict(base=base,total=g) for _ in range(8)]
        a = np.zeros(6)
        a[1] = .06
        r = conditional.bound(raw,a)['summary']
        self.assertAlmostEqual(r['leg1']['upper'],.5)
        self.assertTrue(r['leg1']['tight'])
        self.assertEqual(r['q_possible'],64)
        a[1] = .2
        r = conditional.bound(raw,a)['summary']
        self.assertEqual(r['q_possible'],0)
        self.assertIsNone(r['leg1']['upper'])
        g[0,:,1] = .1
        with self.assertRaises(ValueError):
            conditional.bound(raw,a)
