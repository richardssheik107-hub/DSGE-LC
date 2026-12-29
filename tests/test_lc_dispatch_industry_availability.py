"""Synthetic checks of frozen capacity contact and public projection."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_availability as v


class TestAvailabilityThreshold(unittest.TestCase):
    def setUp(self):
        self.shares = np.array([.5,.3,.2])
        self.own = .9*self.shares
        self.toll = .1*self.shares
        self.a = np.array([[100.,100.,100.]])
        self.usable = .875
        self.cap = self.usable*self.a*np.stack((self.own,self.toll))

    def test_first_face_and_route_units(self):
        q = .8*self.cap[0:1]+.9*self.cap[1:2]
        t = .9*self.cap[1:2]
        r = v.freeze_capacity(q,t,self.a,self.own,self.toll,self.usable,self.shares,
                              np.array([[80.,80.]]),100.)
        np.testing.assert_allclose(r['frac_cells'],[[[.2,.2,.2],[.1,.1,.1]]])
        np.testing.assert_allclose(r['frac_first'],[[.1,.1,.1]])
        np.testing.assert_allclose(r['loss_activity'],[[5.,3.,2.]])
        np.testing.assert_allclose(r['loss_activity_q0'],[[.05,.03,.02]])
        np.testing.assert_allclose(r['loss_output_cap_q0'],
                                   .875*r['loss_activity_q0'])
        np.testing.assert_allclose(r['frac_fixed_team'],r['frac_first'])

    def test_original_touch_and_reassignment(self):
        t=.5*self.cap[1:2]
        q=.8*self.cap[0:1]+t
        q[0,0]=self.cap[0,0]+t[0,0]
        r=v.freeze_capacity(q,t,self.a,self.own,self.toll,self.usable,self.shares,
                            np.array([[80.,80.]]),100.)
        self.assertAlmostEqual(r['frac_first'][0,0],0.)
        expected=(self.cap[0,1:]*.2).sum()/self.cap[0,0]
        self.assertAlmostEqual(r['frac_fixed_team'][0,0],expected)
        # Mica can just carry its previous material use, so it offers none
        # of its hardware slack for reallocation. Brine still has slack.
        ore=np.array([[80.,q[0,1]-t[0,1]]])
        u=v.freeze_capacity(q,t,self.a,self.own,self.toll,self.usable,self.shares,ore,100.)
        self.assertAlmostEqual(u['frac_fixed_team'][0,0],.2*self.cap[0,2]/self.cap[0,0])
        self.assertGreater(r['frac_fixed_team'][0,0],u['frac_fixed_team'][0,0])

    def test_scope_and_calendar(self):
        self.assertEqual(v.month_shift('2025-12',1),'2026-01')
        self.assertEqual(v.month_shift('2025-07',-1),'2025-06')
        self.assertEqual(v.DAYS,('2025-07','2025-10','2025-12'))
        self.assertEqual(len(bytes.fromhex(v.signature())),32)

    def test_public_projection_does_not_expose_levels(self):
        route={f:[0.,.5,1.] for f in ('frac_first','loss_activity_q0','loss_output_cap_q0',
            'frac_realloc','loss_realloc_q0','activated_over_k','d_operating_cost')}
        route.update(output_q0=[1.,1.,1.],activity_q0=[2.,2.,2.],asset_raw=3.,
                     cells={owner:{'touch':1,'scarce':1,'norm_dual':[0.,0.,.1],
                                   'loss_fraction':[0.,.5,1.],'d_marginal_cost':[1.,1.,1.],
                                   'dual_raw':7.} for owner in v.OWNERS})
        q=v._aggregate({'n':4,'routes':{k:route for k in v.ROUTES},'raw_price':123.})
        self.assertEqual(set(q),{'n','routes'})
        for row in q['routes'].values():
            self.assertFalse({'output_q0','activity_q0','asset_raw'} & set(row))
            self.assertNotIn('dual_raw',row['cells']['own'])


if __name__=='__main__':
    unittest.main()
