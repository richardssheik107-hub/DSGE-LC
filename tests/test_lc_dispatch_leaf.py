"""Synthetic independent leaf checks for the dispatch experiment."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from scripts.lc_evidence import dispatch_accounts, dispatch_leaf, dispatch_model, live_combined_verify
from tests.test_lc_live_combined_verify import system


def tree(n=1):
    t, x, v = system(n)
    t.clock = t.m
    t.lam = 1.
    t.s = x[0].copy()
    return t, x, v


class DispatchLeafTest(unittest.TestCase):
    def test_identity_arm_preserves_original_worker_leaf_fields(self):
        t, x, v = tree(2)
        old = live_combined_verify.leaf(t,x,v,t.allocation(x,v))
        with dispatch_model.installed(t,'identity'):
            new = dispatch_leaf.leaf(t,x,v,t.allocation(x,v))
        self.assertEqual(set(new),set(old))
        self.assertLess(max(new.values()),1.e-11)
        self.assertLess(max(abs(new[k]-old[k]) for k in old),1.e-11)

    def test_nontrivial_pickup_and_two_flex_faces_match_original_control_targets(self):
        t, x, v = tree(3)
        # Split both receipt-cost faces while keeping the producer's six rents.
        v[:,0] = [-.015,.008,.019]
        v[:,19:22] = [[-.001,.002,-.003],[.001,0.,0.],[.003,.002,.001]]
        v[0,27],v[2,31] = .0004,.0002
        x[:,5] *= [.90,1.03,1.08]
        with dispatch_model.installed(t,'both'):
            z = t.allocation(x,v)
            e = dispatch_leaf.leaf(t,x,v,z)
            self.assertTrue((z['held'] > 0.).all())
            self.assertTrue((z['flex_price'] > z['spot']).any())
            self.assertTrue((z['flex_price'] == z['spot']).any())
            self.assertGreater(np.max(np.abs(z['picked']-x[:,19])),1.e-5)
            self.assertLess(e['leaf_match'],1.e-11)
            self.assertGreater(e['leaf_activity'],1.e-5)
            self.assertGreater(e['leaf_quantity'],1.e-5)
            self.assertAlmostEqual(e['leaf_quantity_scaled']*t.m.c0.spot,e['leaf_quantity'])
            self.assertAlmostEqual(e['leaf_activity_scaled']*t.m.marginal_scale,e['leaf_activity'])

    def test_downstream_ceiling_includes_the_independently_rebuilt_dispatch_bill(self):
        t, x, v = tree()
        v[0,0] = .02
        with dispatch_model.installed(t,'both'):
            m = t.m
            z = t.allocation(x,v)
            cap = dispatch_accounts.capacity(m,x,z)
            old_cap = live_combined_verify.credit.capacity(m,x,z)
            self.assertGreater(z['dispatch_bill'][0],0.)
            assert_allclose(old_cap-cap,z['dispatch_bill'],atol=1.e-13,rtol=0.)
            bound = .85*m.positive_anchor[9]
            x[:,13] += bound-cap
            v[:,9] = np.log(.85)
            z = t.allocation(x,v)
            e = dispatch_leaf.leaf(t,x,v,z)
            for field in ('leaf_complement','leaf_cap','leaf_projection','leaf_row','leaf_match'):
                self.assertLess(e[field],1.e-11,field)
            v[:,9] += .002
            z = t.allocation(x,v)
            changed = dispatch_leaf.leaf(t,x,v,z)
            self.assertGreater(changed['leaf_cap'],1.e-6)
            self.assertGreater(changed['leaf_complement'],1.e-6)

    def test_corrupt_dispatch_account_or_submitted_static_row_is_visible(self):
        t, x, v = tree(2)
        with dispatch_model.installed(t,'both'):
            z = t.allocation(x,v)
            for key in ('dispatch_bill','flex_price','plant_stock','queue_shadow','held_old'):
                bad = dict(z,**{key:z[key]+.002})
                self.assertGreater(dispatch_leaf.leaf(t,x,v,bad)['leaf_resources'],1.e-4,key)
            original = t.residual
            def wrong(a,b,scaled=True):
                rows = original(a,b,scaled=scaled)
                rows[:,2] += .002
                return rows
            t.residual = wrong
            self.assertGreater(dispatch_leaf.leaf(t,x,v,z)['leaf_match'],1.e-4)
