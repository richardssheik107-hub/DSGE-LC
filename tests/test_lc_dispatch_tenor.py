"""Synthetic controls for same-day fixed maturity and paired scoring."""
from math import log
from unittest import TestCase, main

import numpy as np

from scripts.lc_evidence import dispatch_tenor as a


class TenorTest(TestCase):
    def test_between_two_futures_when_near_is_below_target(self):
        out = a.tenor(100.,104.,115.,25,55)
        self.assertEqual(out['group'],'true_bracket')
        self.assertFalse(out['exact'])
        self.assertAlmostEqual(out['target'],(5./6.)*log(1.04)+log(1.15)/6.)
        self.assertEqual(out['low'],log(1.04))
        self.assertEqual(out['high'],log(1.15))

    def test_spot_bridge_and_exact_boundary_have_separate_semantics(self):
        bridge = a.tenor(100.,103.,80.,35,59)
        self.assertEqual(bridge['group'],'spot_bridge')
        self.assertAlmostEqual(bridge['target'],30./35.*log(1.03))
        self.assertEqual(bridge['low'],0.)
        exact = a.tenor(100.,103.,80.,30,59)
        self.assertTrue(exact['exact'])
        self.assertEqual([exact[k] for k in ('target','low','high')],[log(1.03)]*3)
        with self.assertRaisesRegex(ValueError,'Ordered'):
            a.tenor(100.,103.,80.,9,24)

    def test_loss_envelope_matches_independent_corner_grid(self):
        p = np.array([.02,-.03,.0])
        l = np.array([-.02,-.05,-.06])
        u = np.array([.01,.04,.06])
        y = (l+u)/2.
        r = a.basis_losses(p,y,l,u)
        losses = [np.mean((p-b)**2-b*b) for b in np.array(np.meshgrid(*zip(l,u))).reshape(3,-1).T]
        self.assertAlmostEqual(r['envelope'][0],min(losses))
        self.assertAlmostEqual(r['envelope'][1],max(losses))
        self.assertAlmostEqual(r['d_minus_zero'],np.mean((p-y)**2-y**2))

    def test_joint_scores_replace_only_fourth_realized_coordinate(self):
        actual = np.array([[.05,.04,.03,.008]])
        w = np.array([[.05,.04,.03,0.]])
        d = dict(actual=actual, w=w,branches=[actual.copy()])
        at_original = a._physical_scores(d,np.array([0]),np.array([.008]))
        at_replacement = a._physical_scores(d,np.array([0]),np.array([.012]))
        self.assertAlmostEqual(at_original['D']['energy'],0.)
        self.assertAlmostEqual(at_replacement['D']['energy'],.004)
        self.assertEqual(at_replacement['D']['joint_close'],1)
        self.assertAlmostEqual(at_replacement['simple']['energy'],.012)
        np.testing.assert_array_equal(d['actual'],[[.05,.04,.03,.008]])

    def test_current_registration_is_part_of_source_signature(self):
        self.assertEqual(len(a.signature()),64)


if __name__=='__main__':
    main()

