"""Synthetic tests of finite historical comparison and matched readouts."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_secant as secant


class TestFiniteHistory(unittest.TestCase):
    def test_difference_has_registered_scale_and_support(self):
        w = secant.coefficients([-.1,.4],[.1,0.],[.1,.4])
        np.testing.assert_array_equal(w,[2.,-1.])
        d = secant.root_shift(w,[.1,.4])
        self.assertEqual(np.flatnonzero(d).tolist(),[0,1,23])
        np.testing.assert_array_equal(d[[0,1,23]],[.2,-.4,.2])
        with self.assertRaises(ValueError):
            secant.coefficients([0.,0.],[.2,0.],[.1,.4])

    def test_known_news_is_not_part_of_historical_extrapolation(self):
        z = np.ones((8,2))
        jac = np.stack([z*2,z*3,z*100,z*100])
        value = secant.log_prediction(z,jac,np.array([.2,-.1]))
        np.testing.assert_allclose(value,1.1)
        state = secant.affine_layers([z]*5,[jac]*5,np.array([.2,-.1]))
        np.testing.assert_allclose(state,1.1)
        self.assertTrue((z==1.).all())

    def test_delayed_parents_are_not_scored_eight_times(self):
        z = np.zeros((64,len(secant.COLUMNS)))
        wanted = np.arange(24).reshape(8,3)/100.
        z[:,secant.PARENT] = np.repeat(wanted,8,axis=0)
        np.testing.assert_array_equal(secant.parent_rows(z),wanted)
        z[31,12] = 99.
        with self.assertRaises(ValueError):
            secant.parent_rows(z)

    def test_material_quote_error_counts_only_one_parent(self):
        pred = np.zeros((8,len(secant.COLUMNS)))
        truth = pred.copy()
        truth[:,0] = .02
        truth[:,10] = .02
        r = secant.disagreements(pred,truth)
        self.assertEqual(r["greater_band"][0],8)
        self.assertEqual(r["greater_band"][10],1)

    def test_faces_count_exact_addresses_in_two_orders(self):
        base = dict(stock=np.zeros(585),leaf_stock=np.zeros(4096))
        affine = {k:x.copy() for k,x in base.items()}
        real = {k:x.copy() for k,x in base.items()}
        affine["stock"][:2] = 1.
        real["stock"][1:3] = 1.
        real["leaf_stock"][:1] = 1.
        ans = secant.face_counts(base,affine,real)
        self.assertEqual(ans["stock"]["affine"],[1,1,0,0])
        self.assertEqual(ans["stock"]["nonlinear"],[0,2,0,0])
        self.assertEqual(ans["stock"]["different_end_face"],[1,1,0,0])
        self.assertEqual(ans["leaf_stock"]["different_end_face"],[1])

    def test_missing_far_quote_does_not_remove_realized_leg_comparison(self):
        x = np.zeros((64,len(secant.COLUMNS)))
        targets = {"parent":[0.,0.,None],"target":[0.]*6}
        possible = secant.matches(x,targets,np.array([False]+[True]*63))
        self.assertNotIn("quote_3",possible)
        self.assertNotIn("all_three",possible)
        self.assertEqual(secant.count_true(possible["quote_1"]),8)
        self.assertEqual(secant.count_true(possible["legs"]),64)
        self.assertEqual(secant.count_true(possible["admissible_legs"]),63)

    def test_independent_residual_keeps_raw_scaled_and_links(self):
        class Tree:
            ns = nu = 1
            def allocation(self,x,v):
                return v
            def equations(self,x,z,future,scaled):
                return (z-future[::8])*(2. if scaled else 1.)
            def residual(self,x,v,scaled=True):
                return v*(2. if scaled else 1.)
            def move(self,x,z):
                return np.repeat(x+z,8,axis=0)

        x = [np.zeros((8**i,1)) for i in range(5)]
        v = [np.full((8**i,1),float(i)) for i in range(5)]
        ans = secant.residual(Tree(),x,v)
        self.assertEqual(ans["raw"],[1.,1.,1.,1.,4.])
        self.assertEqual(ans["scaled"],[2.,2.,2.,2.,8.])
        self.assertEqual(ans["transition"],[0.,1.,2.,3.])


if __name__=="__main__":
    unittest.main()
