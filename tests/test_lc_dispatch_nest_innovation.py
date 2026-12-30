"""Synthetic tests independent of private quotes, branch files and solutions."""
from unittest import TestCase, main

import numpy as np

from scripts.lc_evidence import dispatch_nest_innovation as exp


class Innovation(TestCase):
    def test_rectangle_need_not_be_a_joint_address(self):
        moves = np.array([[0., 1.], [1., 0.]])
        self.assertEqual(exp.floor_loss([0., 0.], moves), 0.)
        self.assertTrue(all(x*x+y*y == 1. for x,y in moves))

    def test_outside_both_sides_and_added_width(self):
        moves = [[0., 2.], [1., 1.]]
        self.assertAlmostEqual(exp.floor_loss([1.03, .96], moves), 12.5)
        self.assertAlmostEqual(exp.floor_loss([1.03, .96], moves, .01), 6.5)
        self.assertEqual(exp.floor_loss([1.03, .96], moves, .05), 0.)
        with self.assertRaises(ValueError):
            exp.floor_loss([1., 1.], moves, -.01)

    def test_random_convex_combinations_cannot_improve_floor(self):
        rng = np.random.default_rng(953)
        for _ in range(30):
            r = rng.normal(size=(8, 2))
            y = rng.normal(size=2)*3
            lower = exp.floor_loss(y, r)
            for w in rng.dirichlet(np.ones(8), size=20):
                proposal = sum(weight*point for weight,point in zip(w,r,strict=True))
                self.assertLessEqual(lower, 5000*sum((a-b)**2 for a,b in zip(proposal,y,strict=True))+1.e-9)

    def test_extra_spot_and_zero_mean_split(self):
        x = np.array([[.4,.2,.6], [.2,.6,.2]])
        q = exp.forecasts([1.,2.], .1, x)
        for observed, expected in zip(q, ([1.1,2.1],[1.2,2.2],[1.2,2.2],[.1,.1]), strict=True):
            np.testing.assert_allclose(observed, expected)
        for a,b in zip(q, exp.forecasts([1.,2.], .1, x+.5), strict=True):
            np.testing.assert_allclose(a,b)

    def test_endpoints_never_select_the_residual(self):
        x = np.array([[0.,0.,.2],[0.,.2,.4]])
        row = dict(old=[0.,0.], new=[.2,.3], target=[.1,.1], spot_gap=.1)
        a = exp.score(row,x,0.)
        b = exp.score(dict(row,target=[-1.,3.]),x,.1)
        self.assertEqual(a['delta'],b['delta'])
        self.assertAlmostEqual(a['spot'],0.)
        self.assertAlmostEqual(a['hybrid'],500.)
        self.assertAlmostEqual(a['common'],400.)
        self.assertFalse(a['real']['hit'])
        self.assertTrue(b['real']['hit'])
        self.assertFalse(b['nominal']['hit'])

    def test_interior_hole_is_not_a_discrete_hit(self):
        self.assertEqual(exp.coverage(.2,np.array([.1,.3])),
                         dict(hit=False,inside=True,hull_band=True))

    def test_equal_month_weight_and_independent_deletions(self):
        row = dict(old=[0.,0.], new=[0.,0.], target=[0.,0.], spot_gap=0.)
        a = exp.score(row,np.zeros((64,3)),0.)
        b = exp.score(row,np.tile([0.,1.,1.],(512,1)),0.)
        self.assertAlmostEqual(exp.aggregate([a,b])['rmse']['optimistic'], 5000**.5)
        self.assertEqual(exp.sensitivity([a,a,b])['leave_one_excess'], [0.,5000.])
        with self.assertRaises(ValueError):
            exp.aggregate([b])

    def test_mismatched_expiry_rejected_before_price_scoring(self):
        months = ['2025-02','2025-03','2025-04','2025-05']
        core = {m:dict(day=m+'-14') for m in months}
        levels = {m:dict(day=m+'-14', legs=[dict(code='LC2503')]*3) for m in months[:2]}
        row = dict(months=months, days=[core[m]['day'] for m in months], code=['LC2504','LC2505'])
        with self.assertRaises(ValueError):
            exp.clock_row('2025-03',row,levels,core,'close')


if __name__ == '__main__':
    main()
