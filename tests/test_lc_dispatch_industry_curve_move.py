"""Synthetic tests for joint maturity moves and exact shared-month moments."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_curve_move as m


class CurveMoveTests(unittest.TestCase):
    def test_matured_pair_repricing_and_spread_change(self):
        near_open = np.array([[100.], [110.]])
        far_open = near_open * 1.10
        near_exit = near_open * np.array([[.9, 1.2], [.8, 1.05]])
        far_exit = far_open * np.array([[.91, 1.22], [.81, 1.04]])
        a = m.pair_moves(near_open, far_open, near_exit, far_exit)
        np.testing.assert_allclose(
            a[:,:,1]-a[:,:,0],
            np.log(far_exit/near_exit)-np.log(far_open/near_open),
            rtol=0.,atol=1.e-15,
        )
        self.assertEqual(a.shape,(2,2,2))

    def test_shared_calendar_expected_covariance_matches_enumeration(self):
        old,new=np.indices((8,8))
        a=np.stack([2.*old+3.*new, .8*old-2.*new],axis=-1).reshape(64,2)
        b=np.stack([old-new, 2.*old + new],axis=-1).reshape(64,2)
        dates=[4,5]
        paths=np.indices((8,8,8,8)).reshape(4,-1).T
        addr=m.shared.indices(paths,[a,b],dates)
        diff=a[addr[:,0]]-b[addr[:,1]]
        brute=diff.T @ diff / (4*len(diff))
        exact=m.exact_covariance([a,b],dates)
        np.testing.assert_allclose(exact,brute,rtol=0.,atol=1.e-12)
        iid=m.covariance(np.array([a.mean(0),b.mean(0)])) + .25*(m.covariance(a)+m.covariance(b))
        self.assertGreater(float(np.max(abs(exact-iid))),.01)

    def test_cpi_leaves_relative_move_and_within_month_covariance(self):
        a=np.arange(128,dtype=float).reshape(8,8,2)/100
        b=a[:,::-1].copy()
        dates=[4,5]
        x=m.model_stats([a,b],dates)
        y=m.model_stats([a+.6,b-.2],dates)
        self.assertAlmostEqual(x["one_draw_shared"]["variance"]["shape"],y["one_draw_shared"]["variance"]["shape"])
        self.assertAlmostEqual(x["within_month"]["variance"]["common"],y["within_month"]["variance"]["common"])
        self.assertNotAlmostEqual(x["one_draw_shared"]["variance"]["common"],y["one_draw_shared"]["variance"]["common"])
        self.assertAlmostEqual(x["within_month"]["variance"]["near"],
                               x["within_parent"]["variance"]["near"]+x["between_parent"]["variance"]["near"])

    def test_joint_tolerance_uses_one_address(self):
        a=np.tile([[[.001,.014],[.014,.001]]], (8,4,1))
        z=m._support([a],np.array([[0.,0.]]),[6])
        self.assertEqual(z["near"]["aggregate"]["max_shared"],1)
        self.assertEqual(z["far"]["aggregate"]["max_shared"],1)
        self.assertEqual(z["both_legs"]["aggregate"]["max_shared"],0)


if __name__=="__main__":
    unittest.main()
