import unittest

import numpy as np

from scripts.lc_evidence import dispatch_recipe_scale as scale


class RecipeScaleChecks(unittest.TestCase):
    def test_daily_currency_join_does_not_fill_missing_parity(self):
        quotes={"2025-01-01":(2.,100.),"2025-01-02":(4.,120.),"2025-01-03":(6.,160.)}
        fx={"2025-01-01":7.,"2025-01-02":8.}
        match,spot=scale.daily_means(quotes,fx,["2025-01"])
        np.testing.assert_allclose(match,[[3.,23.,110.]])
        np.testing.assert_allclose(spot,[380./3.])
        self.assertNotAlmostEqual(match[0,1]/match[0,0],7.5)

    def test_centering_removes_holdout_drift_not_variation(self):
        y=np.array([-4.,-3.,-2.,-3.])
        r=scale.centered(y,np.eye(4),.1)
        self.assertAlmostEqual(r["rms"],np.sqrt(.5))
        self.assertAlmostEqual(r["mean_share"],9/9.5)

    def test_same_design_applies_to_deterministic_level_and_outcome(self):
        i=np.arange(10)
        X=np.c_[np.ones(10),i]
        e,_,_,b=scale.fit(12+3*i,X,.8,6,[1.],.1)
        np.testing.assert_allclose(b,[12,3],atol=1e-10)
        np.testing.assert_allclose(e,0,atol=1e-10)

    def test_late_additive_drift_cannot_affect_the_training_fit(self):
        X=np.ones((10,1))
        y=np.array([1,2,3,2,1,2,3,2,3,2],dtype=float)
        e,_,_,b=scale.fit(y,X,.75,5,[1.],.1)
        y[6:]+=100
        e1,_,_,b1=scale.fit(y,X,.75,5,[1.],.1)
        np.testing.assert_allclose(b,b1)
        np.testing.assert_allclose(e[:5],e1[:5])

    def test_covariance_components_include_common_cpi(self):
        e=np.array([[1,2,-1,4,3],[2,-1,0,1,2],[3,2,-2,5,1],[4,0,3,2,2]],dtype=float)
        for col in (0,1):
            r=scale.covariance_parts(e,col)
            self.assertAlmostEqual(np.asarray(r["corr_parts"]).sum(),r["correlation"])
            self.assertAlmostEqual(np.asarray(r["var_parts"]).sum(),r["actual_variance"])
            self.assertGreater(r["corr_parts"][2][1],0.)

    def test_demand_zero_delays_do_not_create_covariance(self):
        _,g=scale.exact_filter([1,0,0],5)
        np.testing.assert_array_equal(g,np.eye(5))


if __name__=="__main__":
    unittest.main()

