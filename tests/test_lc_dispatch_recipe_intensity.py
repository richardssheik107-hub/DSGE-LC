import unittest

from scripts.lc_evidence import dispatch_recipe_intensity as recipe


class FixedRecipeTests(unittest.TestCase):
    def setUp(self):
        self.dates=("2025-01","2025-02")
        self.table={m:dict(LFP=100,n3=5,n5=5) for m in (*self.dates,"2025-03")}
        self.use=dict(zip(self.dates,({"value":100},{"value":120}),strict=True))

    def fit(self,mode,lag,radius,free):
        return recipe.check(self.table,self.use,self.dates,"LN",mode,lag,radius,free,False)

    def test_fixed_nonnegative_ratio_floor(self):
        h=0.
        expected=20/220
        for lead in (False,True):
            fit=self.fit("per_day",lead,h,True)
            bound=recipe.two_month_floor(self.table,self.use,*self.dates,lead,h)
            self.assertAlmostEqual(bound,expected)
            self.assertAlmostEqual(fit["percent"],100*expected)

    def test_unlisted_nonnegative_use_can_explain_missing_levels(self):
        fit=self.fit("other_nonnegative",False,.5,False)
        self.assertTrue(fit["fits_print"])
        self.assertFalse(self.fit("zero",False,.5,False)["fits_onepct"])

    def test_rounding_width_can_only_relax_recipe_floor(self):
        low,high=(self.fit("per_day",True,h,True) for h in (.5,2))
        self.assertGreaterEqual(low["percent"],high["percent"])

    def test_day_normalization_leaves_unit_growth_feasibility_unchanged(self):
        a,b=(recipe.arc(self.table,self.use,"LN",*self.dates,daily,0.) for daily in (False,True))
        self.assertFalse(a["unit_possible"])
        self.assertEqual(a["unit_possible"],b["unit_possible"])
        self.assertIsNone(a["elasticities"])

    def test_each_component_of_basket_adds_its_own_rounding_width(self):
        lo,hi=recipe.products(self.table,"2025-01","LN",.5)
        self.assertEqual(lo.tolist(),[99.5,9.])
        self.assertEqual(hi.tolist(),[100.5,11.])

    def test_lead_uses_next_natural_month(self):
        self.assertEqual(recipe.nxt("2025-12"),"2026-01")
        self.assertEqual(recipe.nxt("2025-01"),"2025-02")


if __name__=="__main__":
    unittest.main()

