import unittest
from scripts.lc_evidence import nowcast as n, nowcast_precision as precise
from scripts.lc_evidence.nowcast_run import RECEIPT, FILES
from scripts.lc_evidence.record import check_hashes, read


class TestNowcast(unittest.TestCase):
    def test_training_cutoff_and_no_future_label(self):
        train=[dict(i=i,x=i,actual=2*i+4,cutoff="2024-01-01",release="2024-01-02") for i in range(7)]
        v=dict(i=7,x=8,cutoff="2024-02-01")
        self.assertAlmostEqual(n.forecast(train,v,["x"],"ols")[0],20.)
        self.assertAlmostEqual(n.forecast(train,v,["x"],"ridge")[0],10+10*7/8)
        train[-1]["release"]="2024-02-01"
        with self.assertRaises(ValueError):
            n.forecast(train,v,["x"],"ols")

    def test_kinks_and_ties(self):
        lo,hi=precise.release_band(dict(base=1.,plus=1.25,actual=1.1),.5)
        self.assertAlmostEqual(lo,-.25)
        self.assertAlmostEqual(hi,.25)
        self.assertEqual([n.sign(k) for k in (-1.,0.,1e-11,1.)],[-1,0,0,1])

    def test_historical_receipt(self):
        r=read(RECEIPT)
        check_hashes(r,FILES)
        s=r["historical"]
        self.assertFalse(s["prospective"] or s["robust_gain"] or r["model_changed"])
        self.assertEqual(len(s["summary"]),80)
        p=s["primary"]
        self.assertEqual((p["n"],p["base_hits"],p["plus_hits"],p["wins"]),(9,3,3,5))
        self.assertAlmostEqual(p["base_mae"]-p["plus_mae"],p["gain"])
        self.assertLess(p["mean_mae"],p["plus_mae"])
        self.assertEqual(sum(q["gain"]>0 for q in s["summary"]
                             if q["initial"]==12 and q["scope"]=="all"),2)
        self.assertEqual([s["checks"][k]>0 for k in ("primary","settlement","alternative")],
                         [True,False,False])
        self.assertEqual(s["influence"][2]["checks"],22)
        self.assertEqual(r["row_counts"]["逐月判断.csv"],192)
        self.assertEqual(r["precision"]["endpoint_patterns"],512)
        self.assertLess(r["precision"]["static_bounds"][0],0.)
        self.assertGreater(r["precision"]["static_bounds"][1],0.)
        self.assertTrue(all(t["gain"]<0 for t in r["precision"]["same_training_months"]))
