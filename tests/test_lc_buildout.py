"""Portable tests. These do not assert access to private source data."""
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import buildout as b, buildout_extremes as ex
from scripts.lc_evidence.buildout_run import FILES, RECEIPT
from scripts.lc_evidence.record import check_hashes, read


class TestConstruction(TestCase):
    def test_release_and_tail(self):
        self.assertEqual(b.service(1, [], 0., 3), [0.,1.,1.])
        np.testing.assert_allclose(b.service(2, [.4,.7], .1, 6),[0.,0.,.4,.63,.81,.729])
        self.assertRaises(ValueError, b.service, 1, [.6,.5], .01, 5)
        self.assertRaises(ValueError, b.service, 1, [0.,.5], .01, 5)

    def test_dates_and_separate_records(self):
        records = b.annual_limits({2022:(34500,35294),2023:(54500,36678),2024:(57500,52405)})
        tests = [v for v in records if v["year"]==2023 and v["first"]=="2023-12-21"]
        self.assertAlmostEqual(tests[0]["min_outside"],2178-20000/12)
        self.assertAlmostEqual(tests[1]["min_outside"],2178-20000*11/365)
        self.assertTrue(all(v["new"]<=20000 for v in records if v["year"]<2024))

    def test_surviving_fleet_can_bind_after_release(self):
        m=["2023-11","2023-12","2024-01","2024-02"]
        q=np.array([10.,13.,11.,12.])
        u=np.full(4,50.)
        # Even at the first post-release date, the subsequent upper limits matter.
        room=ex.room(m,q,u,m[1],m[2],5.,0.)
        self.assertAlmostEqual(room[0],12*(1100/45-1000/55))
        self.assertAlmostEqual(ex.threshold(lambda x:x-.75,.5,1.),.75)

    def test_shared_monthly_survival(self):
        months=["2023-11","2023-12","2024-01","2024-02"]
        a=b.project_matrix(months,months[1],months[3],.1)
        np.testing.assert_allclose(a@np.r_[.3,.7,1.],[0.,.3,.63,.81])
        low=np.array([10.,9.,9.,8.])
        high=np.array([11.,9.6,10.,10.])
        A,rhs=b.route_constraints(a,low,high,.1)
        for x in (np.array([.2,.4]),np.array([.9,.95])):
            self.assertEqual(np.max(A@x-rhs)<1e-10,b.check_residual(a,x,low,high,.1)<1e-10)

    def test_weak_vs_strict(self):
        self.assertEqual(b.interior(np.array([[-1.]]),np.array([-1.])),0.)
        self.assertAlmostEqual(b.interior(np.array([[1.]]),np.array([1.])),.5)


class TestBuildoutReceipt(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=read(RECEIPT)

    def test_fingerprints_and_limits(self):
        a=self.a
        check_hashes(a,FILES)
        self.assertFalse(a["estimated"] or a["model_changed"] or a["project"]["equilibrium_comparison"])
        self.assertEqual(a["parent"],b.CFG["parent"])
        self.assertEqual(a["last_month"],"2025-09")
        self.assertEqual(a["row_counts"].keys(),a["local_sha256"].keys())
        self.assertEqual(len(a["row_counts"]),19)
        self.assertEqual(sum(a["row_counts"].values()),3433)
        self.assertLess(a["project"]["max_residual"],1e-7)
        self.assertTrue(a["project"]["company_totals_include_external_processing"])
        self.assertFalse(a["accounting"]["own_carbonate_identified"])

    def test_conditional_dates(self):
        r=self.a["project"]
        blocks=[v for v in r["timing"] if v["slack"]==0 and v["joint_possible"]>0]
        self.assertEqual(len(blocks),1)
        self.assertEqual(blocks[0]["common_ages"],[5,6])
        self.assertEqual(blocks[0]["joint_possible"],5)
        self.assertTrue(all(not x["annual_strict"] for x in r["tests"] if x["first"]=="2023-12"))
        self.assertEqual(sum(s["cases"] for s in r["tests"]),200)
        self.assertTrue(all(not x["linear_ok_annual"] for x in r["tests"]))
        self.assertFalse(self.a["frontier"]["estimated_weights"])
        self.assertTrue(all(s["tightest"]=="2024-03" and not s["blocked_one"]
                            for s in self.a["frontier"]["conditional_limits"]))

    def test_stock_does_not_duplicate_arrivals(self):
        a=self.a
        self.assertEqual(a["brine"]["inventory"]["minimum_total_abs_t"],500)
        self.assertEqual(a["brine"]["inventory"]["failures"],39)
        self.assertGreater(a["brine"]["nameplate"]["fixed_2024_2025"]["4"]["min_factor"],1.)
        self.assertFalse(a["market"]["mirror_in_inventory"])
        tmp=[r for r in a["market"]["origin_bounds"] if r["window"]=="main26" and r["origin"]=="both"]
        levels=[v["min_share"][0] for v in sorted(tmp,key=lambda s:s["cap"])]
        self.assertTrue(.16<levels[0]<.161 and .090<levels[-1]<.091)
        self.assertEqual(levels,sorted(levels,reverse=True))
        for window in a["market"]["timing"]:
            self.assertIn("0-1",window["feasible_half_t"])
            self.assertIn("1-2",window["feasible"])
            self.assertFalse(set(window["feasible"]) & {"0-0","1-1","2-2","3-3"})
