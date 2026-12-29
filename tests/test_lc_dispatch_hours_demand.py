"""Synthetic exercises and public-only signature checks for #901."""
from copy import deepcopy
import unittest

from scripts.lc_evidence import dispatch_hours_demand as d


class DemandAudit(unittest.TestCase):
    def test_common_rate_does_not_change_monthly(self):
        panel = {"2019-01":{"LFP":1000,"use":500},
                 "2019-02":{"LFP":1010,"use":507}}
        for method in "AB":
            x = d.comparison(panel,list(panel),"L",.5,"t",{"LFP":(.2,.4)},method)
            self.assertEqual(x["u"],1)
            self.assertEqual(x["p"],1)
            self.assertAlmostEqual(x["proxy"][0],1.8)
            self.assertAlmostEqual(x["proxy"][1],4.4)
            self.assertAlmostEqual(x["gap"],1.6)

    def test_signed_coordinates(self):
        terms = [(4,1,(1,3)),(-4,2,(0,2)),(0,1,(1,2))]
        for method in "AB":
            self.assertEqual(d.bounds(terms,method),(-11,17))
        for invalid in ([(1,-1,(0,2))],[(1,0,(2,1))],[(float("nan"),0,(1,2))]):
            with self.assertRaises(ValueError):
                d.bounds(invalid,"A")

    def test_calendar_and_chemical_scope(self):
        x = {"2019-01":{"LFP":310,"n3":1,"n5":1,"n6":40,"n8":1200,"N":1242,"use":620},
             "2019-02":{"LFP":290,"n3":1,"n5":1,"n6":100,"n8":1400,"N":1502,"use":590}}
        r = {"LFP":(1,1),"ordinary":(1,1),"allN":(0,1)}
        def calc(k,unit="t"):
            return d.comparison(x,list(x),k,0,unit,r,"A")
        self.assertEqual(calc("LN")["proxy"],(-20,-20))
        self.assertEqual(calc("LN6")["proxy"],(40,40))
        self.assertEqual(calc("LN","t/d")["p"],1)
        self.assertEqual(calc("wide")["p"],0)
        self.assertEqual(calc("wide")["proxy"],(-20,240))

    def test_no_vintage_splice_or_calendar_jump(self):
        t = {"a":{"2017-01":1},"b":{"2017-02":2}}
        self.assertIsNone(d.choose(t,["a","b"],["2017-01","2017-02"]))
        t["b"]["2017-01"] = 3
        self.assertEqual(d.choose(t,["a","b"],["2017-01","2017-02"]),"b")
        with self.assertRaises(ValueError):
            d.choose(t,["b"],["2017-01","2017-03"])
        self.assertFalse(d.earlier("2017-02-02 09:30","2017-02-02"))
        self.assertTrue(d.earlier("2017-02-02 17:00","2017-02-03"))
        self.assertIsNone(d.earlier("2017-02-02",None))

    def test_turn_and_source_conflicts(self):
        self.assertEqual(d.turn((1,-1),(1,-1)),"same_turn")
        self.assertEqual(d.turn((1,-1),(-1,1)),"miss_turn")
        self.assertEqual(d.turn((1,1),(1,-1)),"false_turn")
        self.assertEqual(d.turn((0,-1),(1,-1)),"mixed")
        a,b = {0:(1,1),1:(-1,-1)},{0:(1,-1),1:(-1,-1),2:(1,1)}
        self.assertEqual(d.common(a,b)["conflict"],1)
        b[0]=(-1,-1)
        with self.assertRaises(ValueError):
            d.common(a,b)

    def test_portable_no_row_disclosure(self):
        x = d.read(d.PUBLIC)
        self.assertEqual(d.verify(x)["id"],901)
        for key,value in (("extra_rows",[]),("materials",{"month":"private"})):
            copy = deepcopy(x)
            copy["aggregate"][key] = value
            copy["aggregate_sha256"] = d.canonical(copy["aggregate"])
            with self.assertRaises(ValueError):
                d.verify(copy)
        copy = deepcopy(x)
        copy["aggregate"]["primary"]["early/t/strict"]["matches"] = 1
        copy["aggregate_sha256"] = d.canonical(copy["aggregate"])
        with self.assertRaises(ValueError):
            d.verify(copy)


if __name__ == "__main__":
    unittest.main()
