import unittest

from scripts.lc_evidence import anju


class AnjuTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(anju.fen("1,011,266,922.19"), 101126692219)
        self.assertEqual(anju.decimal_text(-105), "-1.05")
        self.assertEqual(anju.fen(""), 0)
        with self.assertRaises(ValueError):
            anju.fen("0.011")

    def test_schedules(self):
        r = anju.verify()
        self.assertEqual(sum(anju.PLAN_WAN.values()), 143101)
        self.assertEqual(r["flows"][5]["added"], -3896690662)
        self.assertEqual(r["flows"][5]["transfer"], 101051429653)
        self.assertEqual(r["flows"][5]["opening"], 104948120315)
        self.assertFalse(r["physical_negative_starts"])
        self.assertEqual(r["accounting"][2]["closing"], 65337973100)
        self.assertEqual(r["design_units_per_t"]["无水硫酸钠副产品"], 71362 / 20000)
        self.assertEqual([r["design_t_per_year"], r["later_built_t_per_year"]], [20000, 23000])

    def test_pdf_pointers(self):
        for _, key, n, _, _ in anju.DATES:
            self.assertIn(str(n), anju.CAT[key]["marks"])
        for x in anju.CAT.values():
            self.assertEqual(len(x["sha256"]), 64)
            self.assertTrue(x["url"].startswith("https://"))
            self.assertTrue(all(1 <= int(k) <= x["pages"] for k in x["marks"]))
