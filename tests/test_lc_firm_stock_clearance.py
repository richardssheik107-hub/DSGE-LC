import unittest
from copy import deepcopy
from itertools import product
from random import Random

from scripts.lc_evidence import firm_stock_clearance as f


class TestFirmStockClearance(unittest.TestCase):
    def test_annual_inequalities_on_monthly_ledgers(self):
        # Independent physical and newly settled balances. Receipts in the
        # survey need not include the same fraction of customer lots each year.
        rng = Random(4807)
        for tau, e, a in product((0., .25, .5, .8), (0., .25, .75, 1.), (.99, 1.)):
            orders = [rng.random()*12 for _ in range(14)]
            due = [.25*orders[j]+.75*orders[j+1] for j in range(13)]
            free = [rng.random() for _ in range(13)]
            early = [e*d/a for d in due]
            # Free inventory can always be drawn down without negative output.
            flex = [2+rng.random()*5 for _ in range(12)]
            q = toll = 0.
            for m in range(12):
                made = (1-e)*due[m]+early[m+1]
                q += flex[m]+made+free[m+1]-a*free[m]
                toll += tau*made
            for op, end in product((0., .7, 1.), repeat=2):
                y0 = free[0]+(1-tau+op*tau)*early[0]
                y1 = free[12]+(1-tau+end*tau)*early[12]
                for qpart, vpart in product((0., .4, 1.), repeat=2):
                    prod = q-(1-qpart)*toll
                    receipts = 1-tau+vpart*tau
                    physical = sum(flex)+receipts*sum(due[:12])
                    paid = sum(flex)+receipts*((1-e)*sum(due[:12])+sum(early[1:]))
                    d = f.margins(y0, prod, physical, y1, 0., tau)
                    s = f.margins(y0, prod, paid, y1, 0., tau)
                    self.assertLessEqual(d["delivery_mixed"], 1e-10)
                    self.assertLessEqual(s["no_sales_mixed"], 1e-10)
                    if qpart == vpart:
                        self.assertLessEqual(d["delivery_any_matched"], 1e-10)
                        self.assertLessEqual(s["settlement_any_matched"], 1e-10)

    def test_shared_rounding_is_not_cumulatively_double_counted(self):
        y0, q, v, y1, h, tau = 1., 11., 13., 17., .005, .4
        bounds = f.margins(y0, q, v, y1, h, tau)
        ends = [f.margins(y0+h*a, q+h*b, v+h*c, y1+h*d, 0, tau)
                for a, b, c, d in product((-1, 1), repeat=4)]
        for k in ["delivery_all", "delivery_seller", "settled_excess_sales",
                  "settled_excess_reserved", "delivery_mixed", "no_sales_mixed",
                  "no_sales_full", "gap_low"]:
            self.assertAlmostEqual(bounds[k], min(r[k] for r in ends))

    def test_prepaid_stock_cannot_be_saved_by_ignoring_sales_timing(self):
        # Current pre-production of 100 only permits 50 reported settlements
        # if customer lots are excluded. With 49, no cash-settlement bridge.
        self.assertEqual(f.margins(0., 50., 50., 100., 0., .5)["settled_excess_reserved"], 0.)
        self.assertGreater(f.margins(0., 49., 49., 100., 0., .5)["settled_excess_reserved"], 0.)
        with self.assertRaises(ValueError):
            f.margins(0., 1., 1., 0., 0., 1.)

    def test_gap_not_a_pledge_or_origin_label(self):
        # Two alternative origin allocations under a no-loss, extra-inflow
        # assumption. Neither establishes whether the lots are sellable.
        original, sales, added = 10.78+736.61, 650.61, 2100.
        allocations = [(original-sales, added), (original, added-sales)]
        for old, new in allocations:
            self.assertAlmostEqual(old+new, 2196.78)
        self.assertNotEqual(*[r[1] for r in allocations])

    def test_unit_conversion_can_work_elsewhere(self):
        # A consistent fixed-unit example, delta S/Q=1-.5*V/Q.
        result = f.fixed_units(dict(S=0.), dict(S=5., Q=10., V=10.),
                               dict(S=8., Q=10., V=14.))
        self.assertEqual(result["max_abs_error_over_Q_min"], 0)

    def test_no_imputed_warehouse_rows(self):
        row = dict(warehouse="融捷集团", last=2, reg=0, logout=1, today=1, diff=-1)
        data = {"2024-12-31": dict(data_date="2024-12-31", source="GFEX warehouse daily",
                                  summary=dict(lc=dict(code="LC", variety="碳酸锂",
                                                       lastWbillQty=2, regWbillQty=0,
                                                       logoutWbillQty=1, wbillQty=1, diff=-1)),
                                  details=dict(lc=[row]))}
        self.assertEqual(f.warehouse(2024, data)["end_group_lots"], 1)
        row["warehouse"] = "融捷股份"
        with self.assertRaises(ValueError):
            f.warehouse(2024, data)
        row.update(warehouse="融捷集团", today=2)
        with self.assertRaises(ValueError):
            f.warehouse(2024, data)

    def test_lp_exact_accounting_and_distinct_infeasibility(self):
        # With no early assembly, the entire observed balance must be free.
        design = dict(advance=0., processing=0., second=.25)
        for sale in (99., 100., 101.):
            panel = [dict(S=2.), dict(S=2., V=sale, Q=100.)]
            args = (panel, design, 1, 1, False)
            self.assertEqual(f.annual_lp(*args, "in", 0, survival=1.), max(sale-100, 0))
            self.assertEqual(f.annual_lp(*args, "gross", 0, survival=1.), abs(sale-100))
            self.assertIsNone(f.annual_lp(*args, "gross", 0, zero_free=True, survival=1.))
            peak = f.annual_lp(*args, "peak", 0, survival=1.)
            self.assertEqual(peak, 2. if sale == 100 else None)

    def test_stable_clock_partial_coverage(self):
        # Never falsely reject exact ledgers under distinct coverage and a
        # time-invariant mixture of order payment and physical handover.
        rng = Random(20261220)
        e, tau, a = .25, .5, .99
        for peak in (0., 7.):
            for _ in range(60):
                kq, kv, ky = [.5+.5*rng.random() for _ in range(3)]
                omega = rng.random()
                due = [rng.random()*12 for _ in range(37)]
                early = [e*d/a for d in due]
                free = [rng.random()*peak for _ in due]
                panel = [dict(S=free[0]+ky*early[0])]
                for year in range(3):
                    q = v = 0.
                    for m in range(12*year, 12*year+12):
                        made = (1-e)*due[m]+early[m+1]
                        q += 9.+kq*made+free[m+1]-a*free[m]
                        v += 9.+kv*(omega*due[m]+(1-omega)*made)
                    t = 12*(year+1)
                    panel.append(dict(S=free[t]+ky*early[t], Q=q, V=v))
                self.assertLessEqual(f.sign_bound(panel, 0., tau)["peak"], max(free)+1e-8)

    def test_sign_bound_vs_dense_grid(self):
        import numpy as np

        panel = f.read(f.OUT)["facts"]["panel"]["碳酸锂"]
        bound = f.sign_bound(panel, .0005, .5)
        r = np.linspace(-1, 2, 300001)
        terms = np.array([b["V"]-b["Q"]+r*(b["S"]-a["S"]) for a, b in zip(panel, panel[1:])])
        worst = np.maximum(np.minimum(terms.max(axis=0), -terms.min(axis=0))-.001*(1+abs(r)), 0)
        both = np.min(worst/(abs(1-r)+.12))
        self.assertLessEqual(bound["peak"], both+1e-7)
        self.assertLess(both-bound["peak"], .01)
        self.assertGreater(bound["violation"], 12.60)
        self.assertAlmostEqual(bound["peak"], 46.14828, places=4)

    def test_stock_balance_final_scope(self):
        r = f.read(f.OUT)
        cases = [a for a in r["linked_monthly"] if a["product"] == "碳酸锂" and a["min_gross"] == 0]
        self.assertEqual(len(cases), 2)
        for row in cases:
            self.assertEqual((row["Q_incl"], row["V_incl"]), (0, 1))
            self.assertGreater(row["no_extra_peak"]["variable"], 390)
        rj = [a for a in r["linked_monthly"] if a["product"] == "RJ"]
        self.assertGreater(min(a["min_in"] for a in rj), 677.)
        self.assertEqual(sum(a["min_gross_zero_free"] is None for a in rj), 6)

    def test_saved_results(self):
        r = f.validate(f.read(f.OUT))
        failed = [(a["product"], a["year"]) for a in r["annual"]
                  if min(a["delivery_any_matched"], a["settlement_any_matched"]) > 0]
        self.assertEqual(failed, [("RJ", 2023), ("RJ", 2025), ("碳酸锂", 2024)])
        self.assertTrue(r["simultaneous_negative_2025"])
        self.assertGreater(r["YS_lc_units"]["max_abs_error_over_Q_min"], .02)
        self.assertEqual(r["conditional_ratios"]["碳酸锂"]["annual_distance_t"], 0)
        self.assertGreater(r["conditional_ratios"]["氢氧化锂"]["annual_distance_t"], 43.74)
        self.assertAlmostEqual(r["group_envelopes"][0]["group_outside_report_min"], 589.215)
        self.assertLess(r["group_envelopes"][1]["max_fraction_of_stock"], .274)
        self.assertIsNone(r["listed_company_receipts_t"])
        changed = deepcopy(r)
        changed["discretionary_t"] = 0
        with self.assertRaises(ValueError):
            f.validate(changed)


if __name__ == "__main__":
    unittest.main()
