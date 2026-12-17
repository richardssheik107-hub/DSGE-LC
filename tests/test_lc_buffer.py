"""Cross-check the conditional carry identity and two-date accounting perimeter."""

import json
from dataclasses import replace
from unittest import TestCase

import numpy as np

from model.dsge import Branch, evaluate, solve_anchor
from model.dsge.state import next_state
from scripts.lc_evidence import buffer


class BufferTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = solve_anchor()
        cls.p, cls.c, cls.s = (cls.a[k] for k in ("parameters", "choice", "state"))

    def test_equation_link_preserves_signed_residuals(self):
        # Off-solution pricing, future spot, SDF and borrowing wedge.
        c = replace(self.c, forward=self.c.spot * 1.03, debt_multipliers=np.array([0, 0.02, 0]))
        future = replace(self.c, spot=self.c.spot * 0.94, consumption=self.c.consumption * 1.01)
        realized = next_state(self.s, c, np.zeros(4), self.p)
        raw = evaluate(self.s, c, [Branch(1.0, np.zeros(4), realized, future)], self.p)
        self.assertFalse(raw["passed"])
        result = buffer.threshold(c, self.p, raw)
        self.assertGreater(abs(result["carry_correction"]), 0.01)
        self.assertLess(result["carry_identity_error"], 1e-14)
        self.assertAlmostEqual(result["entry_forward"] * 0.99 * 0.97, c.spot + 0.02)
        raw["residuals"]["E22.futures_I"] *= -1
        with self.assertRaises(ValueError):
            buffer.threshold(c, self.p, raw)

    def test_independent_solvency_bounds(self):
        c, p = self.c, self.p
        for spread in (0, 0.01, 0.25):
            for terms, cap in buffer.limits(c, p, spread).items():
                for factor in (0.9999, 1.0001):
                    d = factor * cap
                    a, b = buffer.cycle(self.a, d, spread, terms)
                    self.assertEqual(a["positive_both"], factor < 1)
                    self.assertAlmostEqual(b["net_imports"], -p.inventory_survival * d)
                    self.assertEqual(a["old_external_claim"], b["new_external_claim"])
                    self.assertEqual(b["new_external_claim"], 0)
                    self.assertEqual(a["new_external_claim"], b["old_external_claim"])
                    # Discounted settlement from opposing gross LC trade legs.
                    net = c.spot * d * (1 + spread - p.inventory_survival * (1 - spread) * p.beta)
                    self.assertAlmostEqual(a["net_final_exports"] + p.beta * b["net_final_exports"], net)
                    if terms == "equal_consumption":
                        storage = p.storage_linear * d + p.storage_quadratic * d**2 / 2
                        lo = net - p.beta * c.consumption[1]
                        hi = c.consumption[1] - storage
                        self.assertEqual(lo < hi, factor < 1)
                        self.assertEqual(lo < a["net_final_exports"] < hi, factor < 1)

    def test_unpaid_or_unowned_flows_are_detectable(self):
        a, b = buffer.cycle(self.a, self.c.q * 0.01, 0.01, "defer")
        self.assertLess(a["trade_income_I"], 0)
        self.assertLess(b["trade_income_I"], 0)
        self.assertGreater(abs(a["budget_I_without_external_account"]), 1e-4)
        self.assertGreater(abs(b["resource_without_final_exports"]), 1e-6)
        self.assertLess(max(a["max_error"], b["max_error"]), 1e-14)
        for d, s, terms in ((-1, 0, "defer"), (1, 1, "defer"), (1, 0, "free")):
            with self.assertRaises(ValueError):
                buffer.cycle(self.a, d, s, terms)

    def test_closed_ledger_does_not_certify_equilibrium(self):
        stats, tables = buffer.compute()
        json.dumps(stats, allow_nan=False)
        self.assertEqual((stats["two_date_cases"], stats["nonpositive_cases"]), (36, 15))
        self.assertEqual(len(tables["buffer_trade.csv"]), 72)
        self.assertFalse(stats["open_economy_equilibrium_solved"])
        ex = stats["example_at_parity_five_pct_Q"]
        self.assertLess(ex["on_delivery"]["cI"][0], 0)
        self.assertIsNone(ex["on_delivery"]["E35_I"])
        self.assertGreater(ex["defer"]["E35_I"], 0.08)
        self.assertAlmostEqual(ex["equal_consumption"]["E35_I"], 0)
        self.assertGreater(ex["equal_consumption"]["E24_dual"], stats["anchor_E24"])
        self.assertAlmostEqual(stats["entry_basis_pct"], 5.69806624)
        carry = tables["buffer_inventory.csv"]
        self.assertEqual(len(carry), len(buffer.RATIOS))
        for prev, cur in zip(carry, carry[1:]):
            self.assertGreater(cur["required_forward"], prev["required_forward"])
            slope = (cur["pv_cost"] - prev["pv_cost"]) / (cur["inventory"] - prev["inventory"])
            self.assertAlmostEqual(slope, (prev["marginal_pv_cost"] + cur["marginal_pv_cost"]) / 2)
