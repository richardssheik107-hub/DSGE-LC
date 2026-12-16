"""Verify that neither stress failures nor overlapping residuals are discarded."""

import unittest
from decimal import Decimal, localcontext

import numpy as np

from scripts.lc_evidence import boundary as b


class Boundary(unittest.TestCase):
    def test_retained_prefix(self):
        def row(prev, ok):
            return {
                "prior_failed": prev,
                "ever_failed": prev or not ok,
                "accepted": ok,
                "domain": "",
                "raw_max": 1e-11 if ok else 1e-6,
                "worst": "e",
                "settlement": 0,
                "independent": None,
                "cI_rel": -0.2,
            }

        xs = [row(prev, ok) for prev in (True, False) for ok in (True, False)]
        out = b.subsequent(xs)
        self.assertEqual(
            (out["failed"], out["first_hits"], out["still_failed"], out["ever_failed"]), (2, 1, 1, 3)
        )
        xs[0]["ever_failed"] = False
        with self.assertRaises(ValueError):
            b.subsequent(xs)

    def test_residual_overlap(self):
        v = [
            {"j": 1, "h": h, "condition": label, "worst": top}
            for label, h, top in [
                ("E35.I", 2, True),
                ("E35.F", 2, False),
                ("E14.ramp", 2, False),
                ("E35.F", 3, True),
            ]
        ]
        c = b.condition_counts(v)
        self.assertEqual(c["entries"], 4)
        self.assertEqual(c["by_label"]["E35.F"], 2)
        self.assertEqual(c["by_block_distinct_states"], {"E14": 1, "E35": 2})
        self.assertEqual(c["by_largest_absolute_residual"], {"E35.I": 1, "E35.F": 1})
        self.assertEqual(b.outside({"residuals": {"a": 1e-8, "b": -1e-6}}), {"b": -1e-6})

    def test_hybrid(self):
        base = np.zeros(17)
        x = np.arange(1, 18)
        self.assertEqual(len(b.MASKS), 8)
        for mask in b.MASKS:
            y = b.mix(base, x, mask)
            self.assertEqual(np.count_nonzero(y), 4 * ("Z" in mask) + 7 * ("K" in mask) + 6 * ("B" in mask))
        np.testing.assert_array_equal(b.mix(base, x, "ZKB"), x)
        np.testing.assert_array_equal(base, np.zeros(17))
        with self.assertRaises(ValueError):
            b.mix(base, x, "all")

    def test_precision(self):
        with localcontext() as ctx:
            ctx.prec = 60
            one = Decimal(1)
            q = Decimal("0.99")
            self.assertEqual(b.hi.discount(q, q, one, [one] * 16, 2), 0)
            self.assertLess(
                b.hi.discount(q, q, one, [one + Decimal("0.01"), one - Decimal("0.01")] * 8, 2), 0
            )
            self.assertNotEqual(b.hi.dec(0.99), q)

    def test_domain_not_zero(self):
        from types import SimpleNamespace as data
        from unittest.mock import patch

        raw = {
            "domain_errors": ["branch 0: Negative capacity queue", "branch 1: Negative capacity queue"],
            "passed": False,
            "max_abs_residual": None,
            "residuals": {},
        }
        c = data(
            consumption=[1, 1, 1, 1],
            inventory=0,
            spot=1.0,
            forward=1.0,
            q=1.0,
            commitment=1.0,
            investment=-0.02,
        )
        m = data(c0=c)
        with (
            patch.object(b.sample, "observe", side_effect=KeyError("diagnostics")),
            patch.object(b.frozen, "at_point", return_value=(c, raw, 1.0e-15)),
        ):
            _, r, _ = b.observe(m, None, False)
        t = b.tally([r])
        self.assertEqual((t["failed"], t["domain"]), (1, 1))
        self.assertIsNone(t["max_raw"])
        self.assertEqual(t["domain_by_distinct_row"], {"Negative capacity queue": 1})
        self.assertEqual(r["J"], -0.02)
        with patch.object(b.sample, "observe", side_effect=KeyError("other")), self.assertRaises(KeyError):
            b.observe(m, None, False)

    def test_continuations_csv(self):
        src = b.audit("boundary").with_suffix(".csv")
        r = b.verify()
        self.assertEqual(b.digest(src, True), r["local_sha256"]["prefix_detail.csv"])
        x = b.rows(src)
        self.assertEqual(len(x), 160)
        q = 0
        for v in r["by_length"]:
            sub = [f for f in x if int(f["k"]) == v["k"]]
            self.assertEqual([int(f["j"]) for f in sub], list(range(16)))
            for key in [
                "failed",
                "n",
                "prior_pass",
                "prior_failed",
                "first_hits",
                "still_failed",
                "ever_failed",
            ]:
                self.assertEqual(sum(int(f[key]) for f in sub), v[key])
            q += v["first_hits"]
        self.assertEqual(q, 44)
        for prefix in [8, 9]:
            self.assertIsNone(r["histories"][prefix]["first_h"])
            self.assertEqual(
                [int(row["first_hits"]) for row in x if int(row["j"]) == prefix and int(row["k"]) == 60],
                [8],
            )

    def test_archived_evidence(self):
        v = b.verify()
        self.assertEqual(v["excess"]["by_block_distinct_states"]["E35"], 164)
        self.assertGreater(v["excess"]["by_block_distinct_states"]["E14"], 0)
        self.assertEqual(v["continuations"]["n"], 2560)
        self.assertEqual(v["diagnostic_states"]["n"], 640)
        self.assertEqual(v["euler"]["coefficient_checks"], 24)
        self.assertFalse(v["valid_after_prior_failure"])
        self.assertEqual(v["euler"]["deep_flag_differences"], 0)
        self.assertEqual(
            [r["first_h"] for r in v["histories"] if r["first_h"] is not None], [34, 34, 29, 29, 62, 62]
        )
