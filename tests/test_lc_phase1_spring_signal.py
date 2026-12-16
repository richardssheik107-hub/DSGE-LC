"""Sensitivity to new dates, including the misspecified price-linked cases."""

import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(kind):
    with (ROOT / f"docs/validation/lc_phase1_spring_{kind}_20261216.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class SpringSignalTests(unittest.TestCase):
    def test_registered_run(self):
        line = subprocess.check_output(
            [sys.executable, "-X", "utf8", "-B", "spring_signal.py"],
            cwd=ROOT / "scripts/lc_phase1",
            timeout=25,
        )
        self.assertEqual(
            json.loads(line), {"dated": 260, "linked": 320, "paired": 24, "executed_simulation": False}
        )

    def test_nested_current_and_delayed_records(self):
        rows = {(r["hold"], r["cutoff"], r["plan"], r["target"]): r for r in read("scores")}
        self.assertEqual(len(rows), 260)
        for (hold, t, plan, target), v in rows.items():
            if t == "0" and target == "e_m":
                self.assertAlmostEqual(float(v["supplement"]), 0.0, places=10)
            if plan in ("PQ", "P", "PQ_round"):
                self.assertAlmostEqual(float(v["gain"]), 0.0, places=10)
            if hold == "7":
                self.assertLessEqual(
                    float(v["supplement"]), float(rows["0", t, plan, target]["supplement"]) + 1.0e-9
                )
        for target in ("z_m", "e_m", "load", "adjust"):
            times = ["0", "5", "10", "15", "next_end"]
            a = [float(rows["0", d, "PQM_round", target]["supplement"]) for d in times]
            self.assertEqual(a, sorted(a))

    def test_price_repetition_may_worsen_an_unchanged_rule(self):
        table = read("mixing")
        self.assertEqual(sum(float(r["fixed_gain"]) < -1e-9 for r in table), 44)
        for r in table:
            gamma = float(r["gamma"])
            if gamma == 0:
                self.assertAlmostEqual(
                    float(r["supplement_informed"]), float(r["supplement_fixed"]), places=10
                )
            if r["plan"] == "PQM_round" and r["form"] == "substitution" and gamma == 1:
                self.assertAlmostEqual(float(r["supplement_informed"]), float(r["without_M"]), places=10)
        for mc in read("paired_mc"):
            anchors = [
                r
                for r in table
                if all(r[k] == mc[k] for k in ("form", "lag", "gamma", "plan", "cutoff", "target"))
            ]
            self.assertEqual(len(anchors), 1)
            self.assertAlmostEqual(
                float(mc["exact_gain"]), float(anchors[0][mc["rule"] + "_gain"]), places=10
            )
