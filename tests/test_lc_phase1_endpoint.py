"""Uninterpolated two-month differences of reported endpoints and dated projection checks."""

import csv
import itertools
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts/lc_phase1"


def rows(name):
    with (ROOT / f"docs/validation/lc_phase1_endpoint_{name}_20261216.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class EndpointTests(unittest.TestCase):
    def test_unobserved_levels_have_no_effect(self):
        code = """
import numpy as np
from endpoint import H,J,design,load,calendar,masks
calendar_rows=calendar(load())
operator,dates=design()
true_levels=np.random.default_rng(812).normal(size=H+1)
keep=np.array([bool(r['complete']) for r in calendar_rows])
raw=true_levels.copy()
raw[~keep]=98765.4321
for offset in (H,2*H):
    D=operator[offset:offset+H,offset:offset+H]
    x=D@np.diff(raw)
    np.testing.assert_allclose(x[keep[1:]],np.diff(true_levels[keep]),rtol=0.,atol=5e-11)
    assert not np.any(x[~keep[1:]])
assert np.allclose(operator[:H,:H],np.eye(H))
assert np.allclose(operator[3*H:,3*H:],np.eye(operator.shape[0]-3*H))
k0=(0,'0','PQM_round')
k1=(0,'15','PQM_round')
a=masks([k0,k1],0)
for j in range(H):
 assert H+j not in a[k0][j]
 assert (H+j in a[k1][j])==bool(keep[j+1])
"""
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=LIB, check=True, timeout=20)

    def test_dated_contrasts_do_not_compress_time(self):
        result = subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", "endpoint.py"], cwd=LIB, timeout=30
        )
        self.assertEqual(json.loads(result)["dates"], 31)
        dated = rows("dates")
        self.assertEqual(sum(int(r["months"]) for r in dated), 34)
        long = [r for r in dated if r["months"] == "2"]
        self.assertEqual([r["m_release"] for r in long], ["2023-03-09", "2024-04-11", "2025-03-09"])
        self.assertEqual([r["joint_date"] for r in long], ["", "2024-06-27", "2025-09-16"])
        self.assertTrue(all(a["end"] == b["start"] for a, b in itertools.pairwise(dated)))

    def test_information_order_and_signal_separation(self):
        values = rows("scores")
        self.assertEqual(len(values), 260)
        for row in values:
            a, b, c = [float(row[k]) for k in ("direct", "endpoint", "supplement")]
            self.assertTrue(a <= b + 1e-9 and b <= c + 1e-9)
            if row["cutoff"] == "0" and row["target"] == "e_m":
                self.assertAlmostEqual(b, 0, places=10)
        variants = rows("mixing")
        self.assertEqual(len(variants), 320)
        for row in variants:
            a, b, c = [float(row[k + "_informed"]) for k in ("direct", "endpoint", "supplement")]
            self.assertTrue(a <= b + 1e-9 and b <= c + 1e-9)
            self.assertGreaterEqual(b + 1e-9, float(row["endpoint_fixed"]))
        self.assertTrue(any(float(r["endpoint_fixed"]) < 0 for r in variants))
        self.assertEqual(len(rows("paired_mc")), 48)
