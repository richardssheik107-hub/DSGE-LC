"""No private observations are required for the accounting and gap tests."""

import json
import subprocess
import sys
import unittest
from pathlib import Path


class AshSensitivities(unittest.TestCase):
    def trial(self, code):
        lib = Path(__file__).resolve().parents[1] / "scripts/lc_phase1"
        call = "from ash_comparison import *\n" + code
        return json.loads(
            subprocess.check_output([sys.executable, "-B", "-X", "utf8", "-c", call], cwd=lib, timeout=20)
        )

    def test_only_published_endpoints(self):
        meta = self.trial("print(json.dumps(verify()))")
        self.assertEqual([meta[k]["number"] for k in ("single", "cumulative")], [28, 3])
        self.assertEqual(meta["levels"], 32)
        self.assertFalse(meta["timing_verified"])
        self.assertEqual(meta["monthly_values_inserted"], 0)

    def test_units_and_distinct_alkalis(self):
        a, b, missing = self.trial("""
prices=dict(ash_mean=200,ash_last=80,acid_mean=70)
raw=dict(month='2023-01',sc6_cny=1000,acid=268,naoh=48,basket=8045.9,cpi=1)
a=levels(raw,prices)
b=levels(raw,dict(prices,ash_mean=300))
gap=levels(dict(raw,basket='',naoh='',acid=''),prices)
print(json.dumps([a,b,gap]))
""")
        self.assertAlmostEqual(a["original"], 8045.9)
        self.assertAlmostEqual(a["mean_ash"], 8045.9 + 2.35 * 200)
        self.assertAlmostEqual(a["last_ash"], 8045.9 + 2.35 * 80)
        self.assertAlmostEqual(a["mean_swap"], 8045.9 + 2.35 * 200 - 2.68 * 30)
        self.assertAlmostEqual(b["mean_ash"] - a["mean_ash"], 235)
        self.assertIsNone(missing["mean_ash"])
        self.assertIsNone(missing["mean_swap"])

    def test_reversal_and_deflation_without_interpolation(self):
        r = self.trial("""
def item(m,cpi,x,ash):
    return dict(month=m,cpi=cpi,original=x,ash_amount=ash,mean_ash=x+ash,last_ash=x+ash,mean_swap=x+ash)
x=changes(item("2023-04",1,100,50),item("2023-06",1.1,121,11),2)
print(json.dumps(x))
""")
        self.assertEqual(r["months"], 2)
        self.assertEqual(r["ash_flip"], 1)
        self.assertAlmostEqual(r["original_pct"], 10)
        self.assertAlmostEqual(r["ash_pct"], -20)
        self.assertAlmostEqual(r["rate_gap_pp"], -30)
        self.assertAlmostEqual(r["total_change"], -33)
        self.assertAlmostEqual(r["power_offset"] * 2900, 33)
        self.assertAlmostEqual(r["gas_offset"] * 1414.5, 33)
