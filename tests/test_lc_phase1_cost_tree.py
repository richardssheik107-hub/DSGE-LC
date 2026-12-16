"""Exact conditional averaging, earned cost identities and complete sign histories."""

import csv
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts/lc_phase1"


class CostTreeTests(unittest.TestCase):
    def test_published_levels_and_identities(self):
        subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "verify_cost_tree.py"],
            cwd=LIB,
            check=True,
            capture_output=True,
            timeout=60,
        )

    def test_symmetric_kernel_and_commitment_timing(self):
        with (ROOT / "docs/validation/lc_phase1_tree_responses_20261216.csv").open(
            encoding="utf-8-sig"
        ) as file:
            rows = {(int(r["h"]), r["variable"]): r for r in csv.DictReader(file)}
        from math import cosh, prod, sinh

        for h in range(4):
            expected = 0.2 * sinh(0.01 * 0.75**h) * prod(cosh(0.01 * 0.75**j) for j in range(h))
            self.assertAlmostEqual(float(rows[h, "m"]["response"]), expected, places=13)
            for field in ("plus", "minus", "base", "response"):

                def num(k, field=field, h=h):
                    return float(rows[h, k][field])

                self.assertAlmostEqual(num("F") - num("P"), num("basis"), places=13)
                self.assertAlmostEqual(num("expected_spot") - num("F"), num("premium"), places=13)
                if h:
                    self.assertAlmostEqual(num("committed"), float(rows[h - 1, "C"][field]), places=13)
                self.assertAlmostEqual(
                    num("production_resources"),
                    num("input_total") + num("load_total") + num("adjustment_total"),
                    places=13,
                )
            self.assertEqual(rows[h, "premium"]["percent_of_unconditional"], "")
            self.assertEqual(rows[h, "I"]["percent_of_unconditional"], "")

    def test_kernel_collapse_does_not_change_original_choices(self):
        code = """
from cost_tree import *
from solve_settled import Jets
a=Jets()
a.extend()
m=a.policy
s=start(m)
assert len(s)==8 and sum(i for i,_,_ in s)==0
for i,(_,state,_) in enumerate(s):
    lo=m.pack_state(state)
    lo[3]=-SCALE
    current=m.controls(None,np.stack((lo,m.pack_state(state))))
    assert current['collateral'][0]<current['collateral'][1]
    for key,x in current.items():
        if key!='collateral':
            np.testing.assert_allclose(x[0],x[1],rtol=0,atol=2.e-13)
    value,children,ev,ok=observe(m,state,0,i)
    assert len(children)==16 and len(ev['residuals'])==431
    assert value['errors']['paired_control_gap']<1.e-12
"""
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=LIB, check=True, timeout=60)
