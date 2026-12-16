"""Offline: source metadata, wrong-month exclusion, calendar weighting and independent fees."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


class PowerSupplyTests(unittest.TestCase):
    def run_local(self, code):
        lib = Path(__file__).resolve().parents[1] / "scripts/lc_phase1"
        return json.loads(subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", "-c", "from power_supply import *\n" + code],
            cwd=lib, timeout=15,
        ))

    def test_coverage_and_gap(self):
        proof = self.run_local("print(json.dumps(verify()))")
        self.assertEqual(proof["months_by_grid"], {"SC": 34, "DZ": 3})
        self.assertEqual(proof["missing_sc"], ["2024-01"])
        self.assertEqual(proof["matching_adjacent_months"], ["2023-12", "2024-02"])
        self.assertFalse(proof["grids_pooled"] or proof["firm_settlement_verified"])

    def test_calendar_uses_days_and_does_not_fill_other_grid(self):
        month = self.run_local("""
def row(start, end, price, grid="SC"):
    return dict(month=end[:7], first=start, last=end, table=1, grid=grid, flat=price)
data = [row("2022-10-26","2022-11-25","1"), row("2022-11-26","2022-12-25","7")]
first = next(calendar(data, 1))
other = next(calendar([row("2022-11-01","2022-11-30","13","DZ")], 1))
try:
    next(calendar(data[:1], 1))
except ValueError:
    print(json.dumps([float(first['SC_flat_cny_kwh']), other['SC_flat_cny_kwh']]))
""")
        self.assertEqual(month, [2, None])

    def test_wrong_fee_is_rejected(self):
        result = self.run_local("""
r = dict(file="fixture", month="2024-05", agent="3", loss="1", network="2", system="-1",
         fund="1", peak="8", flat="6", valley="4", sharp="", demand="1", capacity="1")
check_prices(r)
try:
    check_prices(dict(r, system="1"))
except ValueError as err:
    print(json.dumps(str(err)))
""")
        self.assertEqual(result, "components fixture")
