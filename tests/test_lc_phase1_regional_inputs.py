"""Refuse to pool regions or silently overwrite earlier prints."""

import json
import subprocess
import sys
import unittest
from pathlib import Path


class RegionalInputTests(unittest.TestCase):
    def run_local(self, program):
        script = "from regional_inputs import *\n" + program
        lib = Path(__file__).resolve().parents[1] / "scripts/lc_phase1"
        return json.loads(
            subprocess.check_output([sys.executable, "-B", "-X", "utf8", "-c", script], cwd=lib, timeout=15)
        )

    def test_coverage(self):
        rec = self.run_local("print(json.dumps(verify()))")
        self.assertEqual(rec["quarterly_tables_excluded"], 1)
        self.assertEqual(rec["printed_prices"] - rec["repeated_identical_levels"], 26)
        self.assertEqual(rec["sign_flags"][0]["current_source"], "ah_2025-09")
        self.assertFalse(rec["joined_to_national_panel"])

    def test_distinct_grade_missing_and_year_roll(self):
        result = self.run_local("""
def value(m,g,v):
    return dict(month=m,grade=g,province='AH',item='acid',source=m,offset=0,price_cny_t=D(v),printed_mom_pct=D('-2'))
rows=[value('2023-12','A',100),value('2024-01','B',104),value('2024-02','B',109),value('2024-04','B',108)]
panel,links,repeat=reconcile(rows)
try:
    reconcile(rows+[value('2024-01','B',111)])
except ValueError:
    flag=True
else:
    flag=False
print(json.dumps([len(panel),len(links),repeat,links[0]['sign_conflict'],flag,shift('2024-01',-1)]))
""")
        self.assertEqual(result, [4, 1, 0, 1, True, "2023-12"])
