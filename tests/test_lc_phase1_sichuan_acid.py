"""Public source coverage, annual change arithmetic and no filling of gaps."""

import subprocess
import sys
import unittest
from pathlib import Path


class SichuanTest(unittest.TestCase):
    def test_sources(self):
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "scripts/lc_phase1/sichuan_acid.py"],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )

    def test_mom_and_yoy(self):
        code = """from sichuan_acid import audit_changes
rows=[dict(month=str(i),acid98_cny_t='10',printed_mom_pct='0',printed_yoy_pct='0') for i in range(14)]
rows[3]['printed_mom_pct']='-'
rows[12]['printed_yoy_pct']='1.0'
rows[13]['printed_mom_pct']='2.0'
assert audit_changes(rows)==[('12','yoy'),('13','mom')]
assert rows[3]['mom_status']=='unpublished'
assert rows[0]['mom_status']=='no_previous'
"""
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code],
            check=True,
            cwd=Path(__file__).resolve().parents[1] / "scripts/lc_phase1",
        )
