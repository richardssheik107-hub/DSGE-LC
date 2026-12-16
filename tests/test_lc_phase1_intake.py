import subprocess
import sys
import unittest
from pathlib import Path


class IntakeTests(unittest.TestCase):
    def run_code(self, code):
        subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", "from intake import *\n" + code],
            cwd=Path(__file__).resolve().parents[1] / "scripts/lc_phase1",
            check=True,
        )

    def test_release(self):
        self.run_code("""d=verify()
assert d['nonmissing']['concentrate_rounded_10kt']==2 and d['nonmissing']['warrants_lots']==22
assert d['monthly_ncm_totals_absent']==MONTHS[:6]
assert d['checks']['affected_bars']==12 and d['checks']['other_settlements_for_review']==36
""")

    def test_weekly_last_not_future(self):
        self.run_code("""a=[{'date':k} for k in ['2024-03-07','2024-03-21','2024-05-02']]
assert index(a,'date',True)=={'2024-03':a[1],'2024-05':a[2]}
for values in (a[::-1],a+a,[{'date':'2025-10-09'}]):
    try: index(values,'date',True)
    except ValueError: continue
    raise AssertionError('Bad dates accepted')
""")

    def test_month_not_duplicated(self):
        self.run_code("""try: index([{'month':'2023-03'}]*2)
except ValueError: pass
else: raise AssertionError('Duplicate month')
""")
