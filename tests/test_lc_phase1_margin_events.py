import subprocess
import sys
import unittest
from pathlib import Path


class Notices(unittest.TestCase):
    def test_no_extrapolation(self):
        code = """from margin_events import validate,markup
src,a=validate()
assert len(a['explicit_dates'])==8 and not a['full_timeline']
assert a['conditional_restart_references']==7 and not a['conditional_restart_realizations_verified']
r={'exchange_spec_pct':'10','broker_spec_pct':'15','spec_markup_pp':'5'}
markup(r,'spec')
r['spec_markup_pp']='50'
try:markup(r,'spec')
except ValueError:pass
else:raise AssertionError('percent instead of percentage points')
"""
        subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            cwd=Path(__file__).resolve().parents[1] / "scripts/lc_phase1",
            check=True,
        )
