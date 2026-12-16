import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "trade_extra", Path(__file__).resolve().parents[1] / "scripts/lc_phase1/trade_extra.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TradeTest(unittest.TestCase):
    def test_archives(self):
        rows = mod.check()
        self.assertEqual(len(rows), 73)
        self.assertEqual(sum(r.get("rows") == 0 for r in rows), 9)

    def test_no_truncation(self):
        for n in (1, 500):
            with self.assertRaises(ValueError):
                mod.read_api({"error": "", "count": n, "data": []}, "202001", n)
        self.assertEqual(mod.read_api({"error": "", "count": 0, "data": []}, "202501", 0), {})

    def test_wrong_month_rejected(self):
        row = {
            "flowCode": "M",
            "partnerCode": 0,
            "period": "202002",
            "typeCode": "C",
            "freqCode": "M",
            "reporterCode": 156,
            "cmdCode": "283691",
            "partner2Code": 0,
            "customsCode": "C00",
            "motCode": 0,
        }
        with self.assertRaises(ValueError):
            mod.read_api({"error": "", "count": 1, "data": [row]}, "202001", 1)
