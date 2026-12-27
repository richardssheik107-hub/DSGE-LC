import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.lc_evidence import dispatch_round_inputs as source
from scripts.lc_evidence.record import months, read


def fixture():
    calendar = months("2024-07", "2026-06")
    planned = {}
    stock = {}
    for i, month in enumerate(calendar):
        previous = 0 if i == 0 else i - 1
        prior_month = calendar[previous]
        planned[month] = {
            "target": month,
            "prior": str(1_000 + previous),
            "prior_half": str(previous + 1),
            "planned": "2000",
            "reported": str(1_000 + i),
            "actual_half": str(i + 1),
            "report_source": f"https://example.test/production/{month}",
            "plan_source": f"https://example.test/production/{prior_month}",
            "release": f"{month}-28 17:30",
            "forecast": f"{prior_month}-28 17:30",
        }
        stock[month] = {
            "month": month,
            "mysteel": str(500 + i),
            "stock_url": f"https://example.test/factory-stock/{month}",
            "stock_sha256": "0" * 64,
        }
    targets = tuple(day for day in calendar[1:] if day != "2025-04")
    return planned, stock, targets


class DispatchRoundInputsTests(unittest.TestCase):
    def test_signed_loader_supplies_exact_receipt_digests_for_both_files(self):
        plans, stocks, days = fixture()
        location = Path("authorized")
        with patch.object(source.signed, "rows", side_effect=[list(plans.values()), list(stocks.values())]) as loader:
            result = source.levels(location, "B", days)
        calls = [item.args for item in loader.call_args_list]
        self.assertEqual(calls, [
            (location / "实据校核_20261225/排产B/issues.csv",
             read(source.signed.PLAN)["local_sha256"]["issues.csv"]),
            (location / "真实校准_20261225/市场B/monthly.csv",
             read(source.signed.STOCK)["local_sha256"]["monthly.csv"]),
        ])
        self.assertEqual(len(result), 22)
        self.assertEqual(result[days[0]], (1000., 1., 1001., 2., 500., 0.5, 501., 0.5))
        self.assertTrue(all(type(value) is float for row in result.values() for value in row))

    def test_calendar_gap_keeps_the_true_previous_month_without_adding_a_target(self):
        plans, stocks, days = fixture()
        with patch.object(source.signed, "sources", return_value=(plans, stocks)):
            result = source.levels(Path("authorized"), "A", days)
        self.assertNotIn("2025-04", result)
        self.assertEqual(result["2025-03"][2:4], (1008., 9.))
        self.assertEqual(result["2025-05"][:2], (1009., 10.))
        self.assertEqual(result["2025-05"][4:6], (509., 0.5))
        self.assertEqual(result["2025-05"][2:4], result["2025-06"][:2])
        self.assertEqual(result["2025-05"][6:8], result["2025-06"][4:6])

    def test_inconsistent_prior_precision_or_report_identity_is_rejected(self):
        plans, stocks, days = fixture()
        first = days[0]
        for key, bad in (("prior_half", "1.5"), ("plan_source", "https://example.test/different")):
            corrupted = dict(plans, **{first: dict(plans[first], **{key: bad})})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "share the same printed production"):
                source._assemble(corrupted, stocks, days)

    def test_missing_stock_provenance_and_nonfinite_quantity_are_rejected(self):
        plans, stocks, days = fixture()
        first = days[0]
        not_signed = dict(stocks, **{first: dict(stocks[first], stock_sha256="")})
        with self.assertRaisesRegex(ValueError, "Missing signed steel stock source"):
            source._assemble(plans, not_signed, days)
        nonfinite = dict(plans, **{first: dict(plans[first], reported="NaN")})
        with self.assertRaisesRegex(ValueError, "Finite positive displayed level"):
            source._assemble(nonfinite, stocks, days)

    def test_wrong_roster_or_edition_fails_before_reading_any_private_files(self):
        _, _, days = fixture()
        for targets in (days[:-1], tuple(reversed(days)), tuple(sorted((*days, "2025-04")))):
            with self.assertRaisesRegex(ValueError, "original 22 ordered market targets"):
                source.levels(Path("unauthorized"), "A", targets)
        with self.assertRaisesRegex(ValueError, "Signed editions only"):
            source.levels(Path("unauthorized"), "C", days)


if __name__ == "__main__":
    unittest.main()
