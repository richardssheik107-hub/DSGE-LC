from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_industry_direct as direct


def sample():
    windows = {"extension": ["2023-06", "2025-06"], "main": ["2023-10", "2025-06"]}
    dates = direct.months(*windows["extension"])
    certificate = {"windows": windows, "result": {}}
    for method in ("rectangle", "shared_axis"):
        certificate["result"][method] = {
            key: dict(levels=count, fixed_relative_capacity=False,
                      directions={"capacity": {"rise": 1, "fall": 0, "undetermined": count - 2}})
            for key, count in (("extension", 25), ("main", 21))
        }

    source = {"bytes": 123, "sha256": "public source hash", "name": "chart.pdf",
              "issue": "2025-07-10", "url": "https://example.org/chart.pdf",
              "start": dates[0], "end": dates[-1]}
    bars = {}
    error = Fraction(100, direct.old.AXIS_MAX)
    for i, month in enumerate(dates):
        row = {"month": month, "issue": source["issue"], "source_url": source["url"],
               "sha256": source["sha256"]}
        for key, level in (("sc", 10000 if i < 12 else 20000), ("mica", 10000)):
            row[key] = str(level)
            row[key + "_low"] = str(Fraction(level - 100) / (1 + error))
            row[key + "_high"] = str(Fraction(level + 100) / (1 - error))
        bars[month] = row
    return bars, source, certificate


class IndustryDirectTest(unittest.TestCase):
    def test_two_raw_layer_bands_and_signed_capacity_counts(self):
        bars, _, certificate = sample()
        panels, aggregate = direct._bands(bars, certificate)
        self.assertEqual(set(panels), {"full25", "main21"})
        self.assertEqual(panels["full25"]["month"][:2], ("2023-06", "2023-07"))
        self.assertEqual(panels["main21"]["month"][0], "2023-10")
        self.assertEqual(panels["main21"]["month"][-1], "2025-06")
        self.assertEqual(panels["full25"]["lo"].shape, (25, 2))
        self.assertEqual(panels["main21"]["hi"].shape, (21, 2))
        row = bars["2024-06"]
        i = panels["full25"]["month"].index("2024-06")
        np.testing.assert_equal(panels["full25"]["lo"][i],
                                [float(Fraction(row[key + "_low"])) for key in ("sc", "mica")])
        leap = panels["full25"]["month"].index("2024-02")
        normal = panels["full25"]["month"].index("2025-02")
        self.assertEqual(panels["full25"]["days"][[leap, normal]].tolist(), [29, 28])
        for key, numbers in (("full25", (156, 25)), ("main21", (104, 21))):
            for method, status in aggregate[key].items():
                with self.subTest(key=key, method=method):
                    self.assertFalse(status["fixed_relative_capacity"])
                    self.assertEqual((status["pairwise_disjoint"], status["leave_one_rejects_fixed"]),
                                     numbers)
        json.dumps(aggregate, allow_nan=False)

    def test_both_archive_paths_use_the_same_expected_hash(self):
        bars, source, certificate = sample()
        data = {
            direct.REG: {"id": 834}, direct.old.OUT: certificate,
            direct.SOURCE_REG: {"public_files": {"ZC20250710": source}},
            direct.old.STACK: {"local_sha256": {"stack.csv": "signed-chart-digest"}},
        }
        with (patch.object(direct, "read", side_effect=data.__getitem__),
              patch.object(direct.old, "verify", side_effect=lambda c: c) as verify,
              patch.object(direct, "rows", return_value=list(bars.values())) as rows,
              patch.object(direct, "digest", return_value=source["sha256"]),
              patch.object(direct, "fingerprints", return_value={"portable": "digest"}),
              patch.object(Path, "stat", return_value=SimpleNamespace(st_size=source["bytes"]))):
            a, public_a = direct.load("synthetic-study", "A")
            b, public_b = direct.load("synthetic-study", "B")
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(public_a, public_b)
        np.testing.assert_array_equal(a["full25"]["lo"], b["full25"]["lo"])
        self.assertEqual(public_a["stack_sha256"], "signed-chart-digest")
        self.assertEqual([call.args[0].parent.name for call in rows.call_args_list],
                         ["核验", "试算02"])
        self.assertEqual([call.args[1] for call in rows.call_args_list], ["signed-chart-digest"] * 2)

    def test_rejects_mixed_chart_rows_and_incomplete_dates(self):
        bars, source, certificate = sample()
        data = {
            direct.REG: {"id": 834}, direct.old.OUT: certificate,
            direct.SOURCE_REG: {"public_files": {"ZC20250710": source}},
            direct.old.STACK: {"local_sha256": {"stack.csv": "signed-chart-digest"}},
        }
        table = list(bars.values())
        with (patch.object(direct, "read", side_effect=data.__getitem__),
              patch.object(direct.old, "verify", side_effect=lambda c: c),
              patch.object(direct, "rows") as rows,
              patch.object(direct, "digest", return_value=source["sha256"]),
              patch.object(Path, "stat", return_value=SimpleNamespace(st_size=source["bytes"]))):
            rows.return_value = table[:-1]
            with self.assertRaisesRegex(ValueError, "consecutive chart calendar"):
                direct.load("synthetic-study", "A")
            rows.return_value = [dict(table[0], issue="2025-06-01"), *table[1:]]
            with self.assertRaisesRegex(ValueError, "one signed original"):
                direct.load("synthetic-study", "A")


if __name__ == "__main__":
    unittest.main()
