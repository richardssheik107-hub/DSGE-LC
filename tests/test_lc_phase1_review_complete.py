"""Portable checks of the offline five-view page against the independently generated date tables."""

import csv
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts/lc_phase1"
PUBLIC = ROOT / "docs/validation"


class CompleteReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meta = PUBLIC / "lc_phase1_complete_review_20261216.json"
        cls.meta = json.loads(meta.read_text(encoding="utf8"))
        program = "import json,review_complete as r;print(json.dumps([r.render(),r.source_hashes()]))"
        blob = subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", "-c", program], cwd=LIB, timeout=20
        )
        cls.html, cls.hashes = json.loads(blob)
        cls.data = json.loads(cls.html.split('id="comparison">', 1)[1].split("</script>", 1)[0])

    def test_exact_offline_render(self):
        self.assertEqual(self.hashes, self.meta["sha256_lf"])
        self.assertEqual(hashlib.sha256(self.html.encode()).hexdigest(), self.meta["page_sha256_lf"])
        self.assertNotRegex(self.html, r"(?i)file:///|<script [^>]*src=|\bfetch\(|XMLHttpRequest|/desktop/")
        self.assertIn("default-src 'none'", self.html)
        self.assertEqual(self.meta["browser_errors"] + self.meta["external_requests"], 0)
        self.assertEqual(self.meta["views"], 5)
        self.assertEqual(self.meta["controls"]["comparison_views"], 640)
        self.assertEqual(self.meta["controls"]["zero_innovation_views"], 40)
        self.assertGreater(self.meta["controls"]["negative_score_views"], 0)
        exports = self.meta["verified_csv_exports"]
        self.assertEqual(sum(v["data_rows"] for v in exports.values()), 1101)
        prev = json.loads((PUBLIC / "lc_phase1_review_20261216.json").read_text(encoding="utf8"))
        self.assertEqual(
            prev["verified_csv_exports"], {k: v for k, v in exports.items() if k != "comparison"}
        )

    def test_schedules_and_missing_months_stay_distinct(self):
        data = self.data
        self.assertEqual([data[k] for k in ("direct", "more", "visible")], [27, 32, 4])
        self.assertEqual(
            [(r["start"], r["end"], r["ready"]) for r in data["gaps"]],
            [
                ("2022-12", "2023-02", "2023-03-09"),
                ("2024-01", "2024-03", "2024-04-11"),
                ("2024-12", "2025-02", "2025-03-09"),
            ],
        )
        for r in data["gaps"]:
            self.assertLess(r["published"], r["ready"])
            self.assertNotEqual(r["page"], r["schedule"])
        self.assertIn("20240524_1954120", data["advice"])

    def test_score_columns_and_precision(self):
        data = self.data["grid"]
        self.assertEqual(len(data), 320)
        # g=0 and lag=0 reproduce the separate unlinked integration at both cutoffs.
        with (PUBLIC / "lc_phase1_endpoint_scores_20261216.csv").open(encoding="utf-8-sig") as f:
            cases = [
                r
                for r in csv.DictReader(f)
                if r["hold"] == "0" and r["plan"] == "PQM_round" and r["cutoff"] in ("0", "15")
            ]
        self.assertEqual(len(cases), 8)
        for case in cases:
            row = data["|".join((case["target"], case["cutoff"], "substitution", "0", "0"))]
            for i, k in enumerate(("direct", "endpoint", "supplement"), 1):
                self.assertAlmostEqual(row[i], float(case[k]), places=10)
                self.assertAlmostEqual(row[i], row[i + 3], places=10)
        state = data["z_m|15|substitution|0|0"]
        news = data["e_m|15|substitution|0|0"]
        self.assertEqual([round(x * 100, 2) for x in state[1:4]], [32.93, 52.35, 54.36])
        self.assertEqual([round(x * 100, 2) for x in news[1:4]], [34.71, 39.06, 42.96])
        self.assertLess(min(min(row[4:]) for row in data.values()), 0)
        self.assertTrue(
            all(max(map(abs, row)) == 0 for key, row in data.items() if key.startswith("e_m|0|"))
        )
