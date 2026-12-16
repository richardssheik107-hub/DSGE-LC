"""Portable generation checks. Automated browser validation is separate and optional."""

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts/lc_phase1"


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meta = ROOT / "docs/validation/lc_phase1_review_20261216.json"
        cls.meta = json.loads(meta.read_text(encoding="utf8"))
        program = "import json,review;print(json.dumps([review.render(),review.source_hashes()]))"
        blob = subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", "-c", program], cwd=LIB, timeout=20
        )
        cls.html, cls.inputs = json.loads(blob)
        section = cls.html.split('<script id="payload" type="application/json">', 1)[1].split(
            "</script>", 1
        )[0]
        cls.data = json.loads(section)

    def test_published_build_and_offline_boundary(self):
        self.assertEqual(self.meta["sha256_lf"], self.inputs)
        self.assertEqual(self.meta["page_sha256_lf"], hashlib.sha256(self.html.encode()).hexdigest())
        self.assertNotIn("/*SEALED_DATA*/", self.html)
        self.assertIn("default-src 'none'", self.html)
        self.assertNotRegex(self.html, r"(?i)file:///|<script [^>]*src=|\bfetch\(|XMLHttpRequest")
        self.assertTrue(all(u.startswith("https://") for u in self.data["files"].values()))
        self.assertEqual(self.meta["browser_errors"], 0)
        self.assertEqual(self.meta["external_requests"], 0)
        self.assertEqual(sum(v["data_rows"] for v in self.meta["verified_csv_exports"].values()), 781)

    def test_mask_dates_and_late_weeks(self):
        for hold in ("0", "7"):
            rows = self.data["months"][hold]
            self.assertEqual(len(rows), 34)
            for field in ("P", "M", "Q_late", "QU", "PQUM"):
                count = self.data["dates"][hold + "_" + field]
                for cut in rows[0]["cutoffs"]:
                    actual = sum(
                        1
                        for r in rows
                        if r[field] and (cut == "eventually" or r[field] <= r["cutoffs"][cut])
                    )
                    self.assertEqual(actual, count[cut])
        self.assertEqual([self.data["dates"][str(h) + "_PQUM"]["at_next_month_end"] for h in (0, 7)], [4, 3])
        rows = self.data["months"]["0"]
        self.assertEqual(
            [r["month"] for r in rows if r["PQUM"] and r["PQUM"] <= r["cutoffs"]["at_next_month_end"]],
            ["2023-09", "2024-05", "2025-08", "2025-09"],
        )
        self.assertEqual({s for r in rows for s in r["gaps"]}, {"2023-01下旬", "2024-02中旬", "2025-01下旬"})

    def test_joint_price_information_is_not_interchangeable(self):
        d = self.data
        self.assertEqual(len(d["mixing"]), 320)
        self.assertEqual(len(d["signals"]), 64)
        self.assertAlmostEqual(d["signals"]["z_m|15|PQM_round"], d["mixing"]["z_m|15|substitution|0|0"][1])
        self.assertGreater(d["mixing"]["z_m|5|substitution|0|0"][1], d["signals"]["z_m|5|PQM_round"])
        self.assertEqual(d["mixing"]["e_m|0|substitution|0|4"], [0.0, 0.0, 0.0])
        self.assertLess(min(a[2] for a in d["mixing"].values()), 0.0)

    def test_explicit_limits_and_original_failures(self):
        d = self.data
        self.assertEqual([r[3] for r in d["records"]], [0, 2823, 0, 0, 0])
        self.assertLessEqual(d["peak"], d["tolerance"])
        self.assertEqual(d["peak"], max(r[4] for r in d["records"] if r[0] == 7))
        self.assertEqual(sum(r[2] for r in d["tree"]), 69904)
        for y in d["y"]:
            self.assertAlmostEqual(y["basis"][3], y["F"][3] - y["P"][3])
            self.assertAlmostEqual(y["premium"][3], y["expected_spot"][3] - y["F"][3])
            self.assertIsNone(y["I"][4])
