"""The dated public research overview must rebuild without local market files or a browser."""

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ResearchSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads(
            (ROOT / "docs/validation/lc_phase1_progress_20261216.json").read_text(encoding="utf8")
        )
        cls.page = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "-c",
                    "import json,progress; print(json.dumps(progress.render()))",
                ],
                cwd=ROOT / "scripts/lc_phase1",
                timeout=15,
            )
        )

    def test_snapshot(self):
        self.assertEqual(self.meta["public_sha256"], hashlib.sha256(self.page.encode()).hexdigest())
        for rel, h in self.meta["sha256_lf"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), h
            )
        self.assertIn("32 / 35", self.page)
        self.assertIn("7,062", self.page)
        self.assertIn("合成参数", self.page)
        self.assertEqual(self.page.count('class="phase"'), 4)
        self.assertEqual(self.page.count('class="details"'), 4)
        self.assertEqual(self.page.count('aria-pressed="true"'), 1)

    def test_does_not_embed_local_data(self):
        self.assertIn("default-src 'none'", self.page)
        self.assertNotRegex(
            self.page, r"(?i)file:///|\.xlsx|\.csv|<script [^>]*src=|/desktop/|\bfetch\(|0\.48 个百分点"
        )
        self.assertFalse(self.meta["industry_parameters_estimated"])
