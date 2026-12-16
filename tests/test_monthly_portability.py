"""Cross-platform integrity checks use only tracked public bytes and in-memory changes."""

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

FILE = Path(__file__).resolve().parents[1] / "scripts/build_monthly_observations.py"
SPEC = importlib.util.spec_from_file_location("monthly_portability", FILE)
obs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(obs)
RAW = Path.read_bytes


class MonthlyPortabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(obs.PORTABILITY.read_text(encoding="utf8"))
        cls.historical = json.loads(obs.EVIDENCE.read_text(encoding="utf8"))
        cls.expected = cls.historical["base"]
        rows = obs.read_csv(obs.NBS, ("month", "series", "measure"))
        cls.nbs, cls.missing = obs.nbs_panel(rows, obs.date.fromisoformat(cls.historical["as_of"]))
        cls.core = obs.read_csv(obs.CORE, ("month",))
        cls.derived = obs.csv_bytes(cls.nbs)

    def check_base(self):
        base = obs.base_report(self.core, self.nbs, self.missing)
        obs.check_public_evidence(base, self.derived)
        return base

    def test_both_checkouts_reproduce_each_registered_blob(self):
        self.assertEqual(obs.tracked_sha(obs.EVIDENCE), self.record["original_report_sha256"])
        self.assertEqual(self.historical["pipeline_source_sha256"], self.record["original_pipeline_sha256"])
        for eol in (b"\n", b"\r\n"):
            with (
                self.subTest(eol=eol),
                patch.object(
                    Path, "read_bytes", lambda f, eol=eol: RAW(f).replace(b"\r\n", b"\n").replace(b"\n", eol)
                ),
            ):
                for name, wanted in self.record["tracked_blobs_sha256_lf"].items():
                    self.assertEqual(obs.tracked_sha(obs.ROOT / name), wanted)
                self.assertEqual(self.check_base(), self.expected)
                self.assertTrue(obs.fred_verification())
                self.assertTrue(all("\\" not in k for k in self.expected["source_hashes"]))

    def test_modified_dates_or_price_chain_fail(self):
        for path in (obs.NBS, obs.CORE, obs.PUBLIC):
            data = obs.checkout_bytes(path)
            changed = data.replace(b"2020-01", b"2020-02", 1)
            self.assertNotEqual(changed, data)
            with (
                self.subTest(path=path),
                patch.object(
                    Path,
                    "read_bytes",
                    lambda f, path=path, changed=changed: changed if f == path else RAW(f),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "input fingerprints|price chain"):
                    self.check_base()
                if path == obs.CORE:
                    self.assertFalse(obs.fred_verification())
        with self.assertRaisesRegex(ValueError, "price chain"):
            obs.check_public_evidence(self.expected, self.derived + b" ")

    def test_changed_index_value_is_rejected(self):
        changed = [dict(row) for row in self.nbs]
        changed[0]["cpi_chain_2020_01"] += 0.00001
        with self.assertRaisesRegex(ValueError, "price chain"):
            obs.check_public_evidence(self.expected, obs.csv_bytes(changed))

    def test_invalid_newlines_and_optional_bytes(self):
        for sample in (b"a\r\nb\n", b"a\rb", b"a\r\r\n"):
            with self.subTest(sample=sample), patch.object(Path, "read_bytes", return_value=sample):
                with self.assertRaisesRegex(ValueError, "line endings"):
                    obs.checkout_bytes(obs.PUBLIC)
                self.assertEqual(obs.sha("optional.csv"), hashlib.sha256(sample).hexdigest())

    def test_no_relabeling_of_archived_results_or_source_edits(self):
        for path in (obs.EVIDENCE, FILE):
            with (
                self.subTest(path=path),
                patch.object(
                    Path, "read_bytes", lambda f, path=path: RAW(f) + b" " if f == path else RAW(f)
                ),
                self.assertRaisesRegex(ValueError, "fingerprint differs"),
            ):
                self.check_base()
