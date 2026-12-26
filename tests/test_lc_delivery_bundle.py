"""Portable tests using synthetic private delivery audit pairs."""

from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_bundle as bundle
from scripts.lc_evidence.record import digest


class BundleTest(unittest.TestCase):
    def replica_fixture(self, root):
        registration = root / "registration.json"
        registration.write_text('{"id": 487}', encoding="utf8")
        paths = tuple(root / version for version in "AB")
        for version, path in zip("AB", paths, strict=True):
            path.mkdir()
            table = path / "private.csv"
            table.write_text("price\n987654.321\n", encoding="utf8")
            self.reseal(path, version, {"id": 487, "local_sha256": {table.name: digest(table)}})
        return paths, (487, registration, ("private.csv",))

    def reseal(self, path, version, report):
        audit = path / "audit.json"
        audit.write_text(json.dumps(report), encoding="utf8")
        stamp = {"version": version, "audit": digest(audit)}
        (path / "replica.json").write_text(json.dumps(stamp), encoding="utf8")

    def test_requires_a_b_replica_and_intact_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, spec = self.replica_fixture(Path(directory))
            self.assertEqual(bundle.replica_pair(paths, spec)["id"], 487)
            with self.assertRaisesRegex(ValueError, "wrong replica"):
                bundle.replica_pair(paths[::-1], spec)
            (paths[1] / "private.csv").write_text("price\n5\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                bundle.replica_pair(paths, spec)

    def test_requires_same_independent_results(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, spec = self.replica_fixture(Path(directory))
            report = bundle.replica_pair(paths, spec)
            self.reseal(paths[1], "B", dict(report, other_result=True))
            with self.assertRaisesRegex(ValueError, "reports differ"):
                bundle.replica_pair(paths, spec)
            with self.assertRaisesRegex(ValueError, "Separate private"):
                bundle.replica_pair((paths[0], paths[0]), spec)

    def test_rejects_missing_pair_artifact_and_hardlink_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            paths, spec = self.replica_fixture(Path(directory))
            other = paths[1] / "private.csv"
            other.rename(paths[1] / "original.csv")
            with self.assertRaisesRegex(ValueError, "missing private"):
                bundle.replica_pair(paths, spec)
            os.link(paths[0] / "private.csv", other)
            with self.assertRaisesRegex(ValueError, "share a file"):
                bundle.replica_pair(paths, spec)

    def test_full_bundle_rejects_missing_study(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "All five study"):
                bundle.build(Path(directory), {})

    def test_cli_writes_nothing_when_required_artifacts_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dest = base / "new"
            args = ["delivery_bundle", "--base", str(base), "--dest", str(dest)]
            for name in bundle.INPUTS:
                args.extend((f"--{name}", str(base / f"{name}A"), str(base / f"{name}B")))
            log = io.StringIO()
            with patch("sys.argv", args), redirect_stderr(log), self.assertRaises(SystemExit) as error:
                bundle.main()
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(dest.exists())
            self.assertNotIn(str(base), log.getvalue())

    def test_parent_rejects_first_innovation(self):
        with patch.object(bundle, "check_hashes"):
            with self.assertRaisesRegex(ValueError, "fixed-parent"):
                bundle.verify_parent(dict(depths=[4, 5], first_nonzero="test"), {}, {})

    def test_paired_dates_must_match_certificates(self):
        scopes, calendars = {}, {}
        for scope, windows in bundle.horizon.WINDOWS.items():
            scopes[scope], calendars[scope] = {}, {}
            dates = bundle.rep.SOURCES[scope].DATES
            for ix, mode, _ in bundle.rep.designs([4]):
                design = f"i{ix}_{mode}"
                for shift in bundle.book.P["offsets"]:
                    for d in bundle.DEPTHS:
                        calendars[scope][f"{design}_d{d}_{shift}"] = dict.fromkeys(dates, "accepted")
                    scopes[scope][f"{design}_{shift}"] = {
                        label: dict(expected=len(bundle.market.WINDOWS[label]),
                                    paired=len(bundle.market.WINDOWS[label]), full_window=True,
                                    missing_d4=[], missing_d5=[], metrics={"test": True})
                        for label in windows
                    }
        report = dict(comparison="finite_horizon_terminal_sensitivity", scopes=scopes)
        with patch.object(bundle, "check_hashes"):
            bundle.verify_horizon(report, calendars)
            date = bundle.market.WINDOWS["all"][0]
            calendars["book"]["i1_free_d5_0"][date] = "failed"
            with self.assertRaisesRegex(ValueError, "paired dates"):
                bundle.verify_horizon(report, calendars)

    def test_numeric_disclosure_is_coarsened_and_small_support_suppressed(self):
        row = dict(tested=5, complete=4, complete_outside=dict(parent_pair=1, child_pair=3, joint=4),
                   private_price=987654.321, date="2026-03", branch=5)
        private = {"book": {"both": {"all_orders": {"plus_stock_display_tolerance": row}}}}
        public = bundle.summarize_parent(private)
        self.assertEqual(public, dict(tested_months=5, complete_months=4,
                                      support="fixed_parent_widest_observation_envelope"))
        row["tested"] = row["complete"] = 6
        public = bundle.summarize_parent(private)
        self.assertEqual(public["complete_exclusion_share_bands"],
                         dict(parent_pair="up_to_one_quarter", child_pair="one_quarter_to_half",
                              joint="half_to_three_quarters"))
        encoded = json.dumps(public)
        for detail in ("987654", "2026-03", "branch"):
            self.assertNotIn(detail, encoded)

    def test_491_uses_distinct_months_instead_of_repeated_design_dates(self):
        row = dict(months=5, date_designs=30, branches=100, date_design_mean={"not_public": 42})
        private = dict(summary=dict(both=dict(ordinary=row)))
        self.assertEqual(bundle.summarize_denominator(private), {"paired_months": 5, "support": "ordinary_months"})

    def test_491_source_must_match_the_root_certificate(self):
        private = {"depths": [4, 5], "source": {"book_i1_free_d4": {"index": "wrong", "dates.csv": "table"}}}
        stamps = {"book": {"i1_free_d4": {"index": "certified", "files": {"dates.csv": "table"}}}}
        with patch.object(bundle.denominator, "validate"):
            with self.assertRaisesRegex(ValueError, "source receipts"):
                bundle.verify_denominator(private, stamps, {})

    def test_497_outputs_counts_without_numeric_extrema_or_months(self):
        fields = ("parent_q", "child_q", "parent_physical", "child_physical", "net_stock")
        window = dict(paired=6, full_window=False, missing_d4=["2026-03"],
                      metrics=dict(delta={key: {"mean": -12.34567} for key in fields}))
        short = deepcopy(window)
        short["paired"] = 5
        private = dict(scopes=dict(book={"d1": {"all": window}, "d2": {"all": short}},
                                   tail={"d1": {"extension": short}}))
        summary = bundle.summarize_horizon(private)
        self.assertEqual(summary["main_designs_with_support"], 1)
        self.assertEqual(summary["mean_change_directions"]["parent_q"]["negative"], 1)
        self.assertNotIn("12.34567", json.dumps(summary))
        self.assertNotIn("2026-03", json.dumps(summary))


if __name__ == "__main__":
    unittest.main()
