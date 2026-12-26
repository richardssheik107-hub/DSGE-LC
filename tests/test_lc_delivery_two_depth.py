"""Disclosure and routing checks, plus an optional read-only four-step archive audit."""

from copy import deepcopy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_two_depth as release
from scripts.lc_evidence.record import digest, read, rows


MARKET, FLOW, REPORT = release.market, release.flow, release.rep
PRIVATE_BASE = os.environ.get("LC_TWO_DEPTH_PRIVATE_BASE")
PRIVATE_FIELDS = {
    "avg", "error", "fits", "high", "lower", "mean_coverage_error", "relative",
    "date", "target", "forecast", "local_sha256", "roots", "branches",
}


def keys_of(value):
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in keys_of(item)}
    if isinstance(value, (list, tuple)):
        return {key for item in value for key in keys_of(item)}
    return set()


class DeliveryTwoDepth(unittest.TestCase):
    def setUp(self):
        self.base = Path("fixture_private_study").resolve()
        self.copy = self.base / "isolated_code"
        self.paths = self.base / "marketA", self.base / "marketB"
        self.output = self.copy / "docs/validation" / MARKET.DOC.name

    def test_install_rejects_git_ancestor_before_reading_private_replicas(self):
        git = self.base / ".git"
        with (
            patch.object(release, "ROOT", self.copy),
            patch.object(Path, "exists", autospec=True, side_effect=lambda path: path == git),
            patch.object(release.bundle, "replica_pair") as pair,
            patch.object(release, "write_json") as save,
            self.assertRaisesRegex(ValueError, "isolated non-Git copy"),
        ):
            release.install(self.base, "market", self.paths)
        pair.assert_not_called()
        save.assert_not_called()

    def test_install_stops_on_a_b_disagreement_before_writing(self):
        with (
            patch.object(release, "ROOT", self.copy),
            patch.object(MARKET, "OUT", self.output),
            patch.object(Path, "exists", return_value=False),
            patch.object(release.bundle, "replica_pair", side_effect=ValueError("independent reports differ")),
            patch.object(MARKET, "validate") as validate,
            patch.object(release, "write_json") as save,
            self.assertRaisesRegex(ValueError, "reports differ"),
        ):
            release.install(self.base, "market", self.paths)
        validate.assert_not_called()
        save.assert_not_called()

    def test_install_rejects_resolved_output_outside_isolated_copy(self):
        writable = self.base.parent / "separate_publication_copy" / self.output.name
        resolve = Path.resolve

        def redirected(path, *args, **kwargs):
            if path == self.output or path == self.output.parent:
                return writable if path == self.output else writable.parent
            return resolve(path, *args, **kwargs)

        with (
            patch.object(release, "ROOT", self.copy),
            patch.object(MARKET, "OUT", self.output),
            patch.object(Path, "resolve", autospec=True, side_effect=redirected),
            patch.object(Path, "exists", return_value=False),
            patch.object(release.bundle, "replica_pair", return_value={"id": 484}),
            patch.object(MARKET, "validate", return_value={"id": 484}),
            patch.object(release, "write_json") as save,
            self.assertRaises(ValueError),
        ):
            release.install(self.base, "market", self.paths)
        save.assert_not_called()

    def test_install_preserves_a_differing_existing_private_certificate(self):
        note = dict(id=484)
        with (
            patch.object(release, "ROOT", self.copy),
            patch.object(MARKET, "OUT", self.output),
            patch.object(Path, "exists", autospec=True, side_effect=lambda path: path == self.output),
            patch.object(release.bundle, "replica_pair", return_value=note),
            patch.object(MARKET, "validate", side_effect=[note, {"id": 484, "different": True}]),
            patch.object(release, "write_json") as save,
            self.assertRaisesRegex(ValueError, "Exact certificate"),
        ):
            release.install(self.base, "market", self.paths)
        save.assert_not_called()

    def test_exclusion_summary_only_discloses_supported_counts(self):
        row = dict(n=5, can_match=3, fixed_exit=1, fixed_delivery=1, strictly_joint=2,
                   outside=[1, 2, 3, 0, 4], high=12345.6789, lower=[0.039],
                   date="2026-03")
        fixture = {"pools": {"both": {"all": row}}}
        self.assertEqual(release.exits(fixture), {"dates": 5})
        row["n"] = 6
        disclosed = release.exits(fixture)
        self.assertEqual(disclosed["dates"], 6)
        self.assertFalse(keys_of(disclosed) & PRIVATE_FIELDS)
        output = json.dumps(disclosed)
        self.assertNotIn("2026-03", output)
        self.assertNotIn("12345", output)


@unittest.skipUnless(PRIVATE_BASE, "Private four-step receipts were not supplied")
class LocalFourStepAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(PRIVATE_BASE)
        market_a, market_b = (base / ("市场四期全支" + v) for v in "AB")
        flow_a, flow_b = (base / ("交货四期复核" + v) for v in "AB")
        cls.market = read(market_a / "audit.json")
        cls.flow = read(flow_a / "audit.json")
        if cls.market != read(market_b / "audit.json") or cls.flow != read(flow_b / "audit.json"):
            raise ValueError("The private four-step audit objects disagree")
        for folder, report in ((market_a, cls.market), (market_b, cls.market),
                               (flow_a, cls.flow), (flow_b, cls.flow)):
            for filename, signed in report["local_sha256"].items():
                if digest(folder / filename) != signed:
                    raise ValueError("A private four-step receipt has a stale table")

        cls.calendars = {}
        for scope, source in REPORT.SOURCES.items():
            suffix = "" if scope == "book" else "后段"
            archive = base / f"交付树{suffix}A"
            a, b = (base / f"交付复核{suffix}{v}" for v in "AB")
            cls.calendars[scope] = {}
            for key in REPORT.designs([4]):
                REPORT.replicas(a, b, key)
                dirA, dirB = (MARKET.b.group(path, *key) for path in (a, b))
                audit_a, audit_b = (read(path / "audit.json") for path in (dirA, dirB))
                if audit_a != audit_b:
                    raise ValueError("The private four-step root audits disagree")
                name = REPORT.tag(*key)
                signed = audit_a["local_sha256"]["dates.csv"]
                left, right = (rows(path / "dates.csv", signed) for path in (dirA, dirB))
                if left != right or audit_a["index"] != digest(MARKET.b.group(archive, *key) / "index.json"):
                    raise ValueError("The private four-step calendar receipts disagree")
                for shift in MARKET.b.P["offsets"]:
                    tag = f"{name}_{shift}"
                    calendar = {r["date"]: r["status"] for r in left if int(r["shift"]) == shift}
                    if set(calendar) != set(source.DATES):
                        raise ValueError("A private four-step calendar is incomplete")
                    witness = cls.market[scope]["roots"][tag]
                    if (witness["index"] != audit_a["index"]
                            or witness["branches"] != audit_a["local_sha256"]["branches.csv"]):
                        raise ValueError("The four-step market archive cites different roots")
                    cls.calendars[scope][tag] = calendar

    def test_real_four_step_windows_and_same_design_candidates(self):
        release.verify_windows(self.market, self.flow, self.calendars)
        expected = {}
        for scope, designs in self.calendars.items():
            eligible = [{date for date, state in cal.items() if state == "accepted"}
                        for cal in designs.values()]
            expected[scope] = len(set.intersection(*eligible))
            self.assertEqual(self.market[scope]["paired"], expected[scope])
        self.assertEqual(self.flow["pools"]["d4"]["all"]["n"], expected["book"])
        self.assertEqual(self.flow["pools"]["d4"]["extension"]["n"], expected["tail"])
        passes = MARKET.admissible(self.market["book"], self.market["tail"])
        self.assertTrue(passes == self.market["passes"], "Four-step pass flags must replay")
        for name in passes["both"]:
            for quantity in MARKET.QUANTITIES:
                for window in ("all", "through_sep25", "after_sep25", "common_lag"):
                    view = self.market["book"]["tests"][name][f"{quantity}_{window}"]["available"]
                    self.assertEqual(view["n"], len(MARKET.WINDOWS[window]))
                    self.assertTrue(view["fits"]["kernel"]["robust"])
            tail = self.market["tail"]["tests"][name]["steel_extension"]["available"]
            self.assertEqual(tail["n"], len(MARKET.WINDOWS["extension"]))
            self.assertTrue(tail["fits"]["prior"]["robust"])

    def test_mismatched_paired_count_and_candidate_window_fail(self):
        wrong = deepcopy(self.market)
        wrong["book"]["paired"] = (wrong["book"]["paired"] + 1) % (len(MARKET.WINDOWS["all"]) + 1)
        with self.assertRaises(ValueError):
            release.verify_windows(wrong, self.flow, self.calendars)
        wrong = deepcopy(self.market)
        group = next(iter(wrong["book"]["tests"]))
        view = wrong["book"]["tests"][group]["primary_common_lag"]["available"]
        view["n"] = (view["n"] + 1) % (len(MARKET.WINDOWS["common_lag"]) + 1)
        with self.assertRaises(ValueError):
            release.verify_windows(wrong, self.flow, self.calendars)
        wrong = deepcopy(self.flow)
        pool = wrong["pools"]["d4"]["extension"]
        pool["n"] = (pool["n"] + 1) % (len(FLOW.ALL["extension"]) + 1)
        with self.assertRaises(ValueError):
            release.verify_windows(self.market, wrong, self.calendars)

    def test_real_four_step_compact_output_and_full_depth_gate(self):
        with self.assertRaisesRegex(ValueError, "two-depth"):
            release.endpoints(self.market)
        compact = release.compact(self.market)
        self.assertEqual(compact["designs"], len(self.calendars["book"]))
        self.assertEqual(compact["main_common"], self.market["book"]["paired"])
        self.assertEqual(compact["late_common"], self.market["tail"]["paired"])
        self.assertEqual(compact["accepted"], {k: len(names) for k, names in self.market["passes"].items()})
        for quantity in MARKET.QUANTITIES:
            full = [cases[f"{quantity}_all"]["available"] for cases in self.market["book"]["tests"].values()
                    if cases[f"{quantity}_all"]["available"]["n"] == len(MARKET.WINDOWS["all"])]
            self.assertEqual(compact[quantity]["full"], len(full))
            if full:
                self.assertEqual(compact[quantity]["robust"], sum(x["fits"]["kernel"]["robust"] for x in full))
                self.assertLessEqual(compact[quantity]["high_max"], len(MARKET.WINDOWS["all"]))
        self.assertFalse(keys_of(compact) & PRIVATE_FIELDS)
        disclosed = json.dumps(compact)
        for date in MARKET.WINDOWS["all"]+MARKET.WINDOWS["extension"]:
            self.assertNotIn(date, disclosed)
        for name in self.market["book"]["tests"]:
            self.assertNotIn(name, disclosed)


if __name__ == "__main__":
    unittest.main()
