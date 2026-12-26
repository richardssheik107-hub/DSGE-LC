"""Synthetic tests for the public depth projection and its receipt boundary."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_public_depth as public


def encoded(value):
    return json.dumps(value, sort_keys=True).encode("utf8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sign_counts(n=2):
    return dict(negative=n, neutral=0, positive=0, unavailable=0)


def fixture(n=6):
    size = public.GROUPS
    market_stats = dict(full=1, joint_better=1, robust=0, components_better=[0, 1, 0, 1],
                        high_min=16, high_max=20, no_zero=1)
    return {
        "484": dict(designs=size, main_common=n, late_common=5, primary=market_stats.copy(),
                    steel=market_stats.copy(), accepted=dict(main=1, tail=1, both=1)),
        "486": dict(dates=n, production_accepted=2, outside=[1, 2, 3, 4, 4],
                    exit_after_q=1, delivery_after_q=2, joint_only=1),
        "487": dict(original=dict(designs_with_support=2, kernel_minus_direct_joint_loss=sign_counts()),
                    stock_bound=dict(designs_with_support=2, kernel_minus_direct_joint_loss=sign_counts())),
        "488": dict(depth=4, observed_months=22, model_designs_with_support=2,
                    observed_correlation_signs=dict.fromkeys(public.CORRELATIONS, "neutral"),
                    raw_mean_correlation_signs={key: sign_counts() for key in public.CORRELATIONS}),
        "490": dict(tested_months=n, complete_months=n,
                    complete_exclusion_share_bands=dict(parent_pair="zero", child_pair="above_three_quarters",
                                                        joint="half_to_three_quarters")),
        "491": dict(paired_months=n, mean_change_direction=dict.fromkeys(public.CHANGES, "positive")),
        "497": dict(registered_designs=public.MATCHED, main_designs_with_support=2, full_main_designs=1,
                    full_extension_designs=1,
                    mean_change_directions={key: sign_counts() for key in public.HORIZON}),
    }


class DisclosureTest(unittest.TestCase):
    def test_horizon_pairs_cannot_be_counted_twice(self):
        self.assertEqual((public.GROUPS, public.MATCHED), (24, 12))
        row = fixture()["497"]
        self.assertEqual(public.disclose_horizon(row)["registered_designs"], 12)
        for design_count in (11, 13, 24):
            with self.assertRaises(ValueError):
                public.disclose_horizon(dict(row, registered_designs=design_count))

    def test_rebuild_does_not_copy_private_fields_or_five_month_conclusions(self):
        original = fixture()
        original["484"]["private_price"] = 98765.4321
        original["497"]["date"] = "2026-03"
        original["497"]["private_audits"] = {"market": "e" * 64}
        output = public.disclose(original)
        text = json.dumps(output)
        for mark in ("98765", "2026-03", "private_audits", "high_min", "high_max",
                     "stock_bound", "accepted", "checks"):
            if mark == "accepted":
                self.assertNotIn('"accepted"', text)
            else:
                self.assertNotIn(mark, text)
        self.assertEqual(output["studies"]["497"]["mean_change_directions"]["parent_q"], sign_counts())
        self.assertEqual(output["studies"]["484"]["extension_common_months"], 5)

    def test_suppresses_under_six_months_even_if_comparison_fields_are_present(self):
        original = fixture(n=5)
        out = public.disclose(original)["studies"]
        self.assertEqual(out["486"], {"paired_months": 5})
        self.assertEqual(out["491"], {"paired_months": 5})
        self.assertEqual(out["490"], {"tested_months": 5, "complete_months": 5})

    def test_integer_domains_and_direction_totals_fail_closed(self):
        for bad in (1.25, True, -1, 7):
            with self.subTest(bad=bad):
                row = fixture()
                row["486"]["outside"][0] = bad
                with self.assertRaisesRegex(ValueError, "Invalid aggregate count"):
                    public.disclose(row)
        row = fixture()
        row["497"]["mean_change_directions"]["parent_q"]["positive"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid direction totals"):
            public.disclose(row)
        row = fixture()
        row["491"]["mean_change_direction"]["root_q_slope"] = "2026-03"
        with self.assertRaisesRegex(ValueError, "Unexpected disclosure category"):
            public.disclose(row)

    def test_market_and_flow_support_must_match(self):
        original = fixture()
        original["486"]["dates"] = 5
        with self.assertRaisesRegex(ValueError, "month counts differ"):
            public.disclose(original)

    def test_rejects_duplicate_and_nonfinite_json_fields(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            public.json_bytes(b'{"dates":98987.11,"dates":5}')
        for number in (b'NaN', b'1e999'):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                public.json_bytes(b'{"number":'+number+b'}')

    def test_horizon_month_support_is_bound_to_market_receipts(self):
        market = dict(passes={}, book=dict(roots={}), tail=dict(roots={}))
        horizon = {"scopes": {"book": {}, "tail": {}}}
        for scope, windows in public.bundle.horizon.WINDOWS.items():
            cohort = public.MAIN if scope == "book" else public.TAIL
            for ix, mode, _ in public.rep.designs([4]):
                for offset in public.market.b.P["offsets"]:
                    for d in (4, 5):
                        market[scope]["roots"][f"i{ix}_{mode}_d{d}_{offset}"] = {"n": cohort}
                    horizon["scopes"][scope][f"i{ix}_{mode}_{offset}"] = {
                        label: dict(expected=len(public.market.WINDOWS[label]),
                                    paired=len(public.market.WINDOWS[label]),
                                    missing_d4=[], missing_d5=[], full_window=True)
                        for label in windows}
        timing = {"book": {"tests": {label: {"groups": {
            str(i): {"steel_all": {"available": {"score": {"n": 22}}}}
            for i in range(public.GROUPS)
        }} for label in public.bundle.timing.CASES}}}
        reports = dict(market=market, horizon=horizon, timing=timing,
                       covariance=dict(depth=4, book={"truth": {"all": {"n": 22}}, "cases": {}}),
                       parent=dict(depths=[4, 5], first_nonzero=None), denominator=dict(depths=[4, 5]))
        with patch.object(public.market, "admissible", return_value={}):
            public.check_projection_support(reports)
            coverage = horizon["scopes"]["book"]["i1_free_0"]["all"]
            coverage.update(missing_d4=[public.market.WINDOWS["all"][0]], paired=21, full_window=False)
            with self.assertRaisesRegex(ValueError, "count differs from market"):
                public.check_projection_support(reports)


class ReceiptBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.base = Path.cwd().parent / "synthetic-private-study"
        self.copy = self.base / "isolated"
        self.work = self.base / "work"
        self.summary = self.base / "private-summary" / "summary.json"

    def test_private_copy_rejects_git_ancestor(self):
        with patch.object(Path, "exists", autospec=True, side_effect=lambda p: p == self.base / ".git"):
            with self.assertRaisesRegex(ValueError, "outside Git"):
                public.no_git(self.copy)

    def test_confined_rejects_redirected_private_input(self):
        path = self.work / "out"
        with patch.object(Path, "resolve", return_value=self.copy / "out"):
            with self.assertRaisesRegex(ValueError, "canonical path"):
                public.confined(path, self.work)

    def test_source_checker_rejects_isolated_source_drift_and_pin_injection(self):
        source = public.ROOT / "scripts/lc_evidence/record.py"
        relative = source.relative_to(public.ROOT)
        pins = {"sha256_lf": {relative.as_posix(): "b" * 64}}
        with patch.object(public, "confined", side_effect=lambda path, parent: path), patch.object(
                public, "no_git"), patch.object(public, "digest", return_value="b" * 64):
            check = public.source_checker(self.copy)
            check(pins, [source])
            pins["sha256_lf"]["unregistered.csv"] = "c" * 64
            with self.assertRaisesRegex(ValueError, "Source fingerprints|source fingerprints"):
                check(pins, [source])
        with patch.object(public, "confined", side_effect=lambda path, parent: path), patch.object(
                public, "no_git"), patch.object(public, "digest", side_effect=["b" * 64, "c" * 64]):
            with self.assertRaisesRegex(ValueError, "source differs"):
                public.source_checker(self.copy)(pins, [source])

    def test_original_a_b_receipts_must_match_the_signed_audit_and_tables(self):
        csv = b"target\n123456.7\n"
        signed = encoded(dict(id=497, local_sha256={"monthly.csv": digest(csv)}))
        paths = {}
        for version in "AB":
            folder = self.work / ("horizon" + version)
            paths[folder / "audit.json"] = signed
            paths[folder / "replica.json"] = encoded(dict(version=version, audit=digest(signed)))
        with patch.object(public, "confined", side_effect=lambda path, parent, **kw: path), patch.object(
                public, "no_git"), patch.object(Path, "samefile", return_value=False), patch.object(
                Path, "read_bytes", autospec=True, side_effect=paths.__getitem__), patch.object(
                public, "digest", return_value=digest(csv)) as table_hash:
            result = public.read_pair(self.work, "horizon", 497, ("monthly.csv",), digest(signed))
            self.assertEqual(result["id"], 497)
            with self.assertRaisesRegex(ValueError, "audit or version stamp"):
                public.read_pair(self.work, "horizon", 497, ("monthly.csv",), "a" * 64)
            table_hash.return_value = "a" * 64
            with self.assertRaisesRegex(ValueError, "signed table differs"):
                public.read_pair(self.work, "horizon", 497, ("monthly.csv",), digest(signed))

    def test_review_checks_installed_receipts_and_reconstructed_summary(self):
        studies = fixture()
        summary = dict(scope="retrospective", studies=deepcopy(studies), sha256_lf={},
                       private_audits=dict(market="a" * 64, flow="b" * 64))
        market, flow = {"id": 484}, {"id": 486}
        contract = dict(market=(484, (), []), flow=(486, (), []))
        paths = {self.copy / public.market.OUT.relative_to(public.ROOT): encoded(market),
                 self.copy / public.flow.OUT.relative_to(public.ROOT): encoded(flow)}

        def read_path(path):
            return encoded(summary) if path == self.summary else paths[path]

        with patch.object(public, "locations", return_value=(self.copy, self.work, self.summary)), patch.object(
                public, "source_contract", return_value=([], contract)), patch.object(
                public, "source_checker"), patch.object(public, "confined", side_effect=lambda path, parent: path), patch.object(
                public, "read_pair", side_effect=lambda work, name, *args: {"market": market, "flow": flow}[name]), patch.object(
                public, "rebuilt_studies", return_value=studies), patch.object(
                Path, "read_bytes", autospec=True, side_effect=read_path):
            output = public.review(self.base, self.copy, self.work, self.summary)
            self.assertTrue(all(output["checks"].values()))
            self.assertNotIn("private_audits", output)
            summary["studies"]["484"]["primary"]["full"] = 99
            with self.assertRaisesRegex(ValueError, "summary differs"):
                public.review(self.base, self.copy, self.work, self.summary)
            paths[self.copy / public.market.OUT.relative_to(public.ROOT)] = b'{"id":0}'
            with self.assertRaisesRegex(ValueError, "Installed precise certificate differs"):
                public.review(self.base, self.copy, self.work, self.summary)


if __name__ == "__main__":
    unittest.main()
