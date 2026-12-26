"""Synthetic coverage, sign, and privacy checks for the paired public review."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_public_signs as public


def matrix(value):
    return [[0, value, 0, 0], [value, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]


def sign_fixture(available):
    days = list(available)
    pairs = ((1, -1), (-1, 1), (1, 1), (-1, -1), (0, -1))
    p = [pairs[i % len(pairs)] for i in range(len(days))]
    case = dict(series={d: dict(mean=pair, directions=[0.6051, 0.2049, 0.19])
                        for d, pair in zip(days, p, strict=True)},
                missing=dict.fromkeys(set(public.DAYS) - set(days), "private reason"),
                windows={"all": {"n": len(days)}})
    if len(days) >= 2:
        n = len(days)
        same = sum(x == y != 0 for x, y in p)
        opposite = sum(x*y == -1 for x, y in p)
        direction = [same/n, opposite/n, (n - same - opposite)/n]
        aggregate = case["windows"]["all"]
        aggregate.update(
            model=dict(average_direction=direction, branch_direction=[0.6051, 0.2049, 0.19],
                       total=matrix(.001), within=matrix(-.002), between=matrix(.003),
                       single={"first": {"demand": .1234567, "materials": -.0087654},
                               "last": {"demand": 0., "materials": .0045678},
                               "middle": {"demand": 123456.7, "materials": 234567.8}}),
            market={"primary": dict(direction=[1., 0., 0.], cov=matrix(.003)),
                    "steel": dict(direction=[0., 1., 0.], cov=matrix(-.003))},
            stability={rule: {day: dict(included=[x for x in days if x != day],
                                       total=.001, within=-.002, between=.003, primary=.003,
                                       steel=-.003 if rule == "adjacent" else .003)
                              for day in days} for rule in public.RULES})
    return case


def sequence_fixture(available):
    data = set(available)
    result = dict(failed=dict.fromkeys(set(public.DAYS) - data, "private reason"), calendar={})
    for h, blocks in public.sequences.cohorts().items():
        row = dict(eligible=len(blocks), missing=[block for block in blocks if block[0] not in data])
        admitted = [block for block in blocks if block[0] in data]
        for quantity in public.MARKETS:
            individual = {}
            for i, block in enumerate(admitted):
                full = i % 2 == 0
                marginal = full or (h > 1 and i % 3 == 0)
                reset = (full if h == 1 else marginal) if set(block) <= data else None
                observation = dict(full=full, marginal=marginal, reset=reset, mass=.123456789)
                individual[block[0]] = {k: observation.copy() for k in public.sequences.GROUPS}
            row[quantity] = dict(individual=individual, summary=public.sequences.tally(individual.values()))
        result["calendar"][str(h)] = row
    return result


def audits(available=public.DAYS):
    left, right = sign_fixture(available), sequence_fixture(available)
    return (dict(id=510, family=489, sha256_lf={"private": "e" * 64},
                 cases={p: deepcopy(left) for p in public.POLICIES}),
            dict(id=514, family=489, sha256_lf={"private": "f" * 64},
                 cases={p: deepcopy(right) for p in public.POLICIES}))


class PublicSignsTests(unittest.TestCase):
    def test_whitelist_conditional_quadrants_and_rounded_probability(self):
        left, right = audits()
        out = public.disclose(left, right, 489)
        report = out["policies"][public.POLICIES[0]]["510"]
        table = report["model_direction"]
        self.assertGreater(table["cells"]["price_up_output_down"], 0)
        self.assertGreater(table["cells"]["price_down_output_up"], 0)
        self.assertGreater(table["cells"]["price_up_output_up"], 0)
        self.assertGreater(table["cells"]["price_down_output_down"], 0)
        self.assertGreater(table["cells"]["price_flat_output_down"], 0)
        self.assertEqual(sum(table["cells"].values()), 22)
        self.assertEqual(table["mean_branch_same_percent"], 61)
        self.assertEqual(report["model_covariance"], dict(total="positive", within="negative", between="positive"))
        self.assertEqual(report["market"]["steel"]["opposite"], 22)
        self.assertTrue(report["deletion_robustness"]["adjacent"]["same_sign_as_full"]["steel"])
        self.assertFalse(report["deletion_robustness"]["span"]["same_sign_as_full"]["steel"])
        encoded = json.dumps(out)
        for secret in (*public.DAYS, "sha256_lf", "123456", "234567", "mean_mass", "middle",
                       "private reason", "through_sep25", "after_sep25", "common_lag"):
            self.assertNotIn(secret, encoded)

    def test_small_support_only_releases_denominators(self):
        left, right = audits(public.DAYS[:5])
        policy = public.disclose(left, right, 489)["policies"][public.POLICIES[0]]
        self.assertEqual(policy["510"], dict(n=5, registered_months=22, missing_months=17))
        for window in policy["514"].values():
            for market in public.MARKETS:
                for group in window[market].values():
                    self.assertLess(group["n"], 6)
                    self.assertNotIn("path_feasible", group)
                    self.assertEqual(set(group["reset"]), {"paired_n"})

    def test_reset_uses_its_own_paired_denominator(self):
        left, right = audits(public.DAYS[:12:2])
        policy = public.disclose(left, right, 489)["policies"][public.POLICIES[0]]
        row = policy["514"]["2"]["primary"]["pq"]
        self.assertEqual(row["n"], 6)
        self.assertIn("path_feasible", row)
        self.assertEqual(row["reset"], {"paired_n": 0})
        self.assertTrue(all(value is None for value in
                            policy["510"]["deletion_robustness"]["adjacent"]["same_sign_as_full"].values()))

    def test_one_month_reset_matches_full_path(self):
        left, right = audits()
        group = public.disclose(left, right, 489)["policies"][public.POLICIES[0]]["514"]["1"]["primary"]["pq"]
        self.assertEqual(group["path_feasible"], group["marginal_feasible"])
        self.assertEqual(group["reset"]["both"], group["path_feasible"])
        self.assertEqual(group["reset"]["reset_only"], 0)
        self.assertEqual(group["reset"]["full_only"], 0)

    def test_rejects_different_family_or_missing_root(self):
        left, right = audits()
        right["family"] = 495
        with self.assertRaisesRegex(ValueError, "Different signed family"):
            public.disclose(left, right, 489)
        right["family"] = 489
        right["cases"][public.POLICIES[0]]["failed"][public.DAYS[0]] = "missing"
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            public.disclose(left, right, 489)

    def test_rejects_false_path_and_injected_fractional_count(self):
        left, right = audits()
        row = right["cases"][public.POLICIES[0]]["calendar"]["1"]["steel"]["summary"]["pq"]
        row["any_path"] += .5
        with self.assertRaisesRegex(ValueError, "Invalid aggregate count"):
            public.disclose(left, right, 489)
        row["any_path"] = 0
        with self.assertRaisesRegex(ValueError, "differ from signed windows"):
            public.disclose(left, right, 489)

    def test_rejects_nonfinite_data_and_malformed_deletion(self):
        left, right = audits()
        wrong = deepcopy(left)
        wrong["cases"][public.POLICIES[0]]["windows"]["all"]["model"]["total"][0][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            public.disclose(wrong, right, 489)
        bad = left["cases"][public.POLICIES[0]]["windows"]["all"]["stability"]["adjacent"]
        bad[public.DAYS[0]]["included"].append(public.DAYS[0])
        with self.assertRaisesRegex(ValueError, "linked-deletion support"):
            public.disclose(left, right, 489)

    def test_calls_both_registered_validators_before_attesting(self):
        left, right = audits()
        signs, seq = Path("fixture510"), Path("fixture514")
        with patch.object(public, "private_pair", side_effect=[signs, seq]), patch.object(
                public.signs, "validated", return_value=left) as read_signs, patch.object(
                public.sequences, "validate", return_value=right) as read_sequences:
            out = public.review(signs, seq, 489)
        read_signs.assert_called_once_with(signs, 489)
        read_sequences.assert_called_once_with(seq, 489)
        self.assertTrue(all(out["checks"].values()))

    def test_private_pair_rejects_git_before_touching_receipts(self):
        path = Path.cwd().parent / "private-sign-fixture"
        with patch.object(Path, "is_dir", return_value=True), patch.object(
                Path, "resolve", autospec=True, side_effect=lambda p, **_: p), patch.object(
                Path, "exists", autospec=True, side_effect=lambda p: p == path / ".git"), patch.object(
                Path, "is_file") as file_check:
            with self.assertRaisesRegex(ValueError, "within Git"):
                public.private_pair(path)
        file_check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
