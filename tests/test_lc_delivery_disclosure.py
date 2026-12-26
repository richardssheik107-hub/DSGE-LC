"""Offline schema and disclosure checks for the #498 and #499 public receipts."""

from copy import deepcopy
from datetime import date
import json
import sys
import unittest

from scripts.lc_evidence import delivery_route as route, delivery_use as use
from scripts.lc_evidence.record import check_hashes, digest, require

SIGN_FIELDS = {"positive", "negative", "crosses_zero"}
ROUTE_MONTHS = set(route.PROTOCOL["targets"])


def exact_keys(row, keys):
    require(type(row) is dict and set(row) == set(keys), "Unregistered public fields")


def unique_object(items):
    result = dict(items)
    require(len(items) == len(result), "Duplicate public JSON key")
    return result


def public_json(path):
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_object)


def bounded_count(value, maximum):
    require(type(value) is int and 0 <= value <= maximum, "Out-of-range public count")
    return value


def partition(row, total):
    require(type(row) is dict and row.keys() <= SIGN_FIELDS, "Unregistered direction class")
    require(sum(bounded_count(n, total) for n in row.values()) == total, "Incomplete classification counts")


def adjacent_pairs(months):
    dates = set(months)
    return sum(use.previous(month) in dates for month in dates)


def verify_use(receipt):
    exact_keys(receipt, {"id", "version", "archive", "sha256_lf", "independent_replays",
                        "private_intervals_equal", "observations", "placed_at_previous_month_for_lfp_schedule",
                        "contemporaneous_trade_inputs", "classifications"})
    check_hashes(receipt, use.SOURCE_FILES)
    require(digest(use.DESIGN, True) == use.DESIGN_HASH
            and receipt["id"] == use.SPEC["id"] and receipt["version"] == use.SPEC["version"]
            and receipt["archive"] == use.SPEC["archive_version"], "Unregistered use experiment")
    require(bounded_count(receipt["independent_replays"], 2) == 2
            and receipt["private_intervals_equal"] is True
            and receipt["placed_at_previous_month_for_lfp_schedule"] is True
            and bounded_count(receipt["contemporaneous_trade_inputs"], 0) == 0,
            "Unexpected reproduction metadata")
    n = len(use.WINDOWS["extension"])
    group_sizes = {key: len(dates) for key, dates in use.GROUPS.items()}
    expected = dict(extension=n, extension_use_missing=(
        n - group_sizes["extension_strict"] - group_sizes["extension_date_uncertain"]), **group_sizes)
    exact_keys(receipt["observations"], expected)
    require(all(bounded_count(receipt["observations"][key], size) == size
                for key, size in expected.items()), "Unregistered use coverage")
    exact_keys(receipt["classifications"], {str(factor) for factor in use.FACTORS})
    for tables in receipt["classifications"].values():
        exact_keys(tables, {"historical_changes", "lfp_lower_bound", "lfp_surprise",
                            "reported_use", "sensitivity_changes"})
        exact_keys(tables["reported_use"], use.GROUPS)
        for group, metrics in tables["reported_use"].items():
            exact_keys(metrics, {"bridge", "improvement", "output_gap"})
            for classes in metrics.values():
                partition(classes, group_sizes[group])
        partition(tables["lfp_surprise"], n)
        exact_keys(tables["lfp_lower_bound"], {"same_month", "next_month"})
        for mode, metrics in tables["lfp_lower_bound"].items():
            exact_keys(metrics, {"exit", "q"})
            expected_obs = n if mode == "same_month" else n - 1
            for values in metrics.values():
                exact_keys(values, {"observations", "shortfall"})
                require(bounded_count(values["observations"], expected_obs) == expected_obs,
                        "Unregistered LFP coverage")
                bounded_count(values["shortfall"], expected_obs)
        groups = {
            "historical_changes": use.GROUPS["historical_strict"],
            "sensitivity_changes": use.GROUPS["extension_date_uncertain"] + use.GROUPS["extension_strict"],
        }
        for label, months in groups.items():
            values = tables[label]
            exact_keys(values, {"pairs", "same_direction"})
            exact_keys(values["same_direction"], {"q", "exit"})
            n_pairs = adjacent_pairs(months)
            require(bounded_count(values["pairs"], n_pairs) == n_pairs, "Unregistered adjacent changes")
            for count in values["same_direction"].values():
                bounded_count(count, n_pairs)
    return receipt


def month_list(values):
    require(type(values) is list and all(type(x) is str and x in ROUTE_MONTHS for x in values),
            "Unregistered month or submonthly date")
    require(values == sorted(set(values)), "Duplicate or out-of-order month")
    return set(values)


def verify_route(receipt):
    exact_keys(receipt, {"version", "targets", "archives_compared", "sha256_lf", "result"})
    result = receipt["result"]
    exact_keys(result, {"tiers", "added_scored", "common_scored", "dual_cost_dates",
                        "dual_body_dates", "target_output_with_prior", "output_reported_change_breaks"})
    exact_keys(result["tiers"], route.TIERS)
    exact_keys(result["dual_body_dates"], route.TIERS)
    targets = month_list(receipt["targets"])
    paired_output = month_list(result["target_output_with_prior"])
    require(month_list(result["output_reported_change_breaks"]) <= targets, "Unregistered route warning")
    month_list(result["added_scored"])
    month_list(result["common_scored"])
    previous = [route.previous_month(date.fromisoformat(m + "-01")) for m in targets]
    maximum_dates = (date.fromisoformat(max(targets) + "-01") -
                     date.fromisoformat(min(previous) + "-01")).days
    total = bounded_count(result["dual_cost_dates"], maximum_dates)
    for info in result["tiers"].values():
        exact_keys(info, {"eligible", "scored", "first_seen_verified",
                          "same_source_output_and_utilization", "counts"})
        eligible = month_list(info["eligible"])
        require(month_list(info["scored"]) <= paired_output, "Scored output has no comparable predecessor")
        require(month_list(info["first_seen_verified"]) <= eligible
                and month_list(info["same_source_output_and_utilization"]) <= eligible,
                "Unregistered route support")
    baseline, current = (bounded_count(result["dual_body_dates"][tier], total) for tier in route.TIERS)
    require(baseline <= current, "Evidence upgrades cannot reduce the count of body pairs")
    for tier, body_pairs in zip(route.TIERS, (baseline, current), strict=True):
        require(2 * len(result["tiers"][tier]["eligible"]) <= body_pairs,
                "Fewer body pairs than the scheduled windows require")
    return route.verify(receipt)


class DeliveryDisclosureTest(unittest.TestCase):
    def setUp(self):
        self.use = public_json(use.OUT)
        self.route = public_json(route.OUT)

    def test_repeat_verification_is_read_only(self):
        before = (digest(use.OUT), digest(route.OUT))
        for _ in range(2):
            self.assertEqual(verify_use(public_json(use.OUT)), self.use)
            self.assertEqual(verify_route(public_json(route.OUT)), self.route)
        self.assertEqual((digest(use.OUT), digest(route.OUT)), before)

    def test_498_rejects_extra_private_field_and_disguised_large_quantity(self):
        bad = deepcopy(self.use)
        bad["classifications"]["1"]["reported_use"]["extension_strict"]["bridge"]["raw_tonnes"] = 92345
        with self.assertRaisesRegex(ValueError, "Unregistered direction class"):
            verify_use(bad)
        bad = deepcopy(self.use)
        bad["classifications"]["1"]["reported_use"]["extension_strict"]["bridge"]["positive"] = 92345
        with self.assertRaisesRegex(ValueError, "Out-of-range public count"):
            verify_use(bad)

    def test_498_rejects_missing_cohort(self):
        self.use["classifications"]["4"]["reported_use"].pop("extension_date_uncertain")
        with self.assertRaisesRegex(ValueError, "Unregistered public fields"):
            verify_use(self.use)

    def test_499_rejects_injected_exact_price_and_daily_date(self):
        bad = deepcopy(self.route)
        bad["result"]["tiers"]["current"]["exact_price"] = 92345
        with self.assertRaisesRegex(ValueError, "Unregistered public fields"):
            verify_route(bad)
        self.route["result"]["target_output_with_prior"][0] += "-02"
        with self.assertRaisesRegex(ValueError, "submonthly date"):
            verify_route(self.route)

    def test_499_rejects_duplicate_scored_month_and_excess_pair_count(self):
        bad = deepcopy(self.route)
        scored = bad["result"]["tiers"]["current"]["scored"]
        scored[-1] = scored[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify_route(bad)
        self.route["result"]["dual_body_dates"]["current"] = self.route["result"]["dual_cost_dates"] + 1
        with self.assertRaisesRegex(ValueError, "Out-of-range public count"):
            verify_route(self.route)

    def test_json_rejects_an_overwritten_field_containing_a_private_value(self):
        with self.assertRaisesRegex(ValueError, "Duplicate public JSON key"):
            json.loads('{"scored": 87654.321, "scored": ["2026-11"]}', object_pairs_hook=unique_object)


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-public"]:
        verify_use(public_json(use.OUT))
        verify_route(public_json(route.OUT))
        print("Verified public disclosure schemas and source fingerprints for #498 and #499.")
    else:
        unittest.main()
