"""Verify isolated two-depth evidence and emit a disclosure-limited JSON object."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from . import delivery_two_depth as depth
from .record import ROOT, digest, require

bundle, market, flow, rep = depth.bundle, depth.market, depth.flow, depth.rep
MIN_MONTHS = 6
DIGEST = re.compile(r"[0-9a-f]{64}")
SIGNS = ("negative", "neutral", "positive", "unavailable")
BANDS = ("zero", "up_to_one_quarter", "one_quarter_to_half", "half_to_three_quarters",
         "above_three_quarters")
CORRELATIONS = ("price_output", "stock_output", "stock_plan", "stock_execution")
CHANGES = ("root_q_slope", "child_q_slope", "actual_change", "actual_numerator",
           "actual_denominator", "plan_change", "plan_numerator", "plan_denominator")
HORIZON = ("parent_q", "child_q", "parent_physical", "child_physical", "net_stock")
EXIT_TESTS = ("production", "inventory_change", "net_exit", "delivery", "joint")
GROUPS = len(list(rep.designs())) * len(market.b.P["offsets"])
# A horizon contrast matches both depths at the same timing, position rule and offset.
MATCHED = len({(ix, mode) for ix, mode, _ in rep.designs()}) * len(market.b.P["offsets"])
MAIN, TAIL = (len(market.WINDOWS[k]) for k in ("all", "extension"))
WINDOW_SOURCES = (market.b.OUT, market.e.OUT)
PRODUCERS = (bundle, market, flow, bundle.timing, bundle.covariance, bundle.parent,
             bundle.denominator, bundle.horizon)


def exact_keys(item, expected):
    require(type(item) is dict and set(item) == set(expected), "Unexpected receipt structure")


def exact(left, right):
    # Python equality alone accepts True and 1, or an integer and an equal float.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False)


def count(value, ceiling):
    require(type(value) is int and 0 <= value <= ceiling, "Invalid aggregate count")
    return value


def fingerprint(value):
    require(isinstance(value, str) and DIGEST.fullmatch(value), "Invalid receipt fingerprint")
    return value


def choice(value, allowed):
    require(type(value) is str and value in allowed, "Unexpected disclosure category")
    return allowed[allowed.index(value)]


def unique_object(items):
    record = dict(items)
    require(len(record) == len(items), "Duplicate JSON field")
    return record


def invalid_number(_):
    raise ValueError("Non-finite JSON number")


def finite_float(value):
    value = float(value)
    require(math.isfinite(value), "Non-finite JSON number")
    return value


def json_bytes(data):
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_number,
                      parse_float=finite_float)


def no_git(path):
    require(all(not (p / ".git").exists() and not (p / ".git").is_symlink()
                for p in (path, *path.parents)), "Private material must be outside Git")


def confined(path, parent, directory=False):
    path = path.absolute()
    require(path != parent and path.is_relative_to(parent) and path.resolve(strict=True) == path,
            "Private input must be a canonical path in the authorized study")
    require(path.is_dir() if directory else path.is_file(), "Required private input is missing")
    return path


def locations(base, copy, work, summary):
    require((ROOT / ".git").exists(), "Run the reviewer from its Git working tree")
    require(not any(p.exists() or p.is_symlink() for p in (market.OUT, flow.OUT)),
            "Precise market and flow certificates belong in the isolated copy")
    base = base.absolute()
    require(base.is_dir() and base.resolve(strict=True) == base, "Use a canonical private study")
    no_git(base)
    copy = confined(copy, base, directory=True)
    work = confined(work, base, directory=True)
    summary = confined(summary, base)
    for folder in (copy, work, summary.parent):
        no_git(folder)
    require(not work.is_relative_to(copy) and not copy.is_relative_to(work)
            and not summary.is_relative_to(copy) and summary.name == "summary.json",
            "Provide separate isolated code and private audit directories and the two-depth summary")
    return copy, work, summary


def source_contract():
    def path(module):
        return Path(module.__file__).resolve()

    combined = [*rep.FILES, *WINDOW_SOURCES, *(path(m) for m in PRODUCERS), path(depth)]
    by_study = {
        "market": (484, ("monthly.csv",), [*market.FILES, *WINDOW_SOURCES]),
        "flow": (486, ("balances.csv", "bounds.csv"), [*flow.FILES, *WINDOW_SOURCES, market.OUT]),
        "timing": (487, ("clocks.csv", "influence.csv"), [*bundle.timing.FILES, *WINDOW_SOURCES, market.OUT]),
        "covariance": (488, ("monthly.csv",), [*market.FILES, bundle.covariance.DOC, path(bundle.covariance)]),
        "parent": (490, ("bounds.csv", "means.csv"), [*bundle.parent.FILES, *WINDOW_SOURCES]),
        "denominator": (491, ("pairs.csv",), [*bundle.denominator.FILES, *WINDOW_SOURCES]),
        "horizon": (497, ("monthly.csv",), bundle.horizon.FILES),
    }
    return combined, by_study


def source_checker(copy):
    cache = {}
    private_pins = (*WINDOW_SOURCES, market.OUT, flow.OUT)
    common = ROOT / "scripts/lc_evidence/record.py"

    def checked(record, files):
        expected = {}
        for source in dict.fromkeys([common, *files]):
            relative = source.relative_to(ROOT)
            if relative not in cache:
                isolated = confined(copy / relative, copy)
                no_git(isolated.parent)
                cache[relative] = digest(isolated, lf=True)
                if source not in private_pins or (source in WINDOW_SOURCES and source.is_file()):
                    require(cache[relative] == digest(source, lf=True), "Isolated source differs from review code")
            expected[relative.as_posix()] = cache[relative]
        require(record["sha256_lf"] == expected, "Isolated source fingerprints differ from receipt")

    return checked


def read_pair(work, name, identifier, tables, signed):
    folders = [confined(work / (name + v), work, directory=True) for v in "AB"]
    for folder in folders:
        no_git(folder)
    filename_map = {key: [confined(p / key, p) for p in folders]
                    for key in ("audit.json", "replica.json", *tables)}
    require(all(not left.samefile(right) for left, right in filename_map.values()),
            "Private A/B files must be separate")
    copies = []
    for i, version in enumerate("AB"):
        raw = filename_map["audit.json"][i].read_bytes()
        audit_hash = hashlib.sha256(raw).hexdigest()
        stamp = json_bytes(filename_map["replica.json"][i].read_bytes())
        require(exact(stamp, {"version": version, "audit": audit_hash})
                and audit_hash == signed, "Private audit or version stamp differs")
        report = json_bytes(raw)
        require(type(report["id"]) is int and report["id"] == identifier, "Wrong study receipt")
        exact_keys(report["local_sha256"], tables)
        for table in tables:
            require(digest(filename_map[table][i]) == fingerprint(report["local_sha256"][table]),
                    "Private signed table differs")
        copies.append(raw)
    require(copies[0] == copies[1], "Private A/B audits differ")
    return report


def check_projection_support(reports):
    """Check the actual month denominators before rebuilding any directions."""
    main = reports["market"]["book"]
    require(exact(reports["market"]["passes"],
                  market.admissible(main, reports["market"]["tail"])), "Market pass rule differs")
    exact_keys(reports["timing"]["book"]["tests"], bundle.timing.CASES)
    for item in reports["timing"]["book"]["tests"].values():
        require(len(item["groups"]) == GROUPS, "Incomplete timing design")
        for windows in item["groups"].values():
            count(windows["steel_all"]["available"]["score"]["n"], MAIN)
    cov = reports["covariance"]
    require(type(cov["depth"]) is int and cov["depth"] == 4, "Wrong covariance depth")
    require(count(cov["book"]["truth"]["all"]["n"], MAIN) == MAIN, "Incomplete covariance coverage")
    for case in cov["book"]["cases"].values():
        count(case["all"]["available"]["n"], MAIN)
    parent = reports["parent"]
    require(exact(parent["depths"], [4, 5]) and parent["first_nonzero"] is None,
            "Expected fixed-parent support at both depths")
    denominator = reports["denominator"]
    require(exact(denominator["depths"], [4, 5]), "Expected paired denominator data at both depths")
    scopes = reports["horizon"]["scopes"]
    exact_keys(scopes, bundle.horizon.WINDOWS)
    labels = {f"i{ix}_{mode}_{offset}" for ix, mode, _ in rep.designs([4])
              for offset in market.b.P["offsets"]}
    for scope, windows in scopes.items():
        exact_keys(windows, labels)
        full = "all" if scope == "book" else "extension"
        for label, table in windows.items():
            exact_keys(table, bundle.horizon.WINDOWS[scope])
            rule, offset = label.rsplit("_", 1)
            for window, row in table.items():
                days = set(market.WINDOWS[window])
                n = len(days)
                left, right = (row["missing_d4"], row["missing_d5"])
                require(all(type(items) is list and len(items) == len(set(items)) and set(items) <= days
                            for items in (left, right)), "Invalid paired horizon index")
                require(count(row["expected"], n) == n
                        and count(row["paired"], n) == n - len(set(left) | set(right))
                        and row["full_window"] is (row["paired"] == n), "Inconsistent horizon coverage")
                if window == full:
                    roots = reports["market"][scope]["roots"]
                    require(all(count(roots[f"{rule}_d{d}_{offset}"]["n"], n) == n - len(missing)
                                for d, missing in ((4, left), (5, right))),
                            "Horizon root count differs from market receipt")


def rebuilt_studies(reports):
    check_projection_support(reports)
    return {
        "484": depth.endpoints(reports["market"]),
        "486": depth.exits(reports["flow"]),
        "487": bundle.summarize_timing(reports["timing"]),
        "488": bundle.summarize_covariance(reports["covariance"]),
        "490": bundle.summarize_parent(reports["parent"]),
        "491": bundle.summarize_denominator(reports["denominator"]),
        "497": bundle.summarize_horizon(reports["horizon"]),
    }


def signed_counts(row, number):
    exact_keys(row, SIGNS)
    result = {key: count(row[key], number) for key in SIGNS}
    require(sum(result.values()) == number, "Invalid direction totals")
    return result


def disclose_market(row):
    designs = count(row["designs"], GROUPS)
    require(designs == GROUPS, "Expected all two-depth designs")
    main, tail = count(row["main_common"], MAIN), count(row["late_common"], TAIL)
    passes = row["accepted"]
    exact_keys(passes, ("main", "tail", "both"))
    require(count(passes["both"], designs) <= min(count(passes["main"], designs),
                                                  count(passes["tail"], designs)),
            "Inconsistent cross-cohort coverage")
    output = dict(designs=designs, main_common_months=main, extension_common_months=tail)
    for key in ("primary", "steel"):
        stats = row[key]
        full = count(stats["full"], designs)
        published = dict(full_main_designs=full)
        if full:
            outcomes = stats["components_better"]
            require(type(outcomes) is list and len(outcomes) == 4, "Expected four components")
            published.update(scored_months=MAIN, joint_better=count(stats["joint_better"], full),
                             robust=count(stats["robust"], full),
                             components_better=[count(n, full) for n in outcomes])
        output[key] = published
    return output


def disclose_exit(row, main):
    n = count(row["dates"], MAIN)
    require(n == main, "Market and flow common month counts differ")
    output = dict(paired_months=n)
    if n >= MIN_MONTHS:
        outside = row["outside"]
        require(type(outside) is list and len(outside) == len(EXIT_TESTS), "Invalid joint support counts")
        counts = dict(zip(EXIT_TESTS, (count(x, n) for x in outside), strict=True))
        can_match = count(row["production_accepted"], n - counts["production"])
        output.update(outside=counts, production_accepted=can_match,
                      exit_after_q=count(row["exit_after_q"], can_match),
                      delivery_after_q=count(row["delivery_after_q"], can_match),
                      joint_only=count(row["joint_only"], counts["joint"]))
    return output


def disclose_timing(row):
    original = row["original"]
    n = count(original["designs_with_support"], GROUPS)
    result = dict(designs_with_support=n)
    if n:
        result["kernel_minus_direct_joint_loss"] = signed_counts(
            original["kernel_minus_direct_joint_loss"], n)
    return result


def disclose_covariance(row):
    depth_ = count(row["depth"], 4)
    require(depth_ == 4, "Covariance depth differs from registration")
    n = count(row["observed_months"], MAIN)
    result = dict(depth=depth_, observed_months=n)
    if n >= MIN_MONTHS:
        result["observed_correlation_signs"] = {
            field: choice(row["observed_correlation_signs"][field], SIGNS) for field in CORRELATIONS}
        supported = count(row["model_designs_with_support"], GROUPS // 2)
        result["model_designs_with_support"] = supported
        if supported:
            result["raw_mean_correlation_signs"] = {
                field: signed_counts(row["raw_mean_correlation_signs"][field], supported)
                for field in CORRELATIONS}
    return result


def disclose_parent(row):
    n = count(row["tested_months"], MAIN)
    complete = count(row["complete_months"], n)
    result = dict(tested_months=n, complete_months=complete)
    if complete >= MIN_MONTHS:
        result["complete_exclusion_share_bands"] = {
            kind: choice(row["complete_exclusion_share_bands"][kind], BANDS)
            for kind in ("parent_pair", "child_pair", "joint")}
    return result


def disclose_denominator(row):
    n = count(row["paired_months"], MAIN - 1)
    result = dict(paired_months=n)
    if n >= MIN_MONTHS:
        result["mean_change_direction"] = {
            field: choice(row["mean_change_direction"][field], SIGNS) for field in CHANGES}
    return result


def disclose_horizon(row):
    designs = count(row["registered_designs"], MATCHED)
    require(designs == MATCHED, "Expected all matched horizon designs")
    n = count(row["main_designs_with_support"], designs)
    result = dict(registered_designs=designs, main_designs_with_support=n,
                  full_main_designs=count(row["full_main_designs"], n),
                  full_extension_designs=count(row["full_extension_designs"], designs))
    if n:
        result["mean_change_directions"] = {
            field: signed_counts(row["mean_change_directions"][field], n) for field in HORIZON}
    return result


def disclose(studies):
    expected = {"484", "486", "487", "488", "490", "491", "497"}
    exact_keys(studies, expected)
    market_public = disclose_market(studies["484"])
    return dict(schema_version=1, scope="retrospective", minimum_direction_months=MIN_MONTHS,
                studies={"484": market_public,
                         "486": disclose_exit(studies["486"], market_public["main_common_months"]),
                         "487": disclose_timing(studies["487"]),
                         "488": disclose_covariance(studies["488"]),
                         "490": disclose_parent(studies["490"]),
                         "491": disclose_denominator(studies["491"]),
                         "497": disclose_horizon(studies["497"])})


def review(base, copy, work, summary):
    copy, work, summary = locations(base, copy, work, summary)
    record = json_bytes(summary.read_bytes())
    exact_keys(record, ("scope", "studies", "private_audits", "sha256_lf"))
    require(record["scope"] == "retrospective", "Unexpected release scope")
    sources, contract = source_contract()
    exact_keys(record["private_audits"], contract)
    checked = source_checker(copy)
    checked(record, sources)
    reports = {}
    for name, (identifier, tables, files) in contract.items():
        note = read_pair(work, name, identifier, tables, fingerprint(record["private_audits"][name]))
        checked(note, files)
        reports[name] = note
    for name, path in (("market", market.OUT), ("flow", flow.OUT)):
        receipt = confined(copy / path.relative_to(ROOT), copy)
        require(exact(json_bytes(receipt.read_bytes()), reports[name]),
                "Installed precise certificate differs from its A/B audits")
    expected = rebuilt_studies(reports)
    require(exact(record["studies"], expected), "The completed summary differs from the verified A/B audits")
    public = disclose(expected)
    public["checks"] = dict(source_fingerprints=True, independent_replica_receipts=True,
                            reconstructed_summary=True)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Authorized private study root")
    parser.add_argument("--isolated-root", required=True, type=Path, help="Non-Git code and certificate copy")
    parser.add_argument("--work", required=True, type=Path, help="Private A/B audit directories")
    parser.add_argument("--summary", required=True, type=Path, help="Completed private two-depth summary.json")
    args = parser.parse_args()
    try:
        result = review(args.base, args.isolated_root, args.work, args.summary)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        # Do not echo file paths, receipt fields, or supplier values on any failure.
        parser.exit(2, f"Public depth review rejected the private inputs ({type(error).__name__}).\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
