"""Build a disclosure-limited review summary from verified private delivery replicas."""

import argparse
from collections import Counter
import math
from pathlib import Path

from . import delivery_clock_shift as timing
from . import delivery_covariance as covariance
from . import delivery_denominator as denominator
from . import delivery_flow as flow
from . import delivery_horizon as horizon
from . import delivery_market as market
from . import delivery_parent as parent
from .record import ROOT, check_hashes, digest, mapped, private_directory, read, require, write_json

rep, book, tail = market.rep, market.b, market.e
DEPTHS = (4, 5)
MIN_MONTHS = 6
INPUTS = {
    "timing": (487, timing.DOC, ("clocks.csv", "influence.csv")),
    "covariance": (488, covariance.DOC, ("monthly.csv",)),
    "parent": (490, parent.DOC, ("bounds.csv", "means.csv")),
    "denominator": (491, denominator.DOC, ("pairs.csv",)),
    "horizon": (497, horizon.DOC, ("monthly.csv",)),
}


def replica_pair(paths, specification):
    identifier, registration, tables = specification
    require(read(registration)["id"] == identifier, "Registered study identifier")
    a, b = (p.resolve() for p in paths)
    require(a != b and all(not p.is_relative_to(ROOT) for p in (a, b)),
            "Separate private replica directories required")
    names = ("audit.json", "replica.json", *tables)
    require(all((p / name).is_file() and (p / name).resolve().parent == p
                for p in (a, b) for name in names),
            f"Study {identifier}: missing private audit, replica, or table")
    require(all(not (a / name).samefile(b / name) for name in names),
            f"Study {identifier}: A/B inputs share a file")
    audits = []
    for version, directory in zip("AB", (a, b), strict=True):
        stamp = read(directory / "replica.json")
        receipt = digest(directory / "audit.json")
        require(stamp == {"version": version, "audit": receipt},
                f"Study {identifier}: wrong replica version or audit fingerprint")
        report = read(directory / "audit.json")
        require(report["id"] == identifier and set(report["local_sha256"]) == set(tables)
                and all(report["local_sha256"][name] == digest(directory / name) for name in tables),
                f"Study {identifier}: private table fingerprint mismatch")
        audits.append((receipt, report))
    require(audits[0] == audits[1], f"Study {identifier}: independent reports differ")
    return audits[0][1]


def tree_sources(base, certificates):
    stamps, calendars, roots = {}, {}, {}
    for scope, certificate in certificates.items():
        suffix = "" if scope == "book" else "后段"
        archive = base / ("交付树" + suffix + "A")
        versions = [base / ("交付复核" + suffix + v) for v in "AB"]
        certified = mapped(certificate["cases"], "name")
        stamps[scope], calendars[scope], roots[scope] = {}, {}, {}
        for key in rep.designs():
            tag = rep.tag(*key)
            left, (_, grid, _) = rep.record(versions[0], archive, *key)
            right, _ = rep.record(versions[1], archive, *key)
            rules = rep.replicas(*versions, key)
            require(left == right and left["scope"] == scope
                    and certified[tag] == {k: v for k, v in left.items() if k != "sha256_lf"}
                    and certificate["rules"][tag] == rules,
                    "Private root ledgers must match both certified replicas")
            stamps[scope][tag] = dict(index=left["index"], files=left["local_sha256"], **rules)
            for shift in book.P["offsets"]:
                name = f"{tag}_{shift}"
                status = mapped([row for row in grid if int(row["shift"]) == shift], "date")
                require(set(status) == set(rep.SOURCES[scope].DATES) and
                        all(r["status"] in ("accepted", "failed", "blocked") for r in status.values()),
                        "Complete dated status grid")
                calendars[scope][name] = {date: row["status"] for date, row in status.items()}
                accepted = [row for row in status.values() if row["status"] == "accepted"]
                roots[scope][name] = dict(index=left["index"], n=len(accepted),
                    release=sum(float(r["root_total"]) < float(r["opening"]) - market.EPS
                                for r in accepted),
                    zero=sum(float(r["root_free"]) <= book.K["raw"] for r in accepted),
                    branches=left["local_sha256"]["branches.csv"])
    return stamps, calendars, roots


def verify_timing(report, stamps, market_report):
    check_hashes(report, [*timing.FILES, book.OUT, tail.OUT, market.OUT])
    require(report["depths"] == list(DEPTHS) and report["tree_certificates"] is True
            and report["market_certificate"] is True, "Study 487 requires both depths and certificates")
    for scope in rep.SOURCES:
        block = report[scope]
        require(block["sources"] == stamps[scope]
                and set(block["tests"]) == set(timing.CASES)
                and block["accepted_witnesses"] ==
                {key: root["n"] for key, root in market_report[scope]["roots"].items()},
                "Study 487 source or sensitivity coverage mismatch")
        timing.check_baseline(block["tests"], market_report[scope])
        for item in block["tests"].values():
            require(item["groups"].keys() == market_report[scope]["tests"].keys()
                    and all(windows.keys() == market_report[scope]["tests"][group].keys()
                            for group, windows in item["groups"].items()),
                    "Study 487 incomplete comparison grid")
            for windows in item["groups"].values():
                for label, comparison in windows.items():
                    window = label.split("_", 1)[1]
                    requested = comparison["requested"]
                    n = comparison["available"]["score"]["n"]
                    common = comparison["intersection"]
                    require(0 <= n <= requested <= len(market.WINDOWS[window])
                            and (common is None or 0 <= common["score"]["n"] <= min(n, item["common"])),
                            "Study 487 support counts")


def verify_covariance(report, stamps, calendars):
    check_hashes(report, [*market.FILES, covariance.DOC, Path(covariance.__file__).resolve()])
    require(report["depth"] == 4 and report["minimum_months"] == 5,
            "Study 488 is registered at depth four")
    for scope in rep.SOURCES:
        block = report[scope]
        groups = [rep.tag(*key) for key in rep.designs([4])]
        codes = {f"{tag}_{shift}" for tag in groups for shift in book.P["offsets"]}
        expected = {tag: stamps[scope][tag]["receipts"] for tag in groups}
        expected.update({key: calendars[scope][key] for key in codes})
        windows = {"extension"} if scope == "tail" else set(covariance.SPEC["windows"][:-1])
        require(block["receipts"] == expected and set(block["cases"]) == codes
                and set(block["truth"]) == windows,
                "Study 488 source or registered windows mismatch")
        require(all(block["truth"][name]["n"] == len(market.WINDOWS[name]) for name in windows),
                "Study 488 incomplete observed windows")
        accepted = {key: {d for d, state in expected[key].items() if state == "accepted"} for key in codes}
        common = set.intersection(*accepted.values())
        require(block["common"] == len(common), "Study 488 common coverage")
        for key, table in block["cases"].items():
            require(set(table) == windows, "Study 488 incomplete design windows")
            for name, pair in table.items():
                dates = set(market.WINDOWS[name])
                n = len(dates & accepted[key])
                pooled = len(dates & common)
                require(pair["available"]["n"] == n and
                        ((pair["common"] is None) if pooled == n else pair["common"]["n"] == pooled),
                        "Study 488 accepted and common month counts")


def verify_parent(report, roots, calendars):
    check_hashes(report, [*parent.FILES, book.OUT, tail.OUT])
    require(report["depths"] == list(DEPTHS) and report["first_nonzero"] is None,
            "Study 490 must be the fixed-parent comparison at both depths")
    for scope in rep.SOURCES:
        block = report[scope]
        require(set(block) == {"4", "5", "both", "roots"} and block["roots"] == roots[scope],
                "Study 490 fixed-parent sources")
        for depth in ("4", "5", "both"):
            require(set(block[depth]) == {"neutral", "all_orders"}, "Study 490 registered pools")
            for name, pool in block[depth].items():
                require(set(pool) == set(parent.VARIANTS), "Study 490 registered stock envelopes")
                selected = [v for k, v in calendars[scope].items()
                            if (depth == "both" or k.rsplit("_", 2)[1] == f"d{depth}")
                            and (name == "all_orders" or k.endswith("_0"))]
                supports = [sum(g[d] == "accepted" for g in selected) for d in rep.SOURCES[scope].DATES]
                counts = Counter(str(n) for n in supports if n)
                tested, complete = sum(counts.values()), counts[str(len(selected))]
                for row in pool.values():
                    require((row["tested"], row["complete"], row["support"]) == (tested, complete, counts)
                            and set(row["outside"]) == set(row["complete_outside"]) == set(parent.TESTS)
                            and all(0 <= row["complete_outside"][k] <= min(complete, row["outside"][k])
                                    and row["outside"][k] <= tested for k in parent.TESTS),
                            "Study 490 differs from certified support counts")


def verify_denominator(report, stamps, calendars):
    denominator.validate(report)
    require(report["depths"] == list(DEPTHS), "Study 491 requires both depths")
    expected = {f"{scope}_{tag}": dict(index=rule["index"], **rule["files"])
                for scope, rules in stamps.items() for tag, rule in rules.items()}
    require(report["source"] == expected, "Study 491 source receipts differ from certified roots")
    seen = {d: {w: set() for w in denominator.WINDOWS} for d in DEPTHS}
    for scope, source in rep.SOURCES.items():
        for ix, mode, depth in rep.designs():
            tag = rep.tag(ix, mode, depth)
            grid = {str(s): calendars[scope][f"{tag}_{s}"] for s in book.P["offsets"]}
            for window, dates in denominator.WINDOWS.items():
                applicable = [d for d in dates if d in source.DATES]
                if not applicable:
                    continue
                row = report["coverage"][f"{tag}_{window}"]
                paired = {d for d in applicable if grid["-1"][d] == grid["1"][d] == "accepted"}
                statuses = {shift: {v: sum(g[d] == v for d in applicable)
                                    for v in ("accepted", "failed", "blocked")}
                            for shift, g in grid.items()}
                require(row["status"] == statuses and row["paired"] == len(paired),
                        "Study 491 paired coverage differs from certified status grid")
                seen[depth][window].update(paired)
    both = {w: set.union(*(seen[d][w] for d in DEPTHS)) for w in denominator.WINDOWS}
    for depth, windows in [(f"d{d}", seen[d]) for d in DEPTHS] + [("both", both)]:
        require(all(report["summary"][depth][w].get("months", 0) == len(dates)
                    for w, dates in windows.items()), "Study 491 distinct paired month counts")


def verify_horizon(report, calendars):
    check_hashes(report, horizon.FILES)
    require(report["comparison"] == "finite_horizon_terminal_sensitivity"
            and set(report["scopes"]) == set(horizon.WINDOWS), "Study 497 registered comparison")
    for scope, windows in horizon.WINDOWS.items():
        groups = report["scopes"][scope]
        names = {f"i{ix}_{mode}_{shift}" for ix, mode, _ in rep.designs([4])
                 for shift in book.P["offsets"]}
        require(set(groups) == names, "Study 497 complete registered designs")
        for name, table in groups.items():
            design, shift = name.rsplit("_", 1)
            grids = [calendars[scope][f"{design}_d{d}_{shift}"] for d in DEPTHS]
            require(set(table) == set(windows), "Study 497 complete registered windows")
            for label, window in table.items():
                dates = market.WINDOWS[label]
                left, right = ([date for date in dates if grid[date] != "accepted"] for grid in grids)
                n = len(dates) - len(set(left) | set(right))
                require(window["expected"] == len(dates) and window["paired"] == n and
                        window["full_window"] is (n == len(dates)) and
                        window["missing_d4"] == left and window["missing_d5"] == right and
                        bool(window["metrics"]) == bool(n),
                        "Study 497 paired dates differ from certified trees")


def sign(value):
    if value is None:
        return "unavailable"
    require(math.isfinite(value), "Finite summary statistic")
    return "positive" if value > 1e-8 else "negative" if value < -1e-8 else "neutral"


def share_band(share):
    require(math.isfinite(share) and 0 <= share <= 1, "Valid aggregate share")
    if share == 0:
        return "zero"
    if share <= 0.25:
        return "up_to_one_quarter"
    if share <= 0.5:
        return "one_quarter_to_half"
    if share <= 0.75:
        return "half_to_three_quarters"
    return "above_three_quarters"


def sign_counts(values):
    counts = dict(negative=0, neutral=0, positive=0, unavailable=0)
    for value in values:
        counts[sign(value)] += 1
    return counts


def summarize_timing(report):
    result = {}
    for case, item in report["book"]["tests"].items():
        scorecards = [windows["steel_all"]["available"] for windows in item["groups"].values()]
        eligible = [row["score"]["fits"] for row in scorecards if row["score"]["n"] >= MIN_MONTHS
                    and {"direct", "kernel"} <= row["score"].get("fits", {}).keys()]
        result[case] = {"designs_with_support": len(eligible)}
        if eligible:
            result[case]["kernel_minus_direct_joint_loss"] = sign_counts(
                r["kernel"]["joint"] - r["direct"]["joint"] for r in eligible)
    return result


def summarize_covariance(report):
    block = report["book"]
    truth = block["truth"]["all"]
    result = dict(depth=4, observed_months=truth["n"])
    if truth["n"] >= MIN_MONTHS:
        pairs = ("price_output", "stock_output", "stock_plan", "stock_execution")
        result["observed_correlation_signs"] = {key: sign(truth["observed"][key]["corr"]) for key in pairs}
        models = [case["all"]["available"] for case in block["cases"].values()]
        eligible = [row["model"]["raw"]["means"] for row in models if row["n"] >= MIN_MONTHS]
        result["model_designs_with_support"] = len(eligible)
        if eligible:
            result["raw_mean_correlation_signs"] = {
                key: sign_counts(row[key]["corr"] for row in eligible) for key in pairs}
    return result


def summarize_parent(report, depth="both"):
    row = report["book"][depth]["all_orders"]["plus_stock_display_tolerance"]
    result = dict(tested_months=row["tested"], complete_months=row["complete"],
                  support="fixed_parent_widest_observation_envelope")
    if row["complete"] >= MIN_MONTHS:
        result["complete_exclusion_share_bands"] = {
            k: share_band(row["complete_outside"][k] / row["complete"])
            for k in ("parent_pair", "child_pair", "joint")}
    return result


def summarize_denominator(report, depth="both"):
    row = report["summary"][depth]["ordinary"]
    months = row.get("months", 0)
    result = dict(paired_months=months, support="ordinary_months")
    if months >= MIN_MONTHS:
        means = row["date_design_mean"]
        result["mean_change_direction"] = {
            k: sign(means[k]) for k in ("root_q_slope", "child_q_slope", "actual_change",
                                      "actual_numerator", "actual_denominator", "plan_change",
                                      "plan_numerator", "plan_denominator")}
    return result


def summarize_horizon(report):
    main = [windows["all"] for windows in report["scopes"]["book"].values()]
    tail_windows = [windows["extension"] for windows in report["scopes"]["tail"].values()]
    eligible = [row["metrics"] for row in main if row["paired"] >= MIN_MONTHS]
    result = dict(support="paired_accepted_main_months", registered_designs=len(main),
                  full_main_designs=sum(w["full_window"] for w in main),
                  full_extension_designs=sum(w["full_window"] for w in tail_windows),
                  main_designs_with_support=len(eligible))
    if eligible:
        result["mean_change_directions"] = {
            key: sign_counts(row["delta"][key]["mean"] for row in eligible)
            for key in ("parent_q", "child_q", "parent_physical", "child_physical", "net_stock")}
    return result


def build(base, paths):
    require(not base.resolve().is_relative_to(ROOT), "Use private root ledgers outside the repository")
    require(set(paths) == set(INPUTS), "All five study pairs are required")
    reports = {name: replica_pair(paths[name], spec) for name, spec in INPUTS.items()}
    certificates = {scope: rep.validate(scope) for scope in rep.SOURCES}
    market_report = market.validate()
    flow.validate()
    stamps, calendars, roots = tree_sources(base, certificates)
    require(all(roots[scope] == market_report[scope]["roots"] for scope in rep.SOURCES),
            "Market certificate must match the private A/B root ledgers")
    verify_timing(reports["timing"], stamps, market_report)
    verify_covariance(reports["covariance"], stamps, calendars)
    verify_parent(reports["parent"], roots, calendars)
    verify_denominator(reports["denominator"], stamps, calendars)
    verify_horizon(reports["horizon"], calendars)
    return dict(schema_version=1, minimum_months=MIN_MONTHS, studies={
        "487": summarize_timing(reports["timing"]),
        "488": summarize_covariance(reports["covariance"]),
        "490": summarize_parent(reports["parent"]),
        "491": summarize_denominator(reports["denominator"]),
        "497": summarize_horizon(reports["horizon"]),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Private root ledger directory")
    for name in INPUTS:
        parser.add_argument(f"--{name}", type=Path, nargs=2, metavar=("A", "B"), required=True)
    parser.add_argument("--dest", type=Path, required=True, help="Fresh private output directory")
    args = parser.parse_args()
    try:
        require(not args.dest.resolve().is_relative_to(ROOT), "Use output outside the repository")
        summary = build(args.base, {name: getattr(args, name) for name in INPUTS})
        write_json(private_directory(args.dest) / "summary.json", summary)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Private summary validation failed ({type(error).__name__}). Inspect inputs locally.\n")
    print("Verified five paired studies and wrote the disclosure-limited private summary.")


if __name__ == "__main__":
    main()
