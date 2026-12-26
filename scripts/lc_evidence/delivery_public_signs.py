"""Build the disclosure-limited #510/#514 summary from independent private editions."""

import argparse
import json
import math
from pathlib import Path

from . import delivery_sequences as sequences, delivery_signs as signs
from .record import ROOT, require

MIN_SUPPORT = 6
COVARIANCE_EPS = 1.e-12
SIDES = ("down", "flat", "up")
MARKETS = ("primary", "steel")
COVARIANCE = ("total", "within", "between")
RULES = ("adjacent", "span")
CHANNELS = ("first", "last")
SHOCKS = ("demand", "materials")
DAYS = tuple(signs.market.WINDOWS["all"])
POLICIES = tuple(f"i{i}_{mode}" for i, mode in signs.r.keys())


def keys(value, expected):
    require(type(value) is dict and set(value) == set(expected), "Unexpected receipt coverage")


def count(value, maximum):
    require(type(value) is int and 0 <= value <= maximum, "Invalid aggregate count")
    return value


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), "Nonfinite diagnostic")
    return value


def direction(value, tolerance):
    value = number(value)
    return "up" if value > tolerance else "down" if value < -tolerance else "flat"


def covariance_sign(value):
    return {"up": "positive", "down": "negative", "flat": "neutral"}[
        direction(value, COVARIANCE_EPS)]


def covariance_entry(matrix):
    require(type(matrix) is list and len(matrix) == 4
            and all(type(row) is list and len(row) == 4 for row in matrix), "Invalid covariance shape")
    entry = number(matrix[0][1])
    require(abs(entry - number(matrix[1][0])) <= COVARIANCE_EPS, "Asymmetric covariance")
    return entry


def probabilities(values):
    require(type(values) is list and len(values) == 3, "Expected same, opposite and ties")
    for value in values:
        require(0 <= number(value) <= 1, "Invalid direction probability")
    require(abs(sum(values) - 1) <= 1.e-10, "Direction probabilities do not sum to one")
    return values


def frequency(values, n):
    scaled = [value * n for value in probabilities(values)]
    counts = [round(value) for value in scaled]
    require(sum(counts) == n and all(abs(a - b) <= 1.e-8 for a, b in zip(scaled, counts, strict=True)),
            "Direction frequency is not an integer month count")
    return dict(zip(("same", "opposite", "tie"), counts, strict=True))


def conditional_directions(series, aggregate, n):
    table = {f"price_{p}_output_{q}": 0 for p in SIDES for q in SIDES}
    same = opposite = tied = 0
    distributions = []
    for row in series.values():
        pair = [direction(row["mean"][k], signs.DEAD) for k in (0, 1)]
        p, q = pair
        table[f"price_{p}_output_{q}"] += 1
        same += p == q and p != "flat"
        opposite += p != q and "flat" not in pair
        tied += "flat" in pair
        distributions.append(probabilities(row["directions"]))
    require(frequency(aggregate["average_direction"], n) ==
            dict(same=same, opposite=opposite, tie=tied), "Conditional-mean directions differ")
    branch = probabilities(aggregate["branch_direction"])
    require(all(abs(value - sum(d[k] for d in distributions) / n) <= 1.e-10
                for k, value in enumerate(branch)), "Monthly branch distribution differs")
    return dict(cells=table, same=same, opposite=opposite, tie=tied,
                mean_branch_same_percent=math.floor(100 * branch[0] + 0.5))


def robustness(stability, available, reference):
    keys(stability, RULES)
    result = {}
    for rule in RULES:
        runs = stability[rule]
        keys(runs, available)
        evaluated = []
        for omitted, row in runs.items():
            included = row["included"]
            require(type(included) is list and len(set(included)) == len(included)
                    and set(included) < available and omitted not in included,
                    "Invalid linked-deletion support")
            if len(included) >= MIN_SUPPORT:
                evaluated.append({measure: covariance_sign(row[measure]) for measure in reference})
        result[rule] = dict(eligible_deletions=len(evaluated), all_deletions_supported=len(evaluated) == len(runs),
                            same_sign_as_full={
                                measure: (reference[measure] != "neutral"
                                          and all(row[measure] == reference[measure] for row in evaluated))
                                if evaluated and len(evaluated) == len(runs) else None
                                for measure in reference})
    return result


def summarize_signs(case, available):
    aggregate = case["windows"]["all"]
    n = count(aggregate["n"], len(DAYS))
    require(n == len(available), "All-window denominator differs from complete roots")
    result = dict(n=n, registered_months=len(DAYS), missing_months=len(DAYS) - n)
    if n < MIN_SUPPORT:
        return result
    model = aggregate["model"]
    terms = {key: covariance_entry(model[key]) for key in COVARIANCE}
    require(abs(terms["total"] - terms["within"] - terms["between"]) <= COVARIANCE_EPS,
            "Covariance channels do not reconcile")
    model_signs = {key: covariance_sign(value) for key, value in terms.items()}
    data = {}
    keys(aggregate["market"], MARKETS)
    for key in MARKETS:
        row = aggregate["market"][key]
        data[key] = dict(**frequency(row["direction"], n),
                         covariance=covariance_sign(covariance_entry(row["cov"])))
    result.update(model_covariance=model_signs, market=data,
                  model_direction=conditional_directions(case["series"], model, n),
                  single_innovation={
                      channel: {shock: covariance_sign(model["single"][channel][shock]) for shock in SHOCKS}
                      for channel in CHANNELS},
                  deletion_robustness=robustness(aggregate["stability"], available,
                                                 dict(model_signs, **{k: v["covariance"] for k, v in data.items()})))
    return result


def summarize_group(aggregate, paths, expected_reset, eligible, steps):
    n = len(paths)
    paired = len(expected_reset)
    require(count(aggregate["n"], eligible) == n and count(aggregate["paired"], n) == paired,
            "Sequence and reset denominators differ")
    support = dict(any_path=0, distinct_choices=0, lost_chaining=0, both=0, reset_only=0, full_only=0)
    for start, row in paths.items():
        full, marginal, reset = (row[k] for k in ("full", "marginal", "reset"))
        require(type(full) is bool and type(marginal) is bool and (not full or marginal)
                and (type(reset) is bool if start in expected_reset else reset is None),
                "Invalid path or reset support flag")
        require(steps != 1 or full == marginal == reset, "One-month reset must be identical")
        support["any_path"] += full
        support["distinct_choices"] += marginal
        support["lost_chaining"] += marginal and not full
        if reset is not None:
            support["both"] += reset and full
            support["reset_only"] += reset and not full
            support["full_only"] += not reset and full
    for field, value in support.items():
        require(count(aggregate[field], n) == value, "Sequence counts differ from signed windows")
    result = dict(n=n, eligible_windows=eligible, missing_windows=eligible - n,
                  reset={"paired_n": paired})
    # Each consecutive window has a distinct start month. Reset needs its own paired support.
    if n >= MIN_SUPPORT:
        result.update(path_feasible=support["any_path"], marginal_feasible=support["distinct_choices"],
                      lost_chaining=support["lost_chaining"])
    if paired >= MIN_SUPPORT:
        result["reset"].update(both=support["both"], reset_only=support["reset_only"],
                               full_only=support["full_only"],
                               neither=paired - support["both"] - support["reset_only"] - support["full_only"])
    return result


def summarize_sequences(case, available):
    cohorts = sequences.cohorts()
    keys(case["calendar"], {str(step) for step in cohorts})
    result = {}
    for steps, blocks in cohorts.items():
        row = case["calendar"][str(steps)]
        n = count(row["eligible"], len(DAYS))
        admitted = [block for block in blocks if block[0] in available]
        require(n == len(blocks) and row["missing"] == [block for block in blocks if block[0] not in available],
                "Sequence completeness differs from signed months")
        expected_reset = {block[0] for block in admitted if set(block) <= available}
        starts = {block[0] for block in admitted}
        result[str(steps)] = {}
        for market in MARKETS:
            comparison = row[market]
            keys(comparison["individual"], starts)
            keys(comparison["summary"], sequences.GROUPS)
            for entry in comparison["individual"].values():
                keys(entry, sequences.GROUPS)
            result[str(steps)][market] = {
                group: summarize_group(comparison["summary"][group],
                                       {start: item[group] for start, item in comparison["individual"].items()},
                                       expected_reset, n, steps)
                for group in sequences.GROUPS}
    return result


def disclose(sign_audit, sequence_audit, family):
    require(type(family) is int and family in (489, 495), "Unknown signed family")
    require(len(DAYS) == 22, "Unexpected target calendar")
    for audit, identifier in ((sign_audit, 510), (sequence_audit, 514)):
        require(type(audit["id"]) is int and audit["id"] == identifier
                and type(audit["family"]) is int and audit["family"] == family, "Different signed family")
        keys(audit["cases"], POLICIES)
    by_policy = {}
    for name in POLICIES:
        left, right = sign_audit["cases"][name], sequence_audit["cases"][name]
        available, missing = set(left["series"]), set(left["missing"])
        require(available.isdisjoint(missing) and available | missing == set(DAYS)
                and set(right["failed"]) == missing, "Signed month coverage differs across studies")
        by_policy[name] = {"510": summarize_signs(left, available),
                           "514": summarize_sequences(right, available)}
    return dict(schema_version=1, family=family, minimum_support=MIN_SUPPORT,
                policies=by_policy)


def private_pair(directory):
    directory = directory.absolute()
    require(directory.is_dir() and directory.resolve(strict=True) == directory
            and not directory.is_relative_to(ROOT.resolve()), "Expected canonical private edition directory")
    for p in (directory, *directory.parents):
        require(not (p / ".git").exists() and not (p / ".git").is_symlink(), "Private input is within Git")
    receipts = []
    for version in ("A", "B"):
        folder = directory / version
        file = folder / "audit.json"
        require(folder.is_dir() and folder.resolve(strict=True) == folder and file.is_file()
                and file.resolve(strict=True) == file
                and not (folder / ".git").exists() and not (folder / ".git").is_symlink(),
                "Private A/B receipts must be present and unredirected")
        receipts.append(file)
    require(not receipts[0].samefile(receipts[1]), "A/B receipts share one file")
    return directory


def review(sign_dir, sequence_dir, family):
    sign_dir = private_pair(sign_dir)
    sequence_dir = private_pair(sequence_dir)
    require(sign_dir != sequence_dir, "Use separate studies")
    require(type(family) is int and family in (489, 495), "Unknown signed family")
    summary = disclose(signs.validated(sign_dir, family), sequences.validate(sequence_dir, family), family)
    summary["checks"] = dict(independent_a_b=True, source_fingerprints=True, same_signed_month_coverage=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signs", required=True, type=Path)
    parser.add_argument("--sequences", required=True, type=Path)
    parser.add_argument("--family", required=True, type=int, choices=(489, 495))
    args = parser.parse_args()
    try:
        result = review(args.signs, args.sequences, args.family)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        parser.exit(2, f"Public signs review rejected the private inputs ({type(error).__name__}).\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
