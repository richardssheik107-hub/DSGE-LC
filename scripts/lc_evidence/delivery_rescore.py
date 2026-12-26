"""Apply the #492 scoring protocol to paired, complete #489 and #495 roots."""

from math import isfinite
from pathlib import Path

from . import delivery_news_score as news, delivery_support as support
from .record import ROOT, check_hashes, digest, finish, fingerprints, private_directory, read, require, write_json


MARKET, ARRIVAL, REPORT = news.market, news.arrival, news.REPORT
CLOSURE = ROOT / "references/lc_evidence_delivery_closure_20261226.json"
FILES = list(dict.fromkeys([*support.FILES, ARRIVAL.a.OUT, CLOSURE, Path(__file__).resolve()]))
ARMS = {"fixed": 489, "news": 495}
MIN_PUBLIC_MONTHS = 6
METHODS = {"raw", "prior", "raw_prior", "kernel", "raw_kernel"}


def bound_files(inputs):
    paths = [(ROOT / item).resolve() for item in inputs]
    require(paths and all(path.is_relative_to(ROOT) and path.is_file() for path in paths),
            "Bind the verified #495 callback to repository evidence")
    require(len(set(paths)) == len(paths), "Distinct #495 evidence files")
    return paths


def study_scores(observed, policies):
    """Project each arm using only its own complete branch family and weights."""
    common_dates = set.intersection(*(set(a) & set(b) for a, b in policies.values()))
    result, ledger = {}, []
    for policy, (left, right) in policies.items():
        sections = {}
        for section, scopes in news.SCOPES.items():
            scores = {}
            dates = REPORT.SOURCES[section].DATES
            windows = [w for w in news.REFERENCE["windows"] if (w == "extension") == (section == "tail")]
            keys = MARKET.TARGETS if section == "book" else MARKET.TARGETS[1:3]
            for scope in scopes:
                projected = []
                for arm, family in zip(ARMS, (left, right), strict=True):
                    view = {}
                    for date in dates:
                        if date in family:
                            point = news.line(family[date], date, scope, observed[date], True)
                            view[date] = point
                            labels = dict(policy=policy, section=section, scope=scope, source=ARMS[arm])
                            ledger.extend(MARKET.details(labels, date, point))
                    projected.append(view)
                for window in windows:
                    expected = MARKET.WINDOWS[window]
                    paired = [d for d in expected if d in projected[0] and d in projected[1]]
                    common = [d for d in expected if d in common_dates]
                    scores[f"{scope}_{window}"] = dict(
                        available=news.compare(*projected, paired, len(expected), keys),
                        common=news.compare(*projected, common, len(expected), keys) if common != paired else None,
                    )
            sections[section] = scores
        result[policy] = sections
    return result, ledger


def run(study, base, version, dest, callback, inputs):
    """Rebuild one private replica. The #495 callback supplies independently verified receipts."""
    require(version in ("A", "B") and callable(callback), "Replica and verified #495 callback required")
    paths = bound_files(inputs)
    files = list(dict.fromkeys([*FILES, *paths]))
    stamp = fingerprints(files)
    contract = ARRIVAL.validate()
    MARKET.registration()
    require({name: len(months) for name, months in MARKET.WINDOWS.items()} == news.REFERENCE["windows"],
            "Registered #492 score windows")
    calendar = support.opening_calendar(study, version)
    observed = MARKET.panel(study, version)
    other = "B" if version == "A" else "A"
    require(observed == MARKET.panel(study, other) and observed.keys() == calendar.keys(),
            "Shared observations and registered opening calendar")

    policies, status = {}, []
    for ix, mode in ARRIVAL.keys():
        fixed, fixed_bad = ARRIVAL.observations(base, version, ix, mode, report=contract)
        corrected, corrected_bad = callback(ix, mode)
        support.scored_family(calendar, fixed, fixed_bad)
        support.scored_family(calendar, corrected, corrected_bad)
        require(corrected.keys() <= fixed.keys(), "Every #495 accepted date has a complete signed #489 parent")
        label = REPORT.tag(ix, mode, news.DEPTH)
        policies[label] = fixed, corrected
        for date, meta in calendar.items():
            branches = news.shape(date, True)[0] * 8
            factor = news.shape(date, True)[1]
            status.append(dict(
                policy=label, date=date, section=meta["section"], paired=date in fixed and date in corrected,
                expected_compressed=branches, expected_expanded=branches * factor,
                signed_missing=fixed_bad.get(date, 0), corrected_missing=corrected_bad.get(date, 0),
                signed_missing_expanded=fixed_bad.get(date, 0) * factor,
                corrected_missing_expanded=corrected_bad.get(date, 0) * factor,
            ))
    scores, ledger = study_scores(observed, policies)
    require(fingerprints(files) == stamp, "Source evidence changed while scoring")
    tables = {"status.csv": status}
    if ledger:
        tables["monthly.csv"] = ledger
    out = private_directory(Path(dest))
    result = finish(out, dict(
        id=495, scoring=492, depth=news.DEPTH, arms=ARMS, scores=scores,
        inputs=[path.relative_to(ROOT).as_posix() for path in paths], sha256_lf=stamp,
    ), tables)
    write_json(out / "replica.json", dict(version=version, audit=digest(out / "audit.json")))
    return result


def aggregate_window(window, expected):
    n = window["n"]
    require(type(n) is int and 0 <= n <= expected == window["expected"]
            and window["complete"] == (n == expected), "Consistent paired window coverage")
    result = dict(expected=expected, paired=n, complete=window["complete"], score_disclosed=False)
    if n < MIN_PUBLIC_MONTHS:
        return result
    gains = {}
    for method, comparisons in window.get("comparisons", {}).items():
        contrast = comparisons["news_vs_fixed"]
        require(method in METHODS and contrast["n"] == n, "Registered method and paired denominator")
        if "joint_gain" in contrast:
            require(isfinite(contrast["joint_gain"]) and type(contrast["robust"]) is bool,
                    "Finite aggregate gain and robustness flag")
            gains[method] = dict(joint_gain=round(contrast["joint_gain"], 3),
                                 robust_on_paired_sample=contrast["robust"])
    if gains:
        result["score_disclosed"] = True
        result["joint_gain_by_method"] = gains
    return result


def aggregate(report):
    """Keep paired coverage and coarse joint gains. Licensed values and paths stay private."""
    closure_score = report["id"] == 495 and report.get("scoring") == 492 and report["arms"] == ARMS
    require(report["depth"] == news.DEPTH and (report["id"] == 492 or closure_score),
            "Registered scoring depth and comparison")
    arms = ARMS if report["id"] == 495 else {"fixed": "four_step_neutral", "news": 489}
    groups = {}
    settings = [REPORT.tag(*policy, news.DEPTH) for policy in ARRIVAL.keys()]
    require(list(report["scores"]) == settings, "All four registered policy designs")
    for policy, sections in report["scores"].items():
        require(set(sections) == set(news.SCOPES), "Registered scoring sections")
        groups[policy] = {}
        for section, scopes in news.SCOPES.items():
            windows = {f"{scope}_{w}": n for scope in scopes for w, n in news.REFERENCE["windows"].items()
                       if (w == "extension") == (section == "tail")}
            table = sections[section]
            require(table.keys() == windows.keys(), "Registered windows for each quantity definition")
            groups[policy][section] = {}
            for label, entry in table.items():
                available = aggregate_window(entry["available"], windows[label])
                common = entry["common"]
                if common is not None:
                    common = aggregate_window(common, windows[label])
                    require(common["paired"] < available["paired"], "Strict common-date subset")
                groups[policy][section][label] = dict(available=available, common=common)
    return dict(id=report["id"], arms=arms, minimum_score_months=MIN_PUBLIC_MONTHS, scores=groups)


def compare(dirA, dirB):
    """Read the two matching signed replicas, returning only disclosure-screened aggregates."""
    directories = [Path(path).resolve() for path in (dirA, dirB)]
    require(directories[0] != directories[1], "Distinct private replica directories")
    reports = []
    for version, folder in zip(("A", "B"), directories, strict=True):
        path = folder / "audit.json"
        receipt = read(path)
        if receipt["id"] == 495:
            files = list(dict.fromkeys([*FILES, *bound_files(receipt["inputs"])]))
            require(read(folder / "replica.json") == dict(version=version, audit=digest(path)),
                    "Match the declared #495 replica to its audit")
        else:
            require(receipt["id"] == 492, "Registered #492 or #495 scores")
            files = news.FILES
        check_hashes(receipt, files)
        tables = receipt["local_sha256"]
        require("status.csv" in tables and set(tables) <= {"status.csv", "monthly.csv"},
                "Recognized private scoring tables")
        for filename, expected in tables.items():
            require(digest(folder / filename) == expected, "Unchanged private scoring table")
        reports.append(receipt)
    require(reports[0] == reports[1], "Independent replicas must agree")
    return aggregate(reports[0])
