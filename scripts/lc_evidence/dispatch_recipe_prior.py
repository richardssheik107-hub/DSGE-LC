"""#924. Pre-opening history of an unchanged LC pair, fixed forecast comparisons."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, pairwise
import json
from math import fsum, isclose, isfinite, log, sqrt
from pathlib import Path
from statistics import fmean

from . import dispatch_industry_strip as strip, emp216_clock as cw
from .record import ROOT, VERIFY, read, require, digest, rows, mapped, months, fingerprints, write_json

REG = ROOT / "references/lc_evidence_dispatch_recipe_prior_20261230.json"
PUBLIC = VERIFY / REG.name
C825 = VERIFY / strip.REG.name
C860 = VERIFY / "lc_evidence_dispatch_industry_curve_move_20261229.json"
CHAIN = ROOT / "data/derived/nbs_monthly_chain_2020-01_2026-11.csv"
FILES = [REG, Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_recipe_prior.py",
         ROOT / "docs/924_lc_dispatch_recipe_prior.md", C825, C860, CHAIN, *strip.FILES, *cw.FILES]
PLAN = read(REG)
MARKS = ("close", "settle")
TARGETS = ("common", "square", "shape", "spot")
SPLIT = {"calendar": 12, "matched": 8, "root": 8}
DATES = {key: [m for left, right in val["dates"] for m in months(left, right)]
         for key, val in PLAN["panels"].items()}
shift = strip.src.src.shift


def canonical(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def signature():
    digests = PLAN["archives"]
    require(digest(REG, True) == "29deaa96c674f99109945c191ee81da89f6e178a80d799519a38ce1300f3e37b"
            and read(C825)["private"] == digests["finance"] and read(C860)["private"] == digests["curve"]
            and digest(CHAIN, True) == digests["chain_lf"]
            and list(MARKS) == PLAN["marks"] and list(TARGETS) == PLAN["targets"]
            and SPLIT == {k: r["train"] for k, r in PLAN["panels"].items()},
            "Presigned evaluation and market sources")
    return canonical(fingerprints(FILES))


def signed(p, sha):
    require(digest(p) == sha, p.name)
    return read(p)


def price(v, mark):
    require(mark in MARKS and v["active"] and v["vol"] > 0 and v["interest"] > 0
            and not v["missing"] and v[mark] > 0, "Active original quote")
    return v[mark] if mark == "close" or v["in_range"] else None


def signal(records, mark, edition):
    """Only the nine pre-decision sessions may enter this function."""
    require(len(records) == 9 and edition in ("A", "B"), "Exactly nine pre-opening prices")
    days = [r["day"] for r in records]
    code = [strip.src.name(days[0][:7], j) for j in (2, 3)]
    require(days == sorted(set(days)) and all(d[:7] == days[0][:7] for d in days)
            and all([v["code"] for v in r["legs"][1:]] == code for r in records),
            "Unique dates and unchanged delivery codes")
    data = [[price(v, mark) for v in r["legs"][1:]] for r in records]
    bad = [[day, code[j]] for day, pair in zip(days, data, strict=True)
           for j, value in enumerate(pair) if value is None]
    if bad:
        return None, bad
    if edition == "A":
        moves = [(log(c/a)+log(d/b))/2 for (a, b), (c, d) in pairwise(data)]
    else:
        moves = [log((c*d)/(a*b))/2 for (a, b), (c, d) in pairwise(data)]
    return sqrt(fsum(v*v for v in moves)), []


def load(lab, ed):
    study = lab.parents[1]
    anchor = PLAN["archives"]
    levels, cover = strip.inputs(study, ed)
    prior = signed(lab / "行业检验_20261229" / f"finance{ed}.json", anchor["finance"])
    require(prior["levels"] == levels and cover == read(C825)["coverage"], "Exact #825 fields")
    old = signed(lab / "夜间_20261229" / "曲线共变" / f"私人{ed}.json", anchor["curve"])["markets"]
    folder = lab.parent / "联合窗口补采_20261228" / ("verified"+ed)
    keys = signed(folder / "hashes.json", anchor["joint"])
    orig = {r["month"]: r for r in rows(folder / "targets.csv", keys["targets.csv"]) if r["group"] == "frozen"}
    core = mapped(rows(folder / "core.csv", keys["core.csv"]), "month")
    require(list(orig) == DATES["matched"] == DATES["root"]
            and list(core) == months("2024-01", "2026-06"), "Target months and exclusions")
    daily = cw.benchmark(study.parents[1] / "IC-DSGE/data" / cw.lo.PLAN["spot"]["filename"])
    cpi = mapped(rows(CHAIN), "month")
    slots = {m: [levels[str(rank)][i] for rank in range(1, 11)]
             for i, m in enumerate(strip.MONTHS)}
    for m, dates in slots.items():
        require(all(q["month"] == m == q["day"][:7] for q in dates)
                and dates[8]["day"] < dates[9]["day"], "Original pre-opening clock")
        if m in core:
            r = core[m]
            require(r["day"] == dates[9]["day"] and r["source_p"] == "book"
                    and abs(daily[r["day"]]-float(r["spot"])) < 1.e-6
                    and abs(float(r["cpi"])-float(cpi[m]["cpi_chain_2020_01"])) < 1.e-10,
                    "Single spot workbook and CPI levels")
    traces = {}
    for cohort in SPLIT:
        for mark in MARKS:
            group = []
            for m in DATES[cohort]:
                prev = shift(m, -1)
                origin = orig[m]["root"] if cohort == "root" else prev
                require(origin == ("2026-01" if cohort == "root" and m == "2026-03" else prev),
                        "Only the March second layer shares an earlier opening")
                source = slots[origin]
                x, bad = signal(source[:9], mark, ed)
                opening, end = slots[prev][-1], slots[m][-1]
                codes = [v["code"] for v in opening["legs"][1:]]
                require(codes == [v["code"] for v in end["legs"][:2]]
                        and codes == [strip.src.name(m, j) for j in (1, 2)]
                        and source[8]["day"] < source[9]["day"] <= opening["day"] < end["day"],
                        "One-month repricing of the same contracts")
                r = [log(price(v, mark)/price(u, mark)) for u, v in
                     zip(opening["legs"][1:], end["legs"][:2], strict=True)]
                spot = available = None
                if m <= "2026-06":
                    inflation = log(float(cpi[m]["cpi_chain_2020_01"])/float(cpi[prev]["cpi_chain_2020_01"]))
                    spot = abs(log(daily[end["day"]]/daily[opening["day"]])-inflation)
                    available = core[m]["cpi_release"]
                    require(available > end["day"] and (not core[m]["dp"] or
                            abs(abs(float(core[m]["dp"]))-spot) < 1.e-10), "Real spot and release")
                if cohort != "calendar":
                    r = [u-inflation for u in r]
                    require(orig[m]["price_day"] == end["day"] and abs(abs(float(orig[m]["dp"]))-spot) < 1.e-10
                            and all(abs(u-v) < 1.e-10 for u, v in zip(r, old[mark][m]["real"], strict=True)),
                            "Retain #860 real legs and original real spot")
                mean = fmean(r)
                group.append(dict(month=m, decision=source[9]["day"], first=source[0]["day"],
                                  last=source[8]["day"], history=[v["code"] for v in source[0]["legs"][1:]],
                                  opening=opening["day"], end=end["day"], codes=codes, x=x, bad=bad,
                                  released=available, y=dict(common=abs(mean), square=mean**2,
                                                            shape=abs(r[1]-r[0]), spot=spot)))
            if cohort == "root":
                pair = [r for r in group if r["month"] in ("2026-02", "2026-03")]
                require(len(pair) == 2 and pair[0]["history"] == pair[1]["history"] == ["LC2603", "LC2604"]
                        and pair[0]["x"] == pair[1]["x"] and pair[0]["codes"] != pair[1]["codes"],
                        "Identical signal, unchanged distinct outcomes")
            traces[cohort+"/"+mark] = group
    return traces


def fit(train, ed):
    x, y = zip(*train, strict=True)
    avg, base = fmean(x), fmean(y)
    require(len(set(x)) > 1 and all(isfinite(v) and v >= 0 for v in (*x, *y)), "Nondegenerate fit")
    if ed == "A":
        slope = fsum((u-avg)*(v-base) for u, v in train)/fsum((u-avg)**2 for u in x)
    else:
        pairs = list(combinations(train, 2))
        slope = fsum((u-a)*(v-b) for (u, v), (a, b) in pairs)/fsum((u-a)**2 for (u, _), (a, _) in pairs)
    return base-slope*avg, slope, base


def losses(pred):
    require(len(pred) >= 1, "Test observations")
    def loss(power):
        a, b = [fmean(abs(row[k]-row["y"])**power for row in pred) for k in ("forecast", "base")]
        require(b > 0, "Nonzero historical loss")
        return dict(linear=a, constant=b, gain=1-a/b)
    return dict(mse=loss(2), mae=loss(1))


def score(group, split, target, ed):
    """The split is by date, before testing any source or mark for missing data."""
    train, test, skip = [], [], {}
    for i, row in enumerate(group):
        m = row["month"]
        if row["x"] is None:
            skip[m] = "mark"
        elif row["y"][target] is None:
            skip[m] = "no_spot"
        elif i < split:
            train.append(row)
        else:
            require(train and max(v["end"] for v in train) <= row["decision"], "No future label")
            if target == "spot" or row["real"]:
                if max(v["released"] for v in train) >= row["decision"]:
                    skip[m] = "cpi_late"
                    continue
            test.append(row)

    def forecast(sample):
        a, b, base = fit([(r["x"], r["y"][target]) for r in sample], ed)
        pred = [dict(month=r["month"], decision=r["decision"], forecast=a+b*r["x"],
                     base=base, y=r["y"][target]) for r in test]
        return pred, b

    pred, slope = forecast(train)
    choices = {}
    for how, sample in (("train", train), ("test", test)):
        gains = {}
        for r in sample:
            reduced = (forecast([v for v in train if v != r])[0] if how == "train" else
                       [v for v in pred if v["month"] != r["month"]])
            gains[r["month"]] = losses(reduced)["mse"]["gain"]
        choices[how] = gains
    impact = {name: dict(low=min(v.values()), high=max(v.values()), positive=sum(g > 0 for g in v.values()),
                         worst=min(v, key=v.get), best=max(v, key=v.get)) for name, v in choices.items()}
    repeated = {r["decision"] for r in pred if sum(z["decision"] == r["decision"] for z in pred) > 1}
    joint = losses([r for r in pred if r["decision"] not in repeated])["mse"]["gain"] if repeated else None
    result = dict(train=len(train), test=len(test), origins=len(test)-len(repeated), skip=skip,
                  slope=slope, negative=sum(v["forecast"] < 0 for v in pred), **losses(pred),
                  impact=impact, shared_drop=joint)
    return result, dict(train=[r["month"] for r in train], predictions=pred, omit=choices)


def evaluate(data, ed):
    report, private = {}, {}
    for panel, group in data.items():
        name = panel.split("/")[0]
        for row in group:
            row["real"] = PLAN["panels"][name]["real"]
        for target in TARGETS:
            key = panel+"/"+target
            report[key], private[key] = score(group, SPLIT[name], target, ed)
    return report, private


def decision(report):
    a = report[PLAN["primary"]]
    root = report["root/close/common"]
    return dict(positive_slope=a["slope"] > 0, nonnegative=not a["negative"], improves=a["mse"]["gain"] > 0,
                stable_training=a["impact"]["train"]["low"] > 0, stable_test=a["impact"]["test"]["low"] > 0,
                squared=report["calendar/close/square"]["mse"]["gain"] > 0,
                settlement=report["calendar/settle/common"]["mse"]["gain"] > 0,
                root=root["mse"]["gain"] > 0, shared_origin=root["shared_drop"] > 0)


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return isclose(a, b, rel_tol=1.e-10, abs_tol=1.e-12)
    return a == b


def build(lab, publish):
    require(lab.is_absolute() and not lab.is_relative_to(ROOT), "Private source location")
    code = signature()
    folder = lab / "结构续验_20261230" / "信息幅度" / "前视检验"
    require(digest(folder/"登记.json") == digest(REG, True), "Original private protocol")
    archive, receipts = {}, {}
    for ed in ("A", "B"):
        data = load(lab, ed)
        result, checks = evaluate(data, ed)
        archive[ed] = dict(records=data, audit=checks, results=result)
    require(same(archive["A"], archive["B"]), "Two arithmetic methods and editions agree")
    for ed, data in archive.items():
        path = folder / f"核对{ed}.json"
        if publish and not path.exists():
            write_json(path, data)
        require(same(data, read(path)), "Private dates, quotes and deletions unchanged")
        receipts[ed] = digest(path)
    result = archive["A"]["results"]
    gate = decision(result)
    return dict(id=924, code=code, private=receipts, results=result, rules=gate,
                passed=all(gate.values()), aggregate_sha256=canonical(result))


def verify(z):
    require(set(z) == {"id", "code", "private", "results", "rules", "passed", "aggregate_sha256"}
            and z["id"] == 924 and z["code"] == signature()
            and set(z["private"]) == {"A", "B"} and all(len(v) == 64 for v in z["private"].values()),
            "Signed source and dual archive")
    a = z["results"]
    require(set(a) == {f"{k}/{m}/{t}" for k in SPLIT for m in MARKS for t in TARGETS}
            and canonical(a) == z["aggregate_sha256"]
            == "ad8ddc1cfb6d0dbf4dce823bb61421e03f07ed38ff6bf0a402bdfdad938efdf9",
            "Complete aggregate")
    for key, row in a.items():
        k, mark, target = key.split("/")
        expected = {}
        if mark == "settle":
            expected["2025-09"] = "mark"
            if k == "calendar":
                expected["2024-01"] = "mark"
        if target == "spot" and k == "calendar":
            expected["2025-01"] = "cpi_late"
            expected.update({m: "no_spot" for m in months("2026-07", "2026-12")})
        train = [m for m in DATES[k][:SPLIT[k]] if m not in expected]
        test = [m for m in DATES[k][SPLIT[k]:] if m not in expected]
        require(row["skip"] == expected and row["train"] == len(train) and row["test"] == len(test)
                and row["origins"] == len(test)-(k == "root") and 0 <= row["negative"] <= len(test)
                and isfinite(row["slope"]) and (row["shared_drop"] is not None) == (k == "root"),
                "No replacement month or late release")
        for name, cohort in (("train", train), ("test", test)):
            x = row["impact"][name]
            require(x["worst"] in cohort and x["best"] in cohort and x["low"] <= x["high"]
                    and 0 <= x["positive"] <= len(cohort)
                    and (x["positive"] == len(cohort)) == (x["low"] > 0)
                    and (x["positive"] == 0) == (x["high"] <= 0), "Omit one date")
        for loss in ("mae", "mse"):
            y = row[loss]
            require(y["constant"] > 0 and y["linear"] >= 0 and
                    abs(1-y["linear"]/y["constant"]-y["gain"]) < 1.e-12, "Same loss denominator")
    gate = decision(a)
    p = a[PLAN["primary"]]
    require(z["rules"] == gate and z["passed"] is all(gate.values())
            and not z["passed"] and p["slope"] < 0 and p["mse"]["gain"] < 0 < p["mae"]["gain"]
            and a["root/close/common"]["impact"]["test"]["high"] < 0
            and a["root/close/common"]["shared_drop"] > 0, "Retain all failures and improvements")
    return dict(id=924, test=p["test"], mse_gain=p["mse"]["gain"], passed=z["passed"])


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(not args.publish or (args.lab and not PUBLIC.exists()), "Initial dual replay only")
    result = build(args.lab.resolve(), args.publish) if args.lab else read(PUBLIC)
    summary = verify(result)
    if args.publish:
        write_json(PUBLIC, result)
    require(read(PUBLIC) == result, "Private replay must agree with public report")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
