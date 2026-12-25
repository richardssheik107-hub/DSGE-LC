"""Public counterexamples and an independent replay from 36 archived contracts."""

import argparse
import json
import math
import unittest
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction as F
from pathlib import Path

from scripts.lc_evidence import emp_steel_timing as study
from scripts.lc_evidence.record import check_hashes, close, digest, mapped, months, read, require, rows


class TestTiming(unittest.TestCase):
    def test_certificate(self):
        v = read(study.OUT)
        check_hashes(v, study.FILES)
        self.assertEqual(digest(study.src.REG, True), read(study.ADD)["original_lf"])
        self.assertEqual((v["roles"], v["moves"], v["union"], v["issues"]), (46, 184, 824, 28))
        self.assertEqual(v["target_contracts"], 16)
        for k in ("LC", "LFP"):
            x = v["visibility"][k]
            self.assertEqual(x["actual_before"], 0)
            self.assertEqual(x["before_tenth"], x["pairs"])
            self.assertEqual(x["unique_issues"]+x["reused"], 2*x["pairs"])
            self.assertEqual(sum(x["interval_histogram"].values()), x["pairs"])
        u = v["additional"]
        self.assertEqual(u["eligible_lc"]+u["eligible_lfp"]-u["duplicate_steps"], u["unique_steps"])
        self.assertEqual(sum(u["distinct_classes"].values()), u["unique_steps"])
        self.assertEqual(u["distinct_classes"]["before_other"], 5)
        self.assertEqual(v["paired"]["forecast"]["intervening"], [2, 3])
        for z in v["comparisons"]:
            self.assertEqual(z["n"], sum(z[k] for k in ("like", "opposite", "unchanged", "ambiguous", "missing")))
            self.assertLessEqual(max(z["price_up"], z["signal_up"]), z["like"]+z["opposite"])

    def test_non_session(self):
        dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"]
        def row(day, hour="16:00"):
            return dict(product="LFP", **study.bracket(dates, "2025-01-0"+str(day)+" "+hour))
        self.assertEqual(row(3)["pre"], dates[0])
        self.assertEqual(row(3, "08:00")["post"], dates[2])
        self.assertEqual(row(4)["post"], dates[2])
        self.assertEqual(study.classify(dates, row(3), row(3, "10:10"))["relation"], "same_date")
        self.assertEqual(study.classify(dates, row(4), row(5))["relation"], "same_interval")
        self.assertEqual(study.classify(dates, row(4), row(6))["relation"], "overlap")
        self.assertEqual(study.classify(dates, row(5), row(7))["relation"], "touch")
        self.assertEqual(study.classify(dates, row(5), row(8))["full_intervals"], 1)
        self.assertEqual(study.classify(dates, row(2), row(7))["relation"], "missing")

    def test_contract_gap(self):
        missing = study.quotes({"LC": {}, "Other": {"2026-09-08": {}}}, "LC", {"post": "2026-09-08"})
        self.assertIsNone(missing["post_settle"])
        self.assertIsNone(study.returns(None, 22)["direction"])
        self.assertEqual(study.returns(22, 22)["direction"], 0)
        self.assertEqual(study.src.shift("2025-12", 1), "2026-01")

    def test_rounding_and_sign(self):
        self.assertEqual(study.src.signed(1, 1), 0)
        self.assertEqual(study.src.signed(-2, 1), -1)
        self.assertGreater(102-100, 0)
        self.assertLess(102/31 - 100/28, 0)
        data = [dict(x=a, direction=b) for a, b in [(1, 1), (0, -1), (-1, 0), (-1, 1), (1, None)]]
        z = study.concordance(data, "x")
        self.assertEqual([z[k] for k in ("like", "ambiguous", "unchanged", "opposite", "missing")], [1]*5)


def reconstruct(root):
    origin = root.parent / "第一阶段_产业依据与方程检验/研究复核/补采_期货"
    prior = mapped(read(study.src.ev.lo.FUTURES)["files"], "name")
    extra = read(study.src.ev.REG)["sources"]
    contracts = {}
    for t in months("2024-01", "2026-12"):
        code = "LC"+t.replace("-", "")[2:]
        if t <= "2026-09":
            f = origin / ("sina_"+code.lower()+".txt")
            h = prior[f.name]["sha256"]
        else:
            k = "sina"+code[-4:]
            f = root / "后段核对来源A" / (k+".txt")
            h = extra[k]["sha256"]
        require(digest(f) == h, "Archived quote source")
        # Parse only the JSON array. No archived web code is executed.
        content = f.read_text(encoding="utf8")
        batch = json.JSONDecoder().raw_decode(content[content.index("[{"):])[0]
        contracts[code] = mapped(batch, "d")
    return contracts, sorted({t for item in contracts.values() for t in item})


def check_measurements(root, samples):
    lc = mapped(rows(root / "钢联交叉B/survey.csv"), "month")
    early = mapped(rows(root.parent / "改期与市场_20261225/排产延续A/核验/monthly.csv"), "month")
    lfp = mapped(rows(root / "钢联需求B/lfp.csv"), "period")
    for (k, t), s in samples.items():
        first = date.fromisoformat(t+"-01")
        prev, nxt = first-timedelta(days=1), (first+timedelta(days=32)).replace(day=1)
        m, n = prev.isoformat()[:7], nxt.isoformat()[:7]
        require([s["co_released_month"], s["bundled_next_target"]] == [m, n], "Issue pairing")
        if k == "LC":
            z = lc[t]
            a, b = z["plan_time"], z["actual_time"]
            prior = early[t]["prior_t"] if t in early else lc[m]["q_t"]
            values = [prior, z["plan_t"], z["q_t"]]
        else:
            a, b = lfp[m]["posted"], lfp[t]["posted"]
            values = [lfp[m]["reported_t"], lfp[m]["planned_t"], lfp[t]["reported_t"]]
            require(lfp[m]["grade"] == lfp[t]["grade"] == "body", "LFP body")
        require([s["forecast"], s["release"]] == [a, b], "Reported clock")
        require(list(map(F, values)) == [F(s[field]) for field in ("prior", "planned", "reported")], "Amounts")
        if (k, m) in samples:
            pre = samples[k, m]
            require(pre["release"] == s["forecast"] and pre["actual_source"] == s["forecast_source"]
                    and F(pre["gap"]) == F(s["previous_gap"]), "Previous release")
        else:
            require(not s["previous_gap"], "Left boundary")
        def compare(i, j, li=1, lj=1):
            vi, vj = F(values[i])/li, F(values[j])/lj
            hi, hj = [F(s[["prior_half", "plan_half", "actual_half"][u]])/d for u, d in ((i, li), (j, lj))]
            return int(vi-hi > vj+hj) - int(vj-hj > vi+hi)
        signs = [compare(1, 0), compare(1, 0, (nxt-first).days, prev.day), compare(2, 1)]
        require(signs == [int(s[z]) for z in ("total_sign", "day_sign", "gap_sign")], "Precision")


def replay(root, out):
    cert = read(study.OUT)
    check_hashes(cert, study.FILES)
    require(cert == read(out / "audit.json"), "Local certificate")
    data = {k: rows(out / k, h) for k, h in cert["local_sha256"].items()}
    samples = {(r["product"], r["target"]): r for r in data["surveys.csv"]}
    check_measurements(root, samples)
    contracts, dates = reconstruct(root)
    require(len(dates) == cert["union"], "Calendar union")
    events = {}
    paths = {}
    for r in data["events.csv"]:
        k, t, what = r["product"], r["target"], r["event"]
        origin = date.fromisoformat(t+"-01")
        code = "LC"+(origin+timedelta(days=32)).strftime("%y%m")
        issued = samples[k, t][what][:10]
        pre, post = max(x for x in dates if x < issued), min(x for x in dates if x > issued)
        last = sorted(x for x in dates if x.startswith(t))[9]
        require([r["contract"], r["pre"], r["post"], r["tenth"]] == [code, pre, post, last],
                "Same contract and independent dates")
        require(int(r["visible"]) == int(issued < last), "Visibility")
        for label, day in (("pre", pre), ("post", post), ("tenth", last)):
            entry = contracts[code][day]
            require([int(r[label+"_close"]), int(r[label+"_settle"])] == [int(float(entry[q])) for q in "cs"],
                    "Headline price")
            require((r[label+"_ok"] == "True") == (float(entry["l"]) <= float(entry["s"]) <= float(entry["h"])),
                    "Range flag")
        events[k, t, what] = r
        if what == "forecast":
            segment = [(code, a, b) for a, b in zip(dates, dates[1:]) if post <= a < b <= last]
            require(len(segment) == int(r["full_intervals"]), "A-to-D count")
            paths[k, t] = set(segment)
    for s in data["separation.csv"]:
        if not int(s["dual_body"]):
            continue
        u, v = sorted([events[k, s["target"], s["event"]] for k in ("LC", "LFP")], key=lambda r: r["posted"])
        windows = [{x for x in dates if r["pre"] < x <= r["post"]} for r in (u, v)]
        free = [x for x in dates if u["posted"][:10] < x < v["posted"][:10]]
        require(max(0, len(free)-1) == int(s["full_intervals"]) and
                len(windows[0] & windows[1]) == int(s["shared_returns"]), "Overlap or independent intervals")
        if s["event"] == "forecast":
            require(len(paths["LC", s["target"]] & paths["LFP", s["target"]]) ==
                    int(s["shared_post_to_tenth"]), "Nested returns")
    steps = {(r["contract"], r["start"], r["end"]): r for r in data["steps.csv"]}
    groups = {k: set().union(*(paths[k, m] for m in months("2026-02", "2026-08"))) for k in ("LC", "LFP")}
    require(set(steps) == groups["LC"] | groups["LFP"] and len(steps) == len(data["steps.csv"]), "Unique ledger")
    for (code, a, b), r in steps.items():
        for key, field in [("close", "c"), ("settle", "s")]:
            close(float(r[key]), math.log(float(contracts[code][b][field]))-math.log(float(contracts[code][a][field])))
        for k in groups:
            require(int(r[k.lower()]) == int((code, a, b) in groups[k]), "Step membership")
    for r in data["returns.csv"]:
        v = events[r["product"], r["target"], r["event"]]
        quote = "s" if r["quote"] == "settle" else "c"
        tape = contracts[v["contract"]]
        start = v["post"] if r["window"] == "post_tenth" else v["pre"]
        end = v["post"] if r["window"] == "span" else v["tenth"]
        x, y = [float(tape[z][quote]) for z in (start, end)]
        close(math.log(y)-math.log(x), float(r["ret"]))
        require(int(r["direction"]) == int(y > x)-int(x > y), "Return direction")
        if r["window"] == "post_tenth" and int(r["dual_body"]):
            close(float(r["ret"]), sum(float(steps[i][r["quote"]]) for i in paths[r["product"], r["target"]]))
    for result in cert["comparisons"]:
        selected = [r for r in data["returns.csv"] if all(r[k] == result[k] for k in ("product", "event", "window", "quote"))
                    and (result["sample"] == "all" or int(r[result["sample"]]))]
        signs = Counter(int(r["direction"])*int(r[result["sign"]]) for r in selected)
        require([len(selected), signs[1], signs[-1]] == [result[k] for k in ("n", "like", "opposite")],
                "Direction counts")
    print("Checked", len(events), "release roles,", len(data["returns.csv"]), "moves,", len(steps), "steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, nargs=2)
    args, rest = parser.parse_known_args()
    if args.local:
        replay(*args.local)
    else:
        unittest.main(argv=[__file__, *rest])
