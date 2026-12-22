"""Repricing, endpoint migration, intraday clocks and trading activity of fixed LC contracts."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import within_quote_inputs as wi, within_quote_math as m
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

PLAN = wi.PLAN
OUT = VERIFY/"lc_evidence_within_quote_20261223.json"
FILES = [*wi.FILES, Path(m.__file__).resolve(), Path(__file__).resolve()]
PHASES = ["between_sessions", "open_to_before", "announcement_bracket", "after_to_cutoff", "after_cutoff"]
COHORTS = ["prior_lead", "other", "between"]


def report(a):
    s = m.summary(a)
    if s["available"]:
        return dict(n=s["n"], **{k: [s["spans"][k][u] for u in m.VALUES] for k in m.MAIN})
    return dict(n=s["n"])


def cohort(z, sel):
    return report(tuple(q[sel] for q in m.coordinates(z["p"], z["quotes"]["close"])))


def active(z, audit):
    info = z["activity"]
    traded = np.isfinite(info[:, :, 0, 0])
    detail = {}
    task = {}
    for i, field in enumerate(wi.ROLL):
        curr = info[:, :, 1, i]
        lead = curr == z["board"][:, :, 0, i]
        changed = (np.diff(lead, axis=1) != 0).any(1)
        detail[field] = dict(largest=lead.sum(0).tolist(),
                             never=int((~lead.any(1)).sum()), changed=int(changed.sum()),
                             low_to_high=int((curr[:, -1] > curr[:, 0]).sum()),
                             decrease=int((curr[:, -1] < curr[:, 0]).sum()),
                             shares={k: np.nanmedian(info[:, :, idx, i]/z["board"][:, :, 1, i], axis=0).tolist()
                                     for idx, k in enumerate(wi.TERMS)})
        task[field+"_never"] = ~lead.any(1)
        task[field+"_decrease"] = curr[:, -1] < curr[:, 0]
        task[field+"_no_flip"] = ~changed
    task["not_leading"] = task["volume_never"] & task["open_interest_never"]
    valid_volume = z["volume"] == info[:, :, 1, 0]
    task["volume_match"] = valid_volume.all(1)
    task["complete_front"] = traded.all(1)
    task["nonlead_matched_volume"] = task["not_leading"] & task["volume_match"]
    task["prior_lead"] = z["prior_lead"]
    task["other"] = ~z["prior_lead"]
    changed = z["p"] != z["lag"]
    for i, j in ((0, 9), (2, 5)):
        live = changed[:, [i, j]].all(1)
        task["spot_changed_"+m.title(i, j)] = live[1:]
        task["both_changed_"+m.title(i, j)] = live[1:] & live[:-1]
    months0 = np.array(wi.MONTHS[1:])
    task["2024"] = months0 < "2025-01"
    task["2025"] = ~task["2024"]
    dates = np.array(z["release"])
    task["bulletin_before"] = dates < z["early"]
    task["bulletin_interval"] = (dates >= z["early"]) & (dates <= z["late"])
    task["bulletin_later"] = dates > z["late"]
    task["no_bulletin"] = ~task["bulletin_interval"]
    stamp = np.array([t["last"] for t in audit]).reshape(20, 10)
    task["no_after_price_change"] = (z["quotes"]["preclose"] == z["quotes"]["close"]).all(1)
    before = [t["before"] for t in audit]
    after = [t["after"] for t in audit]
    early = [t["early_clock"] for t in audit]
    def clocks(v):
        return [min(v), max(v)]
    timing = dict(before=clocks(before), after=clocks(after), final=clocks(stamp.ravel()),
                  through_1500=clocks(early),
                  before_0959=sum(v < "09:59:00" for v in before),
                  after_1012=sum(v >= "10:12:00" for v in after),
                  after_cutoff=int((stamp > "15:00:00").sum()),
                  affected=int((z["quotes"]["preclose"] != z["quotes"]["close"]).sum()))
    valid = [a for a in audit if a["target_settlement_status"] == "in_range"]
    rounded = sum(a["floor_vwap"] == float(a["settlement_raw"]) for a in valid)
    locked = [a for a in audit if a["one_price"]]
    require([a["day"] for a in locked] == ["2025-08-11"], "Locked date")
    fact = locked[0]
    single = dict(on_day=fact["session"], exact_updates=fact["traded"], different=fact["different"],
                  outside=not fact["turnover_in_range"],
                  floor_matches=fact["floor_vwap"] == float(fact["settlement_raw"]),
                  raw_gap_ticks=(fact["final"]-float(fact["settlement_raw"]))/fact["tick_size"])
    days = [u["day"] for u in audit if u["target_unequal"]]
    def counters(label):
        return dict(Counter(k for v in audit for k in v[label+"_unequal"].split("|") if k))
    return dict(fields=detail, overlaps={k: cohort(z, sel) for k, sel in task.items()},
                missing_front=z["gaps"], settlement_flags=z["invalid"],
                discrepancies={label: counters(label) for label in ["front", "target"]},
                volume_days=days, snapshots=sum(a["seen"] for a in audit), active=z["active"],
                timing=timing, settlement_floor_match=rounded, one_price=single,
                lead_disagreement=int((z["prior_lead"] == task["not_leading"]).sum()),
                frozen_front=int((z["age"][:, :, 0] > 15).sum()),
                active_front=int((z["age"][:, :, 0] == 0).sum()),
                active_target=int((z["age"][:, :, 1] == 0).sum()),
                flat_spot=int((np.diff(z["p"][1:], axis=1) == 0).sum()),
                valid_settlement={term: sum(v[term+"_settlement_status"] == "in_range" for v in audit)
                                  for term in wi.TERMS})


def intraday(z, keep, close_group):
    common, cube = z["clock"]
    p, prior, close_quote = close_group
    mat = cube[:, keep]
    panels = [(p, prior, group) for group in mat]
    corr = np.array([[m.coefficient(u, v) for u, v in zip((p-prior).T, (g-p).T, strict=True)] for g in mat])
    results = {}
    for i, j in m.SPANS[:4]:
        name = m.title(i, j)
        changes = [m.decomposition(panel, i, j) for panel in panels]
        results[name] = {k: m.ranges([a[k] for a in changes]) for k in m.VALUES}
    index = common.index("15:00")
    close(abs(mat[index]-close_quote).max(), 0., 1.e-11)
    return dict(common=common, low=corr.min(0).tolist(), high=corr.max(0).tolist(), terms=results)


def one(z, tag):
    calendar = months(*PLAN["origins"][tag])
    use = np.isin(wi.MONTHS[1:], calendar)
    require(np.array(wi.MONTHS[1:])[use].tolist() == calendar, "Chronology")
    def select(f, p=None):
        return m.take(m.coordinates(z["p"] if p is None else p, f), use)
    quotes = z["quotes"]
    closing = quotes["close"]
    path = select(closing)
    tick = {k: v[use] for k, v in z["tick"].items()}
    tick["preclose"] = quotes["preclose"][use]
    require(all(np.isfinite(w).all() for w in tick.values()), "Missing traded window")
    clk = intraday(z, use, path)
    out = dict(primary=m.path(path), cuts={str(w): m.drop(path, w, tick) for w in [1, 3]},
               stamps=clk, phases={}, alternative={}, contrast={}, leadership={},
               prior_leaders=int(z["prior_lead"][use].sum()),
               continuation=m.extension_checks(path, quotes["10:15"][use]))
    for k, p in quotes.items():
        if k == "close":
            continue
        panel = select(p)
        good = np.isfinite(panel[-1]).all(1)
        out["alternative"][k] = dict(test=m.summary(panel), common=report(m.take(path, good)))
    through = np.arange(len(path[0]))+1 < len(path[0])
    old = m.take(path, through)
    earlier = {k: v[through] for k, v in tick.items()}
    earlier_phases = {m.title(i, j): m.phase(old, earlier, i, j) for i, j in m.SPANS[:4]}
    out["through_july"] = dict(test=m.summary(old), phases=earlier_phases)
    for k in ["lag", "lead"]:
        out["alternative"][k] = dict(test=m.summary(select(closing, z[k])))
    real = select(closing-z["cpi"][1:], z["p"]-z["cpi"])
    out["real"] = m.summary(real)
    for i, j in m.SPANS[:4]:
        label = m.title(i, j)
        out["phases"][label] = m.phase(path, tick, i, j)
        out["leadership"][label] = m.leadership(path, z["prior_lead"][use], i, j)
        out["contrast"][label] = {k: m.factor(path, quotes[k][use], i, j)
                                   for k in ("next_plus_one", "10:15", "prior_leader", "preclose")}
    return out


def validate_entry(v):
    close(sum(v[k] for k in m.TERMS)+v["initial"], v["ending"], 1.e-10)
    for k, comps in v["components"].items():
        close(v[k], sum(comps.values()), 1.e-10)
    stats = [v[k] for k in ("initial", "ending", "fixed_basis", "fixed_growth")]
    if v["move_corr"] is not None:
        stats.append(v["move_corr"])
    require(all(abs(x) <= 1.+1.e-12 for x in stats) and v["normalization"] > 0., "Sample moments")


def validate(r):
    check_hashes(r, FILES)
    require(r["plan"] == PLAN and r["sources"] == {k: z["sha256"] for k, z in wi.registry().items()},
            "Scope and references")
    require(r["continuation"] == read(wi.TAIL), "Continuation scope")
    require(r["cohort_order"] == COHORTS and r["followup"] == read(wi.FOLLOW), "Leadership")
    require(list(r["panels"]) == list(PLAN["origins"]) and r["phase_order"] == PHASES
            and r["summary_order"] == m.VALUES, "Order")
    check = wi.bridge.validate(read(wi.bridge.OUT))
    book = read(wi.bridge.tp.OUT)
    for tag, section in r["panels"].items():
        v = section["primary"]
        n = len(months(*PLAN["origins"][tag]))
        require(v["n"] == n and len(v["correlations"]) == 10, "Window")
        if tag == "full":
            for row, corr in zip(book["additional"]["rotation"]["fixed"], v["correlations"], strict=True):
                close(row["full"][0], corr, 1.e-11)
        for key, terms in v["spans"].items():
            i, j = map(int, key.split("-"))
            validate_entry(terms)
            close(terms["initial"], v["correlations"][i-1])
            close(terms["ending"], v["correlations"][j-1])
            if key in section["phases"]:
                m.check_leadership(section["leadership"][key], terms)
                phase = section["phases"][key]
                require(len(phase["total"]) == len(PHASES) and len(phase["steps"]) == j-i, "Clocks")
                close(sum(phase["total"]), terms["components"]["reprice"]["f"])
                close(abs(np.array(phase["steps"]).sum(0)-phase["total"]).max(), 0., 1.e-11)
                for c in section["contrast"][key].values():
                    close(c["other"]+c["difference"], c["combined"], 1.e-11)
                    close(c["combined"], terms["components"]["reprice"]["f"])
            if tag == "joint" and key in section["real"]["spans"]:
                z = section["real"]["spans"][key]
                for t, label in [(i, "initial"), (j, "ending")]:
                    close(z[label], check["joint"]["extended"][str(t)]["now"], 1.e-11)
        old = section["through_july"]["test"]
        require(old["n"] == n-1, "July endpoint")
        reduced = section["alternative"]["settlement_in_range"]["common"]
        require(reduced == section["alternative"]["turnover_in_range"]["common"], "Matched turnover")
        for key, terms in old["spans"].items():
            validate_entry(terms)
            close(sum(section["through_july"]["phases"][key]["total"]),
                  terms["components"]["reprice"]["f"], 1.e-11)
        for k in m.MAIN:
            close(max(abs(old["spans"][k][field]-x) for field, x in zip(m.VALUES, reduced[k], strict=True)),
                  0., 1.e-11)
        for name, obj in (("full", v), ("through_july", old)):
            z = section["continuation"][name]
            close(z["reprice"], obj["spans"]["3-6"]["reprice"], 1.e-11)
            for h in ("7", "8", "9", "10"):
                close(z["spot_"+h]+z["remaining_"+h], z["reprice"], 1.e-11)
        for alt in section["alternative"].values():
            require(4 <= alt["test"]["n"] <= n, "Balanced contracts")
            if "common" in alt:
                require(alt["common"]["n"] == alt["test"]["n"], "Like-for-like controls")
            for terms in alt["test"]["spans"].values():
                validate_entry(terms)
        close(sum(v["steps"]), v["spans"]["1-10"]["ending"]-v["spans"]["1-10"]["initial"]
              -v["spans"]["1-10"]["rescale"])
        for width, row in section["cuts"].items():
            require(np.allclose(section["continuation"]["deletes"][width]["reprice"],
                                row["spans"]["3-6"]["reprice"], atol=1.e-11, rtol=0.),
                    "Matched calendar deletion")
            require(row["cases"] == n+2-int(width), "Level disturbances")
            for vals in row["spans"].values():
                require(all(a <= b for a, b in vals.values()), "Influence order")
        clk = section["stamps"]
        require(all(a-1.e-12 <= b <= c+1.e-12 for a, b, c in
                    zip(clk["low"], v["correlations"], clk["high"], strict=True)), "Intraday envelope")
    activity = r["activity"]
    require(activity["timing"]["affected"] == 0 and activity["one_price"]["outside"]
            and activity["one_price"]["floor_matches"] and activity["one_price"]["raw_gap_ticks"] == 1.,
            "Settlement and clock audit")
    require(activity["active_target"] == 200 and len(activity["missing_front"]) == 7 and
            len(activity["volume_days"]) == activity["discrepancies"]["target"]["volume"] and
            activity["valid_settlement"]["target"] == 199, "Quote coverage")
    sub = activity["overlaps"]
    require(sub["prior_lead"]["n"] + sub["other"]["n"] == 20 and
            activity["settlement_floor_match"] == 199 and activity["lead_disagreement"] == 0,
            "Maturity controls")
    require(sub["2024"]["n"] + sub["2025"]["n"] == 20 and
            sum(sub[k]["n"] for k in ["bulletin_before", "bulletin_interval", "bulletin_later"]) == 20
            and sub["volume_match"]["n"] == 18, "Cohorts")
    return r


def run(base, folder, refs, out):
    private_directory(out)
    z, tape = wi.market(base, folder, refs)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), sources=z["sources"],
                  continuation=read(wi.TAIL), cohort_order=COHORTS, followup=read(wi.FOLLOW), phase_order=PHASES, summary_order=m.VALUES, panels={},
                  activity=active(z, tape))
    for tag in PLAN["origins"]:
        result["panels"][tag] = one(z, tag)
    return finish(out, validate(result), {"sessions.csv": tape})


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    for name in ["base", "bars", "refs", "out"]:
        cmd.add_argument("--"+name, type=Path)
    cmd.add_argument("--publish", action="store_true")
    args = cmd.parse_args()
    paths = (args.base, args.bars, args.refs, args.out)
    if any(paths) or args.publish:
        require(all(paths), "Paths required")
        result = run(*paths)
        if args.publish:
            write_json(OUT, result)
        print("Private calendar and source replay complete")
    else:
        validate(read(OUT))
        print("Checked public identities and hashes without private tape")
