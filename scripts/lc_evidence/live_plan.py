"""Section 359. Offline expanding-window replay of same-source survey publications."""

import argparse
from pathlib import Path

from . import emp_steel_timing as old
from . import live_plan_price as price
from . import live_plan_score as q
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows)

NAME = "lc_evidence_live_plan_20261225.json"
REG = ROOT/"references"/NAME
PLAN = read(REG)
OUT = VERIFY/NAME
WARM, FIRST, NEW = [months(*PLAN[k]) for k in ("warm","first","new")]
TARGET = FIRST + NEW
PRIOR = ROOT/"references/lc_evidence_cross_outlook_20261220.json"
ARCHIVE = VERIFY/PRIOR.name
FILES = [REG, PRIOR, ARCHIVE, old.OUT, *old.FILES, Path(q.__file__), Path(price.__file__), Path(__file__)]


def load(base):
    run = base/"真实校准_20261225"
    history = base/"生产决策_20261220/Mysteel"
    require(digest(PRIOR, True) == read(ARCHIVE)["sha256_lf"][PRIOR.relative_to(ROOT).as_posix()],
            "Earlier inventory")
    warm = {k:rows(history/k, h) for k,h in read(PRIOR)["private_sha256"].items()}
    for r in warm["sources.csv"]:
        require(digest(history/r["local"]) == r["sha256"], "Warm source")
    initial = mapped(warm["monthly.csv"], "month")
    check_hashes(read(old.OUT), old.FILES)
    def verified(file):
        return rows(run/"钢联公告A"/file, read(old.OUT)["local_sha256"][file])
    now = mapped([r for r in verified("surveys.csv") if r["product"]=="LC"], "target")
    event = mapped([r for r in verified("events.csv") if r["event"]=="forecast" and r["product"]=="LC"], "target")
    early = old.src.source(base/"改期与市场_20261225/排产延续A/核验", "forecast_extension", "monthly.csv","month")
    require(list(now)==list(event)==TARGET and list(early)==FIRST, "Comparison months")
    require(set(initial) & set(now) == set(TARGET[:2]), "Overlap length")
    for t in TARGET[:2]:
        r = initial[t]
        for a,b in (("actual_t","reported"),("planned_t","planned"),("prior_t","prior"),
                    ("actual_half_t","actual_half"),("plan_half_t","plan_half")):
            require(float(r[a])==float(now[t][b]), "Overlapping quantity or displayed precision")
    require(initial[TARGET[0]]["reported"] > now[TARGET[0]]["release"] == now[TARGET[1]]["forecast"],
            "Use the earlier September issue")
    return initial, now, event, early, run


def bulletins(initial, now, early):
    """Normalize the release sequence once, preserving URLs and all flagged cases."""
    ledger = {}
    for t in WARM:
        r = initial[t]
        z = initial[old.src.shift(t,-1)]
        require(z["source_url"] == r["plan_url"] and z["reported"] == r["plan_reported"] and
                float(z["actual_t"]) == float(r["prior_t"]), "Early issue identity")
        tags = [k for k in ("level_rate_compatible","plan_rate_compatible") if r[k]=="False"]
        if r["sample_changed"]=="True":
            tags.append("expanded")
        ledger[t] = dict(target=t, block="warm", forecast=r["plan_reported"], release=r["reported"],
                         plan_source=r["plan_url"], report_source=r["source_url"], direct=1,
                         flags="|".join(tags), prior=r["prior_t"], prior_half=z["actual_half_t"],
                         planned=r["planned_t"], plan_half=r["plan_half_t"],
                         reported=r["actual_t"], actual_half=r["actual_half_t"])
    require([t for t in WARM if ledger[t]["flags"]] == PLAN["warm_flags"], "Warm warnings")
    extra = []
    for t in TARGET:
        r = now[t]
        tags = [r["flags"]] if r["flags"] else []
        if t in early:
            if "False" in (early[t]["plan_rate_compatible"],early[t]["level_rate_compatible"]) and not tags:
                tags.append("printed_growth")
                extra.append(t)
        ledger[t] = dict(target=t, block="first" if t in FIRST else "new", forecast=r["forecast"],
                         release=r["release"], plan_source=r["forecast_source"], report_source=r["actual_source"],
                         direct=int(r["direct"]), flags="|".join(tags),
                         **{k:r[k] for k in ("prior","prior_half","planned","plan_half","reported","actual_half")})
    require(extra == PLAN["extra_flags"], "Supplement #355 with #257 conflicts")
    for previous, current in zip(list(ledger.values()),list(ledger.values())[1:]):
        require(previous["report_source"] == current["plan_source"] and
                previous["release"] == current["forecast"] and previous["forecast"] < current["forecast"],
                "Bulletins must be consecutive and share one issue")
        require(all(float(previous[a]) == float(current[b]) for a,b in
                    (("reported","prior"),("actual_half","prior_half"))), "Disclosed Q and precision")
    require(all(r["forecast"] < r["release"] and r["forecast"][:7] <= t for t,r in ledger.items()),
            "Timing")
    return ledger


def replay(ledger):
    history = []
    forecasts, detail = [], {}
    for t,row in ledger.items():
        current = q.Issue(t,row["forecast"],q.logged(row["prior"],row["prior_half"]),
                          q.logged(row["planned"],row["plan_half"]))
        if t in TARGET:
            # Completed labels available before this bulletin end at t-2. The new
            # bulletin closes t-1. No other outcomes are arguments to at_issue().
            require(history[-1].stamp < current.stamp and ledger[history[-1].month]["release"] == current.stamp,
                    "Announcement clock")
            models, parts = q.at_issue(history, current)
            require(list(models)==list(PLAN["methods"]), "Fixed forecast roster")
            errors, values = q.score(t,models,parts,q.logged(row["reported"],row["actual_half"]))
            forecasts.extend(errors)
            detail[t] = dict(target=t,block=row["block"],forecast=row["forecast"],release=row["release"],
                             direct=row["direct"],flags=row["flags"],previous_stamp=history[-1].stamp,
                             previous_plan=history[-1].month,previous_completed=history[-2].month,
                             pre_n_u=len(history), pre_n_g=len(history)-1, at_n_g=len(history),
                             **values)
        history.append(current)
    return forecasts, detail


def rounded(obj):
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj,8) if isinstance(obj,float) else obj


def run(base, out):
    out = private_directory(out)
    initial, now, events, early, root = load(base)
    ledger = bulletins(initial,now,early)
    forecasts, detail = replay(ledger)
    skills = {}
    for name in PLAN["groups"]:
        members = {t:s for t,s in detail.items() if q.subgroup(s,name)}
        skills[name] = q.aggregate(members,forecasts,PLAN["methods"])
    dates, tenths, raw, repeated = old.src.market(root)
    legs = [row for t in TARGET for row in price.panel(t,detail[t],events[t],dates,tenths[t],raw,PLAN["drift"])]
    prices = price.summarize(detail,legs,PLAN["price_groups"])
    cert = dict(sha256_lf=fingerprints(FILES), warm=len(WARM), pairs=len(detail), forecasts=len(forecasts),
                flags=sum(bool(r["flags"]) for r in detail.values()), pre_completed=[len(WARM)-1,len(ledger)-2],
                sessions=len(dates), repeated=repeated, marks=len(legs),
                quote_warnings=len({z["target"] for z in legs if not z["clean_quotes"]}),
                missing_price_legs=sum(z["net"] is None or z["pre_net"] is None for z in legs),
                skill=skills, prices=prices)
    tables = {"issues.csv":list(ledger.values()),"predictions.csv":forecasts,
              "decomposition.csv":list(detail.values()),"windows.csv":legs}
    return finish(out,rounded(cert),rounded(tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = run(args.base,args.out)
    for scope in ("first","new","all"):
        block = value["skill"][scope]
        print(scope,block["n"],{k:round(v["mae"],3) for k,v in block["methods"].items()})
