"""Offline quote, survey, CPI, funding and filed-buffer inputs for section 368."""

from datetime import date
from itertools import product
from pathlib import Path
from statistics import median

from .record import (HERE, ROOT, VERIFY, audit, close, digest, doc, intake, mapped, months,
                     read, require, rows)

REG = ROOT/"references/lc_evidence_live_rent_20261225.json"
PLAN = read(REG)
OUT = VERIFY/REG.name
HISTORY, ANCHOR = (months(*PLAN[k]) for k in ("months","pre"))
SPLIT,COVER,INPUTS,BUFFER,CURVE = [VERIFY/("lc_evidence_"+n+"_20261225.json") for n in
                                    ("live_split","live_cover","emp_inputs","live_buffer","live_curve")]
SOURCE = ROOT/"references"/BUFFER.name
CPI = ROOT/"data/derived/nbs_monthly_chain_2020-01_2026-11.csv"
NBS = ROOT/"data/public_downloads/nbs_monthly_price_indices.csv"
GOV = VERIFY/"official_auxiliary_replay_20261210.json"
RATES = "chinabond_mof_govt_yield_daily.csv"
PARAMS = ROOT/"model/dsge/parameters.py"
CALENDAR = VERIFY/"lc_evidence_emp_steel_timing_20261225.json"
FILES = [REG, SPLIT,COVER,INPUTS,BUFFER,CURVE,SOURCE,CPI,NBS,GOV,doc("intake"),audit("rates"),
         CALENDAR,PARAMS,HERE/"live_buffer.py",HERE/"emp_steel_timing_source.py",Path(__file__)]


def match(leading, path):
    key = path.relative_to(ROOT).as_posix()
    require(digest(path,True)==read(leading)["sha256_lf"][key], "Version mismatch "+key)


def constants():
    from model.dsge.parameters import Parameters
    for f in (SOURCE,HERE/"live_buffer.py",PARAMS,COVER,SPLIT):
        match(BUFFER,f)
    match(CALENDAR,HERE/"emp_steel_timing_source.py")
    p = Parameters()
    src, result = read(SOURCE),read(BUFFER)
    require(src==result["design"] and src["scale"]==read(COVER)["scales"] and not result["failed"],
            "Frozen design and archived portfolio")
    require(p.beta==read(audit("rates"))["synthetic_monthly_beta"],"Discount parameter")
    groups = {}
    for i,key in enumerate(product(src["indices"],src["scale"],src["eta"])):
        item = result["scenarios"][str(i)]
        require(item["ok"] and item["design"]==list(key),"No reselection of curvature")
        close(groups.setdefault(key[1],item["service"]),item["service"],1.e-14)
    return dict(beta=p.beta, alpha=p.alpha_s, kappa=groups, eta=src["eta"])


def check_funding(base):
    release = read(GOV)
    path = base/"数据归档_20261225/归档A/09_official"/RATES
    receipt = next(v for v in release["normalized_files"] if Path(v["path"]).name==RATES)
    result = {}
    annual = {}
    years = {m[:4] for m in HISTORY}
    for v in release["raw_checks"]:
        f = Path(v["raw_file"])
        if f.stem in {"mof_"+k for k in years}:
            annual[f.stem[4:]] = v["sha256"]
    require(set(annual)==years,"Annual raw-file receipts")
    for z in rows(path,receipt["sha256"]):
        d,term = z["date"],z["tenor"]
        if d[:4] not in years or term not in ("3M","1Y"):
            continue
        require(z["unit"]=="percent_per_annum" and z["raw_sha256"]==annual[d[:4]] and
                z["source_curve_label"]=="ChinaBond Government Bond Yield Curve","Unit, series and date")
        bucket = result.setdefault(d,{})
        require(term not in bucket, "Duplicate yield")
        bucket[term] = float(z["yield_pct_pa"])/100
    require(all(set(k)=={"3M","1Y"} for k in result.values()),"Rate calendar")
    return result


def price_scale(base):
    match(INPUTS,CPI)
    match(audit("rates"),NBS)
    levels = mapped(rows(CPI),"month")
    dates = {z["month"]:z["release_date"] for z in rows(NBS) if z["measure"]=="mom" and z["series"]=="CPI"}
    cpi = {k:float(v["cpi_chain_2020_01"]) for k,v in levels.items()}
    panel = mapped(rows(base/"真实校准_20261225/投入A/inputs.csv",read(INPUTS)["local_sha256"]["inputs.csv"]),"month")
    label = rows(base/"实据校核_20261225/覆盖A/coverage.csv",read(COVER)["local_sha256"]["coverage.csv"])
    pre = mapped([r for r in label if r["stage"]=="pre"],"month")
    require(list(pre)==ANCHOR,"Scale window")
    for t in ANCHOR:
        close(float(pre[t]["primary_t"]),float(panel[t]["primary_t"]))
        close(cpi[t],float(panel[t]["cpi"]))
    qbar = median(float(pre[t]["primary_t"]) for t in ANCHOR)
    pbar = median(float(panel[t]["lc_spot_cny_t"])/cpi[t] for t in ANCHOR)
    require(qbar>0 and pbar>0,"Unit normalization")
    return qbar,pbar,cpi,dates


def select_week(weeks,day,clock):
    if clock=="before":
        return max(d for d in weeks if d<day)
    require(clock=="end","Clock")
    return max(d for d in weeks if d[:7]==day[:7])


def load(base):
    from . import emp_steel_timing_source as archived
    curve = rows(base/"实据校核_20261225/曲线A/strip.csv",read(CURVE)["local_sha256"]["strip.csv"])
    prices = {(r["day"],r["code1"]):r for r in curve}
    levels = rows(base/"实据校核_20261225/两端A/levels.csv",read(SPLIT)["local_sha256"]["levels.csv"])
    weeks = {r["date"]:float(r["downstream_t"]) for r in intake(
        base/"第一阶段_产业依据与方程检验/研究复核","lc_inventory.csv")}
    dates,_,raw,_ = archived.market(base/"真实校准_20261225")
    qbar,pbar,cpi,releases = price_scale(base)
    rate = check_funding(base)
    def diff(day, other):
        return (date.fromisoformat(other)-date.fromisoformat(day)).days
    joined = []
    for rank in PLAN["ranks"]:
        group = [v for v in levels if int(v["rank"])==rank]
        require([r["month"] for r in group]==HISTORY,"All levels and consecutive months")
        for z in group:
            t,day,code = z["month"],z["day"],z["code1"]
            nxt = archived.shift(t,1)
            proxy = [d for d in dates if d.startswith(nxt)][9]
            last = max(raw[code])
            require(day==[d for d in dates if d.startswith(t)][rank-1] and last.startswith(nxt)
                    and code=="LC"+nxt[2:].replace("-",""), "Trade calendar and maturity")
            v = prices[day,code]
            for k in ("spot","wind","close1","settle1","cpi"):
                close(float(v[k]),float(z[k]))
            a = raw[code][day]
            close(float(a["c"]),float(z["close1"]))
            close(float(a["s"]),float(z["settle1"]))
            require(float(a["v"])>0 and float(a["p"])>0 and
                    bool(int(z["in_range1"]))==(float(a["l"])<=float(a["s"])<=float(a["h"])),
                    "Quote activity or flag")
            prior = max(m for m,d in releases.items() if d<day)
            require(prior<t and day in rate,"Released CPI or missing rate")
            close(cpi[t],float(z["cpi"]))
            earlier = max(d for d in rate if d<day)
            w,b = [select_week(weeks,day,k) for k in PLAN["clocks"]]
            require(w<day<b and b==z["label"] and weeks[b]==float(z["D"]), "Survey timing")
            joined.append(dict(rank=rank,month=t,date=day,code=code,before=w,end=b,
                               before_days=diff(w,day),end_days=diff(day,b),tenth=proxy,terminal=last,
                               tenth_n=diff(day,proxy),terminal_n=diff(day,last),
                               before_stock=weeks[w],end_stock=weeks[b],spot=float(z["spot"]),
                               wind=float(z["wind"]),close1=float(z["close1"]),settle1=float(z["settle1"]),
                               flag=1-int(z["in_range1"]),prior_index=prior,release=releases[prior],
                               prior_cpi=cpi[prior],end_cpi=cpi[t],annual3=rate[day]["3M"],annual12=rate[day]["1Y"],
                               prior_day=earlier,prior3=rate[earlier]["3M"],qbar=qbar,pbar=pbar))
    return joined
