"""Synthetic information at the 21 dated first-release cutoffs.

Only dates select synthetic rows. P and Q use the original noisy log differences
and their release calendar. S is a separate quote-day log price *level*: fixed
nominal numeraire, deterministic anchor, current latent monthly spot plus quote
noise. The hypothetical quote never uses the current monthly CPI or average.
B is one-period log(F/P). No daily equilibrium, inflation or tenor interpolation.
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from model.dsge.steady_state import solve_anchor
from . import clock, finite_score as fs, sign_history as sh, sign_maps as rules, signs
from .finite_kernels import load_bank
from .record import HERE, VERIFY, audit, close, mapped, months, read, require, rows

PHASE = VERIFY/"lc_evidence_phase1_20261217.json"
SUP = VERIFY/"lc_evidence_supplement_20261217.json"
FILES = [*clock.FILES, audit("clock"), PHASE, SUP, HERE/"nowcast_synthetic.py"]
T, N, G = sh.T, sh.N, sh.G
GRID = months("2023-12", "2025-08")
CASES = ("reference", "shared", "matched_variance")
SCORES = rules.METRICS


def calendar(home, root):
    folder = home/"第一阶段交付_20261217"
    first = read(PHASE)
    require(read(folder/"audit.json") == first, "Unverified phase one")

    def get(name):
        return rows(folder/name, first["local_sha256"][name])

    def added(name):
        path = "期货与报价/" + name
        return rows(home/"缺口补采_20261217"/path, read(SUP)["tables_read_or_catalogued"][path])

    prior = mapped(get("已发布前值.csv"), "month")
    pairs = mapped([v for v in get("合约配对.csv") if v["method"]=="10th"], "month")
    quotes = mapped(get("待核同日报价.csv"), "month")
    require(list(quotes)==list(prior)==list(pairs)==GRID, "Contract calendar")
    expiry = added("expiry_crosscheck.csv")
    ticks = {(r["contract"],r["trade_date"]):r for r in added("fixed39.csv")}
    require(len(ticks)==39, "Tick replay")
    ledger = clock.lookup(root/"23_信息时点与口径复核", "clock", "月度信息及口径.csv")
    require([v["month"] for v in ledger]==fs.WINDOW and [v["month"] for v in ledger if v["B"]]==GRID,
            "Publication calendar")
    data = []
    for m in GRID:
        t = fs.WINDOW.index(m)
        q, prev, pair = quotes[m], prior[m], pairs[m]
        x = ledger[t]
        d = date.fromisoformat(q["day"])
        cutoff = (d+timedelta(days=1)).isoformat()
        key = q["contract"]
        final, = {r["end_proxy"] for r in expiry if r["contract"]==key}
        days = (date.fromisoformat(final)-d).days
        require(final==pair["end_proxy"] and key==pair["contract"]=="LC"+final[2:4]+final[5:7]
                and final[:7]==fs.WINDOW[t+1] and days==int(pair["days"])==int(q["days"]), "Tenor")
        require((25<=days<=35)==(pair["in_band"]=="True"), "Tenor band")
        require(d.isoformat()==x["B"]==pair["date"]==prev["day"] and x["B"][:7]==m and
                x["Q"]==pair["first_release"] and cutoff < min(x["P"],x["Q"]), "Quote timing")
        require(prev["previous"]==fs.WINDOW[t-1] and prev["prior_stamp"][:10]==ledger[t-1]["Q"]
                and max(max(z["P"],z["Q"]) for z in ledger[:t]) < x["B"], "Prior history timing")
        replay = ticks[key,x["B"]]
        for col,old,new in (("spot","day_P","spot"), ("close","close","close_price"),
                            ("settle","settle","settlement_price")):
            for value in (x[old],pair[col],replay[new]):
                close(float(q[col]),float(value))
        data.append(dict(t=t, month=m, quote=x["B"], cutoff=cutoff, release=x["Q"], tenor=days))
    return data


def signals(raw, levels, anchor, mode):
    """Level quote errors get separate columns from released monthly P errors."""
    require(mode in CASES and anchor>0, "Quote convention")
    quote_sd, basis_sd = (fs.PLAN["errors"][k] for k in ("P","B"))
    ends, y, actual, model = rules.design("PQBM",raw,levels)
    require(np.array_equal(actual,model), "Working loadings")
    selected = np.r_[fs.SLICES["P"],fs.SLICES["Q"]]
    ids = np.argmax(fs.DATES["B"],axis=1)
    require([fs.WINDOW[t] for t in ids]==GRID, "Basis months")
    s = np.zeros((len(ids), model.shape[1]+T))
    s[:,:fs.SHOCKS] = raw[0,ids,:fs.SHOCKS]
    s[:,-T:] = fs.DATES["B"]*quote_sd
    b = np.pad(actual[fs.SLICES["B"]],((0,0),(0,T)))
    if mode=="shared":
        b[:,-T:] = -s[:,-T:]
    elif mode=="matched_variance":
        b[:,fs.SHOCKS:] *= np.hypot(quote_sd,basis_sd)/basis_sd
    Z = np.vstack((np.pad(model[selected],((0,0),(0,T))), s, b))
    Y = np.vstack((y[selected],levels[0,ids]-np.log(anchor),y[fs.SLICES["B"]]))
    tags = np.array(["P"]*(T-1)+["Q"]*(T-1)+["S"]*len(ids)+["B"]*len(ids))
    return Z,Y,tags,np.r_[ends[selected],ids,ids]


def masks(tags, ends, t):
    """All available monthly changes, plus all quote spots. Only B can differ."""
    common = (np.isin(tags,["P","Q"]) & (ends<t)) | ((tags=="S") & (ends<=t))
    past = common | ((tags=="B") & (ends<t))
    all_b = past | ((tags=="B") & (ends==t))
    require(np.sum(all_b & ~past)==1 and np.sum(common & (ends==t))==1, "Current signals")
    return common, past, all_b


def summary(values):
    require(values.shape[1:]==(G,len(SCORES)) and len(values)>0, "Calendar strata")
    avg = values.mean(axis=(0,1))
    se = np.sqrt(values.var(axis=1,ddof=1).sum(axis=0)/G)/len(values)
    return {**dict(zip(SCORES,avg.tolist())), **dict(zip(("se_"+k for k in SCORES),se.tolist()))}


def build(home: Path):
    home = Path(home)
    root = home/"实证准备_20261216"
    clock.verify()
    data = calendar(home,root)
    bank, receipt = load_bank(root/"08_参数恢复"/"线性载荷")
    require(receipt==read(audit("recovery"))["bank"], "Loading bank")
    raw = fs.raw_load(bank[fs.BASE])
    ref = sh.verify()
    levels,_ = signs.panel(root/"18_逐月配对创新",ref)
    anchor = solve_anchor()["choice"].spot
    selected = {"all21":np.ones(len(data),bool), "last9":np.arange(len(data))>=12,
                "days25_35":np.array([25<=d["tenor"]<=35 for d in data])}
    require(selected["days25_35"].sum()==16, "Maturity mix")
    checks = dict(quadrature=0., projection=0., same_baseline=0., shared_price_identity=0.)
    dates, groups, aggregate = [], [], []
    common = None
    for mode in CASES:
        Z,Y,tags,ends = signals(raw,levels,anchor,mode)
        scores = []
        for d in data:
            t = d["t"]
            response = Y[:,t*N:(t+1)*N]
            outcomes = []
            for mask in masks(tags,ends,t):
                A = Z[mask]
                p,err,resid,ties,_ = rules.evaluate(response[mask],A[:,fs.SHOCKS:],A,t)
                require(not any(ties), "Nonzero current quote signal")
                checks["quadrature"] = max(checks["quadrature"],err)
                checks["projection"] = max(checks["projection"],resid)
                outcomes.append(p)
            base,past,plus = outcomes
            if mode=="shared":
                # B + S = log futures relative to anchor. Its spot error must cancel.
                keep = masks(tags,ends,t)[2]
                A, V, z = Z[keep],response[keep],tags[keep]
                for panel in (A,V):
                    panel[z=="B"] += panel[z=="S"]
                require(not np.any(A[z=="B",-T:]), "Shared noise did not cancel")
                check = rules.evaluate(V,A[:,fs.SHOCKS:],A,t)[0]
                checks["shared_price_identity"] = max(checks["shared_price_identity"],float(abs(check-plus).max()))
            scores.append(outcomes)
            for name, v in (("base",base),("past",past),("plus",plus),("gain",plus-base),("last",plus-past)):
                dates.append(dict(**d,mode=mode,arm=name,**summary(v[None])))
            for g in range(G):
                groups.append(dict(month=d["month"],mode=mode,block=g,base_joint=base[g,2],
                                   past_joint=past[g,2],plus_joint=plus[g,2]))
        base,past,plus = np.array(scores).transpose(1,0,2,3)
        if common is None:
            common = base
        checks["same_baseline"] = max(checks["same_baseline"],float(abs(base-common).max()))
        require(np.min(plus[:,:,3:]-past[:,:,3:])>=-1e-11 and
                np.min(past[:,:,3:]-base[:,:,3:])>=-1e-11, "Nested oracle")
        for key,mask in selected.items():
            for comparison,before in (("all_ratios",base),("latest_only",past)):
                diff = (plus-before)[mask]
                aggregate.append(dict(mode=mode,window=key,comparison=comparison,n=int(mask.sum()),
                                      baseline=summary(before[mask]),enhanced=summary(plus[mask]),
                                      gain=summary(diff),positive_joint_months=int((diff[:,:,2].mean(axis=1)>0).sum())))
    require(checks["same_baseline"]<1e-12 and checks["shared_price_identity"]<1e-10,"Invariance")
    report = dict(policy=ref["policy"],seed=sh.SEED,bank=receipt["kernels"],calendar=[GRID[0],GRID[-1]],
                  history_paths=ref["paths"],target_paths=len(data)*N,blocks_per_month=G,
                  tenor_days=[min(d["tenor"] for d in data),max(d["tenor"] for d in data)],
                  primary=["reference","all21","all_ratios"], comparisons=aggregate, checks=checks,
                  errors=dict(quote=fs.PLAN["errors"]["P"],basis=fs.PLAN["errors"]["B"]),
                  design="Equal date weights. As of next calendar day. Both arms have all strictly "
                         "released monthly P,Q changes plus quote log spots through that day. No M. "
                         "Add the entire ratio history or just the last ratio conditional on prior ones. "
                         "The latter is a distinct comparison. Last nine and tenor masks affect scoring only.",
                  assumptions="Nominal spot approximated by current latent log price relative to the "
                              "deterministic anchor plus separate quote error. No inflation, daily dynamics "
                              "or actual monthly deflator at quote time. Treat each next-contract ratio as "
                              "one model period. Reference B error independent. Shared B error equals "
                              "independent futures error less spot error. Matched variance keeps this "
                              "larger marginal error but removes the correlation.",
                  interpretation="Joint accuracy for simultaneous demand and cost innovation signs. "
                                 "Frozen synthetic paths, known loadings. Paired MC standard errors over "
                                 "six blocks within each month, no inference on actual releases or shocks.",
                  fitted=False,actual_prediction=False)
    return report, {"合成方向逐月.csv": dates, "合成方向配对块.csv": groups}
