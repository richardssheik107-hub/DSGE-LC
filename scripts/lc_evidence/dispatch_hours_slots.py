"""#898. Finite physical bounds on the loss of spodumene line time."""

from argparse import ArgumentParser
from calendar import monthrange
from itertools import product
from math import isfinite
from pathlib import Path
import re
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import (dispatch_industry_opening_review as opening, dispatch_native_cells as cells,
               dispatch_plan_support as old)
from .dispatch_industry_basis import canonical, seal
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT / "references/lc_evidence_dispatch_hours_slots_20261230.json"
PUBLIC = VERIFY / REG.name
DOC = ROOT / "docs/898_lc_dispatch_hours_slots.md"
TEST = ROOT / "tests/test_lc_dispatch_hours_slots.py"
FILES = list(dict.fromkeys([REG, DOC, TEST, Path(__file__).resolve(), opening.PUBLIC, opening.run.REG,
                            Path(opening.__file__), Path(opening.run.__file__),
                            Path(opening.run.case.__file__), *cells.FILES, *old.prior.forecast.FILES,
                            Path(old.orders.__file__)]))
DAYS = ("2026-01", "2025-10")
MODES = ("actual_only", "root_plan", "common_actual", "common_plan")
SUPPLY = ("enabled_book", "installed_book", "enabled_ore_free", "installed_ore_free", "installed_batch")
CLOCKS = ("monthly", "calendar_slots")
ROUTES = ("sc", "mica", "salt")
CASES = tuple(product(CLOCKS, SUPPLY, MODES))
TOL = 1e-9
COMPARE_TOL = 1e-7
BAND = .01
PARTS = 8
SLOTS = 64


def registration():
    plan = read(REG)
    require(plan["id"] == 898 and tuple(plan["dates"]) == DAYS
            and tuple(plan["clocks"]) == CLOCKS and tuple(plan["supply"]) == SUPPLY
            and tuple(plan["information"]) == MODES and plan["gate_log"] == BAND
            and plan["original_utilization_ceiling"] == .875
            and plan["pairs_per_date"] == plan["physical_children_per_pair"] == PARTS,
            "Registered physical scenarios")
    return plan


def openings(lab):
    receipt = read(opening.PUBLIC)
    opening.verify(receipt)
    runner = opening.run
    folder = runner.folder(lab)
    audit = {(day,k): digest(folder/"audit"/day/f"{k}.json")
             for day,k in product(runner.NEW + runner.OLD, range(PARTS))}
    require(canonical(list(audit.values())) == receipt["seals"]
            and digest(folder/"comparison.json") == receipt["details"]
            and receipt["paired"]["accepted"] == receipt["paired"]["pairs"] == 16,
            "Original signed quote-only directory")
    return folder, receipt["run"], audit


def _date(d):
    y,m = map(int,d.split("-"))
    yp,mp = (y,m-1) if m>1 else (y-1,12)
    return monthrange(y,m)[1],monthrange(yp,mp)[1]


def inputs(lab, ed):
    folder, stamp, audit = openings(lab)
    study = lab.parents[1]
    panel = old.prior.forecast.load(study,ed)
    cases = {}
    for day,k in product(DAYS,range(8)):
        runner = opening.run
        accepted, sha = runner.sealed(lab,day,k,stamp)
        require(sha == audit[day,k] and accepted["numerical"] and accepted["check"]["support"],
                "Allowed signed root and both collateral signs")
        t, states, controls, key, reviewing = runner.case.load(lab,day,k,ed,folder,stamp)
        require(reviewing == accepted["review"] and key["layer"] == 1 and key["sign"] == 2*k+1
                and t.s.shape == (27,) and len(states) == len(controls) == 5,
                "Quote-only root and canonical eight-child order")
        with runner.case.case.original.model.installed(t,"both"), np.errstate(all="raise", under="ignore"):
            m = t.m
            r, now = [t.allocation(states[j],controls[j]) for j in (0,1)]
            den, h0 = float(r["q"][0]), float(r["planned"][0])
            old.close(states[1][:,4],np.full(8,den))
            old.close(states[1][:,17],np.full(8,h0))
            if ed=="A":
                raw = cells.extract(t,states,controls,1)
                own, toll, batch, ore, free = (raw[i] for i in ("own","toll","batch","floor","free_floor"))
                w = old.orders._forecast(m.p,r["consumption"][:,1],now["consumption"][:,1],
                                         r["planned"],now["q"])[0]
            else:
                toll = np.column_stack([now["toll_"+key] for key in ROUTES])
                own = np.column_stack([now["q_"+key] for key in ROUTES]) - toll
                batch = (1-m.e)*states[1][:,19] + m.e*((1-m.late)*now["c"]+m.late*states[1][:,5])/m.loss
                ff, oo = [], []
                for j in range(1,5):
                    z = now if j==1 else t.allocation(states[j],controls[j])
                    ff.append(z["inv"].reshape(8,-1).min(1)/m.loss**(j-1))
                    oo.append(((1+z["raw_end"])*m.feed0).reshape(8,-1,2).min(1))
                ore, free = np.min(oo,axis=0),np.min(ff,axis=0)
                w = np.exp(-m.p.gamma[1]*np.log(now["consumption"][:,1]))
                w /= w.sum()
            a = np.column_stack([now["a_"+i] for i in ROUTES])
            K = states[1][:,6]+states[1][:,9:11]@m.p.ramp_weights
            require(m.usable==.875 and (a<=K[:,None]+TOL).all() and (w>0).all() and (ore>0).all(),
                    "Same natural stock, activity, and line cap")
            old.close(own.sum(1)+toll.sum(1),now["q"])
            old.close(batch,now["batch_new"])
            old.close((w*now["q"]).sum(),h0,1e-8)
            old.close(m.tau*batch,toll.sum(1))
            old.close(now["gate_out"],now["picked"]+now["ds"])
            old.close(now["plant_stock"],m.loss*r["plant_stock"]+now["q"]-now["gate_out"])
            absolute = dict(own=own,toll=toll,batch=batch,ore=ore,free=free,
                            q=now["q"],h0=h0,active=a,installed=K[:,None]*np.ones_like(a))
            info = {k:np.asarray(v)/den for k,v in absolute.items()}
            origin = folder/day/f"pair{k}"/"trial.json"
            info.update(w=w, other=m.usable*m.other, reserved=m.usable*m.ded*m.mix,
                        sha=read(origin)["sha"], den=den)
        i = panel["dates"].index(day)
        p0,h,q,dp,dh,dq = (float(panel["production"][key][i])
                           for key in ("q0","h","q1","q0_half","h_half","q1_half"))
        require(min(p0-dp,h-dh,q-dq)>0 and min(dp,dh,dq)>=0,"Original display boxes")
        info["units"] = {
            "invbase":[p0/(p0+dp),p0/(p0-dp)],
            "q":[(q-dq)/p0*np.exp(-BAND),(q+dq)/p0*np.exp(BAND)],
            "h":[(h-dh)/p0*np.exp(-BAND),(h+dh)/p0*np.exp(BAND)],
        }
        clocks = panel["clock"][day]
        info["clocks"] = {k:str(clocks[k]) for k in ("previous_quote","score_day","plan_printed",
                                                   "plan_public","realized_printed","realized_public","opening_stock_public")}
        require(clocks["plan_printed"]>clocks["previous_quote"],"No announcement at the opening quote")
        info["days"] = _date(day)
        cases[day,k] = info
        if k == PARTS-1:
            print(ed,day,"signed openings",flush=True)
    return cases


def specification(info, s, mode, supply, clock):
    d, prev = info["days"]
    factor = d/prev if clock=="calendar_slots" else 1.
    a = (info["installed"] if supply.startswith("installed") else
         np.minimum(info["active"]*factor,info["installed"]))
    co, ct = [a*info[key] for key in ("other","reserved")]
    affected = np.ones(8) if mode.startswith("common") else np.eye(8)[s]
    fixed = info["toll"]
    batch = np.maximum(info["batch"],fixed.sum(1))
    lower = batch if supply=="installed_batch" else np.maximum(batch,info["q"]-info["free"])
    ore = None if "ore_free" in supply or supply=="installed_batch" else info["own"][:,:2]+info["ore"]
    plan = "original" if mode=="root_plan" else "reported" if mode=="common_plan" else None
    return co,ct,affected,fixed,lower,ore,plan


def lp(info, s, spec):
    """A: a single LP in inverse observation scale, lost time, and 24 outputs."""
    co,ct,affected,toll,low,ore,plan = spec
    n = 26
    inverse, lost = np.eye(n)[:2]
    y = np.eye(n)[2:].reshape(8,3,n)
    q = y.sum(1)
    toll_total = toll.sum(1)
    w = info["w"]
    limits = info["units"]
    rows,rhs = [], []

    def add(mat, b):
        block = np.atleast_2d(mat)
        rows.extend(block)
        rhs.extend(np.broadcast_to(b,(len(block),)))

    multiplier = affected[:,None] * np.array([[1.,0.,0.]])
    add((y+(co*multiplier)[...,None]*lost).reshape(-1,n),co.ravel())
    add(((ct*multiplier)[...,None]*lost).reshape(-1,n),(ct-toll).ravel())
    if ore is not None:
        add(y[:,:2].reshape(-1,n),ore.ravel())
    add(-q,toll_total-low)
    lo,hi = limits["q"]
    add(lo*inverse-q[s],toll_total[s])
    add(q[s]-hi*inverse,-toll_total[s])
    if plan=="reported":
        lo,hi = limits["h"]
        add(lo*inverse-w@q,w@toll_total)
        add(w@q-hi*inverse,-w@toll_total)
    elif plan=="original":
        add(-w@q,w@toll_total-info["h0"])
        add(w@q,info["h0"]-w@toll_total)
    a,b = np.asarray(rows),np.asarray(rhs)
    bounds = [tuple(limits["invbase"]),(0.,1.)]+[(0.,None)]*24
    with catch_warnings():
        filterwarnings("ignore",message="Unrecognized options detected.*threads.*",category=OptimizeWarning)
        r=linprog(-lost,A_ub=a,b_ub=b,bounds=bounds,method="highs-ds",
                  options={"threads":1,"primal_feasibility_tolerance":1e-10,
                           "dual_feasibility_tolerance":1e-10})
    if r.status==2:
        return dict(d=None)
    require(r.success and r.status==0,"LP failure")
    return certificate(a,b,bounds,-lost,r)


def certificate(a,b,bounds,c,r):
    x = r.x
    y, pl, pu = r.ineqlin.marginals,r.lower.marginals,r.upper.marginals
    val = float(y@b+pl@np.array([l for l,_ in bounds]))
    val += sum(m*u for m,(_,u) in zip(pu,bounds,strict=True) if u is not None)
    gap = abs(float(c@x)-val)
    primal = max(0.,float(np.max(a@x-b)),
                 max(l-v for v,(l,_) in zip(x,bounds,strict=True)),
                 max(v-u for v,(_,u) in zip(x,bounds,strict=True) if u is not None))
    dual = max(float(np.max(np.abs(a.T@y+pl+pu-c))),float(y.max()),float((-pl).max()),float(pu.max()))
    require(max(gap,primal,dual)<=TOL,"Certified finite physical maximum")
    return dict(d=float(x[1]), primal=primal, dual=dual, gap=gap, witness=x.tolist(),
                y=y.tolist(), lower=pl.tolist(), upper=pu.tolist())


def eliminate(info,s,spec,d):
    """B: exact scalar projection at a fixed d, with one common printed base."""
    co,ct,affected,toll,low,ore,plan = spec
    scale = 1-d*affected
    roof = co.copy()
    roof[:,0] *= scale
    if ore is not None:
        roof[:,:2] = np.minimum(roof[:,:2],ore)
    if np.any(ct[:,0]*scale < toll[:,0]-TOL) or np.any(ct[:,1:] < toll[:,1:]-TOL):
        return False
    high = roof.sum(1)+toll.sum(1)
    if np.any(high < low-TOL):
        return False
    w = info["w"]
    unit = info["units"]
    lo,hi = unit["invbase"]
    ql,qu = unit["q"]
    # Each pair represents an affine function of the normalized inverse common base.
    qlo = [(low[s],0.),(0.,ql)]
    qhi = [(high[s],0.),(0.,qu)]
    left, right = list(qlo),list(qhi)
    pairs = []
    if plan:
        rlo, rhi = w@low-w[s]*low[s], w@high-w[s]*high[s]
        plower = [(rlo+w[s]*a,w[s]*b) for a,b in qlo]
        pupper = [(rhi+w[s]*a,w[s]*b) for a,b in qhi]
        if plan=="original":
            planlo,planhi = (info["h0"],0.),(info["h0"],0.)
        else:
            hl,hu = unit["h"]
            planlo,planhi = (0.,hl),(0.,hu)
        pairs += [(p,planhi) for p in plower]+[(planlo,p) for p in pupper]
    pairs += list(product(left,right))
    for (a,b),(c,e) in pairs:
        coeff, rhs = b-e,c-a
        if abs(coeff)<=1e-12:
            if rhs < -TOL:
                return False
        elif coeff>0:
            hi=min(hi,(rhs+TOL)/coeff)
        else:
            lo=max(lo,(rhs+TOL)/coeff)
    return lo<=hi+TOL


def project(info,s,spec):
    """Independent monotone bisection, with rejected side retained."""
    if not eliminate(info,s,spec,0.):
        return dict(d=None)
    if eliminate(info,s,spec,1.):
        return dict(d=1., outside=None)
    a,b=0.,1.
    for _ in range(34):
        mid=(a+b)/2
        if eliminate(info,s,spec,mid):
            a=mid
        else:
            b=mid
    return dict(d=a, outside=b)


def analyze(cases, edition):
    result={}
    for (day,k),info in cases.items():
        result[day,k] = {}
        for clock,supply,mode in product(CLOCKS,SUPPLY,MODES):
            slots = []
            for s in range(8):
                spec = specification(info,s,mode,supply,clock)
                z = (lp if edition=="A" else project)(info,s,spec)
                if z["d"] is not None:
                    co,ct,affected,toll,low,ore,plan = spec
                    f=affected>0
                    toll_bound = float(np.min(1-toll[f,0]/ct[f,0]))
                    z["toll_boundary"] = toll_bound
                    z["toll_binds"] = abs(z["d"]-toll_bound)<=1e-7
                slots.append(z)
            result[day,k][clock,supply,mode]=slots
        if k == PARTS-1:
            print(edition,day,"physical bounds",flush=True)
    return result


def serialize(data):
    if isinstance(data,np.ndarray):
        return data.tolist()
    if isinstance(data,np.generic):
        return data.item()
    if isinstance(data,dict):
        return {"|".join(map(str,k)) if isinstance(k,tuple) else k:serialize(v) for k,v in data.items()}
    if isinstance(data,(list,tuple)):
        return [serialize(v) for v in data]
    return data


def compare(a,b):
    max_diff=max_input=peak=0.
    count=0
    require(a["edition"]=="A" and b["edition"]=="B","Both signed edition results")
    require(set(a["inputs"]) == set(b["inputs"]) == set(a["fits"]) == set(b["fits"])
            == {f"{d}|{k}" for d,k in product(DAYS,range(PARTS))}, "All roots")
    for case,x in a["inputs"].items():
        y=b["inputs"][case]
        for key in x:
            if key in ("sha","clocks","days","units"):
                require(x[key]==y[key],key)
            else:
                max_input=max(max_input,float(np.max(np.abs(np.asarray(x[key])-np.asarray(y[key])))))
        require(set(a["fits"][case]) == set(b["fits"][case])
                == {"|".join(z) for z in CASES}, "All registered scenarios")
        for cell,rows in a["fits"][case].items():
            require(len(rows) == PARTS, "No missing innovation address")
            for rx,ry in zip(rows,b["fits"][case][cell],strict=True):
                dx,dy=rx["d"],ry["d"]
                require((dx is None)==(dy is None),"A/B feasibility disagrees")
                count+=1
                if dx is not None:
                    max_diff=max(max_diff,abs(dx-dy))
                    require(rx["toll_binds"] == ry["toll_binds"], "Common limiting face")
                    peak=max(peak,rx["primal"],rx["dual"],rx["gap"])
    require(max_diff<=COMPARE_TOL and max_input<=1e-10 and peak<=TOL,"Independent bound agreement")
    summary={}
    for day in DAYS:
        summary[day]={}
        for c,s,m in product(CLOCKS,SUPPLY,MODES):
            k="|".join((c,s,m))
            z=[r for i in range(8) for r in a["fits"][f"{day}|{i}"][k]]
            d=[r["d"] for r in z if r["d"] is not None]
            summary[day][k]=dict(physical=len(d), empty=len(z)-len(d),
                                 minima=float(min(d)) if d else None,
                                 median=float(np.median(d)) if d else None,
                                 optimistic=float(max(d)) if d else None,
                                 toll_binding=sum(int(r.get("toll_binds",False)) for r in z),
                                 by_parent=[max(
                                     (r["d"] for r in z[j:j+8] if r["d"] is not None),
                                     default=None) for j in range(0,len(z),8)])
        for c,m in product(CLOCKS,MODES):
            p=summary[day]
            def n(s):
                return p["|".join((c,s,m))]["physical"]
            require(n(SUPPLY[0])<=min(n(SUPPLY[1]),n(SUPPLY[2]))
                    <=max(n(SUPPLY[1]),n(SUPPLY[2]))<=n(SUPPLY[3])<=n(SUPPLY[4]),
                    "Nested physical relaxations")
    return dict(agreement=dict(checked=count,max_d_difference=max_diff,max_input=max_input,peak=peak),
                results=summary)




def prior_receipts(private, plan):
    names = {"registration":"登记.json", "receipt":"摘要.json", "implementation":"slots.py",
             "A":"A.json", "B":"B.json"}
    require(set(plan["prior"]) == set(names)
            and all(digest(private/name) == plan["prior"][k] for k,name in names.items()),
            "Original private registration, replay and aggregate fingerprints")
    prior = read(private/names["receipt"])
    require(prior["sha256"] == {name:plan["prior"][key] for key,name in names.items() if key != "receipt"}
            and prior["agreement"]["checked"] == len(DAYS)*len(CASES)*SLOTS,
            "Original private signature covers both editions")


def audit_prior(current, archived):
    """Check every signed old row for the same address, feasibility and cap."""
    require(current["edition"] == archived["edition"]
            and current["fits"].keys() == archived["fits"].keys()
            and current["inputs"].keys() == archived["inputs"].keys(), "Matched private replay")
    for case, cases in current["fits"].items():
        x,y = (v["inputs"][case] for v in (current,archived))
        require(set(x) == set(y)-{"measure"}, "Same signed input fields")
        for k,value in x.items():
            if k in ("sha","days","clocks","units"):
                require(value == y[k], "Same archive and time convention")
            else:
                require(np.allclose(value,y[k],rtol=0,atol=1e-10), "Same physical input")
        baseline = archived["fits"][case]
        require(cases.keys() == baseline.keys(), "Same scenarios")
        for name, rows in cases.items():
            for a,b in zip(rows,baseline[name],strict=True):
                require((a["d"] is None) == (b["d"] is None), "Same empty address")
                if a["d"] is not None:
                    require(abs(a["d"]-b["d"]) <= COMPARE_TOL and a["toll_binds"] == b["toll_binds"],
                            "Same physical maximum and binding toll face")


def report(checked):
    """Project the private address census down to public scalars."""
    windows = {}
    for day, scenarios in checked["results"].items():
        windows[day] = {}
        for key,row in scenarios.items():
            bounds = [row[k] for k in ("minima","median","optimistic")]
            if bounds[0] is not None:
                bounds = [round(100*x,5) for x in bounds]
            else:
                bounds = None
            windows[day][key] = dict(physical=row["physical"], empty=row["empty"],
                                     loss_percent=bounds, toll_binding=row["toll_binding"])
    return dict(agreement=checked["agreement"], windows=windows)


def verify(result):
    spec = registration()
    require(set(result) == {"id","sha256_lf","prior","replay","editions","aggregate","aggregate_sha256"}
            and result["id"] == 898 and result["sha256_lf"] == fingerprints(FILES)
            and result["prior"] == spec["prior"] and result["editions"] == 2
            and set(result["replay"]) == {"A","B"}
            and all(re.fullmatch("[0-9a-f]{64}",x) for key in ("prior","replay") for x in result[key].values()),
            "Portable signatures")
    a = result["aggregate"]
    require(set(a) == {"agreement","windows"} and result["aggregate_sha256"] == canonical(a)
            and set(a["windows"]) == set(DAYS), "Aggregate-only portable schema")
    ok = a["agreement"]
    require(set(ok) == {"checked","max_d_difference","max_input","peak"}
            and ok["checked"] == len(DAYS)*len(CASES)*SLOTS
            and 0 <= ok["max_d_difference"] <= COMPARE_TOL and 0 <= ok["max_input"] <= 1e-10
            and 0 <= ok["peak"] <= TOL, "Independent numerical agreement")
    for day, scenarios in a["windows"].items():
        require(set(scenarios) == {"|".join(k) for k in CASES}, "All registered case summaries")
        for z in scenarios.values():
            require(set(z) == {"physical","empty","loss_percent","toll_binding"}
                    and all(type(z[k]) is int for k in ("physical","empty","toll_binding"))
                    and z["physical"]+z["empty"] == SLOTS and 0 <= z["toll_binding"] <= z["physical"],
                    "Physical address totals")
            r = z["loss_percent"]
            if z["physical"]:
                require(r is not None and len(r) == 3 and all(isfinite(u) for u in r)
                        and 0 <= r[0] <= r[1] <= r[2] <= 100, "Loss percent range")
            else:
                require(r is None, "An empty scenario is not a zero loss cap")
        for clock,mode in product(CLOCKS,MODES):
            support = [scenarios["|".join((clock,supply,mode))] for supply in SUPPLY]
            for i,j in ((0,1),(0,2),(1,3),(2,3),(3,4)):
                lo,hi = support[i],support[j]
                require(lo["physical"] <= hi["physical"]
                        and (not lo["physical"] or lo["loss_percent"][-1] <= hi["loss_percent"][-1]),
                        "Relaxing material and capacity cannot lower the best physical bound")
        for clock,supply in product(CLOCKS,SUPPLY):
            for lo,hi in (("root_plan","actual_only"),("common_actual","actual_only"),
                          ("common_plan","common_actual")):
                a1,a2 = (scenarios["|".join((clock,supply,m))] for m in (lo,hi))
                require(a1["physical"] <= a2["physical"]
                        and (not a1["physical"] or a1["loss_percent"][-1] <= a2["loss_percent"][-1]),
                        "Each added plan or common loss restriction narrows support")
    return ok


def replay(lab):
    spec = registration()
    signature = fingerprints(FILES)
    lab = Path(lab).resolve()
    private = (lab/"结构续验_20261230"/"工位界").resolve()
    require(not private.is_relative_to(ROOT) and private.is_relative_to(lab), "Private material outside worktree")
    prior_receipts(private,spec)
    blocks, local_hashes = [], {}
    for edition in "AB":
        levels = inputs(lab,edition)
        detail = serialize(dict(edition=edition,inputs=levels,fits=analyze(levels,edition)))
        audit_prior(detail,read(private/f"{edition}.json"))
        local = private/f"发布复验{edition}.json"
        seal(local,detail)
        local_hashes[edition] = digest(local)
        blocks.append(detail)
    checked = compare(*blocks)
    agg = report(checked)
    require(fingerprints(FILES) == signature, "Stable publication sources")
    packed = dict(id=898, sha256_lf=signature, prior=spec["prior"], replay=local_hashes,
                  editions=2, aggregate=agg, aggregate_sha256=canonical(agg))
    verify(packed)
    return packed


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab",type=Path)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    require(args.lab or not args.publish, "Publication requires the authorized A/B replay")
    result = replay(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        seal(PUBLIC,result)


if __name__=="__main__":
    main()
