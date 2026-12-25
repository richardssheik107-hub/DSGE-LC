"""Denominator, risk-adjusted Euler and historical reconstruction tests for #368."""

import argparse
from datetime import date, timedelta
from itertools import product
import math
from pathlib import Path
from statistics import median
import unittest

from scripts.lc_evidence import live_rent as r
from scripts.lc_evidence.record import (ROOT, check_hashes, close, digest, mapped,
                                        months, read, require, rows)


class TestRent(unittest.TestCase):
    def test_records(self):
        v = read(r.OUT)
        check_hashes(v,r.FILES)
        self.assertEqual(digest(r.src.REG,True),read(r.EXTRA)["parent_lf"])
        self.assertEqual(v["prices"],53*17)
        self.assertEqual(v["thresholds"],53*16*2*3)
        self.assertEqual(v["levels"],170)
        self.assertEqual(v["clock"]["different_terminal"],2)
        for k,d in v["cases"].items():
            self.assertEqual(d["price"]["n"],17)
            for clock in ("before","end"):
                m = d[clock]
                self.assertEqual(m["n"],16)
                self.assertGreaterEqual(m["no_room"],m["nonpositive"])
                for j in ("1","4"):
                    self.assertLessEqual(m[j]["zero_floor_draw"],m[j]["draw"])
                    self.assertLessEqual(m[j]["zero_floor_no_room"],m[j]["no_room"])
                    self.assertEqual(m[j]["draw_possible"]+m[j]["no_room"],m[j]["draw"])
                    self.assertLessEqual(d["overlap"][clock]["every_eta_count"],m[j]["draw"])
        self.assertEqual(v["grid"]["combinations"],40)

    def test_sdf_weighted_change(self):
        # A two-branch economy with M=(.78,1.14). Expected change under this kernel
        # differs from the ordinary mean, while P_next satisfies the D futures FOC.
        masses = [.5,.5]
        sdf,prices,changes = [.78,1.14],[1.2,.8],[-.09,.06]
        pricing = [q*m for q,m in zip(masses,sdf)]
        b = sum(pricing)
        pbar,qbar,spot = .9,2.3,1.05
        future = sum(x*y for x,y in zip(pricing,prices))/b
        s,x,kappa_alpha = .3,.07,.01
        z = sum(x*y for x,y in zip(pricing,changes))/b
        self.assertNotAlmostEqual(z,sum(changes)/2)
        for eta in (1,4):
            step = r.boundary(s,x,spot/pbar,future/spot,b,eta,kappa_alpha)
            K = eta*pbar/qbar
            rent = spot+K*x*qbar-sum(a*(p+K*qbar*d) for a,p,d in zip(pricing,prices,changes))
            self.assertAlmostEqual(rent,eta*pbar*b*(step["cap"]-z))
            self.assertEqual(z<step["cap"],rent>0)

    def test_physical_bound_and_receipts(self):
        self.assertFalse(r.boundary(1,0,1,1,1,0,.01)["possible"])
        # Positive service alone would work, but implied receipts would be nonpositive.
        self.assertFalse(r.boundary(1,-.5,1,.999,1,0,.01)["possible"])
        self.assertFalse(r.boundary(.1,-.2,1,1.,1,1,.01)["possible"])
        self.assertTrue(r.boundary(.4,.04,1,1.01,1,1,.01)["possible"])
        with self.assertRaises(ValueError):
            r.boundary(.1,.1,1,1.,1,1,.01)

    def test_currency(self):
        # Deterministic inflation only: the financing term is invariant, not the normalized SDF.
        b_nom,h_nom = .998,1.02
        for pi in (.97,1.,1.03):
            self.assertAlmostEqual(1-(pi*b_nom)*(h_nom/pi),1-b_nom*h_nom)
        obs = dict(tenth_n=30,annual3=.03,annual12=.035,prior3=.02)
        self.assertAlmostEqual(r.discount(obs,"3M","tenth",.99),365/(365+30*.03))


def raw_yields():
    root = ROOT/"data/public_downloads"
    out = {}
    for item in read(r.src.GOV)["raw_checks"]:
        path = root/item["raw_file"]
        if path.stem not in ("mof_2024","mof_2025"):
            continue
        require(digest(path)==item["sha256"]==item["previous_sha256"],"Raw MOF archive")
        for row in read(path)["heList"]:
            d = row["workTime"]
            require(d not in out,"Duplicate curve day")
            out[d] = (float(row["threeMonth"]),float(row["oneYear"]))
    require(out,"Yield files required")
    return out


def direct_market(base,data):
    from tests.test_lc_emp_steel_timing import reconstruct
    from scripts.lc_evidence import live_split_audit
    from scripts.lc_evidence.record import intake
    raw,calendar = reconstruct(base/"真实校准_20261225")
    levels = live_split_audit.reconstruct(base)
    weeks = intake(base/"第一阶段_产业依据与方程检验/研究复核","lc_inventory.csv")
    y = raw_yields()
    cpi = sorted((z["month"],z["release_date"],float(z["rate_pct"])) for z in rows(r.src.NBS)
                 if z["series"]=="CPI" and z["measure"]=="mom")
    values = {m:math.prod(1+p/100 for t,_,p in cpi if "2020-01"<t<=m) for m,_,_ in cpi}
    core = [z for z in rows(ROOT/"data/recovered/core_monthly_panel_2020-01_2025-09.csv")
            if "2023-06"<=z["month"]<"2024-05"]
    qbar = median(sum(float(z["lc_output_"+k+"_t"]) for k in ("spodumene","lepidolite","brine")) for z in core)
    pbar = median(float(z["lc_spot_cny_t"])/values[z["month"]] for z in core)
    for v in data["levels.csv"]:
        t,d = v["month"],v["date"]
        w = next(z for z in levels[int(v["rank"])] if z["month"]==t)
        require(w["day"]==d and w["code1"]==v["code"],"Quote date")
        following = (date.fromisoformat(t+"-01")+timedelta(days=32)).isoformat()[:7]
        expiry = [k for k in calendar if k.startswith(following)][9]
        last = max(raw[v["code"]])
        require(v["terminal"]==last and v["tenth"]==expiry,"Contract calendar")
        for label in ("tenth","terminal"):
            require(int(v[label+"_n"])==(date.fromisoformat(v[label])-date.fromisoformat(d)).days,
                    "Calendar days")
        last_cpi = max(k for k,stamp,_ in cpi if stamp<d)
        require(v["prior_index"]==last_cpi, "Lagged CPI")
        prior = max(g for g in y if g<d)
        prev = max((z for z in weeks if z["date"]<d),key=lambda z:z["date"])
        require(prev["date"]==v["before"] and v["end"]==w["label"] and v["prior_day"]==prior,"Survey clocks")
        for k,num in dict(qbar=qbar,pbar=pbar,annual3=y[d][0]/100,annual12=y[d][1]/100,prior3=y[prior][0]/100,
                          prior_cpi=values[last_cpi],end_cpi=values[t],before_stock=float(prev["downstream_t"]),
                          end_stock=w["D"],spot=w["spot"],wind=w["wind"],close1=w["close1"],
                          settle1=w["settle1"]).items():
            close(float(v[k]),num)


def independent_replay(data,cert):
    # Rebuild dimensional costs using only fixed model scales and dated levels.
    from scripts.lc_evidence import live_buffer
    anchors = {k:live_buffer.Buffer(0,k,1) for k in ("primary","total","days")}
    for k,model in anchors.items():
        close(model.kappa,cert["calibration"]["kappa"][k])
        close(model.p.alpha_s,cert["calibration"]["alpha"])
        close(model.p.beta,cert["calibration"]["beta"])
    tape = {(int(v["rank"]),v["month"]):v for v in data["levels.csv"]}
    prior = months("2024-05","2025-09")
    rates = {}
    bounds = {}
    singles = read(r.src.REG)["single_changes"]
    for v in data["discount.csv"]:
        label,t = v["case"],v["month"]
        key = label,t
        if label.startswith("combo"):
            i,mark,spot = label[5:].split("_")
            rank = int(i)
        else:
            rank = 10
            mark,spot = singles.get(label,{}).get("quote","close1"),singles.get(label,{}).get("spot","spot")
        z = tape[rank,t]
        days = int(z["terminal_n" if label=="terminal" else "tenth_n"])
        rate = float(z["annual12" if label=="year" else "prior3" if label=="previous" else "annual3"])
        gross = 1+days*rate/365
        if label=="effective":
            gross = math.exp(days*math.log1p(rate)/365)
        if label=="zero":
            gross = 1.
        if label=="model":
            gross = 1/anchors["primary"].p.beta
        unit = float(z["end_cpi" if label=="calendar" else "prior_cpi"])
        p,f = float(z[spot])/unit,float(z[mark])/unit
        close(1/gross,float(v["discount"]))
        close(f/p,float(v["ratio"]))
        close((p-f/gross)/p,float(v["zero_service"]))
        close((f-p)*365/(p*days),float(v["required_simple_rate"]))
        rates[key] = p,f,gross,rank
    for v in data["bounds.csv"]:
        label,t,c,eta = v["case"],v["month"],v["clock"],int(v["eta"])
        p,f,gross,rank = rates[label,t]
        current = tape[rank,t]
        previous = tape[rank,prior[prior.index(t)-1]]
        own = .5 if label=="half_stock" else 1
        stock = own*float(current[c+"_stock"])
        change = stock-own*float(previous[c+"_stock"])
        qbar,pbar = [float(current[k]) for k in ("qbar","pbar")]
        m = anchors[label if label in ("total","days") else "primary"]
        min_use = max(0,-change)
        service = m.kappa*p*min_use/(m.p.alpha_s*stock)
        if eta:
            # Evaluate in dated monetary units. Solve for the next increment by
            # linearly interpolating the dollar margin at two trial stock changes.
            def surplus(step):
                K = eta*pbar/qbar
                return p+K*change-(f+K*step)/gross
            slope = (surplus(qbar)-surplus(0.))/qbar
            cap = (service-surplus(0.))/slope
            close(cap/qbar,float(v["cap"]),1.e-7)
            close(-surplus(0.)/slope/qbar,float(v["cap0"]),1.e-7)
            close(max(0,-cap/stock),float(v["draw_fraction"]),1.e-7)
            possible = surplus(-stock)>service
            draw = surplus(0.)<=service
        else:
            used = (p-f/gross)*m.p.alpha_s*stock/(p*m.kappa)
            close(used/qbar,float(v["implied_use"]),1.e-6)
            possible = used>min_use
            draw = False
        require(possible==bool(int(v["possible"])),"Independent stock boundary")
        bounds[label,c,t,eta] = dict(possible=possible,draw=draw,change=change,
                                      end_margin=p-f/gross-service,resource=(change+stock/gross)*pbar/qbar)
    require(len(bounds)==5088 and len(rates)==901,"All scenarios")
    for case,group in cert["cases"].items():
        no_rent = sum(p<=f/g for (name,_),(p,f,g,_) in rates.items() if name==case)
        require(no_rent==group["price"]["nonpositive"],"Price condition")
        for c in ("before","end"):
            sample = [bounds[case,c,t,0] for t in prior[1:]]
            require(group[c]["no_room"]==sum(not x["possible"] for x in sample),"Tight zero cost")
            check = group["overlap"][c]
            if all(d["resource"]>0 for d in sample):
                close(max(-z["end_margin"]/z["resource"] for z in sample),check["eta_strictly_above"])
            for e in (1,4):
                test = [bounds[case,c,t,e] for t in prior[1:]]
                require(sum(x["draw"] for x in test)==group[c][str(e)]["draw"] and
                        sum(not x["possible"] for x in test)==group[c][str(e)]["no_room"],
                        "Positive cost counts")
                joint = sum(not x["possible"] and y["draw"] for x,y in zip(sample,test))
                require(joint==check["zero_and_"+("one" if e==1 else "four")],"Cross-count")
        for e in (1,4):
            count = sum(bounds[case,"before",t,e]["draw"] and bounds[case,"end",t,e]["draw"] for t in prior[1:])
            require(count==group["overlap"]["same_month"][str(e)],"Date overlap")


def verify(base,out):
    v = read(out/"audit.json")
    check_hashes(v,r.FILES)
    require(v==read(r.OUT),"Local and portable record")
    data = {k:rows(out/k,h) for k,h in v["local_sha256"].items()}
    direct_market(base,data)
    independent_replay(data,v)
    print("Reconstructed 170 levels, 901 discounts, 5088 stock conditions and overlap counts.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",nargs=2,type=Path)
    args,rest = parser.parse_known_args()
    if args.local:
        verify(*args.local)
    else:
        unittest.main(argv=[__file__,*rest])
