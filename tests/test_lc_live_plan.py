"""Portable counterexamples and independent, offline reconstruction in positive level ratios."""

import argparse
import unittest
from datetime import date, timedelta
from itertools import product
from math import log, sqrt
from pathlib import Path
from statistics import correlation, mean

from scripts.lc_evidence import live_plan as study
from scripts.lc_evidence import live_plan_score as score
from scripts.lc_evidence import live_plan_price as prices
from scripts.lc_evidence.record import check_hashes, close, mapped, months, read, require, rows


class TestReplay(unittest.TestCase):
    def test_record(self):
        report = read(study.OUT)
        check_hashes(report, study.FILES)
        self.assertEqual((report["warm"],report["pairs"],report["pre_completed"]), (13,16,[12,27]))
        self.assertEqual(report["forecasts"], 9*report["pairs"])
        self.assertEqual(report["marks"], 4*report["pairs"])
        self.assertEqual((report["quote_warnings"], report["missing_price_legs"]), (1,0))
        groups = report["skill"]
        self.assertEqual([r["n"] for r in groups.values()], [16,11,5,13,9,4,12])
        for name, record in groups.items():
            m = record["methods"]
            self.assertEqual(set(m), set(study.PLAN["methods"]))
            self.assertAlmostEqual(record["mse_gain"], m["usual"]["rmse"]**2-m["plan"]["rmse"]**2, places=6)
            for k,b in m.items():
                self.assertEqual(record["n"], b["plan_wins"]+b["plan_losses"]+b["ties"])
                self.assertLessEqual(b["sure_wins"], b["plan_wins"])
                self.assertLessEqual(b["sure_losses"], b["plan_losses"])
                for pair in ("outer", "drop_one"):
                    self.assertLessEqual(b[pair][0], b["plan_gain"])
                    self.assertLessEqual(b["plan_gain"], b[pair][1])
                self.assertAlmostEqual(b["plan_gain"], b["mae"]-m["plan"]["mae"], places=6)
        for which, month in report["prices"].items():
            n = 15 if which=="clean_quotes" else groups[which]["n"]
            for marks in month.values():
                for contrasts in marks.values():
                    for v in contrasts.values():
                        self.assertEqual(v["n"]+v["missing"], n)
                        self.assertAlmostEqual(v["part_update"]+v["part_previous"],v["combined"], places=6)

    def test_first_announcement(self):
        # Before the March bulletin one knows February's plan, not February's Q.
        a = score.Issue("2024-01","2024-01-02",score.logged(31),score.logged(31))
        b = score.Issue("2024-02","2024-02-01",score.logged(31),score.logged(29))
        def now(prior, planned):
            c = score.Issue("2024-03","2024-03-02",score.logged(prior),score.logged(planned))
            return score.at_issue([a,b],c)
        m,x = now(29,31)
        n,y = now(58,62)
        for k in ("prior_plan","prior_q"):
            self.assertAlmostEqual(m[k].mid, n[k].mid)
            self.assertAlmostEqual(m[k].mid, log(31))
        self.assertAlmostEqual(n["pace"].mid, log(62))
        self.assertAlmostEqual(y["previous"].mid-x["previous"].mid,log(2))
        self.assertAlmostEqual(x["update"].mid, y["update"].mid)
        with self.assertRaises(ValueError):
            score.at_issue([a,b],score.Issue("2024-03",b.stamp,b.prior,b.planned))
        with self.assertRaises(ValueError):
            score.before([a,b],"2024-04")

    def test_rounding(self):
        y = score.Box(0.,-1.,1.)
        b,p = score.Box(.2,-.4,.8), score.Box(-.3,-.8,.2)
        observed = [abs(q-f)-abs(q-g) for q,f,g in product(
            [i*.1 for i in range(-10,11)],[i*.1 for i in range(-4,9)],[i*.1 for i in range(-8,3)])]
        low,high = score.gain_bounds(y,b,p)
        self.assertAlmostEqual(low,min(observed))
        self.assertAlmostEqual(high,max(observed))
        self.assertAlmostEqual(score.middle([score.logged(4),score.logged(9)]).mid,log(6))
        with self.assertRaises(ValueError):
            score.logged(4,4)

    def test_price_control(self):
        # The same constant rate over 20 pre intervals and four test intervals cancels.
        a = prices.move(1.,2.**20,2.**24,(2.**28,2.**32),4,20)
        self.assertAlmostEqual(a["net"],0.)
        self.assertAlmostEqual(a["pre_net"],0.)
        self.assertIsNone(prices.move(100,None,103,(104,105),1,20)["net"])
        self.assertIsNone(prices.move(98,101,102,(103,None),2,20)["raw"])
        self.assertIsNone(prices.coefficient([1,1],[2,3]))


def days(t):
    first = date.fromisoformat(t+"-01")
    after = (first+timedelta(days=32)).replace(day=1)
    return (after-first).days


def mid(values):
    """Geometric middle pair on a multiplicative scale, with no use of archived medians."""
    ranked = sorted(values)
    n = len(ranked)
    return sqrt(ranked[n//2]*ranked[(n-1)//2])


def source_levels(base, ledger):
    hist = base/"生产决策_20261220/Mysteel"
    a = mapped(rows(hist/"archive.csv"), "code")
    m = mapped(rows(hist/"monthly.csv"), "month")
    modern = mapped(rows(base/"真实校准_20261225/钢联交叉B/survey.csv"), "month")
    require(list(ledger)==months("2024-07","2026-11"),"Calendar")
    raw = {}
    for t,r in ledger.items():
        if t <= "2025-07":
            printed, next_issue = a[m[t]["plan_code"]], a[m[t]["actual_code"]]
            f,g = printed["reported"],next_issue["reported"]
            p,q0,y = map(float,(printed["planned_t"],printed["actual_t"],next_issue["actual_t"]))
        else:
            z = modern[t]
            f,g = z["plan_time"],z["actual_time"]
            p,y = float(z["plan_t"]),float(z["q_t"])
            q0 = list(raw.values())[-1]["q"]
            require(r["direct"] == z["strict_open_pair"],"Source tier")
        require([f,g]==[r["forecast"],r["release"]],"Source clock")
        require([q0,p,y]==[float(r[k]) for k in ("prior","planned","reported")],"Source values")
        prev_days = (date.fromisoformat(t+"-01")-timedelta(days=1)).day
        d = days(t)/prev_days
        raw[t] = dict(f=f,r=g,p=p,q=y,prior=q0,d=d,u=p/q0/d,g=y/q0/d,e=y/p)
    return raw


def independently_forecast(raw,t):
    z = raw[t]
    stamp = z["f"]
    issued = [w for w in raw.values() if w["f"] < stamp]
    past = [w for w in raw.values() if w["r"] < stamp]
    known = [w for w in raw.values() if w["r"] <= stamp]
    require(issued==known and issued[:-1]==past, "Prior label availability")
    mu,me,mg = mid(w["u"] for w in issued),mid(w["e"] for w in past),mid(w["g"] for w in past)
    he,hg = mid(w["e"] for w in known),mid(w["g"] for w in known)
    previous = issued[-1]
    pace = z["prior"]*z["d"]
    preds = dict(prior_q=past[-1]["q"]*previous["d"]*z["d"]*mg**2,
                 prior_plan=previous["p"]*me*mu*z["d"], flat=z["prior"], pace=pace, trend=pace*hg,
                 usual=pace*mu,plan=z["p"],corrected=z["p"]*he,half=sqrt(pace*mu*z["p"]))
    parts = dict(calendar=z["d"],u=z["u"],m_u=mu,m_g=mg,m_e=me,h_g=hg,h_e=he,
                 known=z["d"]*mu*me,previous=previous["e"]/me,update=z["u"]/mu,
                 combined=z["p"]/preds["prior_plan"],change=z["p"]/previous["p"],g=z["g"],e=z["e"],
                 realized=z["g"]/mu)
    return preds,{k:100*log(v) for k,v in parts.items()},len(past)


def check_errors(data, report, raw):
    parts = mapped(data["decomposition.csv"],"target")
    forecasts = {(v["target"],v["method"]):v for v in data["predictions.csv"]}
    require(len(forecasts) == len(parts)*9 == 144,"Forecast count")
    expected, signed = {}, {}
    for t,r in parts.items():
        pred,x,n = independently_forecast(raw,t)
        require([int(r[k]) for k in ("pre_n_u","pre_n_g","at_n_g")] == [n+1,n,n+1],"Labels")
        for k,v in x.items():
            close(v,float(r[k+"_mid"]))
        for m,v in pred.items():
            row = forecasts[t,m]
            close(v,float(row["forecast_t"]),2e-8)
            signed[t,m] = 100*log(v/raw[t]["q"])
            close(signed[t,m],float(row["signed_log_pp"]))
        expected[t] = x
    groups = dict(all=list(parts),first=list(parts)[:11],new=list(parts)[11:],
                  direct=list(parts)[:13],direct_clean=[m for m in list(parts)[:13] if m not in
                  {"2025-08","2026-02","2026-04","2026-06"}],
                  before_month=[m for m in parts if raw[m]["f"][:7]<m],
                  in_month=[m for m in parts if raw[m]["f"][:7]==m])
    for label, dates in groups.items():
        agg = report["skill"][label]
        require(len(dates)==agg["n"],"Group size")
        pairs = [expected[t]["update"]*expected[t]["realized"] for t in dates]
        close(agg["twice_cross"],2*mean(pairs))
        require(agg["same"]==sum(x>1e-10 for x in pairs),"Direction")
        for model,ref in agg["methods"].items():
            values = [signed[t,model] for t in dates]
            gains = [abs(signed[t,model])-abs(signed[t,"plan"]) for t in dates]
            drops = [mean(gains[:i]+gains[i+1:]) for i in range(len(dates))]
            close(mean(abs(x) for x in values),ref["mae"])
            close(mean(values),ref["bias"])
            close(sqrt(mean(x*x for x in values)),ref["rmse"])
            close(mean(gains),ref["plan_gain"])
            close(min(drops),ref["drop_one"][0])
            close(max(drops),ref["drop_one"][1])
            require(sum(a>1e-9 for a in gains)==ref["plan_wins"],"Wins")
    return groups,expected


def check_ranges(data,report,raw,groups):
    archive = mapped(data["issues.csv"],"target")
    f = {(r["target"],r["method"]):r for r in data["predictions.csv"]}
    extrema = {}
    for t in groups["all"]:
        z = raw[t]
        prior = [m for m in raw if raw[m]["f"]<z["f"]]
        prev = prior[-1]
        def endpoint(k, m, sign):
            field, error = dict(p=("planned","plan_half"),q=("reported","actual_half"),
                                prior=("prior","prior_half"))[k]
            return float(archive[m][field])+sign*float(archive[m][error])
        def bound(sign):
            mu = mid(endpoint("p",m,sign)/endpoint("prior",m,-sign)/raw[m]["d"] for m in prior)
            g = [endpoint("q",m,sign)/endpoint("prior",m,-sign)/raw[m]["d"] for m in prior]
            e = [endpoint("q",m,sign)/endpoint("p",m,-sign) for m in prior]
            base,p = endpoint("prior",t,sign),endpoint("p",t,sign)
            pace = base*z["d"]
            return dict(prior_q=endpoint("prior",prev,sign)*z["d"]*raw[prev]["d"]*mid(g[:-1])**2,
                        prior_plan=endpoint("p",prev,sign)*z["d"]*mid(e[:-1])*mu, flat=base,
                        pace=pace,trend=pace*mid(g),usual=pace*mu,plan=p,corrected=p*mid(e),
                        half=sqrt(pace*mu*p))
        ends = [bound(-1),bound(1)]
        actual = [endpoint("q",t,j) for j in (-1,1)]
        plans = [endpoint("p",t,j) for j in (-1,1)]
        for model in ends[0]:
            benchmarks = [k[model] for k in ends]
            row = f[t,model]
            close(benchmarks[0],float(row["low_t"]))
            close(benchmarks[1],float(row["high_t"]))
            # On each cell cut by y=b or y=p, the objective is affine in three logs.
            # Exhaustively evaluate vertices from the six interval boundaries.
            candidates = set(actual+plans+benchmarks)
            def valid(pair):
                return [x for x in candidates if pair[0] <= x <= pair[1]]
            gains = [100*(abs(log(y/b))-abs(log(y/p))) for y,b,p in
                     product(valid(actual),valid(benchmarks),valid(plans))] if model!="plan" else [0.]
            extrema[t,model] = (min(gains),max(gains))
            close(min(gains),float(row["gain_lo"]))
            close(max(gains),float(row["gain_hi"]))
    for label,dates in groups.items():
        for k,ref in report["skill"][label]["methods"].items():
            for j in (0,1):
                close(mean(extrema[t,k][j] for t in dates),ref["outer"][j])


def check_prices(base,data,report,raw,groups,expected):
    from tests.test_lc_emp_steel_timing import reconstruct
    contracts,dates = reconstruct(base/"真实校准_20261225")
    observations = {}
    warnings = set()
    for row in data["windows.csv"]:
        t,w,mark = row["target"],row["window"],row["mark"]
        posted = raw[t]["f"][:10]
        code = "LC"+(date.fromisoformat(t+"-01")+timedelta(days=32)).strftime("%y%m")
        before = [x for x in dates if x < posted]
        first = min(x for x in dates if x > posted)
        tenth = [x for x in dates if x.startswith(t)][9]
        start,end = (before[-1],first) if w=="around" else (first,tenth)
        h = sum(start < x <= end for x in dates)
        marks = [before[-21-h],before[-1-h],before[-1],start,end]
        cols = ("past","lead","pre","begin","end")
        require(row["contract"]==code and [row[c+"_day"] for c in cols]==marks and
                int(row["intervals"])==h,"Sessions")
        for key in marks:
            r = contracts[code][key]
            if not float(r["l"])<=float(r["s"])<=float(r["h"]):
                warnings.add(t)
        quotes = [log(float(contracts[code][k][mark[0]])) for k in marks]
        trend = (quotes[1]-quotes[0])/20
        for tag,i in (("pre",1),("raw",3)):
            delta = (quotes[i+1]-quotes[i])/h
            for k,v in ((tag,delta),("pre_net" if tag=="pre" else "net",delta-trend)):
                observed = 100*sqrt(h)*v
                close(observed,float(row[k]))
                observations[t,w,mark,k] = observed
    require(warnings=={"2025-08"} and len(observations)==256,"Endpoint coverage")
    groups["clean_quotes"] = [m for m in groups["all"] if m not in warnings]
    for label,windows in report["prices"].items():
        selected = groups[label]
        for w,marks in windows.items():
            for mark,series in marks.items():
                for k,v in series.items():
                    y = [observations[t,w,mark,k] for t in selected]
                    for c in ("combined","previous","update"):
                        x = [expected[t][c] for t in selected]
                        close(correlation(x,y),v[c])
                    require(v["same"]==sum(a*b>1e-10 for a,b in zip(x,y)), "Concordance")
                    drops = [correlation(x[:i]+x[i+1:],y[:i]+y[i+1:]) for i in range(len(y))]
                    close(min(drops),v["drop"][0])
                    close(max(drops),v["drop"][1])


def verify(base,out):
    local = read(out/"audit.json")
    check_hashes(local,study.FILES)
    require(local == read(study.OUT),"Portable and local certificates")
    data = {k:rows(out/k,h) for k,h in local["local_sha256"].items()}
    raw = source_levels(base,mapped(data["issues.csv"],"target"))
    groups,expected = check_errors(data,local,raw)
    check_ranges(data,local,raw,groups)
    check_prices(base,data,local,raw,groups,expected)
    print("Replayed 29 survey pairs including 13 warm, 144 predictions and ranges, 64 price rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",type=Path,nargs=2)
    args,rest = parser.parse_known_args()
    if args.local:
        verify(*args.local)
    else:
        unittest.main(argv=[__file__,*rest])
