"""#446. Portable invariants and authorized independent article-level replay."""
import argparse
import copy
import itertools
import math
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_survey_balance as m
from scripts.lc_evidence.record import close, mapped, read, require, rows


def one(q0, q1, i0, i1):
    g = (q1-q0)/q0
    u = (i1-i0)/q0
    c0, c1 = i0/q0, i1/q1
    a = math.log(q1)-math.log(q0)
    b = math.log(i1)-math.log(i0)
    return dict(q0=q0, q1=q1, i0=i0, i1=i1, g=g, u=u, v=g-u, x=q0*(1.+g-u),
                cover0=c0, cover1=c1, d_cover=u-c1*g, dlog_q=a, dlog_i=b, dlog_cover=b-a)


def statistics(sample):
    """Unweighted covariance from all pairwise differences, without arrays."""
    n = len(sample)
    def get(k):
        return [r[k] for r in sample]
    def cov(x, y):
        return math.fsum((x[i]-x[j])*(y[i]-y[j]) for i,j in itertools.combinations(range(n), 2))/(n*n)
    def sd(x):
        return math.sqrt(cov(x,x))
    def corr(x,y):
        return cov(x,y)/(sd(x)*sd(y))
    g, u, v, c, d, a, b, z = map(get, ("g", "u", "v", "cover1", "d_cover",
                                         "dlog_q", "dlog_i", "dlog_cover"))
    def slope(y):
        return cov(g,y)/cov(g,g)
    return dict(stock_slope=slope(u), residual_slope=slope(v), stock_corr=corr(g,u),
                residual_corr=corr(g,v), stock_relative_sd=sd(u)/sd(g), cover_mean=math.fsum(c)/n,
                cover_change=math.fsum(d)/n, cover_slope=slope(d),
                scale_slope=slope([x*y for x,y in zip(c,g)]), cover_corr=corr(g,d),
                log_cover_sd=sd(z), log_cover_corr=corr(a,z), log_stock_corr=corr(a,b))


def archive(study, version):
    """Do not consume the #321 monthly table, fitted regressions or calculated panel fields."""
    market = study/"改期与市场_20261225"
    run = study/"实据校核_20261225"
    def source(key, p, col="month"):
        return mapped(rows(p, read(m.CERT[key])["local_sha256"][p.name]), col)
    old = source("survey_extension", market/"调查扩展A/月度/articles.csv")
    late = source("survey_followup", market/"调查延续A/月度/late.csv")
    weekly = source("survey_extension", market/"调查扩展A/月度/weekly_last.csv")
    overlap = set(old).intersection(late)
    require(overlap == {"2026-02"} and
            all(old[t][k] == late[t][k] for t in overlap for k in ("stock_mysteel", "published", "source_url")),
            "Repeated article has a changed value or date")
    stock = late | old
    routes = source("emp_routes", study/"真实校准_20261225"/("工艺"+version)/"routes.csv")
    raw = study/"生产决策_20261220/Mysteel/monthly.csv"
    bulletin = mapped(rows(raw, read(m.INDEX)["private_sha256"][raw.name]), "month")
    bulletin.update(source("forecast_extension", market/"排产延续A/核验/monthly.csv"))
    dates = source("live_comovement", run/("价量分解"+version)/"changes.csv")
    labels = ["2024-07", *dates]
    require(labels == m.DATES, "Expected labels")
    levels, bounds = {}, {}
    for t in labels:
        r, b = routes[t], bulletin[t]
        a = sum(float(r[k]) for k in ("sc_t", "mica_t", "salt_t"))
        levels[t] = (a, a+float(r["recycle_t"]), float(b["actual_t"]))
        bounds[t] = float(b["actual_half_t"])
    reasons, timing = {}, [0]*7
    base = {k:{} for k in [*m.BASE, *m.P["additional"], *["smm_"+name for name in m.BASE]]}
    windows = {k:[] for k in m.GROUPS}
    expanded = {k for k in labels if bulletin[k].get("old_t")}
    for p,t in zip(labels,labels[1:]):
        r, b = dates[t], bulletin[t]
        notice, quote = b["plan_reported"][:10], r["day"]
        require(p == r["previous"] and notice <= quote and b["reported"] == r["release"], "Plan clock")
        clean, prior = not int(r["warning"]), not int(r["previous_warning"])
        i0, i1 = float(stock[p]["stock_mysteel"]), float(stock[t]["stock_mysteel"])
        if notice < quote:
            valid = [True, t < "2025-10", t >= "2025-10", clean, not expanded.intersection((p,t)), clean and prior]
            for k,v in zip(windows, valid, strict=True):
                if v:
                    windows[k].append(t)
            for j, value in enumerate((True, stock[p]["published"][:10] < quote, stock[p]["published"][:10] < notice,
                                       stock[t]["published"][:10] < quote, not clean, t in expanded,
                                       max(bounds[t], bounds[p]) > 50.)):
                timing[j] += int(value)
        reasons[t] = dict(previous=p, published=stock[t]["published"], lag_published=stock[p]["published"],
                          quote=quote, forecast=b["plan_reported"], output_release=b["reported"],
                          label=weekly.get(t,{}).get("date",""), previous_label=weekly.get(p,{}).get("date",""))
        for k,j in zip(("primary","including_recycling","steel"), range(3)):
            x,y = levels[p][j], levels[t][j]
            base[k][t] = one(x,y,i0,i1)
            if t in windows["initial"]:
                base["smm_"+k][t] = one(x,y,float(weekly[p]["stock_smm"]),float(weekly[t]["stock_smm"]))
        a, z = levels[p][2], levels[t][2]
        base["previous_in_bulletin"][t] = one(float(b["prior_t"]),z,i0,i1)
        base["original_sample"][t] = one(a,float(b.get("old_t") or z),i0,i1)
        base["printed_rate"][t] = one(z*100./(100.+float(b["actual_pct"])),z,i0,i1)
    return base, reasons, windows, bounds, timing


def compare(measured, record):
    for k,v in measured.items():
        close(v,float(record[k]),tol=1.e-10)


def bounds_test(stream, series, points, widths, notes, bands):
    """Check all displayed outer bands against shared endpoint and interior perturbations."""
    rng = np.random.default_rng(446)
    labels = sorted(set(points) | {notes[t]["previous"] for t in points})
    for key, band in bands.items():
        n = 3 if series == "primary" else 4
        width = {t: widths[t] if series=="steel" else n*(.5 if key=="display" else 5.) for t in labels}
        for j in range(12):
            signs = (rng.choice([-1.,1.], (len(labels),2)) if j<6 else rng.uniform(-1.,1., (len(labels),2)))
            perturb = {t:(x*width[t],y*.5) for t,(x,y) in zip(labels,signs,strict=True)}
            trial = []
            for t in points:
                x0,y0 = perturb[notes[t]["previous"]]
                x1,y1 = perturb[t]
                z = stream[t]
                trial.append(one(z["q0"]+x0,z["q1"]+x1,z["i0"]+y0,z["i1"]+y1))
            stats = statistics(trial)
            require(all(l<=stats[k]<=h for k,(l,h) in band.items()), "Perturbation outside enclosure")


def reconcile(study, version, report, tables):
    base, notes, windows, widths, times = archive(study,version)
    require(report["calendar"] == dict(zip(("n","lag_at_day","lag_at_notice","current_at_day","flags",
                                           "expansion","wide_touches"),times,strict=True)), "Timing")
    count = 0
    def unique(file, fields):
        entry = tables[file]
        out = {tuple(r[k] for k in fields):r for r in entry}
        require(len(entry)==report["records"][file]==len(out), "Local ledger size or duplicate")
        return out
    full = unique("balance.csv",["series","month"])
    left = unique("omissions.csv",["series","window","omit","month"])
    ends = unique("shared.csv",["window","endpoint"])
    for series, stream in base.items():
        for t, r in stream.items():
            row = full.pop((series,t))
            compare(r,row)
            require(all(row[k]==v for k,v in notes[t].items()) and
                    all(int(row[k])==int(t in selected) for k,selected in windows.items()),
                    "Clock, month or membership")
        for name, points in windows.items():
            if series.startswith("smm_"):
                if name!="initial":
                    continue
                window = report["series"][series.removeprefix("smm_")]["weekly"]
            elif series in m.BASE or name in m.MAIN:
                window = report["series"][series][name]
            else:
                continue
            rec = [stream[t] for t in points]
            values = statistics(rec)
            count += 1
            source = window.get("values",window)
            require(len(rec)==window["n"] and
                    all(abs(values[k]-source[k])<=.00005000001 for k in source if k!="n"),
                    "Pairwise scalar moments")
            if series not in m.BASE:
                continue
            bounds_test(stream,series,points,widths,notes,window["bounds"])
            require(window["nonpositive"] == sum(x["x"]<=0 for x in rec), "Flow signs")
            if series=="steel":
                for tag, sign in (("low",-1),("high",1)):
                    alt = []
                    for r,t in zip(rec,points):
                        prev = notes[t]["previous"]
                        u = r["q0"] + (sign*widths[prev] if prev==m.P["broad"] else 0.)
                        v = r["q1"] + (sign*widths[t] if t==m.P["broad"] else 0.)
                        alt.append(one(u,v,r["i0"],r["i1"]))
                    compare(statistics(alt), ends.pop((name,tag)))
            labels = set(points) | {notes[t]["previous"] for t in points}
            for mode, targets in (("change",points),("level",labels)):
                vals = []
                for dropped in targets:
                    selected = [stream[t] for t in points if dropped != t
                                and (mode=="change" or dropped!=notes[t]["previous"])]
                    stat = statistics(selected)
                    row = left.pop((series,name,mode,dropped))
                    require(len(selected)==int(row["n"]), "No re-linking of omitted months")
                    compare(stat, row)
                    vals.append(stat)
                for k in m.CHECK:
                    pair = [f(x[k] for x in vals) for f in (min,max)]
                    require(all(abs(a-b)<=.00005000001 for a,b in zip(pair,window[mode][k],strict=True)),
                            "Range of deletion results")
    require(not full and not left and not ends and count==33, "All records consumed")
    return count


def local(study,version,dest):
    r = m.validate(read(dest/"audit.json"))
    require(r == read(m.OUT), "Private and public audits differ")
    tables = {file:rows(dest/file,h) for file,h in r["local_sha256"].items()}
    n = reconcile(study,version,r,tables)
    print(version, "validated",n,"aggregates;",r["records"])


class TestSurveyBalance(unittest.TestCase):
    def setUp(self):
        self.q = np.array([50.,55.,48.,71.,53.,74.,67.,87.,72.,65.,74.,58.])
        self.h = np.array([21.,16.,18.,22.,19.,20.,26.,16.,19.,17.,20.,14.])
        self.ix = np.array([0,1,2,3,5,6,7,8,9,10])

    def test_flow_and_population(self):
        q,h = self.q,self.h
        record = m.changes(q[:-1],q[1:],h[:-1],h[1:])
        np.testing.assert_allclose(record["g"],record["u"]+record["v"])
        self.assertNotAlmostEqual(record["v"][1],record["x"][1]/record["x"][0]-1.)
        alt = statistics([one(q[i],q[i+1],h[i],h[i+1]) for i in self.ix])
        compare(alt,m.metrics(record,self.ix))
        self.assertAlmostEqual(alt["cover_slope"]+alt["scale_slope"],alt["stock_slope"])
        with self.assertRaises(ValueError):
            m.metrics(m.changes(q[:-1],q[:-1],h[:-1],h[1:]),self.ix)
        with self.assertRaises(ValueError):
            m.changes(q[:-1],q[1:],h[:-1],-h[1:])

    def test_gaps(self):
        records = {(t,k):v for t,k,v in m.exclusions(self.ix)}
        self.assertEqual(len(records),len(self.ix)+len(self.q))
        np.testing.assert_array_equal(records[("level",3)], [0,1,5,6,7,8,9,10])
        np.testing.assert_array_equal(records[("change",3)], [0,1,3,5,6,7,8,9,10])
        np.testing.assert_array_equal(records[("level",5)], [0,1,2,3,6,7,8,9,10])

    def test_rounding_encloses_signed_flow(self):
        q,h = self.q,self.h
        rnd = np.random.default_rng(446)
        caps = np.full(len(q),.075)
        caps[6] = 6.
        bounds = m.envelope(q,h,caps,.05,self.ix,6)
        for i in range(72):
            # Common draw for each level including the shared wide interval.
            z = rnd.choice([-1.,1.],size=len(q)) if i<36 else rnd.uniform(-1.,1.,size=len(q))
            qq = q+caps*z
            hh = h+.05*rnd.choice([-1.,1.],size=len(q))
            v = statistics([one(qq[j],qq[j+1],hh[j],hh[j+1]) for j in self.ix])
            for k, (lo,hi) in bounds.items():
                self.assertTrue(lo<=v[k]<=hi)
        exact = m.envelope(q,h,0.,0.,self.ix)
        original = statistics([one(q[j],q[j+1],h[j],h[j+1]) for j in self.ix])
        for k, (lo,hi) in exact.items():
            self.assertAlmostEqual(original[k],lo)
            self.assertAlmostEqual(original[k],hi)
        with self.assertRaises(ValueError):
            m.envelope(q,h,-1.,0.,self.ix)

    def test_certificate(self):
        r = m.validate(read(m.OUT))
        for s in m.BASE:
            for key in m.GROUPS:
                values = r["series"][s][key]["values"]
                if key!="early":
                    self.assertTrue(set(m.LEVELS).isdisjoint(values))
        for k,v in (("residual_slope",5.),("cover_mean",1.)):
            changed = copy.deepcopy(r)
            changed["series"]["steel"]["initial"]["values"][k]=v
            with self.assertRaises(ValueError):
                m.validate(changed)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--dest",type=Path,required=True)
    parser.add_argument("--version",choices=["A","B"],required=True)
    args = parser.parse_args()
    local(args.study,args.version,args.dest)
