"""Check #364 from workbook columns, older joint observations and exact ratio arithmetic."""

import argparse
import unittest
from datetime import date, timedelta
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path

from scripts.lc_evidence import live_cover as s
from scripts.lc_evidence.record import VERIFY, check_hashes, close, digest, mapped, months, read, require, rows


class TestCover(unittest.TestCase):
    def test_certified_windows(self):
        v = read(s.OUT)
        check_hashes(v,s.FILES)
        self.assertEqual([v[k]["weeks"] for k in ("pre","check")],[47,71])
        self.assertEqual([v["pre"]["covers"][k]["n"] for k in s.SCALES],[11,11,9])
        self.assertEqual(v["pre"]["covers"]["balance"]["n"],10)
        self.assertEqual(v["pre"]["day_checks"]["common_labels"],34)
        self.assertEqual(v["pre"]["day_checks"]["common"]+v["check"]["day_checks"]["common"],66)
        self.assertEqual(v["separate_chart"]["months"],3)
        for tag in ("pre","check"):
            for k,r in v[tag]["covers"].items():
                self.assertLessEqual(r["span"][0],r["median"])
                self.assertGreaterEqual(r["span"][1],r["median"])
                if k in ("primary","total"):
                    self.assertLessEqual(r["edition_min"],r["median"])
                    self.assertGreaterEqual(r["edition_max"],r["median"])

    def test_fixed_scale(self):
        self.assertEqual([s.scale(k) for k in s.SCALES],[.440137,.377863,.30])
        with self.assertRaises(ValueError):
            s.scale("check")
        with self.assertRaises(ValueError):
            s.scale("free_share")

    def test_calendar(self):
        cols = s.month_groups([dict(date=d) for d in ("2023-12-29","2024-01-25")])
        self.assertNotIn("2023-12-28",[v["date"] for v in cols["2023-12"]])
        self.assertEqual(s.ndays("2024-02"),29)
        with self.assertRaises(ValueError):
            s.month_groups([dict(date="2023-11-03")]*2)
        # Median of monthly ratios can differ from ratio of levels or aggregates.
        a,b = [100,100,200],[50,100,200]
        y = s.summarize([x/z for x,z in zip(a,b)])
        self.assertEqual(y["median"],1.)
        self.assertNotEqual(y["median"],sum(a)/sum(b))

    def test_common_denominator(self):
        stock = dict(date="2024-04-25",smelter_t=100,downstream_t=200,other_t=10)
        days = dict(date=stock["date"],up_days=10,down_days=20,other_days=1)
        self.assertTrue(s.compatible(stock,days))
        self.assertFalse(s.compatible(stock,dict(days,other_days=2)))
        with self.assertRaises(ValueError):
            s.compatible(stock,dict(days,date="2024-04-24"))


def central(v):
    v = sorted(v)
    return (v[(len(v)-1)//2]+v[len(v)//2])/2


def workbook(book):
    import openpyxl
    require(digest(book)==read(s.BOOK)["source_workbook_sha256"],"Source workbook")
    wb = openpyxl.load_workbook(book,read_only=True,data_only=True)
    try:
        def extract(sheet,start,key,positions):
            records = {}
            for r in wb[sheet].iter_rows(min_row=start,max_col=max(positions)+1,values_only=True):
                if isinstance(r[key],date):
                    label = r[key].strftime("%Y-%m-%d")
                    if "2023-06"<=label[:7]<="2025-09":
                        require(label not in records,"Duplicate date")
                        records[label] = [F(str(r[j])) for j in positions]
            return records
        table = "SMM碳酸锂周度产量库存&天数"
        labels = next(wb[table].iter_rows(max_col=41,values_only=True))
        require(labels[1:4]==("下游碳酸锂库存(吨)","冶炼厂碳酸锂库存(吨)","其他碳酸锂库存(吨)")
                and labels[38]=="分环节库存天数：下游(天)", "Layer labels")
        stocks = extract(table,3,0,[1,2,3,4])
        days = extract(table,3,36,[38,37,39])
        cathodes = extract("SMM月度新能源金属材料产量",6,1,[4,5,6,7,12,13,14,15,18])
        trade = extract("中国碳酸锂进出口数据",4,1,[5,2])
    finally:
        wb.close()
    require([len(v) for v in (stocks,days,cathodes,trade)]==[118,109,28,27],"Raw workbook cells")
    return stocks,days,{d[:7]:z for d,z in cathodes.items()},{d[:7]:z for d,z in trade.items()}


def independent_months(home,data,book):
    stocks,days,mat,trade = workbook(book)
    joint_hash = read(VERIFY/"lc_evidence_equation_map_20261219.json")["summary"]["private_panels"]["联合观察.csv"]
    joint = mapped(rows(home/"第一阶段交付_20261217/联合观察.csv",joint_hash),"month")
    extra = mapped(rows(home/"补采_贸易分国别/数据表/月度贸易对照.csv"),"month")
    factors = read(s.TECH)["SMM_MET_direct"]
    variants = read(s.audit("usage"))["direct_LC_ranges"]
    keys = ("LFP","LCO","ordinary","LMO")
    cases = {"survey":[factors[k] for k in keys], "issuer_low":[variants[k][0] for k in keys],
             "issuer_high":[variants[k][1] for k in keys]}
    last = None
    series = {}
    for z in data["coverage.csv"]:
        m = z["month"]
        end = max(k for k in stocks if k.startswith(m))
        down,up,other,chain = stocks[end]
        require(end==z["label"] and [down,up,other,chain]==[F(z[k]) for k in
                ("downstream_t","smelter_t","other_t","chain_t")],"Layer and last week")
        a,b,c,output,lfp,lco,n3,n5,lmo = mat[m]
        r = joint[m]
        primary = sum(F(r[k]) for k in ("sc_t","mica_t","salt_t"))
        total = F(r["paired_t"])
        require(primary+F(r["recycle_t"])==total,"Recycling identity in period")
        if m<="2024-04":
            require([a,b,c,output]==[F(r[k]) for k in ("salt_t","mica_t","sc_t","paired_t")],
                    "Pre-window original workbook vs paired survey")
        if m not in trade:
            require(m=="2025-09" and z["trade_source"]=="SMM_20251020_rounded_t","Trade supplement")
            incoming,outgoing = F(extra[m]["supplement_M_t"]),F(extra[m]["supplement_X_t"])
        else:
            incoming,outgoing = trade[m]
        available = output+incoming-outgoing
        flows = dict(primary=primary,total=total,availability=available)
        if last is not None:
            flows["balance"] = available-(chain-last)
        else:
            require(not z["balance"],"No invented opening stocks")
        last = chain
        for key,coeffs in cases.items():
            flows[key] = sum(x*F(str(q)) for x,q in zip((lfp,lco,n3+n5,lmo),coeffs,strict=True))
        result = {k:down/v for k,v in flows.items()}
        if m>="2023-08":
            tag = max(k for k in days if k.startswith(m))
            first = date.fromisoformat(m+"-01")
            width = ((first+timedelta(days=32)).replace(day=1)-first).days
            result["days"] = days[tag][0]/width
            require(z["days_label"]==tag,"Independent date block")
        for k,x in result.items():
            close(float(z[k]),float(x))
        series[m] = result
    require(list(series)==months("2023-06","2025-09"),"No panel gaps")
    for z in data["days.csv"]:
        t = z["date"]
        if t not in stocks:
            require(not z["common"] and not z["wide"] and z["same"]=="0","No date shift")
            continue
        # Pairwise non-disjoint intervals on a line imply common intersection.
        def possible(pad):
            return all((x-F(1,2))*(dy-pad)<=(y+F(1,2))*(dx+pad)
                       for x,dx in zip(stocks[t][:3],days[t]) for y,dy in zip(stocks[t][:3],days[t]))
        require(possible(F(1,20))==bool(int(z["common"])) and possible(F(1,2))==bool(int(z["wide"])),
                "Independent interval check")
    return series


def check_context(base,data,report):
    chart = rows(base/"改期与市场_20261225/后期核验A/weekly_interval.csv")
    strict = {v["period"]:v for v in rows(base/"真实校准_20261225/钢联需求B/use.csv")
              if v["grade"]=="body" and v["posted"][:10]==v["path_day"] and int(v["days_after_end"])>0}
    require(sorted(strict)==["2025-12","2026-01","2026-02"],"Different source monthly checks")
    ends = mapped(data["chart.csv"],"month")
    ratios = {}
    for m,z in strict.items():
        row = max((r for r in chart if r["date"].startswith(m)),key=lambda r:r["date"])
        require(ends[m]["label"]==row["date"] and ends[m]["posted"]==z["posted"],"Chart week")
        ratios[m] = [F(row["downstream_"+b])/F(z["use_t"]) for b in ("lo","hi")]
    bounds = [fn(100*central(r[i] for r in ratios.values()))/100 for i,fn in enumerate((floor,ceil))]
    require(bounds==report["separate_chart"]["median_outer"],"Chart interval summary")


def local(base,book,out):
    v = read(s.OUT)
    check_hashes(v,s.FILES)
    require(read(out/"audit.json")==v,"Aggregate record")
    data = {k:rows(out/k,h) for k,h in v["local_sha256"].items()}
    raw = independent_months(base/"第一阶段_产业依据与方程检验/研究复核",data,book)
    anchors = mapped(data["anchors.csv"],"scale")
    for tag in ("pre","check"):
        for k,published in v[tag]["covers"].items():
            values = [obs[k] for m,obs in raw.items() if k in obs and (m<"2024-05")== (tag=="pre")]
            pool = [central(values[:i]+values[i+1:]) for i in range(len(values))]
            require(round(float(central(values)),4)==published["median"] and
                    [round(float(f(pool)),4) for f in (min,max)]==published["omit"],"Medians and deletions")
            if k in anchors and tag=="pre":
                x = float(central(values))
                close(x,float(anchors[k]["months"]),1.e-12)
                require(round(x,6)==s.scale(k),"Frozen six-digit scale")
    check_context(base,data,v)
    print("Workbook, 28 months, 109 days labels, three separate chart bounds and frozen scales verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",type=Path,nargs=3)
    args,rest = parser.parse_known_args()
    if args.local:
        local(*args.local)
    else:
        unittest.main(argv=[__file__,*rest])
