"""#298. Portable algebra plus --local DAY OUT PDFium and interval checks."""
import itertools
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

from scripts.lc_evidence import sc_switch as s
from scripts.lc_evidence.record import (check_hashes, close, digest, mapped, months,
                                        read, require, rows)


def same(got, expected):
    require(len(got) == len(expected), "Vector length")
    for x, y in zip(got, expected, strict=True):
        close(x, y)


class Switch(unittest.TestCase):
    def test_public(self):
        j = read(s.OUT)
        check_hashes(j, s.FILES)
        self.assertEqual(j["plan"], s.PLAN)
        self.assertEqual(set(j["local_sha256"]), {"bars.csv", "checks.csv"})
        scope = j["scope"]
        self.assertEqual(list(scope["months"].values()), [34, 34, 35])
        self.assertEqual(scope["matched"], 25)
        self.assertLess(scope["max_abs_sum_t"], .5)
        self.assertLess(scope["max_abs_chart_table_t"], .28)
        self.assertTrue(all(max(row.values()) < 1e-8 for row in scope["common_max_abs_t"].values()))
        self.assertEqual([a["overlap"] for a in scope["articles"]], [False, False, True])
        self.assertEqual(j["ratios"], dict(yongshan=17/20, tianqi=13/15, meishan=53/60))
        self.assertEqual([c["pt"] for c in j["cases"]], [.12, .5])
        for c in j["cases"]:
            self.assertEqual(c["direct_conflicts"], months("2024-02", "2024-12"))
            self.assertEqual(c["joint_conflicts"], months("2024-06", "2024-12"))
            a, b, e, l = (c["windows"][k] for k in ("route", "shift", "early", "late"))
            self.assertEqual([a["n"], b["n"], e["n"], l["n"]], [10, 10, 5, 5])
            self.assertLess(a["smelt_common"][0], 0)
            self.assertGreater(a["smelt_common"][1], 0)
            self.assertLess(e["smelt_common"][1], 0)
            self.assertGreater(l["smelt_common"][0], 0)
            self.assertGreater(b["smelt_common"][0], 0)
            self.assertGreater(e["other_sites_h_over_old_floor"], .015)
            self.assertGreater(a["site_forward_over_increment_floor"], .06)
            self.assertNotIn("site_forward_over_increment_floor", b)
            for r in [a, b, e, l]:
                self.assertLess(r["ratio_only_net_c_share"][0], 0)
                self.assertGreater(r["ratio_only_net_c_share"][1], 1)
                self.assertLess(r["full_witness_max_old_h_share"], 1)
                self.assertEqual(r["site_and_aggregate_witness_pairs"], r["n"])
                self.assertLess(r["zero_other_oh_net_share"][1], .25)
                self.assertGreater(r["required_other_oh_over_old"]["0.5"][0], .11)

    def test_named_site(self):
        # Two lines, five months. Lower bound by inclusion/exclusion on the
        # assigned-time fractions in 2024 and 2025. No required 2026 output.
        a = (F(54950) - 35000)/2500
        b = F(37450)*12/26500-7
        j = read(s.OUT)["site"]
        close(j["old_h_min_t"], a*2500)
        close(j["new_c_min_t"], b*26500/12)
        close(j["matched_forward_min_c_t"], (a+b-10)*26500/12)
        close(j["oh_decline_min_t"], (a+b-10)*2500)
        for x, y in itertools.product("HCI", repeat=2):
            floor = int(x == "H")+int(y == "C")-1
            self.assertLessEqual(floor, int(x+y == "HC")-int(x+y == "CH"))
            self.assertLessEqual(floor, int(x == "H")-int(y == "H"))

    def test_signed_remainders(self):
        # Enumerate positive/negative changes, both directions and different
        # LC/OH yields. Enforce no restriction on the sign of the remainder.
        l, u = F(17, 20), F(53, 60)
        for h0, h1, a, b in itertools.product(range(1, 6), range(1, 6), (l, u), (l, u)):
            values = []
            for f, rev in itertools.product(range(h0+1), range(h1+1)):
                r = h1-h0+f-rev
                x = f*a-rev*b
                self.assertLessEqual(l*h0-u*h1+l*r, x)
                self.assertLessEqual(x, u*h0-l*h1+l*r)
                values.append(x)
                z = s.endpoints((10, h0), (12, h1), l, u, [x/2])
                self.assertLessEqual(z["required_other_oh_over_old"][str(x/2)], F(r, h0))
            self.assertEqual(min(values), -b*h1)
            self.assertEqual(max(values), a*h0)


def paths(day, table):
    import pypdfium2 as pdf
    from pypdfium2 import raw

    count = 0
    docs = read(s.DD)["public_files"]
    for key, stop in zip(["EA20261107", "EA20261128", "EA20261221"],
                         ["2026-10", "2026-10", "2026-11"], strict=True):
        f = day/"同源口径A/原件"/docs[key]["name"]
        require(digest(f) == docs[key]["sha256"], key)
        dates = months("2024-01", stop)
        with pdf.PdfDocument(f) as doc:
            page = doc[11]
            obj = [o.get_bounds() for o in page.get_objects() if o.type == raw.FPDF_PAGEOBJ_PATH]
            for col, x, y, unit in (("total", 524, 305, 40000), ("smelt", 231, 113, 40000),
                                    ("caustic", 524, 113, 6000)):
                frames = [a for a in obj if abs(a[0]-x) < .5 and 189 < a[2]-a[0] < 191]
                top, = [a for a in frames if 50 < a[3]-a[1] < 90 and 80 < a[3]-y < 85]
                zero, = [a for a in frames if 0 < a[3]-a[1] < 1 and abs(a[3]-y) < 1]
                base = (zero[1]+zero[3])/2
                fac = unit/(top[3]-zero[3])
                for i, t in enumerate(dates):
                    center = top[0]+(top[2]-top[0])*(i+.5)/len(dates)
                    bar, = [z for z in obj if abs(z[0]+z[2]-2*center) < .01
                            and z[2]-z[0] < 2 and abs(z[1]-base) < .01]
                    row = table[key, t]
                    close(float(row[col+"_scale"]), fac, .0002)
                    close(float(row[col]), (bar[3]-bar[1])*fac, .03)
                    count += 1
    require(count == 309 and len(table) == 103, "All dates and panels")


def private_window(summary, dates, obs, chart, qty):
    old = [f"{int(t[:4])-1}{t[4:]}" for t in dates]
    pair = list(zip(old, dates, strict=True))
    require(len(pair) == summary["n"], "Pair count")

    def pair_sum(col):
        return [[sum(obs[t][k] for t in ms) for k in col] for ms in (old, dates)]

    c, h = pair_sum(["c0", "c1"]), pair_sum(["h0", "h1"])
    corners = list(itertools.product(*c, *h))
    low, high = 17/20, 53/60
    for name, fun in [
            ("capacity_oh_growth", lambda a, b, x, y: [y/x-1]),
            ("exposure_only_net_c_share", lambda a, b, x, y: [-a/(b-a), b/(b-a)]),
            ("ratio_only_net_c_share", lambda a, b, x, y: [-high*y/(b-a), high*x/(b-a)]),
            ("zero_other_oh_net_share", lambda a, b, x, y: [(i*x-j*y)/(b-a)
                                                           for i, j in itertools.product([low, high], repeat=2)])]:
        vals = [value for args in corners for value in fun(*args)]
        same(summary[name], (min(vals), max(vals)))
    for target in [.5, 1.]:
        # Invert the maximal transfer, filling old OH first and minimizing
        # the returned carbonate service at the reverse conversion margin.
        required = [(y-(high*x-target*(b-a))/low)/x for a, b, x, y in corners]
        same(summary["required_other_oh_over_old"][str(target)], (min(required), max(required)))
    for name, key in (("smelt_direct", "smelt"), ("smelt_common", "joint")):
        rng = pair_sum([key+"_low", key+"_high"])
        vals = [b/a-1 for a, b in itertools.product(*rng)]
        same(summary[name], (min(vals), max(vals)))
    q0, q1 = (sum(qty[t] for t in ms) for ms in (old, dates))
    close(summary["balance_growth"], q1/q0-1)
    vals = [(b-a)/(q1-q0+d) for a, b in itertools.product(*pair_sum(["caustic_low", "caustic_high"]))
            for d in (len(old), -len(old))]
    same(summary["caustic_delta_over_total"], (min(vals), max(vals)))
    for field in ("smelt", "caustic"):
        total = [sum(float(chart[t][field]) for t in ms) for ms in (old, dates)]
        close(summary[field+"_chart_growth"], total[1]/total[0]-1)
    require(summary["smelt_up"] == sum(float(chart[x]["smelt"]) < float(chart[y]["smelt"])
                                       for x, y in pair), "Smelting sign")
    for k, i, j in [("capacity_oh_up", "h1", "h0"), ("capacity_oh_down", "h0", "h1")]:
        require(summary[k] == sum((obs[y][j]-obs[x][i])*(1 if j == "h0" else -1) > 0
                                  for x, y in pair), k)
    if "2025-08" in dates:
        close(summary["site_forward_over_increment_floor"], (19950*high+37450-17*26500/12)/(c[1][1]-c[0][0]))
        if dates[-1] == "2025-12":
            close(summary["other_sites_h_over_old_floor"], (h[1][0]-h[0][1]+19950+37450/high-17*2500)/h[0][1])
    witness = []
    for x, y in pair:
        n = 2 if x < "2024-11" else 1
        left, right = obs[x], obs[y]
        require(right["c0"] > high*left["h1"] and left["c0"] > high*right["h1"], "Exposure")
        for a, b in itertools.product([left["c0"], left["c1"]], [right["c0"], right["c1"]]):
            witness.append((b-a)/high/left["h0"])
            for target in (0, .5, 1):
                f = (1-target)*n*2500+target*(b-a)/high
                rev = f-target*(b-a)/high
                require(n*2500 <= f <= left["h0"] and -.00001 <= rev <= right["h0"], "Witness H")
                require(a-(2-n)*26500/12 >= high*rev and b-(2-n)*26500/12 >= high*f, "Witness C")
    close(summary["full_witness_max_old_h_share"], max(witness))


def local(day, out):
    j = read(out/"audit.json")
    require(j == read(s.OUT), "Private/public certificate")
    check_hashes(j, s.FILES)
    for meta in read(s.REF)["documents"].values():
        f = day/"转产A/raw"/meta["file"]
        require(f.stat().st_size == meta["size"] and digest(f) == meta["sha256"], f)
        src = "".join(f.read_text("utf8").split())
        require(all(a in src for a in meta["anchors"]), "Article text")
    r = rows(out/"bars.csv", j["local_sha256"]["bars.csv"])
    paths(day, {(d["issue"], d["month"]): d for d in r})
    tbl = mapped([d for d in r if d["issue"] == "EA20261128"], "month")
    q = rows(day/"精矿A/核验B/monthly.csv", read(s.FEED)["local_sha256"]["monthly.csv"])
    qty = {d["month"]: float(d["hydroxide_supply"]) for d in q}
    cap = mapped(rows(day/"同源口径A/核验/monthly.csv", read(s.DEN)["local_sha256"]["monthly.csv"]), "month")
    require(len(qty) == 25 and len(cap) == 29, "Common dates")
    close(j["scope"]["max_abs_chart_table_t"], max(abs(float(t["total"])-qty[t["month"]])
                                                   for t in r if t["month"] in qty))
    close(j["scope"]["max_abs_sum_t"], max(abs(float(t["total"])-float(t["smelt"])-float(t["caustic"]))
                                           for t in r))
    for meta, res in zip(read(s.REF)["web_precision"], j["scope"]["articles"], strict=True):
        ds = months(meta["start"], meta["end"])
        gap = abs(sum(qty[t] for t in ds)-meta["tonnes"])
        require(res["overlap"] == (gap <= 500+len(ds)/2), "Web cross-check")
    checks = rows(out/"checks.csv", j["local_sha256"]["checks.csv"])
    require(len(checks) == 58, "All rows")
    for case, suffix in zip(j["cases"], ("", "_wide"), strict=True):
        pt = case["pt"]
        obs = mapped([v for v in checks if float(v["pt"]) == pt], "month")
        require(list(obs) == list(cap), "Monthly coverage")
        for t, rep in obs.items():
            v = {k: float(x) for k, x in rep.items() if k != "month" and x}
            obs[t] = v
            row = cap[t]
            for i, key in enumerate(("low", "high")):
                close(v["c"+str(i)], float(row["sc_"+key+suffix]))
                close(v["h"+str(i)], float(row["hydroxide_"+key+suffix]))
                close(v["rate_"+key], v["h"+str(i)]*(float(row["hydroxide_rate"])+i-.5)/100)
                for col in ("smelt", "caustic"):
                    close(v[col+"_"+key], float(tbl[t][col])+(4*i-2)*pt*float(tbl[t][col+"_scale"]))
            if t in qty:
                close(v["balance"], qty[t])
                close(v["joint_low"], max(v["smelt_low"], qty[t]-v["caustic_high"]-.5))
                close(v["joint_high"], min(v["smelt_high"], qty[t]-v["caustic_low"]+.5))
            else:
                require(rep["joint_ok"] == rep["balance"] == rep["joint_low"] == rep["joint_high"] == "", t)
            for k, field in (("direct", "smelt"), ("joint", "joint")):
                if k+"_ok" in v:
                    ok = max(v[field+"_low"], v["rate_low"]) <= min(v[field+"_high"], v["rate_high"])
                    require(ok == v[k+"_ok"] == (t not in case[k+"_conflicts"]), (k, t))
        for name, interval in j["plan"]["windows"].items():
            private_window(case["windows"][name], months(*interval), obs, tbl, qty)
    print("309 bars, 25 balance rows, 58 interval rows, 8 paired windows verified")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--local"]:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
