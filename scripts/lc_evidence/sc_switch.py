"""#298. Domestic carbonate / hydroxide product reassignment, in capacity-months.

No conversion of production to capacity. The two conditional checks deliberately
use different assumptions. Neither imposes a fixed national common front end.
"""
import argparse
from pathlib import Path

from .record import (ROOT, VERIFY, digest, finish, fingerprints, mapped, months,
                     private_directory, read, require, rows, write_json)

REF = ROOT / "references/lc_evidence_sc_switch_20261225.json"
OUT = VERIFY / REF.name
LINE, FEED, DEN = [VERIFY / f"lc_evidence_sc_{k}_20261225.json"
                   for k in ("lines", "feed", "denominator")]
ACT = VERIFY / "lc_evidence_plant_actuals_20261223.json"
LD, DD = (ROOT / "references" / f.name for f in (LINE, DEN))
FILES = [Path(__file__).resolve(), REF, LINE, LD, ACT, FEED, DEN, DD]
PLAN = {
    "windows": {"route": ["2025-08", "2026-05"], "shift": ["2025-09", "2026-06"],
                "early": ["2025-08", "2025-12"], "late": ["2026-01", "2026-05"]},
    "unit": "physical tonnes per product, t/month summed over paired months",
    "points": [0.12, 0.5], "tonne": 0.5, "pp": 0.5, "targets": [0.5, 1.0],
    "production": "Smelting and causticizing separately. Optional common total at printed precision.",
    "capacity": "SC carbonate residual and hydroxide smelting capacity, no effective utilization identity.",
    "sensitivity": "Illustrative min/max design ratios of three examples only. No national estimate.",
    "site": "Meishan 2024 vs 2025 Aug-Dec only. Two lines assigned once, idle allowed. Common survey inclusion conditional.",
    "fit": False,
}


def chart(path, spec, meta, key):
    import pdfplumber

    require(digest(path) == meta["sha256"] and path.stat().st_size == meta["bytes"], key)
    dates = months("2024-01", meta["end"])
    data = {t: dict(issue=key, month=t) for t in dates}
    with pdfplumber.open(path, pages=[spec["page"]]) as pdf:
        page, = pdf.pages
        text = page.extract_text()
        require(text.count("数据源：SMM") == 3, "Chart attribution")
        for k, title, x, y, scale, count in spec["panels"]:
            require(title in text, title)
            grid = [rect for rect in page.rects if x < rect["x0"] < x+55
                    and y < rect["top"] < y+102 and 188 < rect["width"] < 191
                    and rect["height"] < 1]
            require(len(grid) == count, (k, "grid"))
            left, right = grid[0]["x0"], grid[0]["x1"]
            axis = sorted((r["top"]+r["bottom"])/2 for r in grid)
            ticks = ["".join(c["text"] for c in page.chars
                             if left-40 < c["x0"] < left and z-6 < c["top"] < z+4)
                     for z in axis]
            require(ticks == [f"{n*scale//(count-1):,}" for n in reversed(range(count))], ticks)
            labels = "".join(c["text"] for c in page.chars
                             if x < c["x0"] < x+249 and y+98 < c["top"] < y+130)
            require(labels == "".join(dates[::2]), (key, k, labels))
            step = scale/(axis[-1]-axis[0])
            found = set()
            for rect in page.rects:
                if not (left < rect["x0"] < rect["x1"] < right
                        and rect["non_stroking_color"] == (.31, .506, .741)
                        and abs(rect["bottom"]-axis[-1]) < .002):
                    continue
                # The neighbouring plot contains clipped off-axis objects.
                pos = ((rect["x0"]+rect["x1"])/2-left)*len(dates)/(right-left)-.5
                j = round(pos)
                if abs(j-pos) >= .001:
                    continue
                require(0 <= j < len(dates) and j not in found, "Duplicate or invalid centre")
                found.add(j)
                data[dates[j]][k] = rect["height"]*step
                data[dates[j]][k+"_scale"] = step
            require(len(found) == len(dates), (key, k, len(found)))
    return data


def inputs(day):
    from bs4 import BeautifulSoup

    ref = read(REF)
    require((ROOT / ref["charts"]["catalogue"]).resolve() == DD, "PDF catalogue")
    for key, m in ref["documents"].items():
        f = day / "转产A/raw" / m["file"]
        require(digest(f) == m["sha256"] and f.stat().st_size == m["size"], key)
        text = "".join(BeautifulSoup(f.read_text("utf8"), "html.parser").get_text().split())
        require(all("".join(a.split()) in text for a in [m["issued"], m["title"], *m["anchors"]]), key)
    for cert, inp in ((DEN, DD), (LINE, LD), (LINE, ACT)):
        require(read(cert)["sha256_lf"][inp.relative_to(ROOT).as_posix()] == digest(inp, True), inp)
    den = read(DEN)
    spec = ref["charts"]
    require(den["plan"]["point"] == PLAN["points"] and spec["ids"] == den["plan"]["issues"]
            and spec["primary"] == den["plan"]["primary_source"], "Inconsistent vintages")
    docs = read(DD)["public_files"]
    charts = {k: chart(day / "同源口径A/原件" / docs[k]["name"], spec, docs[k], k)
              for k in spec["ids"]}
    cap = mapped(rows(day / "同源口径A/核验/monthly.csv", den["local_sha256"]["monthly.csv"]), "month")
    bal = mapped(rows(day / "精矿A/核验B/monthly.csv", read(FEED)["local_sha256"]["monthly.csv"]), "month")
    require(list(cap) == months("2024-02", "2026-06") and list(bal) == months("2024-06", "2026-06"),
            "Coverage")
    return charts, cap, {t: float(v["hydroxide_supply"]) for t, v in bal.items()}


def readback(charts, bal):
    ref = read(REF)
    p = charts[ref["charts"]["primary"]]
    err = max(abs(v["total"]-v["smelt"]-v["caustic"]) for d in charts.values() for v in d.values())
    gap = max(abs(d[t]["total"]-q) for d in charts.values() for t, q in bal.items())
    require(err < 1 and gap <= PLAN["tonne"], "Check hydroxide chart alignment")
    diff = {k: {col: max(abs(row[col]-d[t][col]) for t, row in p.items())
                for col in ("smelt", "caustic", "total")} for k, d in charts.items() if d is not p}
    checks = []
    for m in ref["web_precision"]:
        vs = [bal[t] for t in months(m["start"], m["end"])]
        checks.append(dict(source=m["key"], months=len(vs),
                           overlap=abs(sum(vs)-m["tonnes"]) <= m["half_tonnes"]+len(vs)*PLAN["tonne"]))
    h1 = sum(p[t]["smelt"] for t in months("2026-01", "2026-06"))
    h0 = sum(p[t]["smelt"] for t in months("2025-01", "2025-06"))
    return dict(months={k: len(d) for k, d in charts.items()}, max_abs_sum_t=err, matched=len(bal),
                max_abs_chart_table_t=gap, common_max_abs_t=diff, articles=checks,
                first_half_2026_smelt_chart_growth=h1/h0-1)


def observation(t, v, cap, bal, pt, suffix):
    u = float(cap["hydroxide_rate"])
    lo = float(cap["hydroxide_low"+suffix])
    hi = float(cap["hydroxide_high"+suffix])
    low = lo*(u-PLAN["pp"])/100
    high = hi*(u+PLAN["pp"])/100
    m, k = v["smelt"], v["caustic"]
    e, s = (2*pt*v[c+"_scale"] for c in ("smelt", "caustic"))
    adj_l = adj_h = common = ""
    if t in bal:
        # Only if the table includes exactly the two plotted components.
        adj_l = max(m-e, bal[t]-PLAN["tonne"]-k-s)
        adj_h = min(m+e, bal[t]+PLAN["tonne"]-k+s)
        require(adj_l <= adj_h, (t, "Common total impossible"))
        common = int(adj_h >= low and adj_l <= high)
    return dict(month=t, pt=pt, c0=float(cap["sc_low"+suffix]), c1=float(cap["sc_high"+suffix]),
                h0=lo, h1=hi, rate_low=low, rate_high=high,
                smelt_low=m-e, smelt_high=m+e, caustic_low=k-s, caustic_high=k+s,
                balance=bal.get(t, ""), joint_low=adj_l, joint_high=adj_h, joint_ok=common,
                direct_ok=int(m+e >= low and m-e <= high))


def examples():
    facts = read(LD)["facts"]
    ys = read(ACT)["summary"]["yongshan"]["rate_from_2025_t_per_year"]
    tq, th = facts["tq"], facts["th"]
    return dict(yongshan=ys["LC"]/ys["OH"], tianqi=tq["design_lc_tpy"]/tq["design_oh_tpy"],
                meishan=2*th["line_design_lc_tpy"]/th["design_oh_tpy"])


def site():
    # Count the same two lines only, five Aug-Dec comparisons. A partition into
    # hydroxide, carbonate and idle time permits different idle shares per year.
    th = read(LD)["facts"]["th"]
    require(th["line_months"] == ["2024-11", "2025-08"], "Commissioning schedule")
    old, new = th["reported"]
    e = th["round_t"]
    c, h = th["line_design_lc_tpy"]/12, th["design_oh_tpy"]/24
    w = c/h
    h_old = old["oh_cap"]-e-14*h   # both OH in Jan-Jul at most
    c_new = new["lc_cap"]-e-7*c   # one LC in Jan-Jul at most
    require(0 < h_old <= 10*h and 0 < c_new <= 10*c, "Assignment assumptions")
    # Intersection across paired slots. Even after reverse movements, the
    # overlap minus the old-LC/new-OH reverse is at least this same amount.
    floor = w*h_old+c_new-10*c
    return dict(old_h_min_t=h_old, new_c_min_t=c_new, matched_forward_min_c_t=floor,
                oh_decline_min_t=floor/w, conditional_on_survey=True)


def endpoints(a, b, l, u, targets):
    """Totals for one box corner, conditional two-way design-ratio scenarios."""
    c0, h0 = a
    c1, h1 = b
    dc = c1-c0
    require(dc > 0 and l > 0 and u >= l, "Positive increment and comparable services required")
    return dict(oh_growth=h1/h0-1,
                required_other_oh_over_old={str(t): (h1+t*dc/l)/h0-u/l for t in targets})


def witness(before, after, data, u):
    """Existence in the aggregate relaxation plus one feasible site calendar.

    Keep both Meishan assignments on LC after 2025 through June 2026 just in
    this construction. No observation for 2026 is implied. Allow all other
    firms to switch at u and absorb residual changes. Linear interpolation
    then also preserves feasibility for any intermediate target share.
    """
    th = read(LD)["facts"]["th"]
    h = th["design_oh_tpy"]/24
    c = th["line_design_lc_tpy"]/12
    require(abs(u*h-c) < 1e-8, "Witness design")
    for x, y in zip(before, after, strict=True):
        old, new = data[x], data[y]
        f = sum(x < t <= y for t in th["line_months"])*h
        require(y >= max(th["line_months"]) and old["c0"] >= 2*c and new["c0"] >= 2*c,
                "Meishan and offsetting reverse assignment")
        require(min(old["h0"], new["h0"]) >= f, "Match the site in both directions")
        require(new["c0"]-old["c1"] >= u*f and new["c1"]-old["c0"] <= u*old["h0"],
                "All net growth may be assigned forward in this relaxation")
        require(u*old["h1"] < new["c0"] and u*new["h1"] < old["c0"],
                "Product-side exposure ceiling binds in the relaxed extrema")
    return len(after)


def window(v, data, span, l, u, site_info):
    after = months(*span)
    before = [str(int(t[:4])-1)+t[4:] for t in after]
    pairs = list(zip(before, after, strict=True))

    def sums(col):
        return [sum(data[m][col] for m in dates) for dates in (before, after)]

    def growth(col):
        p, q = [sum(v[m][col] for m in dates) for dates in (before, after)]
        return q/p-1

    def limits(col):
        a0, b0 = sums(col+"_low")
        a1, b1 = sums(col+"_high")
        return [b0/a1-1, b1/a0-1]

    c0, c1 = sums("c0"), sums("c1")   # lower and upper bins; within each: old, new
    h0, h1 = sums("h0"), sums("h1")
    chg = (c0[1]-c1[0], c1[1]-c0[0])
    worst = max((data[y]["c1"]-data[x]["c0"])/data[x]["h0"] for x, y in pairs)
    require(all(data[y]["c0"] > data[x]["c1"] for x, y in pairs) and worst < u,
            "Forward-only zero/full interpolation requires a per-pair witness")
    lo = endpoints((c1[0], h1[0]), (c0[1], h0[1]), l, u, PLAN["targets"])
    hi = endpoints((c0[0], h0[0]), (c1[1], h1[1]), l, u, PLAN["targets"])
    # The maximal numerator can be negative; use both denominator corners.
    cap = max((u*h1[0]-l*h0[1])/d for d in chg)
    floor = min((l*h0[0]-u*h1[1])/d for d in chg)
    q0, q1 = sums("balance")
    k0, k1 = sums("caustic_low"), sums("caustic_high")
    eps = 2*len(pairs)*PLAN["tonne"]
    require(abs(q1-q0) > eps, "Total OH change cannot straddle zero for this ratio")
    shares = [num/den for num in (k0[1]-k1[0], k1[1]-k0[0])
              for den in (q1-q0-eps, q1-q0+eps)]
    out = dict(n=len(pairs), balance_growth=q1/q0-1, smelt_chart_growth=growth("smelt"),
               caustic_chart_growth=growth("caustic"), smelt_direct=limits("smelt"),
               smelt_common=limits("joint"), caustic_delta_over_total=[min(shares), max(shares)],
               smelt_up=sum(v[y]["smelt"] > v[x]["smelt"] for x, y in pairs),
               capacity_oh_up=sum(data[y]["h0"] > data[x]["h1"] for x, y in pairs),
               capacity_oh_down=sum(data[y]["h1"] < data[x]["h0"] for x, y in pairs),
               capacity_oh_growth=[lo["oh_growth"], hi["oh_growth"]],
               exposure_only_net_c_share=[-c1[0]/chg[0], 1+c1[0]/chg[0]],
               ratio_only_net_c_share=[-u*h1[1]/chg[0], u*h1[0]/chg[0]],
               site_and_aggregate_witness_pairs=witness(before, after, data, u),
               full_witness_max_old_h_share=worst/u, zero_other_oh_net_share=[floor, cap],
               required_other_oh_over_old={k: [lo["required_other_oh_over_old"][k],
                                              hi["required_other_oh_over_old"][k]]
                                           for k in lo["required_other_oh_over_old"]})
    if set(months("2025-08", "2025-12")) <= set(after):
        out["site_forward_over_increment_floor"] = site_info["matched_forward_min_c_t"]/chg[1]
    if after == months("2025-08", "2025-12"):
        out["other_sites_h_over_old_floor"] = (h0[1]+site_info["oh_decline_min_t"])/h1[0]-1
    return out


def run(day, out):
    out = private_directory(out)
    charts, cap, bal = inputs(day)
    v = charts[read(REF)["charts"]["primary"]]
    design, plant = examples(), site()
    cases, table = [], []
    for pt, suffix in zip(PLAN["points"], ("", "_wide"), strict=True):
        obs = {t: observation(t, v[t], row, bal, pt, suffix) for t, row in cap.items()}
        table.extend(obs.values())
        results = {k: window(v, obs, span, min(design.values()), max(design.values()), plant)
                   for k, span in PLAN["windows"].items()}
        cases.append(dict(pt=pt, direct_conflicts=[t for t, r in obs.items() if r["direct_ok"] == 0],
                          joint_conflicts=[t for t, r in obs.items() if r["joint_ok"] == 0],
                          windows=results))
    audit = dict(sha256_lf=fingerprints(FILES), plan=PLAN, scope=readback(charts, bal),
                 ratios=design, site=plant, cases=cases)
    return finish(out, audit, {"bars.csv": [r for d in charts.values() for r in d.values()],
                               "checks.csv": table})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    result = run(args.day, args.out)
    if args.publish:
        write_json(OUT, result)
    print(result["scope"])
