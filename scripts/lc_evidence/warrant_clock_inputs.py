"""Read licensed quotes locally and reconcile public LC receipt archives with the relevant rules."""
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from . import feed_window_sources as feed, within_quote as quote
from .record import ROOT, VERIFY, close, digest, doc, mapped, measurement, months, read, require, rows

SPEC = VERIFY/"lc_evidence_warrant_clock_scope_20261223.json"
CROSS = VERIFY/"lc_evidence_warrant_clock_checks_20261223.json"
REPORTS = VERIFY/"lc_evidence_warrant_clock_sources_20261223.json"
RAW = ROOT/"references/lc_phase1_gfex_extra_20261216.json"
FILES = [*quote.FILES, quote.OUT, *feed.FILES, SPEC, CROSS, REPORTS, RAW, Path(__file__).resolve()]
PLAN = read(SPEC)
MONTHS = months(*PLAN["months"])
LABELS = feed.PLAN["warehouse_names"]
FIXED = ["中储临港", "中远海运镇江", "中远海运临港", "象屿速传上海", "建发上海", "遂宁天诚"]
FIELDS = ["last", "reg", "logout", "today", "diff"]
MAPPING = ["lastWbillQty", "regWbillQty", "logoutWbillQty", "wbillQty", "diff"]
DATES = ["2024-03-29", "2024-07-31", "2024-11-29", "2025-03-31", "2025-07-31"]


def reports(base, folder, panel):
    from bs4 import BeautifulSoup
    import pypdfium2 as pdf

    def html(path):
        return "".join(BeautifulSoup(path.read_bytes(), "html.parser").get_text().split())

    sources = read(REPORTS)
    evidence = {}
    require(set(sources) == {"review", "nov24", "mar25", "jul25", "jul25_alt", "gfex"}, "Sources")
    for name, info in sources.items():
        if name == "gfex":
            require("blocked" in info and "sha256" not in info, "Direct archive unavailable")
            continue
        path = folder/info["file"]
        require(digest(path) == info["sha256"] and path.stat().st_size == info["bytes"], "Archive")
        evidence[name] = info["sha256"]
        if name == "review":
            text = html(path)
            require("广期所发〔2025〕42号" in text and "集中注销后自动再注册功能" in text and
                    "工业硅新老规则交替" in text, "Rule interpretation")
            continue
        with pdf.PdfDocument(path) as rep:
            pages = {}
            for pos in sorted({1, *map(int, info["pages"].split(","))}):
                pg = rep[pos-1]
                textpage = pg.get_textpage()
                try:
                    pages[pos] = "".join(textpage.get_text_bounded().split())
                finally:
                    textpage.close()
                    pg.close()
        if name == "nov24":
            require("2024/11/30" in pages[1] and all(
                "截止11月29日，注册仓单"+panel[DATES[2]]["total"]+"手" in pages[q] for q in [4, 23]),
                "November total")
        elif name == "mar25":
            day = panel[DATES[3]]
            require("2025年4月1日" in pages[1] and "广期所仓单减少"+day["change"][1:]+"至"+day["total"]+"吨"
                    in pages[12], "March total")
        elif name == "jul25":
            day = panel[DATES[4]]
            require("2025-08-03" in pages[1] and "截至7月31日，碳酸锂仓单量"+day["total"]+
                    "手，较前一交易日减少"+day["change"][1:]+"手" in pages[1], "July total")
        else:
            require("2025年08月01日" in pages[1] and "强制注销后满足二次注册的仓单量为"+
                    panel[DATES[4]]["total"]+"吨" in pages[23], "Analyst interpretation")
    member = feed.CATALOG["sources"][feed.PLAN["warehouse_notice"]]
    path = base/"联合检验_20261219/物量/原件"/member["file"]
    text = html(path)
    require(digest(path) == member["sha256"] and all(x in text for x in member["locate"]["html"]),
            "Warehouse identifiers")
    evidence["locations"] = member["sha256"]
    for tag in ["old", "new"]:
        ref = quote.wi.ct.SOURCES["documents"][tag]
        path = base/ref["relative"]
        require(digest(path) == ref["sha256"], "Archived exchange rule")
        evidence[tag] = ref["sha256"]
        with pdf.PdfDocument(path) as rep:
            text = ""
            for page in rep:
                p = page.get_textpage()
                text += "".join(p.get_text_bounded().split())
                p.close()
                page.close()
        require(all(s in text for s in ("1吨/手", "第四十条", "3月、7月、11月", "全部注销",
                                        "未出库", "重新申请注册", "60天", "240天")), "Cycle")
    return evidence


def full_rows(path, days, panel, sites):
    catalog = {x["name"]: x for x in read(RAW)["files"]}

    def source(file):
        f = path/file
        require(digest(f) == catalog[file]["sha256"], "Warrant archive "+file)
        return read(f)

    totals = {}
    midnight = 0
    for k in (1, 2):
        page = source(f"99qh_lc_list_{k}.json")["data"]
        require(page["pageNum"] == k and page["pages"] == 2, "Archive page")
        for r in page["list"]:
            t = r["date"][:10]
            require(t not in totals, "Repeated receipt date")
            totals[t] = (r["total"], r["change"])
            midnight += int(r["date"][10:] == " 00:00:00")
    detail = {}
    later = set()
    for y in (2024, 2025):
        for t, r in source(f"gh_days_{y}.json").items():
            if t > days[-1]:
                continue
            require(t == r["data_date"] and r["summary"]["lc"]["code"] == "LC", "Code/date")
            require(r["source"] in ("GFEX warehouse daily", "广州期货交易所 仓单日报"), "Secondary digest")
            group = mapped(r["details"]["lc"], "warehouse")
            require(group.keys() == sites[t].keys(), "Location set")
            for label, row in group.items():
                a, b, c, d, h = [row[k] for k in FIELDS]
                require(all(type(x) is int for x in (a, b, c, d, h)) and
                        min(a, b, c, d) >= 0 and d-a == h == b-c, "Gross stock flow")
                require(all(int(sites[t][label][k]) == row[k] for k in FIELDS), "Location agreement")
            v = [sum(row[k] for row in group.values()) for k in FIELDS]
            require(v == [r["summary"]["lc"][k] for k in MAPPING], "Aggregation")
            require(t not in detail, "Duplicate receipt day")
            detail[t] = v
            if r["update_time"][:10] > days[-1]:
                later.add(t)
    require(sorted(panel) == [t for t in days if t >= "2023-12-06"] and
            set(panel) == set(totals) | set(detail), "Trading calendar")
    require(sorted(detail) == [t for t in days if t >= "2024-08-02"] and
            [name for name in LABELS if all(name in s for s in sites.values())] == FIXED, "Continuity cohort")
    previous = 0
    last = None
    for t in sorted(panel):
        ref = panel[t]
        total, diff = int(ref["total"]), int(ref["change"])
        require(total >= 0 and total-previous == diff, "Warrant balance")
        require((t in totals) == (ref["fx168"] == "True") and
                (t in detail) == (ref["mirror"] == "True"), "Timing of coverage")
        if t in totals:
            require(totals[t] == (total, diff), "Parallel source")
        if t in detail:
            require(detail[t] == [previous, int(ref["registrations"]), int(ref["cancellations"]),
                                  total, diff], "Detailed flow")
            if last is not None:
                for label in FIXED:
                    require(sites[last][label]["today"] == sites[t][label]["last"], "Prior level")
            last = t
        else:
            require(not ref["registrations"] and not ref["cancellations"], "No imputation")
        previous = total
    return dict(days=len(panel), archive=len(totals), details=len(detail), midnight=midnight,
                overlap=len(set(detail) & set(totals)), updated_later=len(later),
                detail_lines=sum(len(s) for s in sites.values()), fixed=FIXED,
                shown={k: sum(k in s for s in sites.values()) for k in LABELS})


def deadline(day, earlier, panel, sites):
    """Conditional bound if both ledgers are snapshots after all required exits."""
    old = int(panel[earlier]["total"])
    current = int(panel[day]["total"])
    result = dict(date=day, previous=old, closing=current, minimum_unseen=None)
    if day not in sites:
        return result
    cancels, entries = int(panel[day]["cancellations"]), int(panel[day]["registrations"])
    bound = max(0, old-cancels)
    require(bound == max(0, current-entries), "Cycle balance")
    per_site = sum(max(0, int(r["last"])-int(r["logout"])) for r in sites[day].values())
    require(per_site >= bound, "Finer classification")
    result.update(registrations=entries, cancellations=cancels, minimum_unseen=bound,
                  minimum_if_sites_fixed=per_site)
    return result


def date_grid(market):
    days = sorted({d for _, d in market})
    last = [max(t for t in days if t[:7] == m) for m in MONTHS if int(m[-2:]) in (3, 7, 11)]
    require(last == DATES, "Known final sessions")
    return days, [days.index(t) for t in last]


def pair_dates(day, lead, far):
    """Count deadlines strictly before the respective last trade, using month positions."""
    m = int(day[5:7])
    require(((m % 12)+1, ((m+1) % 12)+1) == (int(lead[5:7]), int(far[5:7])) and day < lead < far,
            "Delivery months")
    a = int(m % 4 == 3)
    b = sum(k % 4 == 3 for k in range(m, m+2))
    return a, b, (date.fromisoformat(far)-date.fromisoformat(lead)).days


def market_data(base, sessions, folder):
    quote.validate(read(quote.OUT))
    data = rows(sessions/"sessions.csv", read(quote.OUT)["local_sha256"]["sessions.csv"])
    home = base/"第一阶段_产业依据与方程检验/研究复核"
    path = home/"补采_期货"
    meta = read(doc("gfex_extra"))["local_sha256"]

    def table(file):
        return rows(path/"数据表"/file, meta[file])

    daily = mapped(measurement(home, "daily_local.csv", "计算结果"), "date")
    panel = mapped(table("warrants.csv"), "date")
    sites = defaultdict(dict)
    for r in table("warehouses.csv"):
        require(r["warehouse"] not in sites[r["date"]], "Repeated site")
        sites[r["date"]][r["warehouse"]] = r
    quotes = table("market.csv")
    market = {(r["contract"], r["trade_date"]): r for r in quotes}
    require(len(market) == len(quotes), "Contract fields")
    days, deadlines = date_grid(market)
    audit = full_rows(path, days, panel, sites)
    audit["reports"] = reports(base, folder, panel)
    audit["deadlines"] = [deadline(days[k], days[k-1], panel, sites) for k in deadlines]
    audit["missing_previous_source"] = 0
    months0 = months("2023-12", "2025-11")
    z = defaultdict(list)
    archive = []
    for num, v in enumerate(data):
        i, j = divmod(num, 10)
        day = v["day"]
        idx = days.index(day)
        require(day == [t for t in days if t[:7] == MONTHS[i]][j], "Day labels")
        lag_day = [t for t in days if t[:7] == months0[i]][j]
        f1, f2 = v["target"], v["further"]
        require([f1, f2] == ["LC"+m[2:].replace("-", "") for m in months0[i+2:i+4]], "Contract labels")
        q1, q2 = [market[c, day] for c in [f1, f2]]
        f3 = "LC"+months0[i+4][2:].replace("-", "")
        q3 = market[f3, day]
        require(f3 < "LC2512" and int(q3["volume"]) > 0 and int(q3["low_price"]) <=
                int(q3["close_price"]) <= int(q3["high_price"]), "Third maturity")
        e1, e2, e3 = [r["expiry_rule_proxy"] for r in [q1, q2, q3]]
        crossing, other, length = pair_dates(day, e1, e2)
        length_2 = (date.fromisoformat(e3)-date.fromisoformat(e2)).days
        require(e3[:7] == months0[i+4] and length_2 > 0, "Third expiry")
        z["f3"].append(np.log(float(q3["close_price"])))
        z["gap2"].append(length_2)
        for expiry in [e1, e2, e3]:
            if expiry <= days[-1]:
                cal = [t for t in days if t[:7] == expiry[:7]]
                require(len(cal) >= 13 and cal[9] == expiry, "Scheduled delivery clock")
                if int(expiry[5:7]) in (3, 7, 11):
                    require(cal[12] < cal[-1], "Delivery occurs before cancellation")
        require(crossing == sum(day <= days[x] < e1 for x in deadlines) and
                other == sum(day <= days[x] < e2 for x in deadlines), "Deadline position")
        spot = np.log(float(daily[day]["P"]))
        close(spot, float(v["log_spot"]), 1.e-12)
        z["p"].append(spot)
        z["g"].append(spot-np.log(float(daily[lag_day]["P"])))
        z["am"].append(np.log(float(v["10:15"])))
        z["gap"].append(length)
        for k, row, field in [(1, q1, "close"), (2, q2, "next_plus_one")]:
            close(float(row["close_price"]), float(v[field]))
            z["f"+str(k)].append(np.log(float(row["close_price"])))
            ok = row["settlement_flag"] == "in_range"
            z["s"+str(k)].append(np.log(float(row["settlement_raw"])) if ok else np.nan)
        record = dict(month=MONTHS[i], session=j+1, day=day, previous_spot_date=lag_day,
                      next_code=f1, far_code=f2, third_code=f3, expiry_1=e1,
                      expiry_2=e2, expiry_3=e3, intervening=crossing,
                      intervening_far=other, stock_1=days[idx-1], stock_2=days[idx-2])
        for lag in [1, 2]:
            prior = days[idx-lag]
            if panel[prior]["fx168"] != "True":
                audit["missing_previous_source"] += 1
            stock = int(panel[prior]["total"])
            z["w"+str(lag)].append(stock)
            record["lots_"+str(lag)] = stock
            fixed = np.nan
            selected = np.nan
            if prior in sites:
                vals = sites[prior]
                fixed = sum(int(vals[k]["today"]) for k in FIXED)
                selected = sum(int(vals[k]["today"]) for k in LABELS if k in vals)
                require(0 <= fixed <= selected <= stock, "Observed warehouse quantities")
                record["six_"+str(lag)] = fixed
                record["shown_"+str(lag)] = selected
            else:
                record["six_"+str(lag)] = record["shown_"+str(lag)] = ""
            z["fixed"+str(lag)].append(fixed)
            z["listed"+str(lag)].append(selected)
            if lag == 1:
                for n, name in enumerate(FIXED):
                    q = int(sites[prior][name]["today"]) if prior in sites else np.nan
                    z["omit"+str(n)].append(fixed-q)
        for field in ("reg", "logout"):
            key = {"reg": "registrations", "logout": "cancellations"}[field]
            z["w_"+field].append(float(panel[day][key]) if panel[day][key] else np.nan)
            z["fixed_"+field].append(sum(int(sites[day][s][field]) for s in FIXED) if day in sites else np.nan)
        archive.append(record)
    a = {k: np.array(x, float).reshape(20, 10) for k, x in z.items()}
    good = np.isfinite(a["fixed1"]+a["fixed2"]).all(1)
    require(np.array(MONTHS)[good].tolist() == months(*PLAN["detailed"]), "Complete detail months")
    audit["day_gap"] = [int(a["gap"].min()), int(a["gap"].max())]
    audit["further_gap"] = [int(a["gap2"].min()), int(a["gap2"].max())]
    audit["third_after_tape"] = sum(x["session"] == 1 and x["expiry_3"] > days[-1] for x in archive)
    return a, audit, archive
