"""Rebuild retrospective observations and a separate late-market check. No estimation."""
import argparse
import json
import math
import re
import subprocess
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from .record import (ROOT, VERIFY, digest, mapped, months, private_directory, read,
                     require, rows, write_csv, write_json)

CAT = ROOT / "data/catalog/20261228_joint"
CHAIN = ROOT / "data/derived/nbs_monthly_chain_2020-01_2026-11.csv"
ALL = months("2024-01", "2026-11")
CORE, LATE = ALL[:-5], ALL[-6:]
ROUTES = ("sc", "mica", "salt", "recycle")
REPORTS = ("janplan", "febplan", "marplan", "aprplan", "mayplan", "issue6", "aug24")


def find(pattern, text, key):
    match = re.search(pattern, text)
    require(match is not None, f"Cannot parse {key}")
    return match.groups()


def check(a, b, msg):
    require(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-10), msg)


def compact(s):
    return re.sub(r"\s+", "", s)


def catalogue():
    items = mapped(rows(CAT / "sources.csv"), "id")
    require(len(items) == 57, "source count")
    for k, r in items.items():
        require(re.fullmatch(r"[a-z0-9]+", k) and r["status"] == "200"
                and re.fullmatch(r"[0-9a-f]{64}", r["sha256"])
                and r["url"].startswith("https://") and r["format"] in ("html", "txt", "pdf"), k)
    return items


def originals(cache):
    from bs4 import BeautifulSoup
    docs = {}
    for key, r in catalogue().items():
        meta = read(cache / f"{key}.json")
        f = cache / (key + ".raw." + r["format"])
        require(meta["source"] == r["url"] and meta["status"] == 200
                and digest(f) == meta["sha256"] == r["sha256"], key)
        if r["format"] == "pdf":
            docs[key] = subprocess.run(
                ["pdftotext", "-layout", "-enc", "UTF-8", str(f), "-"],
                check=True, capture_output=True).stdout.decode("utf8")
        elif r["format"] == "html":
            try:
                text = f.read_text("utf8")
            except UnicodeDecodeError:
                text = f.read_text("gb18030", errors="replace")
            docs[key] = compact(BeautifulSoup(text, "html.parser").get_text(" ", strip=True))
        else:
            docs[key] = f.read_text("utf8")
    return docs


def signed(folder, filename, name, key="month"):
    info = read(VERIFY / f"lc_evidence_{name}_20261225.json")
    return mapped(rows(folder / filename, info["local_sha256"][filename]), key)


def workbook(file):
    from openpyxl import load_workbook
    spec = read(ROOT / "references/lc_evidence_late_overlap_20261225.json")["spot"]
    require(digest(file) == spec["sha256"], "original workbook")
    wb = load_workbook(file, read_only=True, data_only=True)
    try:
        it = wb[spec["sheet"]].iter_rows(min_row=3, max_col=6, values_only=True)
        require(next(it)[5] == spec["header"], "spot column")
        series = {}
        for r in it:
            if isinstance(r[0], datetime) and r[5]:
                d = r[0].date().isoformat()
                require(d not in series, d)
                series[d] = float(r[5]) * spec["scale"]
    finally:
        wb.close()
    require(max(series) == "2026-06-12", "book end")
    return series


def deflator(docs):
    cpi, result = 1.0, {}
    for i, r in enumerate(rows(CHAIN)):
        m = r["month"]
        if i:
            cpi *= 1 + float(r["cpi_mom_pct"]) / 100
        else:
            require(m == "2020-01", "base")
        check(cpi, r["cpi_chain_2020_01"], m)
        if m in ALL[:5] or m in LATE[1:]:
            k = "cpi" + (m.replace("-", "") if m in ALL[:5] else str(int(m[-2:])))
            direction, change = find(r"全国居民消费价格环比(上涨|下降|持平)([\d.]*)", docs[k], k)
            check({"上涨": 1, "下降": -1, "持平": 0}[direction] * float(change or 0),
                  r["cpi_mom_pct"], k)
            date, = find(r"(\d{4}/\d\d/\d\d)\d\d:\d\d", docs[k], k)
            require(r["latest_release_date"] == date.replace("/", "-"), k + " date")
        result[m] = dict(cpi=cpi, cpi_release=r["latest_release_date"])
    return result


def bars(text):
    raw, = find(r"=\((\[[\s\S]*\])\);", text, "Sina")
    return mapped(json.loads(raw), "d")


def quote(month, days, prices):
    day = sorted({d for d in days if d[:7] == month})[9]
    y, m = map(int, month.split("-"))
    contract = f"LC{(y + m // 12) % 100:02}{m % 12 + 1:02}"
    r = prices[contract][day]
    close, settle = float(r["c"]), float(r["s"])
    require(float(r["l"]) <= close <= float(r["h"]) and min(close, settle) > 0, day)
    return dict(day=day, contract=contract, close=close, settle=settle,
                settle_in_range=int(float(r["l"]) <= settle <= float(r["h"])))


def futures(home, docs, later):
    ref = read(ROOT / "references/lc_phase1_gfex_extra_20261216.json")
    directory = home / "第一阶段_产业依据与方程检验/研究复核/补采_期货"
    prices, items = {}, catalogue()
    for obj in ref["files"]:
        if not obj["name"].startswith("sina_lc"):
            continue
        key = obj["name"][5:-4].lower()
        f = directory / obj["name"]
        require(digest(f) == obj["sha256"], key)
        if key in items:
            require(obj["sha256"] == items[key]["sha256"], key + " refresh")
        prices[key.upper()] = bars(f.read_text("utf8"))
    require(len(prices) == 33, "archived contracts")
    for month in range(10, 13):
        k = f"lc26{month}"
        f = home / "真实校准_20261225/后段核对来源A" / f"sina26{month}.txt"
        require(digest(f) == items[k]["sha256"], k)
        prices[k.upper()] = bars(docs[k])
    days = set().union(*(set(t) for t in prices.values()))
    obs = {m: quote(m, days, prices) for m in ALL}
    for m in LATE[1:]:
        require(obs[m]["day"] == later[m]["day"] and
                obs[m]["contract"] == later[m]["contract"], m)
        for field in ("close", "settle"):
            check(obs[m][field], later[m][field], m)
    prices["LC2701"] = bars(docs["lc2701"])  # front-quote cross-check only
    return obs, prices


def steel(docs, issues):
    """Keep May 2024 on two populations. Do not overwrite the earlier forecast."""
    items, table = catalogue(), {}
    previous = None
    for i, key in enumerate(REPORTS, 1):
        m, text = ALL[i - 1], docs[key]
        stamp = " ".join(find(r"(2024-\d\d-\d\d)(\d\d:\d\d)", text, key))

        def tonnes(pattern):
            value, = find(pattern + r"([\d.]+)万吨", text, key)
            num = Decimal(value)
            return int(num * 10000), float(5000 * Decimal(10) ** num.as_tuple().exponent)

        level, half = tonnes("2024年1月调研国内52家样本，产量为" if i == 1
                             else f"2024年{i}月国内碳酸锂产量为")
        if i == 7:
            first = issues[m]
            require(first["release"] == stamp and first["forecast"] == previous[0], "July stamps")
            for x, col in zip((level, previous[1], previous[2]), ("reported", "prior", "planned")):
                check(x, first[col], "July " + col)
            break
        plan, width = tonnes(f"2024年{i+1}月国内碳酸锂(?:预估产量|排产)为")
        old, old_plan, old_width = "", "", ""
        if i == 5:
            require("新增2家" in text and "共54家样本" in text, "expansion")
            old, old_width = tonnes("原样本口径下碳酸锂产量为")
            old_plan, _ = tonnes("原样本口径下碳酸锂6月排产为")
        table[m] = dict(month=m, release=stamp, actual=level, half=half, url=items[key]["url"],
                        actual_for_plan=old or level, half_for_plan=old_width or half,
                        old_sample_next_plan=old_plan,
                        flags="expanded_with_bridge" if old else "",
                        plan_time=previous[0] if previous else "",
                        prior=previous[1] if previous else "", plan=previous[2] if previous else "",
                        plan_half=previous[3] if previous else "", plan_url=previous[4] if previous else "")
        previous = stamp, level, plan, width, items[key]["url"]
    require(list(issues) == ALL[6:], "original issues")
    for m, r in issues.items():
        table[m] = dict(month=m, release=r["release"], actual=float(r["reported"]),
                        half=r["actual_half"], url=r["report_source"],
                        actual_for_plan=float(r["reported"]), half_for_plan=r["actual_half"],
                        old_sample_next_plan="", flags=r["flags"], plan_time=r["forecast"],
                        prior=float(r["prior"]), plan=float(r["planned"]), plan_half=r["plan_half"],
                        plan_url=r["plan_source"])
    for i, (m, r) in enumerate(table.items()):
        if i:
            require(r["plan_time"] < r["release"] and r["plan_time"][:7] <= m, "plan time " + m)
        r["prior_matches_previous"] = int(r["prior"] == table[ALL[i-1]]["actual"]) if i else ""
        r["in_month_release"] = int(r["release"][:7] == m)
    return table


def stock(home, edition, docs, market, plans, quotes):
    early = signed(home / "改期与市场_20261225/调查扩展A/月度", "articles.csv", "survey_extension")
    base = home / ("数据归档_20261227/归档" + edition)
    hashes = read(VERIFY / "lc_evidence_survey_review_20261227.json")["files"]
    files = ["calendar.csv", "10_surveys/冶炼厂月库存.csv"]
    calendar, survey = [mapped(rows(base / f, hashes[f]), key)
                        for f, key in zip(files, ("month", "统计月"))]
    stocks = {}
    for i, m in enumerate(ALL):
        if i < 5:
            k = "inv" + m.replace("-", "")
            r = early[m]
            n, = find(f"2024年{i+1}月，中国厂家碳酸锂月度库存量为" + r"(\d+)吨", docs[k], k)
            check(n, r["stock_mysteel"], m)
            t, url = r["published"], r["source_url"]
            require(compact(t) in docs[k] and catalogue()[k]["url"] == url, k)
        if m in market:
            r = market[m]
            if m in early:
                check(r["mysteel"], early[m]["stock_mysteel"], m)
            t, url, n = r["published"], r["stock_url"], r["mysteel"]
        elif m not in CORE:
            r, s = calendar[m], survey[m]
            t, url, n = r["supp_i_time"], r["supp_i_src"], r["supp_i_t"]
            require(t == s["发布时点"] and url == s["来源"], m)
            check(n, s["数量吨"], m)
            for col, x in [("q_t", plans[m]["actual"]), ("plan_t", plans[m]["plan"]),
                           ("f_close", quotes[m]["close"]), ("f_settle", quotes[m]["settle"])]:
                check(r["supp_" + col], x, m + col)
            require((r["supp_day"], r["supp_contract"]) ==
                    (quotes[m]["day"], quotes[m]["contract"]), m)
        code, = find(r"/a/(\d{6})", url, m)
        url_day = datetime.strptime(code, "%y%m%d").date().isoformat()
        require(float(n) > 0, m)
        stocks[m] = dict(mysteel=float(n), stock_release=t, stock_url=url, url_day=url_day,
                         conservative_day=max(t[:10], url_day))
    return stocks


def before(stocks, m, day):
    return max((k for k, s in stocks.items() if k < m and s["conservative_day"] < day), default="")


def primary(docs, routes, late):
    q = {}
    for m in CORE:
        r = routes[m]
        four = [int(r[k + "_t"]) for k in ROUTES]
        require(sum(four[:3]) == int(r["primary_t"]), m + " primary")
        if m in CORE[:4] or m == CORE[-1]:
            key = "th2603" if m != CORE[-1] else "th0723"
            if key == "th2603":
                require(r["sha256"] == catalogue()[key]["sha256"], key)
            check_th(docs[key], m, 14 if key == "th2603" else 13, four, r["total_t"])
        q[m] = dict(zip(ROUTES, four), q=sum(four[:3]), q_report=r["report"],
                    q_issued=r["report_date"], q_url=r["source_url"])
    r = late["2026-07"]
    four = [int(r[k]) for k in ROUTES]
    check_th(docs["th0828"], "2026-07", 13, four, r["total"])
    august = docs["th1109"].split("\f")[9]
    require(re.search(r"2026/8/31\s+\d+\s+\S+\s+\S+\s+\d+\s+\d+\s*$", august, re.M),
            "August grade, not route")
    require(all(not late[m]["sc"] for m in LATE[2:]), "late routes changed")
    return q, sum(four[:3])


def check_th(pdf, m, page, four, total):
    pattern = m[:4] + "/" + str(int(m[-2:])) + r"/\d+\s+(\d+)\s+\S+\s+\S+" + r"\s+(\d+)"*4
    values = find(pattern, pdf.split("\f")[page-1], m)
    require(list(map(int, values)) == [int(total), *four], m + " TH row")


def measures(r, prior):
    def diff(k):
        return math.log(r[k] / prior[k]) if prior else ""
    return dict(dp=diff("spot") - diff("cpi") if prior else "", dq=diff("q"), di=diff("mysteel"),
                basis=math.log(r["close"] / r["spot"]), basis_settle=math.log(r["settle"] / r["spot"]))


def panel(periods, quotes, levels, labels, chain, stocks, quantities):
    result = {}
    last = None
    for m in periods:
        d = quotes[m]["day"]
        r = dict(month=m, **quotes[m], spot=levels[d], source_p=labels[m], **chain[m],
                 **stocks[m], **quantities[m], prior_stock_month=before(stocks, m, d))
        require(min(r[k] for k in ("q", "spot", "mysteel", "cpi")) > 0, m)
        r.update(measures(r, last))
        result[m] = last = r
    return result


def check_existing(panel_rows, market):
    require(list(market) == CORE[4:], "legacy support")
    for m, ref in market.items():
        r = panel_rows[m]
        require((ref["day"], ref["contract"]) == (r["day"], r["contract"]), m)
        for k in ("spot", "cpi", "close", "settle", *ROUTES, "q", "mysteel",
                  "basis", "basis_settle", "dp", "dq", "di"):
            if k in ("dp", "dq", "di") and m == "2024-05":
                continue
            check(r[k], ref[k], m + " " + k)


def secondary(docs, refs, quotes, prices, book):
    levels, labels, fronts = {}, {}, {}
    for m in LATE:
        day = quotes[m]["day"]
        mm = m[-2:]
        if mm == "06":
            value, label = book[day], "ea0612"
        else:
            label = "early" + mm
            r = refs[m]
            require(day == r["day"] and r["usable"] == "True"
                    and r["url"] == catalogue()[label]["url"], day)
            text = compact(docs[label].split("\f")[int(r["page"])-1])
            price, = find(r"国产电池级碳酸锂\(Li2CO3≥99\.5%\)(?:上涨|下跌)\d+元至(\d+)元/吨",
                          text, label)
            front, close = find(r"期货主力合约(LC\d{4})收(?:[涨跌].{0,9}?至|于)(\d+)元/吨", text, label)
            basis, = find("SMM电池级碳酸锂均价-" + front + r"的基差为(-?\d+)元/吨", text, label)
            require(front == r["front"] and int(price) - int(close) == int(basis), day)
            for x, y in ((price, r["level"]), (close, r["front_close"]),
                         (close, prices[front][day]["c"]), (basis, r["quoted_basis"])):
                check(x, y, day)
            fronts[m] = front
            value = int(price)
        if mm in ("06", "08", "11"):
            ea = {"06": "ea0612", "08": "ea0814b", "11": "ea1113"}[mm]
            for page in (4, 25):
                date = str(int(mm)) + "月" + day[-2:] + "日"
                spot, = find(date + r"电池级碳酸锂现货价格为(\d+)元/吨",
                             compact(docs[ea].split("\f")[page-1]), ea)
                check(value, spot, ea)
                if mm == "06":
                    value = int(spot)
        if mm in ("07", "09", "10", "11"):
            pattern = {"07": r"SMM电池级碳酸锂7月14日报价(\d+)",
                       "09": r"09月14日，电池级碳酸锂现货价为(\d+)元/吨",
                       "10": r"10月21日，SMM电池级碳酸锂现货均价(\d+)元/吨",
                       "11": r"SMM电池级碳酸锂11月13日报价(\d+)"}[mm]
            spot, = find(pattern, docs["sp" + mm], day)
            check(spot, value, day)
        levels[day], labels[m] = value, label
    return levels, labels, fronts


def alternate_routes(docs, refs):
    out, previous = {}, None
    for m in LATE:
        r = refs[m]
        text = docs[r["report"]].split("\f")[int(r["page"])-1]
        n = str(int(m[-2:]))
        current = list(map(int, find(n + r"月产量（吨）" + r"\s+(\d+)"*4, text, m)))
        change = list(map(int, find(r"环比增量（吨）" + r"\s+(-?\d+)"*4, text, m)))
        for i, k in enumerate(ROUTES):
            check(current[i], r[k + "_t"], m)
            check(change[i], r[k + "_reported_delta"], m)
        gaps = [a - b - c for a, b, c in zip(current, previous, change)] if previous else []
        matches = sum(x == 0 for x in gaps)
        require(matches == (4 if m in LATE[2:] else 0), m + " reported increments")
        q = sum(current[:3])
        out[m] = dict(hc_report=r["report"], hc_issued=r["issue"], hc_primary=q,
                      hc_matched=matches if previous else "",
                      hc_dq=math.log(q/sum(previous[:3])) if matches == 4 else "",
                      **{"hc_" + k: val for k, val in zip(ROUTES, current)},
                      **{"gap_" + k: val for k, val in zip(ROUTES, gaps or [""]*4)})
        previous = current
    return out


def assemble(home, book, docs, ed):
    cal = home / "真实校准_20261225"
    old = signed(cal / ("市场" + ed), "monthly.csv", "emp_market")
    plans = steel(docs, signed(home / f"实据校核_20261225/排产{ed}", "issues.csv", "live_plan", "target"))
    late, end = cal / ("后段核对" + ed), cal / ("工艺延后" + ed)
    quotes, contracts = futures(home, docs, signed(late, "calendar.csv", "emp_validation"))
    stocks = stock(home, ed, docs, old, plans, quotes)
    quantities, july = primary(docs, signed(cal / ("工艺" + ed), "routes.csv", "emp_routes"),
                               signed(end, "th_targets.csv", "emp_late"))
    levels, cpi = workbook(book), deflator(docs)
    core = panel(CORE, quotes, levels, dict.fromkeys(CORE, "book"), cpi, stocks, quantities)
    check_existing(core, old)
    spot, labels, fronts = secondary(docs, signed(late, "hc_check.csv", "emp_validation"),
                                     quotes, contracts, levels)
    hc = alternate_routes(docs, signed(end, "hc_secondary.csv", "emp_late"))
    parallel = panel(LATE, quotes, spot, labels, cpi, stocks, {
        m: dict(q=plans[m]["actual"], q_issued=plans[m]["release"], q_url=plans[m]["url"],
                q_flags=plans[m]["flags"], front_check=fronts.get(m, ""),
                th_primary=quantities[m]["q"] if m == LATE[0] else july if m == LATE[1] else "",
                **hc[m]) for m in LATE})
    flags = []
    for i, m in enumerate(ALL):
        r, h = core.get(m, parallel.get(m)), plans[m]
        prev = ALL[i-1] if i else ""
        before_plan = before(stocks, m, h["plan_time"][:10]) if i else ""
        h["stock_before_plan"] = before_plan
        h["stock_before_quote"] = r["prior_stock_month"]
        h["planned_before_quote_day"] = int(bool(i) and h["plan_time"][:10] < r["day"])
        flags.append(dict(month=m, day=r["day"], contract=r["contract"],
                          book=int(m in CORE), th_primary=int(m in CORE or m == LATE[1]),
                          steel_actual=1, steel_plan=int(bool(i)), smelter_inventory=1,
                          cpi=1, futures=1, core_change=int(m in CORE[1:]),
                          spot_check=labels.get(m, ""), front_check=fronts.get(m, ""),
                          steel_secondary_change=int(m in LATE[1:]),
                          hc_contiguous_change=int(hc.get(m, {}).get("hc_dq", "") != ""),
                          plan_before_quote_day=h["planned_before_quote_day"],
                          lag_stock_before_quote=int(bool(i) and prev == r["prior_stock_month"]),
                          lag_stock_before_plan=int(bool(i) and prev == before_plan),
                          flags=h["flags"], release_in_month=h["in_month_release"]))
    return dict(core=list(core.values()), steel_plan=list(plans.values()),
                parallel=list(parallel.values())), flags


def root_month(i, release, stocks):
    """Rebuild delivery_book's t-2 clock; permit its single documented exception."""
    require(i >= 2, "no previous opening")
    delayed = stocks[ALL[i-2]]["stock_release"][:10] >= release[:10]
    require(delayed == (ALL[i] == "2026-03"), "unexpected disclosure delay " + ALL[i])
    j = i - 2 - int(delayed)
    return ALL[j], ALL[j+1]


def targets(home, ed, core, plans, flags):
    from . import delivery_book, dispatch_round_inputs
    spec = read(ROOT / "references/lc_evidence_delivery_book_20261226.json")
    dates = [m for m in months(*spec["months"]) if m != spec["exclude"]]
    require(dates == [m for m in CORE[7:] if m != "2025-04"], "legacy roster")
    levels = dispatch_round_inputs.levels(home, ed, dates)
    original = delivery_book.vintages(home, ed)
    candidates = []
    for i, f in enumerate(flags):
        m = f["month"]
        f["target"] = "sensitivity_only" if m not in CORE else "insufficient_lag"
        f["opening_month"] = ""
        f["sample_note"] = ""
        if m == "2025-04":
            f["target"] = "original_exclusion"
        if m not in CORE or i < 2 or m == "2025-04":
            continue
        h, r = plans[m], core[m]
        start, base = root_month(i, h["plan_time"], core)
        a, prior = plans[base], plans[ALL[i-1]]
        o, old = core[start], core[ALL[i-1]]
        require(max(o["conservative_day"], a["plan_time"][:10]) < h["plan_time"][:10],
                "unknown opening " + m)
        for issue, prev in ((h, prior), (a, plans[start])):
            require(issue["prior_matches_previous"] and issue["plan_url"] == prev["url"]
                    and issue["plan_time"] == prev["release"], "issue chain " + m)
        init = o["mysteel"] / a["prior"]
        if m in dates:
            require((original[m]["month"], original[m]["root"]) == (start, base), "legacy root")
            check(init, original[m]["opening"], "legacy ratio")
            physical = (h["prior"], prior["half"], h["actual"], h["half"],
                        old["mysteel"], 0.5, r["mysteel"], 0.5)
            for x, y in zip(physical, levels[m]):
                check(x, y, m + " target")
        f["target"] = "frozen" if m in dates else "candidate"
        f["opening_month"] = start
        f["sample_note"] = {"2024-05": "compare_old_scope_only",
                            "2024-06": "opening_crosses_expansion",
                            "2024-07": "first_post_expansion_opening"}.get(m, "")
        candidates.append(dict(month=m, group=f["target"], opening_month=start, root=base,
                               opening=init, inventory_printed=o["stock_release"],
                               inventory_url_day=o["url_day"], q_release=a["plan_time"],
                               deadline=h["plan_time"], price_day=r["day"], dp=r["dp"],
                               plan_log=math.log(h["plan"]/h["prior"]),
                               dq_steel_printed=math.log(h["actual"]/h["prior"]),
                               dq_steel_may_adjusted=math.log(h["actual_for_plan"]/h["prior"]),
                               dq_primary=r["dq"], di=r["di"], basis=r["basis"],
                               basis_settle=r["basis_settle"], flags=h["flags"],
                               sample_note=f["sample_note"]))
    return candidates


def summary(flags):
    require([f["month"] for f in flags] == ALL, "calendar")
    for i, f in enumerate(flags):
        m = f["month"]
        require(f["day"][:7] == m and f["contract"] == "LC" + (ALL[i+1] if i < 34 else
                "2026-12").replace("-", "")[2:], "quote convention")
        for key, condition in (("book", m in CORE), ("th_primary", m in CORE + LATE[1:2]),
                               ("steel_plan", i > 0), ("core_change", m in CORE[1:]),
                               ("steel_secondary_change", m in LATE[1:]),
                               ("hc_contiguous_change", m in LATE[2:])):
            require(int(f[key]) == int(condition), f"{m} {key}")
        require(all(int(f[k]) == 1 for k in ("steel_actual", "smelter_inventory",
                                             "cpi", "futures")), m)
    new = [r["month"] for r in flags if r["target"] == "candidate"]
    old = [r["month"] for r in flags if r["target"] == "frozen"]
    require(new == CORE[2:7] and old == [m for m in CORE[7:] if m != "2025-04"], "target status")
    require([f["opening_month"] for f in flags if f["target"] == "candidate"] == CORE[:5],
            "candidate roots")
    require(flags[4]["sample_note"] == "compare_old_scope_only"
            and flags[5]["sample_note"] == "opening_crosses_expansion", "May sample")
    def count(k):
        return sum(int(f[k]) for f in flags)

    return dict(source_files=len(catalogue()), original_levels=len(CORE[4:]),
                reproduced_changes=len(CORE[5:]), extended_levels=count("book"),
                extended_changes=count("core_change"), steel_actual=count("steel_actual"),
                steel_plan_actual=count("steel_plan"), frozen_targets=len(old),
                observed_new_candidates=new, model_rerun=False, official_gfex=False,
                adjacent_if_admitted=sum(a in new+old and b in new+old for a, b in zip(ALL, ALL[1:])),
                different_front=sum(int(bool(f["front_check"]) and f["front_check"] != f["contract"])
                                    for f in flags),
                parallel_changes=count("steel_secondary_change"),
                same_source_secondary_changes=count("hc_contiguous_change"),
                sources_sha256_lf=digest(CAT / "sources.csv", True),
                access_sha256_lf=digest(CAT / "access.csv", True),
                coverage_sha256_lf=digest(CAT / "coverage.csv", True),
                cpi_sha256_lf=digest(CHAIN, True))


def public():
    flags = rows(CAT / "coverage.csv")
    report = summary(flags)
    require(report == read(CAT / "summary.json"), "public summary")
    return report


def build(home, book, cache, out, ed):
    private_directory(out)
    data, flags = assemble(home, book, originals(cache), ed)
    data["targets"] = targets(home, ed, mapped(data["core"], "month"),
                              mapped(data["steel_plan"], "month"), flags)
    report = summary(flags)
    write_csv(out / "coverage.csv", flags)
    write_json(out / "summary.json", report)
    require(public() == report and rows(out / "coverage.csv") == rows(CAT / "coverage.csv"),
            "different disclosure flags")
    for filename, records in data.items():
        write_csv(out / (filename + ".csv"), records)
    write_json(out / "hashes.json", {f.name: digest(f) for f in sorted(out.iterdir())})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "book", "cache", "out"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--edition", choices=["A", "B"], default="A")
    args = parser.parse_args()
    paths = [args.study, args.book, args.cache, args.out]
    if not any(paths):
        print("Portable coverage only", public())
    else:
        require(all(paths), "Provide all four local paths")
        print("Private reconciliation", build(*paths, args.edition))


if __name__ == "__main__":
    main()
