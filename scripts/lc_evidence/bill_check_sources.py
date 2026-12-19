"""First-party source replay for the 2026-12-19 bill diagnostics.

References use one-based PDF page numbers. Only sums and narrow extracts from
public disclosures are returned. Energy tables are transcribed from the rendered
pages because one PDF is image-only and the other has unmapped numeric glyphs.
"""
from datetime import datetime, timezone
from decimal import Decimal
import re
import time

from .record import ROOT, close, digest, read, require, write_json

MANIFEST = ROOT / "references/lc_evidence_bill_check_20261219.json"
SOURCES = read(MANIFEST)["sources"]


def download(folder):
    """Optional public replay. Save changed bytes separately and never bypass TLS."""
    import requests
    require(folder.is_dir() and not any(folder.iterdir()), "Empty download directory")
    bad = []
    for key, info in SOURCES.items():
        target = folder / info["file"]
        meta = dict(url=info["url"], utc=datetime.now(timezone.utc).isoformat())
        try:
            res = requests.get(info["url"], timeout=(10, 55))
            meta.update(status=res.status_code, response_url=res.url, size=len(res.content))
            with target.open("xb") as f:
                f.write(res.content)
            meta["sha256"] = digest(target)
            if res.status_code != 200 or meta["sha256"] != info["sha256"]:
                bad.append(key)
        except requests.RequestException as error:
            meta["error"] = type(error).__name__
            bad.append(key)
        write_json(folder/(key+".json"), meta)
        time.sleep(1.6)
    require(not bad, f"Changed or unavailable, use the frozen originals: {bad}")


def pages(folder):
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup
    text = {}
    for key, info in SOURCES.items():
        path = folder / info["file"]
        require(path.stat().st_size == info["bytes"] and digest(path) == info["sha256"], key)
        if path.suffix == ".pdf":
            with pdf.PdfDocument(path) as doc:
                for n in info["pdf_pages"]:
                    page = doc[n-1]
                    obj = page.get_textpage()
                    text[key, n] = " ".join(obj.get_text_bounded().split())
                    obj.close()
                    page.close()
        if path.suffix == ".html":
            soup = BeautifulSoup(path.read_bytes().decode("utf-8"), "html.parser")
            text[key, 0] = "".join(soup.get_text().split())
        if key.startswith("scjan24_pic"):
            previous = folder / SOURCES["scdec23_pic"+key[-1]]["file"]
            require(info["prev_sha256"] == digest(path) == digest(previous), "Power image changed")
    for page in (60, 70):
        require(text["tq_esg24", page].replace(" ", "") == text["tq_esg_24en", page].replace(" ", ""),
                "Tianqi ESG 2024 overlapping reports")
    for key, n, snippet in [
        ("gy24", 0, "3.45元/立方米调整为3.20元/立方米"),
        ("gy25", 0, "执行价格2.13元/立方米"), ("gy25", 0, "执行3.20元/立方米"),
        ("gy25", 0, "2025年4月1日起"), ("scjan24", 0, "2024年1月1日"),
        ("ys_h125", 7, "15,000吨电池级碳酸锂"), ("ys_h125", 7, "5,000吨碳化提纯"),
        ("ys_h125", 18, "湖南永杉锂业有限公司"), ("ys_jun", 10, "2025年7月开始"),
        ("ys_nov", 5, "提货前1个工作日"), ("ys_nov", 5, "合同签署后2-4个月"), ("ys_nov", 6, "最晚点价日"),
        ("ys_esg25", 54, "天然气"), ("ys_esg25", 23, "单吨产品"),
        ("ys_jun", 3, "到港月月均价"), ("ys_jun", 3, "提货后1-2个月"),
        ("tq_24ar", 28, "上一个月最新报价的平均价"), ("tq_24ar", 29, "遂宁天齐（四川遂宁安居工厂）"),
        ("tq_24ar", 33, "2024年中完成产能爬坡"), ("tq_24ar", 64, "下半年保持满产状态"),
        ("tq_24ar", 39, "库存锂精矿的逐步消化"), ("tq_24ar", 174, "移动加权平均法"),
        ("tq_25ar", 22, "每月定一次价"), ("tq_25ar", 41, "基本贴近最新采购价格"),
        ("tq_25ar", 167, "移动加权平均法"), ("tq_25q1", 3, "前一季度平均报价"),
        ("tq_25q1", 3, "从2024年1月起"), ("tq_25q1", 3, "前一月度平均报价"),
        ("igo_change", 1, "effective1January2024"), ("igo_change", 1, "averageofthepreviousmonth"),
        ("igo_change", 1, "lessa5%volumediscount,FOBAustralia"),
        ("igo_234", 8, "prior-monthaverage"), ("igo_234", 8, "lessa5%volumediscount"),
        ("igo_241", 7, "monthofMarch2024"), ("igo_241", 7, "paymenttermsof180days"),
        ("tq_esg24", 60, "在天然气方面，安居生产基地"),
        ("tq_esg24", 60, "天然气的年累计实际单耗较预算降低了15%"),
        ("tq_esg24", 70, "氢氧化钠单耗下降17.41%"),
        ("tq_esg25", 77, "国内各锂盐产品生产基地均值较预算值"),
        ("tq_esg25", 77, "氢氧化钠单耗下降19.29%，硫酸单耗下降3.66%"),
    ]:
        require(snippet in text[key, n].replace(" ", ""), (key, n, snippet))
    return text


def parse_lots(table):
    """The pricing window spans the Nov 30 and Dec 4 rows in both rendered tables."""
    result = []
    amount = r"(-?\d+\.\d{2})"
    pattern = (r"(2025/\d+/\d+) " + " ".join([amount]*5)
               + r"(?: (2026/\d+/\d+)(?:-(2026/\d+/\d+))?)? " + amount + " " + amount)
    data = table.replace(",", "").replace("- 2026/", "-2026/")
    for cols in re.findall(pattern, data):
        dt, wt, old, bill, end, loss, lo, hi, locked, after = cols
        if not lo:
            require(dt == "2025/12/4" and result[-1]["date"] == "2025-11-30", "Merged dates")
            lo, hi = "2026/1/30", "2026/3/3"
            require(result[-1]["first"] == "2026-01-30" and result[-1]["last"] == "2026-03-03",
                    "Common window")
        first, last, day = (datetime.strptime(s, "%Y/%m/%d").date() for s in (lo, hi or lo, dt))
        require(day < first <= last, "Pricing date")
        result.append(dict(date=day.isoformat(), wet_t=float(wt), lc_transfer_tax_10k_t=float(old),
                           initial_ex_tax_10k=float(bill), lc_year_end_tax_10k_t=float(end),
                           loss_2025_10k=float(loss), first=first.isoformat(), last=last.isoformat(),
                           lc_fix_tax_10k_t=float(locked), subsequent_loss_10k=float(after),
                           days_min=(first-day).days, days_max=(last-day).days, weekend=day.weekday() >= 5))
    require(len(result) == len(set(x["date"] for x in result)) == 8, "Missing lot")
    return result


def constant_loading(row):
    """Could one positive loading price both legs, allowing all print rounding?

    y1=b*(p1-p0) and y2=b*(p2-p1). b is specific to this lot. The product
    b*p1 must lie in three intervals. Lower <= upper for every combination
    gives nine linear inequalities in b. Shared printed p1 may vary across
    lots here, which favors this null. No assumption on a physical dry ratio.
    """
    p0, p1, p2, y1, y2 = (Decimal(str(row[k])) for k in (
        "lc_transfer_tax_10k_t", "lc_year_end_tax_10k_t", "lc_fix_tax_10k_t",
        "loss_2025_10k", "subsequent_loss_10k"))
    z, d = Decimal(0), Decimal(".005")
    lows = ((p1-d, z), (p0-d, y1-d), (p2-d, -y2-d))
    highs = ((p1+d, z), (p0+d, y1+d), (p2+d, -y2+d))
    lo, hi = z, Decimal("Infinity")
    for a, c in lows:
        for b, e in highs:
            if a < b:
                lo = max(lo, (c-e)/(b-a))
            elif a > b:
                hi = min(hi, (e-c)/(a-b))
            elif c > e:
                return False
    return hi > 0 and lo <= hi


def contracts(text):
    key, audit = "ys_aug", "ys_aug_audit"
    paired = []
    for name, a, b in ((key, 86, 87), (audit, 57, 58)):
        table = text[name, a] + " " + text[name, b]
        for m in ("湿吨", "50,440.17", "40,691.30", "4,755.40", "13,699.22", "35,130.07", "15,310.10"):
            require(m in table.replace(" ", ""), f"Contract evidence {m}")
        paired.append(parse_lots(table))
    require(paired[0] == paired[1], "Issuer vs accountant")
    lots = paired[0]
    for item in lots:
        item["same_loading_possible"] = constant_loading(item)
    totals = dict(wet_t=50440.17, initial_ex_tax_10k=40691.30, loss_2025_10k=4755.40,
                  subsequent_loss_10k=13699.22)
    differences = {}
    for k, v in totals.items():
        error = sum(Decimal(str(r[k])) for r in lots)-Decimal(str(v))
        require(abs(error) <= Decimal(".005")*(len(lots)+1), "Rounded lot sum")
        differences[k] = float(error)
    close(35130.07+15310.10, totals["wet_t"])
    for name, n in (("ys_nov", 8), ("ys_audit", 7)):
        s = text[name, n]
        require("2025年第四季度起开展" in s.replace(" ", ""), "Quarter of business")
        for line in ("76,601.56 89,789.09 46,282.60 52,967.62",
                     "1,215.87 -627.25 -12,407.53 -6,049.99", "17,868.90"):
            require(line in s, "Quarterly accounting comparison")
    close(1215.87 - 627.25 - 12407.53 - 6049.99, -17868.90, .025)
    for name, start, stop in ((key, 67, 68), (audit, 38, 39)):
        words = "".join(text[name, n] for n in range(start, stop+1)).replace(" ", "")
        require(all(s in words for s in ("9.5万吨", "7.4万吨", "4.4万吨", "油酸", "转售")),
                "Use vs arrivals")
    weights = {label: sum(r["wet_t"]*r[label] for r in lots)/sum(r["wet_t"] for r in lots)
               for label in ("days_min", "days_max")}
    return dict(public_totals=totals, reported_rows_minus_total=differences, wet_weighted_bounds=weights,
                weekend_transfers=sum(x["weekend"] for x in lots), matching_documents=2, in_sample_lots=0,
                in_transit_fraction=35130.07/50440.17, q4_fair_value_loss_10k=6049.99,
                q4_minus_open_loss_10k=round(6049.99-totals["loss_2025_10k"], 2),
                rejected_constant_loading=sum(not x["same_loading_possible"] for x in lots),
                attempted="2025-07", business_report="2025Q4",
                use="Timing evidence only. Control is not arrival or use. Do not add derivative "
                    "losses to physical production costs or equate LC quote to wet-ore price."), lots


# Manual double-read from fiscal-2024 p44 and fiscal-2025 p54, absolute column units
# agree in overlapping years. 2025 p23 repeats the energy levels. Green electricity
# is not added to purchased electricity. The annual intensity denominator changed.
ESG = {2023: (3445163.29, 54597000., 52863.03, 2794.11, 4153.31, 467623.11, 50.41, 46.31),
       2024: (13515555.69, 99820345., 105195.95, 1859.74, 5910.35, 1135667.27, 65.92, 59.79),
       2025: (22313435.20, 157261448., 141321.80, 3313.52, 10620.23, 1757207.10, None, 57.94)}
ENERGY = ("gas_m3", "power_kwh", "steam_t", "gasoline_kg", "diesel_kg")


def annual(text):
    series = []
    src = text["ys_aug", 89]
    second = text["ys_aug_audit", 60]
    for name, n in (("ys_aug", 90), ("ys_aug_audit", 60)):
        span = (text[name, n]+(text[name, n+1] if name.endswith("audit") else "")).replace(" ", "")
        require(all(x in span for x in ("2025年6月17日", "停产期间未计算产能", "8月1日开始", "爬坡")),
                "Switch evidence")
    for i, y in enumerate(ESG):
        gas, power, steam, gasoline, diesel, gj, product, lce = ESG[y]
        key = f"ys_{y%100}ar"
        n = 14 if y < 2025 else 18
        ar = text[key, n].replace(",", "")
        fee = re.search(r"锂(?:盐)?业务\s*动力费\s*([\d.]+)\s*[\d.]+\s*([\d.]+)",
                        ar+" "+text[key, n+1].replace(",", ""))
        if series:
            close(float(fee[2]), series[-1]["energy_fee_cny"], 1e-5)
        info = {}
        for token, label in (("碳酸锂", "lc"), ("氢氧化锂", "oh")):
            physical = float(re.search(token+r"\s*吨\s*([\d.]+)", ar)[1])
            pattern = token+r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%"
            x = re.findall(pattern, src.replace(",", ""))
            require(len(x) == 3 and x == re.findall(pattern, second.replace(",", "")), "Product series")
            cap, prod, usage = map(float, x[2-i])
            close(physical, prod, .0051)
            close(100*physical/cap, usage, .0051)
            info.update({label+"_capacity": cap, label+"_t": physical, label+"_pct": usage})
        tonnes = info["lc_t"]+info["oh_t"]
        if product is not None:
            close(gj/tonnes, product, .0051)
        series.append(dict(year=y, **info, energy_fee_cny=float(fee[1]), gas_m3=gas,
                           power_kwh=power, steam_t=steam, gasoline_kg=gasoline, diesel_kg=diesel,
                           total_gj=gj, energy_product_24=product, energy_lce_25=lce,
                           product_sum_t=tonnes, gj_per_physical_t=gj/tonnes,
                           implicit_lce_min=(gj-.005)/(lce+.005), implicit_lce_max=(gj+.005)/(lce-.005)))
    first, prev, now = series
    ratio = now["energy_fee_cny"]/prev["energy_fee_cny"]
    detail = {}
    for group, fields in (("core", ENERGY[:3]), ("extended", ENERGY)):
        top = max(now[f]/prev[f] for f in fields)
        # F_1/F_0 is a weighted mean of the category-specific expenditure ratios.
        detail[group] = dict(max_quantity_ratio=top, minimum_price_increase=ratio/top-1,
                             minimum_unexplained_cny=(ratio-top)*prev["energy_fee_cny"])
    # Compare implied growth in denominator for separately stated site KPI changes.
    inferred = []
    for field, growth in (("power_kwh", -.0432), ("steam_t", -.1841)):
        change = now[field]/prev[field]
        inferred.append([change/(1+growth+.00005), change/(1+growth-.00005)])
    lower, upper = max(x[0] for x in inferred), min(x[1] for x in inferred)
    volume = now["product_sum_t"]/prev["product_sum_t"]
    lce_ratio = [now["implicit_lce_min"]/prev["implicit_lce_max"],
                 now["implicit_lce_max"]/prev["implicit_lce_min"]]
    require(lower <= upper and volume < lower, "Verify denominator comparison")
    return dict(years=[x["year"] for x in series], matching_energy_levels=2,
                fee_ratio=ratio, product_t_ratio=volume, implicit_lce_ratio=lce_ratio,
                common_implied_product_ratio=[lower, upper],
                energy_growth_bounds=detail, use="Annual mixed lithium products. Bounds require a common "
                    "scope and expenditure perimeter. No price or single-line intensity inferred."), series


def industrial(text):
    """Hebang's raw-material prices are a different chemical business, not a lithium bill."""
    series, seen = [], {}
    for key in sorted(k for k in SOURCES if k.startswith("hb_")):
        table = text[key, 2]
        yr, q = int(key[3:7]), int(key[-1])
        require("环比" in table and "均价" in table, "Quarter vs YTD")
        for name, label in (("天然气", "gas_m3"), ("电力", "power_kwh")):
            fmt = name+r"（元/[^）]+）\s+"+r"\s+".join([r"(-?\d+\.\d+)"]*4)
            prior, avg, yoy, delta = map(float, re.search(fmt, table).groups())
            close((avg/prior-1)*100, yoy, .0051)
            if yr > 2022:
                close(seen[yr-1, q, label], prior)
            seen[yr, q, label] = avg
            series.append(dict(source=key, period=f"{yr}Q{q}", item=label, ytd_mean=avg,
                               prior_ytd_mean=prior, ytd_yoy_pct=yoy, quarter_qoq_pct=delta))
    q3 = [r["quarter_qoq_pct"] for r in series if r["period"] == "2025Q3"]
    require(len(series) == 38 and len(q3) == 2, "Industry price history")
    return dict(filings=len(series)//2, prior_columns_checked=len(series)-8,
                q3_2025_qoq_pct=dict(zip(("gas", "power"), q3, strict=True)),
                scope="Hebang company YTD means and quarter-on-quarter percent changes. "
                      "No monthly interpolation or lithium-company substitution."), series


def supplier(text):
    """SC6 CIF China equivalent, calendar quarters, first reporting basis where shown."""
    by_quarter = {}
    for key, p, token, quarters, layout in [
        ("pls_20231", 11, r"US\$([\d,]+)/dmt", ("2023Q1", "2022Q4"), "footnote"),
        ("pls_20232", 8, r"SC6\.0 CIF China US\$/t", ("2023Q1", "2023Q2"), "annual"),
        ("pls_20233", 9, r"SC6\.0 CIF China US\$/t", ("2023Q2", "2023Q3"), "table"),
        ("pls_20241", 9, r"SC6\.0 CIF China US\$/t", ("2023Q4", "2024Q1"), "table"),
        ("pls_20242", 12, r"SC6\.0 CIF China US\$/t", ("2024Q1", "2024Q2"), "table"),
        ("pls_20244", 1, r"US\$/t SC6", ("2024Q4", "2024Q3"), "table"),
        ("pls_20252", 1, r"US\$/t SC6", ("2025Q2", "2025Q1"), "table"),
        ("pls_a20253", 1, r"US\$/t SC6", ("2025Q3", "2025Q2"), "table"),
        ("pls_20254", 1, r"US\$/t SC6", ("2025Q4", "2025Q3"), "table"),
    ]:
        s = text[key, p]
        if layout == "footnote":
            data = re.findall(token, s[s.index("SC6.0 CIF China"):])[:2]
        else:
            span = s[re.search(token, s).end():]
            start = 3 if layout == "annual" else 0
            data = re.findall(r"[\d,]+", span)[start:start+2]
        for period, value in zip(quarters, data, strict=True):
            if period == "2025Q4":
                continue
            amount = int(value.replace(",", ""))
            if period in by_quarter:
                require(amount == by_quarter[period]["reported"], "PLS adjacent filings")
                by_quarter[period]["cross"] = key
            else:
                by_quarter[period] = dict(period=period, key=key, page=p, reported=amount, cross="", final=None)
    require("6,273" in text["pls_20224", 2], "Opening partial quarter")
    s = text["pls_20241", 9]
    require("average final realised sales price was US$1,256/dmt" in s, "Supplier revision")
    by_quarter["2023Q4"]["final"] = 1256
    require(len(by_quarter) == 12 and by_quarter["2025Q3"]["reported"] == 841, "PLS sequence")
    return [by_quarter[k] for k in sorted(by_quarter)]
