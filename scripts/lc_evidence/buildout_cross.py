"""Reconcile Tianqi's published scopes at native precision, without inferring tolling.

No monthly allocation. The later borrowing document is only a vintage check on
2023 and 2024. Its table lists two products, so it never enters a four-product sum.
"""
from decimal import Decimal
from pathlib import Path
import re

from .record import ROOT, VERIFY, digest, mapped, read, require, rows

ANJU = ROOT / "references/lc_evidence_anju_20261216.json"
SUP = VERIFY / "lc_evidence_supplement_20261217.json"
FILES = [Path(__file__).resolve(), ANJU, SUP]
PRODUCTS = ("碳酸锂", "氢氧化锂", "氯化锂", "金属锂")
NOTES = {"TQ2025": "以上数据包含委外加工。", "TQ2026": "以上数据包含委外加工及期现销售。"}
ANNUAL = {2022: ("a22", 37), 2023: ("a23", 38), 2024: ("TQ_AR24", 41)}
D = Decimal


def _compact(text):
    return re.sub(r"\s+", "", text)


def difference(left, right):
    """Closed half-step envelopes assuming nearest display. Keep decimal trailing zeros."""
    require(left and right, "Both scopes must be observed")
    terms = [*left, *right]
    require(all(isinstance(x, D) and x.is_finite() and x >= 0 for x in terms), "Nonnegative volumes")
    radius = sum(D(1).scaleb(x.as_tuple().exponent) for x in terms) / 2
    gap = sum(left) - sum(right)
    return dict(差额吨=str(gap), 半步界吨=str(radius), 差额下界吨=str(gap-radius),
                差额上界吨=str(gap+radius), 显示精度可容零=abs(gap) <= radius)


def ratio_ok(q, sales, pct):
    """Can sales/production and the published percentage be reconciled by display rounding?"""
    require(q > D(".5") and sales > 0, "Integer tonnes")
    return ((sales-D(".5"))*100 <= (q+D(".5"))*(pct+D(".005")) and
            (sales+D(".5"))*100 >= (q-D(".5"))*(pct-D(".005")))


def _reports(home):
    base = home / "缺口补采_20261217"
    listing = "企业与气价/01_来源与排除清单.csv"
    manifest = mapped(rows(base / listing, read(SUP)["tables_read_or_catalogued"][listing]), "编号")
    files = {}
    for source in NOTES:
        item = manifest[source]
        files[source] = (base / "企业与气价" / item["本地文件"], item["SHA256"], item["URL"],
                         int(item["PDF页数"]), [103] if source == "TQ2025" else [85, 86])
    catalog = read(ANJU)["files"]
    for key, page in [*ANNUAL.values(), ("esg", 108)]:
        meta = catalog[key]
        folder = "来源原件" if key == "TQ_AR24" else "实证准备_20261216/20_安居项目来源"
        files[key] = (home / folder / (key+".pdf"), meta["sha256"], meta["url"], meta["pages"], [page])
    return files


def _extract(home):
    import pypdfium2 as pdf

    provenance, texts, esg = [], {}, {}
    for key, (path, sha, url, pages, indexes) in _reports(home).items():
        require(path.resolve().is_relative_to(home.resolve()) and digest(path) == sha, f"{key} PDF hash")
        with pdf.PdfDocument(path) as book:
            require(len(book) == pages, f"{key} page count")
            for number in indexes:
                page = book[number-1]
                text = page.get_textpage()
                try:
                    texts[key, number] = text.get_text_bounded()
                    if key == "esg":
                        # Page 108 is a two-page spread. Text stream order reverses the columns.
                        # Use the physical headers and the tonnes row immediately above LCE.
                        s = _compact(texts[key, number])
                        require("锂化工品产量1碳酸锂当量（LCE）" in s and "1不包含奎纳纳生产基地" in s,
                                "ESG volume unit and scope")
                        for x in (332, 419, 487):
                            title = text.get_text_bounded(left=x-3, right=x+49, bottom=590, top=605).strip()
                            raw = text.get_text_bounded(left=x-3, right=x+49, bottom=554, top=565).strip()
                            require(re.fullmatch(r"202[234]年", title) and re.fullmatch(r"\d\d,\d{3}\.\d\d", raw),
                                    "ESG header or volume")
                            esg[int(title[:-1])] = D(raw.replace(",", ""))
                finally:
                    text.close()
                    page.close()
                provenance.append(dict(来源=key, 文件=path.name, PDF顺序页=number, SHA256=sha,
                                       来源页=url+"#page="+str(number)))
    require(set(esg) == set(ANNUAL), "ESG years")
    return texts, esg, provenance


def _annual(texts):
    by_year = {}
    for year, loc in ANNUAL.items():
        text = _compact(texts[loc])
        require(f"单位{year}年{year-1}年同比增减" in text, "Annual heading")
        section = text.split("化学原料及化学制品制造业销售量吨", 1)
        require(len(section) == 2, "Manufacturing segment")
        values = {}
        for col, pattern in (("销量", "^"), ("产量", "生产量吨"), ("库存", "库存量吨")):
            pair = re.search(pattern + r"([\d,]+\.\d{2})([\d,]+\.\d{2})", section[1])
            require(pair, f"Manufacturing quantity {year} {col}")
            current, prior = (D(x.replace(",", "")) for x in pair.groups())
            if year-1 in by_year:
                require(prior == by_year[year-1][col], "Annual comparator changed")
            values[col] = current
        by_year[year] = values
    return by_year


def _bond(texts, source):
    first = 2022 if source == "TQ2025" else 2023
    products = PRODUCTS if first == 2022 else PRODUCTS[:2]
    text = " ".join(texts[source, p] for p in ([103] if first == 2022 else [85, 86]))
    header = "产品类型" + "".join(f"{y}年" for y in range(first, first+3))
    note = "注：" + NOTES[source]
    flat = _compact(text)
    require(header in flat and note in flat and (first != 2022 or "表5-33" in flat), "Product table or note")
    # Keep spaces between adjacent numeric cells. The second vintage spans two PDF pages.
    part = re.sub(r"\s+", " ", text.split("产品 类型", 1)[-1].split("注：", 1)[0])
    part = part.replace("氢氧化 锂", "氢氧化锂")
    starts = [part.index(p+" 产能 ") for p in products] + [len(part)]
    require(starts == sorted(starts) and part.count(" 产销率 ") == len(products), "Product order")
    data = {}
    for j, product in enumerate(products):
        section = part[starts[j]:starts[j+1]]
        for field in ("产量", "销量", "产销率"):
            require(field+" " in section, f"Missing {product} {field}")
            fields = section.split(field+" ", 1)[1].split()[:3]
            require(len(fields) == 3, f"Missing product row {product} {field}")
            for year, cell in zip(range(first, first+3), fields, strict=True):
                if year > 2024:
                    continue
                pattern = r"\d+\.\d\d%" if field == "产销率" else r"\d{1,3}(?:,\d{3})*"
                require(re.fullmatch(pattern, cell), f"Bad physical quantity {product} {field}")
                data.setdefault((year, product), {})[field] = D(cell.rstrip("%").replace(",", ""))
    return data


def build(home: Path):
    texts, esg, sources = _extract(Path(home))
    annual = _annual(texts)
    first, later = (_bond(texts, k) for k in NOTES)
    totals, revisions, scopes, ratios = [], [], [], []
    for year, (key, page) in ANNUAL.items():
        record = annual[year]
        ref = f"{key} p{page}"
        for field in ("产量", "销量"):
            parts = {p: first[year, p][field] for p in PRODUCTS}
            totals.append(dict(年度=year, 指标=field, 左表="TQ2025 p103 表5-33", 整表脚注=NOTES["TQ2025"],
                               **{p+"吨": str(n) for p, n in parts.items()}, 左四品合计吨=str(sum(parts.values())),
                               右表=ref, 右化学原料及化学制品制造业吨=str(record[field]),
                               **difference(list(parts.values()), [record[field]]),
                               解释="左减右。口径差无法拆出委外加工或安居产量"))
            if year >= 2023:
                for product in PRODUCTS[:2]:
                    new, old = later[year, product][field], parts[product]
                    revisions.append(dict(年度=year, 产品=product, 指标=field, 左表="TQ2026 p85–86",
                                          左吨=str(new), 左表脚注=NOTES["TQ2026"], 右表="TQ2025 p103",
                                          右吨=str(old), 右表脚注=NOTES["TQ2025"], **difference([new], [old])))
        scopes.append(dict(年度=year, 左表="esg p108", 左锂化工品产量吨不含奎纳纳=str(esg[year]),
                           右表=ref, 右制造业产量吨=str(record["产量"]), 右制造业销量吨=str(record["销量"]),
                           右制造业年末库存吨=str(record["库存"]), **difference([esg[year]], [record["产量"]]),
                           解释="实物吨，排除LCE行。差额不能归属具体基地或委外"))
    for source, table in zip(NOTES, (first, later), strict=True):
        for (year, product), r in sorted(table.items()):
            q, sales, pct = r["产量"], r["销量"], r["产销率"]
            ratios.append(dict(来源=source, 年度=year, 产品=product, 产量吨=str(q), 销量吨=str(sales),
                               披露产销率百分数=str(pct), 复算产销率百分数=str(round(sales*100/q, 6)),
                               允许显示半步后相容=ratio_ok(q, sales, pct)))
    summary = dict(
        years=list(annual), retrospective_only=True, monthly_observations_added=0,
        source_pages=sources, product_notes=NOTES, own_carbonate_identified=False, tolling_identified=False,
        scope="Four product tonnes minus manufacturing segment tonnes. ESG excludes Kwinana. "
              "No LCE conversion, site attribution, inventory inversion or future volume.",
        rounding="Nearest display, closed half-steps. Four integers vs two-decimal tonnes: +/-2.005 t. "
                 "Two integer vintages: +/-1 t. Two two-decimal reports: +/-0.010 t.",
        four_minus_segment=[dict(year=r["年度"], field=r["指标"], gap_t=r["差额吨"],
                                 contains_zero=r["显示精度可容零"]) for r in totals],
        changed_vintages=[dict(year=r["年度"], product=r["产品"], field=r["指标"], gap_t=r["差额吨"])
                           for r in revisions if not r["显示精度可容零"]],
        incompatible_ratios=[dict(source=r["来源"], year=r["年度"], product=r["产品"])
                             for r in ratios if not r["允许显示半步后相容"]],
        esg_minus_segment_t=[r["差额吨"] for r in scopes])
    return summary, {"天齐原件页码.csv": sources, "天齐四品与制造业.csv": totals,
                     "天齐重合两品跨版.csv": revisions, "天齐产量范围.csv": scopes, "天齐产销率复核.csv": ratios}
