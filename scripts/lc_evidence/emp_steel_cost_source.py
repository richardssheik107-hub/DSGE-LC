"""Offline readers for published weekly estimates and their earlier, separate SMM comparators."""

import json
import re
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from statistics import mean

from .record import ROOT, VERIFY, close, digest, mapped, months, read, require, rows

DOC = ROOT / "references/lc_evidence_emp_steel_cost_20261225.json"
CONFIG = read(DOC)
CERT = {k: VERIFY / f"lc_evidence_emp{k}_20261225.json"
        for k in ("_steel", "_inputs", "216", "216_monthly")}
PLAN, SCALE, BOOKS = [ROOT / f"references/lc_evidence_emp{name}_20261225.json"
                      for name in ("_steel_cost_plan", "_steel_cost_scale", "216_monthly")]
FILES = [DOC, PLAN, SCALE, BOOKS, *CERT.values(), Path(__file__)]
R = {"锂辉石": "sc", "锂云母": "mica"}
NAME = "分工艺即期成本利润"
COLS = ["成本元每吨", "利润元每吨"]


def article_date(s):
    match = re.search(r"(\d+)年(\d+)月(\d+)日", s)
    require(match, "Missing observation day")
    return date(*map(int, match.groups())).isoformat()


def unit(x):
    return D(1).scaleb(x.as_tuple().exponent)/2


def page(soup, entry):
    title = soup.title.get_text(strip=True).split("_")[0]
    t, route = entry["统计日"], entry["工艺"]
    require(route in title and "即期成本利润" in title and article_date(title) == t, "Headline or date")
    stamp = soup.select_one(".publish-time").get_text(strip=True)
    require(stamp == entry["发布时点"] and stamp[:10] > t, "Article time")
    body = "".join(p.get_text(strip=True) for p in soup.select("#article-content > p")
                   if "display:none" not in p.get("style", "").replace(" ", ""))
    summary = soup.select_one("pre.ai-summary__text").get_text(strip=True)
    require("内容由AI生成" in soup.get_text(strip=True), "Missing summary attribution")
    content = body or summary
    require(article_date(content) == t and route in content and "生产碳酸锂" in content, "Route or observation")
    evidence = "网页正文" if body else "仅页面摘要，待核"
    require(entry["证据"] == evidence and entry["频率"] == "周", "Evidence tier")
    amounts = [D(re.search(label+r"为?(-?\d+(?:\.\d+)?)元/吨", content)[1]) for label in ("即期成本", "即期利润")]
    require(amounts == [D(entry[k]) for k in COLS], "Published estimate differs")
    # The website's auto-generated summary sometimes adds thousands separators.
    values = re.findall(r"(-?\d+(?:\.\d+)?)元/吨", summary.replace(",", ""))
    quality = "partial" if len(values) != 2 else ("same" if list(map(D, values)) == amounts else "different")
    return dict(day=t, route=R[route], title=title, published=stamp, cost=amounts[0], profit=amounts[1],
                cost_half=unit(amounts[0]), profit_half=unit(amounts[1]), body=int(bool(body)),
                ai_check=quality if body else "only", image_refs=len(soup.select("#article-content img")),
                lag=(date.fromisoformat(stamp[:10])-date.fromisoformat(t)).days, source=entry["来源"])


def second(steel, weekly):
    from bs4 import BeautifulSoup

    root = steel / "第二轮核验"
    receipt = (root / "二轮访问.jsonl").read_text(encoding="utf8").splitlines()[:CONFIG["receipt_lines"]]
    logged = {Path(r["file"]).name: r["sha256"] for r in map(json.loads, receipt)}
    titles, direct = [], 0
    for name, checksum in CONFIG["second"].items():
        file = root / "公开来源" / name
        require(digest(file) == checksum, "Second-round HTML")
        soup = BeautifulSoup(file.read_bytes(), "lxml")
        direct += int("即期成本利润" in soup.title.get_text(strip=True))
        for a in soup.select("a"):
            title = a.get_text(strip=True)
            if "锂辉石工艺" in title and "即期成本利润" in title:
                titles.append(title)
    require(len(logged) == len(receipt) and logged.items() <= CONFIG["second"].items(), "Local receipts")
    initial = {r["title"] for r in weekly if r["route"] == "sc"}
    return dict(files=len(CONFIG["second"]), receipted=len(logged), cost_articles=direct,
                linked_titles=len(set(titles)), common_titles=len(set(titles) & initial),
                title_only=len(set(titles)-initial))


def sample(steel):
    from bs4 import BeautifulSoup

    manifest = steel / "文件清单.sha256"
    require(digest(PLAN, True) == CONFIG["plan_lf"] and digest(SCALE, True) == CONFIG["scale_lf"], "Study rules")
    require(digest(manifest) == read(CERT["_steel"])["plan"]["bundle_sha256"], "First-round archive")
    listing = {k: h for h, k in (x.split("  ", 1) for x in manifest.read_text(encoding="utf8").splitlines())}
    def archive(name):
        path = "研究表/"+name+".csv"
        return rows(steel / path, listing[path])

    index = mapped(archive("抓取索引"), "来源")
    weekly = []
    for entry in archive(NAME):
        src = index[entry["来源"]]
        path = Path(src["本地相对路径"])
        require(src["SHA256"] == listing[path.as_posix()] == digest(steel / path), "Raw article hash")
        row = page(BeautifulSoup((steel / path).read_text(encoding="utf8"), "lxml"), entry)
        weekly.append(dict(**row, sha256=src["SHA256"]))
    sources = mapped(weekly, "source")
    for name in ("数值长表", "正文筛选表"):
        seen = set()
        for r in archive(name):
            if r["数据表"] != NAME:
                continue
            x = sources[r["来源"]]
            k = ["cost", "profit"][COLS.index(r["指标"])]
            require(x["day"] == r["统计期"] and x["route"] == R[r["工艺"]] and x["published"] == r["发布时点"]
                    and D(r["数值"]) == x[k] and r["单位"] == "元/吨", "Long table")
            require((x["source"], k) not in seen, "Duplicate long row")
            seen.add((x["source"], k))
        require(seen == {(r["source"], k) for r in weekly for k in ("cost", "profit")
                         if name == "数值长表" or r["body"]}, "Long table coverage")
    return weekly, mapped(archive("双工艺同日对照"), "统计日"), second(steel, weekly)


def old(books, run):
    from openpyxl import load_workbook

    definition = read(BOOKS)
    spec = definition["books"]["smm"]
    f = books / spec["name"]
    require(digest(f) == spec["sha256"], "SMM source")
    wb = load_workbook(f, data_only=True, read_only=True)
    dated, grades = {}, {}
    try:
        stream = wb[CONFIG["old_sheet"]].iter_rows(max_col=5, values_only=True)
        require(list(next(stream)) == CONFIG["old_heads"], "Old cost/profit mapping")
        for d, *values in stream:
            if not isinstance(d, date):
                continue
            t = d.strftime("%Y-%m-%d")
            require(t not in dated, "Repeated cost date")
            dated[t] = [D(str(x)) if x is not None else None for x in values]
        spec0 = definition["rows"][:2]
        stream = wb[spec0[0]["sheet"]].iter_rows(min_row=3, min_col=2, max_col=4, values_only=True)
        require(list(next(stream))[1:] == [r["label"] for r in spec0], "SMM price labels")
        for d, battery, industry in stream:
            if isinstance(d, date):
                t = d.strftime("%Y-%m-%d")
                if t in dated and battery and industry:
                    require(t not in grades, "Repeated grade date")
                    grades[t] = D(str(battery)), D(str(industry))
    finally:
        wb.close()
    original = mapped(rows(run / "投入A/inputs.csv", read(CERT["_inputs"])["local_sha256"]["inputs.csv"]), "month")
    for m in months(*CONFIG["panels"]):
        for col, code in enumerate(("lepidolite", "spodumene")):
            data = sorted((k, z[col]) for k, z in dated.items() if k[:7] == m and z[col] is not None)
            key = "cost_"+code+"_"
            require(len(data) == int(original[m][key+"days"]) and data[-1][0] == original[m][key+"last_date"],
                    "Monthly coverage")
            close(float(mean(x for _, x in data)), float(original[m][key+"cny_t"]))
            close(float(data[-1][1]), float(original[m][key+"last_cny_t"]))
    return dated, grades


def wind(run):
    data = rows(run / "216A/matrix.csv", read(CERT["216"])["local_sha256"]["matrix.csv"])
    return {r["day"]: D(r["B"]) for r in data if r["B"]}
