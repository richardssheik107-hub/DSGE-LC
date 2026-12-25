"""Join only frozen inputs and documented extracts. All monthly observations remain local."""

import calendar
import re
import subprocess
from datetime import date
from decimal import Decimal
from pathlib import Path

from .record import ROOT, VERIFY, digest, mapped, months, read, require, rows

REGISTRY = ROOT / "references/lc_evidence_emp_ore_20261225.json"
DESIGN = read(REGISTRY)
SOURCES = DESIGN["sources"]
RUN = "真实校准_20261225/"
DAY = "供给扩张_20261225/"
HOME = "第一阶段_产业依据与方程检验/研究复核/"
TABLES = {
    "emp_inputs": (RUN + "投入A", ["inputs.csv"]),
    "emp_routes": (RUN + "工艺A", ["routes.csv"]),
    "emp_market": (RUN + "市场A", ["monthly.csv"]),
    "emp_late": (RUN + "工艺延后A", ["th_targets.csv", "hc_secondary.csv"]),
    "sc_feed": (DAY + "精矿A/核验", ["monthly.csv"]),
    "sc_plan_signal": (DAY + "排产信号A/核验", ["levels.csv"]),
    "sc_rawstock": (DAY + "原料库存A/核验", ["monthly.csv"]),
    "supplement": (HOME + "缺口补采_20261217/核验表", ["锂精矿月度补充.csv", "锂精矿各版.csv"]),
}
DEPS = {k: VERIFY / ("lc_evidence_" + k + ("_20261217.json" if k == "supplement"
                                           else "_20261225.json")) for k in TABLES}
INPUTS = [Path(__file__), REGISTRY, *DEPS.values()]
MONTHS = months("2021-07", "2026-11")
COLUMNS = "conc au br usd au_usd br_usd".split()


def table(base, key, i=0):
    folder, names = TABLES[key]
    name = names[i]
    return rows(base / folder / name, read(DEPS[key])["local_sha256"][name])


def source_path(base, key):
    if key.startswith("TH"):
        return base / HOME / "来源原件" / (key + ".pdf")
    if key.startswith("th"):
        folder = DAY + "精矿A/原件" if key == "th0828" else RUN + "工艺延后来源A"
        return base / folder / (key + ".pdf")
    return base / RUN / "入料A/原件" / (key + (".html" if key.startswith("smm") else ".pdf"))


def pdf(src, start, end):
    return subprocess.check_output(["pdftotext", "-layout", "-f", str(start), "-l", str(end),
                                    "-enc", "UTF-8", str(src), "-"]).decode("utf8").split("\f")


def amount(number, scale):
    v = Decimal(number)
    return float(v * scale), float(Decimal(5).scaleb(v.as_tuple().exponent - 1) * scale)


def extract(base):
    from bs4 import BeautifulSoup
    mine, july, reports, extra = {}, {}, [], {}
    for k, meta in SOURCES.items():
        src = source_path(base, k)
        require(digest(src) == meta["sha256"], "Changed primary source " + k)
        issue = meta["issued"]
        if k.lower().startswith("th"):
            pg = meta["page"]
            pages = pdf(src, 1, pg)
            dt = re.search(r"(\d{4})年(\d+)月(\d+)日", pages[0])
            require(dt and date(*map(int, dt.groups())).isoformat() == issue, "Cover date " + k)
            imports, quarry = pages[pg - 2:pg]
            require("样本矿山产量" in quarry and "锂辉石" in quarry and "锂精矿进口量" in imports, k)
            for stamp, rest in re.findall(r"(20\d\d/\d+/\d+)\s+([^\r\n]+)", quarry):
                t = date(*map(int, stamp.split("/")))
                m = t.isoformat()[:7]
                require(t.day == calendar.monthrange(t.year, t.month)[1] and m < issue[:7], "Period")
                v = rest.split()
                # First pair belongs to mica. Blank spodumene cells in old reports are never zeros.
                if len(v) < 2 or (len(v) == 2 and v[1].endswith("%")):
                    continue
                a = int(v[-1] if len(v) == 2 else v[2])
                pct = float(v[3].rstrip("%")) if len(v) == 4 else None
                require(a > 0 and len(v) <= 4, "Domestic sample")
                reports.append(dict(month=m, source=k, issue=issue, page=pg, sample=a, mom=pct,
                                    mica=int(v[0]), mica_mom=float(v[1][:-1]) if v[1].endswith("%") else None))
                if m not in mine or mine[m][0] < issue:
                    mine[m] = issue, k, a
            if k.startswith("th"):
                v = re.search(r"2026/7/31\s+([^\r\n]+)", imports)[1].split()
                july[k] = tuple(map(int, v))
            continue
        receipt = read(src.with_suffix(".json"))
        require(receipt == {**{n: v for n, v in meta.items() if n != "issued"}, "final": meta["url"]}
                and meta["length"] == src.stat().st_size, "Acquisition receipt")
        if k == "hc03":
            text = re.sub(r"\s+", "", pdf(src, 4, 4)[0])
            require("2024年05月10日" in re.sub(r"\s+", "", pdf(src, 1, 1)[0]), "HC cover date")
        else:
            soup = BeautifulSoup(src.read_bytes(), "html.parser", from_encoding="utf-8")
            text = re.sub(r"\s+", "", soup.get_text(strip=True))
            require("来源：SMM" + issue in text, "SMM article date " + k)
        if k == "smm03":
            require("2024年3月中国进口碳酸锂" in text and "中国锂精矿进口量" not in text,
                    "Carbonate release excluded")
            continue
        for n in ([1, 2] if k == "smm02" else [int(k[-2:])]):
            y = 2024 if n <= 5 else 2026
            m = f"{y}-{n:02}"
            hit = re.search(fr"{y}年{n}月，?(?:中国|我国|国内)锂(?:精矿|辉石)进口量约?为"
                            r"([\d.]+)(万?)(?:实物)?吨", text)
            require(hit and m < issue[:7], "National physical quantity " + k)
            q, qh = amount(hit[1], 10000 if hit[2] else 1)
            lce = lh = None
            if n >= 5:
                ll = re.search(r"折合(?:碳酸锂当量|LCE当量)?约(?:为)?([\d.]+)(万?)吨", text[hit.end():])
                require(ll is not None, "Published LCE " + k)
                lce, lh = amount(ll[1], 10000 if ll[2] else 1)
            extra[m] = (k, issue, "concentrate" if y == 2024 else "spodumene_including_ore", q, qh, lce, lh)
    require(sorted(mine) == months("2023-01", "2026-08") and len(july) == 3
            and len(set(july.values())) == 1, "Mine or July border series")
    paired = {(r["source"], r["month"]): r for r in reports}
    require(len(reports) == len(paired), "Duplicate domestic survey")
    linked = set()
    for r in reports:
        prior = MONTHS[MONTHS.index(r["month"]) - 1]
        other = paired.get((r["source"], prior))
        if other:
            linked.add(r["month"])
            for name, growth in (("sample", "mom"), ("mica", "mica_mom")):
                require(abs(100 * (r[name] / other[name] - 1) - r[growth]) < .005001, name + " MoM")
        current = paired[mine[r["month"]][1], r["month"]]
        require((current["sample"], current["mica"]) == (r["sample"], r["mica"]), "Vintage break")
        if r["mom"] is not None:
            prev = MONTHS[MONTHS.index(r["month"]) - 1]
            check = 100 * (r["sample"] / mine[prev][2] - 1)
            require(abs(check - r["mom"]) < .005001, "Mine growth " + r["month"])
    require(set(months("2023-02", "2026-08")) - linked == {"2023-10"}, "Domestic paired gap")
    return mine, july["th0828"], reports, extra


def border(base, feed, july):
    prior = mapped(table(base, "supplement"), "month")
    sources = table(base, "supplement", 1)
    variants = set()
    out = {}
    for m in months("2021-07", "2026-07"):
        values = [x for x in sources if x["month"] == m]
        require(bool(values) == (m <= "2025-09"), "2021-07 through 2025-09 history")
        require(m <= "2024-05" or m in feed or m == "2026-07", "No carry forward of imports")
        first = first_source = None
        if values:
            old = prior[m]
            chosen = (int(old["prior_t"] or old["candidates_t"]),
                      int(old["prior_usd_t"] or old["candidates_usd_t"]))
            if old["status"] == "review_conflict":
                variants.add(m)
            options = [x for x in values if (int(x["total_t"]), int(x["avg_usd_t"])) == chosen]
            require(options and len({(x["aus_t"], x["br_t"]) for x in values}) == 1, "Vintage")
            if m < "2024-06":
                pick = max((v for v in options if v["source"] in SOURCES),
                           key=lambda v: SOURCES[v["source"]]["issued"])
                src = pick["source"]
                q = tuple(int(pick[j]) for j in ("total_t", "aus_t", "br_t", "avg_usd_t",
                                                "aus_usd_t", "br_usd_t"))
            if m in variants:
                first = int(next(x for x in values if x["source"] == "TH2310")["total_t"])
                first_source = "TH2310"
        if m in feed:
            x = feed[m]
            q = tuple(int(x[j]) for j in ("conc_t", "au_conc_t", "br_conc_t", "conc_usd_t",
                                          "au_usd_t", "br_usd_t"))
            src = x["trade_source"]
            if values:
                require(chosen == (q[0], q[3]) and (int(options[0]["aus_t"]), int(options[0]["br_t"]))
                        == q[1:3], "Supplement vs 291 " + m)
        if m == "2026-07":
            q, src = july, "th0828"
        require(q[0] >= q[1] + q[2] > 0 and q[1] > 0 and q[3] > 0, "Concentrate total")
        out[m] = dict(zip(COLUMNS, q, strict=True), trade_source=src, trade_issue=SOURCES[src]["issued"],
                      early=first or q[0], early_source=first_source or src)
    require(sorted(variants) == months("2023-04", "2023-06"), "Conflicting vintages")
    return out


def build(base):
    mine, july, versions, extra = extract(base)
    core, route, market, late, feed, plans, stock = [
        mapped(table(base, key), "month") for key in TABLES if key != "supplement"]
    hc = mapped(table(base, "emp_late", 1), "month")
    trade = border(base, feed, july)
    result, mismatch = {}, []
    for m in MONTHS:
        c, r = core.get(m, {}), route.get(m, {})
        if m == "2026-07":
            require(late[m]["status"] == "paired", "TH late scope")
            r = dict(sc_t=late[m]["sc"], mica_t=late[m]["mica"], salt_t=late[m]["salt"],
                     sc_pct=late[m]["sc_rate"], mica_pct=late[m]["mica_rate"], report=late[m]["report"])
        if c and r and any(float(c["lc_output_" + x + "_t"]) != float(r[y + "_t"]) for x, y in
                           zip(("spodumene", "lepidolite", "brine"), ("sc", "mica", "salt"), strict=True)):
            mismatch.append(m)
        f = feed.get(m, {})
        if f:
            require(float(f["sc_t"]) == float(r["sc_t"]) and float(f["sc_rate_pct"]) == float(r["sc_pct"])
                    and float(f["domestic_sample"]) == mine[m][2], "291 vs route and mine " + m)
        p, s, q = plans.get(m, {}), stock.get(m, {}), market.get(m, {})
        a = dict(month=m, days=calendar.monthrange(*map(int, m.split("-")))[1],
                 tax="pre" if m < "2025-01" else "post")
        a.update({k: trade.get(m, {}).get(k) for k in trade["2021-07"]})
        a["mine_issue"], a["mine_source"], a["mine"] = mine.get(m, (None,) * 3)
        a["mine_mica"] = next((v["mica"] for v in versions if v["month"] == m and
                               v["source"] == a["mine_source"]), None)
        a["th_mica"] = r.get("mica_t")
        a["rate_mica"] = r.get("mica_pct")
        a["mica_price"] = c.get("mica_cny_t")
        fields = ("source", "issued", "scope", "physical_t", "physical_half_t", "lce_t", "lce_half_t")
        observed = extra.get(m, tuple(f.get("smm_" + j) or None for j in fields))
        a.update(dict(zip(("smm_" + j for j in fields), observed, strict=True)))
        a.update(sc=c.get("lc_output_spodumene_t"),
                 other=float(c["lc_output_lepidolite_t"]) + float(c["lc_output_brine_t"]) if c else None,
                 spot=c.get("lc_spot_cny_t"), sc6=c.get("sc6_cny_t"), cpi=c.get("cpi"), fx=c.get("cfets"),
                 lfp=c.get("lfp_t"), battery=c.get("battery_install_gwh"),
                 th_sc=r.get("sc_t"), th_other=float(r["mica_t"]) + float(r["salt_t"]) if r else None,
                 rate=r.get("sc_pct"), route_source=r.get("report"),
                 national_plan=p.get("planned_t"), plan_date=p.get("release"),
                 day10=q.get("day"), real10=float(q["spot"]) / float(q["cpi"]) if q else None,
                 stock_lo=s.get("wide_change_lo"), stock_hi=s.get("wide_change_hi"),
                 stock_sign=s.get("wide_sign"), stock_sign_print=s.get("mixed_sign"), stock_issue=s.get("issued"),
                 hc_sc=hc.get(m, {}).get("sc_t"), hc_source=hc.get(m, {}).get("report"))
        result[m] = a
    require(mismatch == ["2024-06"] and len(extra) == 10, "Version and extension scope")
    return result, versions
