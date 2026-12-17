"""Offline supplement. Write private evidence separately from the frozen 17 Dec panel."""
import argparse
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
import re

from .record import (VERIFY, digest, finish, intake, mapped, measurement, months, private_directory,
                     read, require, rows)

LAST = "2025-09"
SNAP = VERIFY / "lc_evidence_phase1_20261217.json"


def statements(page):
    # Column count and page title are checked by each caller.
    for line in page.splitlines():
        if not re.match(r"^20\d\d/\d{1,2}/\d{1,2} ", line):
            continue
        key, *fields = line.split()
        yield date(*map(int, key.split("/"))).isoformat(), fields


def extract(home, raw):
    import pypdfium2 as pdf
    known = {x["key"]: x for x in measurement(home, "来源索引.csv")}
    archive = home / "来源原件"
    new = ("20250506", "20250509", "20250820", "20251014", "20251027", "20251111")
    sources = {k: archive / (k+".pdf") for k in ("TH2310", "TH2310B", "TH2406", "TH2509", "TH2603")}
    sources.update({k: raw / ("TH_"+k+".pdf") for k in new})
    fields = ("total_t", "sc_t", "mica_t", "salt_t", "recycle_t",
              "util_pct", "oh_pct", "sc_pct", "mica_pct", "salt_pct")
    ore, daily, route, imports, provenance = [], [], [], [], []
    for code, p in sources.items():
        m = read(raw / (p.name+".meta.json")) if code in new else known[code]
        require(m["sha256"] == digest(p), p.name)
        provenance.append(dict(source=code, file=p.name, url=m["url"], sha256=m["sha256"]))
        with pdf.PdfDocument(p) as d:
            def page(n):
                pg = d[n-1]
                try:
                    return pg.get_textpage().get_text_range().replace("\r", "")
                finally:
                    pg.close()
            s = page(7)
            require("进口均价" in s and "澳大利亚" in s and "巴西" in s and "美元" in s, "Ore header")
            for day, v in statements(s):
                if day[:7] <= LAST:
                    require(len(v) == 6, f"Ore shape {code} {day}")
                    ore.append(dict(month=day[:7], source=code, page=7, total_t=int(v[0]),
                                    avg_usd_t=int(v[3]), aus_t=v[1], br_t=v[2], aus_usd_t=v[4], br_usd_t=v[5]))
            np = 11 if code in ("TH2310", "TH2310B", "TH2406") else 12
            sc = page(np)
            require(all(k in sc for k in ("生产成本", "锂辉石制", "低品位云母", "高品位云母")), "Cost header")
            for day, v in statements(sc):
                if day[:7] > LAST:
                    continue
                require(len(v) == 6, f"Cost shape {code} {day}")
                values = [int(x) if re.fullmatch("-?[0-9]+", x) else None for x in v]
                a, b, c, f, g, h = values
                mark = "incomplete"
                if None not in values:
                    mark = ("same_positive_sum" if a+f == b+g == c+h > 0 else
                            "zero_sum" if a+f == b+g == c+h == 0 else "different_sums")
                daily.append(dict(day=day, source=code, page=np, sc_cost=a, low_mica_cost=b, high_mica_cost=c,
                                  sc_profit=f, low_mica_profit=g, high_mica_profit=h, check=mark, raw=" ".join(v)))
            if code not in ("20251014", "20251027", "20251111"):
                continue
            qty, util, imp = (page(j) for j in (14, 15, 16))
            require("分原料" in qty and "回收" in qty and "锂辉石" in util and "盐湖" in util and
                    "开工率" in util and "阿根廷 智利" in imp, "Columns")
            u = dict(statements(util))
            for day, v in statements(qty):
                if day[:7] > LAST:
                    continue
                require(len(v) == 7 and len(u[day]) == 5, "Route shape")
                row = dict(zip(fields, map(int, [v[0], *v[3:], *u[day]]), strict=True))
                require(all(0 <= row[k] <= 100 for k in fields[5:]), "Rate bounds")
                residual = sum(row[k] for k in fields[1:5]) - row["total_t"]
                route.append(dict(month=day[:7], source=code, pages="14/15", **row, difference_t=residual))
            for day, v in statements(imp):
                if "2025-01" <= day[:7] <= LAST:
                    total, arg, chl = map(int, v)
                    require(total >= arg + chl > 0, "Origin weights")
                    imports.append(dict(month=day[:7], source=code, page=16, total_t=total,
                                        argentina_t=arg, chile_t=chl, residual_t=total-arg-chl))
    return ore, daily, route, imports, provenance


def mirror(raw, imp):
    result = []
    for month in months("2025-01", LAST):
        stamp = month.replace("-", "")
        domestic = read(raw/f"CN_156_{stamp}_{stamp}.json")
        require(not domestic["data"] and not domestic["error"], "Check new CN observations")
        for country, code in [("argentina", 32), ("chile", 152)]:
            p = raw / f"mirror_{code}_{stamp}_{stamp}.json"
            obj = read(p)
            require(not obj["error"] and len(obj["data"]) == obj["count"] <= 1, "Response")
            obs = obj["data"][0] if obj["data"] else {}
            if obs:
                for key, value in dict(period=stamp, flowCode="X", cmdCode="283691", reporterCode=code,
                                       partnerCode=156, partner2Code=0, motCode=0, customsCode="C00",
                                       typeCode="C", freqCode="M", isNetWgtEstimated=False).items():
                    require(obs[key] == value, f"UN dimension {key}")
                require(obs["primaryValue"] == obs["fobvalue"] > 0 and obs["netWgt"] > 0, "UN units")
                require(obs["isReported"] != obs["isAggregate"], "Review return flags")
            w = obs["netWgt"]/1000 if obs else None
            x = imp[month][country+"_t"]
            result.append(dict(month=month, exporter=country, cn_arrival_t=x, mirror_departure_t=w,
                               fob_usd=obs.get("fobvalue"), fob_usd_t=obs["fobvalue"]/w if w else None,
                               reported=obs.get("isReported"), aggregate=obs.get("isAggregate"),
                               raw=p.name, sha256=digest(p), status="no_row" if not obs else
                               "reported" if obs["isReported"] else "aggregate"))
    return result


def build(home, raw):
    ore, cost, route, imports, sources = extract(home, raw)
    prior = mapped(intake(home, "monthly_context.csv"), "month")
    base = mapped(measurement(home, "开工与产量.csv"), "month")
    ow = defaultdict(list)
    for v in ore:
        ow[v["month"]].append(v)
    combined = []
    for m in prior:
        a = prior[m]
        old = (int(a["concentrate_book_t"]), int(a["concentrate_book_usd_t"])) if a["concentrate_book_t"] else None
        vals = {(x["total_t"], x["avg_usd_t"]) for x in ow[m]}
        one = next(iter(vals)) if len(vals)==1 else None
        new = not old and one is not None and len({r["source"] for r in ow[m]}) >= 2
        label = ("overlap_match" if one == old else "review_conflict") if old else (
            "candidate" if new else "unresolved")
        combined.append(dict(month=m, prior_t=old[0] if old else None, prior_usd_t=old[1] if old else None,
                             report_t=one[0] if one else None, report_usd_t=one[1] if one else None,
                             publications=len(ow[m]), status=label,
                             candidates_t=one[0] if new else None, candidates_usd_t=one[1] if new else None,
                             source_codes="|".join(x["source"] for x in ow[m])))
    r_by = defaultdict(dict)
    for r in route:
        m = r["month"]
        mismatch = [k for k in ("total_t", "sc_t", "mica_t", "salt_t", "recycle_t",
                                "util_pct", "sc_pct", "mica_pct", "salt_pct") if int(base[m][k]) != r[k]]
        r["different_fields"] = "|".join(mismatch)
        require(r["source"] not in r_by[m], "Duplicate route")
        r_by[m][r["source"]] = r
    years = measurement(home, "开工率版本.csv")
    from_prior = defaultdict(set)
    for r in years:
        if r["reliable_pair"]=="True":
            from_prior[r["month"]].add(r["key"])
    windows = []
    calendar = sorted(m for m in base if base[m]["key"])
    for a,b in zip(calendar, calendar[1:]):
        require(len(months(a,b))==2, "Nonadjacent changes")
        t = from_prior[a] & from_prior[b]
        u = set(r_by[a]) & set(r_by[b])
        matching = [id_ for id_ in sorted(u) if all(
            not (set(r_by[m][id_]["different_fields"].split("|")) & {"total_t", "sc_t", "sc_pct"})
            for m in (a,b))]
        windows.append(dict(month=b, previous=a, old="|".join(sorted(t)), new="|".join(sorted(u)),
                            match_Q_total_Q_sc_U_sc="|".join(matching), newly_covered=bool(matching and not t)))
    used = {}
    for x in imports:
        prev = used.setdefault(x["month"], x)
        require(all(x[k]==prev[k] for k in ("total_t", "argentina_t", "chile_t")), "Import vintages")
        require(abs(float(prior[x["month"]]["M_t"]) - x["total_t"]) <= 0.5, "Reported import precision")
    mir = mirror(raw, used)
    price = defaultdict(set)
    for x in cost:
        price[x["day"]].add(tuple(x[k] for k in ("sc_cost","low_mica_cost","high_mica_cost")))
    complete = [k for k,v in price.items() if len(v)==1 and all(x and x>0 for x in next(iter(v)))]
    day_table = []
    for day in sorted(price):
        hits = [x for x in cost if x["day"] == day]
        trio = next(iter(price[day])) if day in complete else [None]*3
        day_table.append(dict(day=day, sc_cost=trio[0], low_mica_cost=trio[1], high_mica_cost=trio[2],
                              publications=len(hits), kept_cost_only=day in complete,
                              sources="|".join(x["source"] for x in hits)))
    stats = dict(ore_counts=dict(Counter(x["status"] for x in combined)),
                 ore_covered_months=[x["month"] for x in combined if x["status"]=="candidate"],
                 survey_months=sum(bool(v) for v in r_by.values()), paired_reports=len(route), prior_common=sum(bool(x["old"]) for x in windows),
                 new_common=[x["month"] for x in windows if x["newly_covered"]],
                 has_common=sum(bool(x["old"] or x["match_Q_total_Q_sc_U_sc"]) for x in windows),
                 report_differences=sum(bool(x["different_fields"]) for x in route),
                 cost_vintages=len(cost), cost_distinct_days=len(price), valid_cost_only_days=len(complete),
                 cost_month_coverage=dict(sorted(Counter(d[:7] for d in complete).items())),
                 cost_checks_by_vintage=dict(Counter(x["check"] for x in cost)),
                 mirror=dict(Counter(x["status"] for x in mir)), country_months=len(mir), cn_un_months=0)
    return stats, {"锂精矿月度补充.csv":combined, "锂精矿各版.csv":ore, "工艺复核.csv":route,
                   "跨月同版检验.csv":windows, "分来源进口.csv":imports, "对华出口镜像.csv":mir,
                   "三工艺成本原列.csv":cost, "三工艺成本按日.csv":day_table, "报告来源.csv":sources}


def registry(folder):
    main = folder / "产量与进出口"
    raw = main / "原件"
    data = []

    def register(group, name, url, sha, stamp, status, freq, unit, scope, note):
        base = folder / group
        require(url.startswith(("https://", "http://")), "Missing URL")
        if sha:
            p = (base / name).resolve()
            require(p.is_relative_to(base.resolve()) and digest(p) == sha, f"Changed source {name}")
        data.append(dict(group=group, file=name, url=url, sha256=sha, utc=stamp,
                         status=status, frequency=freq, unit=unit, scope=scope, check=note))
    for path in sorted(raw.glob("*.meta.json")):
        rec = read(path)
        name = rec["name"]
        state = rec["status"]
        note = rec.get("note", "")
        if state == "saved":
            if name.endswith(".json") and note == "rows=0":
                state = "no_rows"
            elif name == "thhome.html":
                state = "redirect_only"
            elif name.endswith(".pdf"):
                state = "report"
            else:
                state = "reference"
        register(main.name, "原件/"+name, rec["url"], rec["sha256"], rec["utc"], state,
                 rec["frequency"], rec["unit"], rec["subject"], note)
    g = "投入与时点"
    for r in rows(folder/g/"原件来源与质量.csv"):
        register(g, "原件/"+r["file"], r["url"], r["sha256"], r["utc"], r["status"] or "unavailable",
                 r["frequency"], r["unit"], r["scope"], r["check"])
    g = "期货与报价"
    for r in rows(folder/g/"manifest.csv"):
        register(g, r["file"], r["url"], r["sha256"], r["utc"], r["status"],
                 r["frequency"], r["unit"], r["coverage"], r["check"])
    for g, csv in [("企业与气价", "01_来源与排除清单.csv"), ("企业生产补充", "01_来源与用途.csv")]:
        for r in rows(folder/g/csv):
            register(g, r.get("本地文件",r["文件"]), r["URL"], r["SHA256"], r["下载UTC"], "report",
                     r.get("频率","各期公告"), "原表单位见对应分项", r.get("期间",r.get("时段简码")),
                     r.get("处理",r.get("核查说明")))
    return data


def extra_checks(home, folder):
    # Keep only strictly earlier published changes on the forecast side of the split.
    fixed = home / "第一阶段交付_20261217"
    first = read(SNAP)["local_sha256"]
    quotes = rows(fixed/"待核同日报价.csv", first["待核同日报价.csv"])
    prior = mapped(rows(fixed/"已发布前值.csv", first["已发布前值.csv"]), "month")
    contracts = rows(fixed/"合约配对.csv", first["合约配对.csv"])
    ash = folder/"投入与时点"
    weekly = mapped(rows(ash/"21个报价日可见的纯碱周环比.csv"), "month")
    detail = rows(ash/"全国纯碱硫酸周度及可见性.csv")
    seen = []
    for q in quotes:
        m = q["month"]
        a, v = weekly[m], prior[m]
        require(v["day"] == a["day"] == q["day"], "Mismatched quote dates")
        require(v["prior_stamp"][:10] < q["day"] and a["latest_release_day"] < q["day"], "Not dated")
        require(a["nominal_level_verified"] == "False", "Reassess cost levels")
        seen.append(dict(month=m, day=q["day"], previous=v["previous"], prior_stamp=v["prior_stamp"],
                         prior_mom_pct=v["prior_mom_pct"], ash_week=a["latest_friday"],
                         ash_release=a["latest_release_day"], ash_pct=a["latest_pct"],
                         all_prior_rates=a["all_prior_rates_known"], source=a["source"]))
    gx = folder/"期货与报价"
    margin = rows(gx/"margin_39_evidence.csv")
    common = {(x["contract"], x["date"]) for x in contracts if x["status"] == "matched"}
    require(len(margin) == len(common) and {(x["contract"], x["date"]) for x in margin} == common, "Margin keys")
    checks = rows(gx/"fixed39.csv")
    require(common == {(x["contract"], x["trade_date"]) for x in checks}, "Fixed replay keys")
    require(all(x["same_settlement_diagnostic"]=="True" and x["same_volume"]=="True" for x in checks),
            "Trade-day test")
    expiries = rows(gx/"expiry_crosscheck.csv")
    require({(r["contract"],r["end_proxy"]) for r in expiries}
            == {(r["contract"],r["end_proxy"]) for r in contracts}, "Expiry coverage")
    firms = folder/"企业生产补充"
    quarters = rows(firms/"03_蓝科单季差分.csv")
    require([r["季度"] for r in quarters] == [str(2022+i//4)+"Q"+str(1+i%4) for i in range(15)], "Quarters")
    discrep = [r["季度"] for r in quarters if r["库存对照"]=="超出显示精度"]
    info = read(ash/"核查汇总.json")
    require(len(weekly)==len(seen)==21 and info["n_available_all_prior"] ==
            sum(x["all_prior_rates"]=="True" for x in seen), "Soda publication counts")
    require(len(detail)==300, "Weekly register")
    return dict(ash={k:info[k] for k in ("core_fridays", "n_core_with_report", "n_core_ash_date_numeric",
                "n_core_ash_level_and_rate_agree", "n_added_weeks", "absolute_price_asof_confirmed",
                "n_available_all_prior", "n_available_final_prior", "n_available_latest")},
                firms=dict(quarters=len(quarters), inventory_discrepancies=discrep),
                fixed=dict(dates=len(common), end_dates=len(set(x["contract"] for x in expiries)),
                           margin_same_report=sum(bool(r["reported_exchange_pct"]) for r in margin),
                           separate_rule=sum(bool(r["separate_reference_pct"]) for r in margin),
                           authenticated_exchange_series=False)), seen


def run(home, out):
    base = home / "缺口补采_20261217"
    stats, tables = build(home, base/"产量与进出口"/"原件")
    add, dated = extra_checks(home, base)
    logs = registry(base)
    stats.update(add)
    stats["unchanged_scope"] = "New versions and observations only. No same-line monthly costs, real-time cost history or direct exchange tape."
    verified = {}
    for key, pattern in [("企业与气价", "*.csv"), ("企业生产补充", "*.csv"), ("期货与报价", "*.csv"),
                         ("投入与时点", "*.csv"), ("投入与时点", "核查汇总.json")]:
        for p in sorted((base/key).glob(pattern)):
            verified[key+"/"+p.name] = digest(p)
    stats["tables_read_or_catalogued"] = verified
    require(all(r["sha256"] for r in logs if r["status"] in ("report","reference","retrieved")), "Missing hash")
    stats["attempts"] = dict(Counter(x["group"] for x in logs))
    stats["unique_files_with_hash"] = len(set(x["sha256"] for x in logs if x["sha256"]))
    stats["baseline"] = digest(SNAP, True)
    stats["code_lf"] = digest(Path(__file__), True)
    stats["frozen_panel_changed"] = False
    stats["estimated"] = False
    tables.update({"严格前值与纯碱周变动.csv":dated, "全部来源登记.csv":logs})
    return finish(private_directory(out), stats, tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.home, args.out)["attempts"])
