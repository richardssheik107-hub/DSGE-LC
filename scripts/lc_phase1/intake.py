"""Rebuild private measurement tables in a new folder. No model, imputation or expansion of the 69 periods."""

import argparse
import csv
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from mofcom_inputs import ROOT, digest, ensure, read, write_rows

TAG = "lc_phase1_intake_20261216.json"
REG = ROOT / "references" / TAG
REPORT = ROOT / "docs/validation" / TAG
MONTHS = [f"{2020 + i // 12}-{i % 12 + 1:02d}" for i in range(69)]
WEEK = "SMM碳酸锂周度产量库存&天数"
SHEETS = {
    "cathodes": (
        "SMM月度新能源金属材料产量",
        5,
        1,
        [7, 8, 12, 13, 14, 15, 16, 17, 18, 19],
        "lc_output_t hydroxide_t lfp_t lco_t ncm333_t ncm523_t ncm622_t ncm811_t lmo_t ncm_reported_t",
    ),
    "battery": ("SMM锂电池月度库存", 3, 0, [1, 2], "traction_gwh storage_gwh"),
    "ore": (
        "中国锂矿进口数据(分国别)",
        3,
        0,
        list(range(1, 15)),
        " ".join(k + "_" + x for k in ["all", "au", "br", "ca", "ng", "zw", "rw"] for x in ["t", "usd_t"]),
    ),
    "lc_inventory": (WEEK, 3, 0, [1, 2, 3, 4], "downstream_t smelter_t other_t stock_t"),
    "weekly_production": (WEEK, 3, 17, [18, 19, 20, 21], "brine_t mica_t spodumene_t total_t"),
    "inventory_days": (WEEK, 3, 36, [37, 38, 39, 40], "up_days down_days other_days total_days"),
    "materials_stock": ("SMM下游锂电材料周度库存", 3, 0, [1, 2], "lfp_stock_t ncm_stock_t"),
}
EXPECTED = [69, 32, 49, 118, 111, 109, 88]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def extracts(book):
    import openpyxl

    ensure(
        digest(book)
        == read(ROOT / "references/trade_inventory_bridge_20261210.json")["source_workbook_sha256"],
        "licensed vintage",
    )
    wb = openpyxl.load_workbook(book, read_only=True, data_only=True)
    output = {}
    try:
        for (k, (sheet, first, index, cols, fields)), count in zip(SHEETS.items(), EXPECTED, strict=True):
            a = {}
            for line, r in enumerate(wb[sheet].iter_rows(min_row=first, values_only=True), first):
                if not isinstance(r[index], datetime):
                    continue
                d = r[index].date().isoformat()
                if d[:7] not in MONTHS:
                    continue
                ensure(d not in a, d)
                row = {"date": d, "source_row": line}
                for field, idx in zip(fields.split(), cols, strict=True):
                    val = r[idx]
                    ensure(val is None or (isinstance(val, (int, float)) and val >= 0), (k, d, field))
                    row[field] = val
                if k == "cathodes":
                    row["ncm_reported_minus_four_t"] = None if r[19] is None else r[19] - sum(r[14:18])
                if k in ["lc_inventory", "weekly_production", "inventory_days"]:
                    row["total_minus_three"] = round(r[cols[-1]] - sum(r[i] for i in cols[:-1]), 5)
                a[d] = row
            ensure(len(a) == count, k)
            output[k] = [a[d] for d in sorted(a)]
    finally:
        wb.close()
    return output


def observations(home, reg):
    from bs4 import BeautifulSoup

    data = {}
    for f in reg["local_inputs"]:
        p = home / f["path"]
        ensure(digest(p) == f["sha256"], f["path"])
        data[p.name] = p
    items = {}
    for file in ["aug_ore.html", "sep_ore.html", "sep_ore_alt.html"]:
        s = BeautifulSoup(data[file].read_text(encoding="utf8"), "html.parser").get_text(strip=True)
        a = file.startswith("aug")
        mo = "2025-08" if a else "2025-09"
        patt = (
            r"2025年8月锂辉石进口总量约为([\d.]+)万吨.{0,20}?折合约为([\d.]+)万吨LCE"
            if a
            else r"2025年9月中国锂辉石进口量达([\d.]+)万实物吨.{0,20}?折合碳酸锂当量（LCE）约([\d.]+)万吨"
        )
        hit = re.search(patt, s)
        ensure(hit, file)
        row = {"month": mo, "reported_ore_10kt": float(hit[1]), "reported_LCE_10kt": float(hit[2])}
        if mo in items:
            ensure(row == items[mo], mo)
        if file != "sep_ore.html":
            num = re.search(r"锂辉石精矿进口量约为([\d.]+)万吨，占比(?:来矿总量)?([\d.]+)%", s)
            row.update(
                screened_concentrate_10kt=float(num[1]),
                printed_share_pct=float(num[2]),
                source=file,
                published=re.search("2025-..-..", s)[0],
            )
            ensure(
                abs(
                    100 * row["screened_concentrate_10kt"] / row["reported_ore_10kt"]
                    - row["printed_share_pct"]
                )
                < 1,
                mo,
            )
        items[mo] = row
    return data, list(items.values())


def page(p, n):
    b = subprocess.check_output(
        ["pdftotext", "-layout", "-enc", "UTF-8", "-f", str(n), "-l", str(n), str(p), "-"],
        stderr=subprocess.DEVNULL,
    )
    return re.sub(r"\s+", "", b.decode())


def market_check(data):
    galaxy = page(data["yh_0925.pdf"], 8)
    huatai = page(data["ht0926.pdf"], 1)
    one = re.search(r"主力2411合约下跌\d+至(\d+)元/吨", galaxy)
    two = re.search(r"2024年9月25日，碳酸锂主力合约2411开于\d+元/吨，收于(\d+)元/吨", huatai)
    qty = re.search(r"当日成交量为(\d+)手，持仓量为(\d+)手", huatai)
    ensure(one and two and qty and one[1] == two[1], "broker reports")
    bars = rows(data["market.csv"])
    review = []
    quarantine = set()
    for r in bars:
        day = r["trade_date"]
        if day == "2024-09-25" or r["settlement_flag"] != "in_range":
            reason = "day_conflict" if day == "2024-09-25" else "check_settlement"
            quarantine.add((day, r["contract"]))
            item = dict(**r, hold=reason, ht_close=None, ht_volume=None, ht_oi=None, yh_close=None)
            if day == "2024-09-25" and r["contract"] == "LC2411":
                ensure(
                    r["close_price"] != one[1] and r["volume"] != qty[1] and r["open_interest"] != qty[2],
                    "conflict not found",
                )
                item.update(ht_close=two[1], ht_volume=qty[1], ht_oi=qty[2], yh_close=one[1])
            review.append(item)
    pairs = rows(data["paired_prices.csv"])
    ensure(
        len(review) == len(quarantine) == 48 and sum(bool(r["ht_close"]) for r in review) == 1, "daily holds"
    )
    ensure(
        len(pairs) == 41 and not any((p["date"], p["contract"]) in quarantine for p in pairs), "pair overlap"
    )
    return review


def index(seq, col="month", last=False):
    d = {}
    for r in seq:
        m = r[col][:7]
        ensure(m in MONTHS and (m not in d or (last and d[m][col] < r[col])), m)
        d[m] = r
    return d


def align(data, tables):
    source = {
        k: index(t, "date", k not in ("cathodes", "battery", "ore"))
        for k, t in tables.items()
        if k in SHEETS
    }
    t = index(rows(data["月度贸易对照.csv"]))
    acid = index(rows(data["四川98%硫酸逐月核对.csv"]))
    power = index([r for r in rows(data["平段按执行日数加权_分电网.csv"]) if r["table"] == "1"])
    warrants = index(rows(data["warrants_monthly.csv"]))
    sample = index(rows(ROOT / "data/recovered/core_monthly_panel_2020-01_2025-09.csv"))
    printed = index(tables["ore_releases"])
    ensure(
        abs(source["ore"]["2025-08"]["all_t"] / 10000 - printed["2025-08"]["screened_concentrate_10kt"])
        < 0.5,
        "August scale",
    )
    joined = []
    for m in MONTHS:
        q = source["cathodes"][m]
        ensure(q["lc_output_t"] == float(sample[m]["lc_output_total_t"]), m)
        p = power.get(m, {})
        w = warrants.get(m, {})
        inv = source["lc_inventory"].get(m, {})
        days = source["inventory_days"].get(m, {})
        bat = source["battery"].get(m, {})
        mat = source["materials_stock"].get(m, {})
        ore = source["ore"].get(m, {})
        r = {
            "month": m,
            "lc_output_t": q["lc_output_t"],
            "lfp_t": q["lfp_t"],
            "ncm_reported_t": q["ncm_reported_t"],
            "lco_t": q["lco_t"],
            "lmo_t": q["lmo_t"],
            "battery_install_gwh": sample[m]["battery_install_gwh"],
            "M_t": t[m]["supplement_M_t"],
            "X_t": t[m]["supplement_X_t"],
            "net_calc_t": t[m]["supplement_net_calculated_t"],
            "trade_source": t[m]["supplement_source"],
            "un_M_estimated": t[m]["un_M_estimated"] if t[m]["supplement_source"] == "UN_world" else None,
            "concentrate_book_t": ore.get("all_t"),
            "concentrate_book_usd_t": ore.get("all_usd_t"),
            "concentrate_rounded_10kt": printed.get(m, {}).get("screened_concentrate_10kt"),
            "inventory_on": inv.get("date"),
            "stock_t": inv.get("stock_t"),
            "smelter_t": inv.get("smelter_t"),
            "inventory_days_on": days.get("date"),
            "up_days": days.get("up_days"),
            "down_days": days.get("down_days"),
            "warrants_on": w.get("date"),
            "warrants_lots": w.get("registered_warrants"),
            "materials_on": mat.get("date"),
            "lfp_stock_t": mat.get("lfp_stock_t"),
            "ncm_stock_t": mat.get("ncm_stock_t"),
            "traction_stock_gwh": bat.get("traction_gwh"),
            "storage_stock_gwh": bat.get("storage_gwh"),
            "acid98_cny_t": acid[m]["acid98_cny_t"],
            "acid_as_of": acid[m]["as_of"],
            "acid_published": acid[m]["published"],
            "acid_mom_status": acid[m]["mom_status"],
            "grid_sc_flat_cny_kwh": p.get("SC_flat_cny_kwh"),
            "grid_dz_flat_cny_kwh": p.get("DZ_flat_cny_kwh"),
        }
        joined.append(r)
    return joined


def replay(home, book, out):
    reg = read(REG)
    data, ore = observations(home, reg)
    tables = extracts(book)
    tables["ore_releases"] = ore
    tables["quote_review"] = market_check(data)
    tables["monthly_context"] = align(data, tables)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, records in tables.items():
        path = out / (name + ".csv")
        write_rows(path, records)
        files[path.name] = {"rows": len(records), "sha256": digest(path)}
    monthly = tables["monthly_context"]
    return {
        "source_sha256": digest(REG, True),
        "files": files,
        "nonmissing": {k: sum(r[k] not in (None, "") for r in monthly) for k in monthly[0]},
        "original_book_additional_fields": True,
        "monthly_ncm_totals_absent": [r["month"] for r in monthly if r["ncm_reported_t"] is None],
        "nonadditive_NCM": sum(r["ncm_reported_minus_four_t"] not in (None, 0) for r in tables["cathodes"]),
        "weekly_nonadditive": {
            k: sum(r["total_minus_three"] != 0 for r in tables[k])
            for k in ("weekly_production", "inventory_days", "lc_inventory")
        },
        "checks": {
            "quarantine_whole_day": "2024-09-25",
            "affected_bars": 12,
            "LC2411_broker_closes_agree": True,
            "other_settlements_for_review": 36,
            "previous_pairs_affected": 0,
        },
        "months": 69,
        "structural_inputs_changed": False,
    }


def verify():
    reg = read(REG)
    d = read(REPORT)
    ensure(
        d["source_sha256"] == digest(REG, True)
        and d["months"] == len(MONTHS)
        and not d["structural_inputs_changed"],
        "summary",
    )
    ensure(len({s["path"] for s in reg["local_inputs"]}) == len(reg["local_inputs"]), "paths")
    for r in reg["local_inputs"]:
        ensure(
            ".." not in Path(r["path"]).parts
            and not Path(r["path"]).is_absolute()
            and re.fullmatch("[0-9a-f]{64}", r["sha256"]),
            r["path"],
        )
    for k, v in reg["audits"].items():
        ensure(digest(ROOT / k, True) == v, k)
    ensure([d["files"][k + ".csv"]["rows"] for k in SHEETS] == EXPECTED, "rows")
    ensure(
        [
            d["nonmissing"][k]
            for k in (
                "lfp_t",
                "ncm_reported_t",
                "concentrate_book_t",
                "stock_t",
                "warrants_lots",
                "grid_sc_flat_cny_kwh",
            )
        ]
        == [69, 63, 49, 28, 22, 34],
        "coverage",
    )
    ensure(
        d["checks"]["previous_pairs_affected"] == 0 and d["files"]["quote_review.csv"]["rows"] == 48, "holds"
    )
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["home", "workbook", "out"]:
        parser.add_argument("--" + k, type=Path)
    a = parser.parse_args()
    d = verify()
    if a.home or a.workbook or a.out:
        ensure(all([a.home, a.workbook, a.out]), "supply --home --workbook --out together")
        ensure(replay(a.home, a.workbook, a.out) == d, "replay failed")
    print(json.dumps({"months": 69, "local_replay": bool(a.home)}))
