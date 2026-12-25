"""Rebuild the two fixed descriptive calendars from the reviewed workbooks."""
from __future__ import annotations

import calendar
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .record import (ROOT, VERIFY, close, digest, mapped, months, read, require, rows)

DESIGN = ROOT / "references/lc_evidence_emp_inputs_20261225.json"
PLAN = read(DESIGN)
CALENDAR = months(*PLAN["core"])
COST = months(*PLAN["cost"])
CORE_META = ROOT / "references/core_panel_verification_20261210.json"
COST_META = ROOT / "references/cost_proxy_audit_20261210.json"
FRED_META = ROOT / "references/fred_verification_20261210.json"
OBS_META = VERIFY / "monthly_observations_20261210.json"
FX_META = VERIFY / "official_auxiliary_replay_20261210.json"
CORE = ROOT / "data/recovered/core_monthly_panel_2020-01_2025-09.csv"
FRED = ROOT / "data/recovered/usd_cny_fred_exchus_2020-01_2025-09.csv"
NBS = ROOT / "data/public_downloads/nbs_monthly_price_indices.csv"
CHAIN = ROOT / "data/derived/nbs_monthly_chain_2020-01_2026-11.csv"
FX = ROOT / "data/public_downloads/local_only"
FILES = [DESIGN, CORE_META, COST_META, FRED_META, OBS_META, FX_META, NBS, CHAIN,
         ROOT / "scripts/verify_core_workbooks.py", ROOT / "scripts/prepare_cost_proxy.py",
         Path(__file__).resolve()]


def macro(core, folder):
    """Check all daily CFETS observations in the target window and recreate CPI."""
    from scripts.prepare_cost_proxy import cpi_chain

    obs = read(OBS_META)["base"]
    for path in (CORE, NBS):
        require(digest(path, True) == obs["source_hashes"][path.relative_to(ROOT).as_posix()],
                "Frozen core or CPI source changed")
    require(digest(CHAIN, True) == obs["public_derived_sha256"], "NBS chain changed")
    cpi = cpi_chain(rows(NBS))
    chain = mapped(rows(CHAIN), "month")
    fred_review = read(FRED_META)["verification"]
    require(digest(FRED, True) == fred_review["target_sha256"] and
            digest(CORE, True) == fred_review["core_panel_sha256"], "EXCHUS source changed")
    fred = mapped(rows(FRED), "month")
    require(list(fred) == CALENDAR, "EXCHUS calendar")
    for m in CALENDAR:
        close(cpi[m], float(chain[m]["cpi_chain_2020_01"]), 1.e-10)
        require(fred[m]["unit"] == "CNY_per_USD" and
                float(fred[m]["usd_cny"]) == float(core[m]["usd_cny_fred_exchus_monthly_avg"]),
                "EXCHUS units or join")
    registry = read(FX_META)["normalized_files"]
    fx = {}
    digests = {}
    for freq in ("daily", "monthly"):
        name = f"usd_cny_cfets_pbc_{freq}.csv"
        sha = next(r["sha256"] for r in registry if Path(r["path"]).name == name)
        key = "date" if freq == "daily" else "month"
        fx[freq] = mapped([r for r in rows(folder / name, sha) if r[key][:7] in core], key)
        digests[name] = sha
    require(sorted(fx["monthly"]) == CALENDAR, "Incomplete FX calendar")
    parity = {d: float(r["cny_per_usd"]) for d, r in fx["daily"].items()}
    avg = {}
    for m in CALENDAR:
        records = sorted(d for d in parity if d[:7] == m)
        monthrow = fx["monthly"][m]
        require(monthrow["month_in_progress"] == "False" and
                len(records) == int(monthrow["n_numeric"]) == int(monthrow["n_source_dates"])
                and records[-1] == monthrow["last_source_date"], "FX observation count")
        avg[m] = float(monthrow["mean"])
        close(fmean(parity[d] for d in records), avg[m], 1.e-11)
    return cpi, parity, avg, digests


def vendors(folder, core):
    """Check 897 core cells and both battery vintages. Recover daily FX join keys."""
    from scripts import verify_core_workbooks as v

    reviewed = read(CORE_META)
    require(digest(CORE, True) == reviewed["core_sha256"], "Core SHA256")
    books = reviewed["sources"]
    prices, lfp, checks = {}, {}, []
    for role in ("smm", "battery_old", "battery_new"):
        book, src = v.load_source(folder / books[role]["file_name"], role)
        try:
            require(src == books[role], f"Original {role} workbook")
            if role != "smm":
                checks.extend(v.read_battery(book, core, role)[0])
                continue
            checks.extend(v.read_prices(book, core)[0])
            checks.extend(v.read_output(book, core)[0])
            s = book[v.OUTPUT_SHEET]
            require((s["M3"].value, s["M4"].value) == ("实物吨", "磷酸铁锂（吨）"),
                    "LFP unit or product")
            for row in s.iter_rows(min_row=8, max_col=13, values_only=True):
                d = v.observation_date(row[1])
                if d and (m := d.strftime("%Y-%m")) in core:
                    require(m not in lfp and v.number(row[12]) and row[12] > 0, "LFP monthly production")
                    lfp[m] = row[12]
            s = book[v.PRICE_SHEET]
            require(s["S3"].value == "锂云母 （Li2O:2.0%-2.5%,元/吨）", "Mica grade")
            for row in s.iter_rows(min_row=4, max_col=19, values_only=True):
                d = v.observation_date(row[1])
                if not d or (date := d.strftime("%Y-%m-%d"))[:7] not in core:
                    continue
                require(date not in prices and v.number(row[5]) and row[5] > 0, "SC6 daily price")
                if date[:7] in COST:
                    require(v.number(row[18]) and row[18] > 0, "Mica daily price")
                prices[date] = (row[5], row[18])
        finally:
            book.close()
    require(len(prices) == reviewed["daily_prices"]["target_daily_dates"]
            and sorted(lfp) == CALENDAR, "Quote or LFP coverage")
    require(all(c["passed"] and c["compared_months"] == 69 for c in checks)
            and len({c["field"] for c in checks}) == 13 and len(checks) == 16, "Core replay")
    return prices, lfp, books


def route_costs(folder, cpi):
    from scripts.prepare_cost_proxy import read_workbook, monthly_costs

    review = read(COST_META)
    raw, src = read_workbook(folder / review["source"]["file"])
    require(src == review["source"], "Cost workbook or source cell definitions")
    monthly = monthly_costs(raw, cpi)
    for r, old in zip(monthly, review["monthly_coverage"], strict=True):
        require({k: r[k] for k in old} == old, "Cost coverage changed")
    cc = {(r["month"], r["route"]): r for r in monthly if r["main_sample"]}
    require(len(cc) == 70 and sorted({m for m, _ in cc}) == COST, "Cost calendar")
    return cc


def assemble(folder, fx=FX):
    core = mapped(rows(CORE), "month")
    require(list(core) == CALENDAR, "Core must have 69 consecutive levels")
    cpi, parity, avg, digests = macro(core, fx)
    daily, lfp, books = vendors(folder, core)
    costs = route_costs(folder, cpi)
    matched = defaultdict(list)
    mica = defaultdict(list)
    for d, (ore, quote) in sorted(daily.items()):
        if d in parity:
            matched[d[:7]].append(ore * parity[d])
        if d[:7] in COST:
            mica[d[:7]].append(quote)
    require(sorted(matched) == CALENDAR and sorted(mica) == COST, "Missing quote month")
    panel = []
    for m in CALENDAR:
        row = dict(core[m])
        total = sum(float(row[f"lc_output_{k}_t"]) for k in ("spodumene", "lepidolite", "brine"))
        row.update(days=calendar.monthrange(*map(int, m.split("-")))[1],
                   primary_t=total, lfp_t=lfp[m], cpi=cpi[m], cfets=avg[m],
                   sc6_cny_t=fmean(matched[m]), sc6_matched_days=len(matched[m]),
                   mica_cny_t=fmean(mica[m]) if m in COST else None)
        for route in ("spodumene", "lepidolite"):
            r = costs.get((m, route), {})
            row[f"cost_{route}_cny_t"] = r.get("nominal_cost_mean_cny_t")
            row[f"cost_{route}_last_cny_t"] = r.get("nominal_cost_last_cny_t")
            row[f"cost_{route}_days"] = r.get("n_cost_quotes")
            row[f"cost_{route}_last_date"] = r.get("last_cost_quote_date")
        panel.append(row)
    counts = {route: sum(r["n_cost_quotes"] for (_, name), r in costs.items() if name == route)
              for route in ("spodumene", "lepidolite")}
    return panel, dict(core_sha256_lf=digest(CORE, True), fred_sha256_lf=digest(FRED, True),
                       cfets_sha256=digests, workbooks={k: r["sha256"] for k, r in books.items()},
                       distinct_core_cells=897, calendar=[len(panel), len(COST)],
                       sc6_days=len(daily), unmatched_fx=sorted(set(daily) - set(parity)),
                       cost_quotes=counts, lfp_months=len(lfp))
