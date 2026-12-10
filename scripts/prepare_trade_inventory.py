#!/usr/bin/env python3
"""Prepare private SMM quantity context for a monthly DSGE observation bridge.

Only explicitly named columns are read. Independent production/date blocks in
the LC inventory export are not aligned by row position. Stock observations
remain the last reported observation in each month, not an invented month-end.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VINTAGE = "2025-10-16"
TRADE_COLUMNS = {
    "smm_lc_imports_t": "碳酸锂进口量（吨）",
    "smm_lc_exports_t": "碳酸锂出口量（吨）",
    "smm_lc_net_imports_reported_t": "碳酸锂净进口量（吨）",
}
INVENTORY_COLUMNS = {
    "smm_lc_inventory_smelters_t": "冶炼厂碳酸锂库存(吨)",
    "smm_lc_inventory_downstream_t": "下游碳酸锂库存(吨)",
    "smm_lc_inventory_other_t": "其他碳酸锂库存(吨)",
    "smm_lc_inventory_reported_total_t": "总计(右轴)",
}
MATERIAL_COLUMNS = {
    "smm_lfp_material_inventory_t": "磷酸铁锂周度库存(吨)",
    "smm_ncm_material_inventory_t": "三元材料周度库存(吨)",
}


def day(value: str) -> str:
    return datetime.fromisoformat(value).strftime("%Y-%m-%d")


def numeric(value, *, nonnegative=True):
    if value is None or value == "":
        return None
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError("Expected finite nonnegative quantity" if nonnegative else "Expected finite quantity")
    return value


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def missing_months(months: list[str]) -> list[str]:
    if not months:
        return []
    unique = set(months)
    first, last = min(unique), max(unique)
    start = int(first[:4]) * 12 + int(first[5:]) - 1
    end = int(last[:4]) * 12 + int(last[5:]) - 1
    return [f"{m // 12:04d}-{m % 12 + 1:02d}" for m in range(start, end + 1)
            if f"{m // 12:04d}-{m % 12 + 1:02d}" not in unique]


def prepare_trade(rows: list[dict]) -> tuple[list[dict], dict]:
    result, seen, mismatches = [], set(), []
    for row in rows:
        source_date = day(row["date"])
        month = source_date[:7]
        if month in seen:
            raise ValueError(f"Duplicate trade month: {month}")
        seen.add(month)
        output = {"month": month, "smm_trade_source_date": source_date}
        for target, source in TRADE_COLUMNS.items():
            output[target] = numeric(row[source], nonnegative=target != "smm_lc_net_imports_reported_t")
        imports, exports, reported = (output[k] for k in TRADE_COLUMNS)
        net = imports - exports if imports is not None and exports is not None else None
        error = net - reported if net is not None and reported is not None else None
        output.update({"smm_lc_net_imports_calculated_t": net,
                       "smm_lc_net_imports_discrepancy_t": error,
                       "smm_trade_quantity_identity_ok": abs(error) <= 1e-6 if error is not None else None})
        if error is not None and abs(error) > 1e-6:
            mismatches.append({"month": month, "calculated_minus_reported_t": error})
        result.append(output)
    result.sort(key=lambda r: r["month"])
    months = [r["month"] for r in result]
    audit = {"source_rows": len(rows), "monthly_rows": len(result),
             "first_month": months[0] if months else None, "last_month": months[-1] if months else None,
             "missing_months_unfilled": missing_months(months),
             "identity_tolerance_t": 1e-6, "identity_mismatches": mismatches,
             "value_policy": "Retain reported net and independently calculated imports minus exports; do not repair source values.",
             "money_fields_used": False, "money_unit_currency": "not_verified_not_converted"}
    return result, audit


def prepare_inventory(rows: list[dict], *, materials: bool = False) -> tuple[list[dict], dict]:
    mapping = MATERIAL_COLUMNS if materials else INVENTORY_COLUMNS
    groups, dates, discrepancies = defaultdict(list), set(), []
    for row in rows:
        observed_date = day(row["date"])
        if observed_date in dates:
            raise ValueError(f"Duplicate inventory date: {observed_date}")
        dates.add(observed_date)
        output = {"observed_date": observed_date}
        for target, source in mapping.items():
            output[target] = numeric(row[source])
        if not materials:
            components = [output[k] for k in list(INVENTORY_COLUMNS)[:3]]
            component_sum = sum(components) if all(v is not None for v in components) else None
            total = output["smm_lc_inventory_reported_total_t"]
            error = component_sum - total if component_sum is not None and total is not None else None
            output["smm_lc_inventory_component_sum_t"] = component_sum
            output["smm_lc_inventory_sum_discrepancy_t"] = error
            if error is not None and abs(error) > 1e-6:
                discrepancies.append({"date": observed_date, "components_minus_reported_total_t": error})
        groups[observed_date[:7]].append(output)
    months = sorted(groups)
    terminal = months[-1] if months else None
    result, selected_dates = [], []
    for month in months:
        if month == terminal:
            continue
        selected = max(groups[month], key=lambda r: r["observed_date"])
        observed = date.fromisoformat(selected["observed_date"])
        remaining = calendar.monthrange(observed.year, observed.month)[1] - observed.day
        output = {"month": month, **{k: v for k, v in selected.items() if k != "observed_date"}}
        prefix = "smm_materials_inventory" if materials else "smm_lc_inventory"
        output.update({f"{prefix}_observation_date": selected["observed_date"],
                       f"{prefix}_days_to_month_end": remaining,
                       f"{prefix}_source_observations_in_month": len(groups[month]),
                       f"{prefix}_method_version": f"workbook_{VINTAGE.replace('-', '')}_method_unverified",
                       f"{prefix}_structural_mapping_allowed": False})
        if materials:
            output["smm_materials_inventory_unit"] = "tonnes_of_cathode_material_not_lc"
        result.append(output)
        selected_dates.append({"month": month, "actual_observation_date": selected["observed_date"], "days_to_month_end": remaining})
    audit = {"source_rows": len(rows), "source_months": len(months), "monthly_rows": len(result),
             "first_source_date": min(dates) if dates else None, "last_source_date": max(dates) if dates else None,
             "first_selected_month": result[0]["month"] if result else None,
             "last_selected_month": result[-1]["month"] if result else None,
             "missing_source_months_unfilled": missing_months(months),
             "excluded_terminal_month": terminal,
             "terminal_month_policy": "Conservatively exclude last month of source vintage, even if its last date appears recent.",
             "aggregation": "Last reported observation within each retained month; actual date and days to calendar month end remain explicit.",
             "selected_dates": selected_dates,
             "date_column_used": "date", "independent_date_blocks_used": False,
             "stock_sum_discrepancies": discrepancies,
             "sum_policy": "Retain provider total and component sum separately; small differences may reflect rounding but are not silently repaired.",
             "structural_mapping_allowed": False,
             "measurement_unit": "tonnes_of_cathode_material" if materials else "tonnes_of_lithium_carbonate",
             "methodology_status": "Workbook vintage preserved; 2025 sample/ownership revisions require separate review before any structural interpretation."}
    return result, audit


def combine(*datasets: list[dict]) -> list[dict]:
    merged = {}
    for dataset in datasets:
        for row in dataset:
            month = row["month"]
            existing = merged.setdefault(month, {"month": month})
            overlap = (set(existing) & set(row)) - {"month"}
            if overlap:
                raise ValueError(f"Conflicting input columns: {overlap}")
            existing.update(row)
    for row in merged.values():
        row["smm_source_workbook_vintage"] = VINTAGE
        row["smm_use_layer"] = "physical_quantity_context"
    return [merged[month] for month in sorted(merged)]


def write_csv(path: Path, rows: list[dict]) -> list[str]:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if any(k != "month" and not k.startswith("smm_") for k in fields):
        raise ValueError("All context columns must use smm_ prefix")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return fields


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/processed/smm_supplement_verification_20261210")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/trade_inventory_monthly_20261210.csv")
    parser.add_argument("--audit", type=Path, default=ROOT / "references/trade_inventory_bridge_20261210.json")
    parser.add_argument("--core", type=Path, default=ROOT / "data/recovered/core_monthly_panel_2020-01_2025-09.csv")
    args = parser.parse_args()
    source_paths = {
        "trade": args.source_dir / "smm_lithium_carbonate_trade_monthly.csv",
        "lc_inventory": args.source_dir / "smm_lithium_carbonate_weekly_inventory.csv",
        "materials_inventory": args.source_dir / "smm_downstream_materials_weekly_inventory.csv",
    }
    trade, trade_audit = prepare_trade(read_csv(source_paths["trade"]))
    inventory, inventory_audit = prepare_inventory(read_csv(source_paths["lc_inventory"]))
    materials, materials_audit = prepare_inventory(read_csv(source_paths["materials_inventory"]), materials=True)
    combined = combine(trade, inventory, materials)
    fields = write_csv(args.out, combined)
    core_months = {r["month"] for r in read_csv(args.core)}
    extraction_manifest_path = args.source_dir / "manifest.json"
    extraction_manifest = (json.loads(extraction_manifest_path.read_text(encoding="utf-8"))
                           if extraction_manifest_path.exists() else {})
    registry_path = ROOT / "references/smm_extraction_manifest_20261210.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    prior_hashes = {r["file"]: r["sha256"] for r in registry["datasets"]}
    manifest_checks = []
    for item in extraction_manifest.get("datasets", []):
        candidate = args.source_dir / item["file"]
        actual_hash = sha256(candidate) if candidate.exists() else None
        manifest_checks.append({"file": item["file"], "present": candidate.exists(),
                                "matches_extraction_manifest": actual_hash == item["sha256"],
                                "matches_prior_registry": actual_hash == prior_hashes.get(item["file"])})
    coverage = {}
    for label, dataset in (("trade", trade), ("lc_inventory", inventory), ("materials_inventory", materials)):
        available = {r["month"] for r in dataset}
        coverage[label] = {"months_intersecting_core": len(core_months & available),
                           "core_months_without_this_source": sorted(core_months - available)}
    audit = {
        "checked_on": "2026-12-10", "status": "TRADE_INVENTORY_CONTEXT_PREPARED",
        "source_workbook_vintage": VINTAGE,
        "source_workbook_sha256": extraction_manifest.get("source_sha256"),
        "sources": [{"dataset": name, "file": path.name, "sha256": sha256(path)} for name, path in source_paths.items()],
        "source_verification": {"extraction_manifest_present": extraction_manifest_path.exists(),
                                "extraction_manifest_sha256": sha256(extraction_manifest_path) if extraction_manifest_path.exists() else None,
                                "export_checks": manifest_checks,
                                "all_seven_exports_match_prior_registry": len(manifest_checks) == 7 and all(r["matches_prior_registry"] for r in manifest_checks)},
        "trade": trade_audit, "lc_inventory": inventory_audit, "materials_inventory": materials_audit,
        "core": {"file": args.core.name, "sha256": sha256(args.core), "months": len(core_months)},
        "coverage_against_core": coverage,
        "combined": {"rows": len(combined), "first_month": combined[0]["month"], "last_month": combined[-1]["month"],
                     "columns": fields, "missing_months_unfilled": missing_months([r["month"] for r in combined]),
                     "output_file": args.out.name, "output_sha256": sha256(args.out), "publication": "private_transformed_vendor_observations"},
        "source_column_mapping": {"trade": TRADE_COLUMNS, "lc_inventory": INVENTORY_COLUMNS, "materials_inventory": MATERIAL_COLUMNS},
        "interpretation": [
            "Trade quantities provide context for a future open-economy physical balance; no external-payment equations have been added.",
            "LC whole-chain inventory includes different ownership stages and is not the model's upstream-owned I_t.",
            "Cathode-material inventory is product tonnes, not LC tonnes, and is not added to LC stock.",
            "No forward filling, zero filling, interpolation, conversion of unverified monetary fields, or retrospective methodology harmonization.",
            "The core monthly panel should be left joined without dropping its missing-source months.",
        ],
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "combined_months": len(combined),
                      "core_intersections": {k: v["months_intersecting_core"] for k, v in coverage.items()},
                      "trade_missing_months": trade_audit["missing_months_unfilled"],
                      "trade_identity_mismatches": trade_audit["identity_mismatches"],
                      "lc_inventory_months": len(inventory), "material_inventory_months": len(materials)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
