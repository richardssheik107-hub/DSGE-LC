#!/usr/bin/env python3
"""Prepare route-specific SMM cost proxies without changing DSGE parameters.

Raw and transformed vendor observations are written to ignored ``data/processed/`` by
default. The optional audit contains coverage, source hashes and diagnostic
coefficients, never the daily/monthly cost observations or regression residuals.
Workbook extraction needs openpyxl; CSV input and all calculations use numpy
and the standard library. See docs/21_cost_proxy_preparation_20261210.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHEET = "SMM锂冶炼利润"
ROUTES = {
    "lepidolite": {"cost": "外购锂云母精矿成本(元/吨)", "margin": "锂云母生产毛利(元/吨)", "cost_col": "B", "margin_col": "D"},
    "spodumene": {"cost": "外购锂辉石精矿成本(元/吨)", "margin": "锂辉石生产毛利(元/吨)", "cost_col": "C", "margin_col": "E"},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def month_number(month: str) -> int:
    dt = datetime.strptime(month, "%Y-%m")
    if dt.strftime("%Y-%m") != month:
        raise ValueError(f"Invalid YYYY-MM month: {month}")
    return dt.year * 12 + dt.month - 1


def number(value, *, positive: bool = False):
    if value is None or value == "":
        return None
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("Expected finite positive cost" if positive else "Expected finite number")
    return value


def date_text(value) -> str:
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d")


def validate_daily(rows: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for row in rows:
        day = date_text(row["date"])
        route = row["route"]
        if route not in ROUTES:
            raise ValueError(f"Unknown route: {route}")
        key = (day, route)
        if key in seen:
            raise ValueError(f"Duplicate date/route: {key}")
        seen.add(key)
        result.append({**row, "date": day, "cost": number(row["cost"], positive=True),
                       "margin": number(row.get("margin"))})
    if not result:
        raise ValueError("No dated cost records")
    return sorted(result, key=lambda r: (r["date"], r["route"]))


def read_workbook(path: Path) -> tuple[list[dict], dict]:
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError("Workbook input requires openpyxl; alternatively use --daily-csv from the existing extractor") from exc
    values = openpyxl.load_workbook(path, read_only=True, data_only=True)
    formulas = openpyxl.load_workbook(path, read_only=True, data_only=False)
    try:
        sheet, formula_sheet = values[SHEET], formulas[SHEET]
        for route in ROUTES.values():
            for kind in ("cost", "margin"):
                if sheet[f"{route[kind + '_col']}1"].value != route[kind]:
                    raise ValueError(f"Unexpected source header: {route[kind]}")
        rows = []
        formula_counts = {"cost": 0, "margin": 0}
        for raw, formula_row in zip(sheet.iter_rows(min_row=2, max_col=5),
                                    formula_sheet.iter_rows(min_row=2, max_col=5)):
            if raw[0].value is None:
                if any(cell.value is not None for cell in raw[1:]):
                    raise ValueError(f"Value without source date at row {raw[0].row}")
                continue
            for route_id, spec in ROUTES.items():
                item = {"date": raw[0].value, "route": route_id, "source_row": raw[0].row}
                for kind in ("cost", "margin"):
                    column = ord(spec[kind + "_col"]) - ord("A")
                    item[kind] = raw[column].value
                    if formula_row[column].data_type == "f":
                        formula_counts[kind] += 1
                        if item[kind] is None:
                            raise ValueError(f"Missing cached formula value at {formula_row[column].coordinate}")
                rows.append(item)
        provenance = {"kind": "user_supplied_workbook", "file": path.name, "sha256": sha256(path),
                      "sheet": SHEET, "date_column": "A", "routes": ROUTES,
                      "formula_cell_count_in_selected_columns": formula_counts,
                      "cost_reconstructed_from_spot_minus_margin": False}
        return validate_daily(rows), provenance
    finally:
        values.close()
        formulas.close()


def read_daily_csv(path: Path) -> tuple[list[dict], dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        date_col = "date" if "date" in reader.fieldnames else "日期"
        required = {date_col} | {v["cost"] for v in ROUTES.values()} | {v["margin"] for v in ROUTES.values()}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = [{"date": r[date_col], "route": route, "cost": r[spec["cost"]],
                 "margin": r[spec["margin"]], "source_row": i}
                for i, r in enumerate(reader, 2) for route, spec in ROUTES.items()]
    return validate_daily(rows), {"kind": "user_supplied_extracted_csv", "file": path.name,
                                  "sha256": sha256(path), "routes": ROUTES,
                                  "cost_reconstructed_from_spot_minus_margin": False,
                                  "formula_cell_count_in_selected_columns": "not_available_from_csv"}


def cpi_chain(rows: list[dict], base: str = "2020-01") -> dict[str, float]:
    selected = {}
    for row in rows:
        if row["series"] != "CPI" or row["measure"] != "mom":
            continue
        month = row["month"]
        month_number(month)
        if month in selected:
            raise ValueError(f"Duplicate CPI month: {month}")
        rate = number(row["rate_pct"])
        if rate is None or rate <= -100:
            raise ValueError(f"Invalid CPI monthly rate: {month}")
        selected[month] = rate
    months = sorted(selected)
    if base not in selected:
        raise ValueError(f"CPI normalization month absent: {base}")
    if any(month_number(b) - month_number(a) != 1 for a, b in zip(months, months[1:])):
        raise ValueError("CPI contains a monthly gap; chain cannot bridge it")
    levels = {}
    level = 1.0
    for month in months:
        level *= 1 + selected[month] / 100
        levels[month] = level
    normalization = levels[base]
    return {month: level / normalization for month, level in levels.items()}


def monthly_costs(rows: list[dict], cpi: dict[str, float]) -> list[dict]:
    grouped = defaultdict(list)
    for row in validate_daily(rows):
        grouped[(row["date"][:7], row["route"])].append(row)
    months = sorted({key[0] for key in grouped})
    result = []
    for (month, route), raw in sorted(grouped.items()):
        valid = [r for r in raw if r["cost"] is not None]
        if month not in cpi:
            raise ValueError(f"CPI not available for cost month: {month}")
        mean = float(np.mean([r["cost"] for r in valid])) if valid else None
        last = valid[-1]["cost"] if valid else None
        result.append({
            "month": month, "route": route,
            "source_date_rows": len(raw), "n_cost_quotes": len(valid),
            "n_missing_cost_quotes": len(raw) - len(valid),
            "first_cost_quote_date": valid[0]["date"] if valid else "",
            "last_cost_quote_date": valid[-1]["date"] if valid else "",
            "nominal_cost_mean_cny_t": mean, "nominal_cost_last_cny_t": last,
            "cpi_chain_202001_eq1": cpi[month],
            "cpi_deflated_cost_mean_cny202001_t": mean / cpi[month] if mean is not None else None,
            "cpi_deflated_cost_last_cny202001_t": last / cpi[month] if last is not None else None,
            "source_first_month": month == months[0],
            "source_last_month": month == months[-1],
            "main_sample": months[0] < month < months[-1],
            "tax_basis": "unverified", "labor_excluded": "unverified",
            "observation_type": "provider_cost_proxy", "structural_m_observation": False,
        })
    return result


def ar1_diagnostic(months: list[str], values: list[float | None], trend: bool = False) -> dict:
    if len(months) != len(values) or len(set(months)) != len(months):
        raise ValueError("Month/value lengths differ or duplicate months")
    numbers = [month_number(m) for m in months]
    if numbers != sorted(numbers):
        raise ValueError("Months must be sorted")
    log_values = [None if value is None else math.log(number(value, positive=True)) for value in values]
    pairs = [i for i in range(1, len(months)) if numbers[i] - numbers[i - 1] == 1
             and log_values[i] is not None and log_values[i - 1] is not None]
    n_parameters = 3 if trend else 2
    if len(pairs) <= n_parameters:
        raise ValueError("Insufficient consecutive-month pairs for AR diagnostic")
    x = np.array([[1.0, log_values[i - 1]] + ([numbers[i] - numbers[0]] if trend else []) for i in pairs])
    y = np.array([log_values[i] for i in pairs])
    coefficient, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < n_parameters:
        raise ValueError("Rank-deficient AR regression")
    residuals = y - x @ coefficient
    ssr = float(residuals @ residuals)
    dof = len(pairs) - n_parameters
    variance = ssr / dof
    se = np.sqrt(np.maximum(0, np.diag(variance * np.linalg.inv(x.T @ x))))
    rho = float(coefficient[1])
    rho_se = float(se[1])
    successive = [(j-1, j) for j in range(1, len(pairs)) if numbers[pairs[j]] - numbers[pairs[j-1]] == 1]
    if len(successive) > 1:
        a = np.array([residuals[j] for j, _ in successive])
        b = np.array([residuals[j] for _, j in successive])
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None
    else:
        corr = None
    return {
        "sample_start": months[0], "sample_end": months[-1], "n_months": len(months),
        "n_regression_pairs": len(pairs), "n_parameters": n_parameters,
        "specification": "log_cost_t = intercept + rho*log_cost_t_minus_1" + (" + linear_time*t" if trend else "") + " + proxy_residual_t",
        "rho_proxy": rho, "rho_conventional_ols_se": rho_se,
        "rho_descriptive_95pct_interval": [rho - 1.96*rho_se, rho + 1.96*rho_se],
        "innovation_scale_proxy_dof_adjusted": math.sqrt(variance),
        "residual_rmse": math.sqrt(ssr / len(pairs)),
        "residual_lag1_correlation": corr,
        "rho_inside_stationary_ar1_region": abs(rho) < 1,
        "rho_interval_contains_one": rho - 1.96*rho_se <= 1 <= rho + 1.96*rho_se,
        "interpretation": "descriptive_proxy_regression_not_structural_shock_estimate",
        "se_limit": "Conventional OLS standard errors only; not robust inference, stationarity test, or structural identification.",
    }


def diagnostic_grid(monthly: list[dict]) -> list[dict]:
    result = []
    value_fields = {
        ("nominal", "mean"): "nominal_cost_mean_cny_t",
        ("nominal", "last_observation"): "nominal_cost_last_cny_t",
        ("cpi_deflated", "mean"): "cpi_deflated_cost_mean_cny202001_t",
        ("cpi_deflated", "last_observation"): "cpi_deflated_cost_last_cny202001_t",
    }
    for route in ROUTES:
        for sample in ("interior_months", "include_first_source_month"):
            selection = [r for r in monthly if r["route"] == route and not r["source_last_month"]
                         and (sample != "interior_months" or not r["source_first_month"])]
            for (price_basis, aggregation), field in value_fields.items():
                for trend in (False, True):
                    fit = ar1_diagnostic([r["month"] for r in selection], [r[field] for r in selection], trend)
                    result.append({"route": route, "sample_rule": sample, "price_basis": price_basis,
                                   "aggregation": aggregation, "linear_trend": trend, **fit})
    return result


def build_audit(rows: list[dict], monthly: list[dict], provenance: dict, nbs_path: Path,
                outputs: dict[str, Path], checked_on: str) -> dict:
    coverage = []
    for route in ROUTES:
        selected = [r for r in rows if r["route"] == route]
        observed = [r for r in selected if r["cost"] is not None]
        coverage.append({"route": route, "source_date_rows": len(selected), "cost_numeric_observations": len(observed),
                         "missing_cost_dates": [r["date"] for r in selected if r["cost"] is None],
                         "missing_margin_dates": [r["date"] for r in selected if r["margin"] is None],
                         "first_cost_date": observed[0]["date"], "last_cost_date": observed[-1]["date"],
                         "n_months": sum(r["route"] == route for r in monthly),
                         "n_main_sample_months": sum(r["route"] == route and r["main_sample"] for r in monthly),
                         "nonpositive_margin_count": sum(r["margin"] is not None and r["margin"] <= 0 for r in selected)})
    return {
        "checked_on": checked_on, "model_id": "LC_DSGE_EQCHAIN_20261126",
        "status": "COST_PROXY_DIAGNOSTICS_COMPLETED", "industry_parameters_calibrated": False,
        "structural_shocks_estimated": False, "model_defaults_changed": False,
        "source": provenance, "deflator_source": {"path": "data/public_downloads/nbs_monthly_price_indices.csv", "sha256": sha256(nbs_path)},
        "coverage": coverage,
        "monthly_coverage": [{k: r[k] for k in ("month", "route", "source_date_rows", "n_cost_quotes", "n_missing_cost_quotes", "first_cost_quote_date", "last_cost_quote_date", "main_sample")} for r in monthly],
        "transformations": {
            "cost": "Use source cost columns directly. Do not infer cost from spot price minus margin.",
            "aggregation": "Arithmetic mean over available cost quotations; last observed quotation also retained. No imputation.",
            "deflator": "CPI MoM chain, normalized to 2020-01=1; approximate purchasing-power proxy, not the model's final CES price index.",
            "cpi_rounding_and_rebase": "Published MoM rates are rounded. Chain crosses basket revisions and is not an official fixed-basket level series.",
            "main_sample": "Exclude both first and last source months conservatively; quote-calendar completeness is not asserted.",
            "sensitivity_sample": "Also include the first source month; always exclude last source month, which has only two dated quotes in this vintage.",
            "seasonal_adjustment": "None; trend/no-trend variants are descriptive. No month dummies selected from this short sample.",
            "missing": "Keep blanks. Never bridge gaps when forming one-month lag pairs.",
        },
        "private_outputs": [{"file": p.name, "sha256": sha256(p), "git_tracked": False} for p in outputs.values()],
        "diagnostics": diagnostic_grid(monthly),
        "economic_limits": [
            "Provider route-cost estimates do not separate wages, taxes, utilization and adjustment inputs; they are not direct m_t observations.",
            "Costs for purchased ore do not cover integrated mining, brine or recycling routes, and no industry weights have been imposed.",
            "Ore pricing can depend on lithium salt prices and contractual timing. Proxy AR residuals need not be exogenous cost innovations.",
            "Monthly means and monthly last observations have different observation equations; an AR fit to a mean is not automatically the latent month-end state law.",
            "OLS coefficients are descriptive. Measurement error, trends, short sample and remaining serial correlation require further treatment before structural calibration.",
        ],
        "methodology_sources": [
            {"id": "SMM-PRICING24", "title": "【SMM分析】电池之心的价值博弈：解析锂行业的定价机制", "date": "2024-02-07",
             "url": "https://news.smm.cn/news/102617819", "verification": "full_web_text_read", "supports": "Ore/salt formula-linked pricing and M-1/M/M+1 timing; does not document the complete cost-table methodology."},
            {"id": "SMM-COST24", "title": "锁定锂矿供应！国城矿业子公司与金鑫矿业达成合作协议 后者氧化锂高达百万吨！", "date": "2024-12",
             "url": "https://news.smm.cn/news/103101203", "verification": "official_search_excerpt_only_direct_page_not_readable", "supports": "Uses the term cash production cost for purchased-spodumene carbonate production; not a full cost composition specification."},
        ],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--workbook", type=Path)
    source.add_argument("--daily-csv", type=Path)
    parser.add_argument("--nbs", type=Path, default=ROOT / "data/public_downloads/nbs_monthly_price_indices.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/cost_proxy_20261210")
    parser.add_argument("--monthly-output", type=Path, default=ROOT / "data/processed/cost_proxy_monthly_20261210.csv")
    parser.add_argument("--audit", type=Path, help="Optional public summary path; no daily/monthly vendor values included")
    parser.add_argument("--checked-on", default="2026-12-10")
    args = parser.parse_args()
    rows, provenance = read_workbook(args.workbook) if args.workbook else read_daily_csv(args.daily_csv)
    with args.nbs.open(encoding="utf-8-sig", newline="") as stream:
        chain = cpi_chain(list(csv.DictReader(stream)))
    monthly = monthly_costs(rows, chain)
    outputs = {"daily": args.out / "cost_proxy_daily.csv", "monthly": args.monthly_output}
    write_csv(outputs["daily"], rows)
    write_csv(outputs["monthly"], monthly)
    audit = build_audit(rows, monthly, provenance, args.nbs, outputs, args.checked_on)
    audit_path = args.audit or args.out / "audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "coverage": audit["coverage"],
                      "diagnostic_specifications": len(audit["diagnostics"]), "audit": str(audit_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
