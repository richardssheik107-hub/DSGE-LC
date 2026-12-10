#!/usr/bin/env python3
"""Validate incoming DSGE-LC data files without imputing or transforming observations."""
from __future__ import annotations
import argparse, csv, math, sys
from collections import defaultdict
from datetime import date
from pathlib import Path

SCHEMAS = {
 "observations": {
  "required": ["series_id","period_start","period_end","frequency","value","unit","provider","source_url","retrieved_on","method_version","observation_type","use_layer"],
  "dates": ["period_start","period_end","retrieved_on"], "numbers": ["value"],
  "keys": ["series_id","period_start","period_end","provider","method_version"]},
 "firm_costs": {
  "required": ["firm_id","plant_id","process_route","period_start","period_end","frequency","output_tonnes","currency","source_url","retrieved_on"],
  "dates": ["period_start","period_end","retrieved_on"],
  "numbers": ["output_tonnes","sales_tonnes","begin_inventory_tonnes","end_inventory_tonnes","raw_material_quantity","raw_material_cost_cny","energy_quantity","energy_cost_cny","direct_labor_cost_cny","manufacturing_overhead_cny","depreciation_cny","interest_cny","tax_cny","work_in_process_change_cny"],
  "keys": ["firm_id","plant_id","process_route","period_start","period_end"]},
 "project_events": {
  "required": ["project_id","plant_id","process_route","event_type","event_date_start","event_date_end","date_precision","planned_or_actual","source_url"],
  "dates": ["event_date_start","event_date_end","retrieved_on"], "numbers": ["capacity_tpa","capex_amount_cny"],
  "keys": ["project_id","plant_id","event_type","event_date_start"]},
 "futures_daily": {
  "required": ["trade_date","contract_code","expiry_date","settlement_cny_t","volume_lots","open_interest_lots","source_url"],
  "dates": ["trade_date","expiry_date","retrieved_on"],
  "numbers": ["settlement_cny_t","close_cny_t","open_cny_t","high_cny_t","low_cny_t","volume_lots","open_interest_lots","margin_rate"],
  "keys": ["trade_date","contract_code"]},
 "inventory": {
  "required": ["observation_date","inventory_stage","owner_type","physical_tonnes","product_grade","geography","ownership_basis","coverage_scope","method_version","provider","source_url"],
  "dates": ["observation_date","retrieved_on"], "numbers": ["physical_tonnes"],
  "keys": ["observation_date","inventory_stage","owner_type","product_grade","geography","coverage_scope","method_version"]}
}
FREQUENCIES={"daily","weekly","monthly","quarterly","annual","half_year"}
OBS_TYPES={"actual","estimate","forecast","derived","revised"}
USE_LAYERS={"A_CORE","ROBUSTNESS","VALIDATION_ONLY","CANDIDATE","PUBLIC_AUXILIARY"}

def blank(v): return v is None or v.strip()==""
def parse_date(v, field, n, errors):
 if blank(v): return
 try: date.fromisoformat(v.strip())
 except ValueError: errors.append(f"row {n}: {field} must be YYYY-MM-DD, got {v!r}")
def parse_number(v, field, n, errors):
 if blank(v): return None
 try: x=float(v)
 except ValueError:
  errors.append(f"row {n}: {field} is not numeric: {v!r}"); return None
 if not math.isfinite(x): errors.append(f"row {n}: {field} must be finite"); return None
 return x

def validate(path: Path, kind: str):
 spec=SCHEMAS[kind]; errors=[]; warnings=[]
 with path.open("r",encoding="utf-8-sig",newline="") as f:
  reader=csv.DictReader(f); headers=reader.fieldnames or []
  missing=[x for x in spec["required"] if x not in headers]
  if missing: return [f"missing required columns: {', '.join(missing)}"],[],0
  seen=set(); units=defaultdict(set); count=0
  for n,row in enumerate(reader,start=2):
   count+=1
   if all(blank(v) for v in row.values()):
    warnings.append(f"row {n}: empty row ignored"); continue
   for field in spec["dates"]: parse_date(row.get(field,""),field,n,errors)
   for field in spec["numbers"]:
    x=parse_number(row.get(field,""),field,n,errors)
    if x is not None and field in {"output_tonnes","sales_tonnes","begin_inventory_tonnes","end_inventory_tonnes","physical_tonnes","volume_lots","open_interest_lots","capacity_tpa","raw_material_quantity","energy_quantity"} and x<0:
     errors.append(f"row {n}: {field} cannot be negative")
   if kind=="observations":
    if row.get("frequency") not in FREQUENCIES: errors.append(f"row {n}: unsupported frequency")
    if row.get("observation_type") not in OBS_TYPES: errors.append(f"row {n}: unsupported observation_type")
    if row.get("use_layer") not in USE_LAYERS: errors.append(f"row {n}: unsupported use_layer")
    if row.get("observation_type") in {"estimate","forecast","derived"} and row.get("use_layer")=="A_CORE":
     errors.append(f"row {n}: estimate/forecast/derived cannot silently enter A_CORE")
    if row.get("series_id") and row.get("unit"): units[row["series_id"]].add(row["unit"])
   if kind=="inventory" and blank(row.get("method_version")): errors.append(f"row {n}: inventory method_version is required")
   start=row.get("period_start") or row.get("event_date_start") or row.get("trade_date") or row.get("observation_date")
   end=row.get("period_end") or row.get("event_date_end")
   if start and end:
    try:
     if date.fromisoformat(start)>date.fromisoformat(end): errors.append(f"row {n}: start date is after end date")
    except ValueError: pass
   key=tuple((row.get(k) or "").strip() for k in spec["keys"])
   if all(key) and key in seen: errors.append(f"row {n}: duplicate key {key}")
   elif all(key): seen.add(key)
  for series,unitset in units.items():
   if len(unitset)>1: errors.append(f"series {series!r} has inconsistent units: {sorted(unitset)}")
 return errors,warnings,count

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",required=True,type=Path); p.add_argument("--kind",required=True,choices=sorted(SCHEMAS))
 a=p.parse_args()
 if not a.input.exists(): print(f"ERROR: file not found: {a.input}",file=sys.stderr); return 2
 errors,warnings,count=validate(a.input,a.kind)
 print(f"file={a.input} kind={a.kind} rows={count}")
 for w in warnings: print(f"WARNING: {w}")
 for e in errors: print(f"ERROR: {e}")
 if errors: print(f"FAILED: {len(errors)} error(s)"); return 1
 print("PASSED: schema and basic consistency checks")
 if count==0: print("NOTE: header-only template; no observations were validated")
 return 0
if __name__=="__main__": raise SystemExit(main())
