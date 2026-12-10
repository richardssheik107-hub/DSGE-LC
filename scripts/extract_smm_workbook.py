#!/usr/bin/env python3
"""Re-extract supplementary series from the user-supplied SMM workbook.

Usage:
  python scripts/extract_smm_workbook.py --input "钴锂小金属行业周度数据库-20251016.xlsx" --out data/recovered/smm_supplement

This script preserves provider estimates as provider estimates. It does not treat
Wind continuous futures as contract-level prices, nor supplier margin estimates
as firm accounting costs.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

def unique_headers(values):
    seen={}; out=[]
    for i,v in enumerate(values):
        name=str(v).strip() if pd.notna(v) and str(v).strip() else f"unnamed_{i}"
        seen[name]=seen.get(name,0)+1
        if seen[name]>1: name=f"{name}_{seen[name]}"
        out.append(name)
    return out

def extract_sheet(xls, sheet, header_row, data_start, date_col_index, filename):
    raw=pd.read_excel(xls,sheet_name=sheet,header=None)
    df=raw.iloc[data_start:].copy()
    df.columns=unique_headers(raw.iloc[header_row].tolist())
    df=df.dropna(how="all")
    dcol=df.columns[date_col_index]
    df[dcol]=pd.to_datetime(df[dcol],errors="coerce")
    df=df.dropna(subset=[dcol]).sort_values(dcol)
    df=df.rename(columns={dcol:"date"})
    path=filename
    df.to_csv(path,index=False,encoding="utf-8-sig")
    return {"file":path.name,"rows":len(df),"columns":len(df.columns),
            "date_min":str(df.date.min()),"date_max":str(df.date.max()),
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True,type=Path)
    p.add_argument("--out",default="data/recovered/smm_supplement",type=Path)
    a=p.parse_args()
    if not a.input.exists(): raise SystemExit(f"Input not found: {a.input}")
    a.out.mkdir(parents=True,exist_ok=True)
    specs=[
      ("中国碳酸锂进出口数据",2,3,1,"smm_lithium_carbonate_trade_monthly.csv"),
      ("中国锂矿进口数据(分国别)",0,2,0,"smm_lithium_ore_imports_by_origin_monthly.csv"),
      ("中国碳酸锂进口数据(分国别)",2,3,1,"smm_lithium_carbonate_imports_by_origin_monthly.csv"),
      ("SMM碳酸锂周度产量库存&天数",0,2,0,"smm_lithium_carbonate_weekly_inventory.csv"),
      ("SMM下游锂电材料周度库存",0,2,0,"smm_downstream_materials_weekly_inventory.csv"),
      ("SMM锂冶炼利润",0,1,0,"smm_lithium_smelt_cost_margin_daily.csv"),
    ]
    records=[]
    for sheet,hr,ds,di,name in specs:
        records.append(extract_sheet(a.input,sheet,hr,ds,di,a.out/name))
    raw=pd.read_excel(a.input,sheet_name="碳酸锂期货",header=None)
    fut=raw.iloc[2:,[30,31]].copy()
    fut.columns=["date","wind_lithium_carbonate_continuous_close_cny_t"]
    fut["date"]=pd.to_datetime(fut["date"],errors="coerce")
    fut.iloc[:,1]=pd.to_numeric(fut.iloc[:,1],errors="coerce")
    fut=fut.dropna().drop_duplicates("date").sort_values("date")
    fpath=a.out/"wind_lithium_carbonate_continuous_close_daily.csv"
    fut.to_csv(fpath,index=False,encoding="utf-8-sig")
    records.append({"file":fpath.name,"rows":len(fut),"columns":len(fut.columns),
                    "date_min":str(fut.date.min()),"date_max":str(fut.date.max()),
                    "sha256":hashlib.sha256(fpath.read_bytes()).hexdigest()})
    manifest={"source_file":a.input.name,
              "source_sha256":hashlib.sha256(a.input.read_bytes()).hexdigest(),
              "datasets":records,
              "limitations":[
                "SMM workbook is licensed/commercial data supplied by the user.",
                "Wind continuous futures is not contract-level settlement or open interest.",
                "SMM smelting cost/margin series are provider estimates/proxies, not firm accounting costs.",
                "Inventory series must retain the provider methodology vintage."
              ]}
    (a.out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
