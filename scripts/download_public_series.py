#!/usr/bin/env python3
"""Download openly accessible macro and trade data for DSGE-LC.

No licensed SMM data are accessed. Outputs retain source fields and are not
silently imputed. Install: pip install pandas requests.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import pandas as pd
import requests

FRED_MONTHLY = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=EXCHUS"
COMTRADE = "https://comtradeapi.un.org/public/v1/preview/C/M/HS"

def get_fred(start: str, end: str, out: Path):
    r=requests.get(FRED_MONTHLY,timeout=60,headers={"User-Agent":"DSGE-LC academic data replication"})
    r.raise_for_status()
    path=out/"usd_cny_monthly_fred_exchus.csv"
    path.write_bytes(r.content)
    df=pd.read_csv(path)
    df.columns=["date","usd_cny"]
    df["date"]=pd.to_datetime(df.date,errors="coerce")
    df["usd_cny"]=pd.to_numeric(df.usd_cny,errors="coerce")
    df=df[(df.date>=start)&(df.date<=end)]
    df.to_csv(out/"usd_cny_monthly_fred_exchus_processed.csv",index=False)
    return {"series":"EXCHUS","rows":len(df),"start":str(df.date.min()),"end":str(df.date.max()),"raw":str(path)}

def get_comtrade(start: str, end: str, out: Path, pause: float):
    months=pd.period_range(start,end,freq="M").strftime("%Y%m").tolist()
    session=requests.Session(); rows=[]; errors=[]
    rawdir=out/"comtrade_raw"; rawdir.mkdir(exist_ok=True)
    for month in months:
        for flow in ("M","X"):
            params={"period":month,"reporterCode":"156","flowCode":flow,"partnerCode":"0",
                    "cmdCode":"283691","motCode":"0","maxRecords":"500"}
            try:
                r=session.get(COMTRADE,params=params,timeout=60,
                              headers={"User-Agent":"DSGE-LC research data acquisition"})
                r.raise_for_status(); payload=r.json()
                (rawdir/f"china_hs283691_{flow}_{month}.json").write_text(
                    json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
                data=payload.get("data",[])
                if data:
                    for x in data:
                        rows.append({"month":f"{month[:4]}-{month[4:]}","flow":flow,
                                     "reporterCode":x.get("reporterCode"),"partnerCode":x.get("partnerCode"),
                                     "cmdCode":x.get("cmdCode"),"netWgt_kg":x.get("netWgt"),
                                     "primaryValue":x.get("primaryValue"),"qty":x.get("qty"),
                                     "qtyUnitCode":x.get("qtyUnitCode"),
                                     "isNetWgtEstimated":x.get("isNetWgtEstimated"),
                                     "isQtyEstimated":x.get("isQtyEstimated")})
                else:
                    rows.append({"month":f"{month[:4]}-{month[4:]}","flow":flow,
                                 "netWgt_kg":None,"primaryValue":None,"isNetWgtEstimated":None})
            except Exception as exc:
                errors.append({"month":month,"flow":flow,"error":str(exc)})
            time.sleep(pause)
    df=pd.DataFrame(rows)
    if not df.empty:
        df["netWgt_tonnes"]=pd.to_numeric(df.netWgt_kg,errors="coerce")/1000
        df.to_csv(out/"china_hs283691_monthly_comtrade.csv",index=False)
    (out/"comtrade_errors.json").write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"rows":len(df),"errors":len(errors),"file":str(out/"china_hs283691_monthly_comtrade.csv")}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",default="2020-01"); p.add_argument("--end",default="2025-09")
    p.add_argument("--out",default="data/intake/public_downloads")
    p.add_argument("--skip-fred",action="store_true"); p.add_argument("--skip-comtrade",action="store_true")
    p.add_argument("--pause",type=float,default=1.1)
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    report={"period":[a.start,a.end],"sources":[]}
    if not a.skip_fred: report["sources"].append(get_fred(a.start,a.end,out))
    if not a.skip_comtrade: report["sources"].append(get_comtrade(a.start,a.end,out,a.pause))
    (out/"download_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
