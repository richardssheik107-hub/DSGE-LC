"""Post-score checks. Rounded first releases remain the actual scoring target."""

from itertools import product
from statistics import mean

from . import nowcast as nc
from .record import HERE, close, mapped, read, require, rows

FILES=[HERE/"nowcast_precision.py"]


def release_band(point,half):
    # Piecewise affine, so endpoints and absolute-value kinks suffice.
    lo,hi=point["actual"]-half,point["actual"]+half
    scores=[abs(z-point["base"])-abs(z-point["plus"])
            for z in (lo,hi,point["base"],point["plus"]) if lo<=z<=hi]
    return min(scores),max(scores)


def build(home,table):
    name="产量版本.csv"
    raw=mapped(rows(home/"第一阶段交付_20261217"/name,read(nc.PHASE)["local_sha256"][name]),"month")
    panel=table["首次公告与日期.csv"]
    core={k:nc.PRIMARY[k] for k in nc.KEYS}
    hold=nc.PRIMARY["initial"]
    pred=[v for v in table["逐月判断.csv"] if v["i"]>=hold and all(v[k]==n for k,n in core.items())]
    dates=[v["month"] for v in pred]
    bounds=[]
    for r in pred:
        m=r["month"]
        half=float(raw[m]["rate_half_pp"])
        close(half,.5)
        close(r["actual"],float(raw[m]["first_mom_pct"]))
        low,high=release_band(r,half)
        bounds.append(dict(month=m,half=half,low=low,reported=r["gain"],high=high))
    cases=[]
    for direction in product((-1,1),repeat=len(pred)):
        adjust={v["month"]:z*v["half"] for v,z in zip(bounds,direction)}
        changed=[dict(p,actual=p["actual"]+adjust.get(p["month"],0.),lag=p["lag"]+adjust.get(p["prev"],0.))
                 for p in panel if p["quote"]==core["quote"]]
        fitted=[v for v in nc.run(changed,core) if v["i"]>=hold]
        require([v["month"] for v in fitted]==dates,"No support changes")
        close(fitted[0]["base"],pred[0]["base"])
        close(fitted[0]["plus"],pred[0]["plus"])
        cases.append(dict(corner="".join("H" if u>0 else "L" for u in direction),**nc.metrics(fitted)))
    # Same training rows under both date conventions. The missing February release
    # still belongs in March as a lag. This comparison does not change the primary.
    shared=[]
    for quote,price in product(nc.S["quotes"],nc.S["prices"]):
        fitted=nc.run(panel,dict(core,quote=quote,price=price),omit="2024-02")
        require(len(fitted)==9 and fitted[0]["n_train"]==11,"Shared training calendar")
        shared.append(dict(quote=quote,price=price,**nc.metrics(fitted)))
    result=dict(exploratory=True,initial_train_held_fixed=True,
                static_bounds=[mean(v[k] for v in bounds) for k in ("low","high")],
                endpoint_patterns=len(cases),positive_patterns=sum(v["gain"]>nc.TOL for v in cases),
                endpoint_range=[op(v["gain"] for v in cases) for op in (min,max)],
                sharp_after_refit=False,probability=False,same_training_months=shared)
    return result,{"显示精度范围.csv":bounds,"九期端点复算.csv":cases,"共同训练月份.csv":shared}
