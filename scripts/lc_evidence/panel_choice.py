"""Paired finite-history comparisons, without fitting scores or changing frozen policy inputs."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import feed_window_read as wr, feed_scale as scale, feed_endpoint as ep
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory, read, rows, months,
                     require, write_json)

qa = scale.qa
FILES = list(dict.fromkeys([*wr.FILES, wr.OUT, *scale.FILES, scale.OUT, qa.OUT, ep.ct.OUT, Path(ep.__file__).resolve(), Path(__file__).resolve()]))
OUT = VERIFY / "lc_evidence_panel_choice_20261223.json"
N = 256
RULES = list(wr.fw.inputs())
PAIRS = [(0,1), (0,2), (0,3), (4,3), (5,1), (1,2), (0,6), (1,6)]
METRICS = ["pq", "ps", "now", "future", "lag", "qs", "relative", "relative_q",
           "q_p", "s_p", "r_p", "b_p", "p_sd"]
INVARIANT = [i for i in range(len(METRICS)) if i not in (1,5,9)]
STOCKS = ["physical", "inv"]
SETS = {"routes": [8, 10], "plus_basis": [8, 10, 11], "all": [8, 9, 10, 11]}
PLAN = dict(rules=RULES, seed=wr.wr.PLAN["seed"], n=N, periods=qa.PERIODS, surveys=qa.SOURCES,
            metrics=METRICS, samples=STOCKS, scale_checks=SETS, invariant=INVARIANT, quote_day=10,
            extra_quotes=["close_days_1to10","settle10"], omit=["all","single","adjacent"],
            pairs=[list(pair) for pair in PAIRS], tolerance=1.e-12,
            scope="Retrospective diagnostic on 256 paired histories. Per-coordinate absolute errors "
                  "for correlations, absolute log errors for ratios and SD. No composite score. "
                  "Common amplitude for all series in the scale check only. No policy change.")


def targets():
    """CPI-adjusted day-ten quote, current and following returns pinned to the same day."""
    s = read(scale.OUT)
    obs = read(qa.OUT)
    check_hashes(s, scale.FILES)
    check_hashes(obs, qa.FILES)
    require(PAIRS == qa.am.jd.PAIRS and qa.PERIODS == wr.fo.PLAN["calendars"], "Indices")
    result = {}
    for w in qa.PERIODS:
        result[w] = {}
        for source in qa.SOURCES:
            v = obs["sessions"][w]
            g = np.array(v[source][9])
            close(g[qa.FB], v["to_expiry"][9], 1.e-10)
            close(g[qa.F], v["expiry_var"][9], 1.e-10)
            require(g[0] == 1. and np.min(g[:7]) > 0., "Denominators")
            corr = [x / np.sqrt(g[i]*g[j]) for x, (i,j) in zip(g[7:], PAIRS, strict=True)]
            result[w][source] = np.r_[corr, np.sqrt(g[[1,2,6,3]]), np.sqrt(s["price_variance"][w])]
    return result


def profiles(z, w, stock):
    """Independent within-history centering, with a pooled check against section 168."""
    require(stock in STOCKS and np.all(np.isfinite(z)) and np.min(z) > 0., "Positive levels")
    a, b = qa.PERIODS[w]
    def val(k):
        return np.log(z[:, :, wr.fo.pc.KEYS.index(k)])
    def change(k, shift=0):
        return np.diff(val(k)[:, a-1+shift:b+shift], axis=1)
    x = np.stack([change("spot"), change("q"), change(stock), (val("forward")-val("spot"))[:,a:b],
                  change("spot",1), change("spot",-1), change("q_mica")-change("q_sc")], axis=1)
    x -= x.mean(axis=-1, keepdims=True)
    cov = x @ x.swapaxes(1, 2) / (b-a-1)
    def stats(c):
        sd = np.sqrt(np.diagonal(c, axis1=-2, axis2=-1))
        require(sd.min() > 0., "No constant paths")
        rel = sd[..., [1,2,6,3]]/sd[..., :1]
        cor = np.stack([c[...,i,j]/(sd[...,i]*sd[...,j]) for i,j in PAIRS], axis=-1)
        return np.concatenate([cor,rel,sd[..., :1]],axis=-1)
    return stats(cov), stats(cov.mean(axis=0))


def scale_interval(x, target, indices):
    """Exact minimax multiplicative error after the best common positive SD rescaling."""
    # The four entries are SD ratios to the spot return. The required shift of
    # the spot itself cancels, so include the reference coordinate at zero.
    logs = np.log(x[:,indices]/target[indices])
    worst = np.maximum(0., logs.max(1)) - np.minimum(0., logs.min(1))
    return np.exp(.5*worst)


def losses(x, target):
    return np.column_stack([abs(x[:,:8] - target[:8]), abs(np.log(x[:,8:]/target[8:]))])


def box(x):
    return [float(y) for y in (x.min(), np.median(x), x.max())]


def compare(x, target):
    return dict(low=x.min(0).tolist(), high=x.max(0).tolist(), median=np.median(x,axis=0).tolist(),
                below=(x<target).sum(0).tolist(), mae=losses(x,target).mean(0).tolist(),
                factor={tag:box(scale_interval(x,target,ix)) for tag,ix in SETS.items()})


def paired(x, y, target):
    d = losses(x,target)-losses(y,target)
    eps = PLAN["tolerance"]
    return dict(a=(d < -eps).sum(0).tolist(), b=(d > eps).sum(0).tolist(),
                delta=d.mean(0).tolist(),
                all_a=int(np.all(d <= eps, axis=1).sum()), all_b=int(np.all(d >= -eps, axis=1).sum()))


def switches(short, extended, ts, te):
    """Count reversals and joint amplitudes within one history, never across histories."""
    require(ts[6]>0.>te[6] and ts[3]<0.<te[3], "Empirical signs")
    route = (short[:,6] > 0.) & (extended[:,6] < 0.)
    price = (short[:,3] < 0.) & (extended[:,3] > 0.)
    r = (short[:,6]>=ts[6]) & (extended[:,6]<=te[6])
    b = (short[:,3]<=ts[3]) & (extended[:,3]>=te[3])
    return {k:int(v.sum()) for k,v in dict(route=route, basis=price, signs=route&price,
                                           route_size=r, basis_size=b, sizes=r&b).items()}


def omit(n):
    """Always omit the same dates in routes and basis, synthetic and empirical alike."""
    ix = np.arange(n)
    yield "all", ix
    for i in ix:
        yield "single", ix[ix!=i]
    for i in ix[:-1]:
        yield "adjacent", ix[(ix!=i)&(ix!=i+1)]


def relative_basis(routes, basis, ix):
    r = np.std(routes[...,ix], axis=-1, ddof=1)
    b = np.std(basis[...,ix], axis=-1, ddof=1)
    require(np.all(b > 0.) and np.all(r>0.), "Relative process spread")
    return r/b


def observed(base, contracts, obs):
    br = qa.bridge
    _, quotes, physical = br.load(base,base/"排产时点_20261220/库存口径/正式",br.tp.validate(read(br.tp.OUT)))
    history = rows(contracts/"contracts.csv",read(ep.ct.OUT)["local_sha256"]["contracts.csv"])
    out = {}
    for w,(a,b) in qa.PERIODS.items():
        n = b-a
        left,right = ep.PLAN["slice"][w]
        rec = history[left:right]
        require([r["start"][:7] for r in rec]==months("2024-06","2025-04" if w=="short" else "2025-08"),
                "Contract start dates")
        def tag(k):
            return np.log([float(r[k])/float(r["spot10"]) for r in rec])
        q = quotes[5:n+5].T
        np.testing.assert_allclose(q[-1],tag("close10"),atol=1.e-12,rtol=0.)
        r = physical[1,:n]
        t = obs[w]["monthly"]
        close(float(relative_basis(r,q[-1],np.arange(n))),t[10]/t[11],1.e-10)
        out[w] = (r,np.vstack([q,tag("settle10")]))
    return out


def spread(z, w, actual):
    a, b = qa.PERIODS[w]
    def seq(k):
        return np.log(z[:,a-1:b,wr.fo.pc.KEYS.index(k)])
    r = np.diff(seq("q_mica")-seq("q_sc"),axis=1)
    q = (seq("forward")-seq("spot"))[:,1:]
    groups = {}
    for label, ix in omit(b-a):
        x = relative_basis(r,q,ix)
        t = relative_basis(*actual,ix)
        groups.setdefault(label,[]).append((x.max(), t))
        if label=="all":
            primary = dict(simulation=box(x), close10=float(t[9]), settle10=float(t[10]),
                           under=int(sum(x<t[9])), over=int(sum(x>t[9])))
    results = {}
    for name,v in groups.items():
        peak = np.array([x for x,_ in v])
        t = np.array([t for _,t in v])
        results[name] = dict(masks=len(v), largest_simulation=float(peak.max()),
                             lowest_data=float(t.min()), highest_data=float(t.max()),
                             matched_lower=float((t/peak[:,None]).min()),
                             slot10_lower=float((t[:,9]/peak).min()))
    return dict(primary=primary, sensitivity=results)


def score(z, ref, previous):
    records = {}
    samples = {}
    for w, by in ref.items():
        records[w] = {}
        for stock in STOCKS:
            x, pooled = profiles(z, w, stock)
            if stock == "physical":
                for j,key in enumerate(METRICS[:8]):
                    close(float(pooled[j]), previous["economics"]["windows"][w]["cor"][key], 1.e-10)
            samples[w,stock] = x
            records[w][stock] = dict(pooled=pooled.tolist(),
                                      survey={source:compare(x,t) for source,t in by.items()})
    s = switches(samples["short","physical"], samples["extended","physical"],
                 ref["short"]["monthly"], ref["extended"]["monthly"])
    return dict(results=records, switches=s), samples


def run(src, base, contracts, out):
    private_directory(out)
    previous = wr.validate(read(wr.OUT))
    obs = targets()
    actual = observed(base, contracts, obs)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES),
                  targets={w:{k:v.tolist() for k,v in by.items()} for w,by in obs.items()},
                  cases={}, pairs={})
    data, table = {}, []
    for key, pair in wr.fw.inputs().items():
        status, z = wr.repack(src/key, key, pair[0])
        rec = previous["cases"][key]
        require(status["valid"] and all(rec[k]==v for k,v in status.items()), "Original panel")
        answer, sample = score(z, obs, rec)
        answer["route_basis"] = {w:spread(z,w,actual[w]) for w in qa.PERIODS}
        data[key], result["cases"][key] = sample, answer
        for (w,stock),x in sample.items():
            for j,row in enumerate(x):
                table.append(dict(key=key, window=w, scope=stock, path=j, **dict(zip(METRICS,row,strict=True))))
    for i,j in combinations(range(len(RULES)), 2):
        a, b = data[RULES[i]], data[RULES[j]]
        result["pairs"][f"{i}_{j}"] = {
            w:{scope:{name:paired(a[w,scope],b[w,scope],t) for name,t in by.items()} for scope in STOCKS}
            for w,by in obs.items()}
    return finish(out, validate(result), {"metrics.csv":table})


def validate(v):
    check_hashes(v, FILES)
    prev = wr.validate(read(wr.OUT))
    obs = targets()
    require(v["plan"] == PLAN and list(v["cases"])==RULES and len(RULES)==4 and
            list(v["pairs"])==[f"{i}_{j}" for i,j in combinations(range(4),2)], "Design")
    def arr(x):
        a=np.asarray(x)
        require(a.shape==(13,) and np.isfinite(a).all(), "All metrics")
        return a
    for w, by in obs.items():
        for src, target in by.items():
            np.testing.assert_allclose(target, v["targets"][w][src], atol=1.e-13,rtol=0.)
            for scope in STOCKS:
                means=[]
                for key in RULES:
                    block=v["cases"][key]["results"][w][scope]
                    p=arr(block["pooled"])
                    if scope=="physical":
                        for i,f in enumerate(METRICS[:8]):
                            close(p[i],prev["cases"][key]["economics"]["windows"][w]["cor"][f])
                    d=block["survey"][src]
                    lo,mid,hi,n,mae=map(arr,[d[k] for k in ("low","median","high","below","mae")])
                    require(np.all((lo<=mid)&(mid<=hi)&(n>=0)&(n<=N)&(mae>=0)&(mae<=np.maximum(
                        losses(lo[None],target),losses(hi[None],target))[0]+1.e-10)), "Ordered support")
                    f=np.array([d["factor"][k] for k in SETS])
                    require(f.shape==(3,3) and f.min()>=1. and np.all(np.diff(f,axis=1)>=-1.e-13)
                            and np.all(np.diff(f,axis=0)>=-1.e-13),"Nested scale bounds")
                    means.append(mae)
                for i,j in combinations(range(4),2):
                    pair=v["pairs"][f"{i}_{j}"][w][scope][src]
                    a,b=arr(pair["a"]),arr(pair["b"])
                    require(np.all((a>=0)&(b>=0)&(a+b<=N)) and
                            0<=pair["all_a"]<=N and 0<=pair["all_b"]<=N,"Pair counts")
                    np.testing.assert_allclose(means[i]-means[j],arr(pair["delta"]),atol=1.e-11,rtol=0.)
    for d in v["cases"].values():
        for w,(a,b) in qa.PERIODS.items():
            panels=d["results"][w]
            ref=panels["physical"]["survey"]["monthly"]
            for grp in panels.values():
                for series in grp["survey"].values():
                    for field in ("low","median","high","below","mae"):
                        np.testing.assert_allclose(arr(series[field])[INVARIANT],
                                                   arr(ref[field])[INVARIANT],atol=1.e-11,rtol=0.)
            rb=d["route_basis"][w]
            p = rb["primary"]
            t = obs[w]["monthly"]
            close(p["close10"], t[10]/t[11],1.e-11)
            require(min(p["under"],p["over"])>=0 and p["under"]+p["over"]<=N and 0<p["simulation"][0]<=p["simulation"][1]<=p["simulation"][2],
                    "Spread profile")
            for group, expected in zip(PLAN["omit"],(1,b-a,b-a-1),strict=True):
                q=rb["sensitivity"][group]
                require(q["masks"]==expected and q["lowest_data"]>0 and
                        q["lowest_data"]/q["largest_simulation"]<=q["matched_lower"]+1.e-11
                        and q["matched_lower"]<=q["slot10_lower"]+1.e-11,"Common masks")
            z=rb["sensitivity"]["all"]
            close(z["largest_simulation"],p["simulation"][2],1.e-12)
            close(z["slot10_lower"],p["close10"]/p["simulation"][2],1.e-12)
        x=d["switches"]
        require(0<=x["sizes"]<=min(x["route_size"],x["basis_size"]) and
                x["route_size"]<=x["route"]<=N and x["basis_size"]<=x["basis"]<=N and
                x["sizes"]<=x["signs"]<=min(x["route"],x["basis"]), "Joint histories")
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--contracts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--publish",action="store_true")
    cfg = p.parse_args()
    report = run(cfg.src, cfg.base, cfg.contracts, cfg.out)
    if cfg.publish:
        write_json(OUT,report)
