"""#860. Two same-contract moves on each signed D parent and child."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_draw_shared as shared, dispatch_error_support as calendar_hits,
               dispatch_industry_issue as issue, dispatch_industry_mark_clock as clock,
               dispatch_industry_marking as marking, dispatch_industry_roll_news as news,
               dispatch_v2_calendar_book as book)
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT / "references/lc_evidence_dispatch_industry_curve_move_20261229.json"
PUBLIC = VERIFY / REG.name
FILE_TEST = ROOT / "tests/test_lc_dispatch_industry_curve_move.py"
FILES = list(dict.fromkeys([
    *marking.FILES, marking.PUBLIC, *clock.FILES, clock.PUBLIC, *news.FILES, news.PUBLIC,
    *shared.FILES, *calendar_hits.FILES, REG, Path(__file__).resolve(), FILE_TEST,
]))
BAND = .01
EPS = 1.e-10
SIGNS = 1.e-12
WINDOWS = marking.loss.WINDOWS
DATES = tuple(marking.matched.DATES)
PROJECT = np.array([[1., 0.], [0., 1.], [.5, .5], [-1., 1.]])
TERMS = ("near", "far", "common", "shape")


def signature():
    require(read(REG)["id"] == 860 and len(DATES) == 22 and tuple(book.ref.DAYS) == DATES
            and book.EPS == issue.third.EPS == marking.loss.EPS == EPS,
            "Frozen calendar, shape pricing, and tolerance")
    return issue.basis.canonical(fingerprints(FILES))


def _same(a, b, why):
    require(np.shape(a) == np.shape(b) and np.allclose(a,b,rtol=0.,atol=EPS), why)


def pair_moves(near_open, far_open, near_exit, far_exit):
    arrays = [np.asarray(x,float) for x in (near_open,far_open,near_exit,far_exit)]
    require(all(np.isfinite(x).all() and (x>0.).all() for x in arrays), "Positive quotes")
    h,j,f,g = arrays
    return np.stack([np.log(f/h), np.log(g/j)],axis=-1)


def _model(lab, edition, cert819, cert828):
    p = issue.basis.folder(lab) / f"third{edition}.npz"
    cal = book.ref.private(lab) / "calendar" / f"{edition}.npz"
    require(digest(p) == cert828["private"] and digest(cal) == cert819["private"]
            and read(p.with_suffix(".json"))==cert828 and read(cal.with_suffix(".json"))==cert819,
            "Signed three- and two-maturity ledgers")
    with np.load(p,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    with np.load(cal,allow_pickle=False) as f:
        quotes=f["book"]
    require(all(cert828[k]==v for k,v in issue.certify(data).items())
            and book.certify(quotes)==cert819["layers"],"Frozen eligibility, prices, and state support")
    parents=issue.groups(data)
    results={}
    for i,d in enumerate(DATES):
        rows=slice(8*i,8*i+8)
        delayed=d=="2026-03"
        issue_book=slice(1,9) if delayed else slice(0,1)
        issue_third=slice(1,9) if delayed else slice(0,1)
        exit_book=slice(9,73) if delayed else slice(1,9)
        n=64 if delayed else 8
        require(tuple(book.ref.PAIRS[rows])==tuple((d,k) for k in range(8)),
                "Original parent-major addresses")
        def take(src, where, field):
            f=src[rows,:,where,book.rows.BOOK.index(field)]
            _same(f[:,0],f[:,1],"One physical representative for each pair of root signs")
            return f[:,0]
        h=take(quotes,issue_book,"H").reshape(n,1)
        j=data["J"][rows,0,issue_third].reshape(n,1)
        f=take(quotes,exit_book,"F").reshape(n,8)
        g=take(quotes,exit_book,"H").reshape(n,8)
        x=pair_moves(h,j,f,g)
        _same(np.log(j/h).ravel(), parents[d]["a"], "Current H/J and archived spread")
        _same(x[:,:,1]-x[:,:,0],parents[d]["u"],"Match the old revaluation on every address")
        results[d]=x
    require(sum(len(x)*8 for x in results.values())==1856,"No sign or depth reweighting")
    return results


def _observations(package, details, benchmark, mark):
    levels=package["levels"]["10"]
    matched=marking.loss._observations(DATES, list(details["records"]["10"][mark]))[0]
    full={}
    cpi={}
    for before, after in zip(levels,list(levels)[1:]):
        a,b=levels[before],levels[after]
        require(strip_shift(before)==after and [v["code"] for v in a["legs"][1:]]==
                [v["code"] for v in b["legs"][:2]], "Two matching actual contract codes")
        q = [clock.select_quote(r,k,mark)[0] for r,k in ((a,1),(a,2),(b,0),(b,1))]
        if None not in q:
            full[after]=pair_moves(*q)
        if after in DATES:
            require(after in full and before in package["cpi"] and after in package["cpi"]
                    and after in matched, "Use both original #829 quotes without filling")
            cpi[after]=float(np.log(package["cpi"][after]/package["cpi"][before]))
            require(abs(np.diff(full[after])[0]-matched[after]["actual_change"])<=EPS,
                    "Nominal relative move equals old #829 market value")
    require(len(full)==36 and tuple(cpi)==DATES, "Presigned observation cohort")
    prior=benchmark["full"]
    values=np.array(list(full.values()))
    metrics=series_stats(values)
    require(metrics["n"]==prior["n"] and metrics["same_sign"]["count"]==prior["same_sign"],
            "Recover #859 observation-only cohort")
    for a,b in ((metrics["corr"],prior["corr"]),
                (metrics["rms"]["shape"],prior["rms_shape"])):
        require(abs(a-b)<=EPS,"Same observed two-leg direction, covariance, and shape")
    return full,cpi


def strip_shift(month):
    return clock.strip.src.src.shift(month,1)


def covariance(x):
    a=np.asarray(x,float)
    require(a.ndim==2 and a.shape[1]==2 and len(a)>0 and np.isfinite(a).all(),
            "Finite two-leg rows")
    centered=a-a.mean(0)
    return centered.T @ centered / len(centered)


def _signs(x):
    a=np.asarray(x,float)
    s=(a>SIGNS).astype(int)-(a < -SIGNS).astype(int)
    return s[...,0]*s[...,1]


def _variances(matrix):
    require(matrix.shape==(2,2) and np.allclose(matrix,matrix.T,rtol=0.,atol=EPS)
            and np.linalg.eigvalsh(matrix).min()>=-EPS,"A valid two-leg covariance matrix")
    v=np.einsum("ki,ij,kj->k",PROJECT,matrix,PROJECT)
    return dict(zip(TERMS,np.maximum(v,0.).tolist(),strict=True))


def describe_cov(matrix):
    v=_variances(matrix)
    denom=np.sqrt(v["near"]*v["far"])
    return dict(
        covariance=float(matrix[0,1]),corr=float(matrix[0,1]/denom) if denom>0. else None,
        variance=v,sd={k:float(np.sqrt(x)) for k,x in v.items()},
    )


def moment(mean, matrix, second=None):
    means=PROJECT @ np.asarray(mean,float)
    cov=describe_cov(matrix)
    if second is None:
        second=np.array(list(cov["variance"].values())) + means**2
    return dict(**cov,mean=dict(zip(TERMS,means.tolist(),strict=True)),
                rms=dict(zip(TERMS,np.sqrt(np.maximum(second,0.)).tolist(),strict=True)))


def series_stats(a):
    a=np.asarray(a,float)
    sign=_signs(a)
    return dict(n=len(a),same_sign=dict(
        count=int((sign>0).sum()),opposite=int((sign<0).sum()),flat=int((sign==0).sum())),
        **moment(a.mean(0),covariance(a)))


def monthly(quote):
    require(quote.ndim==3 and quote.shape[1:]==(8,2) and len(quote) in (8,64),
            "Parent by child paired developments")
    flattened=quote.reshape(-1,2)
    mu=flattened.mean(0)
    parents=quote.mean(1)
    W=np.mean([covariance(row) for row in quote],axis=0)
    B=covariance(parents)
    total=covariance(flattened)
    _same(W+B,total,"Law of covariance at fixed month")
    return dict(mean=mu,within_parent=W,between_parent=B,within_month=total,
                same=float((_signs(flattened)>0).mean()),
                centered_same=float((_signs(flattened-mu)>0).mean()))


def exact_covariance(blocks, dates):
    # First implementation uses the original #684 pairwise-product identity.
    expected=np.zeros((2,2))
    for i,j in ((0,0),(0,1),(1,1)):
        linked=[x[:,[i,j]] for x in blocks]
        expected[i,j]=expected[j,i]=shared.exact(linked,dates)
    # Independently subtract the variance of the sample mean from the full
    # month/branch mixture. Integrate the joint mean only over shared letters.
    n=len(blocks)
    centers=[x-x.mean(0) for x in blocks]
    within=np.array([covariance(x) for x in blocks])
    mean_cov=within.sum(0)
    for j, end in enumerate(dates):
        start=end-(2 if len(blocks[j])==512 else 1)
        for i in range(j):
            overlap=dates[i]-start+1
            if overlap<=0:
                continue
            common=8**overlap
            left=centers[i].reshape(-1,common,2).mean(0)
            right=centers[j].reshape(common,-1,2).mean(1)
            cross=left.T @ right / common
            mean_cov += cross+cross.T
    between=covariance(np.array([v.mean(0) for v in blocks]))
    mixture=between+within.mean(0)
    _same(expected,mixture-mean_cov/(n*n),"Independent calendar expectation from variance of the mean")
    return expected


def _calendar_date(day):
    y,m=map(int,day.split("-"))
    return 12*y+m


def model_stats(values, dates):
    z=[monthly(x) for x in values]
    aa=np.array([q["mean"] for q in z])
    mid=covariance(aa)
    W,B,total=(np.mean([q[k] for q in z],axis=0)
               for k in ("within_parent","between_parent","within_month"))
    _same(W+B,total,"Fixed-month and fixed-parent variance layers")
    n=len(aa)
    mixture=mid+total
    expected=exact_covariance([p.reshape(-1,2) for p in values], dates)
    return dict(
        n=n,physical_addresses=sum(x.shape[0]*8 for x in values),
        monthly_means=series_stats(aa), within_parent=describe_cov(W), between_parent=describe_cov(B),
        within_month=describe_cov(total), mixture=moment(aa.mean(0),mixture),
        centered_monthly_same_sign_probability=float(np.mean([q["centered_same"] for q in z])),
        pooled_but_month_equal_same_sign_probability=float(np.mean([q["same"] for q in z])),
        one_draw_iid=describe_cov(mid+(1-1/n)*total),
        one_draw_shared=describe_cov(expected),
    )


def _support(values, actual, dates):
    stored=[]
    for a,b in zip(values,actual,strict=True):
        err=a.reshape(-1,2)-b
        terms=err @ PROJECT.T
        stored.append(dict(
            near=np.abs(terms[:,0])<=BAND,far=np.abs(terms[:,1])<=BAND,
            common=np.abs(terms[:,2])<=BAND,shape=np.abs(terms[:,3])<=BAND,
            both_legs=np.max(np.abs(terms[:,:2]),axis=1)<=BAND,
        ))
    out={}
    for label in stored[0]:
        chars=[m[label] for m in stored]
        report, hits=calendar_hits.summarize(chars, dates)
        out[label]=dict(row_hits=hits,aggregate=dict(
            any_month=report["months"],matching_addresses=report["matching_rows"],
            max_shared=report["calendar"]["maximum"],max_independent=report["independent"]["maximum"],
        ))
    return out


def compute(lab, edition):
    code=signature()
    lab=Path(lab).resolve()
    require(edition in ("A","B") and not lab.is_relative_to(ROOT),"Authorized A or B location")
    home=issue.basis.folder(lab)
    certs={str(i):read(m.PUBLIC) for i,m in [(819,book),(825,clock.finance),(828,issue),(829,marking),(859,news)]}
    require({k:x["private"] for k,x in certs.items()}==read(REG)["private_ancestors"]
            and book.verify(certs["819"])[0] and issue.verify(certs["828"])[0],
            "Registered, independently signed model and quotation archives")
    marking.verify(certs["829"])
    news.verify(certs["859"])
    pricing, valuation = [home/f"{name}{edition}.json" for name in ("finance","repricing")]
    # Verify the old signed evaluation independently of the independent raw-pair reconstruction.
    require(digest(pricing)==certs["825"]["private"] and digest(valuation)==certs["829"]["private"]
            and read(home/f"marking{edition}.json")==certs["829"],"Original #825 and #829 receipts")
    levels=read(pricing)
    package=clock.actual_forward_quotes(lab,edition)
    model=_model(lab,edition,certs["819"],certs["828"])
    private={"monthly_model":{},"markets":{},"distributions":{}}
    public={"model":{},"observed":{}}
    for d,x in model.items():
        private["monthly_model"][d]={k:v.tolist() if isinstance(v,np.ndarray) else v
                                     for k,v in monthly(x).items()}
    for mark in marking.loss.MARKS:
        full,cpi=_observations(package,levels,certs["859"]["results"][f"10_{mark}"],mark)
        private["markets"][mark]={d:dict(nominal=full[d].tolist(), cpi=cpi[d],
                                       real=(full[d]-cpi[d]).tolist()) for d in DATES}
        public["observed"][mark]={"full_nominal_36":series_stats(np.array(list(full.values()))),"matched":{}}
        private["distributions"][mark]={}
        for label,days in WINDOWS.items():
            dates=[_calendar_date(d) for d in days]
            values=[model[d] for d in days]
            with_cpi=[model[d]+cpi[d] for d in days]
            if mark=="close":
                real_model=model_stats(values,dates)
                nominal_model=model_stats(with_cpi,dates)
                for lam in ("within_parent","between_parent","within_month"):
                    _same(list(real_model[lam]["variance"].values()),
                          list(nominal_model[lam]["variance"].values()),"CPI shifts do not change within-month covariance")
                for lam in ("monthly_means","mixture","one_draw_shared","one_draw_iid"):
                    _same(real_model[lam]["variance"]["shape"],nominal_model[lam]["variance"]["shape"],
                          "A common CPI shift cancels from relative spreads")
                public["model"][label]={"real":real_model,"nominal_equivalent":nominal_model}
            x=np.array([full[d] for d in days])
            inflation=np.array([cpi[d] for d in days])
            real=x-inflation[:,None]
            _same(np.diff(x,axis=1),np.diff(real,axis=1),"CPI cancels in actual shape")
            nom, obs=series_stats(x),series_stats(real)
            supp=_support(values,real,dates)
            private["distributions"][mark][label]=supp
            obs_models=public["model"][label]
            common=obs_models["real"]["one_draw_shared"]["variance"]["common"]
            shape=obs_models["real"]["one_draw_shared"]["variance"]["shape"]
            require(min(obs["variance"]["common"],obs["variance"]["shape"])>0.,"Observed nonzero curve variation")
            public["observed"][mark]["matched"][label]=dict(
                real=obs,nominal=nom,cpi= {"mean":float(inflation.mean()),"sd":float(inflation.std())},
                support={k:v["aggregate"] for k,v in supp.items()},
                model_to_real_variance={"common":common/obs["variance"]["common"],
                                        "shape":shape/obs["variance"]["shape"]},
            )
    folder = lab/"夜间_20261229/曲线共变"
    local = folder/f"私人{edition}.json"
    issue.basis.seal(local,private)
    receipt=dict(id=860,code=code,private=digest(local),**public)
    issue.basis.seal(folder/f"汇总{edition}.json",receipt)
    require(code==signature(),"Unchanged upstream source on calculation")
    if edition=="B":
        require(read(folder/"汇总A.json")==receipt,"Exact A and B output agreement")
    return receipt


def verify(body):
    require(body["id"]==860 and body["code"]==signature()
            and len(bytes.fromhex(body["private"]))==32 and body["model"].keys()==WINDOWS.keys(),
            "Signed #860 output and pre-specified windows")
    for label,days in WINDOWS.items():
        models=body["model"][label]
        m=models["real"]
        n=len(days)
        require(n==m["n"]==models["nominal_equivalent"]["n"],
                "Equal total weight and one draw per date")
        require(m["physical_addresses"]==sum(512 if d=="2026-03" else 64 for d in days),
                "Preserve all native addresses")
        for k in TERMS:
            v=lambda key:m[key]["variance"][k]
            require(abs(v("within_parent")+v("between_parent")-v("within_month"))<=EPS
                    and abs(v("monthly_means")+v("within_month")-v("mixture"))<=EPS
                    and abs(v("monthly_means")+(1-1/n)*v("within_month")-v("one_draw_iid"))<=EPS,
                    "Public covariance layer identities")
        for mark,obs in body["observed"].items():
            z=obs["matched"][label]
            require(obs["full_nominal_36"]["n"]==36 and z["nominal"]["n"]==z["real"]["n"]==n,
                    "Same target months and two raw marks")
            require(abs(z["nominal"]["variance"]["shape"]-z["real"]["variance"]["shape"])<=EPS,
                    "Common CPI deflator does not alter a price spread move")
            for part in z["support"].values():
                require(0<=part["max_shared"]<=part["max_independent"]==part["any_month"]<=n,
                        "Original monthly address and natural-calendar restrictions")
    full=body["model"]["all_22"]["real"]
    return {m:dict(real=obs["matched"]["all_22"]["real"]["corr"],
                   D=full["one_draw_shared"]["corr"],
                   variance=obs["matched"]["all_22"]["model_to_real_variance"])
            for m,obs in body["observed"].items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lab",type=Path)
    parser.add_argument("--edition",choices=("A","B"))
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    require((args.lab is None)==(args.edition is None) and (not args.publish or args.edition=="B"),
            "Before publishing use both signed local editions")
    result=compute(args.lab,args.edition) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        issue.basis.seal(PUBLIC,result)
