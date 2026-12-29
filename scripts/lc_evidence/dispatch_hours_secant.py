"""#910. Original D tangent versus accepted quote-only nonlinear endpoints."""
from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import (dispatch_hours_strip as strip, dispatch_industry_opening_review as endpoint,
               dispatch_industry_mark_clock as clock)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

case = endpoint.run.case
D = case.case.original
s = strip.s
regime = s.obs
REG = ROOT / "references/lc_evidence_dispatch_hours_secant_20261230.json"
PUBLIC = VERIFY / REG.name
FILES = list(dict.fromkeys([*strip.FILES, strip.PUBLIC, *endpoint.FILES, endpoint.PUBLIC,
                            *clock.FILES, clock.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/"tests/test_lc_dispatch_hours_secant.py"]))
GROUPS = {
    "legacy_one_step": ("2024-10","2025-05"),
    "later_one_step": ("2025-10","2026-01"),
    "delayed": ("2026-03",),
}
DAYS = tuple(sorted(d for dates in GROUPS.values() for d in dates))
COLUMNS = strip.OBS
LAYER_N = (1,8,64,512,4096)
LAYERS = 5
PARENT = slice(10,13)
LEGS = slice(8,10)
OUTCOME = (0,1,2,3,8,9)
BAND, EQ_TOL, DETAIL_TOL = .01, 1.e-8, 1.e-10
canonical = strip.old.basis.canonical
near = strip.old.near


def plan():
    r = read(REG)
    require(r["id"] == 910 and r["cases"] == 40 and r["band"] == BAND and
            r["equation_tolerance"] == EQ_TOL and
            {k:tuple(v) for k,v in r["groups"].items()} == GROUPS
            and tuple(strip.COLUMNS[:2]) == ("past_demand","past_cost"),
            "Frozen five source cases and historical columns")
    return r


def directory(lab):
    path = (lab/"结构续验_20261230"/"有限位移复核").resolve()
    require(not path.is_relative_to(ROOT) and path.is_relative_to(lab), "Private output directory")
    return path


def frozen(path,value):
    if path.exists():
        require(read(path)==value,"Preserve previous signed replay")
    else:
        write_json(path,value)


def coefficients(joint,quote,radius):
    joint,quote,radius = (np.asarray(v,float) for v in (joint,quote,radius))
    require(joint.shape == quote.shape == radius.shape == (2,) and
            np.isfinite([joint,quote,radius]).all() and (radius>0).all() and
            np.all(abs(joint/radius)<=1.+DETAIL_TOL) and np.all(abs(quote/radius)<=1.+DETAIL_TOL),
            "Two signed history proposals in the original box")
    return (quote-joint)/radius


def root_shift(weight,radius):
    dx = np.zeros(27)
    dx[[0,23]] = weight[0]*radius[0]
    dx[1] = weight[1]*radius[1]
    return dx


def affine_layers(layers,tangent,coef):
    require(len(layers)==len(tangent)==LAYERS,"Complete state or control hierarchy")
    out = []
    for original,derivative in zip(layers,tangent,strict=True):
        require(derivative.shape==(4,*original.shape) and np.isfinite(derivative).all(),
                "Four signed columns on the identical address and coordinates")
        out.append(original+np.einsum("i,ijk->jk",coef,derivative[:2]))
    return out


def log_prediction(base,jac,weight):
    require(jac.shape==(4,*base.shape) and np.isfinite(jac).all(),
            "Four response columns and unchanged readout")
    return base+np.einsum("i,ijk->jk",weight,jac[:2])


def parent_rows(rows):
    cube = rows.reshape(-1,8,len(COLUMNS))[:,:,PARENT]
    require(np.array_equal(cube,np.broadcast_to(cube[:,:1],cube.shape)),
            "Each parent quote repeated unchanged to eight direct children")
    return cube[:,0]


def prices(book):
    q = book["opening"]
    return np.log(np.column_stack([q[p] for p in ("F","H","J")])/np.asarray(q["P"])[:,None])


@contextmanager
def at_root(t,root):
    previous = t.s
    try:
        t.s = root.copy()
        yield
    finally:
        t.s = previous


def residual(t,x,v):
    """Read all economic rows at supplied independent states and their transitions."""
    scaled = strip.gl.residual(t,x,v)
    z = [t.allocation(a,b) for a,b in zip(x,v,strict=True)]
    raw = [t.equations(x[i],z[i],z[i+1],False) for i in range(4)]
    raw.append(t.residual(x[-1],v[-1],scaled=False))
    amounts = dict(raw=raw,scaled=scaled.eq,transition=scaled.transition)
    require(all(np.isfinite(q).all() for a in amounts.values() for q in a),
            "Finite original raw, scaled and independent transition rows")
    return {k:[float(abs(q).max()) for q in a] for k,a in amounts.items()}


def face_counts(base,affine,nonlinear):
    require(set(base)==set(nonlinear) and (affine is None or set(affine)==set(base)),
            "Same constraint schema on comparison")
    out = {}
    for name,old in base.items():
        new = nonlinear[name]
        layers = LAYER_N[-1:] if name.startswith("leaf_") else LAYER_N[:-1]
        require(old.shape==new.shape==(sum(layers),) and (affine is None or affine[name].shape==old.shape),
                "Same branch hierarchy in each equation regime")
        def pack(test):
            return [int(q.sum()) for q in np.split(test,np.cumsum(layers)[:-1])]
        out[name] = dict(nonlinear=pack(old!=new))
        if affine is not None:
            out[name]["affine"] = pack(old!=affine[name])
            out[name]["different_end_face"] = pack(affine[name]!=new)
    return out


def rolled_compare(t,x,v,j):
    """One finite tangent endpoint. A domain failure remains visible in its own cell."""
    with at_root(t,x[0][0]):
        values,faces,r,errors = None,None,None,[]
        for label,method in (("readout",lambda:strip.preview(t,x,v,j)),
                             ("equations",lambda:residual(t,x,v)),
                             ("faces",lambda:regime.faces(t,x,v))):
            try:
                data = method()
            except (ValueError,ArithmeticError) as exc:
                errors.append(label+":"+type(exc).__name__)
                continue
            if label=="readout":
                values = data
            elif label=="equations":
                r = data
            else:
                faces = data
    return values,r,faces,errors


def catalogue(lab):
    receipt = read(endpoint.PUBLIC)
    endpoint.verify(receipt)
    legacy = case.report
    old = read(legacy.PUBLIC)
    legacy.verify(old)
    require(old["accepted"]==24 and receipt["paired"]["accepted"]==16,
            "Only the 24 archived and 16 accepted nonlinear quote-only cases")
    rows = {}
    for d in endpoint.run.NEW+endpoint.run.OLD:
        for k in range(8):
            record,sha = endpoint.run.sealed(lab,d,k,receipt["run"])
            require(record["numerical"] and record["check"]["support"],"Signed quote-only pair")
            rows[d,k] = (record,sha)
    require(canonical([sha for _,sha in rows.values()])==receipt["seals"] and
            digest(endpoint.run.folder(lab)/"comparison.json")==receipt["details"],
            "Unchanged #875 catalogue including #780 quotes")
    return rows,old


def endpoint_pair(t,tree,seal,key,proposal,catalogue_row,lab,legacy,edition):
    x,v = tree
    day,k,j = seal["day"],seal["pair"],seal["layer"]
    record,sha = catalogue_row
    old_case = day in endpoint.run.OLD
    path = (lab/"quote780" if old_case else endpoint.run.folder(lab))/day/f"pair{k}"
    chosen,updated = case.case.revised(t,x,key,(key["delta"],proposal["quote"]))
    header = record["review"]["input"]
    require(header==read(path/"registration.json") and header["origin"]==seal and
            header["delta"]==updated["delta"] and header["layer"]==j and
            key["delta"]==proposal["joint"] and key["sign"]==2*k+1,
            "Same exact original tree, collateral sign, units and finite displacement")
    if old_case:
        proof = path.parents[1]/f"details{edition}.json"
        require(digest(proof)==legacy["archive"] and read(proof)[f"{day}.{k}"]==digest(path/"verify.json"),
                "#780 accepted trees signed in both editions")
    trial = read(path/"trial.json")
    xx,vv = D.load(path/"tree.npz",trial["sha"])
    require(trial["numerical"] and np.array_equal(xx[0][0],chosen),"Accepted endpoint at the exact opening")
    coef = coefficients(proposal["joint"],proposal["quote"],proposal["radius"])
    change = root_shift(coef,proposal["radius"])
    near(xx[0][0]-x[0][0],change,"Original state coordinates only",1.e-12)
    require(np.array_equal(x[0][0,change==0],xx[0][0,change==0]),"All unrelated root coordinates identical")
    with at_root(t,xx[0][0]):
        nonlinear = strip.preview(t,xx,vv,j)
        face = regime.faces(t,xx,vv)
        eq = residual(t,xx,vv)
    require(max(max(z) for z in eq.values())<=EQ_TOL,"Full nonlinear residual at original tolerances")
    near(nonlinear[:,:10],record["check"]["values"],"Audit observation base and both leg marks",DETAIL_TOL)
    books = record["check"]["books"]
    require(len(books)==2 and books[0]["supported"]==books[1]["supported"],"Both signs have identical eligibility")
    for b in books:
        near(parent_rows(nonlinear),prices(b),"Independent original book values under both collateral signs",DETAIL_TOL)
        near(nonlinear[:,LEGS],b["repricing"],"Native 16-branch same-code book",DETAIL_TOL)
    meta = dict(seal=seal["tree"],case_sha=trial["sha"],audit_sha=sha,layer=j,target_count=8**j,
                opening_checked=True,certificate=record["review"]["trial"],nonlinear_eq=eq,
                collateral=books[0]["supported"])
    return (xx,vv), nonlinear, face, eq, coef, meta


def quotes(lab,ed):
    spot = endpoint.spot
    path = lab/"夜间_20261229"/"同码现货"/f"rows{ed}.json"
    receipt = read(spot.PUBLIC)
    spot.verify(receipt)
    require(digest(path)==receipt["private"],"Signed original target and completed same-leg marks")
    source = read(path)
    marks = clock.actual_forward_quotes(lab,ed)
    core = clock.clock._market_rows(lab.parent.parent,ed)[0]
    levels = marks["levels"]["10"]
    out = {}
    for day in DAYS:
        prev = (date.fromisoformat(day+"-01")-timedelta(days=1)).strftime("%Y-%m")
        before,after = levels[prev],levels[day]
        require(before["day"]==core[prev]["day"] and after["day"]==core[day]["day"] and
                [v["code"] for v in before["legs"][1:]]==[v["code"] for v in after["legs"][:2]],
                "Same D10 price and fixed delivery codes")
        out[day] = dict(origin=source[day]["model"], marks={})
        for mark in endpoint.spot.MARKS:
            parent = [clock.select_quote(before,i,mark)[0] for i in range(3)]
            parent = [float(np.log(z/float(core[prev]["spot"]))) if z is not None else None for z in parent]
            out[day]["marks"][mark] = dict(parent=parent,target=source[day]["actual"].get(mark))
    return out,digest(path)


def direction_file(lab,day,k,seal,proposal,j,code):
    path = strip.folder(lab)/f"lane{k}"/day
    a,b = (read(path/f"{ed}.json") for ed in "AB")
    f = path/"direction.npz"
    require(a==b and a["code"]==code and (a["day"],a["k"],a["tree"])==(day,k,seal["tree"])
            and a["opening"]==proposal and digest(f)==a["sha"]
            and np.shape(a["jac"])==(4,8**j,len(COLUMNS)),"Exact completed #908 A/B direction and observation")
    with np.load(f,allow_pickle=False) as z:
        require(set(z.files)=={k+str(i) for k in "xv" for i in range(5)},"Complete finite tangent layers")
        axes = tuple([z[k+str(i)] for i in range(5)] for k in "xv")
    return np.asarray(a["obs"]),np.asarray(a["jac"]),axes,digest(path/"A.json")


def count_true(x):
    return int(np.count_nonzero(x))


def matches(rows,marks,support):
    """Candidate pricing matches and joint physical scores on the original address."""
    parents = parent_rows(rows)
    market = rows[:,OUTCOME]
    raw_parent = np.asarray(marks["parent"],float)
    available = np.isfinite(raw_parent)
    parent_band = abs(parents-raw_parent)<=BAND
    spread = abs(np.diff(parents,axis=1)-np.diff(raw_parent))<=BAND
    parent_match = parent_band.all(1) if available.all() else None
    target = marks["target"]
    if target is None:
        outcome = {}
    else:
        truth = np.asarray(target)
        flags = endpoint.spot.masks(truth,market)
        setting = dict(legs=flags["both"],physical=flags["qi_close"],market=flags["first4"],
                       all_six=flags["both"]&flags["first4"])
        if parent_match is not None:
            setting["parent_and_legs"] = np.repeat(parent_match,8)&setting["legs"]
        if support is not None:
            setting["admissible_legs"] = support & setting["legs"]
            setting["admissible_all_six"] = support & setting["all_six"]
        outcome = setting
    parent_flags = {f"quote_{i+1}": parent_band[:,i] for i in range(3) if available[i]}
    parent_flags.update({f"spread_{i+1}": spread[:,i] for i in range(2) if available[i:i+2].all()})
    if parent_match is not None:
        parent_flags["all_three"] = parent_match
    return parent_flags | outcome


def disagreements(pred,result):
    require(pred.shape==result.shape and np.isfinite([pred,result]).all(),"Same compared log outcomes")
    gap = abs(result-pred)
    sign = endpoint.spot.sign(pred)!=endpoint.spot.sign(result)
    parent_pred,parent_result = parent_rows(pred),parent_rows(result)
    parent_gap = abs(parent_pred-parent_result)
    larger = (gap>BAND).sum(0)
    larger[PARENT] = (parent_gap>BAND).sum(0)
    changed = sign.sum(0)
    changed[PARENT] = (endpoint.spot.sign(parent_pred)!=endpoint.spot.sign(parent_result)).sum(0)
    return dict(peak=gap.max(0).tolist(), greater_band=larger.tolist(),
                absolute_sign_change=changed.tolist())


def stage(lab,ed,catalogue_data,legacy,tangent_signature=None):
    proposals = strip.history.proposals(lab.parent.parent,ed)
    actual,market_sha = quotes(lab,ed)
    base,root = (lab.parent.parent/k for k in ("交付与存量_20261226","交付与货权_20261227"))
    output = {}
    stream = s.inputs.stream(base,root,ed,0,1)
    try:
        for day,k,j,t,tree,seal,_,key in stream:
            if day not in DAYS:
                continue
            require(j==1+int(day==GROUPS["delayed"][0]),"Frozen address layout")
            x,v = tree
            proposal = proposals[day]
            with s.model.installed(t,"both"),strip.gl.parallel._single_thread(),np.errstate(all="raise",under="ignore"):
                with at_root(t,x[0][0]):
                    baseline = strip.preview(t,x,v,j)
                    face = regime.faces(t,x,v)
                    base_res = residual(t,x,v)
                require(max(max(z) for z in base_res.values())<=EQ_TOL,"Original signed policies")
                ids = slice(k*8**j,(k+1)*8**j)
                near(baseline[:,OUTCOME],np.asarray(actual[day]["origin"])[ids],
                     "Same signed #873 same-code target addresses",DETAIL_TOL)
                _,new,current_faces,new_equations,coef,meta = endpoint_pair(
                    t,tree,seal,key,proposal,catalogue_data[day,k],lab,legacy,ed)
                data = dict(meta,base_equations=base_res,real_shift=abs(new-baseline).max(0).tolist(),
                            faces=face_counts(face,None,current_faces))
                if tangent_signature is not None:
                    before,jac,(dx,dv),source = direction_file(lab,day,k,seal,proposal,j,tangent_signature)
                    near(before,baseline,"Original #908 log readouts",1.e-12)
                    pred = log_prediction(baseline,jac,coef)
                    X,V = affine_layers(x,dx,coef),affine_layers(v,dv,coef)
                    near(X[0][0]-x[0][0],root_shift(coef,proposal["radius"]),"Exact tangent root",1.e-12)
                    vv,rr,ff,fail = rolled_compare(t,X,V,j)
                    data.update(strip=source,affine_errors=fail,affine_eq=rr,
                                faces=face_counts(face,ff,current_faces),
                                error=disagreements(pred,new),effect=disagreements(pred-baseline,new-baseline),
                                readout_curvature=None if vv is None else disagreements(pred,vv),
                                remaining_policy=None if vv is None else disagreements(vv,new),
                                arrays={"baseline":baseline.tolist(),"linear":pred.tolist(),
                                        "affine":None if vv is None else vv.tolist(),"nonlinear":new.tolist()})
                output[f"{day}.{k}"] = data
            if day==DAYS[-1] and k==7:
                break
    finally:
        stream.close()
    require(len(output)==40,"All five days, all eight retained roots")
    return dict(rows=output,truth={d:actual[d]["marks"] for d in DAYS},
                market=market_sha,strip=tangent_signature)


def metrics(rows,truth,days):
    output = {}
    for mark in endpoint.spot.MARKS:
        monthly = []
        for day in days:
            cases = rows[day]
            actual = truth[day][mark]
            values = {key:np.concatenate([r["arrays"][key] for r in cases]) for key in ("baseline","linear","nonlinear")}
            support = np.concatenate([r["collateral"] for r in cases])
            flags = {key:matches(value,actual,support if key=="nonlinear" else None)
                     for key,value in values.items()}
            out = {}
            for k,a in flags["linear"].items():
                b = flags["nonlinear"][k]
                require(a.shape==b.shape,"Same address masks")
                out[k] = dict(tested=len(a),baseline=count_true(flags["baseline"][k]),
                              linear=count_true(a),nonlinear=count_true(b),
                              lost=count_true(a&~b),gained=count_true(~a&b))
            if "admissible_legs" in flags["nonlinear"]:
                out["qualified_nonlinear_legs"] = dict(tested=len(support),
                    count=count_true(flags["nonlinear"]["admissible_legs"]))
                out["qualified_nonlinear_all_six"] = dict(tested=len(support),
                    count=count_true(flags["nonlinear"]["admissible_all_six"]))
            monthly.append(out)
        combined = {}
        for month in monthly:
            for key,item in month.items():
                if key not in combined:
                    combined[key] = dict(available_dates=0,**{k:0 for k in item})
                combined[key]["available_dates"] += 1
                for k,v in item.items():
                    combined[key][k] += v
        output[mark] = combined
    return output


def maxima(data,field):
    arrays = [r[field] for r in data if r[field] is not None]
    if not arrays:
        return None
    return {key:np.asarray([z[key] for z in arrays]).max(0).tolist() for key in arrays[0]}


def error_totals(data,name):
    arrays = [r[name] for r in data if r[name] is not None]
    if not arrays:
        return None
    return dict(cases=len(arrays),
                peak=np.max([x["peak"] for x in arrays],axis=0).tolist(),
                greater_band=np.sum([x["greater_band"] for x in arrays],axis=0).tolist(),
                sign_changes=np.sum([x["absolute_sign_change"] for x in arrays],axis=0).tolist())


def summary(detail):
    dates = {d:[detail["rows"][f"{d}.{k}"] for k in range(8)] for d in DAYS}
    out = {}
    for label,group in {"all":DAYS,**GROUPS}.items():
        data = [case for day in group for case in dates[day]]
        parent_changed = []
        market_changed = []
        for d in group:
            combined = {a:np.concatenate([r["arrays"][a] for r in dates[d]]) for a in ("linear","nonlinear")}
            a,b = (combined[k] for k in ("linear","nonlinear"))
            parent_changed.append(endpoint.spot.sign(parent_rows(a).mean(0))!=
                                  endpoint.spot.sign(parent_rows(b).mean(0)))
            market_changed.append(endpoint.spot.sign(a[:,OUTCOME].mean(0))!=
                                  endpoint.spot.sign(b[:,OUTCOME].mean(0)))
        families = {}
        for row in data:
            for name,facet in row["faces"].items():
                combined = families.setdefault(name,{})
                for measure,counts in facet.items():
                    if measure not in combined:
                        combined[measure] = np.zeros(len(counts),int)
                    combined[measure] += counts
        faces = {k:{c:v.tolist() for c,v in a.items()} for k,a in families.items()}
        out[label] = dict(dates=len(group), cases=len(data),
                          outcomes=sum(r["target_count"] for r in data),
                          parents=sum(r["target_count"]//8 for r in data),
                          support=sum(sum(r["collateral"]) for r in data),
                          errors={k:error_totals(data,k) for k in ("error","effect","readout_curvature","remaining_policy")},
                          faces=faces, failures={p:sum(any(q.startswith(p+":") for q in r["affine_errors"]) for r in data)
                                                 for p in ("readout","equations","faces")},
                          changed_cases={a:sum(any(any(z.get(a,[])) for z in r["faces"].values()) for r in data)
                                         for a in ("affine","nonlinear","different_end_face")},
                          residuals={k:maxima(data,k) for k in ("base_equations","nonlinear_eq","affine_eq")},
                          affine_outside_tolerance=sum(r["affine_eq"] is not None and
                              max(max(z) for z in r["affine_eq"].values())>EQ_TOL for r in data),
                          max_finite_shift=np.max([r["real_shift"] for r in data],axis=0).tolist(),
                          market=metrics(dates,detail["truth"],group),
                          month_mean_parent_sign_changes=np.sum(parent_changed,axis=0).tolist(),
                          month_mean_outcome_sign_changes=np.sum(market_changed,axis=0).tolist())
    return out


def source_receipt(lab):
    a = read(strip.PUBLIC)
    strip.verify(a)
    require(strip.review(lab)==a,"Complete #908 signed A/B review including the original derivatives")
    return a


def anchors(lab):
    entries,legacy = catalogue(lab)
    a,b = (stage(lab,edition,entries,legacy) for edition in "AB")
    require(a==b,"Same 40 accepted endpoints in A and B")
    folder = directory(lab)
    folder.mkdir(parents=True,exist_ok=True)
    frozen(folder/"anchors.json",a)
    return dict(cases=len(a["rows"]),parents=sum(r["target_count"]//8 for r in a["rows"].values()),
                outcomes=sum(r["target_count"] for r in a["rows"].values()))


def compute(lab):
    plan()
    original = fingerprints(FILES)
    receipt = source_receipt(lab)
    entries,legacy = catalogue(lab)
    a,b = (stage(lab,edition,entries,legacy,receipt["source"]) for edition in "AB")
    require(a==b and original==fingerprints(FILES),"Two identical, complete archives and unchanged code")
    home = directory(lab)
    before = home/"anchors.json"
    require(before.is_file(),"First sign the archived endpoint addresses before comparing tangents")
    first = read(before)
    require(a["truth"]==first["truth"] and a["market"]==first["market"] and
            all(all(r[k]==v for k,v in first["rows"][address].items() if k!="faces")
                for address,r in a["rows"].items()),"Same preread nonlinear endpoints")
    private = home/"comparison910.json"
    frozen(private,a)
    aggregate = summary(a)
    return dict(id=910, editions=2, source=original, private=digest(private), anchors=digest(before),
                strip=receipt["private"], aggregate=aggregate, aggregate_sha256=canonical(aggregate))


def verify(body):
    plan()
    receipt = read(strip.PUBLIC)
    strip.verify(receipt)
    require(set(body)=={"id","editions","source","private","anchors","strip","aggregate","aggregate_sha256"}
            and body["id"]==910 and body["editions"]==2 and body["source"]==fingerprints(FILES)
            and body["strip"]==receipt["private"] and
            all(len(bytes.fromhex(body[k]))==32 for k in ("private","anchors","strip")),
            "Public registration and complete A/B source signatures")
    g = body["aggregate"]
    require(set(g)=={"all",*GROUPS} and body["aggregate_sha256"]==canonical(g),
            "Only registered aggregate groups")
    for label,rows in {"all":DAYS,**GROUPS}.items():
        n = sum(8**(1+int(d==GROUPS["delayed"][0]))*8 for d in rows)
        z = g[label]
        require(z["dates"]==len(rows) and z["cases"]==8*len(rows) and
                z["outcomes"]==z["support"]==n and z["parents"]==n//8,
                "Exact two arms' outcome and parent census")
        for k,q in z["residuals"].items():
            if q is not None:
                require(set(q)=={"raw","scaled","transition"} and
                        all(len(a)==(4 if name=="transition" else 5) and
                            all(np.isfinite(x) and x>=0 for x in a) for name,a in q.items()) and
                        (k=="affine_eq" or max(max(a) for a in q.values())<=EQ_TOL),
                        "Original untouched baseline and nonlinear residuals")
        for q in z["errors"].values():
            if q is not None:
                require(0<q["cases"]<=z["cases"] and
                        len(q["peak"])==len(q["greater_band"])==len(q["sign_changes"])==len(COLUMNS)
                        and all(np.isfinite(x) and x>=0 for x in q["peak"]) and
                        all(type(x) is int and 0<=x<=n for col in ("greater_band","sign_changes") for x in q[col]),
                        "Finite and bounded readout aggregates")
        for mark in endpoint.spot.MARKS:
            for row in z["market"][mark].values():
                require(0<row["available_dates"]<=len(rows) and 0<row["tested"]<=n and
                        all(type(x) is int and 0<=x<=row["tested"] for x in row.values()),
                        "No unobserved month counted as a failed quote")
                if "baseline" in row:
                    require(row["nonlinear"]==row["linear"]-row["lost"]+row["gained"],
                            "Same historical addresses under both forecasts")
    return dict(cases=g["all"]["cases"], outcomes=g["all"]["outcomes"],
                nonlinear_peak=max(g["all"]["residuals"]["nonlinear_eq"]["scaled"]),
                affine_outside_tolerance=g["all"]["affine_outside_tolerance"])


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab",type=lambda x:Path(x).resolve())
    parser.add_argument("--anchors",action="store_true")
    parser.add_argument("--publish",action="store_true")
    args = parser.parse_args()
    require(not (args.anchors and args.publish) and (args.lab or not (args.anchors or args.publish)),
            "Use a private lab to preread or replay. Only the completed replay can publish.")
    if args.anchors:
        plan()
        print(anchors(args.lab))
        return
    result = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        frozen(PUBLIC,result)


if __name__=="__main__":
    main()
