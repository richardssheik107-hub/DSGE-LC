"""#459. Loss separation for one common forecast mixture and movable SMM month ends."""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning,linprog

from . import live_stock_target as stock
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

DOC=ROOT/"references/lc_evidence_live_month_bound_20261225.json"
require(digest(DOC,True)=="046e8b1b624e1a341bc1d0e5b62e34924f459caa5f604f63555258b594aac47a",
        "Changed boundary protocol")
P=read(DOC)
OUT=VERIFY/DOC.name
PRIOR=VERIFY/"lc_evidence_live_survey_mixture_20261225.json"
FILES=[DOC,PRIOR,stock.OUT,*stock.FILES,Path(__file__).resolve(),ROOT/"tests/test_lc_live_month_bound.py"]
SETS=("all","dynamic")
SCALES=("fixed","flexible")
METHODS=("inherited","pair","joint")
MARGIN=P["numerics"]["margin"]
TOL=P["numerics"]["equality"]
LEDGERS=("dual.csv","coefficients.csv")


def same(a,b):
    np.testing.assert_allclose(a,b,atol=TOL,rtol=0.)


def pin():
    require(digest(PRIOR,True)==P["inputs"]["live_survey_mixture"]
            and digest(stock.OUT,True)==P["inputs"]["live_stock_target"]
            and digest(Path(stock.__file__),True)==P["source_hash"],"Frozen observations and comparison")
    stock.validate(read(stock.OUT))
    old=read(PRIOR)
    require(old["sha256_lf"][stock.OUT.relative_to(ROOT).as_posix()]==digest(stock.OUT,True),
            "Same observed targets as #458")


def data(study,version):
    pin()
    a=stock.load(study,version)
    n,obs,pred,anchors,levels,q=a
    active=stock.windows(anchors)["paired"]
    cols=np.array([stock.LEVELS.index(stock.T[i]) for i in active])
    require(len(active)==12 and cols[-1]==len(stock.LEVELS)-2,"Main clock, no terminal extension")
    # Do not include the final post-registration observation, even as a movable coordinate.
    M,L,C,R=levels[:,:cols[-1]+1]
    index=np.eye(len(M))[cols]-np.eye(len(M))[cols-1]
    moves=index*(R-L)
    nonzero=np.flatnonzero(np.any(moves!=0.,axis=0))
    require(len(nonzero)==11,"Exactly eleven movable shared levels")
    moves=moves[:,nonzero]
    a,b=index@M,index@L
    same(a,obs[active,2])
    require(np.all(np.minimum(L,R)<=C+TOL) and np.all(C<=np.maximum(L,R)+TOL),"Calendar enclosure")
    g=obs[active,0]
    steel,primary,total=q[:,active]
    r=np.stack([a,b,a-steel+g,b-total+g,steel-g,primary-g,obs[active,3]])
    require(np.all(np.isfinite(r)) and min((r*r).sum(1))>0.,"Positive fixed denominators")
    prior=rows(study/"实据校核_20261225"/("调查混合"+version)/"proof.csv",
               read(PRIOR)["local_sha256"]["proof.csv"])
    selected={(v["scope"],v["scale"]):v for v in prior if v["window"]=="paired"
              and v["clock"]=="last" and v["targets"]=="joint"}
    require(len(selected)==4 and all(v["status"]=="excluded" for v in selected.values()),"Inherited tests")
    return n,r,pred[:,active],moves,selected


def arrays(names,pred,scope):
    active=[i for i,k in enumerate(names) if scope=="all" or k.endswith("_6_3")]
    require(len(active)==(14 if scope=="all" else 4),"Every frozen tree/layer")
    y,u,b=pred[active].transpose(2,0,1)
    d=np.stack([u,u,u,u,y,y,b])
    h=np.zeros_like(d)
    h[2:4]=-y
    return d,h


def forms(r,d,h,moves):
    """Linear, symmetric quadratic and exposure to each log-endpoint fraction."""
    den=(r*r).sum(1)
    l=-2.*np.einsum("kit,kt->ki",d,r)/den[:,None]
    v=d@h.transpose(0,2,1)
    q=(d@d.transpose(0,2,1)+v+v.transpose(0,2,1))/den[:,None,None]
    effects=np.zeros((*l.shape,moves.shape[1]))
    for k in (1,3):
        effects[k]=-2.*(d[k]@moves)/den[k]
    same(den[1]*effects[1],den[3]*effects[3])
    return l,q,effects


def lower_coefficients(l,q,effects,flexible):
    """Relax the mixture to arbitrary pair probabilities after combining endpoint effects."""
    i,j=np.triu_indices(l.shape[1])
    w=.5*(l[:,i]+l[:,j])
    m=.5*(effects[:,i,:]+effects[:,j,:])
    # The two moving targets have proportional endpoint effects with the same sign.
    # Allowing a new endpoint vector for each pair only enlarges the admissible set.
    paired=np.minimum(m,0.).sum(2)
    loose=np.minimum(0.,effects).sum(2)
    naive=.5*(loose[:,i]+loose[:,j])
    require(np.all(paired>=naive-TOL) and np.all(paired<=TOL),"Pairwise refinement")
    alpha=(0.,1.) if flexible else (1.,)
    raw=np.column_stack([w+a*q[:,i,j] for a in alpha])
    return (raw,raw+np.tile(naive,(1,len(alpha))),raw+np.tile(paired,(1,len(alpha))),
            np.tile(i,len(alpha)),np.tile(j,len(alpha)),np.repeat(alpha,len(i)),m)


def optimize(matrix,indices):
    """LP finds candidate multipliers only. Finite products below establish the certificate."""
    allowed=matrix[indices]
    k,n=allowed.shape
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*threads.*")
        result=linprog(np.r_[np.zeros(k),-1.],A_ub=np.column_stack((-allowed.T,np.ones(n))),
                   b_ub=np.zeros(n),A_eq=[np.r_[np.ones(k),0.]],b_eq=[1.],
                   bounds=[(0.,None)]*k+[(None,None)],method="highs-ds",
                   options=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    v=np.zeros(len(matrix))
    if result.success and np.isfinite(result.x).all() and result.x[:-1].max()>0.:
        v[indices]=np.maximum(0.,result.x[:-1])
    else:
        v[indices]=1.
    return v/v.sum()


def check_dual(weights,allowed):
    require(weights.shape==(7,) and np.isfinite(weights).all() and np.min(weights)>=0.
            and abs(weights.sum()-1.)<=TOL and all(weights[k]==0. for k in range(7) if k not in allowed),
            "Nonnegative normalized certificate over allowed targets only")


def proof(key,weights,tensors):
    raw,loose,sharp,i,j,alpha,m=tensors
    check_dual(weights,P["targets"]["joint" if key=="joint" else "pair"])
    baseline=weights@raw
    weak=weights@loose
    bound=weights@sharp
    impact=np.einsum("k,kij->ij",weights,m)
    same(bound,baseline+np.tile(np.minimum(impact,0.).sum(1),len(bound)//len(m[0])))
    require(np.all(bound>=weak-TOL) and np.all(baseline>=bound-TOL),"Valid outer enclosures")
    return baseline,weak,bound


def display(x):
    """Conservatively display a lower bound, not the exact private margins."""
    return float(np.floor((float(x)-TOL)*10000.)/10000.)


def compute(study,version):
    names,r,pred,moves,selected=data(study,version)
    panel={}
    details,ledger=[],[]
    for scope in SETS:
        d,h=arrays(names,pred,scope)
        l,q,effects=forms(r,d,h,moves)
        for scale in SCALES:
            old=selected[scope,scale]
            matrices=lower_coefficients(l,q,effects,scale=="flexible")
            _,_,worst,i,j,alpha,_=matrices
            settings=dict(inherited=np.array(json.loads(old["dual"])),
                          pair=optimize(worst,P["targets"]["pair"]),
                          joint=optimize(worst,P["targets"]["joint"]))
            case={}
            for key,w in settings.items():
                raw,loose,bound=proof(key,w,matrices)
                if key=="inherited":
                    same(raw.min(),float(old["margin"]))
                status="excluded" if float(bound.min())>MARGIN else "undetermined"
                fields=dict(scope=scope,scale=scale,method=key)
                details.append(dict(**fields,weights=json.dumps(w.tolist()),status=status,
                                    source=raw.min(),loose=loose.min(),bound=bound.min()))
                for k in range(len(i)):
                    ledger.append(dict(**fields,i=i[k],j=j[k],alpha=alpha[k],source=raw[k],
                                       loose=loose[k],bound=bound[k]))
                case[key]=dict(status=status,margin=display(bound.min()))
                if key=="inherited":
                    case[key].update(source=display(raw.min()),loose=display(loose.min()))
            panel[scope+"_"+scale]=case
    tables=dict(zip(LEDGERS,(details,ledger),strict=True))
    public=dict(sha256_lf=fingerprints(FILES),sizes=dict(links=len(r[0]),moving=moves.shape[1],
                vertices=2**moves.shape[1],trees=[14,4]),panels=panel,records={k:len(t) for k,t in tables.items()})
    return public,tables


def validate(c):
    pin()
    check_hashes(c,FILES)
    require(set(c)=={"sha256_lf","local_sha256","sizes","panels","records"} and
            c["sizes"]==dict(links=12,moving=11,vertices=2048,trees=[14,4])
            and c["records"]==dict(zip(LEDGERS,(12,1035),strict=True))
            and set(c["local_sha256"])==set(LEDGERS)
            and all(len(x)==64 and set(x)<=set("0123456789abcdef") for x in c["local_sha256"].values()),
            "No endpoint or dated observations in the public ledger")
    cases=c["panels"]
    require(list(cases)==[a+"_"+b for a in SETS for b in SCALES],"Registered panels")
    for panel in cases.values():
        require(tuple(panel)==METHODS,"Certificate set")
        for method,rec in panel.items():
            fields={"margin","status"} if method!="inherited" else {"margin","status","source","loose"}
            require(set(rec)==fields and rec["status"] in ("excluded","undetermined")
                    and all(type(rec[k]) is float and np.isfinite(rec[k]) and round(rec[k],4)==rec[k]
                            for k in fields-{"status"})
                    and (rec["status"]!="excluded" or rec["margin"]>=0.),"Only rounded lower bounds")
        x=panel["inherited"]
        require(x["source"]>=x["margin"]>=x["loose"] and
                panel["joint"]["margin"]>=panel["pair"]["margin"]>=x["margin"],"Nested multipliers")
    return c


def run(study,version,dest):
    require(not dest.resolve().is_relative_to(ROOT),"Write detailed bounds only outside Git")
    c,tables=compute(study,version)
    return validate(finish(private_directory(dest),c,tables))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--study",type=Path,required=True)
    cli.add_argument("--version",choices=("A","B"),required=True)
    cli.add_argument("--dest",type=Path,required=True)
    cli.add_argument("--public",action="store_true")
    args=cli.parse_args()
    c=run(args.study,args.version,args.dest)
    if args.public:
        write_json(OUT,c)
    elif OUT.exists():
        require(c==read(OUT),"Fresh comparison differs")
    print("Verified",args.version,c["records"])
