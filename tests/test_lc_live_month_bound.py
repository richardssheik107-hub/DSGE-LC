"""#459. Recover quadratic coefficients from direct losses at every shared endpoint vertex."""
import argparse
from copy import deepcopy
from itertools import product
import json
from math import floor,log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_month_bound as m
from scripts.lc_evidence.record import VERIFY,close,months,read,require,rows


def archive(study,v):
    live=study/"实据校核_20261225"
    def signed(path,key):
        h=read(VERIFY/f"lc_evidence_{key}_20261225.json")["local_sha256"][path.name]
        return rows(path,h)
    table=signed(live/("库存目标"+v)/"links.csv","live_stock_target")
    anchors=signed(live/("厂库月界"+v)/"labels.csv","live_inventory_clock")
    prior=signed(live/("调查混合"+v)/"proof.csv","live_survey_mixture")
    weights={(k["scope"],k["scale"]):json.loads(k["dual"]) for k in prior if
             k["targets"]=="joint" and k["clock"]=="last" and k["window"]=="paired"}
    # Build the links independently in chronological order. No extrapolated September level.
    all_dates=months("2024-07","2025-08")
    raw={z["month"]:z for z in anchors if z["archive"]=="intake" and z["month"] in all_dates}
    require(sorted(raw)==all_dates and len(raw)==14,"Only the initial archive")
    labels=[t for t in all_dates[1:] if t!="2025-04"]
    prev=dict(zip(all_dates[1:],all_dates))
    select=[z for z in table if z["month"] in labels]
    keys=list(dict.fromkeys(z["name"] for z in select))
    db={(z["name"],z["month"]):z for z in select}
    require(len(db)==len(select)==14*12 and len(keys)==14,"Complete response calendar")
    endpoints=[(float(raw[t]["last"]),float(raw[t]["right"])) for t in all_dates]
    choices=[(a,) if a==b else (a,b) for a,b in endpoints]
    corners=np.array(list(product(*choices)))
    require(corners.shape==(2048,14),"Full shared endpoint enumeration")
    cols=[all_dates.index(t) for t in labels]
    histories=np.log(corners[:,cols]/corners[:,[j-1 for j in cols]])
    def panel(n,k):
        return np.array([float(db[n,t][k]) for t in labels])
    def common(k):
        x=panel(keys[0],k)
        for name in keys:
            np.testing.assert_array_equal(x,panel(name,k))
        return x
    require(all(db[n,t]["previous"]==prev[t] for n,t in db),"Original lag retained")
    steel=np.array([log(float(raw[t]["steel"])/float(raw[prev[t]]["steel"])) for t in labels])
    np.testing.assert_allclose(common("steel"),steel,atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(common("last"),histories[0],atol=1.e-11,rtol=0.)
    g=common("plan")
    targets=(steel,histories,common("q_steel"),common("q_primary"),common("q_total"),common("realized_basis"),g)
    model=np.array([[panel(n,"production")-g,panel(n,"U"),panel(n,"B")] for n in keys])
    return keys,targets,model,weights


def extract(targets,model):
    """Direct SSE at all pure forecasts and half mixtures; no use of #459 linear forms."""
    steel,smm,sq,primary,total,basis,g=targets
    n=len(model)
    i,j=np.triu_indices(n)
    mid=(model[i]+model[j])*.5
    diag=np.flatnonzero(i==j)
    require(len(diag)==n,"All pure forecasts")
    y,u,b=mid.transpose(1,0,2)
    count=len(smm)
    # alpha=0 is never scored as a positive update. Use the two actual scales to
    # recover the limiting coefficient by extrapolating an affine polynomial.
    for a in (1.,.5):
        H=g+a*y
        for k,(truth,base,pred,denom) in enumerate((
                (steel,0.,a*u,steel),
                (smm,0.,a*u,smm[0]),
                (steel-sq,-H,a*u-H,steel-sq+g),
                (smm-total,-H,a*u-H,smm[0]-total+g),
                (sq,g,H,sq-g),
                (primary,g,H,primary-g),
                (basis,0.,a*b,basis))):
            divisor=a*float(denom@denom)
            actual=np.atleast_2d(truth)
            require(len(actual) in (1,count) and divisor>0.,"Fixed scale")
            out=[]
            for offset in range(0,len(actual),128):
                v=actual[offset:offset+128,None,:]
                change=(np.square(v-pred).sum(2)-np.square(v-base).sum(2))/divisor
                # If F(w) is homogeneous quadratic on the lifted simplex, then
                # Cij = 2 F((ei+ej)/2) - (F(ei)+F(ej))/2.
                coeff=2.*change-(change[:,diag[i]]+change[:,diag[j]])*.5
                out.append(coeff)
            yield a,k,np.vstack(out)


def arrays(targets,model):
    full={}
    terms={}
    for a,k,values in extract(targets,model):
        if a==1.:
            full[k]=values
        else:
            terms[k]=2.*values-full[k]
    return {0:terms,1:full}


def lower(tables,alpha,dual,n):
    """Compute minimum over actual endpoint vertices for every unordered pair."""
    selected=[(dual[k],tables[alpha][k]) for k in range(7) if dual[k]>0.]
    z=sum(weight*matrix for weight,matrix in selected)
    i,j=np.triu_indices(n)
    raw=z[0]
    least=z.min(0)
    diag=np.flatnonzero(i==j)
    # Compare with independent best vertex for each pure forecast separately.
    movement=(least-raw)[diag]
    loose=raw+(movement[i]+movement[j])*.5
    require(np.all(least+1.e-10>=loose),"Shared vertex restriction")
    return raw,loose,least,i,j


def independent(study,version,report,tables):
    names,targets,pred,prior=archive(study,version)
    duals={(k["scope"],k["scale"],k["method"]):k for k in tables["dual.csv"]}
    ledger={(k["scope"],k["scale"],k["method"],int(k["i"]),int(k["j"]),int(float(k["alpha"]))):k
            for k in tables["coefficients.csv"]}
    require(len(duals)==12 and len(ledger)==1035,"No duplicate pairs")
    checks=0
    for size in ("all","dynamic"):
        use=[j for j,n in enumerate(names) if size=="all" or n.split("_")[-2:]==["6","3"]]
        require(len(use)==(14 if size=="all" else 4),"Dynamic comparison")
        terms=arrays(targets,pred[use])
        for scale in ("fixed","flexible"):
            for label in ("inherited","pair","joint"):
                key=(size,scale,label)
                row=duals.pop(key)
                p=json.loads(row["weights"])
                require(len(p)==7 and min(p)>=0. and abs(sum(p)-1.)<1.e-12,"Certified nonnegative weights")
                if label=="inherited":
                    require(prior[size,scale]==p,"Inherited dual unchanged")
                if label!="joint":
                    require(all(v==0. for j,v in enumerate(p) if j not in (1,6)),"Exactly two targets")
                best=np.full(3,np.inf)
                for a in ([1] if scale=="fixed" else [0,1]):
                    raw,loose,worst,i,j=lower(terms,a,p,len(use))
                    for ii,jj,x,y,z in zip(i,j,raw,loose,worst,strict=True):
                        rec=ledger.pop((*key,int(ii),int(jj),a))
                        np.testing.assert_allclose([float(rec[q]) for q in ("source","loose","bound")],
                                                   [x,y,z],atol=1.e-10,rtol=0.)
                        checks+=len(targets[1])
                    best=np.minimum(best,[raw.min(),loose.min(),worst.min()])
                public=report["panels"][size+"_"+scale][label]
                for q,field,v in zip(("source","loose","bound"),("source","loose","margin"),best):
                    close(float(row[q]),v,tol=1.e-10)
                    if field in public:
                        require(public[field]==floor((v-1.e-10)*1.e4)/1.e4,"Published lower bounds")
                decision="excluded" if best[-1]>1.e-8 else "undetermined"
                require(decision==row["status"]==public["status"],"Independent certificate status")
    require(not duals and not ledger and checks==1035*2048,"All pairs and endpoints")
    return checks


def local(study,version,dest):
    c=m.validate(read(dest/"audit.json"))
    require(c==read(m.OUT),"Private audit and release")
    t={file:rows(dest/file,h) for file,h in c["local_sha256"].items()}
    print(version,"direct SSE pair-by-vertex checks",independent(study,version,c,t))

class TestMonthBound(unittest.TestCase):
    def test_pair_loose_gap(self):
        # Different pure forecasts prefer opposite endpoints. Mixing them before
        # bounding their endpoint effect cannot grant both independent choices.
        l=np.array([[1.,1.]])
        q=np.zeros((1,2,2))
        e=np.array([[[1.],[-1.]]])
        raw,naive,strong,i,j,a,_=m.lower_coefficients(l,q,e,True)
        np.testing.assert_array_equal(i,[0,0,1,0,0,1])
        np.testing.assert_array_equal(j,[0,1,1,0,1,1])
        np.testing.assert_array_equal(a,[0.,0.,0.,1.,1.,1.])
        np.testing.assert_allclose(naive,[[1.,.5,0.,1.,.5,0.]])
        np.testing.assert_allclose(strong,[[1.,1.,0.,1.,1.,0.]])

    def test_direct_random_mixtures(self):
        rng=np.random.default_rng(459)
        n,t=5,6
        g,sq,primary,total,steel,base,basis=rng.normal(size=(7,t))
        prices=rng.normal(size=(n,t,3))
        d,h=m.arrays([str(k) for k in range(14)],np.tile(prices,(3,1,1))[:14],"all")
        d,h=d[:,:n],h[:,:n]
        r=np.stack([steel,base,steel-sq+g,base-total+g,sq-g,primary-g,basis])
        jump=np.diff(np.eye(t+1),axis=0)*rng.normal(size=t+1)
        l,q,e=m.forms(r,d,h,jump)
        matrix=m.lower_coefficients(l,q,e,True)
        weights=np.zeros(7)
        weights[[1,3,6]]=[.25,.3,.45]
        _,_,lower_bound=m.proof("joint",weights,matrix)
        for _ in range(60):
            w=rng.dirichlet(np.ones(n))
            alpha=rng.uniform(.1,1.)
            x=rng.uniform(size=t+1)
            target=r.copy()
            target[[1,3]]+=jump@x
            before=target-alpha*(w@h)
            after=before-alpha*(w@d)
            diff=np.sum(after**2-before**2,axis=1)/(alpha*np.sum(r*r,axis=1))
            np.testing.assert_allclose(diff,(l+e@x)@w+alpha*((q@w)@w),atol=1.e-11)
            self.assertGreaterEqual(weights@diff+1.e-10,min(lower_bound))

    def test_all_vertices_without_archives(self):
        rng=np.random.default_rng(102)
        n,t=4,5
        x=rng.normal(size=(n,t,3))
        g,sq,primary,total,steel,base,basis=rng.normal(size=(7,t))
        J=np.array([[1.,0.],[-1.,1.],[0.,-1.],[0.,0.],[0.,0.]])
        series=base+np.array(list(product((0.,1.),repeat=2)))@J.T
        a=(steel,series,sq,primary,total,basis,g)
        t=arrays(a,x.transpose(0,2,1))
        r=np.stack([steel,base,steel-sq+g,base-total+g,sq-g,primary-g,basis])
        d,h=m.arrays(["layer_6_3"]*n,x,"dynamic")
        l,q,e=m.forms(r,d,h,J)
        matrices=m.lower_coefficients(l,q,e,True)
        w=m.optimize(matrices[2],[1,6])
        expected=m.proof("pair",w,matrices)
        for ix,alpha in enumerate([0,1]):
            actual=lower(t,alpha,w,n)
            for u,v in zip(expected,actual[:3]):
                np.testing.assert_allclose(np.split(u,2)[ix],v,atol=1.e-10)
        w[2]=1.
        with self.assertRaises(ValueError):
            m.proof("pair",w,matrices)

    def test_public(self):
        c=m.validate(read(m.OUT))
        changed=deepcopy(c)
        changed["panels"]["all_fixed"]["pair"]["weights"]=[1.]
        with self.assertRaises(ValueError):
            m.validate(changed)
        changed["panels"]["all_fixed"]["pair"]=dict(status="excluded",margin=-1.)
        with self.assertRaises(ValueError):
            m.validate(changed)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--version",choices=("A","B"),required=True)
    p.add_argument("--dest",type=Path,required=True)
    args=p.parse_args()
    local(args.study,args.version,args.dest)
