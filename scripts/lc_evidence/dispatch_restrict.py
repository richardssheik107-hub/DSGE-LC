"""#632. Shared observations, one contract per origin month and fresh-batch constraints."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import dispatch_cohort as study, dispatch_round_inputs as source
from .record import ROOT, read, require, write_json, digest, fingerprints

A,E,L,T,R=study.A,study.E,study.L,study.T,study.R
EPS=study.EPS
REG=ROOT/'references/lc_evidence_dispatch_restrict_20261228.json'
P=read(REG)
FILES=list(dict.fromkeys([*study.FILES,*source.FILES,REG,Path(__file__).resolve()]))


def lookup(dates,levels,raw):
    """Absolute monthly indices relative to the first target; -1 is the opening."""
    labels=[int(d[:4])*12+int(d[5:]) for d in dates]
    indices=[j-labels[0] for j in labels]
    require(indices==sorted(set(indices)) and max(np.diff(indices))<=2,'No unseen stock endpoint')
    unit=levels[dates[0]][0]
    q,i,estimates,flex={},{},{},[]
    for j,d in zip(indices,dates,strict=True):
        row=levels[d]
        for dest,when,k in [(q,j-1,0),(q,j,2),(i,j-1,4),(i,j,6)]:
            item=(row[k]/unit,row[k+1]/unit)
            require(dest.setdefault(when,item)==item,'One estimate of each physical endpoint')
        s=raw['survey'][d]
        np.testing.assert_allclose([q[j][0]/q[j-1][0],(i[j][0]-i[j-1][0])/q[j-1][0]],
                                   s[:2],atol=1.e-10,rtol=0.)
        # Recover orders without using the inversion for paid lots in #631.
        v=raw['fields'][d]
        old=(v['due']-v['picked']-v['held'])/(1.-A)
        near=(old+v['held'])/R
        recent=(A*v['replenished']/E-L*near)/(1.-L)
        np.testing.assert_allclose(L*old/R+(1.-L)*near,v['due'],atol=1.e-10,rtol=0.)
        for when,coef in [(j-2,old/R),(j-1,near),(j,recent)]:
            require(coef>0.,'Positive contracted amount')
            estimates.setdefault(when,[]).append((coef,*q[j-1]))
        flex.append(v['flexible'])
    count=indices[-1]+1
    require(set(estimates)==set(range(-2,count)) and set(q)==set(i)==set(range(-1,count)),
            'No omitted contract origin or opening')
    levels=lambda m:np.array([m[j] for j in range(-1,count)])
    return np.array(indices),levels(q),levels(i),estimates,np.array(flex)


def lp(M,b,elastic):
    n=M.shape[1]
    B=np.column_stack((M,-elastic))
    target=np.eye(n+1)[-1]
    z=linprog(target,A_ub=B,b_ub=b,bounds=(0.,None),method='highs',
              options=dict(primal_feasibility_tolerance=1.e-10,dual_feasibility_tolerance=1.e-10))
    require(z.success,'Bounded auxiliary LP: '+z.message)
    x,y=z.x,z.ineqlin.marginals
    primal,dual=float(x[-1]),float(y@b)
    error=max(max(B@x-b),max(-x),max(y),max(B.T@y-target),abs(primal-dual))
    require(np.isfinite(x).all() and np.isfinite(y).all() and error<=EPS,'LP verification')
    status=('positive' if min(primal,dual)>EPS else
            'zero' if primal<=1.e-10 and max(M@x[:-1]-b)<=1.e-10 else 'uncertain')
    return dict(opt=primal,dual=dual,check=float(error),status=status),x[:-1]


def solve(inputs,omit,span,strict,wide):
    idx,q0,i0,est,ratio=inputs
    require(span in (0,1,4) and min(ratio)>0.,'Declared scale')
    n=len(q0)-1
    eye=np.eye(4*n+5)
    c,h,q,i=np.split(eye,[n+2,2*n+3,3*n+4])
    due=L*c[:-1]+(1.-L)*c[1:]
    reserve=E/A*due
    plant=i+int(omit)*(h+T*reserve)
    free=plant-reserve-h
    picked=due[idx]-h[idx+1]+A*h[idx]
    sales=A*plant[idx]+q[idx+1]-plant[idx+1]-picked
    ref=ratio[:,None]*q[idx]
    left=[h-2.*R*c[:-1]]
    right=[np.zeros(n+1)]
    def interval(v,lo,hi):
        require(np.min(lo)>0 and np.all(lo<=hi),'Positive upper and lower endpoints')
        left.extend([v,-v])
        right.extend([hi,-lo])
    for v,p in [(q,q0),(i,i0)]:
        interval(v,p[:,0]-span*p[:,1],p[:,0]+span*p[:,1])
    if not wide:
        limits=[]
        for j in range(-2,n):
            options=est[j]
            limits.append((min(w*(u-span*s) for w,u,s in options),max(w*(u+span*s) for w,u,s in options)))
        interval(c,*np.array(limits).T)
    require(np.all(q0[:,0]>span*q0[:,1]),'Positive output box')
    # There is one obligation for each endpoint. We never impose a flow for
    # the unscored month. Its preceding cohort still links the two segments.
    tests=[-free,-sales]
    if strict:
        tests.append((1.-E)*due[idx]+reserve[idx+1]-q[idx+1])
    physical=np.vstack(tests)
    M=np.vstack([*left,physical])
    b=np.r_[np.concatenate(right),np.zeros(len(physical))]
    extra=np.r_[np.zeros(len(b)-len(physical)),np.ones(len(physical))]
    feasible,_=lp(M,b,extra)
    result={'plant':feasible}
    if feasible['status']!='zero':
        return result
    cap=ratio*(q0[idx,0]+span*q0[idx,1])
    for name,signs in [('up',(1,)),('down',(-1,)),('both',(1,-1))]:
        delta=np.vstack([s*(sales-ref) for s in signs])
        claim,x=lp(np.vstack([M,delta]),np.r_[b,np.zeros(len(delta))],
                   np.r_[np.zeros(len(b)),np.tile(cap,len(signs))])
        # Independent cancellation using total reported stock, without h when omitted.
        total,orders,paid=i@x,c@x,h@x
        bills=L*orders[:-1]+(1.-L)*orders[1:]
        ledger=A*total[idx]+(q@x)[idx+1]-total[idx+1]-bills[idx]
        if omit:
            ledger+=T*E*(bills[idx]-bills[idx+1]/A)
        else:
            ledger+=paid[idx+1]-A*paid[idx]
        np.testing.assert_allclose(ledger,sales@x,atol=EPS,rtol=0.)
        deviation=(ledger-ratio*(q@x)[idx])/cap
        require(abs(claim['opt']-max([0.]+[max(s*deviation) for s in signs]))<=EPS,'Verified receipt gap')
        result[name]=claim
    require(max(result[k]['opt'] for k in ('up','down'))<=result['both']['opt']+EPS,
            'Joint bound is at least as large as either one-sided bound')
    return result


def nested(hard,easy):
    require(easy['plant']['opt']<=hard['plant']['opt']+EPS,'Physical nesting')
    if 'both' in hard:
        require('both' in easy and all(easy[s]['opt']<=hard[s]['opt']+EPS for s in ('up','down','both')),
                'Nested adjustments')


def evaluate(inputs,omit):
    result={}
    for spec,strict,wide in [('broad',False,False),('batch',True,False),('free',True,True)]:
        row={}
        for span in (0,1,4):
            row[str(span)]=solve(inputs,omit,span,strict,wide)
            if span:
                nested(row['1' if span==4 else '0'],row[str(span)])
        result[spec]=row
    for k in row:
        for name in ('broad','free'):
            nested(result['batch'][k],result[name][k])
    return result


def project(base,root):
    dates=study.src.DATES
    group=study.prev.calendar(dates)
    require(list(map(len,group))==[8,14],'Calendar split')
    a,b=[source.levels(base.parent,v,dates) for v in ('A','B')]
    require(a==b,'Independent archive endpoints')
    parent=read(root/'cohort631.json')
    require(parent['sha256_lf']==fingerprints(study.FILES) and
            parent['source']==digest(root/'transfer630.json'),'Same bounds and sources')
    data={}
    for rule in study.prev.prior.pool.RULES:
        path=root/'hull617'/(rule+'.json')
        require(digest(path)==read(root/'pool625.json')['sources'][rule],'Signed input')
        for arm in P['arms']:
            score=root/'score608'/arm/(rule+'.json')
            require(digest(score)==read(path)['seals'][arm],'Intact ratios')
            inputs=lookup(dates,a,read(score))
            require(inputs[0].tolist()==list(range(8))+list(range(9,23)) and len(inputs[3][7])==2,
                    'One shared March cohort without an April flow')
            data[arm+'_'+rule]=evaluate(inputs,arm=='joint_title')
    return data


def run(base,root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private checks')
    stamp=fingerprints(FILES)
    data=project(base,root)
    require(stamp==fingerprints(FILES),'Same scripts and sources')
    report=dict(id=632,source=digest(root/'cohort631.json'),sha256_lf=stamp,results=data)
    if not out.exists():
        write_json(out,report)
    require(read(out)==report,'Repeated stock accounting')
    print('Signed rounding groups',len(data))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('base','root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    run(**vars(cli.parse_args()))
