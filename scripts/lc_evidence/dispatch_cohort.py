"""#631. One quantity per contract cohort with observed production and both stock endpoints."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import dispatch_transfer as prev, dispatch_market605 as src
from .record import ROOT, read, write_json, digest, fingerprints, require

REG=ROOT/'references/lc_evidence_dispatch_cohort_20261228.json'
P=read(REG)
FILES=list(dict.fromkeys([*prev.FILES,*src.FILES,REG,Path(__file__).resolve()]))
A,E,L,T,R=.99,.25,.25,.5,.09375
EPS=1.e-8


def segment(days,panel,raw):
    """Restore observed levels and three overlapping estimates of normalized commitments."""
    n=len(days)
    snapshots=[[] for _ in range(n+2)]
    scale=1.
    stocks,output,flex=[],[],[]
    for j,day in enumerate(days):
        item=panel[day]
        actual=src.old.physical.survey(item,0.)
        np.testing.assert_array_equal(actual,raw['survey'][day])
        q,h=actual[:2]
        end=scale*q*item['cover']
        start=end-scale*h
        if j==0:
            stocks.append(start)
        np.testing.assert_allclose(start,stocks[-1],atol=1.e-10,rtol=0.)
        stocks.append(end)
        v=raw['fields'][day]
        paid=prev.prior.postpone(v['due'],v['held'],v['picked'])
        near=paid/R
        prior=(paid-v['held'])/R
        recent=(v['replenished']*A/E-L*near)/(1.-L)
        require(min(near,prior,recent)>0.,'Three positive commitments')
        np.testing.assert_allclose([v['old_reserved'],v['due'],v['gate']],
            [E*v['due']/A,(1.-L)*near+L*prior,v['picked']+v['flexible']],atol=1.e-10,rtol=0.)
        for k,c in enumerate((prior,near,recent)):
            snapshots[j+k].append(scale*c)
        flex.append(scale*v['flexible'])
        scale*=q
        output.append(scale)
    require(list(map(len,snapshots))==[1,2]+[3]*(n-2)+[2,1],'Complete overlapping contract set')
    return tuple(map(np.asarray,(output,stocks,flex))),snapshots


def ledger(q,stock,orders,held,excluded):
    """Independent forward evaluation in physical units."""
    due=(1.-L)*orders[1:]+L*orders[:-1]
    reserved=E*due/A
    plant=stock+int(excluded)*(held+T*reserved)
    pickups=due[:-1]-held[1:]+A*held[:-1]
    return plant-held-reserved,A*plant[:-1]+q-plant[1:]-pickups


def columns(data,excluded):
    q,stock,flex=data
    n=len(q)
    require(n>=2 and len(stock)==n+1 and len(flex)==n and
            all(np.isfinite(v).all() and min(v)>0 for v in data),'Positive measured levels')
    eye=np.eye(2*n+3)
    c,h=eye[:n+2],eye[n+2:]
    due=L*c[:-1]+(1.-L)*c[1:]
    # Eliminate physical inventories. Excluding paid lots cancels their direct
    # timing effect on inferred flexible receipts, including opening losses.
    share=T if excluded else 0.
    missing=0. if excluded else 1.
    floor=(1.-share)*E/A*due+missing*h
    bills=(1.-share*E)*due[:-1]+share*E/A*due[1:]+missing*(A*h[:-1]-h[1:])
    supply=A*stock[:-1]+q-stock[1:]
    return c,h,floor,bills,supply


def optimize(M,b,c):
    """Check primal feasibility and the LP dual in the submitted scaling."""
    m=np.asarray(M,dtype=float)
    v=np.asarray(b,dtype=float)
    res=linprog(c,A_ub=m,b_ub=v,bounds=(0.,None),method='highs',
                options=dict(primal_feasibility_tolerance=1.e-10,dual_feasibility_tolerance=1.e-10))
    require(res.success,'Bounded diagnostic LP: '+res.message)
    x,y=res.x,res.ineqlin.marginals
    error=max(0.,max(-x),max(m@x-v),max(y),max(m.T@y-c),abs(v@y-c@x))
    require(np.isfinite(x).all() and np.isfinite(y).all() and error<=EPS,'Primal, dual and gap')
    return x,float(error)


def bounds(snapshots,mode):
    require(mode in P['vintages'],'Registered order rule')
    if mode=='unrestricted':
        return None
    if mode=='envelope':
        return np.array([(min(s),max(s)) for s in snapshots]).T
    k=0 if mode=='earliest' else -1
    seq=np.asarray([s[k] for s in snapshots])
    return seq,seq


def classify(value):
    if value>EPS:
        return 'positive'
    return 'zero' if value<=1.e-10 else 'uncertain'


def evaluate(data,snapshots,mode,excluded,fixed):
    q,stock,flex=data
    n=len(q)
    require(len(snapshots)==n+2 and all(min(u)>0 for u in snapshots),'Order snapshots')
    c,h,floor,bills,supply=columns(data,excluded)
    rows=[h-(R if fixed else 2.*R)*c[:-1]]
    rhs=[np.zeros(n+1)]
    if fixed:
        rows.append(-rows[0])
        rhs.append(rhs[0])
    limits=bounds(snapshots,mode)
    if limits is not None:
        lo,hi=limits
        rows.extend([c,-c])
        rhs.extend([hi,-lo])
    M=np.vstack([*rows,floor,bills])
    b=np.concatenate([*rhs,stock,supply])
    count=len(b)
    objective=np.r_[np.zeros(2*n+3),1.]
    # Relax only stock coverage and receipt positivity in the feasibility phase.
    soft=np.r_[np.zeros(count-2*n-1),np.ones(2*n+1)]
    x,error=optimize(np.column_stack([M,-soft]),b,objective)
    feasible=classify(x[-1])
    report=dict(physical_slack_status=feasible,peak_check=error)
    if feasible!='zero':
        return report
    matrix=np.column_stack([M,np.zeros(count)])
    def replay(v):
        free,actual=ledger(q,stock,c@v,h@v,excluded)
        np.testing.assert_allclose(actual,supply-bills@v,atol=EPS,rtol=0.)
        np.testing.assert_allclose(free,stock-floor@v,atol=EPS,rtol=0.)
        require(min(min(free),min(actual))>=-EPS,'Plant balance in original units')
        return actual

    fits={}
    for name,signs in [('up',(1,)),('down',(-1,)),('both',(1,-1))]:
        D=np.vstack([matrix,*[np.column_stack([-s*bills,-flex]) for s in signs]])
        g=np.concatenate([b,*[s*(flex-supply) for s in signs]])
        sol,err=optimize(D,g,objective)
        actual=replay(sol[:-1])
        distance=max([0.]+[float(np.max(s*(actual-flex)/flex)) for s in signs])
        require(abs(distance-sol[-1])<EPS,'Same maximum adjustment in direct balance')
        fits[name]=float(sol[-1])
        error=max(error,err)
    require(max(fits['up'],fits['down'])<=fits['both']+EPS,'Common path weakly more restrictive')
    report['fits']=fits
    if mode=='envelope' and not fixed:
        totals=dict(above=0,below=0,overlap=0,uncertain=0)
        for j in range(n):
            values=[]
            for s in (-1,1):
                x,err=optimize(M,b,s*bills[j])
                error=max(error,err)
                values.append((replay(x)[j]-flex[j])/flex[j])
            low,high=values
            require(low<=high+EPS,'Ordered monthly interval')
            key=('above' if low>EPS else 'below' if high < -EPS else
                 'overlap' if low<=1.e-10 and high>=-1.e-10 else 'uncertain')
            totals[key]+=1
        report['intervals']=totals
    report['peak_check']=error
    return report


def analyze(data,series,excluded):
    out={}
    for mode in P['vintages']:
        cases={}
        for fixed in (True,False):
            cases['half' if fixed else 'adjustable']=evaluate(data,series,mode,excluded,fixed)
        for name in ('up','down','both'):
            v,w=cases['half'],cases['adjustable']
            if 'fits' in v:
                require('fits' in w and w['fits'][name]<=v['fits'][name]+EPS,'Can keep postponement at half')
                if excluded:
                    require(abs(v['fits'][name]-w['fits'][name])<=EPS,'Paid stock cancels from title data')
            for label in cases:
                for less in {'earliest':[],'latest':[],'envelope':['earliest','latest'],
                             'unrestricted':['envelope']}[mode]:
                    ref=out[less][label]
                    if 'fits' in ref:
                        require('fits' in cases[label] and cases[label]['fits'][name]<=ref['fits'][name]+EPS,
                                'Nested order relaxations')
        out[mode]=cases
    changes=[abs(u-v)>prev.prior.eps for g in series for u,v in zip(g,g[1:])]
    return dict(conflicts=sum(bool(j) for j in changes),pairs=len(changes),cases=out)


def project(base,root):
    earlier=read(root/'transfer630.json')
    ref=read(root/'delay629.json')
    require(earlier['source']==digest(root/'delay629.json') and earlier['sha256_lf']==fingerprints(prev.FILES)
            and ref['sha256_lf']==fingerprints(prev.prior.FILES),'Verified transfer sources')
    panels=[src.old.score.seq.market.panel(base.parent,e) for e in ('A','B')]
    days=src.DATES
    for d in days:
        require(all(panels[0][d][k]==panels[1][d][k] for k in ('cover','steel','stock')),
                'Same openings, closings and quantities in A/B')
    groups=[[days[i] for i in g] for g in prev.calendar(days)]
    require(list(map(len,groups))==[8,14],'Original contiguous windows')
    results={}
    for rule in prev.prior.pool.RULES:
        path=root/'hull617'/(rule+'.json')
        require(digest(path)==read(root/'pool625.json')['sources'][rule],'Signed monthly source')
        marks=read(path)['seals']
        for arm in P['arms']:
            p=root/'score608'/arm/(rule+'.json')
            record=read(p)
            require(digest(p)==marks[arm] and prev.prior.measure(arm,record)==ref['summary'][rule][arm],
                    'Same stock and delivery evidence')
            omit=src.solver.PLAN['arms'][arm][2]
            require(omit==int(arm=='joint_title'),'Unchanged survey treatment')
            results[arm+'_'+rule]=[analyze(*segment(g,panels[0],record),bool(omit)) for g in groups]
    return results


def run(base,root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Keep monthly inputs and scenario results private')
    pins=fingerprints(FILES)
    result=project(base,root)
    require(pins==fingerprints(FILES),'Unchanged sources')
    study=dict(id=631,source=digest(root/'transfer630.json'),sha256_lf=pins,results=result)
    if not out.exists():
        write_json(out,study)
    require(read(out)==study,'Same cohort diagnostics')
    print('Signed scenario groups',len(result))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('base','root','out'):
        cli.add_argument('--'+arg,type=Path,required=True)
    run(**vars(cli.parse_args()))
