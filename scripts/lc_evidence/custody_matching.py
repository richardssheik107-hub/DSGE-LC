"""Necessary inventory conditions for two production vintages, with all calendar links enforced."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import batch_custody as model, reserved_matching as rm, plant_coverage as pc
from .record import (VERIFY,check_hashes,read,rows,require,close,finish,write_json,
                     private_directory,fingerprints)

FILES = list(dict.fromkeys([*model.FILES,model.OUT,*rm.FILES,rm.OUT,*pc.FILES,pc.OUT,
                            Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_custody_matching_20261220.json'
PLAN = dict(survival=.99,urgency=.25,scales=['all','seller'],tolerance=1.e-7,
            methods=['bounded','uncapped','free'],calendars=['weekly_last','weekly_nearest',
            'monthly','renamed'],note='Total physical Q even if S excludes client-owned. Fresh input '
            'and flexible output must both be nonnegative. Allow unknown initial states. No orders '
            'forced after the last date. Solve peak share of reported stock outside the candidate. '
            'Free method forces exact containment and minimizes peak free stock per upper production.')


def panels(base,records):
    keys,_,q,*_ = rm.sp.mix.public_inputs(base)
    months = rm.months(*rm.PLAN['panel'])
    require(keys[-27:]==months,'Panel')
    for label in PLAN['calendars'][:2]:
        s,_ = rm.sp.stock(base,months,label=='weekly_nearest',PLAN['survival'])
        yield label,months,np.array(q[-27:]),np.zeros(27),np.array(s)
    x = rows(records/'monthly.csv',read(pc.OUT)['local_sha256']['monthly.csv'])
    require(len(x)==17 and all(float(t['text'])>0 for t in x),'Monthly source')
    for name,view in zip(PLAN['calendars'][2:],[x,x[-8:]],strict=True):
        yield name,[t['month'] for t in view],*[np.array([float(t[k]) for t in view])
                                                for k in ('volume','half','text')]


def limits(sol):
    bounds = sol['support']
    floor = bounds['lower']['q']
    require(floor>0,'Output')
    return (max(0.,bounds['upper']['free']/floor) if sol['interior'] else 0.,
            bounds['upper']['order']/floor)


def program(case,n,ratio):
    """Coordinates are orders C[-2:n], I[-1:n], Q[0:n], d >= 0."""
    M = np.eye(3*n+4)
    c = M[:n+2]
    i = M[n+2:2*n+3]
    q = M[2*n+3:-1]
    d = M[-1]
    e,l,r = (case[k] for k in ['advance','second','early_second'])
    a,h,tau = PLAN['survival'],PLAN['urgency'],case['processing']
    w = l*r
    spot = (1-e)*((1-l)*c[1:-1]+(l-w)*c[:-2])
    one = e/a*((1-l)*c[2:]+(l-w)*c[1:-1])
    two = w/a**2*c[2:]
    old = w/a*c[1:-1]
    flex = q+a*i[:-1]-i[1:]-spot-one-two
    now = flex+spot
    storage = i[1:]+ratio*(one+two+old)
    toll = tau*(spot+one+two)
    half = (1-tau)*(one+two)
    positive = np.vstack((flex,h*now-a*i[:-1],(1-h)*now-tau*spot,q-toll-half))
    return dict(c=c[2:],free=i[1:],q=q,d=d,positive=positive,stock=storage,
                ordinary=spot,one=one,two=two,old=old,flex=flex)


def match(sol,q,rounding,s,title,method):
    case = sol['case']
    scale = np.mean(q)
    q,s,r = (x/scale for x in (q,s,rounding))
    n = len(s)
    cap,book = limits(sol)
    ratio = 1. if title=='all' else 1-case['processing']
    m = program(case,n,ratio)
    d,H = m['d'],m['stock']
    A = [-m['positive'],m['q'],-m['q'],H]
    b = [np.zeros(len(m['positive'])),q+r,-q+r,s]
    if method=='free':
        A.extend([-H,m['free']-np.outer(q+r,d)])
    else:
        A.extend([-H-np.outer(s,d),m['free']-cap*m['q']])
    b.extend([-s,np.zeros(n)])
    if method=='bounded':
        A.append(m['c']-book*m['q'])
        b.append(np.zeros(n))
    A,b = np.vstack(A),np.concatenate(b)
    opt = linprog(d,A_ub=A,b_ub=b,bounds=(0,None),method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    if not opt.success:
        # A degenerate exact containment program can leave the simplex status undetermined.
        # Certify infeasibility separately: y>=0, A.T@y>=0, b@y<0 for Ax<=b, x>=0.
        cert = linprog(b,A_ub=-A.T,b_ub=np.zeros(A.shape[1]),A_eq=np.ones((1,len(b))),
                       b_eq=[1.],bounds=(0,None),method='highs-ipm')
        if cert.success and cert.fun<-1.e-7:
            proof = float(max(-min(cert.x),max(-A.T@cert.x),abs(sum(cert.x)-1)))
            require(method=='free' and proof<1e-8,'Infeasible relaxed program')
            return dict(status='infeasible',value=None,certificate=float(cert.fun),gap=proof),None
        opt = linprog(d,A_ub=A,b_ub=b,bounds=(0,None),method='highs-ipm',options={'presolve':False})
    require(opt.success,str((case,title,method,opt.message)))
    y = opt.ineqlin.marginals
    dual = float(max(abs(opt.fun-b@y),max(A.T@y-d),max(y)))
    primal = float(max(max(A@opt.x-b),-min(opt.x)))
    require(max(primal,dual)<PLAN['tolerance'],'Primal or dual violation')
    v = {k:h@opt.x*scale for k,h in m.items() if k not in ('d','positive')}
    missing = (s*scale-v['stock'])/(s*scale)
    quantity = float(opt.fun)
    if method=='free':
        close(max(v['free']/((q+r)*scale)),quantity,PLAN['tolerance'])
    else:
        close(max(missing),quantity,PLAN['tolerance'])
    return dict(status='optimal',value=quantity,primal=primal,dual=dual),v


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN,'Design')
    cases = model.validate(read(model.OUT))['cases']
    require(len(v['cases'])==len(cases)==45,'Candidate count')
    for row,c in zip(v['cases'],cases,strict=True):
        require(c['id']==row['id'] and c['case']==row['case'] and
                row['supported']==(c['support']['minimum']>0),'Case identity')
        for k in PLAN['calendars']:
            for title in PLAN['scales']:
                items = row[k][title]
                a,b,_ = [items[name]['value'] for name in PLAN['methods']]
                require(0<=b<=a+1e-7<=1+1e-6,'Nested bound')
                for name,item in items.items():
                    if item['status']=='infeasible':
                        require(name=='free' and item['value'] is None and item['certificate']<-1.e-7
                                and item['gap']<1.e-8,'Infeasibility')
                    else:
                        require(item['status']=='optimal' and item['value']>=0 and
                                max(item['primal'],item['dual'])<PLAN['tolerance'],'LP gap')
    return v


def run(base,records,out):
    private_directory(out)
    data = list(panels(base,records))
    sig = fingerprints(FILES)
    results,witness = [],[]
    for r in model.validate(read(model.OUT))['cases']:
        require('error' not in r,'Missing solution')
        z = dict(id=r['id'],case=r['case'],supported=r['support']['minimum']>0)
        for label,dates,q,rnd,s in data:
            z[label] = {}
            for title in PLAN['scales']:
                cell = {}
                for method in PLAN['methods']:
                    result,w = match(r,q,rnd,s,title,method)
                    cell[method] = result
                    if w is not None:
                        for i,month in enumerate(dates):
                            witness.append(dict(id=z['id'],panel=label,title=title,method=method,
                                month=month,reported=float(s[i]),**{k:float(a[i]) for k,a in w.items()}))
                z[label][title] = cell
        results.append(z)
    require(sig==fingerprints(FILES),'Input change')
    v = validate(dict(sha256_lf=sig,plan=PLAN,cases=results))
    return finish(out,v,{'witness.csv':witness})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','records','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.records,a.out)
    if a.publish:
        write_json(OUT,v)
