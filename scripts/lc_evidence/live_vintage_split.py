"""Test whether a calendar change by production lot can reconcile observed inventory levels."""
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import live_survey_comparator as paired
from scripts.lc_evidence.record import (ROOT, VERIFY, read, rows, mapped, months, require, fingerprints,
                                        check_hashes, finish, private_directory, write_json)

steel,full,prior,src = paired.steel,paired.full,paired.prior,paired.src
T,EPS = prior.T,prior.EPS
DOC = ROOT/'references/lc_evidence_live_vintage_split_20261225.json'
OUT = VERIFY/DOC.name
FILES = [*paired.FILES,paired.OUT,DOC,Path(__file__).resolve()]
POS = 15
STEPS = ('all','early','late','joint')
SOURCES = ('steel','direct')
H = (1,2,3,6)


def sample(data,step):
    require(step in STEPS,'Window')
    lo,hi,q,a,b,idx = data
    mask = {'early':idx<POS,'late':idx>=POS}.get(step,np.ones(len(idx),dtype=bool))
    return lo[mask],hi[mask],q[mask],a,b,idx[mask]


def strata(flow,mode,step):
    q = flow if mode=='routes' else flow.sum(1,keepdims=True)
    if step!='joint':
        return q
    early = (np.arange(len(q))<POS)[:,None]
    return np.column_stack([q*early,q*(~early)])


def design(data,cap,h,mode,step):
    lo,hi,q,a,b,idx = data
    n = len(idx)
    # Label each lot before applying the lag operator. Both sets of columns
    # coexist in inventory during the transition. No new initial stock.
    lower,upper = [strata(x,mode,step) for x in (a,b)]
    count = int(sum(idx<h-1))
    old = np.eye(n)[:,:count]
    r = lower.shape[1]
    la,lb = [full.lagged(x,idx,h,'routes') for x in (lower,upper)]
    A = [np.column_stack([old,la,np.zeros(n)]),np.column_stack([-old,-lb,-q])]
    rhs = [hi,cap*q-lo]
    if count>1:
        A.append(np.column_stack([np.diff(np.eye(count),axis=0),np.zeros((count-1,h*r+1))]))
        rhs.append(np.zeros(count-1))
    A.append(np.column_stack([np.zeros((h*r,count)),np.kron(np.eye(r),np.eye(h)-np.eye(h,k=-1)),
                              np.zeros(r*h)]))
    rhs.append(np.tile(np.eye(h)[0],r))
    bound = np.r_[hi[:count],np.ones(h*r),max(0.,max(lo/q-cap))]
    return np.vstack(A),np.concatenate(rhs),bound,count


def solve(data,cap,h,mode,step,extra=None):
    data = sample(data,step)
    A,rhs,bound,count = design(data,cap,h,mode,step)
    if extra is not None:
        require(step=='joint' and count==0 and h==2 and mode=='routes','Observed age-0 and age-1 production')
        A = np.vstack([A,extra])
        rhs = np.r_[rhs,np.zeros(len(extra))]
    low,high,volume,lower,upper,positions = data
    n = len(low)
    size = np.ones(len(bound))
    size[:count] = max(high)
    norm = np.maximum(1.,np.max(abs(A*size),axis=1))
    cost = np.zeros(len(bound))
    cost[-1] = 1.
    res = linprog(cost,A_ub=A*size/norm[:,None],b_ub=rhs/norm,bounds=(0,None),
                  method='highs-ds',options=dict(dual_feasibility_tolerance=1.e-9,
                                                 primal_feasibility_tolerance=1.e-9))
    require(res.success,'Feasible bound')
    v = np.maximum(res.x*size,0.)
    old = np.zeros(n)
    old[:count] = v[:count]
    rates = v[count:-1].reshape(-1,h)
    require(np.max(np.diff(old))<=T and np.max(np.diff(rates,axis=1),initial=0.)<=1.e-8
            and np.max(rates)<=1.+1.e-8,'Retention conditions')
    def replay(x):
        stocks = old.copy()
        series = x if mode=='routes' else x.sum(1,keepdims=True)
        r = series.shape[1]
        for i,date in enumerate(positions):
            for birth in range(max(0,date-h+1),date+1):
                start = r if step=='joint' and birth>=POS else 0
                stocks[i] += series[birth]@rates[start:start+r,date-birth]
        return stocks
    lo,hi = replay(lower),replay(upper)
    delta = max(0.,float(max((low-hi)/volume)-cap))
    v[-1] = delta
    require(np.max(lo-high)<T and max(A@v-rhs)<T and np.max(abs(lo-A[:n]@v))<T and
            np.max(abs(hi+delta*volume+A[n:2*n]@v))<T,'Check every production lot')
    dual = np.minimum(res.ineqlin.marginals/norm,0.)
    charge = np.maximum(A.T@dual-cost,0.)@bound
    floor = max(0.,float(dual@rhs-charge)-1.e-10)
    require(-1.e-9<=delta-floor<1.e-7,'Primal versus corrected dual')
    status = 'excluded' if floor>EPS else ('possible' if max(low-hi-cap*volume)<=T else 'open')
    return dict(status=status,upper=delta,lower=floor,primal=json.dumps(v.tolist()),
                dual=json.dumps(dual.tolist()))


def scenarios(study,v):
    directory = study/'实据校核_20261225'
    paired.validate(read(paired.OUT))
    pins = read(src.OUT)['local_sha256']
    levels = rows(directory/('库存月数'+v)/'levels.csv',pins['levels.csv'])
    support = rows(directory/('库存月数'+v)/'support.csv',pins['support.csv'])
    routes = mapped(rows(study/'真实校准_20261225'/('工艺'+v)/'routes.csv',
                         read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    actual = mapped(rows(directory/('排产'+v)/'issues.csv',
                         read(src.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    items = [a for a in levels if a['survey']=='steel']
    dates = months('2024-07','2026-06')
    require(dates[POS]=='2025-10' and [a['month'] for a in items]==src.DATES,'Fixed timing')
    for origin,module,folder in zip(SOURCES,[steel,paired],['同源周转','同窗周转'],strict=True):
        inputs = rows(directory/(folder+v)/'bounds.csv',read(module.OUT)['local_sha256']['bounds.csv'])
        base = {(a['group'],a['scope'],a['mode'],int(a['h'])):a for a in inputs if not a['dropped']}
        for group,scope,mode in full.grid():
            cap = max(float(z['upper']) for z in support if group=='all' or int(z['dynamic']))
            data = steel.inputs(items,routes,actual,scope,mode)
            if origin=='direct':
                x = np.array([[float(routes[t][k+'_t']) for k in prior.previous.ROUTES] for t in dates])
                radius = .5 if scope=='band' else 0.
                data = (*data[:3],x-radius,x+radius,data[-1])
            require(sum(data[-1]<POS)==13 and sum(data[-1]>=POS)==9,'13 and 9')
            yield origin,group,scope,mode,data,cap,base


def compute(study,v):
    ledger,cases = [],[]
    for origin,group,scope,mode,data,cap,base in scenarios(study,v):
        for h in H:
            tag = dict(source=origin,group=group,scope=scope,mode=mode,h=h)
            answers = []
            for step in STEPS:
                ans = solve(data,cap,h,mode,step)
                ledger.append(dict(**tag,step=step,**ans))
                answers.append(ans)
            fixed,early,late,joint = answers
            ref = base[group,scope,mode,h]
            require(ref['status']==fixed['status'] and abs(float(ref['upper'])-fixed['upper'])<EPS,
                    'Reference scenario')
            require(max(a['lower'] for a in answers)<=fixed['upper']+EPS and
                    early['lower']<=joint['upper']+EPS,'Calendar subsets')
            cases.append(dict(**tag,status=[a['status'] for a in answers],
                              floor_days30=[int(np.floor(300.*a['lower']))/10. for a in answers]))
    require(len(ledger)==256,'Full design')
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=cases),{'bounds.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    paired.validate(read(paired.OUT))
    for r,(origin,(g,s,m),h) in zip(report['cases'],product(SOURCES,full.grid(),H),strict=True):
        require((r['source'],r['group'],r['scope'],r['mode'],r['h'])==(origin,g,s,m,h),'Design order')
        st,d = r['status'],r['floor_days30']
        require(len(st)==len(d)==4 and all(z in prior.STATES and np.isfinite(x) and x>=0 and
                (z=='excluded' or x==0) for z,x in zip(st,d,strict=True)),'All four screens')
        require(max(d)==d[0] and d[1]<=d[3] and (st[0]!='possible' or 'excluded' not in st)
                and (st[3]!='possible' or st[1]!='excluded'),'Feasible subsets')
    require(report['checks']==4*len(report['cases'])==256,'All scenarios')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Detailed dated certificates')
    result,tables = compute(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
