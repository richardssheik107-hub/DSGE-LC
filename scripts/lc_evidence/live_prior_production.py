"""#474. Reconstruct possible carry-in from 19 additional months of production."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_cohort_turnover as prior
from .record import (ROOT, VERIFY, read, rows, mapped, months, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_prior_production_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*prior.FILES,prior.OUT,DOC,Path(__file__).resolve()]
T,EPS,src = prior.T,prior.EPS,prior.src


def extend(data,routes,scope):
    low,high,volume,lower,upper,positions = data
    dates = months('2023-01','2024-07')
    prefix = np.array([[float(routes[d][k+'_t']) for k in prior.previous.ROUTES] for d in dates])
    require(len(dates)==19 and len(lower)==23 and (prefix>.5).all() and
            positions[0]==0 and positions[-1]==22,'All 42 months of output')
    half = .5 if scope=='band' else 0.
    return (low,high,volume,np.vstack([prefix-half,lower]),np.vstack([prefix+half,upper]),
            positions+len(prefix))


def lagged(flow,positions,h,mode):
    require(1<=h<=len(flow) and min(positions)>=0 and max(positions)<len(flow) and
            mode in prior.MODES,'Observed cohorts')
    x = flow if mode=='routes' else flow.sum(1,keepdims=True)
    ts = positions[:,None]-np.arange(h)
    return np.where(ts[:,:,None]>=0,x[np.maximum(ts,0)],0.).transpose(0,2,1).reshape(len(ts),-1)


def design(data,cap,h,mode,unknown):
    low,high,volume,lower,upper,positions = data
    n = len(low)
    require(n==len(positions) and (np.diff(positions)>0).all() and min(volume)>0,
            'Inventory dates and contemporaneous denominator')
    a,b = [lagged(x,positions,h,mode) for x in [lower,upper]]
    require((a<=b).all() and (low<=high).all(),'Intervals')
    groups = 4 if mode=='routes' else 1
    # The youngest possible unobserved vintage is Dec 2022. At month t its
    # age is t+1, so an H-month retention schedule cannot keep it at t>=H-1.
    count = int(np.sum(positions<h-1)) if unknown else 0
    old = np.eye(n)[:,:count]
    A = [np.column_stack([old,a,np.zeros(n)]),np.column_stack([-old,-b,-volume])]
    rhs = [high,cap*volume-low]
    if count>1:
        A.append(np.column_stack([np.diff(np.eye(count),axis=0),np.zeros((count-1,h*groups+1))]))
        rhs.append(np.zeros(count-1))
    # In each block, the first row bounds retention at age 0 by 1.
    # The other rows enforce survival at age j <= survival at age j-1.
    diff = np.eye(h)-np.eye(h,k=-1)
    A.append(np.column_stack([np.zeros((groups*h,count)),np.kron(np.eye(groups),diff),np.zeros(groups*h)]))
    rhs.append(np.tile(np.eye(h)[0],groups))
    bound = np.r_[high[:count],np.ones(h*groups),max(0.,max(low/volume-cap))]
    return np.vstack(A),np.concatenate(rhs),bound,count


def solve(data,cap,h,mode,unknown):
    A,rhs,bound,count = design(data,cap,h,mode,unknown)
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
    require(res.success,'Feasible upper bound required')
    v = np.maximum(res.x*size,0.)
    old = np.zeros(n)
    old[:count] = v[:count]
    rates = v[count:-1].reshape(-1,h)
    drops = -np.diff(rates,axis=1,append=0.)
    require(np.max(np.diff(old))<=T and drops.min()>=-1.e-8 and np.max(rates)<=1.+1.e-8,
            'Decreasing old stock and bounded survival')
    lo,hi = [old+prior.lots(x,positions,h,mode)@drops.ravel() for x in (lower,upper)]
    delta = max(0.,float(max((low-hi)/volume)-cap))
    v[-1] = delta
    require(np.max(lo-high)<T and max(A@v-rhs)<T and np.max(abs(lo-A[:n]@v))<T and
            np.max(abs(hi+delta*volume+A[n:2*n]@v))<T,'Lifetime replay and original units')
    dual = np.minimum(res.ineqlin.marginals/norm,0.)
    charge = np.maximum(A.T@dual-cost,0.)@bound
    floor = max(0.,float(dual@rhs-charge)-1.e-10)
    require(-1.e-9<=delta-floor<1.e-7,'Primal versus corrected dual')
    status = 'excluded' if floor>EPS else ('possible' if max(low-hi-cap*volume)<=T else 'open')
    return dict(status=status,upper=delta,lower=floor,primal=json.dumps(v.tolist()),
                dual=json.dumps(dual.tolist()))


def grid():
    return product(src.GROUPS,prior.SCOPES,prior.MODES)


def dimensions():
    return [(h,False) for h in P['horizons']]+[(h,True) for h in P['unknown']]


def calculate(study,v):
    prior.validate(read(prior.OUT))
    ref = src.validate(read(src.OUT))
    directory = study/'实据校核_20261225'/('库存月数'+v)
    levels = rows(directory/'levels.csv',ref['local_sha256']['levels.csv'])
    supports = rows(directory/'support.csv',ref['local_sha256']['support.csv'])
    path = study/'真实校准_20261225'/('工艺'+v)/'routes.csv'
    routes = mapped(rows(path,read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    items = [x for x in levels if x['survey']=='steel']
    require([x['month'] for x in items]==src.DATES,'Same long window')
    ledger,results = [],[]
    for group,scope,mode in grid():
        cap = max(float(x['upper']) for x in supports if group=='all' or int(x['dynamic']))
        data = extend(prior.inputs(items,routes,scope),routes,scope)
        tag = dict(group=group,scope=scope,mode=mode)
        direct,omissions = [],{}
        for h,unknown in dimensions():
            ans = solve(data,cap,h,mode,unknown)
            ledger.append(dict(**tag,h=h,unknown=unknown,dropped='',**ans))
            direct.append(ans)
            if not unknown and h in P['omit']:
                states = []
                for i,item in enumerate(items):
                    sub = solve(prior.omit(data,i),cap,h,mode,unknown)
                    require(sub['lower']<=ans['upper']+EPS,'Dropping a measurement')
                    ledger.append(dict(**tag,h=h,unknown=False,dropped=item['month'],**sub))
                    states.append(sub['status'])
                omissions[str(h)] = [states.count(z) for z in prior.STATES]
        results.append(dict(**tag,status=[a['status'] for a in direct],
                       floor_days30=[int(np.floor(300.*a['lower']))/10. for a in direct],
                       omissions=omissions))
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=results),{'bounds.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    prior.validate(read(prior.OUT))
    require(P['horizons']==[1,2,3,6,12,20,23,30,36,42] and P['unknown']==[23,30,36,42]
            and P['omit']==[20,42],'Calendar and sensitivity')
    size = 0
    runs = {}
    for row,key in zip(report['cases'],grid(),strict=True):
        require((row['group'],row['scope'],row['mode'])==key,'Full cross product')
        statuses,days,counts = row['status'],row['floor_days30'],row['omissions']
        require(len(statuses)==len(days)==14 and set(counts)=={'20','42'},'Complete design')
        require(all(z in prior.STATES and np.isfinite(d) and d>=0 and (z=='excluded' or d==0.)
                    for z,d in zip(statuses,days,strict=True)),'Status and certified floor')
        for i,(h,u) in enumerate(dimensions()):
            for j,(k,w) in enumerate(dimensions()):
                if h<=k and u<=w:
                    require(days[i]>=days[j] and (statuses[i]!='possible' or statuses[j]!='excluded'),
                            'Nested vintage bounds')
            if not u and h in P['omit']:
                c = counts[str(h)]
                require(len(c)==3 and sum(c)==22 and all(type(x) is int and x>=0 for x in c) and
                        (statuses[i]!='possible' or c[0]==0),'All level omissions')
                size += sum(c)
        require(counts['20'][1]+counts['42'][0]<=22,'Nested omissions')
        runs[key] = row
        size += len(days)
    for (g,s,m),row in runs.items():
        for relaxed in [runs['all',s,m],runs[g,'band',m],runs[g,s,'routes']]:
            for h in ['20','42']:
                prior.nested(dict(row,omissions=row['omissions'][h]),
                             dict(relaxed,omissions=relaxed['omissions'][h]))
    require(size==report['checks']==464 and len(runs)==8,'Full calendar accounting')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Detailed dated certificates')
    result,tables = calculate(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
