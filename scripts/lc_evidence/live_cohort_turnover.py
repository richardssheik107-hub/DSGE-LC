"""#473. Necessary inventory bounds with inherited stock and completed production lots."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_route_turnover as previous
from .record import (ROOT, VERIFY, read, rows, mapped, months, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_cohort_turnover_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*previous.FILES,previous.OUT,DOC,Path(__file__).resolve()]
T = previous.T
EPS = previous.EPS
src = previous.src
SCOPES = ('matched','band')
MODES = ('common','routes')
STATES = ('excluded','possible','open')


def lots(monthly,positions,h,mode):
    """Column (route,age) retains up to age+1 successive production months."""
    require(len(positions)>0 and min(positions)>=0 and max(positions)<len(monthly) and
            min(monthly.ravel())>0 and h>=0 and mode in MODES,'Flow chronology')
    flow = monthly if mode=='routes' else monthly.sum(1,keepdims=True)
    if h==0:
        return np.empty((len(positions),0))
    prefix = np.vstack([np.zeros(flow.shape[1]),np.cumsum(flow,axis=0)])
    end = positions+1
    start = np.maximum(0,end[:,None]-np.arange(1,h+1))
    result = prefix[end,None,:]-prefix[start]
    return result.transpose(0,2,1).reshape(len(end),-1)


def design(data,cap,h,mode,opening):
    low,high,volume,lower,upper,positions = data
    n = len(low)
    require(n==len(positions) and np.min(np.diff(positions))>0 and np.min(volume)>0.,'Level dates')
    a,b = [lots(z,positions,h,mode) for z in (lower,upper)]
    require((a<=b+1.e-6).all() and (low<=high).all(),'Bounded amounts')
    groups = 1 if mode=='common' else 4
    require(a.shape==(n,h*groups),'All routes')
    # Units are tonnes, shares and extra coverage in months. Old inventory may
    # disappear at any rate, including during a gap in the measured levels.
    inherited = np.eye(n) if opening else np.empty((n,0))
    block = np.column_stack([inherited,a,np.zeros(n)])
    below = np.column_stack([-inherited,-b,-volume])
    conditions = [block,below]
    rhs = [high,cap*volume-low]
    if opening:
        conditions.append(np.column_stack([np.diff(inherited,axis=0),np.zeros((n-1,a.shape[1]+1))]))
        rhs.append(np.zeros(n-1))
    if h:
        simplex = np.kron(np.eye(groups),np.ones((1,h)))
        conditions.append(np.column_stack([np.zeros((groups,inherited.shape[1])),simplex,np.zeros(groups)]))
        rhs.append(np.ones(groups))
    # All variables have finite upper bounds at the optimum. A no-cohort,
    # no-opening solution yields an explicit upper bound on the objective.
    bound = np.r_[high if opening else [],np.ones(a.shape[1]),max(0.,max(low/volume-cap))]
    return np.vstack(conditions),np.concatenate(rhs),bound


def solve(data,cap,h,mode,opening):
    A,rhs,bound = design(data,cap,h,mode,opening)
    low,high,volume,lower,upper,positions = data
    n = len(low)
    const = np.max(high)
    size = np.ones(A.shape[1])
    if opening:
        size[:n] = const
    norm = np.maximum(1.,np.max(abs(A*size),axis=1))
    cost = np.eye(len(size))[-1]
    res = linprog(cost,A_ub=A*size/norm[:,None],b_ub=rhs/norm,bounds=(0,None),
                  method='highs-ds',options=dict(dual_feasibility_tolerance=1.e-9,
                                                 primal_feasibility_tolerance=1.e-9))
    require(res.success,'No upper bound solution returned')
    v = np.maximum(res.x*size,0.)
    old = v[:n] if opening else np.zeros(n)
    units = 1 if mode=='common' else 4
    cuts = v[(n if opening else 0):-1].reshape(units,h)
    require(np.diff(old).max(initial=0.)<=T and np.max(cuts.sum(1))<=1.+1.e-8,
            'Inherited depletion and nonnegative retention')
    # Reconstruct in original calendar time. A missing level does not remove its flow.
    survival = np.cumsum(cuts[:,::-1],axis=1)[:,::-1]
    def replay(flows):
        amount = np.zeros(len(flows))
        for age in range(min(len(flows),h)):
            amount[age:] += (flows[:len(flows)-age]*survival[:,age]).sum(1)
        return old+amount[positions]
    lo,hi = replay(lower),replay(upper)
    delta = max(0.,float(np.max((low-hi)/volume)-cap))
    v[-1] = delta
    require(np.max(lo-high)<T and max(A@v-rhs)<T and
            np.max(abs(lo-A[:n]@v))<T and
            np.max(abs(hi+delta*volume+A[n:2*n]@v))<T,'Direct cohort check')
    dual = np.minimum(res.ineqlin.marginals/norm,0.)
    charge = np.maximum(A.T@dual-cost,0.)@bound
    floor = max(0.,float(dual@rhs-charge)-1.e-10)
    require(-1.e-9<=delta-floor<1.e-7,'Certified feasibility bound')
    status = 'excluded' if floor>EPS else ('possible' if max(low-hi-cap*volume)<=T else 'open')
    return dict(status=status,upper=delta,lower=floor,primal=json.dumps(v.tolist()),
                dual=json.dumps(dual.tolist()))


def inputs(items,routes,scope):
    dates = months(src.PAIRED[0],items[-1]['month'])
    position = np.array([dates.index(t['month']) for t in items])
    x = np.array([[float(routes[d][k+'_t']) for k in previous.ROUTES] for d in dates])
    stock,other,q,h,primary = np.array([[float(t[k]) for k in ['inventory','other','output','half','original']]
                                       for t in items]).T
    src.equal(x[position,:3].sum(1),primary)
    require('2025-04' in dates and dates.index('2025-04') not in position,'Missing level, not missing flow')
    if scope=='matched':
        return stock,stock,q,x,x,position
    require(scope=='band','Known scope')
    return np.minimum(stock,other),np.maximum(stock,other),np.maximum(q+h,primary+1.5),x-.5,x+.5,position


def omit(data,i):
    return tuple(np.delete(x,i,axis=0) if k in (0,1,2,5) else x for k,x in enumerate(data))



def grid():
    return product(src.GROUPS,src.MATCH,SCOPES,[False,True],MODES)


def calculate(study,v):
    previous.validate(read(previous.OUT))
    ref = src.validate(read(src.OUT))
    directory = study/'实据校核_20261225'/('库存月数'+v)
    levels = rows(directory/'levels.csv',ref['local_sha256']['levels.csv'])
    supports = rows(directory/'support.csv',ref['local_sha256']['support.csv'])
    path = study/'真实校准_20261225'/('工艺'+v)/'routes.csv'
    routes = mapped(rows(path,read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    ledger,results = [],[]
    for group,(window,survey),scope,opening,mode in grid():
        subset = [x for x in levels if x['survey']==survey and
                  (window=='long' or x['month'] in src.PAIRED)]
        cap = max(float(x['upper']) for x in supports if group=='all' or int(x['dynamic']))
        data = inputs(subset,routes,scope)
        tag = dict(group=group,window=window,survey=survey,scope=scope,opening=opening,mode=mode)
        direct = []
        for h in P['horizons']:
            answer = solve(data,cap,h,mode,opening)
            require(not direct or answer['lower']<=direct[-1]['upper']+EPS,'Nested durations')
            ledger.append(dict(**tag,h=h,dropped='',**answer))
            direct.append(answer)
        omissions = []
        for i,item in enumerate(subset):
            sub = solve(omit(data,i),cap,P['horizons'][-1],mode,opening)
            require(sub['lower']<=direct[-1]['upper']+EPS,'Omission relaxes conditions')
            omissions.append(sub['status'])
            ledger.append(dict(**tag,h=P['horizons'][-1],dropped=item['month'],**sub))
        results.append(dict(**tag,status=[a['status'] for a in direct],
                       floor_days30=[int(np.floor(300.*a['lower']))/10. for a in direct],
                       omissions=[omissions.count(k) for k in STATES]))
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=results),{'bounds.csv':ledger}


def nested(strict,loose):
    require(all(a>=b and not (x=='possible' and y=='excluded') for a,b,x,y in zip(
            strict['floor_days30'],loose['floor_days30'],strict['status'],loose['status'],strict=True)),
            'Monotone relaxation')
    require(loose['omissions'][0]+strict['omissions'][1]<=sum(strict['omissions']),
            'Omission relaxation')


def validate(report):
    check_hashes(report,FILES)
    previous.validate(read(previous.OUT))
    require(P['horizons']==[0,1,2,3,6,12,23],'Predeclared durations')
    runs = {}
    size = 0
    for row,key in zip(report['cases'],grid(),strict=True):
        group,(window,survey),scope,opening,mode = key
        require((row['group'],row['window'],row['survey'],row['scope'],row['opening'],row['mode'])==
                (group,window,survey,scope,opening,mode),'All designs')
        n = 22 if window=='long' else 12
        statuses,days,counts = row['status'],row['floor_days30'],row['omissions']
        require(len(counts)==3 and sum(counts)==n and all(type(k) is int and k>=0 for k in counts)
                and len(statuses)==len(days)==7,'Complete design')
        require(all(z in STATES and np.isfinite(d) and d>=0 and (z=='excluded' or d==0)
                    for z,d in zip(statuses,days,strict=True)),'Correct lower bounds')
        require(all(a>=b for a,b in zip(days,days[1:])) and
                all('excluded' not in statuses[i:] for i,z in enumerate(statuses) if z=='possible')
                and (statuses[-1]!='possible' or counts[0]==0),'Relaxing durations and constraints')
        runs[key] = row
        size += len(days)+n
    for (g,w,s,o,m),row in runs.items():
        nested(row,runs[g,w,'band',o,m])
        nested(row,runs[g,w,s,True,m])
        nested(row,runs[g,w,s,o,'routes'])
        nested(row,runs['all',w,s,o,m])
        other = runs[g,w,s,o,'common']
        require(row['status'][0]==other['status'][0] and row['floor_days30'][0]==other['floor_days30'][0],
                'No cohort means no route differences')
    require(size==report['checks']==1072 and len(runs)==48,'Full accounting')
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
