"""#471. Could distinct fixed inventory durations across output routes close the gap?"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_inventory_offset as base
from .record import (ROOT, VERIFY, read, rows, mapped, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_route_turnover_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*base.FILES,base.OUT,DOC,Path(__file__).resolve()]
T = P['feasibility_tonnes']
EPS = P['positive_lower_months']
src = base.src
SOURCES = ['tonnes','matched_shares','envelope']
ROUTES = ['sc','mica','salt','recycle']


def design(items,routes,num,unit,scope):
    data = np.array([[float(t[k]) for k in ['inventory','other','output','half','original']]
                     for t in items])
    stock,other,q,h,primary = data.T
    panel = [routes[r['month']] for r in items]
    x = np.array([[float(t[k+'_t']) for k in ROUTES] for t in panel])
    days = np.array([float(t['days']) for t in panel])
    src.equal(x[:,:3].sum(1),primary)
    require(min(x.ravel())>.5 and all(d==base.calendar.monthrange(
            *map(int,t['month'].split('-')))[1] for t,d in zip(items,days,strict=True)),
            'Complete route totals')
    x = x[:,:num]
    q0,q1 = q,q
    left,right = stock,stock
    if scope=='envelope':
        q0,q1 = np.minimum(q-h,primary-1.5),np.maximum(q+h,primary+1.5)
        left,right = np.minimum(stock,other),np.maximum(stock,other)
        lo,hi = x-.5,x+.5
        # Permit incompatible scale and rounding choices across lines as an outer bound.
        a = np.minimum(lo,lo*(q0/hi.sum(1))[:,None])
        b = np.maximum(hi,hi*(q1/lo.sum(1))[:,None])
    else:
        a = b = x if scope=='tonnes' else x*(q/x.sum(1))[:,None]
    cuts = np.ones_like(q) if unit=='months' else days
    require((a<=b).all() and (q1>=q0).all() and q0.min()>0.,'Turnover envelope')
    return left,right,q1,a/cuts[:,None],b/cuts[:,None]


def optimize(left,right,q,a,b,cap):
    n = len(left)
    # Normalize columns to keep the direct feasibility test in tonnes well conditioned.
    scale = np.r_[np.max(right),np.full(a.shape[1],np.max(right))/b.max(0),1.]
    A = np.vstack([np.column_stack([np.ones(n),a,np.zeros(n)]),
                   np.column_stack([-np.ones(n),-b,-q])])
    h = np.r_[right,cap*q-left]
    c = np.r_[np.zeros(len(scale)-1),1.]
    design = A*scale[None,:]/scale[0]
    rhs = h/scale[0]
    result = linprog(c,A_ub=design,b_ub=rhs,bounds=(0.,None),method='highs-ds',
                     options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
    require(result.success,'Unbounded coverage capacity should always permit a feasible comparison')
    x = np.maximum(0.,result.x*scale)
    # Permit only a positive allowance, then compute it afresh from the original levels.
    lo = x[0]+a@x[1:-1]
    hi = x[0]+b@x[1:-1]
    x[-1] = max(0.,float(((left-hi)/q-cap).max()))
    require(np.max(lo-right)<T and np.max(A@x-h)<T,'Direct primal in tonnes')
    # A numerical dual can miss a column inequality by a few ulps. Charge that
    # violation against a finite upper bound from the positive upper design rows.
    dual = np.minimum(result.ineqlin.marginals,0.)/scale[0]
    upper = np.r_[right.min(),(right[:,None]/a).min(0),max(0.,float((left/q-cap).max()))]
    violation = np.maximum(A.T@dual-c,0.)
    lower = max(0.,float(dual@h-violation@upper)-1.e-10)
    require(-1.e-9<=x[-1]-lower<1.e-7,'Independent primal and dual bounds')
    if lower>EPS:
        label = 'excluded'
    elif max(left-hi-cap*q)<=T:
        label = 'possible'
    else:
        label = 'open'
    return dict(result=label,delta=x[-1],lower=lower,
                primal=json.dumps(x.tolist()),dual=json.dumps(dual.tolist()))


def calculate(study,v):
    offset = base.validate(read(base.OUT))
    ref = src.validate(read(src.OUT))
    directory = study/'实据校核_20261225'/('库存月数'+v)
    levels = rows(directory/'levels.csv',ref['local_sha256']['levels.csv'])
    supports = rows(directory/'support.csv',ref['local_sha256']['support.csv'])
    path = study/'真实校准_20261225'/('工艺'+v)/'routes.csv'
    routes = mapped(rows(path,read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    ledger,results = [],[]
    for group,(window,survey) in product(src.GROUPS,src.MATCH):
        subset = [x for x in levels if x['survey']==survey and
                  (window=='long' or x['month'] in src.PAIRED)]
        cap = max(float(x['upper']) for x in supports if group=='all' or int(x['dynamic']))
        for unit in ['months','days']:
            direct = offset['groups'][group][f'{window}_{survey}_matched']
            col = 3 if unit=='months' else 4
            for num,scope in product([3,4],SOURCES):
                args = design(subset,routes,num,unit,scope)
                if scope=='matched_shares':
                    left,right,volume,d,e = args
                    common = optimize(left,right,volume,d.sum(1,keepdims=True),e.sum(1,keepdims=True),cap)
                    require((common['result']=='possible')==direct['possible'][col]
                            and common['result']!='open','Common duration reproduces #470')
                result = optimize(*args,cap)
                tag = dict(group=group,window=window,survey=survey,unit=unit,routes=num,source=scope)
                ledger.append(dict(**tag,dropped='',**result))
                omissions = []
                if scope=='envelope':
                    deps = [base.dates_used(t,True) for t in subset]
                    for t in sorted(set.union(*deps)):
                        keep = np.array([t not in entry for entry in deps])
                        sub = optimize(*(a[keep] for a in args),cap)
                        require(sub['lower']<=result['delta']+EPS,'Dropping a constraint')
                        ledger.append(dict(**tag,dropped=t,**sub))
                        omissions.append(sub['result'])
                results.append(dict(**tag,status=result['result'],
                       floor_days30=int(np.floor(30.*result['lower']*10.))/10.,
                       omissions=[omissions.count(k) for k in ['excluded','possible','open']]))
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=results),{'bounds.csv':ledger}

def validate(report):
    check_hashes(report,FILES)
    ref = base.validate(read(base.OUT))
    size = 0
    for row,(group,(win,survey),unit,num,scope) in zip(report['cases'],product(
              src.GROUPS,src.MATCH,['months','days'],[3,4],SOURCES),strict=True):
        require((row['group'],row['window'],row['survey'],row['unit'],row['routes'],row['source'])==
                (group,win,survey,unit,num,scope),'All designs')
        n = ref['groups'][group][f'{win}_{survey}_band']['omissions'] if scope=='envelope' else 0
        require(row['status'] in ['excluded','possible','open'] and len(row['omissions'])==3
                and min(row['omissions'])>=0 and sum(row['omissions'])==n and
                row['floor_days30']>=0. and (row['status']=='excluded' or row['floor_days30']==0.),
                'Verified cases and omissions')
        size += n+1
    for i in range(0,len(report['cases']),3):
        a,b,wide = report['cases'][i:i+3]
        require(wide['floor_days30']<=min(a['floor_days30'],b['floor_days30'])
                and (wide['status']!='excluded' or 'possible' not in (a['status'],b['status'])),
                'Outer bounds')
    require(size==report['checks'] and len(report['cases'])==72,'Complete screen')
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
