"""#475. Same-source actual production and factory levels on the steel panel."""
import argparse
from pathlib import Path

import numpy as np

from . import live_prior_production as full
from .record import (ROOT, VERIFY, read, rows, mapped, months, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_survey_turnover_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*full.FILES,full.OUT,DOC,Path(__file__).resolve()]
prior,src = full.prior,full.src


def batches(q,half,x,scope,mode):
    require(scope in prior.SCOPES and mode in prior.MODES and x.shape==(len(q),4)
            and (q>half).all() and (half>=0).all() and (x>.5).all(),'Positive monthly supply')
    q = q[:,None]
    error = half[:,None] if scope=='band' else 0.
    if mode=='common':
        return q-error,q+error
    total = x.sum(1,keepdims=True)
    if scope=='matched':
        flow = q*(x/total)
        src.equal(flow.sum(1),q[:,0])
        return flow,flow
    return (q-error)*((x-.5)/(total+1.)),(q+error)*((x+.5)/(total-1.))


def inputs(items,routes,actual,scope,mode):
    low,high,volume,_,_,idx = prior.inputs(items,routes,scope)
    dates = months('2024-07','2026-06')
    pos = np.array([dates.index(item['month']) for item in items])
    require(len(dates)==24 and np.array_equal(pos,idx+1),'Common stock dates')
    x = np.array([[float(routes[m][k+'_t']) for k in prior.previous.ROUTES] for m in dates])
    q,half = np.array([[float(actual[m][k]) for k in ('reported','actual_half')] for m in dates]).T
    src.equal(q[pos],[float(t['output']) for t in items])
    src.equal(half[pos],[float(t['half']) for t in items])
    lower,upper = batches(q,half,x,scope,mode)
    return low,high,volume,lower,upper,pos



def calculate(study,v):
    full.validate(read(full.OUT))
    ref = src.validate(read(src.OUT))
    directory = study/'实据校核_20261225'/('库存月数'+v)
    levels = rows(directory/'levels.csv',ref['local_sha256']['levels.csv'])
    supports = rows(directory/'support.csv',ref['local_sha256']['support.csv'])
    path = study/'真实校准_20261225'/('工艺'+v)/'routes.csv'
    routes = mapped(rows(path,read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    reported = study/'实据校核_20261225'/('排产'+v)/'issues.csv'
    actual = mapped(rows(reported,read(src.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    items = [x for x in levels if x['survey']=='steel']
    require([x['month'] for x in items]==src.DATES,'Same long window')
    ledger,results = [],[]
    for group,scope,mode in full.grid():
        cap = max(float(x['upper']) for x in supports if group=='all' or int(x['dynamic']))
        data = inputs(items,routes,actual,scope,mode)
        tag = dict(group=group,scope=scope,mode=mode)
        direct,omissions = [],{}
        for h in P['horizons']:
            unknown = h>2
            ans = full.solve(data,cap,h,mode,unknown)
            ledger.append(dict(**tag,h=h,unknown=unknown,dropped='',**ans))
            direct.append(ans)
            if h in P['omit']:
                states = []
                for i,item in enumerate(items):
                    sub = full.solve(prior.omit(data,i),cap,h,mode,unknown)
                    require(sub['lower']<=ans['upper']+full.EPS,'Dropping a measurement')
                    ledger.append(dict(**tag,h=h,unknown=unknown,dropped=item['month'],**sub))
                    states.append(sub['status'])
                omissions[str(h)] = [states.count(z) for z in prior.STATES]
        results.append(dict(**tag,status=[a['status'] for a in direct],
                       floor_days30=[int(np.floor(300.*a['lower']))/10. for a in direct],
                       omissions=omissions))
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=results),{'bounds.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    full.validate(read(full.OUT))
    require(P['horizons']==[1,2,3,6,12,20,24] and P['omit']==[2,6,12,20],'Locked history')
    size = 0
    runs = {}
    for row,key in zip(report['cases'],full.grid(),strict=True):
        require((row['group'],row['scope'],row['mode'])==key,'Full cross product')
        st,d,counts = row['status'],row['floor_days30'],row['omissions']
        require(len(st)==len(d)==7 and set(counts)==set(map(str,P['omit'])),'All comparisons')
        require(all(z in prior.STATES and np.isfinite(x) and x>=0 and (z=='excluded' or x==0.)
                    for z,x in zip(st,d,strict=True)),'Status and certified floor')
        require(all(a>=b for a,b in zip(d,d[1:])) and
                all('excluded' not in st[i:] for i,z in enumerate(st) if z=='possible'),
                'Longer retention is a relaxation')
        for h in P['omit']:
            c = counts[str(h)]
            require(len(c)==3 and sum(c)==22 and all(type(x) is int and x>=0 for x in c) and
                    (st[P['horizons'].index(h)]!='possible' or c[0]==0),'All omissions')
            require(all(c[1]+counts[str(k)][0]<=22 for k in P['omit'] if k>=h),
                    'Nested omissions')
            size += sum(c)
        size += len(st)
        runs[key] = row
    for (g,s,m),row in runs.items():
        for relaxed in [runs['all',s,m],runs[g,'band',m],runs[g,s,'routes']]:
            for h in map(str,P['omit']):
                prior.nested(dict(row,omissions=row['omissions'][h]),
                             dict(relaxed,omissions=relaxed['omissions'][h]))
    require(size==report['checks']==760 and len(runs)==8,'All tests')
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
