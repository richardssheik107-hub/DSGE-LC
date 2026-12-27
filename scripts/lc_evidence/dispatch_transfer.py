"""#630. Conserve extra delayed quantities across calendar months. No simulated policy."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from . import dispatch_delay as prior
from .record import ROOT, read, digest, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_transfer_20261228.json'
P=read(REG)
FILES=[*prior.FILES,REG,Path(__file__).resolve()]


def calendar(dates):
    ids=[int(d[:4])*12+int(d[5:]) for d in dates]
    require(ids==sorted(set(ids)) and ids,'Ordered months')
    groups=[]
    for i,n in enumerate(ids):
        if i==0 or n!=ids[i-1]+1:
            groups.append([])
        groups[-1].append(i)
    return groups


def bands(data,free_start):
    # Each row has prior-output denominators. Chain only observed ratios
    # within the selected window; one unit at the first date is arbitrary.
    scale=F(1)
    z=[F(0)]
    gaps,flex,slack=[],[],[]
    for q,g,paid,f,tol in data:
        require(q>0 and paid>=0 and f>0 and tol>=0,'Nonnegative physical allowances')
        gaps.append(scale*g)
        flex.append(scale*f)
        slack.append(scale*tol)
        z.append(scale*paid)
        scale*=q
    k=int(free_start)
    require(len(data)>k,'One or more constrained transitions')
    return z[k:],gaps[k:],flex[k:],slack[k:]


def feasible(bounds,minimum,maximum):
    z,gaps,flex,slack=bounds
    lo,hi=-z[0],z[0]
    for i,(g,f,tol) in enumerate(zip(gaps,flex,slack,strict=True),1):
        lo=max(-z[i],lo+g-maximum*f-tol)
        hi=min(z[i],hi+g-minimum*f+tol)
        if lo>hi:
            return False
    return True


def lower_bound(bounds):
    """Tight min maximum proportional change for either sign of flexible sales."""
    z,gaps,flex,slack=bounds
    minimum=F(0)
    for i in range(len(gaps)):
        g=f=t=F(0)
        for j in range(i,len(gaps)):
            g+=gaps[j]
            f+=flex[j]
            t+=slack[j]
            minimum=max(minimum,(abs(g)-z[i]-z[j+1]-t)/f)
    require(feasible(bounds,-minimum,minimum),'Endpoint certificate reaches the bound')
    require(not minimum or not feasible(bounds,-minimum/2,minimum/2),'Bound cannot be halved')
    return minimum


def comparisons(rows,groups,allow):
    result={}
    for label,size in [('two',2),('three',3),('segments',None)]:
        indices=groups if not size else [g[i:i+size] for g in groups for i in range(len(g)+1-size)]
        totals=dict(windows=len(indices),paid_only=0,reduce_only=0,bidirectional=0,
                    needs_increase=0)
        minimums=[]
        for ix in indices:
            spec=bands([rows[i] for i in ix],allow)
            lo=feasible(spec,0,0)
            mid=feasible(spec,0,1)
            top=feasible(spec,-1,1)
            require(lo<=mid<=top,'Nested quantity relaxations')
            if not mid and top:
                # A binding upper bound on reductions alone cannot explain
                # a rejection that goes away when only the lower bound changes.
                totals['needs_increase']+=1
            totals['paid_only']+=lo
            totals['reduce_only']+=mid
            totals['bidirectional']+=top
            if label=='segments':
                bound=lower_bound(spec)
                require((bound<=1)==top and (bound==0)==lo,'Independent exact interval checks')
                minimums.append(dict(num=bound.numerator,den=bound.denominator))
        result[label]=totals
    return result,minimums


def analyze(record,replace):
    dates=prior.pool.DATES
    rows=[]
    for day in dates:
        q,h=record['survey'][day][:2]
        v=record['fields'][day]
        paid=prior.postpone(v['due'],v['held'],v['picked'])
        gap=h-v['observed']-(q-v['output'] if replace else 0.)
        rows.append(tuple(F(float(x)) for x in (q,gap,paid,v['flexible'],prior.eps)))
    groups=calendar(dates)
    out,certs={},{}
    for label,flag in [('fixed',False),('free',True)]:
        report,proof=comparisons(rows,groups,flag)
        require([r['windows'] for r in report.values()]==[20,18,2],'Calendar blocks on 22 months')
        out[label]=report
        certs[label]=proof
    for win,report in out['fixed'].items():
        require(all(out['free'][win][k]>=report[k] for k in
                    ('paid_only','reduce_only','bidirectional')),'Relaxed inherited stock')
    return out,certs


def run(root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private receipt')
    stamp=fingerprints(FILES)
    origin=read(root/'delay629.json')
    require(origin['sha256_lf']==fingerprints(prior.FILES) and
            origin['source']==digest(root/'pool625.json'),'Previous screen')
    results,certificates={},{}
    for rule in prior.pool.RULES:
        records,_,seals=prior.pool.hull.split.load_records(root,rule,P['arms'])
        path=root/'hull617'/(rule+'.json')
        require(read(root/'pool625.json')['sources'][rule]==digest(path),'Complete score origin')
        for arm,r in records.items():
            require(seals[arm]==read(path)['seals'][arm] and
                    prior.measure(arm,r)==origin['summary'][rule][arm],'Same monthly quantities')
            require(prior.pool.hull.solver.PLAN['arms'][arm][2]==0.,'Paid goods included')
            key=rule+'_'+arm
            results[key],certificates[key]={},{}
            for label,replace in [('model',False),('replace_q',True)]:
                report,proof=analyze(r,replace)
                results[key][label]=report
                certificates[key][label]=proof
    require(stamp==fingerprints(FILES),'Frozen sources')
    data=dict(id=630,sha256_lf=stamp,summary=results,certificates=certificates,
              source=digest(root/'delay629.json'))
    if not out.exists():
        write_json(out,data)
    require(read(out)==data,'Stable exact results')
    for mode in ('model','replace_q'):
        for case in ('fixed','free'):
            for window in ('two','three','segments'):
                records=[v[mode][case][window] for v in results.values()]
                print(mode,case,window,[(k,min(v[k] for v in records),max(v[k] for v in records))
                        for k in records[0]])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    run(**vars(cli.parse_args()))
