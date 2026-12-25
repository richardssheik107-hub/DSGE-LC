"""#457. Split the model basis into spot expectations and risk compensation.

Only the first transition is reweighted using the pre-bulletin signal. Reopen
the original second transition to measure what the solved quote embeds.
"""
import argparse
from pathlib import Path

import numpy as np

from . import live_basis_increment as b, live_gates as gate
from .record import (ROOT, VERIFY, read, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

c = b.c
equal = b.equal
DOC = ROOT/'references/lc_evidence_live_basis_expectations_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*b.FILES,b.OUT,Path(gate.__file__).resolve(),DOC,Path(__file__).resolve()]))
FIELDS = ['basis','mean','jensen','premium','growth']


def components(spot,forward,subsequent):
    """Compute each log moment within child first. No Jensen term across children."""
    require(spot.shape==forward.shape==(len(subsequent),) and subsequent.shape[1]==8 and
            min(spot.min(),forward.min(),subsequent.min())>0.,'Positive second-generation prices')
    expected = subsequent.mean(1)
    basis = np.log(forward/spot)
    mean = np.log(subsequent/spot[:,None]).mean(1)
    gap = np.log(expected)-np.log(subsequent).mean(1)
    prem = np.log(expected/forward)
    growth = np.log(expected/spot)
    equal(growth,mean+gap)
    equal(basis,growth-prem)
    level = expected-forward
    equal(level,forward*np.expm1(prem))
    require(gap.min()>=-1.e-12,'Conditional Jensen inequality')
    return np.column_stack([basis,mean,gap,prem,growth]),level


def second(t,x,v,j,near):
    """Check full successor twins and original KKT at the first child."""
    k = j+1
    require(k+1<len(x) and len(v)==len(x) and t.lam==1.,'Original innovation support')
    n = 8**k
    equal(t.m.prob,np.full(16,1/16.))
    outputs,signs = [],[]
    worst,lowest = 0.,np.inf
    for i in range(0,n,256):
        end = min(i+256,n)
        now,ahead = slice(i,end),slice(8*i,8*end)
        state = x[k][now]
        z = t.allocation(state,v[k][now])
        sub = v[k+1][ahead]
        future = t.m.successors(state,z)
        c.same(future[:,1::2].reshape(-1,t.ns),x[k+1][ahead])
        direct = t.allocation(x[k+1][ahead],sub)
        raw,room = gate.priced(t,state,v[k][now],sub,380 if near else 375)
        worst,lowest = max(worst,raw),min(lowest,room)
        h,l = components(z['spot'],z['forward'],direct['spot'].reshape(len(state),8))
        outputs.append(h)
        signs.append(l)
    level = np.concatenate(signs)
    require(worst<=c.sc.u.T and lowest>=-c.sc.u.T and len(level)==n,'Full branch validation')
    return np.concatenate(outputs).reshape(n//8,8,len(FIELDS)),dict(
        children=n,branches=16*n,terminal=k+1==len(x)-1,negative=int((level<0.).sum()),
        positive=int((level>0.).sum()),raw=worst,room=lowest)


def realized(px,dates,spot):
    """Later growth is used only as a noisy realization, never in state selection."""
    out = []
    for t in dates:
        later = c.quote.plan.old.src.shift(t,1)
        x,y = px[t],px[later]
        require(x['day'][:7]==t and y['day'][:7]==later and x['day']<y['day'],'Spot calendar')
        if not (y[spot] and y['cpi']):
            require(t=='2026-06' and not any(y[r] for r in ['spot','wind','cpi']),'Report new missing data')
            out.append(np.nan)
            continue
        out.append(np.log(float(y[spot])/float(x[spot]))-np.log(float(y['cpi'])/float(x['cpi'])))
    return np.array(out)


def conditional(cells,innovations,weight,z,sigma,method):
    # Within-child expectations were computed using the unaltered future kernel.
    like = c.likelihood(innovations,z,sigma,method)
    w = weight[:,None]*like
    w /= w.sum()
    result = w.ravel()@cells.reshape(-1,len(FIELDS))
    equal(result[0],result[1]+result[2]-result[3])
    return result


def loss(v,actual,real):
    """Separate the fixed-expectation component from the premium. Bound is ex post."""
    basis,mean,gap,prem,growth = v.T
    equal(basis,growth-prem)
    equal(growth,mean+gap)
    den = actual@actual
    keep = np.isfinite(real)
    require(int(keep.sum())>=6,'Observed subsequent dates')
    real = real[keep]
    excess = real-actual[keep]
    require(min(den,real@real,excess@excess)>0.,'Positive error reference')
    ss = lambda x:float(x@x/den)
    before = ss(growth-actual)
    after = ss(basis-actual)
    adjustment = float((prem@(prem-2*(growth-actual)))/den)
    equal(after,before+adjustment)
    floor = ss(np.maximum(actual-growth,0.))
    if np.all(prem>=0.):
        require(after>=floor-1.e-11,'Nonnegative premium bound')
    m = np.linalg.norm(real-mean[keep])
    return dict(basis=np.sqrt(after),expectations=np.sqrt(before),premium_cost=adjustment,
                floor=np.sqrt(floor),mean_zero=m/np.linalg.norm(real),
                mean_basis=m/np.linalg.norm(excess),
                excess_zero=np.linalg.norm(excess-(prem-gap)[keep])/np.linalg.norm(excess),
                avg_jensen=float(gap.mean()),avg_premium=float(prem.mean()),
                avg_abs_growth=float(abs(growth).mean()))


def attribute(first,second):
    db,_,_,dr,dg = (second-first).T
    den = db@db
    require(den>0.,'Nonzero basis update')
    equal(db,dg-dr)
    share = dg@db/den
    equal(share-dr@db/den,1.)
    return dict(growth_share=share,premium_share=-dr@db/den,
                norm_growth=np.sqrt(dg@dg/den),norm_premium=np.sqrt(dr@dr/den))


def summarize(items):
    require(len(items)>0,'Group')
    return {k:[round(float(np.min(row)),6),round(float(np.max(row)),6)] for k in items[0]
            for row in [[d[k] for d in items]]}


def group(cases):
    data = {}
    for quote in P['quotes']:
        data[quote] = {}
        for window in P['windows']:
            main = quote=='spot_close' and window=='early'
            tables = [fit[quote][window] for fit in cases]
            def counts(method):
                rows = [t[method] for t in tables]
                out = {k:sum(int(d[k]<1.-1.e-12) for d in rows) for k in
                       ('basis','expectations','floor','mean_zero','mean_basis','excess_zero')}
                out['reduces'] = sum(int(d['premium_cost']< -1.e-12) for d in rows)
                if main:
                    out['range'] = summarize(rows)
                return out
            data[quote][window] = {k:counts(k) for k in P['weights']}
            if main:
                data[quote][window]['change'] = summarize([t['change'] for t in tables])
    return data

def compare(name,tree,parts,raw,z,market,targets,expected,ref,detail,score,attribution):
    dates,masks,data,quotes,_ = market
    panels = {}
    for quote in P['quotes']:
        spot,field = quote.split('_')
        ok,signal,width = quotes[field]
        y = data[quote]
        real = targets[spot]
        parents = c.sc.probabilities(z,y[:,1],y[:,0],'both')
        forecasts = {}
        for method in P['weights']:
            a = np.full((len(dates),len(FIELDS)),np.nan)
            for i in np.flatnonzero(ok):
                a[i] = conditional(parts,raw[:,:,0],parents[i],signal[i,0],width[i],method)
                saved = expected[name,quote,dates[i],method]
                equal(signal[i,0],saved[0])
                equal(a[i,0],saved[3])
                detail.append(dict(name=name,quote=quote,method=method,month=dates[i],
                          **dict(zip(FIELDS,a[i],strict=True)),realized=real[i] if np.isfinite(real[i]) else '',actual=y[i,5]))
            forecasts[method] = a
        panels[quote] = {}
        for window in P['windows']:
            ix = ok&masks[window]
            result = {}
            for method,v in forecasts.items():
                r = loss(v[ix],y[ix,5],real[ix])
                old = ref['panels'][quote]['same']['windows'][window][method]['relative'][2]
                require(abs(old-r['basis'])<=5.1e-5,'Identical original loss')
                score.append(dict(name=name,tree=tree,quote=quote,window=window,method=method,n=int(ix.sum()),
                                  future=int(np.isfinite(real[ix]).sum()),**r))
                result[method] = r
            change = attribute(*(a[ix] for a in forecasts.values()))
            result['change'] = change
            attribution.append(dict(name=name,tree=tree,quote=quote,window=window,**change))
            panels[quote][window] = result
    return panels


def run(study,version,archive):
    ref = c.validate(read(c.OUT))
    b.validate(read(b.OUT))
    expected = b.frozen(study,version,ref)
    source = c.load(study,version)
    px = c.quote.inputs(study,version)[1]
    targets = {key:realized(px,source[0],key) for key in ['spot','wind']}
    require(all(source[0][~np.isfinite(d)].tolist()==['2026-06'] for d in targets.values()),
            'Future observation masks')
    plan,_ = c.sc.sources()
    groups = dict(dynamic=[],boundary=[])
    branches,details,scores,changes = [],[],[],[]
    last = None
    for original,(tag,mode,h,j,key,_) in zip(ref['cases'],plan,strict=True):
        if last!=(tag,mode,h):
            if last:
                del t,x,v
            t,x,v,frozen = c.sc.recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(original['source']==frozen==key and len(x)==h+1,'Same history')
        name = original['name']
        z,raw = c.layer(t,x,v,j)
        parts,stats = second(t,x,v,j,mode=='near')
        equal(raw[:,:,3],parts[:,:,0])
        tree = 'boundary' if stats['terminal'] else 'dynamic'
        branches.append(dict(name=name,key=key,**stats))
        groups[tree].append(compare(name,tree,parts,raw,z,source,targets,expected,
                                    original,details,scores,changes))
        print(name,tree,len(details),flush=True)
    return dict(sha256_lf=fingerprints(FILES),missing_future=['2026-06'],cases=branches,
                groups={key:group(fits) for key,fits in groups.items()}),{
                'details.csv':details,'scores.csv':scores,'change.csv':changes}


def validate(report):
    check_hashes(report,FILES)
    ref = c.validate(read(c.OUT))
    require(report['missing_future']==['2026-06'],'Separate future observations')
    for d,v in zip(report['cases'],ref['cases'],strict=True):
        require((v['name'],v['source'])==(d['name'],d['key']),'All solutions')
        h,j = [int(x) for x in d['name'].split('_')[-2:]]
        require(d['terminal']==(j+2==h) and d['children']==8**(j+1) and
                d['branches']==16*d['children'] and min(d['negative'],d['positive'])>=0 and
                d['negative']+d['positive']<=d['children'] and
                0.<=d['raw']<=c.sc.u.T and d['room']>=-c.sc.u.T,'Branch certificate')
    require(list(report['groups'])==['dynamic','boundary'],'Separate closure')
    for label,table in report['groups'].items():
        selected = [v for v,d in zip(ref['cases'],report['cases'],strict=True)
                    if d['terminal']==(label=='boundary')]
        n = len(selected)
        require(n==(4 if label=='dynamic' else 10) and list(table)==P['quotes'],'Complete strata')
        for quote,panels in table.items():
            require(list(panels)==P['windows'],'All dates')
            for window,methods in panels.items():
                main = (quote,window)==('spot_close','early')
                require(list(methods)==P['weights']+(['change'] if main else []),'Predeclared release')
                if main:
                    a = methods['change']
                    equal(np.array(a['growth_share'])+a['premium_share'][::-1],1.)
                for method in P['weights']:
                    d = methods[method]
                    require(set(d)=={'basis','expectations','floor','mean_zero','mean_basis',
                                     'excess_zero','reduces'}|({'range'} if main else set()) and
                            all(0<=i<=n for k,i in d.items() if k!='range') and
                            d['floor']>=d['expectations'],'Counts, bound and scope')
                    old = np.array([r['panels'][quote]['same']['windows'][window][method]['relative'][2]
                                    for r in selected])
                    require((old<.999949).sum()<=d['basis']<=(old<1.000051).sum(),'Unchanged scoring')
                    if main:
                        spans = d['range']
                        require(all(lo<=hi and np.isfinite([lo,hi]).all() for lo,hi in spans.values())
                              and spans['avg_jensen'][0]>=0. and
                              np.max(abs(np.array(spans['basis'])-[old.min(),old.max()]))<=5.2e-5,
                              'Aggregated ranges')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(all(not f.resolve().is_relative_to(ROOT) for f in [args.dest,args.archive]),'Authorized inputs')
    result,tables = run(args.study,args.version,args.archive)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
