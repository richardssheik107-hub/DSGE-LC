"""#796. Continuous lower supports for receipts at any positive real price."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_commit_prices as prior,dispatch_commit_ces_alt as alt
from .record import ROOT,read,digest,fingerprints,require


REG = ROOT/'references/lc_evidence_dispatch_commit_valuation_20261229.json'
old = prior.old
floor = prior.check.floor
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*alt.FILES,REG,Path(__file__).resolve()]))
FOLDER = 'planes796'
KNOT = np.exp2(np.arange(-768,513,dtype=float)/256.)
COEF = np.exp2(np.arange(-16,17,dtype=float)/4.)


def signature():
    spec = read(REG)
    require(spec['id']==796 and spec['tolerance']==dict(gate=1.e-8,band=.01,lp=1.e-9),
            'Original closures and measured market')
    return old.canonical(fingerprints(FILES))


def target(lab):
    r = read(prior.PUBLIC)
    prior.verify(r)
    p = lab/prior.check.FOLDER/'paired.json'
    require(r['archive']==digest(p),'Original price support')
    y = read(p)['addresses']
    result = {}
    for d,arr in y.items():
        x = np.array([v[1] is not None and v[1][1][2] for v in arr]).reshape(-1,8,8)
        if x.any():
            result[d] = x
    require(sum(z.sum() for z in result.values())==4288 and len(result)==12,'Price and physical survivors')
    return result


def project(P,y,b):
    """For every p in [P[j-1],P[j]], f+b*p >= y[j]+b*P[j-1].

    Beyond the last knot use f>=0. No shape restrictions on interpolants.
    """
    require(P.shape==y.shape and P.shape[1]==b.shape[1] and
            min(float(np.min(t)) for t in (P,b,y))>0. and (np.diff(P,axis=0)>0.).all(),
            'Ordered price intervals and nonnegative slopes')
    left = np.vstack([np.zeros_like(P[0]),P[:-1]])
    return np.minimum(b*P[-1],np.stack([(y+line*left).min(0) for line in b]))


def supports(p):
    grid = KNOT[:,None]*p['P']
    slopes = COEF[:,None]*p['flex']/p['P']
    # Limit temporary storage and keep log-wage roots cache local.
    limits = []
    width = 0.
    for row in np.array_split(grid,20):
        f,gap = prior.check.economic(p,row)
        limits.append(f)
        width = max(gap,width)
    lo = np.vstack(limits)
    value = alt.net(p,grid,lo)
    require(np.isfinite(value).all() and np.max(value)<-floor.ces.T and
            np.max(np.diff(lo,axis=0))<=1.e-9,'Every upper-end low receipt fails direct CES')
    cap = project(grid,lo,slopes)
    slack = p['flex']+slopes*p['P']-cap
    require(slack.min()>=0.,'Original transactions are inside every plane')
    return dict(a=cap,b=slopes,low=lo),dict(peak=float(value.max()),width=width,
                      slack=float(slack.min()),nodes=int(lo.size))


def variables(lab,edition):
    x = dict(floor.resource.load(lab,edition))
    y = dict(old.pair.data.load(lab,edition))
    return x,y


def params(data,d,i):
    a,y = data
    return floor.ces.parameters(old.item(a[d],i),*[old.item(y[d][k],i) for k in ('first','second')])


def verify(path,code,d,i,p):
    status = read(path)
    require(status['source']==code and status['address']==[d,i] and
            digest(path.with_suffix('.npz'))==status['proof'],'Receipt planes and their scope')
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
        a,b,lo = (data[k] for k in ('a','b','low'))
    require(np.array_equal(b,COEF[:,None]*p['flex']/p['P'])
        and np.array_equal(a,project(KNOT[:,None]*p['P'],lo,b))
        and status['quality']['peak']<-floor.ces.T and status['quality']['slack']>=0.,
        'All endpoints including both unbounded tails')
    return a,b


def prefix(lab,d,i):
    return lab/FOLDER/f'{d}_{i}.json'


def run(lab,lane):
    t = perf_counter()
    path = lab/FOLDER
    require(not path.is_relative_to(ROOT) and path.resolve()==path,'Local release')
    path.mkdir(parents=True,exist_ok=True)
    mask = target(lab)
    key = signature()
    source,other = [variables(lab,e) for e in 'AB']
    for d,w in mask.items():
        for i in range(lane,len(w),8):
            if not w[i].any():
                continue
            p,pb = params(source,d,i),params(other,d,i)
            require(all(np.array_equal(v,pb[k]) for k,v in p.items()),'Positive-market inputs agree')
            dest = prefix(lab,d,i)
            if not dest.exists():
                require(not dest.with_suffix('.npz').exists(),'Preserve incomplete evidence')
                arrays,checks = supports(p)
                np.savez(dest.with_suffix('.npz'),**arrays)
                old.store(dest,dict(source=key,address=[d,i],proof=digest(dest.with_suffix('.npz')),quality=checks))
            verify(dest,key,d,i,pb)
            print(lane,d,i,round(perf_counter()-t,1),flush=True)
    require(signature()==key,'Unchanged receipt sources')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(parser.parse_args()))
