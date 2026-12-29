"""#849. Financial and physical feasibility on identical three-month D histories."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_routing as routing
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_market_path_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*routing.FILES, routing.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_market_path.py']))
basis = routing.basis
ret = routing.ex.audit
trace = ret.gate.source.trace
AXES = {'P':[0], 'B':[3], 'PB':[0,3], 'PQIB':[0,1,2,3]}


def signature():
    reg = read(REG)
    require(reg['id']==849 and tuple(reg['starts'])==ret.gate.source.EVENTS
            and trace.old.BAND==.01, 'Fixed events and measurements')
    return basis.canonical(fingerprints(FILES))


def panel(x):
    a = [x[k] for k in ('spot','q','stock','forward')]
    require(all(t.shape==a[0].shape and t.ndim==2 and t.shape[1]==4 and
                np.isfinite(t).all() and (t>0).all() for t in a),'Four positive levels')
    # Keep original D growth, not the observed production used to screen routing.
    return np.stack([*[np.log(t[:,1:]/t[:,:-1]) for t in a[:3]],
                     np.log(a[3][:,1:]/a[0][:,1:])],axis=2)


def score(y,observed,indices):
    require(y.shape==(len(y),3,4) and observed.shape==(3,4)
            and np.isfinite(y).all() and np.isfinite(observed).all(),'Full observations')
    require(all(type(i) is int and 0<=i<len(y) for i in indices)
            and indices==sorted(set(indices)), 'Unique original addresses')
    x = y[np.asarray(indices,int)]
    direction = trace.old.prior.directions(x)==trace.old.prior.directions(observed)
    close = direction & (np.abs(x-observed)<=trace.old.BAND)
    result = {}
    for key,cols in AXES.items():
        out = {}
        for name,passed in [('direction',direction),('close',close)]:
            ok = passed[:,:,cols].all(axis=2)
            prefix = np.logical_and.accumulate(ok,axis=1)
            out[name] = dict(single=ok.sum(0).tolist(),prefix=prefix.sum(0).tolist())
        result[key] = out
    return dict(n=len(x),scores=result)


def compute(lab):
    code = signature()
    previous = read(routing.PUBLIC)
    routing.verify(previous)
    h = basis.folder(lab)
    truth,archive = trace.load(lab.parent.parent/'交付与货权_20261227')
    batches = []
    for ed in 'AB':
        paths,_ = ret.inputs(lab,ed)
        file = h/f'routing{ed}.json'
        require(digest(file)==previous['private'],'Signed routing witness sets')
        support = read(file)
        require(support.keys()==previous['results'].keys(),'No cell selection')
        private,results = {},{}
        for d,t in paths.items():
            i = trace.market.DATES.index(d)
            dates = trace.market.DATES[i:i+3]
            require(np.array_equal(np.diff(np.asarray(dates,'datetime64[M]').astype(int)),[1,1]),
                    'Adjacent observed months')
            y = panel(t)
            require(len(y)==4096,'Complete three-step tree')
            trace.same(y[:,0],np.repeat(archive['both_i1_near'][i][:,:4],64,axis=0))
            obs = truth[i:i+3]
            results[d] = score(y,obs,list(range(len(y))))
            private[d] = dict(dates=dates,market=y.tolist(),target=obs.tolist())
            for k,v in support.items():
                if k.startswith(d+'_'):
                    ix = v['aggregate']['indices']
                    require(len(ix)==previous['results'][k]['adjustable'],'All eligible addresses')
                    results[k] = score(y,obs,ix)
        out = h/f'market_path{ed}.json'
        basis.seal(out,private)
        body = dict(id=849,code=code,private=digest(out),results=results)
        basis.seal(h/f'market_path_summary{ed}.json',body)
        batches.append(body)
    require(batches[0]==batches[1] and code==signature(),'Paired price and basis replay')
    return batches[0]


def verify(body):
    prior = read(routing.PUBLIC)
    routing.verify(prior)
    groups = body['results']
    starts = ret.gate.source.EVENTS
    require(body['id']==849 and body['code']==signature() and len(bytes.fromhex(body['private']))==32
            and set(groups)==set(starts)|set(prior['results']),'Same complete grid')
    for k,g in groups.items():
        n = 4096 if k in starts else prior['results'][k]['adjustable']
        require(n==g['n'] and set(g['scores'])==set(AXES),'Same support')
        for name in ('direction','close'):
            for mode in ('single','prefix'):
                counts = {}
                for a,z in g['scores'].items():
                    c = counts[a] = np.asarray(z[name][mode])
                    unfiltered = groups[k[:7]]['scores'][a][name][mode]
                    require(c.shape==(3,) and c.dtype.kind=='i' and (c>=0).all() and (c<=n).all()
                            and (c<=unfiltered).all() and (c<=z['direction'][mode]).all(),'Nesting')
                    if mode=='prefix':
                        require((c<=z[name]['single']).all() and c[0]==z[name]['single'][0]
                                and (np.diff(c)<=0).all(),'History retention')
                require((counts['PQIB']<=counts['PB']).all() and
                        (counts['PB']<=np.minimum(counts['P'],counts['B'])).all(),'Same-branch support')
    return {k:(v['n'],v['scores']['PB']) for k,v in groups.items()
            if k in starts or 'printed_primary_report' in k}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private data required')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
