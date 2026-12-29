"""#851. Necessary rolling futures restrictions invariant to arbitrary spot errors."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_sequence as sequence
from .record import ROOT, VERIFY, digest, read, require, fingerprints

basis = sequence.basis
trace = sequence.trace
REG = ROOT/'references/lc_evidence_dispatch_industry_numeraire_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*sequence.FILES,sequence.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_numeraire.py']))
BAND = trace.old.BAND


def signature():
    require(read(REG)['id']==851 and BAND==.01,'Original band')
    return basis.canonical(fingerprints(FILES))


def propagate(p,b,fixed,band):
    """Errors are D minus observation. Find a consistent shared spot revision."""
    lo = hi = np.zeros(len(p))
    ok = np.ones(len(p),bool)
    for j in range(p.shape[1]):
        if j==0 and not fixed:
            lo,hi = -b[:,0]-band,-b[:,0]+band
        else:
            lo = np.maximum(lo+p[:,j]-band,-b[:,j]-band)
            hi = np.minimum(hi+p[:,j]+band,-b[:,j]+band)
        ok &= lo<=hi
    return ok


def bounds(p,b):
    require(p.shape==b.shape and p.ndim==2 and min(p.shape)>0
            and np.isfinite(p).all() and np.isfinite(b).all(),'All log discrepancies')
    # Cumulative discrepancy in real rolling futures, relative to the opening spot.
    z = p.cumsum(axis=1)+b
    free = np.zeros(len(p))
    local = np.zeros(len(p))
    for t in range(1,p.shape[1]):
        for s in range(t):
            r = np.abs(z[:,t]-z[:,s])/(t-s+2)
            free = np.maximum(free,r)
            if t==s+1:
                local = np.maximum(local,r)
    fixed = np.maximum(free,(np.abs(z)/np.arange(2,p.shape[1]+2)).max(1))
    raw = np.maximum(np.abs(p),np.abs(b)).max(1)
    for flag,r in ((False,free),(True,fixed)):
        require(np.array_equal(r<=BAND,propagate(p,b,flag,BAND))
                and propagate(p,b,flag,r+1.e-12).all()
                and not np.any((r>1.e-12) & propagate(p,b,flag,np.maximum(0.,r-1.e-12))),
                'Sharp envelope and independent interval propagation')
    require((fixed<=raw+1.e-12).all(),'Feasible sets are nested')
    return dict(raw=raw,fixed=fixed,free=free,adjacent=local)


def summary(group):
    out = {}
    for key in ('raw','fixed','free','adjacent'):
        a = np.array([g[key] for g in group])
        out[key] = dict(hit=int((a<=BAND).sum()),minimum=float(a.min()),
                        median=float(np.median(a)),maximum=float(a.max()))
    return dict(n=len(group),scores=out)


def compute(lab):
    code = signature()
    prior = read(sequence.PUBLIC)
    sequence.verify(prior)
    h = basis.folder(lab)
    truth,series = trace.load(lab.parent.parent/'交付与货权_20261227')
    batches = []
    for ed in 'AB':
        levels,index = h/f'sequence_levels{ed}.json',h/f'sequence{ed}.json'
        require(digest(levels)==prior['levels'] and digest(index)==prior['private'],
                'Exact same signed windows')
        data,idx = read(levels)['levels'],read(index)['rows']
        rows = {}
        for i,(d,n) in enumerate(sequence.calendar().items()):
            x = {k:np.asarray(v,float) for k,v in data[d].items()}
            j = int(d=='2026-03')
            y = sequence.original.panel(x)[:,j:]
            trace.same(y[:,0],np.repeat(series['both_i1_near'][i][:,:4],8**(2-j),axis=0))
            for k in range(1,n+1):
                step = 8**(3-j-k)
                a = y[::step,:k]-truth[i:i+k]
                tag = f'{d}_{k}'
                require(len(a)==idx[tag]['n'],'Same window and address set')
                # Directly compare rolling log F ratios without ever using spot.
                observed = truth[i:i+k,0].cumsum()+truth[i:i+k,3]
                f = np.log(x['forward'][::step,j+1:j+k+1])
                trace.same(np.diff(a[:,:,0].cumsum(1)+a[:,:,3],axis=1),
                           np.diff(f,axis=1)-np.diff(observed))
                costs = bounds(a[:,:,0],a[:,:,3])
                rows[tag] = {key:float(z.min()) for key,z in costs.items()}
        groups = {str(k):summary([v for t,v in rows.items() if t.endswith('_'+str(k))])
                  for k in (1,2,3)}
        groups['disjoint'] = summary([v for t,v in rows.items() if t.endswith('_3') and idx[t]['disjoint']])
        path = h/f'numeraire{ed}.json'
        basis.seal(path,rows)
        result = dict(id=851,code=code,private=digest(path),results=groups)
        basis.seal(h/f'numeraire_summary{ed}.json',result)
        batches.append(result)
    require(batches[0]==batches[1] and code==signature(),'Two identical budgets')
    return batches[0]


def verify(body):
    src = read(sequence.PUBLIC)
    sequence.verify(src)
    require(body['id']==851 and body['code']==signature() and len(bytes.fromhex(body['private']))==32
            and body['results'].keys()==src['results'].keys(),'Same calendar')
    out = {}
    for k,g in body['results'].items():
        n = g['n']
        x = g['scores']
        a,b,c,d = [x[tag] for tag in ('raw','fixed','free','adjacent')]
        require(n==src['results'][k]['n'] and src['results'][k]['outcomes']['PB_close']['joint']
                <=a['hit']<=b['hit']<=c['hit']<=d['hit']<=n,'Relaxation ordering')
        for f in ('minimum','median','maximum'):
            require(0<=d[f]<=c[f]<=b[f]<=a[f]+1.e-12,'Distance ordering')
        require(all(v['minimum']<=v['median']<=v['maximum'] for v in x.values()),'Quantiles')
        out[k] = [a['hit'],b['hit'],c['hit'],d['hit'],c['median']]
    return out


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
