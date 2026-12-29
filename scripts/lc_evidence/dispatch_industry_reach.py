"""#866. Volatility bounds over whole realizations and support of paired repricing."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from . import dispatch_industry_curve_move as c, dispatch_industry_envelope as e
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_reach_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*c.FILES,c.PUBLIC,*e.k.FILES,e.k.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_reach.py']))
EPS = 1.e-10


def signature():
    require(read(REG)['id']==866 and c.BAND==.01 and len(c.DATES)==22,'Same 22 market clocks')
    return c.issue.basis.canonical(fingerprints(FILES))


def calendar_max(costs, dates, k=8):
    """Additive maximization with two-letter memory, including unscored months."""
    require(len(costs)==len(dates)>0 and all(a<b for a,b in zip(dates,dates[1:]))
            and all(a.shape in [(k*k,), (k**3,)] and np.isfinite(a).all() for a in costs),
            'Dated finite address weights')
    table = dict(zip(dates,costs,strict=True))
    state = np.zeros((k,k))
    predecessors = []
    for t in range(dates[0],dates[-1]+1):
        w = table[t].reshape(-1,k,k) if t in table else np.zeros((1,k,k))
        now = state[:,:,None]+w
        predecessors.append(now.argmax(0))
        state = now.max(0)
    a,b = np.unravel_index(state.argmax(),state.shape)
    chain = [int(b),int(a)]
    for prev in reversed(predecessors):
        chain.append(int(prev[chain[-1],chain[-2]]))
    word = list(reversed(chain))
    rows = []
    for d,arr in zip(dates,costs,strict=True):
        m = d-dates[0]
        i,j,l = word[m:m+3]
        rows.append((i*k*k if len(arr)==k**3 else 0)+k*j+l)
    require(abs(state.max()-sum(x[j] for j,x in zip(rows,costs,strict=True)))<EPS,'Replay optimal word')
    return float(state.max()),rows


def variation(x,dates):
    obj,rows = calendar_max([v*v for v in x],dates)
    chosen = [v[j] for j,v in zip(rows,x,strict=True)]
    free = np.array([(v*v).max() for v in x])
    return dict(witness_sd=float(np.std(chosen)),upper=float(np.sqrt(obj/len(dates))),
                independent=float(np.sqrt(free.mean()))),free,rows


def simultaneous(x,y,dates):
    err = [np.maximum(0.,abs(a-b)-c.BAND) for a,b in zip(x,y,strict=True)]
    weights = [-(t*t).mean(1) for t in err]
    score,rows = calendar_max(weights,dates)
    best = np.array([a.max(1).min() for a in err])
    return dict(miss=int((best>EPS).sum()),joint_rms_min=float(np.sqrt(max(0.,-score/len(x)))),
                independent_rms_min=float(np.sqrt(-np.mean([w.max() for w in weights])))),rows


def price_range(lo,hi):
    """Allow any convex parent valuation. The exit price is shared with its own term."""
    require(lo.shape==hi.shape and lo.ndim==3 and lo.shape[1]>=2 and (lo>0).all()
            and (hi>=lo).all() and np.isfinite(hi).all(),'Positive sibling payoffs')
    mask = np.eye(lo.shape[1],dtype=bool)[None,:,:,None]
    other_min = np.where(mask,np.inf,lo[:,None,:,:]).min(2)
    other_max = np.where(mask,-np.inf,hi[:,None,:,:]).max(2)
    return np.minimum(0,np.log(lo/other_max)), np.maximum(0,np.log(hi/other_min))


def payoff_ranges(block,delay):
    """#852 F values at the exit, then F values at all its children for the far leg."""
    i = 1 if delay else 0
    arrays = []
    for key,op in [('lo',np.min),('hi_price',np.max)]:
        z = block[:,:,e.k.FIELDS.index(key)]
        before,after = ((z[:,8:72],z[:,72:]) if i else (z[:,:8],z[:,8:72]))
        arrays.append(np.stack((before.reshape(-1,8),op(after.reshape(-1,8,8),axis=2)),axis=2))
    return tuple(a.reshape(-1,2) for a in price_range(*arrays))


def hull_limits(low,high,obs):
    # Any log payoff can move by delta, hence each endpoint can expand by at most 2*delta.
    # Relaxes the need for a common pricing kernel and all within-hull equilibrium conditions.
    below,above = low-obs,obs-high
    return .5*np.maximum(0,np.maximum(below,above).max(1)-c.BAND)


def deletions(free,y,k):
    bounds = []
    for omission in itertools.combinations(range(len(y)),k):
        keep = np.ones(len(y),bool)
        keep[list(omission)] = False
        sd = y[keep].std()
        require(sd>EPS,'Nondegenerate observed variation')
        bounds.append(float(np.sqrt(free[keep].mean())/sd))
    return dict(cases=len(bounds),largest_upper_ratio=max(bounds),
                excluded=sum(r<1.-EPS for r in bounds))


def evaluate(lab,ed):
    code = signature()
    cert = read(c.PUBLIC)
    c.verify(cert)
    kernel = read(e.k.PUBLIC)
    e.k.verify(kernel)
    path = lab/'夜间_20261229'/'曲线共变'/f'私人{ed}.json'
    f = e.k.private(lab)/f'kernel{ed}.npy'
    require(digest(path)==cert['private'] and digest(f)==kernel['private'],'Signed branch and price archives')
    data = read(path)['markets']
    z = np.load(f,allow_pickle=False)
    require(e.k.summarize(z)==kernel['layers'],'Same financial price bounds')
    model = c._model(lab,ed,read(c.book.PUBLIC),read(c.issue.PUBLIC))
    bands = {}
    for i,d in enumerate(c.DATES):
        bounds = payoff_ranges(z[i*8:i*8+8],d=='2026-03')
        x = model[d].reshape(-1,2)
        require((bounds[0]<=x+EPS).all() and (bounds[1]+EPS>=x).all(),'D within all convex bounds')
        bands[d] = bounds
    detail,summary = {},{}
    for label,days in c.WINDOWS.items():
        dates = [c._calendar_date(d) for d in days]
        raw = [model[d].reshape(-1,2) for d in days]
        common = [v.mean(1) for v in raw]
        shape = [v[:,1]-v[:,0] for v in raw]
        sc,free,cs = variation(common,dates)
        sf,_,fs = variation(shape,dates)
        out = dict(n=len(days),common=sc,shape=sf,marks={})
        detail[label] = dict(common=cs,shape=fs)
        for mark,obs in data.items():
            y = np.array([obs[d]['real'] for d in days])
            yc = y.mean(1)
            test,rows = simultaneous(raw,y,dates)
            original = cert['observed'][mark]['matched'][label]
            require(abs(yc.std()-original['real']['sd']['common'])<EPS,'Matched real variation')
            shift = [hull_limits(*bands[d],v) for d,v in zip(days,y,strict=True)]
            delta = np.array([v.min() for v in shift])
            hist = {str(k):deletions(free,yc,k) for k in range(3)}
            out['marks'][mark] = dict(common_sd=float(yc.std()),shape_sd=float(np.diff(y,axis=1).std()),
                                      paired=test,deleted=hist,hull_miss=int((delta>EPS).sum()),
                                      delta_max=float(delta.max()))
            detail[label][mark] = dict(nearest=rows,delta=delta.tolist())
        summary[label] = out
    f = e.k.private(lab)/f'reach{ed}.json'
    c.issue.basis.seal(f,detail)
    answer = dict(id=866,code=code,private=digest(f),windows=summary)
    c.issue.basis.seal(f.with_name(f'reach_summary{ed}.json'),answer)
    require(signature()==code,'Unchanged sources')
    return answer


def verify(body):
    import math
    require(body['id']==866 and body['code']==signature() and len(bytes.fromhex(body['private']))==32
            and body['windows'].keys()==c.WINDOWS.keys(),'Repricing support receipt')
    for label,o in body['windows'].items():
        n = o['n']
        require(n==len(c.WINDOWS[label]) and set(o['marks'])=={'close','settle'},'Window and marks')
        for part in ('common','shape'):
            v = o[part]
            require(0<=v['witness_sd']<=v['upper']+EPS and v['upper']<=v['independent']+EPS,'Nested SD bounds')
        for m in o['marks'].values():
            p = m['paired']
            require(0<=m['hull_miss']<=p['miss']<=n and m['delta_max']>=0.
                    and 0<=p['independent_rms_min']<=p['joint_rms_min']+EPS,'Same-address lower bounds')
            for k in range(3):
                d = m['deleted'][str(k)]
                require(0<=d['excluded']<=d['cases']==math.comb(n,k)
                        and (d['largest_upper_ratio']<1.-EPS)==(d['excluded']==d['cases']),
                        'All deletion subsets')
            require(abs(m['deleted']['0']['largest_upper_ratio']*m['common_sd']-o['common']['independent'])<EPS,
                    'No deletion means full observation set')
    return body['windows']['all_22']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda x:Path(x).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Only publish a completed paired review')
    if a.lab:
        x,y = [evaluate(a.lab,ed) for ed in 'AB']
        require(x==y,'Same branch bounds on both private inputs')
    else:
        x = read(PUBLIC)
    print(verify(x))
    if a.publish:
        c.issue.basis.seal(PUBLIC,x)
