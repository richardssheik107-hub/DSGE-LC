"""#889. Support of retrospective loss under the fixed D address distribution."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from . import dispatch_industry_marginal as old
from .record import ROOT, VERIFY, read, require, fingerprints, digest

REG = ROOT/'references/lc_evidence_dispatch_industry_score_support_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,REG,Path(__file__).resolve(),
                           ROOT/'tests/test_lc_dispatch_industry_score_support.py']))
TOL = 1.e-10
NAMES = ('D_ES','D_P','D_Q','D_I','D_B','archive_ES','plan_ES','plan_Q','stock_ES','stock_I')
RADII = (.02,.01,.01,.01,.01,.04,.04,.02,.04,.02)


def code():
    require(read(REG)['id']==889,'Fixed support check')
    return old.basis.canonical(fingerprints(FILES))


def scores(v,w,y):
    def es(x,z):
        return cdist(z,x)@w-.5*(w@cdist(x,x)@w)
    return np.column_stack([es(v,y),*(es(v[:,i:i+1],y[:,i:i+1]) for i in range(4))])


def raw(d,i,receipt):
    x = d['branches'][i]
    y = np.vstack([x,d['actual'][i]])
    w = np.full(len(x),1./len(x))
    moved = x.copy()
    moved[:,1] += d['plan'][i]-d['model_plan'][i]
    errors = d['actual'][:8]-d['w'][:8]
    hist = d['w'][i]+errors
    new,mass = old.couple(x,errors[:,2])
    arms = dict(D=scores(x,w,y),plan=scores(moved,w,y),archive=scores(hist,np.ones(8)/8.,y),
                stock=scores(new,mass,y))
    D = arms['D']
    for label,val in arms.items():
        s = receipt['scores'][label]
        have = np.array([s[k] for k in ('energy','crps_P','crps_Q','crps_I','crps_B')])
        require(np.max(abs(have-val[-1]))<TOL and
                np.max((D-val)[:-1].mean(0))<TOL,'Score archive and propriety at own law')
    body = np.column_stack([D,(D-arms['archive'])[:,0],(D-arms['plan'])[:,[0,2]],
                           (D-arms['stock'])[:,[0,3]]])
    require(len(x)==(512 if d['dates'][i]=='2026-03' else 64) and
            body.shape==(len(y),len(NAMES)),'D row order')
    return body[:-1],body[-1]


def extremes(v):
    """Keep last two letters and minimize and maximize additive path loss."""
    require(v[0].shape==(64,),'First ordinary transition')
    low = high = v[0].reshape(8,8)
    for row in v[1:]:
        require(row.shape in ((64,),(512,)),'Two or three calendar letters')
        work = row.reshape(-1,8,8)
        low = (low[:,:,None]+work).min(0)
        high = (high[:,:,None]+work).max(0)
    return float(low.min()),float(high.max())

def half(v,mid,left):
    """Sum all rows on one side of the common letter inclusive."""
    n = len(v)
    require(v[0].shape==(64,) and 0<=mid<8 and 1<=n<=7,'One splitting state')
    word = np.arange(8**n,dtype=np.int64)
    word = word*8+mid if left else mid*8**n+word
    result = np.zeros(len(word))
    for j,row in enumerate(reversed(v)):
        result += row[(word>>(3*j)) % len(row)]
    return result


def count(v,target,lo,hi):
    """All integer calendar counts in a two-sided arithmetic guard."""
    n = len(v)
    total = 8**(n+1)
    if target-n*TOL>hi:
        return [0,0]
    if target+n*TOL<=lo:
        return [total,total]
    cut = n//2
    lower = upper = 0
    mn,mx = np.inf,-np.inf
    for i in range(8):
        a,b = half(v[:cut],i,True),half(v[cut:],i,False)
        a.sort()
        b.sort()
        mn = min(mn,a[0]+b[0])
        mx = max(mx,a[-1]+b[-1])
        if a[-1]+b[-1]<target-n*TOL:
            continue
        if a[0]+b[0]>=target+n*TOL:
            lower += len(a)*len(b)
            upper += len(a)*len(b)
            continue
        for sign in (1,-1):
            pos = np.searchsorted(a,target+sign*n*TOL-b[::-1],side='left')
            value = int(np.sum(len(a)-pos,dtype=np.int64))
            if sign>0:
                lower += value
            else:
                upper += value
    require(abs(lo-mn)<TOL and abs(hi-mx)<TOL and 0<=lower<=upper<=total,
            'Independent extrema and guard')
    return [lower,upper]


def support(v,y,radius):
    lo,hi = extremes(v)
    n = len(v)
    target = float(sum(y))
    bounds = count(v,target,lo,hi)
    observed = target/n
    outside = observed>hi/n+TOL
    robust = observed>hi/n+radius+TOL
    return dict(observed=observed,lowest=lo/n,highest=hi/n,expected=float(np.mean([z.mean() for z in v])),
                upper_counts=bounds,outside=outside,robust=robust,radius=radius)


def compute(lab,edition):
    stamp = code()
    d = old.old.src.load(lab.parent.parent,edition)
    baseline = read(lab/'forecast733'/f'{edition}.json')
    require(d['sha256']==baseline['seals'] and baseline['summary']==read(old.old.PUBLIC),
            'Original #733 panel')
    receipt = lab/'夜间_20261229'/'核心核价'/f'marginal{edition}.json'
    require(digest(receipt)==read(old.PUBLIC)['private'] and
            list(d['dates'][8:])==[f'2025-{i:02d}' for i in range(5,13)]+
            [f'2026-{i:02d}' for i in range(1,7)],'Fixed contiguous holdback dates')
    frozen = read(receipt)['fixed']
    require(len(frozen)==14 and all(z['training']==list(range(8)) for z in frozen),'First eight fixed')
    values,actual = zip(*(raw(d,i+8,t) for i,t in enumerate(frozen)),strict=True)
    scores = {k:support([z[:,j] for z in values],np.asarray(actual)[:,j],RADII[j])
              for j,k in enumerate(NAMES)}
    out = receipt.with_name(f'support889{edition}.json')
    old.basis.seal(out,dict(values=[v.tolist() for v in values],truth=np.asarray(actual).tolist()))
    require(stamp==code(),'Same support inputs')
    return dict(id=889,code=stamp,detail=digest(out),paths=8**15,summary=scores)

def verify(x):
    require(x['id']==889 and x['code']==code() and len(bytes.fromhex(x['detail']))==32 and
            x['paths']==8**15 and set(x['summary'])==set(NAMES),'All diagnostic losses')
    prior = read(old.PUBLIC)['results']['fixed']['mean']
    for j,k in enumerate(NAMES):
        z = x['summary'][k]
        arm,loss = k.split('_')
        term = 'energy' if loss=='ES' else 'crps_'+loss
        target = prior['D'][term]-(0. if arm=='D' else prior[arm][term])
        low,high = z['upper_counts']
        require(abs(z['observed']-target)<TOL and 0<=low<=high<=x['paths'] and
                z['lowest']-TOL<=z['expected']<=z['highest']+TOL and
                (arm=='D' or z['expected']<=TOL) and z['radius']==RADII[j]
                and z['outside']==(target>z['highest']+TOL) and
                z['robust']==(target>z['highest']+z['radius']+TOL)
                and (not z['outside'] or high==0),'Observed scores, proper laws and support')
    return [k for k,v in x['summary'].items() if v['outside']]


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Publish only signed double replay')
    if a.lab:
        require(not a.lab.is_relative_to(ROOT),'Private outside repository')
        x = compute(a.lab,'A')
        require(x==compute(a.lab,'B'),'Identical D and date clocks')
        print(verify(x))
        if a.publish:
            old.basis.seal(PUBLIC,x)
    else:
        print(verify(read(PUBLIC)))
