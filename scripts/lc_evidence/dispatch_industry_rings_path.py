"""#844. One inventory path and one physical scale throughout each episode."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_episode as source, dispatch_industry_stock_balance as rings
from .record import ROOT,VERIFY,digest,read,require,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_rings_path_20261229.json'
PUBLIC = VERIFY/REG.name
basis = rings.basis
FILES = list(dict.fromkeys([*source.FILES,*rings.FILES,*rings.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_rings_path.py']))
GROUPS = ('all','hit','between','outside')
KEEP = {'original':.99,'no_loss':1.}


def signature():
    require(read(REG)['id']==844,'Same physical history')
    return basis.canonical(fingerprints(FILES))


def load(lab,ed):
    h = basis.folder(lab)
    filename = h/f'paths{ed}_episode.json'
    if not filename.exists():
        x,y,z = source.extract(lab,ed)
        def pack(t):
            return {d:{k:a.tolist() for k,a in p.items()} for d,p in t.items()}
        basis.seal(filename,dict(proof=z,monthly=pack(x),paths=pack(y)))
    data = read(filename)
    proof = data['proof']
    out = []
    for field,dates,key in [('monthly',source.DAYS,'monthly_sha256'),('paths',source.EVENTS,'paths_sha256')]:
        p = {d:{k:np.asarray(v,float) for k,v in c.items()} for d,c in data[field].items()}
        require(source._panel_hash(p,dates)==proof[key],'Private path fingerprint')
        out.append(p)
    # Always anchor any cached replay to the frozen root, address and trace evidence.
    _,_,upstream = source.production._source(lab,ed)
    _,trace = source._trace_file(lab.parent.parent/'交付与货权_20261227')
    require(all(proof[k]==v for k,v in upstream.items()) and proof['trace']==trace,'Signed prior stages')
    for d,p in out[0].items():
        source._check_day(p,source.N[d])
    for d,p in out[1].items():
        source._check_path(p,out[0][d])
    return *out,proof


def intersection(b,L,U,r):
    """Eliminate T0, keeping one strictly positive conversion for every date.

    The affine envelope is L[t]/r**t - lambda*z[t] <= T0 <= U[t]/r**t - lambda*z[t].
    Zero conversion is forbidden even on a touching face.
    """
    n,k = b.shape
    require(L.shape==U.shape==(k+1,) and (U>=L).all() and (L>0).all() and 0<r<=1.
            and np.isfinite(b).all(),'Full stock observations and model flows')
    factors = r**np.arange(k+1)
    z = np.column_stack((np.zeros(n),np.cumsum(b/factors[1:],axis=1)))
    left,right = L/factors,U/factors
    low,high,possible = np.zeros(n),np.full(n,np.inf),np.ones(n,bool)
    for t in range(k+1):
        for s in range(k+1):
            coef = z[:,t]-z[:,s]
            rhs = left[t]-right[s]
            pos,neg = coef>0.,coef<0.
            possible &= (coef!=0.)|(rhs<=0.)
            low[pos] = np.maximum(low[pos],rhs/coef[pos])
            high[neg] = np.minimum(high[neg],rhs/coef[neg])
    ok = possible & (high>=low) & (high>0.)
    lam = np.where(np.isfinite(high[ok]),(high[ok]+low[ok])*.5,low[ok]+1.)
    initial = (left-lam[:,None]*z[ok]).max(1)
    replay = [initial]
    for flow in b[ok].T:
        replay.append(r*replay[-1]+lam*flow)
    totals = np.array(replay).T
    err = float(max(0.,(L/totals-1.).max(initial=0.),(totals/U-1.).max(initial=0.)))
    require((lam>0).all() and err<=1.e-8,'Positive scale and shared intermediate totals')
    return ok,dict(index=np.flatnonzero(ok).tolist(),scale=lam.tolist(),totals=totals.tolist(),error=err)


def sign_cell(b,L,U,r):
    lower,upper = L[1:]-r*U[:-1],U[1:]-r*L[:-1]
    return ((b>0)&(upper>0))|((b<0)&(lower<0))|((b==0)&(lower<=0)&(upper>=0))


def compatible(b,observed):
    return ((np.sign(b)==observed)|(observed==0)).all(1)


def test_path(t,bounds):
    b = (t['q']-t['picked']-t['flex'])[:,1:]
    S = t['stock']
    require(abs(S[:,1:]-.99*S[:,:-1]-b).max()<=1.e-10 and len(bounds)==S.shape[1],
            'Seller identity and coverage')
    L,U = np.asarray([v['total'] for v in bounds],float).T
    def obs(k):
        return np.array([rings.sign(a[k],c[k]) for a,c in zip(bounds,bounds[1:])])
    R,C = obs('refinery'),obs('downstream')
    seller = compatible(np.diff(S,axis=1),R)
    net = ((b>0)|(L[1:]<=U[:-1])).all(1)
    summary = dict(n=len(b),seller_informative=int((R!=0).sum()),seller_not_excluded=int(seller.sum()),
                   no_growth_downstream=bool((C<=0).all()),zero_buffer=bool((C==0).all()),
                   nonnegative_loss=int(net.sum()))
    raw = dict(seller=np.flatnonzero(seller).tolist(),net=np.flatnonzero(net).tolist())
    for name,r in KEEP.items():
        signs = sign_cell(b,L,U,r)
        any_scale = signs.all(1)
        ok,proof = intersection(b,L,U,r)
        require((~ok|any_scale).all() and (~any_scale|net).all(),'Sequence of relaxations')
        if b.shape[1]==1:
            require(np.array_equal(ok,any_scale),'One change can use one positive scale')
        summary[name] = dict(sign_each=signs.sum(0).tolist(),sign_all=int(any_scale.sum()),
                             same_scale=int(ok.sum()),seller_and_sign=int((any_scale&seller).sum()),
                             seller_and_scale=int((ok&seller).sum()),error=proof['error'])
        raw[name] = dict(sign=np.flatnonzero(any_scale).tolist(),proof=proof)
    return raw,summary


def profile(data):
    n = len(data)
    report = dict(months=n,addresses=sum(r['n'] for r in data),
                  no_growth_downstream=sum(int(r['no_growth_downstream']) for r in data),
                  zero_buffer=sum(int(r['zero_buffer']) for r in data))
    for label in ('seller_not_excluded','nonnegative_loss',*KEEP):
        eligible = [r[label] if label not in KEEP else r[label]['same_scale'] for r in data]
        report[label] = dict(months=sum(x>0 for x in eligible),addresses=sum(eligible),
                             equal_month_fraction=sum(x/r['n'] for x,r in zip(eligible,data,strict=True))/n)
    return report


def analyze(monthly,paths,history,groups,width):
    all_months = list(history)
    limits = {d:rings.bounds(row,width) for d,row in history.items()}
    raw,results = {},{}
    for title,panel,k in [('monthly',monthly,1),('paths',paths,3)]:
        raw[title],results[title] = {},{}
        for d,row in panel.items():
            i = all_months.index(d)
            obs = [limits[r] for r in all_months[i-1:i+k]]
            v,w = test_path(row,obs)
            raw[title][d] = dict(**v,result=w)
            results[title][d] = w
    out = dict(paths=results['paths'],monthly={})
    for label in GROUPS:
        use = [v for d,v in results['monthly'].items() if label=='all' or
               groups[d] in (('high','low') if label=='outside' else (label,))]
        out['monthly'][label] = profile(use)
    return raw,out


def compute(lab):
    code = signature()
    h = basis.folder(lab)
    records = list(map(read,rings.PUBLIC))
    rings.verify(records)
    summaries = []
    for ed in 'AB':
        groups = rings.frozen(lab,ed)
        x,y,proof = load(lab,ed)
        file = h/f'history{ed}.json'
        require(digest(file)==records[0]['private'],'Signed monthly endpoints')
        rows = read(file)['series']
        first,last = rings.history.VERSIONS
        require(all(v==rows[last][d] for d,v in rows[first].items() if d>='2024-07'),
                'Both 2023 vintages identical in each relevant month')
        raw,brief = {},{}
        for w in rings.WIDTHS:
            raw[w],brief[w] = analyze(x,y,rows[first],groups,w)
        detail = h/f'closed{ed}.json'
        basis.seal(detail,raw)
        body = dict(id=844,code=code,private=digest(detail),proof=proof,results=brief)
        basis.seal(h/f'closed_summary{ed}.json',body)
        summaries.append(body)
    require(summaries[0]==summaries[1] and signature()==code,'Paired path checks')
    return summaries[0]


def verify(d):
    require(d['id']==844 and d['code']==signature() and len(bytes.fromhex(d['private']))==32,
            'Joint history receipt')
    for width in rings.WIDTHS:
        v = d['results'][width]
        require(tuple(v['monthly'][g]['months'] for g in GROUPS)==(22,7,7,8)
                and v['monthly']['all']['addresses']==1856 and set(v['paths'])==set(source.EVENTS),
                'All targets preserved')
        for k,r in v['paths'].items():
            require(r['n']==d['proof']['episode_addresses'][k]==4096,'Full three-month sequence')
            for name in KEEP:
                z = r[name]
                require(0<=z['seller_and_scale']<=z['same_scale']<=z['sign_all']<=r['nonnegative_loss']<=r['n']
                        and z['sign_all']<=min(z['sign_each']) and len(z['sign_each'])==3
                        and z['error']<=1.e-8,'Nested physical conditions')
    return d['results']['printed']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private history needed')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
