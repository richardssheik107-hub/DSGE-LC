"""#878. Necessary joint valuation support on one unchanged tree."""
from pathlib import Path
import argparse

import numpy as np

from . import (dispatch_industry_payoff_book as book,
               dispatch_industry_common_kernel as common)
from .record import ROOT, VERIFY, digest, read, require, fingerprints

roll = book.roll
wd = roll.witness
spot = roll.spot
PUBLIC = VERIFY/book.REG.name
FILES = list(dict.fromkeys([*book.FILES,*common.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_common_kernel.py',
                            ROOT/'tests/test_lc_dispatch_industry_payoff_span.py']))
T = 1.e-8
# Inputs and ratios are of order one. Add an explicit outward allowance
# beyond rounding of sums of logs, exp, and endpoint comparisons.
PAD = 1.e-12
LABELS = ('basis','move','joint')


def signature():
    return spot.c.issue.basis.canonical(fingerprints(FILES))


def growth(x):
    a,b = roll.bound._market(roll.bound.D.from_float(float(x)))
    return np.array([float(a), float(b)])


def box(p0, changes, actual, fixed=None):
    a,b = growth(actual[3])
    r = float(actual[4])
    l,h = growth(changes[0])+growth(changes[1])
    lo,hi = p0*np.exp([l,h])
    if fixed is not None:
        require(lo-PAD<=fixed<=hi+PAD,'Two growth bands at fixed P2')
        lo = hi = fixed
    out = np.array([lo*np.exp(a),hi*np.exp(b),np.exp(r-.01),np.exp(r+.01)])
    require(np.isfinite(out).all() and out.min()>.01 and out.max()<10.,'Price and gross ratio scale')
    return out


def price_bands(p3):
    p = np.asarray(p3,float)
    require(p.shape==(8,8) and np.isfinite(p).all() and p.min()>.01 and p.max()<10.,
            'Eight-by-eight positive cash settlements')
    return p.min(1),p.max(1)


def free_bounds(data, radius, pad=PAD):
    """Outer and inner checks for a batch. Columns are Lt,Ut,Lother,Uother,a,b,r,s.

    At fixed realized x, a convex mark H can range from min(x,Lother)-T
    to max(x,Uother)+T. The product domain is connected and rH-x is
    affine in each coordinate separately, so both signs are necessary
    and sufficient on the relaxed box. Never decouple x from its mark.
    """
    low,high,lo,hi,a,b,r,s = data.T
    down,up = np.exp(-radius),np.exp(radius)
    low,high = low*down-T-pad,high*up+T+pad
    lo,hi = lo*down-T-pad,hi*up+T+pad
    r,s = r-pad,s+pad

    def move(l,h):
        below = (r*(np.minimum(l,lo)-T-pad)<=l) | (r*(np.minimum(h,lo)-T-pad)<=h)
        above = (s*(np.maximum(l,hi)+T+pad)>=l) | (s*(np.maximum(h,hi)+T+pad)>=h)
        return (l<=h) & below & above

    left,right = np.maximum(low,a-pad),np.minimum(high,b+pad)
    return np.column_stack([left<=right,move(low,high),move(left,right)])


def span(data):
    require(data.ndim==2 and data.shape[1]==8 and np.isfinite(data).all()
            and np.all(data[:,::2]<=data[:,1::2]) and data.min()>.01 and data.max()<10.,
            'Ordered cash and market coordinates')
    keep = free_bounds(data,0.)
    require(np.all(keep[:,2] <= (keep[:,0]&keep[:,1])),'One common x')
    n = len(data)
    low = np.zeros((n,3))
    high = np.where(keep,0.,4.)
    require(free_bounds(data,4.).all(),'Finite outer radius for the lower-bound search')
    # Report only a rejected lower bound, never the first admitted radius.
    for j in range(3):
        for _ in range(39):
            mid = (low[:,j]+high[:,j])*.5
            near = free_bounds(data,mid)[:,j]
            low[:,j] = np.where(near,low[:,j],mid)
            high[:,j] = np.where(near,mid,high[:,j])
        require(np.all(keep[:,j] | ~free_bounds(data,low[:,j])[:,j]),'Rejected lower endpoint')
    require(np.all(low[:,2]>=np.max(low[:,:2],axis=1)),'Nested necessary radii')
    return keep,low


def row(l,h,t,bounds):
    other = np.arange(8)!=t
    return [l[t],h[t],l[other].min(),h[other].max(),*bounds]


def point(y,p0,changes,actual,l,h,t):
    a,b,r,s = box(p0,changes,actual,y[24+t])
    data = np.array([row(l,h,t,(a,b,r,s))])
    ok = bool(free_bounds(data,0.,4*PAD)[0,2])
    shared = common.feasible(y[23],y[24:32],l-T-PAD,h+T+PAD,t,a-PAD,b+PAD,r-PAD,s+PAD)
    require(not shared or ok,'One pricing weight vector is more restrictive')
    return [ok,shared]


def read_payoffs(lab,edition):
    path = book.home(lab)
    code = book.signature()
    signatures,parts = [],[]
    for k in range(8):
        file = path/f'{edition}{k}.json'
        s = read(file)
        require(s['code']==code and s['lane']==k and tuple(s['days'])==book.payoff.DAYS,
                'Signed original rows')
        signatures.append(digest(file))
        parts.append(s['days'])
    return signatures,parts


def population(lab,edition):
    data,old = wd.profile.inputs(lab)
    before = {wd._address(k) for k,v in data['decisions'].items() if v['flags'][2]}
    events = wd.load(lab,edition)
    require(len(before)==3825 and set(events)=={wd._address(k) for k in old} < before
            and len(events)==3803, 'Include the investor-only removals')
    path = lab/'夜间_20261229'/'同码现货'/f'rows{edition}.json'
    require(digest(path)==read(spot.PUBLIC)['private'],'#873 data')
    rows = read(path)
    ledger = book.roll.old.home(lab)/f'bounds{edition}.json'
    require(digest(ledger)==read(roll.PUBLIC)['details'],'#877 results')
    oldrows = {m:{(v['day'],v['i'],v['s'],v['t']):v for v in vs} for m,vs in read(ledger).items()}
    require(all(x.keys()==events.keys() for x in oldrows.values()),'Same #877 universe')
    return before,events,rows,oldrows


def assemble(lab,edition,parts):
    before,events,rows,prior = population(lab,edition)
    keys = []
    batches = {m:[] for m in roll.MARKS}
    details = {m:[] for m in roll.MARKS}
    for d,z in wd.inputs.load(lab,edition):
        adj = spot.c.strip_shift(d)
        obs = rows[adj]['actual']
        build = rows[d]['actual']['close'][2]>1.e-10
        changes = (rows[d]['actual']['close'][0],obs['close'][0])
        for i,p0 in enumerate(z['P']):
            j,lane,parent = (int(z[k][i]) for k in ('lag','pair','parent'))
            ledger = parts[lane][d]
            require(j==ledger['j'] and i==lane*8**(j-1)+parent,'Opening order')
            limits = {m:box(p0,changes,obs[m]) for m in batches}
            for s in range(8):
                k = 8*parent+s
                spot.c._same(ledger['P1'][k],z['P1'][i,s],'One first spot')
                spot.c._same(ledger['F2'][k],z['F2'][i,s],'Second quotes')
                l,h = price_bands(ledger['P3'][k])
                for t in range(8):
                    key = d,i,s,t
                    keys.append(key)
                    ys = events[key]['ys'] if key in events else []
                    for m in batches:
                        batches[m].append(row(l,h,t,limits[m]))
                        tests = [point(y,p0,changes,obs[m],l,h,t) for y in ys]
                        details[m].append(dict(address=key,build=build,pre=key in before,
                                                post=key in events,points=tests))
    require(len(keys)==len(set(keys))==13824 and before<set(keys), 'All 20 windows')
    for m,data in batches.items():
        keep,radii = span(np.array(data))
        for r,x,y in zip(details[m],keep.tolist(),radii.tolist(),strict=True):
            r.update(passages=x,necessary=y)
            require(x[2] or not any(v[0] for v in r['points']),'Point implies price feasibility')
            if r['post']:
                base = prior[m][r['address']]
                require(not base['outer']['joint'] or x[2],'No original outer survivor lost')
                require(all(not a['joint'] or b[1] for a,b in zip(base['fixed'],r['points'],strict=True)),
                        'Shared valuations include original fixed points')
    return details


def sample(rows,group):
    if group=='points':
        data = [z for z in rows if z['points']]
        allpoints = [u for z in data for u in z['points']]
        hits = np.array([np.any(z['points'],axis=0) for z in data],bool)
        labels = ('free','common')
    else:
        data = [z for z in rows if group=='prices' or z[group]]
        hits = np.array([z['passages'] for z in data],bool)
        labels = LABELS
    days = np.array([z['address'][0] for z in data])
    result = dict(n=len(data),windows=len(set(days)))
    for j,k in enumerate(labels):
        result[k] = dict(n=int(hits[:,j].sum()),windows=len(set(days[hits[:,j]])))
    if group=='points':
        result.update(points=len(allpoints),by_point=np.sum(allpoints,axis=0).tolist())
    else:
        radius = np.array([z['necessary'] for z in data])
        least = {d:radius[days==d].min(0) for d in sorted(set(days))}
        result.update(coupling_only=int((hits[:,0]&hits[:,1]&~hits[:,2]).sum()),
                      worst=np.max(list(least.values()),axis=0).tolist(),
                      stress=least['2025-12'].tolist())
    return result


def summarize(rows):
    return {sub:{k:sample(z,k) for k in ('prices','pre','post','points')}
            for sub,z in [('all',rows),('build',[v for v in rows if v['build']])]}


def compute(lab,edition):
    code = signature()
    seals,parts = read_payoffs(lab,edition)
    details = assemble(lab,edition,parts)
    results = {m:summarize(x) for m,x in details.items()}
    path = book.home(lab)/f'detail{edition}.json'
    book.save(path,details)
    require(code==signature(),'Stable scope')
    return dict(id=878,code=code,lanes=seals,details=digest(path),results=results)


def verify(summary):
    require(summary['id']==878 and signature()==summary['code'] and len(set(summary['lanes']))==8
            and len(bytes.fromhex(summary['details']))==32,'Signed support ledger')
    for m in roll.MARKS:
        record = summary['results'][m]
        for name,q in record.items():
            p,a,b,c = (q[k] for k in ('prices','pre','post','points'))
            require(p['n']>=a['n']>=b['n']>=c['n'] and c['points']>=c['n'] and
                    0<=c['common']['n']<=c['free']['n']<=b['joint']['n']<=a['joint']['n']<=p['joint']['n']
                    and 0<=c['common']['windows']<=c['free']['windows']<=b['joint']['windows']
                    <=a['joint']['windows']<=p['joint']['windows']<=20, 'Nested populations')
            for item in (p,a,b):
                require(item['joint']['n']<=min(item[k]['n'] for k in LABELS[:2])
                        and item['stress'][2]<=item['worst'][2] and
                        item['stress'][2]>=max(item['stress'][:2])>=0,'Same realization')
            if name=='all':
                require([p['n'],a['n'],b['n'],c['n'],c['points']]==[13824,3825,3803,2160,3832],
                        'Complete historical support')
    return {m:z['all'] for m,z in summary['results'].items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'A and B')
    if a.lab:
        r = compute(a.lab,a.edition)
        print(verify(r))
        book.save(book.home(a.lab)/f'report{a.edition}.json',r)
        if a.edition=='B':
            require(r==read(book.home(a.lab)/'reportA.json'),'Exact A and B')
            if a.publish:
                book.save(PUBLIC,r)
    else:
        print(verify(read(PUBLIC)))
