"""#976. Does a single known delivery spread order the necessary shipment corrections?"""
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import dispatch_support_throughput as prop, dispatch_industry_mark_clock as clock
from .record import ROOT, VERIFY, require, read, fingerprints, write_json

a = prop.a
DAYS,EPS = a.DAYS,a.EPS
MARKS = ('close','settle')
CATEGORIES = (*a.KINDS,'intersection')
REG = ROOT/'references/lc_evidence_dispatch_support_carry_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prop.FILES,prop.PUBLIC,*clock.FILES,clock.finance.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_support_carry.py']))


def signature():
    p = read(REG)
    require((p['id'],p['threshold'],p['survival'],p['clock'])==(976,a.BAND,a.KEEP,10),'No date search')
    return a.SEAL(fingerprints(FILES))


def intervals(nodes,lo,hi):
    """Per-address exact projection onto d in G* = X + (Q*/Q)f + d, normalized by prior Q."""
    q,s,r,x,f = nodes.T
    l,u = lo[0],hi[0]
    m = f/q
    # b0 and b1 are output levels allowing zero flex at each boundary.
    b0,b1 = x+r*(lo[1]-a.KEEP),x+r*(hi[1]-a.KEEP)
    left = np.maximum(l,b0)
    ok = left<=u
    # For fixed y=Q*, max(-my,(1-m)y-b1) <= d <= (1-m)y-b0.
    z = np.minimum(u,np.maximum(b1,left))
    def lower(y):
        return np.maximum(-m*y,(1.-m)*y-b1)
    bottom = np.minimum.reduce([lower(left),lower(z),lower(u)])
    top = np.maximum((1.-m)*left,(1.-m)*u)-b0
    # Independent polygon vertices: intersect box (y, S*/S0) with y + r(.99 - s) >= X.
    ys = np.stack([np.full_like(q,l),np.full_like(q,u),np.full_like(q,l),np.full_like(q,u),b0,b1])
    ss = np.stack([b0,b0,b1,b1,b0,b1])
    tips = np.stack([np.full_like(q,l),np.full_like(q,u)])
    use = (ys>=ss)&(ys>=l)&(ys<=u)
    zero = (tips>=b0)&(tips<=b1)
    by_corner = np.vstack([np.where(use,ys-ss-m*ys,np.nan),np.where(zero,-m*tips,np.nan)])
    require(np.array_equal(np.isfinite(by_corner).any(0),ok),'Nonnegative flexible shipments')
    if ok.any():
        a.prev.equal(bottom[ok],np.nanmin(by_corner[:,ok],0))
        a.prev.equal(top[ok],np.nanmax(by_corner[:,ok],0))
    return np.column_stack((bottom[ok],top[ok]))


def merge(rows):
    result = []
    for l,h in sorted(rows,key=lambda pair:(pair[0],pair[1])):
        l,h = float(l),float(h)
        require(l<=h+EPS,'Nonempty projection')
        if not result or l>result[-1][1]+EPS:
            result.append([l,max(h,l)])
        else:
            result[-1][1] = max(result[-1][1],h)
    return result


def intersect(a1,a2):
    return merge([(max(l,v),min(h,w)) for l,h in a1 for v,w in a2 if max(l,v)<=min(h,w)+EPS])


def decreasing(unions):
    """Two directional elimination algorithms on ordered unions, no coefficient fit."""
    top = np.inf
    for seq in unions:
        possible = [min(top,h) for l,h in seq if l<=top+EPS]
        if not possible:
            break
        top = max(possible)
    else:
        top = None
    low = -np.inf
    for seq in reversed(unions):
        possible = [max(low,l) for l,h in seq if h>=low-EPS]
        if not possible:
            break
        low = min(possible)
    else:
        low = None
    require((low is None)==(top is None),'Upper and lower feasibility recursions')
    return top is None


def screen(shifts,ratio):
    """x_i <= x_j requires d_i >= d_j. Ties require identical corrections."""
    dates = list(shifts)
    grouped = {}
    for d in dates:
        x = ratio[d]
        grouped[x] = shifts[d] if x not in grouped else intersect(grouped[x],shifts[d])
    same = sum(not z for z in shifts.values())
    fits = decreasing([grouped[k] for k in sorted(grouped)])
    answer = dict(n=len(dates),empty=same,union=fits,distinct=len(grouped))
    if same:
        return dict(**answer,hull=False,violation=None,sign=None,cross=None,pair=None)
    l = {d:v[0][0] for d,v in shifts.items()}
    h = {d:v[-1][1] for d,v in shifts.items()}
    pairs = [(i,j) for i in dates for j in dates if i!=j and ratio[i]<=ratio[j]]
    bad = [(i,j) for i,j in pairs if h[i]<l[j]-EPS]
    sign = [(i,j) for i,j in pairs if h[i]<-EPS and l[j]>EPS]
    cross = sum((i in DAYS[:8])!=(j in DAYS[:8]) for i,j in sign)
    gap,i,j = max([(0.,'', ''),*((l[j]-h[i],i,j) for i,j in pairs)])
    # Minimal common expansion on intervals (two moving endpoints per pair).
    width = .5*gap
    def relaxed(amount):
        lower = -np.inf
        for key in sorted(grouped,reverse=True):
            tied = [d for d in dates if ratio[d]==key]
            lower = max(lower,max(l[d] for d in tied)-amount)
            if min(h[d] for d in tied)+amount<lower-EPS:
                return False
        return True
    require(relaxed(width) and (width<=EPS or not relaxed(width-EPS))
            and (not fits or not bad),'Exact hull certificate')
    return dict(**answer,hull=not bad,violation=width,sign=len(sign),cross=cross,pair=[i,j])


def marked(levels,day,mark):
    prev = clock.strip.src.src.shift(day,-1)
    row = levels[prev]
    require(row['month']==prev and row['day'][:7]==prev and prev<day and
            row['legs'][1]['code']==levels[day]['legs'][0]['code'],'Same expiry across months')
    legs = []
    for j in (0,1):
        price,err = clock.select_quote(row,j,mark)
        require(not err and price>0.,'Eligible nominal entry')
        legs.append(Fraction(str(price)))
    return legs[1]/legs[0]


def edition(lab,ed):
    prop.verify(read(prop.PUBLIC))
    levels = clock.actual_forward_quotes(lab,ed)['levels']['10']
    trees,obs = a.prev.archive(lab,ed)
    bank = a.read_paths(lab,ed,trees)
    prices = {kind:{d:marked(levels,d,kind) for d in DAYS} for kind in MARKS}
    shifts = {k:{} for k in CATEGORIES}
    for d in DAYS:
        m = np.vstack(list(bank[d].values()))
        for label in a.KINDS:
            lo,hi,_ = a.limits(obs[d],label)
            shifts[label][d] = merge(intervals(m,lo,hi))
        shifts['intersection'][d] = intersect(shifts['center'][d],shifts['alternate'][d])
    audit = dict(signals={m:{d:str(r) for d,r in v.items()} for m,v in prices.items()},shifts=shifts)
    report,details = {},{}
    for label,use in shifts.items():
        report[label],details[label] = {},{}
        for group,dates in [('full',DAYS),('regular',[d for d in DAYS if int(d[-2:])>3])]:
            q = {d:use[d] for d in dates}
            details[label][group] = {m:screen(q,s) for m,s in prices.items()}
            report[label][group] = {m:{k:v for k,v in out.items() if k!='pair'}
                                    for m,out in details[label][group].items()}
    return report,dict(**audit,details=details)


def evidence(lab,publish):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private evidence')
    code = signature()
    u,v = (edition(lab,e) for e in 'AB')
    require(u==v and code==signature(),'Independent archive replay')
    for ed,z in zip('AB',(u,v),strict=True):
        dest = lab/'结构续验_20261230/库存端点'/f'carry{ed}.json'
        if publish and not dest.exists():
            write_json(dest,z[1])
        require(read(dest)==z[1],'Keep full feasible intervals and witnesses')
    r = dict(id=976,code=code,results=u[0],private=a.SEAL(u[1]))
    return dict(r,sha=a.SEAL(r))


def verify(z):
    require(z['id']==976 and z['code']==signature() and z['sha']==a.SEAL(
        {k:v for k,v in z.items() if k!='sha'}) and len(z['private'])==64,'Signed comparison')
    for label in CATEGORIES:
        for group,n in [('full',22),('regular',16)]:
            for mark in MARKS:
                q = z['results'][label][group][mark]
                require(q['n']==n and 1<=q['distinct']<=n and 0<=q['empty']<=n and
                        (not q['union'] or q['hull']),'Ordered union bound')
                if q['empty']:
                    require(q['violation'] is None and not q['hull'],'Empty before ordering')
                else:
                    require(q['violation']>=0 and 0<=q['cross']<=q['sign']<=n*(n-1) and
                            (not q['sign'] or not q['hull']),'Order statistics')
    return [z['results'][key]['full']['close']['union'] for key in CATEGORIES]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda q:Path(q).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'No public file from a partial run')
    r = evidence(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(read(PUBLIC)==r,'Unchanged audit')
