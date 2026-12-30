"""#959. Necessary price consistency of one signal at fixed entering quotes."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_bridge_paths as prior
from .record import ROOT, VERIFY, require, fingerprints, read, write_json

REG = ROOT/'references/lc_evidence_dispatch_bridge_curve_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_bridge_curve.py']))
seal = prior.s.two.ref.canonical
B = prior.BAND
PILOT = ('2026-01','2025-10')
EPS = 1.e-12


def signature():
    spec = read(REG)
    require(spec['id']==959 and spec['band']==B==.01 and tuple(spec['pilot'])==PILOT and
            spec['dates']==dict(D=22,quote=5,carry=19) and spec['marks']==['close','settle'],
            'Original definitions')
    return seal(fingerprints(FILES))


def interval(lo,hi,u,v):
    """Find all 0<=r<=1 with r*[lo,hi] intersecting [u,v], without dividing by r."""
    if lo>hi or u>v:
        return None
    left,right = 0.,1.
    for coef,bound in ((lo,v),(-hi,-u)):
        if coef>0.:
            right = min(right,bound/coef)
        elif coef<0.:
            left = max(left,bound/coef)
        elif bound<0.:
            return None
    if left>right:
        return None
    return float(left),float(right)


def merge(rows):
    out = []
    for a,b in sorted(pair for pair in rows if pair is not None):
        if out and out[-1][1]>=a:
            out[-1][1] = max(out[-1][1],b)
        else:
            out.append([a,b])
    return out


def cover(groups):
    """Union within a date, maximal overlap across dates, endpoints count."""
    groups = [merge(g) for g in groups]
    ends = sorted({0.,1.}.union(y for g in groups for row in g for y in row))
    def count(x):
        return sum(any(a<=x<=b for a,b in g) for g in groups)
    counts = [count(x) for x in ends]
    best = max(counts)
    common = []
    if best==len(groups):
        common = merge([(x,x) for x,k in zip(ends,counts) if k==best]+[
                       (x,y) for x,y in zip(ends,ends[1:])
                       if all(any(a<=x<=y<=b for a,b in g) for g in groups)])
    return dict(eligible=sum(map(bool,groups)),maximum=best,all=common,
                zero=count(0.),one=count(1.))


def project(y,z):
    """Optimistically waive sign and any bound on the two impact coefficients."""
    require(z.ndim==2 and z.shape[1]>=6 and y.shape==(6,) and np.isfinite(z[:,:6]).all()
            and np.isfinite(y).all(),'Full observed and model quotes')
    # r1 - p - B = log(P_previous/H_previous), constant across siblings.
    e = y-z[:,:6]
    c = e[:,0]+e[:,3]
    gap = abs(e[:,4]-c)
    free = np.maximum(0.,gap-3*B)
    phys = (abs(e[:,1:3])<=B).all(1)
    raw_lo,raw_hi = e[:,4]-B,e[:,4]+B
    lo = np.maximum(raw_lo,c-2*B)
    hi = np.minimum(raw_hi,c+2*B)
    u,v = e[:,5]-B,e[:,5]+B
    require(np.all((lo<=hi)==(gap<=3*B)),'Independent fixed-entry restriction')
    def feasible(low,high):
        rows = [interval(*r) for r in zip(low,high,u,v,strict=True)]
        for x in (0.,.25,.5,.75,1.):
            near = np.maximum(x*low,u)
            far = np.minimum(x*high,v)
            direct = (low<=high)&(near<=far)
            via = np.array([r is not None and r[0]<=x<=r[1] for r in rows])
            require(np.all((via==direct)|(abs(near-far)<EPS)),'Scalar interval crosscheck')
        return rows
    both = feasible(raw_lo,raw_hi)
    priced = feasible(lo,hi)
    require(all(row is None or plain is not None and plain[0]<=row[0]+EPS and
                row[1]<=plain[1]+EPS for row,plain in zip(priced,both,strict=True)),'Nested restrictions')
    return dict(legs=merge(both),price=merge(priced),
                joint=merge(r for r,q in zip(priced,phys,strict=True) if q),
                enlarged=bool(np.any(lo<=hi)),physical=bool(np.any(phys)),
                joint_free=bool(np.any((lo<=hi)&phys)),entry=float(free.min()))


def summarize(rows):
    def part(key):
        return cover([v[key] for v in rows.values()])
    report = {key:part(key) for key in ('legs','price','joint')}
    report.update(n=len(rows),worst_entry=max(r['entry'] for r in rows.values()),
                  blocked_entry=sum(r['entry']>EPS for r in rows.values()))
    for key in ('enlarged','physical','joint_free'):
        report[key] = sum(r[key] for r in rows.values())
    return report


def edition(lab,ed):
    d,y,proof = prior.original(lab,ed)
    q,anchor = prior.s.load(lab,ed,'quote')
    signed = read(prior.PUBLIC)
    require(signed['panels']==proof and signed['quote']==anchor,'Same replay inputs')
    tables = {'D':{m:d['first'+m] for m in prior.s.DAYS},
              'carry':{prior.s.old.month(m,1):d['second'+m] for m in prior.first if m!=prior.depth},
              'quote':{m:q['first'+m] for m in prior.s.ALT}}
    report = {}
    for name,t in tables.items():
        report[name] = {}
        for mark in ('close','settle'):
            stats = {}
            for day,block in t.items():
                prem = block[:,4]-block[:,0]-block[:,3]
                require(np.max(np.ptp(prem.reshape(-1,8),axis=1))<1.e-10,'Frozen parent quote')
                stats[day] = project(y[day][mark],block)
            report[name][mark] = dict(full=summarize(stats),
                                      pilot=summarize({m:stats[m] for m in PILOT}),
                                      stress=summarize({m:stats[m] for m in PILOT[:1]}),
                                      normal=summarize({m:stats[m] for m in PILOT[1:]}))
    return report


def build(lab):
    a,b = (edition(lab,ed) for ed in 'AB')
    require(a==b,'Exact match for independent saved archives')
    res = dict(id=959,code=signature(),results=a)
    return dict(res,sha=seal(res))


def verify(r):
    require(r['id']==959 and r['code']==signature() and
            r['sha']==seal({k:v for k,v in r.items() if k!='sha'}),'Receipt')
    s = read(REG)
    for name,n in s['dates'].items():
        for mark in s['marks']:
            for tag,m in [('full',n),('pilot',2),('normal',1),('stress',1)]:
                v = r['results'][name][mark][tag]
                require(m==v['n']==v['enlarged']+v['blocked_entry'] and
                        0<=v['joint_free']<=min(v['physical'],v['enlarged']) and
                        v['joint']['eligible']<=v['joint_free'] and
                        v['price']['eligible']<=v['enlarged'],'Relaxations')
                for k in ('maximum','eligible','one','zero'):
                    require(0<=v['joint'][k]<=v['price'][k]<=v['legs'][k]<=m,'Nested outer counts')
                for key in ('legs','price','joint'):
                    a = v[key]
                    require(max(a['one'],a['zero'])<=a['maximum']<=a['eligible'] and
                            bool(a['all'])==(a['maximum']==m),'Overlap checks')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private replay required')
    out = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(out))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,out)
    if args.lab:
        require(out==read(PUBLIC),'Publication matches both archives')
