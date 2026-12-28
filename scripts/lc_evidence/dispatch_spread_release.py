"""#688. Can one realization match the dispersion of the observed production plans?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_draw_release as draw, dispatch_spread_archive as archive,
               dispatch_spread_bulletin as bulletin, dispatch_spread_range as ranges,
               dispatch_spread_clock as clock)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_spread_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_spread_20261228.json'
FILES=list(dict.fromkeys([*draw.FILES,draw.PUBLIC,*archive.FILES,*bulletin.FILES,
                         *ranges.FILES,*clock.FILES,REG,Path(__file__).resolve()]))
f=archive.forward
GROUPS=dict(all=22,regular=18,ordered_regular=7,early=3)
ARMS=f.titles.ARMS
TIERS=('distance','direction')


def signature():
    return f.advance.hash_object(fingerprints(FILES))


def hits(x,lo,hi,distance):
    # A favorable comparison counts each of three overlapping series in its
    # own interval. It never requires incompatible roundings to coincide.
    a=np.maximum(lo,x-distance)
    b=np.minimum(hi,x+distance)
    close=a<=b
    signs=np.where(x>f.SIGN,b>f.SIGN,np.where(x< -f.SIGN,a< -f.SIGN,(a<=f.SIGN)&(b>=-f.SIGN)))
    def summary(z):
        return np.append(z.any(0),z.all(1).any()).astype(int)
    return np.stack([summary(close),summary(close&signs)])


def spread(rows,dates):
    x=np.array([r.mean() for r in rows])
    y=np.array([r.var() for r in rows])
    s=ranges.bounds(np.array([r.min() for r in rows]),np.array([r.max() for r in rows]))[1]
    c=clock.envelope(rows,dates)
    n=len(rows)
    return dict(mean_sd=float(x.std()),rms_independent=float(np.sqrt(x.var()+(1.-1./n)*y.mean())),
                rms_ceiling=float(np.sqrt(x.var()+y.mean())),max_any=s,max_calendar=min(c,s))


def panel(index,dates,actual,lo,hi,samples,distance):
    i=np.flatnonzero(index)
    t=[dates[k] for k in i]
    report={}
    for name,x in actual.items():
        offset=(x-actual['monthly'])[i]
        limits=[ranges.bounds(a,b) for a,b in zip((lo[i]+offset).T,(hi[i]+offset).T,strict=True)]
        report[name]=[dict(sd=float(r.std()),low=l,high=h)
                      for r,(l,h) in zip(x[i].T,limits,strict=True)]
    out={}
    for arm,z in samples.items():
        statistics=[spread([z[k][:,j] for k in i],t) for j in range(3)]
        hit=sum(hits(z[k],lo[k],hi[k],distance) for k in i)
        out[arm]=dict(sd=statistics,**dict(zip(TIERS,hit.tolist(),strict=True)))
    return dict(n=len(i),observed=report,panels=out)


def project(base,root):
    stamp=signature()
    spec=read(REG)
    f.verify(read(f.PUBLIC))
    draw.verify(read(draw.PUBLIC))
    truth,_=f.advance.trace.load(root)
    f.titles.joint.stock._survey(base,truth)
    flags,actual=f.observed(base,truth)
    days=f.titles.DAYS
    flags['regular']=f.bulletin.load(base.parent,'A',days)['regular']
    lo,hi=bulletin.load(base.parent,'A',days)
    for u,v in zip((lo,hi),bulletin.load(base.parent,'B',days),strict=True):
        np.testing.assert_array_equal(u,v)
    require((lo<=actual['monthly']+1.e-12).all() and (hi>=actual['monthly']-1.e-12).all(),
            'Printed values covered by publication intervals')
    dates=[draw.window(day) for day in days]
    samples=archive.gather(base,root)
    groups={name:panel(mask,dates,actual,lo,hi,samples,spec['distance']) for name,mask in flags.items()}
    body=dict(id=688,source=stamp,groups=groups)
    verify(body)
    return body


def verify(body):
    saved=read(f.PUBLIC)
    f.verify(saved)
    draw.verify(read(draw.PUBLIC))
    require(body['id']==read(REG)['id']==688 and read(REG)['distance']==.01 and
            body['source']==signature() and set(body['groups'])==set(GROUPS),'Registered dispersion test')
    for key,z in body['groups'].items():
        require(z['n']==GROUPS[key] and set(z['panels'])==set(ARMS) and
                set(z['observed'])=={'monthly','daily'},'Calendar and arm coverage')
        for p,items in z['observed'].items():
            require(len(items)==3 and all(0.<=s['low']<=s['sd']+1.e-12 and
                                         s['sd']<=s['high']+1.e-12 for s in items),'Rounding range')
            if key in saved['panels']:
                f.same(np.array([s['sd'] for s in items]),np.array(saved['panels'][key][p]['sd']))
        for arm,p in z['panels'].items():
            d,h=[np.array(p[t]) for t in TIERS]
            require(d.shape==h.shape==(4,) and np.all((0<=h)&(h<=d)&(d<=z['n'])) and
                    not any(v[3]>min(v[:3]) for v in (d,h)),'Common branch and marginal counts')
            require(len(p['sd'])==3,'Three series')
            for j,s in enumerate(p['sd']):
                require(0<=s['mean_sd']<=s['rms_independent']+1.e-12 and
                        s['rms_independent']<=s['rms_ceiling']+1.e-12 and
                        max(s['rms_independent']-1.e-12,s['max_calendar'])<=s['max_any'] and
                        0<=s['max_calendar'] and np.isfinite(list(s.values())).all(),
                        'Attainable extrema and expectation bounds')
                if key in saved['panels']:
                    f.same(s['mean_sd'],saved['panels'][key][arm]['sd'][j])
    return f.advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
