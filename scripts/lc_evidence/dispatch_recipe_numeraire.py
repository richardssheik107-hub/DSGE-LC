"""#927. Separate price normalization from matching the measured physical unit."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_recipe_absorption as d
from .record import ROOT, VERIFY, read, digest, fingerprints, require

REG = ROOT/'references/lc_evidence_dispatch_recipe_numeraire_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [*d.FILES,d.PUBLIC,REG,Path(__file__).resolve()]
TYPES = ('use_first','output_first','print_outer')
HOLD = ('fixed','vary')
EPS = 1.e-11
marks = d.markets


def signature():
    r = read(REG)
    d.verify(read(d.PUBLIC))
    require(r['id']==927 and r['known']==925 and r['book']==789 and r['price_band']==d.BAND and
            r['volume_half']==.5 and r['share']==d.R and r['rate']==2*d.R and
            tuple(r['quantity'])==TYPES,'Production and use normalizations')
    return marks.canonical(fingerprints(FILES))


def line(f,L,price,k,star):
    """Extend at zero by continuity. Two coefficients of the compact price scale."""
    require(np.isfinite([f,L,price,k,star]).all() and np.min(L)>0 and np.min(price)>0,
            'Finite observation mapping')
    weight = np.maximum(f,0.)**(d.B/d.A)*L**(-d.C/d.A)
    return np.column_stack((k*np.maximum(f-star,0.)*weight,price*weight))


def section(lines):
    """Intersect the two half-lines (1-t)*a + t*b <= 0 with 0 < t < 1."""
    n = len(lines[0])
    lo,hi = np.zeros(n),np.ones(n)
    for z in lines:
        require(z.shape==(n,2) and np.isfinite(z).all(),'Two homogeneous coefficients')
        a,b = z.T
        bad = ((a>=0.)&(b>=0.)) & ((a>0.)|(b>0.))
        lo[bad]=2.
        select = (a>0.)&(b<0.)
        lo[select]=np.maximum(lo[select],a[select]/(a[select]-b[select]))
        select = (b>0.)&(a<0.)
        hi[select]=np.minimum(hi[select],-a[select]/(b[select]-a[select]))
    return np.column_stack((lo,hi))


def positive(r):
    lo,hi = r.T
    return (lo<=hi) & (hi>0.) & (lo<1.)


def bounds(row,q,u0,u1,qty,logprice,mode,vary):
    L1,L2,comm,star,p1,f1,k,_,dz=row
    require(min(qty)>0 and qty[0]>qty[1] and min(u0,u1)>.5 and mode in TYPES,'Data required')
    lines = []
    for side in (-1,1):
        pickup = L2-side*comm*(d.R if vary else 0.)
        if mode=='use_first':
            f = f1
            g = (L1+f1)*(u1+side*.5)/(u0-side*.5)-pickup
        else:
            a,h = qty
            half = h if mode=='print_outer' else 0.
            f = q*(u0-side*.5)/(a+side*half)-L1
            g = q*(u1+side*.5)/(a-side*half)-pickup
        first = line(f,L1,p1,k,star)*np.exp(dz/d.A)[:,None]
        second = line(g,pickup,p1*np.exp(logprice+side*d.BAND),k,star)
        lines.append(-side*(second-first))
        require(g.min()>0. if side==1 else f.min()>0.,'Each month can have positive residual use')
    region = section(lines)
    zero = positive(region)
    unit = (region[:,0]<=.5)&(region[:,1]>=.5)
    require(np.array_equal(unit,np.logical_and.reduce([w.sum(1)<=0 for w in lines])),
            'Direct comparison at unit price')
    if zero.any():
        t = region[zero].mean(1)
        require(all(np.max((1-t)*w[zero,0]+t*w[zero,1])<=EPS for w in lines),
                'Matched interior witnesses in the linear projection')
    if mode=='use_first':
        key = 'anchor_'+('vary' if vary else 'fixed')
        pair = d.options(row,(u0,u1),logprice,d.BAND,1.)[key]
        require(np.array_equal(unit,d.gap(*pair.T)<=d.EPS),'Reproduce all #925 addresses')
    return region


def by_group(rows):
    common = d.intersection([r[positive(r)].tolist() for r in rows])
    units = [np.any((a[:,0]<=.5)&(a[:,1]>=.5)) for a in rows]
    anyscale = [np.any(positive(a)) for a in rows]
    return dict(windows=len(rows),unit=sum(map(int,units)),positive=sum(map(int,anyscale)),
                intervals=[[x/(1.-x),y/(1.-y) if y<1. else None] for x,y in common if x<1. and y>0.])


def edition(lab,ed):
    _,files = d.use.sealed(lab,d.use.plan())
    _,use,strict,_=d.use.clocks(files,ed)
    f=marks.forecast.load(lab.parent.parent,ed)
    z=f['production']
    raw={}
    for day,v in d.book.load(lab,ed):
        i=f['dates'].index(day)
        after=f['dates'][i+1]
        require(after==marks.roll.clock.strip.src.src.shift(day,1),'Dates inherited from #789')
        usage=[int(use[k]['value']) for k in (day,after)]
        price=f['actual'][i+1,0]
        qty=z['q1'][i],z['q1_half'][i]
        q=np.broadcast_to(v['Q1'][:,:,None],v['Q2'].shape).ravel()
        data=d.pair(v)
        dated=day in strict and after in strict
        part='early' if i<8 else 'late'
        region={key:{h:bounds(data,q,*usage,qty,price,key,h=='vary') for h in HOLD}
                for key in TYPES}
        for key,r in region.items():
            require(np.all(~positive(r['fixed'])|positive(r['vary'])),'Payment bracket includes D')
        for h in HOLD:
            a,b=(region[k][h] for k in TYPES[1:])
            require(np.all(~positive(a)|positive(b)),'Outer rounding contains centered production')
        raw[day] = (region,('all',part)+(('dated','dated_'+part) if dated else ()))
    table={n:{k:{h:by_group([r[k][h] for r,g in raw.values() if n in g])
                 for h in HOLD} for k in TYPES} for n in d.GROUPS}
    return table, {day:{k:{h:r[k][h].tolist() for h in HOLD} for k in TYPES} for day,(r,g) in raw.items()}


def verify(z):
    require(z['id']==927 and z['source']==signature() and len(z['private'])==64 and
            z['stamp']==marks.canonical(z['table']) and set(z['table'])==set(d.GROUPS),
            'Complete projection and private matches')
    for name,panel in z['table'].items():
        old=read(d.PUBLIC)['table']['monthly'][name]
        require(set(panel)==set(TYPES),'Original quantity scales')
        for key,r in panel.items():
            require(set(r)==set(HOLD),'Actual and variable pickup')
            for h,row in r.items():
                prior=old['anchor_'+h]
                require(row['windows']==prior['windows'] and
                        0<=row['unit']<=row['positive']<=row['windows'] and
                        (not row['intervals'] or row['positive']==row['windows']) and
                        all(lo>=0. and (hi is None or hi>=lo) for lo,hi in row['intervals']),
                        'Intersections and nested unit-scale hypotheses')
                if key=='use_first':
                    require(row['unit']==prior['possible'],'All #925 windows accounted for')


def compute(lab):
    code=signature()
    a,b=(edition(lab,e) for e in 'AB')
    require(a==b,'Full paired scale bounds')
    root=lab/'结构续验_20261230'/'独立需求'/'量尺分离'
    root.mkdir(parents=True,exist_ok=True)
    for ed,v in zip('AB',(a,b)):
        p=root/(ed+'.json')
        if not p.exists():
            marks.seal(p,v[1])
        require(read(p)==v[1],'Unchanged private record')
    return dict(id=927,source=code,private=marks.canonical(a[1]),stamp=marks.canonical(a[0]),table=a[0])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda x:Path(x).resolve())
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    z=compute(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'First verified summary')
        marks.seal(PUBLIC,z)
    require(read(PUBLIC)==z,'Signed summary')
    print(z['table']['dated'])


if __name__=='__main__':
    main()
