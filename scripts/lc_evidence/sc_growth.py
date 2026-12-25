"""Distinguish slow survey capacity from short-run loading, using the published denominator.

Keep each month's capacity common across both adjacent changes. Bounds are
computed on levels in log units, not by adding independent bounds on changes.
"""
import argparse
from pathlib import Path

import numpy as np

from . import route_scale as rs, recent_four as rf
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,mapped,months,private_directory,
                     read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_sc_growth_20261225.json'
PLAN = read(DOC)
CAP = VERIFY/'lc_evidence_sc_denominator_20261225.json'
OUT = VERIFY/'lc_evidence_sc_growth_20261225.json'
FILES = list(dict.fromkeys([*rs.FILES,rs.OUT,*rf.FILES,rf.OUT,CAP,DOC,Path(__file__).resolve()]))


def inputs(base,night,archive):
    rs.validate(read(rs.OUT))
    rf.validate(read(rf.OUT))
    t,_,_,r,days = rs.os.load(base,night)
    dates = months('2024-06','2026-06')
    require(dates[1:]==t,'Panel calendar')
    old,post = rf.inputs(base,night)
    quotes = {k:np.vstack([old[k],post[k]])[1:] for k in post}
    q = dict(primary=r[:,:3].sum(1),sc=r[:,0])
    for a in quotes.values():
        np.testing.assert_allclose(a[:,1],np.diff(np.log(q['primary'])),atol=1.e-12,rtol=0.)
    require(len(quotes)==20 and len(q['sc'])==25,'Panel')
    a = mapped(rows(archive/'monthly.csv',read(CAP)['local_sha256']['monthly.csv']),'month')
    caps = {}
    for k in PLAN['states']:
        for suffix in ('','_wide'):
            lo,hi = [np.array([float(a[t][k+'_'+side+suffix]) for t in dates]) for side in ('low','high')]
            # Primary centres are published; for SC use midpoint in the
            # physical unit, bounded in every comparison below.
            mid = np.array([float(a[t][k]) for t in dates]) if k=='primary' else (lo+hi)/2.
            require(np.all((lo>0.)&(lo<=mid)&(mid<=hi)),'Positive source bands')
            caps[k,suffix] = np.stack([lo,mid,hi])
    return q,days,quotes,caps


def alignment(length,lag):
    i = np.arange(max(0,lag),min(length,length+lag))
    return i,i-lag


def decompose(q,days,caps,reg,indices):
    n = len(q)
    require(days.shape==(n,) and caps.shape==(3,n) and reg.shape==indices.shape and
            np.all(indices>=0) and np.all(indices<n-1) and len(np.unique(indices))==len(indices),
            'Distinct aligned changes')
    x = reg-reg.mean()
    y = np.diff(np.log(q))[indices]
    d = np.diff(np.log(days))[indices]
    z = y-d
    scale = np.linalg.norm(x)*np.linalg.norm(y-y.mean())
    require(scale>0 and np.linalg.norm(z-z.mean())>0,'Nonconstant')
    a = np.zeros(n)
    a[indices] -= x/scale
    a[indices+1] += x/scale
    low,mid,high = np.log(caps)
    g = a@mid
    lo = a@np.where(a>=0,low,high)
    hi = a@np.where(a>=0,high,low)
    total = x@y/scale
    calendar = x@d/scale
    rate = x@(y-np.diff(mid)[indices])/scale
    np.testing.assert_allclose(total,g+rate,rtol=0.,atol=1.e-12)
    require(lo<=g+1.e-12 and hi>=g-1.e-12,'Endpoint bound')
    return np.array([total,g,rate,calendar,g-calendar,total-calendar,np.corrcoef(x,z)[0,1],
                     lo,hi,lo-calendar,hi-calendar,total-hi,total-lo])


def slow(q,days,caps):
    # Ratio of summed production = ratio of summed days times
    # capacity/day ratio times aggregate utilization ratio.
    a,b = slice(2,12),slice(14,24)
    y = q[b].sum()/q[a].sum()
    d = days[b].sum()/days[a].sum()
    g = caps[:,b].sum(1)/caps[::-1,a].sum(1)
    u = y/g[::-1]
    np.testing.assert_allclose(u*g[::-1],y,rtol=0.,atol=1.e-12)
    return dict(q=float(y),days=float(d),capacity=g.tolist(),daily=(g/d).tolist(),use=u.tolist())


def panel(q,days,caps,quotes,k,N):
    j,lag = PLAN['sources'][k]
    iy,ix = alignment(N,lag)
    out,keys = [],[]
    for key,panel in quotes.items():
        if j==2 and key!=rf.PLAN['primary']:
            continue
        for omit in [-1,*range(len(iy))]:
            keep = np.arange(len(iy))!=omit
            out.append(decompose(q,days,caps,panel[ix[keep],j],iy[keep]))
            keys.append((key,omit))
    x = np.stack(out)
    require(np.isfinite(x).all(),'Finite')
    primary = x[keys.index((rf.PLAN['primary'],-1))]
    clean = x[[not k.startswith('7_') for k,_ in keys]]
    # Worst absolute intervals across all clocks, deletions and digitization.
    def ranges(z):
        return np.column_stack([z[:,[0,7,11,3,9,5,6]].min(0),z[:,[0,8,12,3,10,5,6]].max(0)]).tolist()
    return dict(n=len(iy),combinations=len(x),primary=primary.tolist(),bounds=ranges(x),
                clean=ranges(clean)),keys,x


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==8,'All cases')
    design = [(k,s,t) for k in PLAN['states'] for s in ('','_wide') for t in PLAN['periods']]
    for u,(k,s,t) in zip(v['cases'],design,strict=True):
        require((u['route'],u['sensitivity'],u['span'])==(k,s,t)
                and list(u['panel'])==list(PLAN['sources']),'Source and clock')
        g = u['growth']
        np.testing.assert_allclose(np.multiply(g['capacity'],g['use'][::-1]),g['q'],rtol=0.,atol=1.e-12)
        for name,r in u['panel'].items():
            n = PLAN['periods'][t]-abs(PLAN['sources'][name][1])
            require(r['n']==n and r['combinations']==(n+1)*(1 if name=='lastH' else 20),'Deletes')
            x = np.asarray(r['primary'])
            a,b = np.asarray(r['bounds']),np.asarray(r['clean'])
            require(x.shape==(13,) and a.shape==b.shape==(7,2) and np.isfinite(x).all()
                    and (a[:,0]<=b[:,0]).all() and (b[:,0]<=b[:,1]).all() and (b[:,1]<=a[:,1]).all(),
                    'Intervals')
            np.testing.assert_allclose([x[0],x[0],x[5],x[0],x[0]],
                                       [x[1]+x[2],x[3]+x[5],x[4]+x[2],x[8]+x[11],x[7]+x[12]],
                                       atol=1.e-12,rtol=0.)
    return v


def run(base,night,archive,out):
    private_directory(out)
    q,days,quotes,caps = inputs(base,night,archive)
    details,cases = [],[]
    for (k,s),D in caps.items():
        for t,N in PLAN['periods'].items():
            tag = dict(route=k,sensitivity=s,span=t)
            tab = {}
            for name in PLAN['sources']:
                r,keys,x = panel(q[k],days,D,quotes,name,N)
                tab[name] = r
                for (clock,omit),a in zip(keys,x,strict=True):
                    details.append(dict(**tag,relation=name,clock=clock,omit=omit,
                                        **dict(zip(PLAN['metrics'],a,strict=True))))
            cases.append(dict(**tag,growth=slow(q[k],days,D),panel=tab))
    return finish(out,validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases)),
                  {'changes.csv':details})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','archive','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.archive,a.out)
    if a.publish:
        write_json(OUT,v)
