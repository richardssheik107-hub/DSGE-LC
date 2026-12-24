"""Split the stock-month change into level shifts and a mean-of-ratios term."""
import argparse
from pathlib import Path

import numpy as np

from . import stock_months as sm
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,write_json)

DOC = ROOT/'references/lc_evidence_stock_scale_20261225.json'
OUT = VERIFY/'lc_evidence_stock_scale_20261225.json'
FILES = [*sm.FILES,sm.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
NAMES = ['months','stock','production','aggregation']
sb = sm.sb


def split(h,q,keep):
    require(h.shape==q.shape and h.ndim==2 and h.shape[1]==len(keep)==24
            and min(h.min(),q.min())>0.,'Period levels')
    def blocks(k):
        a,b = h[:,k],q[:,k]
        m = (a/b).mean(1)
        u,v = a.mean(1),b.mean(1)
        return np.log(np.stack([m,u,v,m*v/u],1))
    a = blocks(keep&(np.arange(24)>=14))-blocks(keep&(np.arange(24)<14))
    np.testing.assert_allclose(a[:,0],a[:,1]-a[:,2]+a[:,3],rtol=0.,atol=1.e-13)
    return a


def calendar(h,q):
    # Late are positions 14..23 and corresponding prior years are positions 2..11.
    a = np.stack([h/q,h,q],-1)
    return (a[:,14:]>a[:,2:12]).sum(1)


def reference(base,night):
    q,h = sb.observed(base,night)
    _,_,a,r,_ = sb.oscope.load(base,night)
    np.testing.assert_array_equal(a,q[0])
    h = h[:,1:-1]
    y = [a,r[:,:3].sum(1),r.sum(1)]
    obs = {}
    j = np.arange(24)
    for k,b in zip(['domestic','primary','four'],y,strict=True):
        u = b[None,:-1]
        d = np.stack([split(h,u,(j>i)|(j+2<i))[0] for i in range(-1,26)])
        obs[k] = dict(full=d[0].tolist(),low=d.min(0).tolist(),high=d.max(0).tolist(),
                      higher=calendar(h,u)[0].tolist())
    return obs


def compare(root,c,ref):
    d,s,l = c['design'],c['s'],c['label']
    rec,z,fail = sb.mc.jc.unpack(root,s,l,d,'ratio')
    require(c['archive']==rec['archive'] and len(fail)==c['failures'],'Verified')
    def take(k):
        return np.concatenate([z[k][:,t:t+26] for t in sb.STARTS[d]])
    flags = (~take('passed')).any(1)
    cases,table = [],[]
    for w in sb.PLAN['weights']:
        h = ((1.-w)*take('inv')+w*take('physical'))[:,1:-1]
        q = take('q')[:,1:-1]
        a = split(h,q,np.ones(24,bool))
        n = calendar(h,q)
        hit = (a>=np.array(ref['low']))&(a<=np.array(ref['high']))
        cases.append(dict(s=s,label=l,design=d,weight=w,n=len(q),flagged=int(flags.sum()),
                          low=a.min(0).tolist(),high=a.max(0).tolist(),
                          hits=hit.sum(0).tolist(),same=((n==ref['higher']).all(1)).sum().item()))
        ids = [(t,p) for t in sb.STARTS[d] for p in range(len(z['q']))]
        for (t,p),bad,v,r in zip(ids,flags,a,n,strict=True):
            table.append(dict(s=s,label=l,design=d,weight=w,start=t,path=p,flagged=int(bad),
                         **dict(zip(NAMES,v,strict=True)),**dict(zip(['up_'+k for k in NAMES[:3]],r,strict=True))))
    return cases,table


def validate(v):
    check_hashes(v,FILES)
    bench = sm.validate(read(sm.OUT))
    require(v['plan']==PLAN and v['names']==NAMES,'Protocol')
    for k in ['domestic','primary','four']:
        a = v['observed'][k]
        x,y,z,u = a['full']
        require(abs(x-y+z-u)<1.e-12 and all(0<=i<=10 for i in a['higher']) and
                all(l<=b<=r for l,b,r in zip(a['low'],a['full'],a['high'],strict=True)),'Identity')
    require(abs(np.exp(v['observed']['domestic']['full'][0])-bench['observed']['full'][2])<1.e-12,'282')
    for c,(b,w) in zip(v['cases'],[(r,w) for r in bench['cases'] for w in sb.PLAN['weights']],strict=True):
        require(all(c[k]==b[k] for k in ['s','label','design','n','flagged']) and c['weight']==w
                and all(0<=x<=b['n'] for x in [*c['hits'],c['same']])
                and b['min']-1.e-12<=np.exp(c['low'][0])<=np.exp(c['high'][0])<=b['max']+1.e-12,
                'Identical samples and cone')
    return v


def run(base,night,root,out):
    private_directory(out)
    obs = reference(base,night)
    cases,table = [],[]
    for c in sb.mc.rj.validate(read(sb.mc.rj.OUT))['cases']:
        a,b = compare(root,c,obs['domestic'])
        cases.extend(a)
        table.extend(b)
    v = validate(dict(plan=PLAN,names=NAMES,sha256_lf=fingerprints(FILES),observed=obs,cases=cases))
    return finish(out,v,{'shifts.csv':table})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','root','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.root,a.out)
    if a.publish:
        write_json(OUT,v)
