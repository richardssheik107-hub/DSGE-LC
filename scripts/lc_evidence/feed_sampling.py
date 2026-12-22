"""Check the empirical sign, then ask how much finite histories can differ from expected products."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import feed_book as fb
from .record import (VERIFY,check_hashes,close,fingerprints,finish,months,private_directory,
                     read,require,write_json)

ff,fr,qa = fb.ff,fb.fr,fb.qa
OUT = VERIFY/'lc_evidence_feed_sampling_20261223.json'
FILES = list(dict.fromkeys([*fb.FILES,fb.OUT,Path(qa.bridge.__file__).resolve(),Path(__file__).resolve()]))
PLAN = dict(sample=fb.PLAN,dates=months('2024-05','2025-08'),days=list(range(1,11)),
            sources=fb.PLAN['measurements'],price='CPI-deflated',output=['tonnes','per_day'],
            omissions=['full','change','level'],seeds=[202612235601,202612235602],
            draws=32768,block=512,ages=[0,6,68],epsilon=1.e-10,
            design='Extended window. Minimum book portfolio. Four active iid sign innovations. '
                   'Hold variance proportions fixed. No observed prices are fed into the simulation. '
                   'Per-path measurement choices are intentionally optimistic upper counts.')


def scalar(p,q,s):
    def center(x):
        return x-x.mean(axis=-1,keepdims=True)
    p,q,s = map(center,[p,q,s])
    p2 = np.sum(p*p,axis=-1)
    require(np.all(p2>0),'Nonconstant price')
    return np.stack([np.sum(q*s,axis=-1)/p2,np.sum((q+.5*p)*s,axis=-1)/p2],axis=-1)


def masks(n):
    all_dates = np.arange(n)
    yield 'full',all_dates
    for i in range(n):
        yield 'change',all_dates[all_dates!=i]
    for i in range(1,n):
        yield 'level',all_dates[(all_dates!=i-1)&(all_dates!=i)]


def observe(base,ref):
    br = qa.bridge
    price,_,physical = br.load(base,base/'排产时点_20261220/库存口径/正式',br.tp.validate(read(br.tp.OUT)))
    p = np.diff(price[5:21],axis=0).T
    q,_,s,m = physical
    days = np.diff(np.log([monthrange(*map(int,d.split('-')))[1] for d in PLAN['dates']]))
    require(p.shape==(10,15) and q.shape==s.shape==m.shape==(15,),'Calendar')
    result = {}
    logs = []
    for source,x in zip(PLAN['sources'],[s,m],strict=True):
        result[source] = {}
        for flow,y in zip(PLAN['output'],[q,q-days],strict=True):
            observed = result[source][flow] = {}
            for family in PLAN['omissions']:
                k = np.array([scalar(p[:,use],y[use],x[use]) for tag,use in masks(len(y)) if family==tag])
                if flow=='tonnes' and family=='full':
                    close(abs(k[0,-1]-ref[source]).max(),0.,1.e-11)
                observed[family] = {}
                for sample,t in [('ten',k.reshape(-1,2)),('tenth',k[:,-1])]:
                    record = observed[family][sample] = dict(n=len(t),below=np.sum(t<0,axis=0).tolist(),
                                                              lo=t.min(0).tolist(),hi=t.max(0).tolist())
                    for j,label in enumerate(['quantity','combination']):
                        logs.append(dict(survey=source,volume=flow,mask=family,panel=sample,item=label,
                                         n=len(t),negative=record['below'][j],lo=record['lo'][j],hi=record['hi'][j]))
    return result,logs


def responses(v):
    names = fb.candidates(v,0.)
    require(len(names)==1,'Unique compatible design')
    key = names[0]
    rec = v['cases'][key]
    h = rec['windows']['extended']['all']['routes']['exact']
    x = np.array([h['x'].get(str(j),0.) for j in range(len(ff.TYPES))])
    g = np.array(read(fr.OUT)['cases'][key]['windows']['extended']['moments'])
    active = np.flatnonzero(x)
    require(len(active)==4,'Sparse witness')
    a = fr.fa.Access(*fr.CASES[key])
    _,y = fr.solve(a,fr.derivatives(a),fr.forcing())
    sd = np.sqrt(x[active]/x.sum()/g[active,0])
    ix = np.array([j if j<3 else j+1 for j in active])
    def part(z):
        return z[:,ix]*sd
    label = dict(fb.components(a,y))
    # All normalized linear responses; the common amplitude cancels in ratios.
    data = [part(y[:,:,j]) for j in (0,1,2,4)]+[part(label[j]) for j in
            ('free','locked','client_1','seller_1')]
    return dict(key=key,news=[ff.TYPES[j] for j in active],exposure=h['value']),np.stack(data,axis=-1)


def kernel(data):
    # Only innovations through the last observation, inclusive, can affect the tables.
    age = np.arange(68)[:,None]-np.arange(68)
    K = np.where((age>=0)[:,:,None,None],data[age],0.)
    return K.transpose(1,2,0,3).reshape(68*data.shape[1],68,data.shape[2])


def projected(paths):
    lo,hi = qa.PERIODS['extended']
    x = paths[:,lo:hi]
    dx = x-paths[:,lo-1:hi-1]
    p,q,stock = [dx[:,:,i] for i in range(3)]
    report = [dx[:,:,j] for j in (4,5)]+[paths[:,lo-1:hi-1,j]-paths[:,lo-2:hi-2,j] for j in (4,5)]
    for length in range(1,hi+1):
        for j in (6,7):
            u = x[:,:,j].copy()
            start = max(lo,length)
            u[:,start-lo:] -= paths[:,start-length:hi-length,j]
            report.append(u/length)
    observed = scalar(p,q,stock)
    h = scalar(p[:,None],q[:,None],np.stack(report,axis=1))
    return observed,h,scalar(p,p,q)[:,0],scalar(p,p,x[:,:,3]-x[:,:,0])[:,0]


def hull(points,goal,tol):
    """Membership in a 2D convex hull with a free origin. Every trial has its own weights."""
    a = np.concatenate([points,np.zeros((len(points),1,2))],axis=1)-goal
    angles = np.sort(np.arctan2(a[:,:,1],a[:,:,0]),axis=1)
    widest = np.maximum(np.diff(angles).max(1),angles[:,0]+2.*np.pi-angles[:,-1])
    return (widest<=np.pi+tol)|(np.linalg.norm(a,axis=2).min(1)<=tol)


def draw(seed,K,thresholds):
    rng = np.random.default_rng(seed)
    batch = PLAN['block']
    outputs = []
    for j in range(PLAN['draws']//batch):
        signs = 2.*rng.integers(0,2,(batch,len(K)),dtype=np.int8)-1.
        paths = (signs@K.reshape(len(K),-1)).reshape(batch,68,-1)
        phys,h,pq,pb = projected(paths)
        check = dict(phys_neg_q=phys[:,0]<0,phys_neg_mix=phys[:,1]<0,
                     phys_below_week=phys[:,1]<=thresholds[0,1],phys_below_month=phys[:,1]<=thresholds[1,1],
                     pq=pq>0,pb=pb>0)
        for z in PLAN['ages']:
            part = h[:,:4+2*z,:]
            w,m = [hull(part,u,PLAN['epsilon']) for u in thresholds]
            check.update({name+'_'+str(z):v for name,v in dict(weekly=w,monthly=m,both=w&m,
                           with_signs=w&m&(pq>0)&(pb>0),negative=(part[:,:,0].min(1)<0)).items()})
        outputs.append({k:int(np.sum(u)) for k,u in check.items()})
    return {k:sum(x[k] for x in outputs) for k in outputs[0]}


def validate(v):
    check_hashes(v,FILES)
    check_hashes(read(fb.OUT),fb.FILES)
    require(v['plan']==PLAN and list(v['counts'])==list(map(str,PLAN['seeds'])) and
            PLAN['draws']%PLAN['block']==0,'Design')
    for c in v['counts'].values():
        require(all(0<=x<=PLAN['draws'] for x in c.values()),'Counts')
        for i in PLAN['ages']:
            require(c[f'with_signs_{i}']<=c[f'both_{i}']<=min(c[f'weekly_{i}'],c[f'monthly_{i}']),
                    'Simultaneous feasibility')
        for tag in ('weekly','monthly','both','negative','with_signs'):
            require(min(np.diff([c[f'{tag}_{i}'] for i in PLAN['ages']]))>=0,'Nested sets')
    for k,s in v['diagnostic'].items():
        for flow,records in s.items():
            for group,n in zip(PLAN['omissions'],[1,15,14],strict=True):
                for size,N in [('ten',n*10),('tenth',n)]:
                    a = records[group][size]
                    require(a['n']==N and all(0<=j<=N for j in a['below']),'Calendar count')
            if flow=='tonnes':
                a = records['full']['tenth']
                for j in ['lo','hi']:
                    close(abs(np.array(a[j])-read(fb.OUT)['target'][k]).max(),0.,1.e-11)
    return v


def run(base,out):
    private_directory(out)
    ref = read(fb.OUT)['target']
    witness,data = responses(read(ff.OUT))
    diagnostic,log = observe(base,ref)
    obj = dict(plan=PLAN,witness=witness,diagnostic=diagnostic,counts={},sha256_lf=fingerprints(FILES))
    K = kernel(data)
    for seed in PLAN['seeds']:
        obj['counts'][str(seed)] = draw(seed,K,np.array([ref[k] for k in PLAN['sources']]))
        print(seed,obj['counts'][str(seed)],flush=True)
    return finish(out,validate(obj),{'survey.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.out)
    if args.publish:
        write_json(OUT,result)
