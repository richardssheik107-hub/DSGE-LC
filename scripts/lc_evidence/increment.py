"""Measure the incremental price/output discrepancy, allowing shocks to change variance every month."""
import argparse
import calendar
from pathlib import Path

import numpy as np

from . import queued_availability as qa, window_risk as wr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

SPEC = VERIFY/'lc_evidence_increment_scope_20261223.json'
OUT = VERIFY/'lc_evidence_increment_20261223.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([*qa.FILES,qa.OUT,*wr.FILES,wr.OUT,SPEC,Path(__file__).resolve()]))
COEF = PLAN['price_loading']
OFFSET = PLAN['previous_budget']
LOWER = PLAN['comparison']
FIELDS = ['prior','price','quantity','cross','transformed','ratio']


def decompose(x):
    """Orthogonal projections into the first eleven, last four, and between-period means."""
    require(x.shape[-1]==15 and np.isfinite(x).all(),'Same calendar')
    a,b = x[...,:11],x[...,11:]
    m,n = a.mean(-1,keepdims=True),b.mean(-1,keepdims=True)
    return a-m,np.concatenate([b-n,(n-m)*np.sqrt(44./15.)],axis=-1)


def ss(x):
    return np.sum((x-x.mean(-1,keepdims=True))**2,axis=-1)


def product(x,y):
    return np.sum(x*y,axis=-1)


def ledger(p,q):
    a,k = decompose(p)
    b,h = decompose(q)
    sp,sq,pp,qq,pq = product(a,a),product(b,b),product(k,k),product(h,h),product(k,h)
    charge = product(h-COEF*k,h-COEF*k)+OFFSET*sp
    require(np.allclose(sp+pp,ss(p),atol=1.e-18,rtol=1.e-12)
            and np.allclose(sq+qq,ss(q),atol=1.e-18,rtol=1.e-12)
            and np.allclose(charge,qq+COEF**2*pp-2.*COEF*pq+OFFSET*sp,
                            atol=1.e-18,rtol=1.e-12),'Cross-products')
    return sp,pp,qq,pq,charge


def detail(p,q):
    sp,pp,qq,pq,charge = ledger(p,q)
    require(pp>0. and qq>0.,'Nonconstant')
    return dict(previous_over_extra=float(sp/pp),scale=float(np.sqrt(qq/pp)),
                slope=float(pq/pp),association=float(pq/np.sqrt(pp*qq)),
                ratio=float(charge/pp),fraction_p=float(pp/ss(p)),fraction_q=float(qq/ss(q)))


def observed(base):
    price,_,physical = qa.bridge.load(base,base/'排产时点_20261220/库存口径/正式',
                                       qa.bridge.tp.validate(read(qa.bridge.tp.OUT)))
    p = np.diff(price[5:21],axis=0).T
    dates = months('2024-05','2025-08')
    days = np.array([calendar.monthrange(*map(int,t.split('-')))[1] for t in dates])
    q = physical[0]
    reference = read(qa.OUT)['sessions']
    for key,n in zip(['short','extended'],[11,15],strict=True):
        target = np.array(reference[key]['common_last'])
        for i,x in enumerate(p[:,:n]):
            close(ss(q[:n])/ss(x),target[i,qa.Q],1.e-11)
            close(product(q[:n]-q[:n].mean(),x-x.mean())/ss(x),target[i,qa.PQ],1.e-11)
    return {k:[detail(x,y) for x in p] for k,y in
            [('calendar',q),('equal_days',q-np.diff(np.log(days)))]}


def columns(a):
    p,q = a[:,:,0,:],a[:,:,1,:]
    sp,pp,qq,pq,charge = ledger(p,q)
    ratio = np.divide(charge,pp,out=np.full_like(pp,np.inf),where=pp>0.)
    margin = charge-LOWER*pp
    # Verify with extended precision on the level differences via subtraction of sums.
    x,y = p.astype(np.longdouble),q.astype(np.longdouble)
    d = y-COEF*x
    alt = ss(d)-ss(d[...,:11])+OFFSET*ss(x[...,:11])-LOWER*(ss(x)-ss(x[...,:11]))
    error = float(np.max(abs(alt-margin)))
    require(margin.min()>=0. and error<1.e-14 and np.all(charge[pp==0.]>=0.),
            'Every calendar column, including zero responses')
    result = {}
    for group,start,end in [('all',0,69),('early',0,64),('new',64,69)]:
        i,j = np.unravel_index(np.argmin(ratio[start:end]),ratio[start:end].shape)
        i += start
        vals = [float(z[i,j]) for z in (sp,pp,qq,pq,charge,ratio)]
        result[group] = dict(index=int(i),type=qa.am.SHOCKS[j],
                             certificate=dict(zip(FIELDS,vals,strict=True)))
    return dict(n=int(pp.size),nonzero=int(np.sum(pp>0.)),error=error,minimum=result)


def paired(a,seed,n,limits):
    """New independent simulations. Same three laws as section 139 but only price and output."""
    weights = [np.ascontiguousarray(a[:,s,:2,:].reshape(-1,30)) for s in [slice(0,3),slice(3,None)]]
    samples = {k:[] for k in wr.LAW}
    for x,y in wr.tape(seed,n,PLAN['chunk']):
        v = x.reshape(len(x),-1)@weights[0]
        z = wr.equipment(y)
        for j,k in enumerate(wr.LAW):
            u = v if not j else v+z[j-1].reshape(len(y),-1)@weights[1]
            p,q = u.reshape(-1,2,15).transpose(1,0,2)
            sp,pp,qq,pq,charge = ledger(p,q)
            require(np.all(pp>0.),'Degenerate simulated history')
            samples[k].append(np.column_stack([sp,pp,qq,pq,charge]))
    report = {}
    for k,rows in samples.items():
        z = np.vstack(rows)
        ratio = z[:,4]/z[:,1]
        report[k] = dict(below=[int(np.sum(ratio<=x)) for x in limits],
                         totals=z.sum(0).tolist(),bands=np.quantile(ratio,[.025,.5,.975]).tolist())
    return report


def run(base,folder,out):
    private_directory(out)
    qa.verify_columns(qa.validate(read(qa.OUT)),folder)
    data = observed(base)
    limits = [LOWER]+[x['ratio'] for x in data['calendar']]
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),market=data,cases={})
    rows = []
    with np.load(folder/'columns.npz',allow_pickle=False) as z:
        for key in z.files:
            a = wr.exposure(z[key])
            r = result['cases'][key] = columns(a)
            r['samples'] = [paired(a,seed,PLAN['n'],limits) for seed in PLAN['seeds']]
            for j,s in enumerate(r['samples']):
                for law,v in s.items():
                    rows.append(dict(case=key,batch=j,law=law,
                                     **{f'count{i}':y for i,y in enumerate(v['below'])}))
            print(key,flush=True)
    return finish(out,validate(result),{'counts.csv':rows})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and set(PLAN['seeds']).isdisjoint(wr.PLAN['seeds'])
            and len(set(PLAN['seeds']))==2 and list(v['cases'])==[k+f for k in qa.KEYS for f in qa.path.FAMILIES]
            and list(v['market'])==['calendar','equal_days'],'Design')
    for series in v['market'].values():
        require(len(series)==10,'All prices')
        for r in series:
            close(r['ratio'],r['scale']**2+COEF**2-2*COEF*r['slope']+OFFSET*r['previous_over_extra'],1.e-11)
            close(1./r['fraction_p'],1.+r['previous_over_extra'],1.e-12)
            close(r['slope'],r['scale']*r['association'],1.e-12)
            require(abs(r['association'])<=1. and 0.<r['fraction_q']<1.,'Data')
    for item in v['cases'].values():
        require(item['n']==69*51 and 0<item['nonzero']<item['n'] and
                0.<=item['error']<1.e-14 and len(item['samples'])==2,'Numbers of histories')
        m = item['minimum']
        for label,j in m.items():
            c = j['certificate']
            require(j['type'] in qa.am.SHOCKS and 0<=j['index']<=67 and c['ratio']>=LOWER
                    and c['prior']>=0. and c['price']>0.,'Lower bound')
            close(c['transformed']/c['price'],c['ratio'],1.e-11)
            close(c['transformed'],c['quantity']+COEF**2*c['price']-2*COEF*c['cross']+
                  OFFSET*c['prior'],1.e-16)
        close(m['all']['certificate']['ratio'],min(m[k]['certificate']['ratio'] for k in ('early','new')))
        for s in item['samples']:
            require(list(s)==wr.LAW,'Laws')
            for a in s.values():
                require(len(a['below'])==11 and all(0<=x<=PLAN['n'] for x in a['below'])
                        and sorted(a['bands'])==a['bands'],'Full histories')
                sp,pp,qq,pq,charge = a['totals']
                close(charge,qq+COEF**2*pp-2*COEF*pq+OFFSET*sp,1.e-10)
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('base','folder','out'):
        cli.add_argument('--'+arg,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.out is None:
        require(args.base is None and args.folder is None and not args.publish,'Need fresh directory')
        validate(read(OUT))
    else:
        r = run(args.base,args.folder,args.out)
        if args.publish:
            write_json(OUT,r)
