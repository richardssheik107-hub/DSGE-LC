"""#753. Can buyer carry alone connect plant exits to cathode stocks?"""
import argparse
from pathlib import Path
from warnings import catch_warnings,filterwarnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning

from . import (dispatch_pickup_rights as rights, dispatch_buyer_test as buyer,
               dispatch_settlement_rows as raw, dispatch_dated_inputs as inputs,
               dispatch_model as model)
from .record import ROOT,read,require,write_json,fingerprints


REG=ROOT/'references/lc_evidence_dispatch_buyer_carry_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*rights.FILES,rights.PUBLIC,*buyer.FILES,buyer.PUBLIC,
                          *raw.FILES,*inputs.FILES,*model.FILES,REG,Path(__file__).resolve()]))
FOCUS=('2024-11','2025-03','2025-08','2025-10','2026-03')
ref=rights.ref
EPS=1.e-9
DAYS=tuple(inputs.DAYS)


def signature():
    require(read(REG)['id']==753 and DAYS==tuple(ref.src.DAYS),'Same archived rows')
    return buyer.canonical(fingerprints(FILES))


def coefficients(x,signs):
    """Variables: two changes of gross seller stock, positive/negative parts
    of buyer pooling errors, then prior Q and the five printed survey values.
    All quantities are divided by the printed level of prior output.
    """
    n=len(x['q'])
    require(len(signs)==3 and all(v in (-1,0,1) for v in signs),'First, second and net signs')
    m,t,e1,g1,e2,g2,p,q1,s0,s1,q2,s2=np.eye(12)[:,None,:]
    v=lambda name,j: p*x[name][:,j:j+1]
    stock=v('prev_physical',0)
    lhs=[]
    net=[]
    for j,(d,q,delta,outside) in enumerate(((m,q1,s1-s0,e1-g1),(t,q2,s2-s1,e2-g2))):
        f=q-(1.-rights.A)*stock-v('picked',j)-d
        net.append(f-v('flex',j)+outside)
        stock=stock+d
        cover=v('physical',j)-v('free',j)
        lhs.extend([-f,cover-stock,v('batch',j)-q,
                    d-delta-rights.B*q,delta-d-rights.B*q])
    for sign,flow in zip(signs,[*net,sum(net)],strict=True):
        if sign:
            lhs.append(-sign*flow)
    return np.stack([np.broadcast_to(a,(n,12)) for a in lhs],axis=1)


def fit(mat,lo,hi):
    """Minimum total absolute outside contribution. Missing supply is distinct."""
    cost=np.r_[0.,0.,np.ones(4),np.zeros(6)]
    bounds=[(None,None)]*2+[(0.,None)]*4+list(zip(lo,hi,strict=True))
    y=linprog(cost,A_ub=mat,b_ub=np.zeros(len(mat)),bounds=bounds,method='highs-ds',
              options=dict(threads=1,primal_feasibility_tolerance=1.e-10,
                           dual_feasibility_tolerance=1.e-10))
    if y.status==2:
        return None
    require(y.success and np.isfinite(y.x).all() and np.max(mat@y.x)<=EPS and
            min(y.x[2:6])>=-EPS and np.all(y.x[6:]>=lo-EPS) and np.all(y.x[6:]<=hi+EPS),
            'Primal feasibility')
    a,b,c=y.ineqlin.marginals,y.lower.marginals,y.upper.marginals
    require(a.max()<=EPS and b.min()>=-EPS and c.max()<=EPS and
            max(abs(cost-mat.T@a-b-c))<=EPS and max(abs(b[:2]))<=EPS and max(abs(c[:6]))<=EPS
            and abs(lo@b[6:]+hi@c[6:]-y.fun)<=EPS,'Dual directions and duality gap')
    return max(0.,float(y.fun))


def paired(x,box,signs):
    mid,lo,hi=box
    mat=coefficients(x,signs)
    paths=[]
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for m in mat:
            v=fit(m,mid,mid)
            w=0. if v==0. else fit(m,lo,hi)
            require(v is None or (w is not None and w<=v+EPS),'Survey center inside outer interval')
            paths.append((v,w))
    def counts(q):
        available=[v[q] for v in paths if v[q] is not None]
        return dict(seller=len(available),joint=sum(b<=EPS for b in available),
                    lower=min(available,default=None))
    return dict(paths=len(paths),center=counts(0),rounded=counts(1))


def physical(study,lab):
    rights.verify(read(rights.PUBLIC))
    buyer.verify(read(buyer.PUBLIC))
    snapshots=buyer.stocks(study,buyer.registration())
    covered=buyer.latest_covered({k:buyer.windows(values,.5) for k,values in snapshots.items()})
    folder=lab/'absorption726'
    ref.verify(read(folder/'summary.json'))
    data=list(ref.src.load(folder))
    details={}
    for i in ref.src.linked.seq.pairs():
        day,r,arms=data[i]
        if day not in covered:
            details[day]=None
            continue
        version,summary=covered[day]
        x=ref.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        rights.accounts(x)
        signs=summary['signs']
        box=ref.bounds.box(r,data[i+1][1])
        row=paired(x,box,signs)
        details[day]=dict(version=version,signs=signs,**row)
        print('Screened',len(details),row['paths'],flush=True)
    require(len(details)==20,'Retain all calendar windows')
    return details


def value(t,z,future,factor):
    """Two marginal valuations in units of current flexible spending and spot."""
    m=t.m
    p=m.p
    n=len(z['spot'])
    def marginal(a):
        w=a['spot']+m.flex_k*np.maximum(0.,a['ds']-m.c0.flexible)
        rights.same(w,a['flex_price'])
        rights.same(w*a['ds'],p.alpha_s*a['pb']*a['yb'])
        require(min(a['ds'].min(),a['consumption'][:,2].min(),w.min())>0.,'Interior feasible transfer')
        return w
    now=marginal(z)
    nxt=marginal(future).reshape(n,factor)
    c=future['consumption'][:,2].reshape(n,factor)
    M=p.beta*(z['consumption'][:,2,None]/c)**p.gamma[2]
    mu=(M*nxt).mean(1)
    require(m.loss==p.inventory_survival==.99 and m.charge_store==p.storage_linear>=0. and
            m.flex_k==m.u>0. and m.pickup_r==.09375, 'Original paid-carry and dispatch coefficients')
    gains=np.column_stack((m.loss*mu-now-m.charge_store,mu-now))
    require(np.isfinite(gains).all() and np.all(gains[:,0]<=gains[:,1]),'Free lossless upper bound')
    return np.column_stack((gains,gains/z['spot'][:,None]))


def signals(base,root,edition):
    data={day:[] for day in DAYS}
    for day,k,j,t,(X,V),seal,_,key in inputs.stream(base,root,edition,0,1):
        require(len(data[day])==k==seal['pair'] and key['layer']==j and j+1<len(V)-1,'Original dynamic nodes')
        block=[]
        with model.installed(t,'both'):
            for i in (j-1,j):
                z=t.allocation(X[i],V[i])
                full,kept=raw._successors(t,X[i],z,X[i+1],V[i+1])
                wide=value(t,z,full,16)
                narrow=value(t,z,kept,8)
                rights.same(wide,narrow)
                block.append(wide)
        data[day].append(block)
    require(all(len(rows)==8 for rows in data.values()), 'All opening pairs')
    return {d:[np.concatenate(records) for records in zip(*v,strict=True)] for d,v in data.items()}


def aggregate(rows):
    sample=[item for item in rows.values() if item is not None]
    def counts(key):
        records=[v[key] for v in sample]
        return dict(seller_windows=sum(bool(z['seller']) for z in records),
                    windows=sum(bool(z['joint']) for z in records),
                    weight=float(np.mean([z['joint']/v['paths'] for z,v in zip(records,sample,strict=True)])),
                    paths=sum(z['joint'] for z in records))
    return dict(n=len(sample),paths=sum(z['paths'] for z in sample),
                missing=[d for d in rows if rows[d] is None],
                center=counts('center'),rounded=counts('rounded'),
                focus={d:None if not rows.get(d) else {k:rows[d][k] for k in ('paths','center','rounded')}
                       for d in FOCUS})


def report(sign):
    results=[]
    for j in range(2):
        allrows=[v[j] for v in sign.values()]
        vals=np.concatenate(allrows)
        def one(i):
            return dict(positive=int((vals[:,i]>1.e-8).sum()),
                        months=sum(int((v[:,i]>1.e-8).any()) for v in allrows),
                        focus_positive=sum(int((sign[d][j][:,i]>1.e-8).sum()) for d in FOCUS),
                        maximum=float(vals[:,i].max()),minimum=float(vals[:,i].min()),
                        spot_bp=float(1.e4*np.mean([v[:,i+2].mean() for v in allrows])))
        results.append(dict(n=len(vals),original=one(0),free=one(1)))
    return results

def verify(body):
    require(set(body)=={'id','source','physical','signals','private_sha'} and body['id']==753 and
            body['source']==signature() and len(body['private_sha'])==64,'Signed joint diagnostic')
    b=body['physical']
    require(set(b)=={'n','paths','missing','center','rounded','focus'} and b['n']+len(b['missing'])==20
            and set(b['focus'])==set(FOCUS) and b['focus']['2025-03'] is None
            and 0<b['paths']<=13824,'Actual overlap only')
    for mode in ('center','rounded'):
        z=b[mode]
        require(set(z)=={'seller_windows','windows','weight','paths'} and
                0<=z['windows']<=z['seller_windows']<=b['n'] and 0<=z['weight']<=1.
                and 0<=z['paths']<=b['paths'],'Coverage')
        for v in b['focus'].values():
            if v is not None:
                w=v[mode]
                require(set(v)=={'paths','center','rounded'} and v['paths'] in (512,4096)
                        and set(w)=={'seller','joint','lower'} and 0<=w['joint']<=w['seller']<=v['paths']
                        and (w['lower'] is None)==(not w['seller']) and
                        (w['lower'] is None or (0<=w['lower']<np.inf and (w['lower']<=EPS)==bool(w['joint']))),
                        'Focus feasibility and conditional minimum')
    require(all(b['center'][key]<=b['rounded'][key] for key in b['center']),'Survey nesting')
    for r,n in zip(body['signals'],(232,1856),strict=True):
        require(set(r)=={'n','original','free'} and r['n']==n,'Both dynamic dates')
        for k in ('original','free'):
            v=r[k]
            require(set(v)=={'positive','months','focus_positive','maximum','minimum','spot_bp'}
                    and 0<=v['months']<=min(22,v['positive']) and
                    0<=v['focus_positive']<=v['positive']<=n and
                    -np.inf<v['minimum']<=v['maximum']<np.inf and
                    bool(v['positive'])==(v['maximum']>1.e-8) and np.isfinite(v['spot_bp']),
                    'Local deviations only')
        require(all(r['original'][field]<=r['free'][field] for field in r['original']),'Nested marginal gains')
    return buyer.canonical(body)


def run(study,lab,edition,publish):
    code=signature()
    folder=lab/'buyer753'
    require(folder.resolve()==lab.resolve()/'buyer753' and not folder.resolve().is_relative_to(ROOT),
            'Private work area')
    folder.mkdir(exist_ok=True)
    rows=physical(study,lab)
    values=signals(study/'交付与存量_20261226',study/'交付与货权_20261227',edition)
    data=dict(physical=rows,signals={k:[r.tolist() for r in w] for k,w in values.items()})
    body=dict(id=753,source=code,physical=aggregate(rows),signals=report(values),private_sha=buyer.canonical(data))
    for name,item in [('details',data),('summary',body)]:
        file=folder/f'{name}{edition}.json'
        if not file.exists():
            write_json(file,item)
        require(read(file)==item,'Stable private audit')
        if edition=='B':
            require(read(folder/f'{name}A.json')==item,'Identical original-input editions')
    seal=verify(body)
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Public reproduction')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and
            (not a.publish or a.edition=='B'),'Private audit or aggregate check')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
