"""Can independently measured downstream use and futures prices share an inventory path?"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import joint_market as market, feed_window as feed
from .feed_window_solve import _lp
from .record import (HERE,VERIFY,close,check_hashes,private_directory,read,
                     require,fingerprints,finish,months)

SCOPE = HERE/'joint_feed_scope.json'
PLAN = read(SCOPE)
OUT = VERIFY/'lc_evidence_joint_feed_20261219.json'
FILES = list(dict.fromkeys([*feed.FILES,*market.FILES,SCOPE,Path(__file__).resolve()]))


def trace(q,m,d,w,u,a,r):
    """At each step maximize surviving uncommitted stock plus already-fed next inputs."""
    out = []
    inv = u[0]
    prior = w[0]
    for j in range(len(q)):
        resource = q[j]+r*m[j]+a*inv+prior
        next_load = w[j+1] if j+1<len(d) else 0.
        spare = resource-d[j]
        work = min(next_load,max(0.,spare))
        end = min(u[j+1],max(0.,spare-work))
        out.append(dict(open_t=inv,preloaded_t=prior,available_t=resource,
                        required_t=d[j],extra_t=m[j]*r,wip_t=work,end_t=end,
                        slack_t=spare-work-end))
        if spare < -1.e-6:
            return j,out
        inv,prior=end,work
    return None,out


def bound(q,m,d,w,u,a):
    """Bracket monotone reachability independently of the LP, in physical tonnes."""
    n=len(q)
    require(len(u)==n+1 and len(w)==len(m)==len(d)==n and n>=1 and
            min(q)>=0 and min(u)>=0 and min(m)>0 and min(w)>=0 and
            np.min(d-w)>=0 and 0<a<=1 and np.isfinite(np.r_[q,m,d,w,u]).all(),'Invalid ledger')
    def ok(r):
        available = a*u[0]+w[0]
        for k in range(n):
            b = q[k]+m[k]*r+available-d[k]
            if b<0:
                return False
            take = min(b,w[k+1]) if k+1<n else 0.
            available = take+a*min(b-take,u[k+1])
        return True
    zero,_ = trace(q,m,d,w,u,a,0.)
    if ok(0.):
        return 0.,zero
    lo,hi=0.,float(max(d/m))+1.
    for _ in range(52):
        r=(lo+hi)/2
        if ok(r):
            hi=r
        else:
            lo=r
    require(hi-lo<1.e-11 and ok(hi) and not ok(lo),'Bracketing')
    return hi,zero


def direct(q,m,d,w,u,a):
    # Independent optimization. Each month's separate stock, prior feed and one multiplier.
    n=len(q)
    eye=np.eye(n)
    opening=np.eye(n,n+1)
    volume=max(d)
    matrix=np.column_stack([(np.eye(n,n+1,1)-a*opening)*u,
                            (np.eye(n,n,1)-eye)*w,-m])/volume
    x,gap,dual=_lp(np.eye(1,2*n+2,2*n+1)[0],matrix,(q-d)/volume)
    return float(x[-1]),float(gap),np.flatnonzero(-dual>1.e-7).tolist()


def solve(q,m,d,w,u,a):
    f,j=bound(q,m,d,w,u,a)
    g,gap,indices=direct(q,m,d,w,u,a)
    close(f,g,PLAN['tolerance'])
    fail,tape=trace(q,m,d,w,u,a,f)
    require(fail is None and len(tape)==len(d),'Witness feasibility')
    for k,x in enumerate(tape):
        close(x['available_t'],x['required_t']+x['wip_t']+x['end_t']+x['slack_t'])
        if k:
            close(x['open_t'],tape[k-1]['end_t'])
            close(x['preloaded_t'],tape[k-1]['wip_t'])
    return dict(bound=float(f),first=j,lp=float(g),gap=gap,bind=indices),tape


def inputs(base):
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    ledger,inputs=feed.previous.inputs(base)
    rates,net,_,_=feed._design(home,ledger,inputs)
    market_panel=market.quotes(home,feed.previous.feed.mat.ledger(home))
    labels=[r['month'] for r in ledger]
    require(labels[1:]==months(PLAN['from'],PLAN['to']) and all(
        labels[1:]==list(v) for v in market_panel.values()),'Common window')
    days=np.array([feed._days(t) for t in labels[1:]])
    targets={}
    for key in PLAN['intensity']:
        d=rates[key].sum(axis=1)
        target={name:x for name,x,_ in feed.limits(rates[key],days)}
        targets[key]=(d,dict(just=d*0,one=d,typical=target['typical']))
    return labels,ledger,targets,net,market_panel


DIMS=('intensity','production','trade','timing','stock','survival')
PRICE=('dates','bond')


def screen(quotes,a,b,labels):
    barriers=[0.]
    for t in labels[1:]:
        x=quotes[t]
        barriers.append(0. if x['Fmax'] is None else market.cut(x['P'],x['Fmax'],a,b))
    return np.array(barriers)


def compute(base):
    labels,ledger,targets,net,prices=inputs(base)
    records,lines,results,checks=[],[],[],[]
    tol=PLAN['tolerance']
    for i,key in enumerate(product(*(PLAN[k] for k in DIMS))):
        fixed=dict(zip(DIMS,key))
        intensity,prod,trade,timing,stock,a=key
        d,windows=targets[intensity]
        w=windows[timing]
        q=np.array([r[prod] for r in ledger[1:]])
        m=net[trade]
        u=np.array([r['previous_'+('stock' if stock=='total' else stock)+'_t'] for r in ledger])
        cache={}
        def assess(pins):
            idx=tuple(np.flatnonzero(pins).tolist())
            if idx not in cache:
                cap=np.where(pins,0.,u)
                z,path=solve(q,m,d,w,cap,a)
                ident=len(checks)+1
                for t,x in enumerate(path,1):
                    lines.append(dict(ident=ident,t=labels[t],output=q[t-1],net=m[t-1],
                                      cap=cap[t],**x))
                checks.append(dict(ident=ident,case=i,forced='|'.join(labels[j] for j in idx),
                    multiplier=z['bound'],lp=z['lp'],gap=z['gap'],
                    binding='|'.join(labels[1+j] for j in z['bind']),
                    first='' if z['first'] is None else labels[1+z['first']]))
                cache[idx]=checks[-1]
            return cache[idx]
        free=assess(np.zeros_like(u,dtype=bool))['multiplier']
        none=assess(np.ones_like(u,dtype=bool))['multiplier']
        require(free<=none+tol,'Zero stock nesting')
        for day,b in product(*(PLAN[k] for k in PRICE)):
            barriers=screen(prices[day],a,b,labels)
            spec=dict(**fixed,dates=day,bond=b)
            known=sum(r['Fmax'] is not None for r in prices[day].values())
            previous=none
            release=None
            for e in sorted({*PLAN['bp'],*barriers.tolist()}):
                p=barriers>e
                z=assess(p)
                value=z['multiplier']
                require(free<=value+tol and value<=previous+tol,'Error set nesting')
                previous=value
                if release is None and value<=tol:
                    release=e
                records.append(dict(**spec,bp=e,reported=e in PLAN['bp'],quotes=known,
                     zeros=int(p.sum()),free=free,none=none,restricted=value,
                     price_increment=max(0.,value-free),closed=value<=tol,with_trade=value<=1+tol,
                     ledger=z['ident'],first=z['first']))
            close(previous,free)
            results.append(dict(**spec,free=free,none=none,release_bp=release))
    def primary(r):
        return all(r[k]==v for k,v in PLAN['primary'].items())
    main=[r for r in records if primary(r) and r['reported']]
    context=[r for r in results if primary(r)]
    sensitivity=[]
    for w in PLAN['timing']:
        for e in PLAN['bp']:
            grid=[r for r in records if r['timing']==w and r['bp']==e]
            sensitivity.append(dict(timing=w,bp=e,n=len(grid),
                free_ok=sum(r['free']<=tol for r in grid),restricted_ok=sum(r['closed'] for r in grid),
                newly_binding=sum(r['free']<=tol and not r['closed'] for r in grid),
                adds=sum(r['price_increment']>tol for r in grid),
                trade_ok=sum(r['with_trade'] for r in grid),
                minimum=min(r['restricted'] for r in grid),maximum=max(r['restricted'] for r in grid)))
    info=dict(primary=main,release=context,counts=sensitivity,
        n=len(records),variants=len(results),problems=len(checks),
        lp_max=max(abs(x['multiplier']-x['lp']) for x in checks),
        dual_max=max(x['gap'] for x in checks),months=len(labels)-1,
        noncircular_use=True,retrospective=True)
    return info,{'grid.csv':records,'certificates.csv':checks,'witness.csv':lines,
                 'release.csv':results,'counts.csv':sensitivity}


def validate(info):
    check_hashes(info,FILES)
    m=info['summary']
    expected=int(np.prod([len(PLAN[k]) for k in DIMS+PRICE]))
    require(m['variants']==expected and m['months']==26 and m['n']>=expected*len(PLAN['bp'])
            and len(m['primary'])==2*len(PLAN['bp']) and m['lp_max']<PLAN['tolerance']
            and m['dual_max']<PLAN['tolerance'],'Coverage and replication')
    for row in m['counts']:
        require(row['n']==expected//3 and row['newly_binding']==row['free_ok']-row['restricted_ok']
                and row['trade_ok']>=row['restricted_ok'],'Monotone conditions')
    return m


def run(base,out):
    dst=private_directory(out)
    hashes=fingerprints(FILES)
    m,t=compute(base)
    info=dict(summary=m,sha256_lf=hashes,scope=PLAN)
    validate(info)
    return finish(dst,info,t)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    require(bool(args.base)==bool(args.out),'Use --base with --out')
    audit=run(args.base,args.out) if args.base else read(OUT)
    print(validate(audit)['counts'])
