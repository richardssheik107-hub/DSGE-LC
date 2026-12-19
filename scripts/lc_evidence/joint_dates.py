"""Backward physical requirements and exposure to alternative observed quote bounds."""
import argparse
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np

from . import joint_feed as joint
from .record import (HERE,VERIFY,check_hashes,digest,finish,fingerprints,
                     private_directory,read,require,rows)

SCOPE=HERE/'joint_dates_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_joint_dates_20261219.json'
FILES=[*joint.FILES,joint.OUT,SCOPE,Path(__file__).resolve()]
market=joint.market
TOL=joint.PLAN['tolerance']


def backwards(q,m,d,w,a,r):
    """Return separate lower stocks and early feed that jointly attain them if stocks fit."""
    n=len(q)
    stock=np.zeros(n+1)
    work=np.zeros(n+1)
    for i in range(n-1,-1,-1):
        need=max(0.,d[i]+stock[i+1]+work[i+1]-q[i]-m[i]*r)
        work[i]=min(need,w[i])
        stock[i]=(need-work[i])/a
    balance=q+m*r+a*stock[:-1]+work[:-1]-d-work[1:]-stock[1:]
    require(min(balance)>-1e-6 and np.all(work[:-1]<=w),'Backward month')
    return stock,work,balance


def envelope(x,spot,bars,days):
    if x['Fmax'] is None:
        return []
    base=x['Fmax']/x['P']
    eligible=days[:days.index(x['day'])+1]
    pair={x['lo'],x['hi']}
    result=[dict(depth=1,method='benchmark',ratio=base,n=1,offset=0)]
    prior=base
    for depth in PLAN['windows']:
        series=[]
        for k in eligible[-depth:]:
            side=[bars.get((k,s)) for s in pair]
            if not all(r and r['settlement_flag']=='in_range' and
                       float(r['volume'])>0 and r['expiry_rule_proxy']>k for r in side):
                continue
            high=max(float(r['high_price']) for r in side)
            require(high>=max(float(r['close_price']) for r in side) and spot[k]>0,'High and spot')
            series.append((k,high,spot[k]))
        require(series and series[-1][0]==x['day'],'Missing endpoint')
        same=max(h/p for _,h,p in series)
        split=max(h for _,h,p in series)/min(p for _,h,p in series)
        require(prior<=same+1e-12 and same<=split+1e-12,'Nested envelopes')
        prior=same
        gap=(date.fromisoformat(x['day'])-date.fromisoformat(series[0][0])).days
        for kind,z in [('joint_high',same),('split_high',split)]:
            result.append(dict(depth=depth,method=kind,ratio=z,n=len(series),offset=gap))
    return result


def prices(base,dates):
    home=base/'第一阶段_产业依据与方程检验/研究复核'
    q=market.carry.gfex(home,'market.csv')
    bars={(r['trade_date'],r['contract']):r for r in q}
    spot={r['date']:float(r['P']) for r in market.measurement(home,'daily_local.csv','计算结果') if r['P']}
    days=sorted(set(spot)&{r['trade_date'] for r in q})
    require(len(bars)==len(q),'Duplicates')
    pairs={}
    report=[]
    for mode,group in dates.items():
        for t,x in group.items():
            levels=envelope(x,spot,bars,days)
            for r in levels:
                pair=(mode,r['method'],r['depth'])
                pairs.setdefault(pair,{})[t]=r['ratio']
                report.append(dict(month=t,dates=mode,day=x['day'],survey=x['survey'],
                                   status=x['status'],**r))
            if not levels:
                report.append(dict(month=t,dates=mode,day=x['day'],survey=x['survey'],
                     status=x['status'],depth=0,method='missing',ratio=None,n=0,offset=0))
    return pairs,report


def read_parent(folder):
    parent=read(joint.OUT)
    joint.validate(parent)
    require(read(folder/'audit.json')==parent,'Verified joint ledger required')
    cert=rows(folder/'certificates.csv',parent['local_sha256']['certificates.csv'])
    records={}
    for row in cert:
        records.setdefault(int(row['case']),[]).append(row)
    return records


def compute(base,folder):
    parent=read_parent(folder)
    labels,ledger,targets,net,market_data=joint.inputs(base)
    quotes,coverage=prices(base,market_data)
    required,results,confirm=[],[],[]
    worst=0.
    for i,key in enumerate(product(*(joint.PLAN[k] for k in joint.DIMS))):
        fixed=dict(zip(joint.DIMS,key))
        intensity,prod,trade,timing,stock,a=key
        d,windows=targets[intensity]
        w=windows[timing]
        q=np.array([r[prod] for r in ledger[1:]])
        m=net[trade]
        u=np.array([r['previous_'+('stock' if stock=='total' else stock)+'_t'] for r in ledger])
        for r in parent[i]:
            factor=float(r['multiplier'])
            cap=np.where(np.isin(labels,r['forced'].split('|')),0.,u)
            z=backwards(q,m,d,w,a,factor)[0]
            dist=float(max(z-cap))
            worst=max(worst,dist)
            require(dist<1e-5,'Understated multiplier')
            if factor>1.e-7:
                gap=float(max(backwards(q,m,d,w,a,factor-1.e-7)[0]-cap))
                require(gap>1.e-6,'Overstated multiplier')
            else:
                gap=None
            confirm.append(dict(ledger=r['ident'],gap=dist,below=gap))
        z,work,surplus=backwards(q,m,d,w,a,0.)
        for j,t in enumerate(labels):
            required.append(dict(**fixed,t=t,cap=u[j],minimum=z[j],work=work[j],
                                 surplus=surplus[j-1] if j else None))
        for (mode,name,depth),ratios in quotes.items():
            for b in joint.PLAN['bond']:
                limits=np.array([market.cut(1.,ratios[t],a,b) if t in ratios else 0. for t in labels])
                needed=z>1e-6
                force=limits>0.
                active=np.flatnonzero(needed & force)
                restricted=float(joint.bound(q,m,d,w,np.where(force,0.,u),a)[0])
                cut=max(limits[needed],default=0.)
                open_ok=bool(max(z-u)<=1e-6)
                require((not len(active) and open_ok)==(restricted<=TOL),'Necessary stock test')
                results.append(dict(**fixed,dates=mode,bond=b,method=name,depth=depth,
                    quotes=len(ratios),free_ok=open_ok,pass_closed=restricted<=TOL,
                    zeros=int(force.sum()),trigger='|'.join(labels[j] for j in active),
                    pivotal='|'.join(labels[j] for j in active if limits[j]==cut),
                    release_bp=float(cut) if open_ok else None,multiplier=restricted))
    def primary(r):
        return all(r[k]==v for k,v in joint.PLAN['primary'].items())
    main=[r for r in results if primary(r)]
    observed=[r for r in joint.validate(read(joint.OUT))['primary'] if r['bp']==0]
    for x in observed:
        ref=next(r for r in main if r['intensity']==x['intensity'] and r['method']=='benchmark')
        require(abs(ref['multiplier']-x['restricted'])<TOL,'Parent result')
        release=next(r for r in read(joint.OUT)['summary']['release'] if r['intensity']==x['intensity'])
        require(abs(ref['release_bp']-release['release_bp'])<TOL,'Critical threshold')
    counts=[]
    for method,depth in sorted(set((r['method'],r['depth']) for r in main)):
        y=[r for r in results if r['method']==method and r['depth']==depth and r['timing']=='typical']
        counts.append(dict(method=method,depth=depth,n=len(y),free=sum(r['free_ok'] for r in y),
            closed=sum(r['pass_closed'] for r in y),trade=sum(r['multiplier']<=1+TOL for r in y)))
    same={k:sum(x['day']==x['survey'] for x in v.values()) for k,v in market_data.items()}
    m=dict(checked=len(confirm),worst_t=worst,records=len(results),primary=main,counts=counts,
           survey_date_matches=same,bounds_are_conditional=True)
    return m,{'checked.csv':confirm,'minimum.csv':required,'quotes.csv':coverage,'endpoints.csv':results}


def validate(info):
    check_hashes(info,FILES)
    z=info['summary']
    m=joint.validate(read(joint.OUT))
    require(z['checked']==m['problems'] and z['worst_t']<1.e-5 and z['records']==9*m['variants']
            and len(z['primary'])==18 and len(z['counts'])==9,'Reverse audit coverage')
    for r in z['counts']:
        require(r['free']>=r['closed'] and r['n']==128,'Nesting')
    return z


def run(base,folder,out):
    dst=private_directory(out)
    sig=fingerprints(FILES)
    m,tab=compute(base,folder)
    rec=dict(sha256_lf=sig,summary=m,scope=PLAN)
    validate(rec)
    return finish(dst,rec,tab)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['base','ledger','out']:
        parser.add_argument('--'+n,type=Path)
    args=parser.parse_args()
    require(bool(args.base)==bool(args.ledger)==bool(args.out),'Use all three arguments')
    audit=run(args.base,args.ledger,args.out) if args.base else read(OUT)
    print(validate(audit)['counts'])
