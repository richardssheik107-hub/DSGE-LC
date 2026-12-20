"""Price, output and closing inventory on common dated windows.

Always take level differences before centering. The change in physical
inventory is allocated to goods by inventory title using its log mean.
Compare signs and shape only. No attribution of market months to shocks.
"""
import argparse
from pathlib import Path

import numpy as np

from . import stock_bridge as stock
from .record import (VERIFY,check_hashes,close,fingerprints,finish,measurement,months,
                     private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_stock_comovement_20261220.json'
FILES = [*stock.FILES,stock.OUT,Path(__file__).resolve()]
cond = stock.market.cond
PLAN = dict(panels={'weekly_last':27,'weekly_nearest':27,'monthly':17,'renamed':8,
                    'common_last':17,'common_nearest':17},
            quotes=[0,1],policies=['R26','O114','R116'],paths=32,first='2020-01',end='2025-09',
            measures=['pq','ps','qs','sd_ratio','p_rise','p_rise_draw','same'],
            note='Ex post common dates. Actual physical survey levels, monthly production, '
                 'CPI-deflated quote; simulated plant stock free plus both types of committed goods. '
                 'Printed output, no imputed ownership by survey. No inference from sign counts.')


def center(x):
    return x-np.mean(x,axis=1,keepdims=True)


def scores(dp,dq,ds):
    require(dp.shape==dq.shape==ds.shape and dp.ndim==2 and dp.shape[1]>=2
            and np.isfinite([dp,dq,ds]).all(),'Growth')
    p,q,s = map(center,(dp,dq,ds))
    a,b,c = (np.linalg.norm(x) for x in [p,q,s])
    require(min(a,b,c)>0,'Degenerate')
    return dict(pq=float(np.sum(p*q)/(a*b)),ps=float(np.sum(p*s)/(a*c)),
                qs=float(np.sum(q*s)/(b*c)),sd_ratio=float(c/b),
                p_rise=int((dp>0).sum()),p_rise_draw=int(((dp>0)&(ds<0)).sum()),
                same=int(((dp*dq)>0).sum()))


def growth(*levels):
    x = np.stack(levels)
    require(x.ndim==3 and np.isfinite(x).all() and x.min()>0,'Positive levels')
    return np.diff(np.log(x),axis=2)


def market(price,quantity,total):
    data = growth(*[a[None] for a in (price,quantity,total)])
    full = scores(*data)
    n = data.shape[2]
    leave = [scores(*np.delete(data,j,axis=2)) for j in range(n)]
    full['sensitivity'] = {k:[min(t[k] for t in leave),max(t[k] for t in leave)]
                           for k in ['pq','ps','qs','sd_ratio']}
    return full


def contributions(p,s,plant,free):
    # Multiply changes in free and assigned goods by inverse log mean.
    d = np.diff(plant,axis=1)
    multiplier = np.divide(s,d,out=1./plant[:,1:],where=d!=0.)
    change = np.diff(free,axis=1)*multiplier
    held = np.diff(plant-free,axis=1)*multiplier
    require(np.max(abs(change+held-s))<1.e-12 and np.all(plant>free),'Inventory bridge')
    den = np.linalg.norm(center(p))*np.linalg.norm(center(s))
    return [float(np.sum(center(x)*center(p))/den) for x in (change,held)]


def model(paths,idx,empirical):
    vals = [paths[k][:,idx] for k in ['spot','q','physical','inv']]
    p,q,s = growth(*vals[:3])
    overall = scores(p,q,s)
    overall['contribution'] = contributions(p,s,*vals[2:])
    close(sum(overall['contribution']),overall['ps'],1.e-11)
    individuals = [scores(x[None],y[None],z[None]) for x,y,z in zip(p,q,s,strict=True)]
    overall['individual'] = {k:[min(t[k] for t in individuals),max(t[k] for t in individuals)]
                             for k in ['pq','ps','qs','sd_ratio']}
    overall['joint_signs'] = sum(t['pq']>0 and t['ps']<0 for t in individuals)
    overall['relative'] = [sum(t['ps']<=m['ps'] for t in individuals) for m in empirical]
    return overall


def simulated(e):
    archive = cond.ref.validate(read(cond.ref.OUT))['cases']
    values = {}
    for name,folder in zip(PLAN['policies'],cond.ARCHIVE,strict=True):
        history = cond.read_archive(e/folder,archive[name])
        values[name] = {k:np.array([[history[j,t][k] for t in range(69)] for j in range(32)])
                        for k in ['spot','q','physical','inv']}
    return values


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==list(PLAN['panels']),'Scope')
    for name,n in PLAN['panels'].items():
        entry = v['results'][name]
        require(len(entry['observed'])==2 and list(entry['models'])==PLAN['policies']
                and len(months(entry['first'],entry['last']))==n and entry['last']==PLAN['end'],
                'Timelines')
        for reps,entries in [(1,entry['observed']),(32,entry['models'].values())]:
            for row in entries:
                require(0<=row['p_rise_draw']<=row['p_rise']<=reps*(n-1) and
                        0<=row['same']<=reps*(n-1) and 0<row['sd_ratio']<np.inf and
                        max(abs(row[k]) for k in ['pq','ps','qs'])<=1+1.e-12,'Indicators')
                band = row['sensitivity' if reps==1 else 'individual']
                for k in ['pq','ps','qs','sd_ratio']:
                    l,h = band[k]
                    require(np.isfinite([l,h]).all() and l<=h and
                            (l>0 if k=='sd_ratio' else max(abs(l),abs(h))<=1+1.e-12),'Ranges')
                if reps==32:
                    close(sum(row['contribution']),row['ps'],1.e-11)
                    require(0<=row['joint_signs']<=32 and len(row['relative'])==2 and
                            all(0<=a<=32 for a in row['relative']),'History counts')
        for key in ['qs','sd_ratio']:
            close(entry['observed'][0][key],entry['observed'][1][key])
    for k in ['common_last','common_nearest']:
        common = v['results'][k]
        ref = v['results']['monthly']
        require(common['first']==ref['first'],'Common calendar')
        for name in PLAN['policies']:
            for key in PLAN['measures']:
                close(common['models'][name][key],ref['models'][name][key])
    return v


def run(base,e,out):
    private_directory(out)
    stock.validate(read(stock.OUT))
    la = stock.market.scales.ray.w.la
    data = la.o.routes.setup.po.sp.sc.panel(base)
    month = {r['month']:r for r in data}
    require(list(month)==months('2022-11',PLAN['end']),'Market dates')
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核','daily_local.csv','计算结果')
    seq = months(PLAN['first'],PLAN['end'])
    models = simulated(e)
    panels = {k:(d,q,s) for k,d,q,_,s in stock.surveys.panels(base,e/'库存口径/正式')}
    for a,b in [('weekly_last','common_last'),('weekly_nearest','common_nearest')]:
        d,q,s = panels[a]
        panels[b] = (d[-17:],q[-17:],s[-17:])
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,results={})
    detail = []
    for name,(dates,q,s) in panels.items():
        idx = [seq.index(t) for t in dates]
        require(np.all(np.diff(idx)==1) and len(dates)==PLAN['panels'][name],'Continuity')
        real = []
        for rule in PLAN['quotes']:
            price = []
            for t in dates:
                value = float(np.mean([p for _,p in la.pc.windows(daily,t,rule)]))
                if rule==0:
                    close(value,float(month[t]['monthly_spot']),1.e-6)
                price.append(value/float(month[t]['cpi']))
            price = np.array(price)
            real.append(market(price,q,s))
            p,y,z = np.diff(np.log([price,q,s]))
            detail.extend(dict(panel=name,rule=rule,month=t,price=p[i],output=y[i],stock=z[i])
                          for i,t in enumerate(dates[1:]))
        candidates = {a:model(x,idx,real) for a,x in models.items()}
        v['results'][name] = dict(first=dates[0],last=dates[-1],observed=real,models=candidates)
        print(name,[(round(r['pq'],3),round(r['ps'],3),round(r['qs'],3),round(r['sd_ratio'],2))
                    for r in [*real,*candidates.values()]],flush=True)
    return finish(out,validate(v),{'changes.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
