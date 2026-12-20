"""When inventory changes separate domestic production from hypothetical smelter dispatch."""
import argparse
from calendar import monthrange
from datetime import date
from pathlib import Path

import numpy as np

from . import calendar_routes as cr, outlook as survey
from .association_check import centered, coef
from .record import (HERE, VERIFY, check_hashes, close, doc, fingerprints, finish, intake,
                     mapped, months, private_directory, read, require, rows, write_json)

SPEC = HERE/'dispatch_proxy_scope.json'
OUT = VERIFY/'lc_evidence_delivery_gap_20261220.json'
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),HERE/'association_check.py',
                           *cr.FILES,cr.OUT,survey.OUT,HERE/'outlook.py',doc('intake')]))
PLAN = read(SPEC)
LINES = cr.ROUTES


def calendar(keys,stock,near):
    dates = list(map(date.fromisoformat,stock))
    require(dates==sorted(set(dates)), 'Stock dates')
    selected = []
    for k in keys:
        y,m = (int(a) for a in k.split('-'))
        t = date(y,m,monthrange(y,m)[1])
        d = min(dates,key=lambda x:(abs((x-t).days),x)) if near else max(x for x in dates if x<=t)
        require(abs((d-t).days)<=10,'Stale stock')
        selected.append((d.isoformat(),(d-t).days))
    require(len(set(selected))==len(keys),'Repeated stock')
    return selected


def dispatch(q,s,alpha):
    require(q.ndim==1 and q.shape==s.shape and len(q)>=3 and np.min(q)>0
            and np.min(s)>=0 and 0<alpha<=1,'Quantity')
    build = s[1:]-alpha*s[:-1]
    w = q[1:]-build
    require(w.min()>0,'Nonpositive dispatch proxy')
    change = np.diff(w)/q[1:-1]
    output = np.diff(q[1:])/q[1:-1]
    flow = np.diff(build)/q[1:-1]
    require(np.max(abs(output-flow-change))<1e-12,'Inventory identity')
    return w,change,output,flow


def assembled(data,source,stock,near,alpha):
    dates = months(*PLAN['dates'])
    select = calendar(dates,stock,near)
    q = np.array([float(data[m]['book_t']) for m in dates])
    s = np.array([float(stock[d]['smelter_t']) for d,_ in select])
    w,v,g,b = dispatch(q,s,alpha)
    out = []
    for i,m in enumerate(dates[2:]):
        month = source[m]
        close(g[i],np.expm1(float(month['book'])),1e-10)
        r = dict(month=m,prior=select[i][0],middle=select[i+1][0],end=select[i+2][0],days=select[i+2][1],
                 real=float(month['real']),book=q[i+2],balance=s[i+2],ship=w[i+1],
                 output=g[i],change=v[i],flow=b[i],net=(q[i+2]-w[i+1])/q[i+1],split=month['split']=='True',
                 plan=None,lo=None,hi=None)
        if month['low']:
            lo,hi,h = (float(month[t])/100 for t in ('low','high','forecast_half_pp'))
            r.update(plan=(lo+hi)/2,lo=lo-h,hi=hi+h)
        for k in LINES:
            r[k] = (float(data[m][k+'_t'])-float(data[dates[i+1]][k+'_t']))/q[i+1]
        r['other'] = r['output']-sum(r[k] for k in LINES)
        out.append(r)
    return out


def score(panel):
    def col(k):
        return np.array([r[k] for r in panel],float)
    x,y,z,b = [col(k) for k in ('real','output','change','flow')]
    dx = centered(x)
    norm = np.linalg.norm(dx)*np.linalg.norm(centered(y))
    require(norm>0,'Scaling')
    def comp(a):
        return float(dx@centered(a)/norm)
    stats = dict(n=len(x),output=coef(x,y),dispatch=coef(x,z),flow=comp(b),scaled=comp(z),
        fraction_bounds=sorted((comp(y),comp(z))),route={k:comp(col(k)) for k in (*LINES,'other')},
        balance_price=coef(x,col('net')),reversals=int((z*y<0).sum()))
    close(stats['output'],sum(stats['route'].values()))
    close(stats['output'],stats['scaled']+stats['flow'])
    if all(r['plan'] is not None for r in panel):
        f = col('plan')
        lo,hi = col('lo'),col('hi')
        g = y-f
        stats.update(plan=comp(f),deviation=comp(g),scaled_less_plan=comp(z-f),
            plan_bounds=survey.linear_range(dx/norm,lo,hi),inventory_deviation=coef(col('net'),g),
            plan_output=coef(f,y),plan_dispatch=coef(f,z))
    return stats


def validate(v):
    check_hashes(v,FILES)
    grid = [(n,a,k) for n in (False,True) for a in (1,.99) for k in PLAN['panels']]
    for t,(n,a,k) in zip(v['studies'],grid,strict=True):
        require((t['nearest'],t['alpha'],t['panel'])==(n,a,k) and t['n']==dict(full=26,forecast=20,strict=16)[k],
                'Panels')
        close(t['output'],t['flow']+t['scaled'])
        close(t['output'],sum(t['route'].values()))
        require(t['fraction_bounds']==sorted([t['output'],t['scaled']]) and
                t['reversals']<=t['n'] and -1<=t['dispatch']<=1,'Flow map')
        if k!='full':
            close(t['output'],t['plan']+t['deviation'])
            close(t['scaled'],t['plan']+t['scaled_less_plan'])
            require(t['plan_bounds'][0]<=t['plan']<=t['plan_bounds'][1],'Interval')
    return v


def run(base,folder,out):
    data = mapped(cr.pq.setup.po.sp.sc.panel(base),'month')
    source = mapped(rows(folder/'clock.csv',read(survey.OUT)['local_sha256']['clock.csv']),'month')
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    stock = mapped(intake(home,'lc_inventory.csv'),'date')
    studies,detail,omitted = [],[],[]
    for near in (False,True):
        for alpha in (1.,.99):
            tag = dict(nearest=near,alpha=alpha)
            r = assembled(data,source,stock,near,alpha)
            detail.extend(dict(**tag,**a) for a in r)
            for key,table in zip(PLAN['panels'],(r,[a for a in r if a['plan'] is not None],
                                                 [a for a in r if a['split']]),strict=True):
                t = score(table)
                paths = []
                fields = ['output','dispatch','scaled','flow','balance_price']
                if key!='full':
                    fields.extend(['plan','deviation','inventory_deviation'])
                for i,row in enumerate(table):
                    drop = score(table[:i]+table[i+1:])
                    paths.append(dict(**tag,panel=key,omit=row['month'],**{k:drop.get(k) for k in
                        ['output','dispatch','scaled','flow','balance_price','plan','deviation','inventory_deviation']}))
                omitted.extend(paths)
                t['leave'] = {k:[min(a[k] for a in paths),max(a[k] for a in paths)] for k in fields}
                studies.append(dict(**tag,panel=key,**t))
    rec = validate(dict(sha256_lf=fingerprints(FILES),studies=studies))
    return finish(private_directory(out),rec,{'location.csv':detail,'omit.csv':omitted})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    params = vars(cli.parse_args())
    publish = params.pop('publish')
    if any(params.values()):
        require(all(params.values()),'Local files')
        result = run(**params)
        if publish:
            write_json(OUT,result)
    else:
        require(not publish,'Full run required')
        result = validate(read(OUT))
    for r in result['studies']:
        print(r['panel'],*[round(r.get(k,0),4) for k in ('output','dispatch','scaled','flow','plan','deviation',
              'inventory_deviation','balance_price')])
