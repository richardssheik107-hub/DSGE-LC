"""Extend printed route levels only. No extrapolated capacity or contract exposure."""
import argparse
from pathlib import Path

import numpy as np

from . import route_calendar as rc, scale_cost as cost, expiry_tail as tail
from .record import (VERIFY, check_hashes, close, fingerprints, finish, measurement, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_summer_routes_20261222.json'
FILES = list(dict.fromkeys([*rc.FILES,rc.OUT,*cost.FILES,*tail.FILES,tail.OUT,Path(__file__).resolve()]))
PLAN = dict(levels=['2023-01','2025-09'],months=['2025-07','2025-08','2025-09'],
            controls=['monthly','daily'],periods=[27,32],quotes=['average','last'],
            round_t=5.,round_percent=.5,
            note='The 33 dated printed observations are retrospective. Use the matched survey '
                 'release only. No supplementary capacity image, initial vintage or causal claim.')


def summary(q,x,p,lag):
    split,_ = rc.contribution(p,q,x)
    prev,_ = rc.contribution(lag,q,x)
    leave = []
    for j in range(len(q)):
        mask = np.arange(len(q))!=j
        leave.append(rc.contribution(p[mask],q[mask],x[mask])[0])
    signs = (x>0).sum(1)
    return dict(now=split,lag=prev,opposite=int(((signs>0)&(signs<3)).sum()),
                up=int(((p>0)&(q>0)).sum()),
                counter=int(((p>0)&(q>0)&(x[:,0]>0)&(x[:,1]<0)).sum()),
                leave={k:[min(r[k] for r in leave),max(r[k] for r in leave)] for k in split})


def bounds(a,b,delta):
    require(min(a,b)>delta>=0,'Rounding')
    return [float(np.log((b-delta)/(a+delta))),float(np.log((b+delta)/(a-delta)))]


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['summer'])==PLAN['months'] and len(v['samples'])==8,'Plan')
    for r in v['summer'].values():
        close(sum(r['contribution']),r['q'],1e-10)
        require(r['rank']>=1 and len(r['contribution'])==3,'Cancellation')
    for z in v['samples'].values():
        for k in ['now','lag']:
            close(sum(z[k][i] for i in rc.ROUTES),z[k]['total'],1e-10)
        require(z['counter']<=z['up'] and z['counter']<=z['opposite'],'Directions')
    return v


def run(base,out):
    private_directory(out)
    prior = rc.validate(read(rc.OUT))
    tail.validate(read(tail.OUT))
    data = cost.panel(base)
    seq = months(*PLAN['levels'])
    tab = {r['month']:r for r in data}
    require([r['month'] for r in data if r['sc_t']]==seq,'Dates')
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核','daily_local.csv','计算结果')
    days = rc.calendar_days(seq)
    levels = np.array([[float(tab[t][k+'_t']) for k in rc.ROUTES] for t in seq])
    shares = np.array([[float(tab[t][k+'_pct']) for k in rc.ROUTES] for t in seq])
    require((shares>0).all() and (shares<=100).all(),'Utilization')
    for i,t in enumerate(seq):
        row = tab[t]
        diff = levels[i].sum()+float(row['recycle_t'])-float(row['paired_t'])
        close(diff,float(row['sum_gap_t']))
        require(diff==int(t=='2023-03'),'Declared accounting residual')
        if t>='2025-05':
            require(row['report']=='TH2603' and row['report_date']=='2026-03-12'
                    and row['book_t']==row['paired_t'],'Later survey')
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),samples={},summer={})
    rates = {}
    for rule in PLAN['quotes']:
        points = []
        for t in ['2022-12',*seq]:
            sub = sorted((r['date'],float(r['P'])) for r in daily if r['date'][:7]==t and r['P'])
            close(np.mean([x for _,x in sub]),float(tab[t]['monthly_spot']),1e-6)
            price = float(tab[t]['monthly_spot']) if rule=='average' else sub[-1][1]
            points.append(price/float(tab[t]['cpi']))
        change = np.diff(np.log(points))
        rates[rule] = change[1:]
        for basis in PLAN['controls']:
            q,x = rc.split(levels if basis=='monthly' else levels/days[:,None])
            for n in PLAN['periods']:
                r = summary(q[:n],x[:n],change[1:1+n],change[:n])
                if n==27:
                    for key in ['now','lag']:
                        known = prior['cases'][rule]['full'][basis][key]
                        for j in ['total',*rc.ROUTES]:
                            close(known[j],r[key][j],1e-10)
                v['samples'][f'{rule}_{basis}_{n}'] = r
    q,x = rc.split(levels)
    daily_q,daily_x = rc.split(levels/days[:,None])
    detail = []
    sub = (np.abs(x).sum(axis=1)-abs(q))/2
    for i,t in enumerate(seq[1:]):
        r = dict(month=t,q=q[i],daily_q=daily_q[i],offset=sub[i],**{k:z[i] for k,z in rates.items()})
        for j,k in enumerate(rc.ROUTES):
            r[k] = x[i,j]
            r['days_'+k] = daily_x[i,j]
        detail.append(r)
        if t not in PLAN['months']:
            continue
        tests = {}
        for j,k in enumerate(rc.ROUTES):
            growth = bounds(levels[i,j],levels[i+1,j],PLAN['round_t'])
            utilization = bounds(shares[i,j],shares[i+1,j],PLAN['round_percent'])
            tests[k] = dict(output=growth,utilization=utilization,
                            capacity_proxy=[growth[0]-utilization[1],growth[1]-utilization[0]])
        v['summer'][t] = dict(q=float(q[i]),daily_q=float(daily_q[i]),
                    price=float(rates['average'][i]),last=float(rates['last'][i]),
                    contribution=x[i].tolist(),daily_contribution=daily_x[i].tolist(),
                    offset=float(sub[i]),rank=1+int((sub>sub[i]).sum()),sensitivity=tests)
    return finish(out,validate(v),{'cross_section.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.base,a.out)
    if a.publish:
        write_json(OUT,v)
