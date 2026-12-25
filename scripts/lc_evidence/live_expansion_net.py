"""Account for installed capital growth already inherited by each firm (#427)."""
import argparse
from pathlib import Path

import numpy as np

from . import live_plant_scale as p
from .live_paired_public import redact, blocked
from .record import (ROOT,VERIFY,read,digest,rows,months,require,check_hashes,
                     private_directory,fingerprints,write_json,finish)

DOC = ROOT/'references/lc_evidence_live_expansion_net_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*p.FILES,p.OUT,DOC,Path(__file__).resolve()]
ref,src = p.ref,p.src


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0.)


def fitted(study,version,method,dates):
    f = study/'真实校准_20261225'/('工艺'+version)/'routes.csv'
    pin = read(p.scale.PRIOR['emp_routes'])['local_sha256']['routes.csv']
    labels = months(*P['train'])
    require(labels==months(*p.P['train']) and len(labels)==16,'Original interval')
    data = [r for r in rows(f,pin) if r['month'] in labels]
    require([r['month'] for r in data]==labels,'Pre window dates')
    q,u = [np.array([[float(r[k+s]) for k in p.scale.ROUTES] for r in data]) for s in ('_t','_pct')]
    days = np.array([p.length(t) for t in labels])
    offset = np.polyfit(np.arange(len(data)),np.log(days),1)[0]
    monthly = p.slope(q,u/100.,np.ones_like(days))
    daily = p.training(study,version)
    same(monthly['monthly']-daily['monthly'],offset)
    require([r['month'] for r in dates[3:]]==months(*P['evaluation']),'Same evaluation interval')
    if method=='daily':
        return daily,np.diff(np.log([p.length(t['month']) for t in dates[2:]]))
    require(method=='monthly','Clock')
    return monthly,np.zeros(14)


def capacity(x,w):
    return x[...,6]+x[...,9:11]@w


def ratio(growth,plan,calendar,trend):
    industry = trend-growth
    intensity = plan*np.exp(-calendar-industry)
    same(np.log(intensity)+calendar+industry,np.log(plan))
    same(growth+industry,trend)
    return intensity,industry


def capital(t,x,u,after):
    m = t.m
    old = t.allocation(x[None],u)
    states = m.successors(x[None],old)[0]
    y = capacity(states,m.p.ramp_weights)
    require(len(y)==16 and min(y)>0.,'Installed capacity for all shocks')
    same(y,np.repeat(capacity(after,m.p.ramp_weights),16))
    start = capacity(x,m.p.ramp_weights)
    earlier,_ = p.scale.allocations(m,x[None],u)
    same(earlier[3][0],m.usable*start)
    return float(np.log(y[0]/start)),old


def ledger(now,new,d,b,t):
    vals = p.adjusted(ref.panel.objective(now,new)[0],d,b)
    gap,bad = p.balance(now,new,d,b,t.m.p.inventory_survival)
    actual = new[0].copy()
    actual[1:3] *= np.exp([d+b,b])
    same(vals,ref.panel.objective(now,actual[None])[0])
    return [*vals,gap,int(bad)]

def simulate(study,version,folder,index,method,solve):
    prior = p.validate(read(p.OUT))
    dates,signals,issues = ref.prepare(study,version)
    rate,days = fitted(study,version,method,dates)
    initial = next(a for a in prior['runs'] if a['index']==index and a['mapping']=='expansion')
    home = study/'实据校核_20261225'
    control = rows(home/('尺度验证'+version)/f'expansion{index}'/'pairs.csv',
                   initial['local_sha256']['pairs.csv'])
    t,base,groups,_ = src.build(study,index,version)
    tag = '427_'+method+'_'+digest(DOC,True)+'_'+digest(__file__,True)
    data,records = [],[]
    for i,tape in enumerate(groups['both']):
        t.s = t.center.copy()
        v,key,chain = base,t.origin,''
        for k,j in enumerate(tape):
            last,decision = t.s.copy(),v[0]
            chain += str(j)
            v,attempt = src.step(t,v,base,int(j),home/'联合约束A'/f'c{index}',index,chain,key,False)
            require(v is not None,'Same archived trajectory')
            key = attempt[-1]['artifact']
            if k<2:
                continue
            month = k-2
            raw = control[i*14+month]
            x = t.s.copy()
            growth,z = capital(t,last,decision,x)
            now = ref.panel.actual(z)
            orig = ref.panel.actual(t.allocation(x[None],v[0]))
            same(x[4],now[0,1])
            require(chain==raw['prefix'] and raw['month']==dates[k+1]['month'] and
                    raw['issue']==issues[month]['forecast'],'Same date and history')
            a = ref.panel.objective(now,orig)[0]
            same(p.adjusted(a,float(raw['days']),float(raw['trend'])),
                 [float(raw['old_'+n]) for n in p.fields])
            r,b = ratio(growth,signals[month],days[month],rate['monthly'])
            try:
                t.s = ref.intervene(x,r)
                new,log = p.tree(t,folder,v,base,index,key,chain,tag,r,solve)
            finally:
                t.s = x
            records.extend(log)
            row = dict(tape=i,prefix=chain,issue=raw['issue'],month=raw['month'],quote=raw['quote'],
                       given=float(np.log(signals[month])),internal=float(np.log(x[17]/x[4])+b+days[month]),
                       installed=growth,external=b,day=days[month],success=new is not None)
            for col,outcome in [('old_',orig),('new_',new)]:
                fields = [*p.fields,'net','nonpositive']
                val = [None]*len(fields) if outcome is None else ledger(now,outcome,days[month],b,t)
                row.update({col+s:g for s,g in zip(fields,val,strict=True)})
            data.append(row)
        print('Installed',index,method,i,len(data),flush=True)
    stats = ref.panel.archive.stats.summary(records)
    stats['unique'] = len({a['prefix'] for a in data})
    return dates,rate,stats,data


def summarize(index,method,dates,rate,stats,data):
    report = ref.report(dates,stats,data,index)
    kg = np.array([r['installed'] for r in data])
    report.update(method=method,trend=rate,capital=dict(mean=float(kg.mean()),
                  rms=float(np.sqrt((kg**2).mean())),peak=float(np.max(abs(kg)))))
    for label,s in report['panels'].items():
        sub = [a for a in data if label=='full' or a['issue'][:10]<a['quote']]
        keep = [a['issue'][:10]<a['quote'] or label=='full' for a in data[:14]]
        y = ref.panel.ev.old.observed(dates,'spot','close')[keep]
        for arm,k in [('baseline','old_'),('revision','new_')]:
            b = np.array([[r[k+c] for c in ref.FIELDS[:4]] for r in sub])
            forecast = b.reshape(8,-1,4).mean(0)
            ratio = np.linalg.norm(forecast-y,axis=0)/np.linalg.norm(y,axis=0)
            same(s[arm]['relative'],ratio)
            s[arm] = {key:s[arm][key] for key in ['relative','joint']}
            gap = np.array([v[k+'net'] for v in sub])
            s[arm]['flow_rms'] = float(np.sqrt(np.mean(gap**2)))
            s[arm]['nonpositive'] = sum(v[k+'nonpositive'] for v in sub)
    return report


def validate(obj):
    check_hashes(obj,FILES)
    require([(z['index'],z['method']) for z in obj['runs']]==
            [(i,m) for i in P['cases'] for m in P['maps']],'Full set')
    for a in obj['runs']:
        s = a['stats']
        require(s['tries']>=s['unique']==112 and s['solved']==a['successful'] and
                s['checked']==1168*(s['tries']-s['exceptions']) and
                ('full' in a['panels'])==(s['solved']==112) and a['trend']['train']==16,
                'Preserve earlier restrictions')
        for k,z in a['panels'].items():
            if k=='full' and blocked(z):
                continue
            require(z['n']=={'early':13,'full':14}[k],'Calendar')
            for col in ('baseline','revision'):
                require(0<=z[col]['nonpositive']<=z['n']*8 and z[col]['flow_rms']>=0.,
                        'Physical ledger')
                same(np.linalg.norm(z[col]['relative'])/2.,z[col]['joint'])
    return obj


def join(dest):
    runs = []
    for i in P['cases']:
        for m in P['maps']:
            record = read(dest/f'{m}{i}'/'audit.json')
            check_hashes(record,FILES)
            runs.append({k:v for k,v in record.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),runs=runs))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--index',type=int,choices=P['cases'])
    parser.add_argument('--method',choices=P['maps'])
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--solve',action='store_true')
    parser.add_argument('--public',action='store_true')
    a = parser.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT) and not a.dest.resolve().is_relative_to(ROOT),
            'No experimental files in the repository')
    if a.index is not None:
        require(a.method in P['maps'],'Supply scale')
        group = a.method+str(a.index)
        private_directory(a.dest/group)
        dates,rate,stats,table = simulate(a.study,a.version,a.archive/group,a.index,a.method,a.solve)
        info = summarize(a.index,a.method,dates,rate,stats,table)
        finish(a.dest/group,dict(sha256_lf=fingerprints(FILES),**info),{'pairs.csv':table})
    else:
        r = join(a.dest)
        write_json(a.dest/'audit.json',r)
        if a.public:
            write_json(OUT,redact('expansion_net',r))
