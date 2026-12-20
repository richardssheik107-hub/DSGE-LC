"""Across-history accounting. All entries use the same within-path centering.

Mask coefficients are odd/even parts of an entire signed innovation history;
they are NOT the current-month innovations in conditional_channels.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import history_pairs as experiment
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,
                     private_directory,read,require,rows,write_json,close)

ref = experiment.forks.ref
OUT = VERIFY/'lc_evidence_history_components_20261220.json'
FILES = [*experiment.FILES,ref.OUT,Path(__file__).resolve()]
KEYS = ['output','own','toll','capacity','utilization','planned','revision','execution']
PLAN = dict(source=experiment.PLAN,windows=experiment.PLAN['windows'],sample=[4,8,16],
            order=['even','demand','material','demand_material','investment','demand_investment',
                   'material_investment','all'],identities=KEYS,
            note='Within-path time centering before any mask projections. Group means '
                 'include all components invariant to the three flips. Collateral signs are '
                 'common to a bundle. Each independent unit includes all eight masks.')


def transform(masks):
    x = np.asarray(masks)
    require(x.shape==(8,4) and np.all(abs(x)==1) and np.all(x[:,3]==1),'Treatment masks')
    w = np.stack([np.prod(x[:,[j for j in range(3) if i&(1<<j)]],axis=1) for i in range(8)])
    require(np.array_equal(w@w.T,8*np.eye(8)),'Mask basis')
    return w


def parts(x,y,den):
    # x,y have axis order (independent history, mask, date)
    require(x.shape==y.shape and x.shape[1]==8 and den>0,'Exposure')
    w = transform(PLAN['source']['masks'])
    def coef(v):
        return np.matmul(w,v-v.mean(2,keepdims=True))/8
    a,b = coef(x),coef(y)
    z = np.mean(a*b,axis=(0,2))/den
    total = np.mean((x-x.mean(2,keepdims=True))*(y-y.mean(2,keepdims=True)))/den
    close(z.sum(),total,1.e-11)
    return dict(total=float(total),**dict(zip(PLAN['order'],z.tolist(),strict=True)))


def changes(z,lo,hi):
    now = slice(lo,hi)
    lag = slice(lo-1,hi-1)
    older = slice(lo-2,hi-2)
    def diff(k):
        return np.log(z[k][:,:,now]/z[k][:,:,lag])
    p,q = diff('spot'),diff('q')
    l = np.log(z['spot'][:,:,lag]/z['spot'][:,:,older])
    old = z['q'][:,:,lag]
    dq = z['q'][:,:,now]-old
    multiplier = np.divide(np.log1p(dq/old),dq,out=1./old,where=dq!=0.)
    base = np.log(z['planned'][:,:,lag]/old)
    revised = np.log(z['revision'][:,:,now]/old) if 'revision' in z else base
    v = dict(output=q,capacity=diff('capacity'),utilization=q-diff('capacity'),
             planned=base,revision=revised-base,execution=q-revised)
    for k in ['own','toll']:
        v[k] = multiplier*(z[k][:,:,now]-z[k][:,:,lag])
    if 'active' in z:
        v.update(run=diff('active')-v['capacity'],intensity=q-diff('active'))
    for keys in [('own','toll'),('capacity','utilization'),('planned','revision','execution')]:
        require(abs(sum(v[k] for k in keys)-q).max()<1.e-12,'Changes')
    return p,l,v


def account(z,lo,hi):
    p,l,v = changes(z,lo,hi)
    def sd(x):
        return float(np.sqrt(np.mean((x-x.mean(2,keepdims=True))**2)))
    q = v['output']
    result = dict(price_ratio=sd(p)/sd(q),capacity_ratio=sd(v['capacity'])/sd(q),
                  serial=parts(p,l,sd(q)**2))
    for tag,x in [('current',p),('lag',l)]:
        r = {k:parts(x,y,sd(x)*sd(q)) for k,y in v.items()}
        for col in ['total',*PLAN['order']]:
            for keys in [('own','toll'),('capacity','utilization'),('planned','revision','execution')]:
                close(r['output'][col],sum(r[k][col] for k in keys),1.e-10)
            if 'run' in r:
                close(r['utilization'][col],r['run'][col]+r['intensity'][col],1.e-10)
        result[tag] = r
    return result


def block(header,name,folder,i):
    entry = header['blocks'][i]
    stat = entry['summary']
    data = rows(folder/f'bundle{i:02}.csv',entry['sha256'])
    tape = np.array(header['tapes'][i])
    require(len(data)==stat['attempted'] and stat['requested']==tape.size==552,'Counts')
    fields = ['spot','q','own','toll','planned','capacity','physical','inv','client','earmarked']
    if name!='R26':
        fields.append('active')
    if name=='R116':
        fields.append('revision')
    z = {k:np.full(tape.shape,np.nan) for k in fields}
    eps = np.array(header['eps'])
    valid = 0
    bridge = 0.
    for r in data:
        j,t = int(r['path']),int(r['t'])
        require(0<=j<8 and 0<=t<69 and int(r['sign'])==tape[j,t] and
                r['tag']=='history' and np.isnan(z['spot'][j,t]),'IDs')
        for k in z:
            z[k][j,t] = float(r[k])
        if r['valid']=='True':
            raw = json.loads(r['raw'])
            close(max(map(abs,raw.values())),float(r['peak']),1.e-14)
            require(float(r['peak'])<=1.e-8 and float(r['floor'])>0 and
                    abs(float(r['settlement']))<=1.e-12,'False positive')
            valid += 1
        else:
            require(r['error'] or float(r['peak'])>1.e-8 or float(r['floor'])<=0 or
                    abs(float(r['settlement']))>1.e-12,'False negative')
    require(valid==stat['passed'],'Archive count')
    if valid!=tape.size:
        return None,stat
    require(all(np.all(q>0) for q in z.values()),'Missing or invalid observation')
    rho = np.asarray(header['rho'])
    scales = np.asarray(header['scales'])
    base = np.asarray(header['base'])
    shock = np.tile(base[:4],(len(tape),1))
    for t in range(69):
        shock = (rho*shock if t else shock)+eps[tape[:,t]]*scales
        if not t:
            shocks = np.empty((*tape.shape,4))
        shocks[:,t] = shock
    for r in data:
        j,t = int(r['path']),int(r['t'])
        x = np.array(json.loads(r['state']))
        if t:
            prev = np.array([z['q'][j,t-1],z['planned'][j,t-1],z['inv'][j,t-1]])
            bridge = max(bridge,float(abs(x[[4,17,18]]-prev).max()))
        else:
            bridge = max(bridge,float(abs(x[4:]-base[4:]).max()))
        bridge = max(bridge,float(abs(x[:4]-shocks[j,t]).max()))
    require(bridge<1.e-11 and abs(z['q']-z['own']-z['toll']).max()<1.e-12
            and abs(z['physical']-z['inv']-z['client']-z['earmarked']).max()<1.e-12,'Accounting')
    return z,dict(peak=stat['peak'],floor=stat['minimum_slack'],bridge=bridge,
                  settlement=stat['settlement'],passed=valid,requested=tape.size)

def gather(e,name,anchor,table):
    folder = e/('消息历史'+name)
    v = read(folder/'audit.json')
    check_hashes(v,experiment.FILES)
    require(v['plan']==experiment.PLAN and v['model']==name and
            v['policy']==anchor['policy'] and [r['id'] for r in v['blocks']]==list(range(16))
            and experiment.tapes(v['eps']).tolist()==v['tapes'],'Design')
    groups = [block(v,name,folder,i) for i in range(16)]
    complete = all(z is not None for z,r in groups)
    data = dict(complete=complete,records=[r for z,r in groups],archive=digest(folder/'audit.json'),
                policy=v['policy'])
    if not complete:
        return data
    z = {k:np.stack([a[k] for a,r in groups]) for k in groups[0][0]}
    stats = {}
    for key,window in zip(['national','three'],PLAN['windows'],strict=True):
        totals = account(z,*window)
        slices,early = [],[]
        for k in range(len(groups)):
            s = account({i:v[k:k+1] for i,v in z.items()},*window)
            slices.append(s['current']['output'])
            table.append(dict(model=name,calendar=key,bundle=k,**slices[-1]))
        for n in PLAN['sample']:
            early.append(account({i:v[:n] for i,v in z.items()},*window)['current']['output'])
        totals['prefix'] = early
        totals['distribution'] = {}
        for k in ['total','demand','investment','material']:
            a = np.array([s[k] for s in slices])
            totals['distribution'][k] = dict(above=int(sum(a>0)),low=float(min(a)),high=float(max(a)),
                                              mean=float(a.mean()),mc_se_mean=float(a.std(ddof=1)/4))
        stats[key] = totals
    return dict(**data,windows=stats)


def validate(v):
    check_hashes(v,FILES)
    old = ref.validate(read(ref.OUT))
    require(v['plan']==PLAN and list(v['cases'])==experiment.PLAN['models'],'Scope')
    for name,r in v['cases'].items():
        require(len(r['records'])==16 and r['policy']==old['cases'][name]['policy'] and
                r['complete']==('windows' in r)==all(t['passed']==t['requested']==552 for t in r['records']),
                'Samples')
        if not r['complete']:
            continue
        for s in r['windows'].values():
            for tag in ['current','lag']:
                for key,x in s[tag].items():
                    close(x['total'],sum(x[k] for k in PLAN['order']),1.e-10)
            require(s['prefix'][-1]==s['current']['output'],'Convergence records')
    return v


def run(e,out):
    private_directory(out)
    old = ref.validate(read(ref.OUT))
    table = []
    cases = {name:gather(e,name,old['cases'][name],table) for name in experiment.PLAN['models']}
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))
    return finish(out,v,{'effects.csv':table} if table else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
