"""#480. Solve the original finite arrival trees at dated steel-survey inventories.
No new inventory source, collateral transfer or contract flow is inserted after the root.
"""
import argparse
from datetime import datetime
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_arrival_report as previous, live_coverage_level as level, delivery_vintage as vintage
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,mapped,months,private_directory,
                     read,require,rows,write_json)

s,check = previous.s,previous.verify
DOC = ROOT/'references/lc_evidence_delivery_book_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*previous.FILES,s.OUT,level.OUT,*vintage.FILES,vintage.OUT,
                            level.PIN['live_plan'],level.PIN['emp_market'],DOC,Path(__file__).resolve()]))
DATES = [d for d in months(*P['months']) if d!=P['exclude']]
K = P['tolerances']


def vintages(study,v):
    target = study/'数据归档_20261226'/('归档'+v)
    vintage.verify(target)
    plan = mapped(rows(study/'实据校核_20261225'/('排产'+v)/'issues.csv',
                       read(level.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    market = mapped(rows(study/'真实校准_20261225'/('市场'+v)/'monthly.csv',
                         read(level.PIN['emp_market'])['local_sha256']['monthly.csv']),'month')
    newer = mapped(rows(target/'10_surveys'/'冶炼厂月库存.csv'),'统计月')
    archive = mapped(rows(target/'calendar.csv'),'month')
    order = months('2024-06','2026-06')
    data = {}
    for d in DATES:
        i = order.index(d)
        observed = plan[d]
        j = i-2
        delayed = market[order[j]]['published'][:10]>=observed['forecast'][:10]
        require(delayed==(d=='2026-03'),'Known printed date exception')
        if delayed:
            j -= 1
        start,base = order[j:j+2]
        old,r = market[start],plan[base]
        if start in plan:
            require(plan[start]['reported']==r['prior'] and plan[start]['release']==r['forecast'],
                    'Realized production vintage')
        if start in newer:
            item = newer[start]
            require(float(item['数量吨'])==float(old['mysteel']) and item['发布时点']==old['published']
                    and float(archive[start]['supp_i_t'])==float(old['mysteel']),
                    'Same factory stocks after upgrade')
        require(max(old['published'][:10],r['forecast'][:10])<observed['forecast'][:10]
                and plan[order[i-1]]['release']==observed['forecast'],'Prior stock and volume released')
        data[d] = dict(date=d,root=base,month=start,layer=int(delayed),
                       opening=float(old['mysteel'])/float(r['prior']),
                       published=old['published'],volume_release=r['forecast'],
                       deadline=observed['forecast'],source=old['stock_url'],plan_source=r['plan_source'])
    require(DATES==level.DATES and len(data)==22,'Full calendar')
    return data


def inherited(t,cover,offset):
    """A dated end balance is fixed. The delivery book crowds out flexible stock."""
    m = t.m
    q,c = float(m.c0.q),float(m.c0.commitment)
    a = m.p.inventory_survival
    cap = float(m.ded*m.usable*m.A/m.tau/(1.-m.e+m.e/a))
    require(0<c<cap and cap<2*c and -1<=offset<=1,'Local delivery variation')
    L = c+offset*.5*(cap-c)
    protected = m.e*L/a
    free = q*cover-protected
    require(0<L<cap and free>=0. and np.isfinite(free),'Admissible initial book')
    state = t.center.copy()
    state[5] = state[19] = L
    state[18] = free
    return state


def states(t,v):
    x = [t.s[None].copy()]
    for u in v[:-1]:
        x.append(t.move(x[-1],t.allocation(x[-1],u)).reshape(-1,t.ns))
    return x


def audit(t,x,v,cover,offset):
    """Repeat the #441 checks with an independent initial custody equation."""
    m,d = t.m,len(v)-1
    origin = check.timed.center(t)
    nominal = m.c0.commitment
    expected = (m.usable*m.A*m.ded/m.tau)/(1+m.e*(1/m.loss-1))
    order = nominal*(1-offset/2)+expected*offset/2
    delivered = (1-m.late)*order+m.late*order
    wanted = origin.copy()
    wanted[[5,19]] = [order,delivered]
    wanted[18] = m.c0.q*cover-m.e*delivered/m.loss
    maximum = dict(initial=check.peak(t.s-x[0][0],wanted-t.s,
                          x[0][0,18]+m.e*x[0][0,19]/m.loss-m.c0.q*cover))
    minimum = {}
    bindings = [0,0]
    for j,(a,b) in enumerate(zip(x,v,strict=True)):
        require(a.shape==(8**j,27) and b.shape==(8**j,32),'Complete levels')
        size = 80 if j<d else 768
        for i in range(0,len(b),size):
            k = min(len(b),i+size)
            state,u = a[i:k],b[i:k]
            z,err,room,*_ = check.credit.controls(t,state,u)
            check.combine(maximum,err)
            check.combine(minimum,room,True)
            bindings[int(j==d)] += int((np.abs(check.credit.slack(m,z))<=K['raw']).sum())
            if j==d:
                check.combine(maximum,check.combined.leaf(t,state,u,z))
            else:
                sl = slice(8*i,8*k)
                err,room = check.parent(t,state,z,x[j+1][sl],v[j+1][sl],j+1==d)
                check.combine(maximum,err)
                check.combine(minimum,room,True)
    return dict(failed={k:y for k,y in maximum.items() if not y<=check.threshold(k)},
                bad={k:y for k,y in minimum.items() if not y>0.},branches=16*(8**d-1)//7,
                raw=maximum['raw'],scaled=maximum['scaled'],peak=max(maximum.values()),
                initial=maximum['initial'],minimum=min(minimum.values()),bindings=bindings)


def inventory_anchor(t):
    m = t.m
    return float((m.c0.inventory+m.c0.commitment*m.e/m.loss)/m.c0.q)


def construct(study,v,ix,mode,d):
    require(ix in P['timings'] and mode in P['positions'] and d in P['depths'],'Frozen design')
    anchor = previous.validate(read(s.OUT))
    t = s.system(study,ix,mode,v)
    path = s.folder(study/'实据校核_20261225'/'提前兑现A',ix,mode,5)
    r,x,values = s.read_solution(t,path,5)
    known = next(u for u in anchor['cases'] if (u['ix'],u['mode'],u['depth'])==(ix,mode,5))
    require(known['passed'] and r['artifact']==known['artifact'] and t.lam==1. and
            s.deep.CFG['internal']==K['internal'] and t.closure=='worker','Same finite solution')
    t.state = MethodType(states,t)
    require(check.peak(t.center-inherited(t,inventory_anchor(t),0.))<K['state'],'Base state')
    t.origin = r['artifact']
    t.names = fingerprints(FILES)
    t.depth = d
    if d==5:
        base = audit(t,x,values,inventory_anchor(t),0.)
        require(not base['failed'] and not base['bad'] and
                abs(known['verification']['raw']-base['raw'])<1.e-11,'Original full controls')
    return t,values[:d+1]


def one(t,path,cover,offset,seed,source):
    private_directory(path)
    t.s = inherited(t,cover,offset)
    r = dict(ix=t.ix,mode=t.mode,depth=t.depth,cover=cover,variation=offset,
             origin=t.origin,previous=source,policy=t.artifact,passed=False,
             sha256_lf=t.names)
    t.trace = []
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(t.depth,seed)
            r['artifact'] = s.deep.snapshot(path/'solution.npz',x,v)
            scan = audit(t,x,v,cover,offset)
            margins = s.d.margins(t,x,v)
            ok = s.d.accepted(scan,t.trace[-1]['limit']) and all(
                h['over']==h['nonpositive']==0 for h in margins)
            r.update(passed=bool(ok),scan=scan,margins=margins)
    except (ValueError,RuntimeWarning,ArithmeticError,np.linalg.LinAlgError,AssertionError) as exc:
        r.update(error=type(exc).__name__,info=str(exc)[:240])
    r.update(trace=t.trace)
    write_json(path/'audit.json',r)
    print('Trial',path.parent.name,path.name,offset,r['passed'],len(t.trace),
          r.get('error',r.get('scan',{}).get('bad')),datetime.now().isoformat(),flush=True)
    return r,(v if r['passed'] else None)


def read_trial(t,path,cover,offset,source=None,recheck=False):
    r = read(path/'audit.json')
    require((r['ix'],r['mode'],r['depth'],r['cover'],r['variation'],r['origin'],r['policy'])==
            (t.ix,t.mode,t.depth,cover,offset,t.origin,t.artifact) and
            r['sha256_lf']==t.names and (source is None or r['previous']==source),'Trial history')
    t.s = inherited(t,cover,offset)
    values = None
    if r.get('artifact'):
        require(r['artifact']==digest(path/'solution.npz'),'Saved decision array')
        if r['passed'] or recheck:
            with np.load(path/'solution.npz',allow_pickle=False) as z:
                values = [z[f'v{j}'] for j in range(t.depth+1)]
                if recheck:
                    x = states(t,values)
                    for j,a in enumerate(x):
                        np.testing.assert_allclose(a,z[f'x{j}'],atol=K['state'],rtol=0)
            if recheck and 'scan' in r:
                scan = audit(t,x,values,cover,offset)
                stats = t.measure(x,values)
                margins = s.d.margins(t,x,values)
                require(scan==r['scan'] and stats['limit']==r['trace'][-1]['limit'] and
                        margins==r['margins'] and r['passed']==(s.d.accepted(scan,stats['limit'])
                        and all(u['over']==u['nonpositive']==0 for u in margins)),'Full verification')
    require(not r['passed'] or values is not None,'Missing witness')
    return r,(values if r['passed'] else None)


def group(archive,ix,mode,d):
    return archive/f'i{ix}_{mode}_d{d}'


def run(study,archive,ix,mode,depth,resume,stop_after):
    folder = group(archive,ix,mode,depth)
    require(not folder.resolve().is_relative_to(ROOT) and (resume or not folder.exists()),
            'Fresh private run or verified resume')
    print('Launch',ix,mode,depth,datetime.now().isoformat(),flush=True)
    t,seed = construct(study,'A',ix,mode,depth)
    data = vintages(study,'A')
    sequence = []
    def trial(rel,amount,sign,prior,stamp):
        dest = folder/rel
        if resume and (dest/'audit.json').is_file():
            result = read_trial(t,dest,amount,sign,stamp)
        else:
            result = one(t,dest,amount,sign,prior,stamp)
        r = result[0]
        sequence.append(dict(path=rel,audit=digest(dest/'audit.json'),passed=r['passed'],
                             artifact=r.get('artifact'),previous=stamp))
        return result
    current = inventory_anchor(t)
    first,seed = trial('base',current,0,seed,t.origin)
    require(first['passed'],'Anchor solve required')
    stamp = first['artifact']
    records = {}
    targets = sorted(data,key=lambda key:(data[key]['opening'],key))
    require(min(a['opening'] for a in data.values())>=current,'Ascending opening path')
    for i,key in enumerate(targets):
        if stop_after and i>=stop_after:
            print('Segment',i,flush=True)
            return
        goal = data[key]['opening']
        step = .10
        tries = 0
        keep = {}
        while True:
            new = min(goal,current+step)
            name = f'{key}/start{tries:02}'
            status,updated = trial(name,new,0,seed,stamp)
            tries += 1
            if status['passed']:
                current,seed,stamp = new,updated,status['artifact']
                step = .10
                if current==goal:
                    keep['0'] = name
                    break
            else:
                step = (new-current)/2
                if step<.0125-1.e-12:
                    break
        if '0' in keep:
            for sign in P['offsets'][1:]:
                name = key+'/shift'+str(sign)
                r,_ = trial(name,goal,sign,seed,stamp)
                if r['passed']:
                    keep[str(sign)] = name
                else:
                    mid,guess = trial(name+'_half',goal,sign/2,seed,stamp)
                    if mid['passed']:
                        last,_ = trial(name+'_retry',goal,sign,guess,mid['artifact'])
                        if last['passed']:
                            keep[str(sign)] = name+'_retry'
        records[key] = dict(keep=keep,target=data[key],baseline_attempts=tries)
        print('Finished month',i+1,len(keep),datetime.now().isoformat(),flush=True)
    outcome = dict(sha256_lf=t.names,ix=ix,mode=mode,depth=depth,origin=t.origin,
                   attempts=sequence,calendar=records,policy=t.artifact)
    if (folder/'index.json').exists():
        require(read(folder/'index.json')==outcome,'Replayed index')
    else:
        write_json(folder/'index.json',outcome)
    print('Scenarios',len(records),len(sequence),sum(len(a['keep']) for a in records.values()),flush=True)


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--study',type=Path,required=True)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--ix',type=int,choices=P['timings'],required=True)
    a.add_argument('--mode',choices=P['positions'],required=True)
    a.add_argument('--depth',type=int,choices=P['depths'],required=True)
    a.add_argument('--resume',action='store_true')
    a.add_argument('--stop-after',type=int)
    run(**vars(a.parse_args()))
