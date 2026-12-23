"""Minimum monthly free-stock peak under the two calendars, with endogenous output denominators."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_switch_count as sw
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

sb = sw.sb
EVENT = VERIFY/'lc_evidence_contingent_read_20261223.json'
LADDER = VERIFY/'lc_evidence_stock_ladder_20261223.json'
OUT = VERIFY/'lc_evidence_free_stock_floor_20261223.json'
FILES = [*sw.FILES, sw.OUT, EVENT, LADDER, Path(__file__).resolve()]
PLAN = dict(windows={k:sb.WINDOWS[k] for k in ('all','late')}, shifts=sw.PLAN['labels'],
            books=['partial','seller','wide'], signs=['switch','active','off'],
            bands=['free',*sw.PLAN['roles']], tol=1.e-7, max_steps=12,
            scope='Conditional accounting only. Preserve every calendar selector, three route caps '
                  'and a one-month pickup bound. No imposed free-stock or G6 policy restrictions. '
                  'Active and off use weak signs. Optional early bands are rectangular outer sets.')


def references(base):
    event, ladder, archive = read(EVENT), read(LADDER), sw.validate(read(sw.OUT))
    out = {}
    for role, key in sw.PLAN['roles'].items():
        group = event['results'][role]
        data = rows(base/'库存产线_20261223'/'分支验证B'/role/'outcomes.csv',
                    group['local_sha256']['outcomes.csv'])
        good = [float(v['inv'])/float(v['q']) for v in data if v['valid']=='True']
        require(len(good)==sum(x['accepted'] for x in group['cases'].values()), 'All event passes')
        steps = [v['inventory'] for v in ladder['roles'][role]['results'] if v['valid']]
        out[role] = dict(history=archive['bands'][key], event=[len(good),min(good),max(good)],
                         ladder=[len(steps),min(steps),max(steps)])
    return out


def system(z, book, regime, band):
    (t,m,b,c,d), r = sw.fixed(z,book,None)
    q,i,f,u = (r[k] for k in ('output','free','early','rush_index'))
    keep = m[:,-1]==0.
    require((~keep).sum()==len(q) and not np.any(c[:,-1]), 'Drop only the waiting-cost epigraph')
    extra = []
    if regime!='switch':
        extra.append(-u if regime=='active' else u)
    if band is not None:
        extra.extend([band[0]*q-f, f-band[1]*q])
    additions = np.vstack(extra) if extra else np.zeros((0,len(t)))
    return (t,m[keep],b[keep],c,d),additions,r


def necessary(z, book, band):
    """Adjacent-month delivery bound from N and published quantity boxes only."""
    if book=='wide':
        return 0.
    n,q = z['N'][:,0],z['q'][:,1]
    w = 1.-sw.T if book=='seller' else 1.
    v = ((1.-sw.E)*n[:-1]-w*(sw.E/sw.A)*(q[1:]-n[1:]))/((1.-sw.E+w*sw.E)*q[:-1])
    return max(0.,float(v.max()),float(max(n/q)-w*band[1]) if band is not None else 0.)


def solve(z, book, regime, band):
    """Phase I allows uniform violation of the additional signs and early restrictions only."""
    (t,m,b,c,d),add,r = system(z,book,regime,band)
    i,q = r['free'],r['output']
    low, high = float(z['q'][:,0].min()),float(z['q'][:,1].max())
    require(low>0. and low<=high, 'Positive monthly quantities')
    mats, rhs = np.vstack([m,add]),np.r_[b,np.zeros(len(add))]
    logs = []
    def audit(tag,mat,lim):
        x, val, gap = sb.audit_lp(t,mat,lim,c,d)
        logs.append(dict(test=tag,objective=val,dual_gap=gap))
        return x,val
    x, phase = audit('phase',np.vstack([m,add-t]),rhs)
    tol = PLAN['tol']
    result = dict(necessary=necessary(z,book,band),phase=phase,feasible=bool(phase<=tol))
    if phase>tol:
        return dict(result,gap=logs[0]['dual_gap']),logs,x
    # Dinkelbach iteration. The epigraph is shifted to keep its coordinate
    # nonnegative. r(lambda) is the minimum of max(I_t-lambda*Q_t).
    # For r<0 a lower bound on the minimum peak is lambda+r/min(Q).
    lam = lower = 0.
    for step in range(PLAN['max_steps']):
        offset = 1.+lam*high
        x,value = audit(str(step),np.vstack([mats,i-lam*q-t]),np.r_[rhs,-np.full(len(i),offset)])
        delta = value-offset
        ratio = (i@x)/(q@x)
        upper = float(ratio.max())
        lower = max(lower,lam+delta/(low if delta<0. else high))
        logs[-1].update(trial=lam,residual=delta,bound=lower,witness=upper)
        require(lower<=upper+tol and lower>=-tol,'Fraction bound')
        if upper-lower<=tol/10.:
            break
        lam = upper
    require(upper-lower<=tol/10. and upper+tol>=result['necessary'], 'Minimum peak')
    for j,v in enumerate(q@x):
        require(z['q'][j,0]-tol<=v<=z['q'][j,1]+tol, 'Monthly calendar')
    return dict(result,lower=max(0.,lower-tol),upper=upper+tol,peak=upper,
                gap=max(v['dual_gap'] for v in logs),steps=step+1),logs,x


def grid():
    for window in PLAN['windows']:
        for shift in PLAN['shifts']:
            for book in PLAN['books']:
                for sign in PLAN['signs']:
                    for mode in PLAN['bands']:
                        yield window,shift,book,sign,mode


def name(parts):
    return '/'.join(map(str,parts))


def validate(record):
    check_hashes(record,FILES)
    table = record['cases']
    require(record['plan']==PLAN and list(table)==[name(key) for key in grid()], 'Complete scenario set')
    archive = read(sw.OUT)
    for role, k in sw.PLAN['roles'].items():
        r = record['references'][role]
        require(r['history']==archive['bands'][k], 'Simulation envelope')
        good = [v['inventory'] for v in read(LADDER)['roles'][role]['results'] if v['valid']]
        require(r['ladder']==[len(good),min(good),max(good)], 'Passed ladder')
        event = read(EVENT)['results'][role]['cases']
        passed = [a for a in event.values() if a['accepted']==a['n']]
        count = sum(a['accepted'] for a in event.values())
        q,i = [read(EVENT)['plan']['metrics'].index(k) for k in ('q','inv')]
        lo = min(a['low'][i]/a['high'][q] for a in passed)
        hi = max(a['high'][i]/a['low'][q] for a in passed)
        require(count==r['event'][0] and lo<=r['event'][1]<=r['event'][2]<=hi, 'Event envelope')
    tol = PLAN['tol']
    for w,s,b,k,a in grid():
        z = table[name([w,s,b,k,a])]
        require(0.<=z['gap']<tol and z['feasible']==(z['phase']<=tol),'Phase and certificates')
        if not z['feasible']:
            require('peak' not in z,'No value for an empty set')
            continue
        require(z['lower']<=z['peak']<=z['upper'] and z['upper']-z['lower']<3*tol and
                z['upper']>=z['necessary'] and 1<=z['steps']<=PLAN['max_steps'],'Ratio bracket')
        for relaxed in [(w,s,b,'switch',a),(w,s,b,k,'free'),(w,s,'wide',k,a)]:
            y = table[name(relaxed)]
            require(y['feasible'] and y['lower']<=z['upper'],'Nesting')
    return record


def run(base,out):
    private_directory(out)
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),references=references(base),cases={})
    traces, points = [],[]
    where = None
    for key in grid():
        w,s,b,k,a = key
        if where != (w,s):
            where = w,s
            z = sb.data(base,s,*PLAN['windows'][w])
        band = None if a=='free' else rec['references'][a]['history'][2:]
        r,log,x = solve(z,b,k,band)
        rec['cases'][name(key)] = r
        traces.extend(dict(case=name(key),data=json.dumps(v,allow_nan=False)) for v in log)
        points.append(dict(case=name(key),vector=json.dumps(x.tolist(),allow_nan=False)))
    print(len(points),len(traces),sum(r['feasible'] for r in rec['cases'].values()),flush=True)
    return finish(out,validate(rec),{'optimization.csv':traces,'primal.csv':points})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.out)
    if args.publish:
        write_json(OUT,result)
