"""Same histories for the unrevised and revised operating policy, with unreduced FOCs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import operating_paths as op, revision_policy as rule
from .record import (VERIFY,check_hashes,digest,fingerprints,require,private_directory,
                     write_json,finish,close)

FILES = list(dict.fromkeys([*op.FILES,*rule.FILES,Path(__file__).resolve()]))
PLAN = dict(reference=op.PLAN,order=6,start_case=116,
            note='Same current and successor rule. Eliminate R only while all real signals are '
                 'known and collateral slack. Recheck both intervention dates at level prices.')
OUT = VERIFY/'lc_evidence_revision_paths_20261220.json'


def errors(m,S,z):
    k,h = m.before_k,m.h
    Q,R = z['q'],z['revision']
    A,B = R-S,Q-R
    actual = .5*k*(h*A*A+B*B)
    return dict(interim_foc=k*(h*A-B),cost_match=actual-.5*m.k*(Q-S)**2,
                output_marginal=m.k*(Q-S)-k*B)


def audit(m,x,policy,today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    n = len(x)
    y = m.successors(x,z).reshape(-1,m.ns)
    f = policy(y)
    cur,later = errors(m,x[:,17],z),errors(m,y[:,17],f)
    k = len(m.prob)
    require(k==16 and np.all(m.eps[::2,:3]==m.eps[1::2,:3]),'Collateral pairs')
    def reuse(t):
        require(np.array_equal(t,y),'Successors')
        return f
    mass = m.prob*m.p.beta*(f['consumption'][:,1].reshape(n,k)/z['consumption'][:,1,None])**-m.p.gamma[1]
    plan = z['planned'][:,None]-f['revision'].reshape(n,k)
    for i,r in enumerate(op.au.audit(m,x,reuse,z)):
        sl = slice(i*k,(i+1)*k)
        a = dict(r['raw'])
        a['plan_original'] = float(mass[i]@plan[i])
        a['plan_multiplier'] = float(m.before_k*m.h*a['plan_original'])
        a['nested_plan'] = a['plan_original']-a['plan_foc']/(1+m.h)
        for key,gap in cur.items():
            a[key] = float(gap[i])
            a['future_'+key] = float(np.max(abs(later[key][sl])))
        for j in ('q','revision'):
            a['slack_pairs_'+j] = float(max(abs(np.diff(f[j][sl].reshape(-1,2),axis=1).ravel())))
        require(np.isfinite(list(a.values())).all(),'Finite decisions')
        b = max(a,key=lambda j:abs(a[j]))
        yield dict(r,raw=a,binding=b,peak=abs(a[b]))


def projection(z):
    def center(v):
        return v-v.mean(axis=1,keepdims=True)
    p = center(np.diff(np.log(z['spot'][:,34:63]),axis=1))
    l = center(np.diff(np.log(z['spot'][:,33:62]),axis=1))
    q = center(np.diff(np.log(z['q'][:,34:63]),axis=1))
    f = center(np.log(z['revision'][:,35:63]/z['q'][:,34:62]))
    a = center(np.log(z['planned'][:,34:62]/z['q'][:,34:62]))
    res = {}
    for name,x in [('now',p),('lag',l)]:
        den = np.linalg.norm(q)*np.linalg.norm(x)
        def part(v):
            return float(np.sum(v*x)/den)
        res[name] = dict(total=part(q),previous=part(a),revision=part(f-a),
                         updated=part(f),miss=part(q-f))
    res['price_ratio'] = float(np.linalg.norm(p)/np.linalg.norm(q))
    res['D'] = float(np.sum(l*(q-f))/np.sum(q*q))
    return res


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['case']==rule.CASE and v['order']==PLAN['order'] and
            len(v['weights'])==64 and v['effective']==v['original']/2,'Case')
    require(list(v['paths'])==['impact','anchor','initial_0','initial_1','initial_1.5','stress',
                              'fresh','turn_34','turn_54'],'Coverage')
    for key,row in v['paths'].items():
        n = {'impact':16,'stress':17*69,'fresh':32*69}.get(key,8*69)
        require(n==row['requested']==row['attempted']+row['after_stop'] and
                row['audited']+row['domain_stops']==row['attempted']==row['passed']+row['failed_rows']
                and bool(row['failed_paths'])==bool(row['failed_rows']) and
                ('projection' in row)==(key!='impact' and row['passed']==n),'Coverage')
        if row['passed']==n:
            require(row['minimum_slack']>0 and row['peak']<=PLAN['reference']['limit'] and
                    row['settlement']<=PLAN['reference']['settlement'],'Acceptance')
        if 'projection' in row:
            for clock in ('now','lag'):
                x = row['projection'][clock]
                close(x['previous']+x['revision'],x['updated'])
                close(x['total'],x['updated']+x['miss'])
    ordinary = ([j['t'] for j in v['direct']]==PLAN['reference']['times'] and
                all(j['absolute']<=PLAN['reference']['limit'] and j['branches']==256 for j in v['direct'])
                and all(v['paths'][k]['failed_rows']==0 for k in ('impact','anchor','initial_0',
                        'initial_1','initial_1.5','fresh')))
    require(v['ordinary']==ordinary and v['joint']==(ordinary and not any(
            s['failed_rows'] for s in v['paths'].values())),'Joint outcome')
    return v


def run(folder,out):
    private_directory(out)
    sig = fingerprints(FILES)
    file = folder/'order6.npz'
    solver = rule.engine()
    m = solver.load(file)
    f = op.au.rat.Frozen(m,False)
    mod = op.replay()
    mod.au = SimpleNamespace(audit=audit,two_step=op.au.old.two_step)
    mod.FIELDS = [*mod.FIELDS,'revision']
    all_rows,logs,direct,paths = [],[],[],{}
    for name,initial,tape in [('impact',1,np.arange(16)[:,None]),*op.histories()]:
        trace = []
        logs.extend(dict(group=name,path=i,initial=initial,tape=json.dumps(u.tolist()))
                    for i,u in enumerate(tape))
        s = mod.follow(m,f,name,initial,tape,trace,direct)
        paths[name] = s
        if name!='impact' and s['passed']==tape.size:
            ordered = sorted(trace,key=lambda a:(a['path'],a['t']))
            z = {j:np.array([r[j] for r in ordered]).reshape(tape.shape) for j in mod.FIELDS}
            s['projection'] = projection(z)
        for r in trace:
            r['raw'] = json.dumps(r['raw'],allow_nan=False)
        all_rows.extend(trace)
        print(name,s['peak'],s['failed_rows'],flush=True)
    ordinary = ([j['t'] for j in direct]==PLAN['reference']['times'] and
                all(j['absolute']<=PLAN['reference']['limit'] for j in direct)
                and all(paths[k]['failed_rows']==0 for k in ('impact','anchor','initial_0',
                        'initial_1','initial_1.5','fresh')))
    v = validate(dict(sha256_lf=sig,plan=PLAN,case=rule.CASE,order=len(m.real),original=m.before_k,
                      effective=m.k,weights=digest(file),paths=paths,direct=direct,ordinary=ordinary,
                      joint=ordinary and not any(s['failed_rows'] for s in paths.values())))
    return finish(out,v,{'observations.csv':all_rows,'tapes.csv':logs})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('folder','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    v = run(a.folder,a.out)
    if a.publish:
        write_json(OUT,validate(v))
