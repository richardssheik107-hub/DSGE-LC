"""Recompute all raw conditions under a single, frozen running-line policy per order."""
import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import operating_audit as au, reserved_risk as rr
from .record import (VERIFY,require,check_hashes,digest,fingerprints,read,write_json,
                     private_directory,finish,close)

jets = au.jets
FILES = list(dict.fromkeys([*au.FILES,*rr.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_operating_paths_20261220.json'
PLAN = dict(limit=1e-8,settlement=1e-12,first_seed=202612205301,paths=32,
            horizon=69,times=[0,34,68],orders=[2,3,4,5,6,7],kernel=16,turns=[34,54],
            note='Test current news without an interim revision. Upper running-cost and elasticity '
                 'settings from the previous sign screen, unit project friction. Conditional scenario, '
                 'not an independent selection or estimation. Old stress tapes plus fresh paths.')
FIELDS = [*rr.FIELDS,'active','line_expense','dJ']


def replay():
    # Reuse the full-series reporting routine without modifying the reference module.
    spec = importlib.util.spec_from_file_location(__package__+'._operating_replay',rr.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.au = SimpleNamespace(audit=au.audit,two_step=au.old.two_step)
    mod.FIELDS = FIELDS
    require((mod.PLAN['limit'],mod.PLAN['settlement'],mod.PLAN['direct'])==
            (PLAN['limit'],PLAN['settlement'],PLAN['times']),'Audit settings')
    return mod


def histories():
    yield from rr.fixed_tapes()
    n = PLAN['horizon']
    tape = np.random.default_rng(PLAN['first_seed']).integers(16,size=(PLAN['paths'],n))
    yield 'fresh',1,tape
    for h in PLAN['turns']:
        k = np.arange(1,16,2)
        yield 'turn_'+str(h),1,np.where(np.arange(n)[None,:]<h,k[:,None],16-k[:,None])


def covariance(s,z):
    def centered(v):
        return v-v.mean(axis=1,keepdims=True)
    def diff(name,i,j):
        return centered(np.diff(np.log(z[name][:,i:j]),axis=1))
    def report(a,b,components):
        den = np.linalg.norm(a)*np.linalg.norm(b)
        ratio = float(np.linalg.norm(a)/np.linalg.norm(b))
        def part(k):
            return float(np.sum(a*k)/den)
        def per_path(k):
            return np.sum(a*k,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        by = np.array([per_path(b),*[per_path(k) for k in components.values()]]).T
        close(part(b),sum(part(k) for k in components.values()),1.e-10)
        return dict(total=part(b),ratio=ratio,parts={k:part(v) for k,v in components.items()},
                    positive=np.sum(by>0,axis=0).tolist(),median=np.median(by,axis=0).tolist())
    price,lag,output = diff('spot',34,63),diff('spot',33,62),diff('q',34,63)
    # S_{t-1} is a level chosen before month t. Compare both level changes with Q_{t-1}.
    before = centered(np.log(z['planned'][:,34:62]/z['q'][:,34:62]))
    miss = output-before
    decomposition = dict(previous=before,execution=miss)
    K,A,Y = [diff(k,36,69) for k in ('capacity','active','q')]
    parts = dict(capacity=K,running=A-K,intensity=Y-A)
    s.update(now=report(price,output,decomposition),lag=report(lag,output,decomposition),
             window=report(diff('spot',36,69),Y,parts),
             volatility={k:float(np.linalg.norm(u)/np.linalg.norm(Y)) for k,u in parts.items()},
             q_over_K=float(np.linalg.norm(Y-K)/np.linalg.norm(Y)),
             floor=float(z['inv'].min()),low_run=float((z['active']/z['capacity']).min()),
             high_run=float((z['active']/z['capacity']).max()))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['case']==jets.CASE and
            list(v['weights'])==[str(i) for i in PLAN['orders']],'Frozen design')
    require(set(v['impact'])=={*(f'T{i}' for i in PLAN['orders']),'R7'} and
            list(v['paths'])==['anchor','initial_0','initial_1','initial_1.5','stress',
                              'fresh','turn_34','turn_54'],'Coverage')
    for name,s in {**v['impact'],**v['paths']}.items():
        want = (16 if name in v['impact'] else PLAN['horizon']*
                (PLAN['paths'] if name=='fresh' else v['stress_count'] if name=='stress' else 8))
        require(s['requested']==want==s['attempted']+s['after_stop'] and
                s['attempted']==s['passed']+s['failed_rows']==s['audited']+s['domain_stops'] and
                bool(s['failed_rows'])==bool(s['failed_paths'])==(s['first'] is not None),'Accounting')
        if s['passed']==want:
            require(s['peak']<=PLAN['limit'] and s['settlement']<=PLAN['settlement'] and
                    s['minimum_slack']>0,'Invalid accepted state')
        require(('now' in s)==(s['passed']==want and name in v['paths']),'Conditional summary')
        if 'now' in s:
            for h in ('now','lag','window'):
                close(s[h]['total'],sum(s[h]['parts'].values()),1e-10)
    require(len(v['direct'])<=len(PLAN['times']),'Direct order')
    main = ([j['t'] for j in v['direct']]==PLAN['times'] and
            all(j['absolute']<=PLAN['limit'] and j['branches']==256 for j in v['direct'])
            and v['impact']['R7']['failed_rows']==0 and
            all(v['paths'][k]['failed_rows']==0 for k in
                ('anchor','initial_0','initial_1','initial_1.5','fresh')))
    require(v['ordinary']==main and v['joint']==(main and not any(
                t['failed_rows'] for t in v['paths'].values())),'Acceptance')
    return v


def run(folder,out,preliminary=False):
    private_directory(out)
    mod = replay()
    sig = fingerprints(FILES)
    raw,direct,log = [],[],[]
    paths,impact,weights = {},{},{}
    orders = [5] if preliminary else PLAN['orders']+[7]
    for n in orders:
        file = folder/f'order{n}.npz'
        m = jets.load(file)
        weights[str(n)] = digest(file)
        tag = 'R7' if 'T7' in impact else f'T{n}'
        f = au.rat.Frozen(m,tag=='R7')
        impact[tag] = mod.follow(m,f,tag,1,np.arange(16)[:,None],raw,direct)
        print(tag,impact[tag]['peak'],flush=True)
    for group,k,tape in histories():
        if preliminary and group not in ('anchor','stress'):
            continue
        log.extend(dict(group=group,path=i,initial=k,tape=json.dumps(u.tolist())) for i,u in enumerate(tape))
        group_rows = []
        s = mod.follow(m,f,group,k,tape,group_rows,direct)
        paths[group] = s
        if s['passed']==tape.size:
            ordered = sorted(group_rows,key=lambda v:(v['path'],v['t']))
            covariance(s,{j:np.array([r[j] for r in ordered]).reshape(tape.shape) for j in mod.FIELDS})
        for r in group_rows:
            r['raw'] = json.dumps(r['raw'],allow_nan=False)
        if preliminary or group=='anchor':
            for r in raw:
                if isinstance(r['raw'],dict):
                    r['raw'] = json.dumps(r['raw'],allow_nan=False)
        raw.extend(group_rows)
        print(group,s['peak'],s['failed_rows'],s.get('now',{}).get('total'),flush=True)
    if preliminary:
        return finish(out,dict(stage='pilot',paths=paths,direct=direct,weights=weights,
                      sha256_lf=sig),{'observations.csv':raw,'tapes.csv':log})
    main = ([j['t'] for j in direct]==PLAN['times'] and
            all(j['absolute']<=PLAN['limit'] for j in direct) and not impact['R7']['failed_rows'] and
            not any(paths[k]['failed_rows'] for k in ('anchor','initial_0','initial_1','initial_1.5','fresh')))
    rec = validate(dict(sha256_lf=sig,plan=PLAN,case=jets.CASE,weights=weights,impact=impact,paths=paths,
                   direct=direct,reexpansion=f.meta,stress_count=paths['stress']['requested']//PLAN['horizon'],
                   ordinary=main,joint=main and not any(s['failed_rows'] for s in paths.values())))
    return finish(out,rec,{'observations.csv':raw,'tapes.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--preliminary',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not (args.publish and args.preliminary),'Pilot')
    v = run(args.folder,args.out,args.preliminary)
    if args.publish:
        write_json(OUT,validate(v))
