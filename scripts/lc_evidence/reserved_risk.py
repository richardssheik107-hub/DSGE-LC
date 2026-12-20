"""Validation without retraining, including previously seen linear stock exhaustion paths."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import batch_risk as base, reserved_audit as au, reserved_guard as guard, reserved_jets
from .record import (HERE,VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

grid = guard.grid
SPEC = HERE/'reserved_validation_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_reserved_risk_20261220.json'
FILES = list(dict.fromkeys([*base.FILES,*au.FILES,*reserved_jets.FILES,*grid.FILES,grid.OUT,
                            Path(guard.__file__).resolve(),SPEC,Path(__file__).resolve()]))
FIELDS = ['spot','q','c','due','toll','own','planned','inv','earmarked','client','physical',
          'forward','fee','capacity','ds','j','U','extra']


def fixed_tapes():
    ref = grid.validate(read(grid.OUT))
    selected = next(t for t in ref['cases'] if t['id']==PLAN['grid_case'])
    require(selected['design']==grid.SCOPE['chosen'],'Stress reference')
    m,h,_ = grid.solve(selected['design'])
    s = h['solution']
    T = PLAN['months']
    tape = np.random.default_rng(grid.SCOPE['seed']).integers(16,size=(grid.SCOPE['paths'],T))
    _,w = grid.supports(m,h,tape)
    a = np.zeros((len(tape),m.ns))
    fail = np.zeros(len(a),dtype=bool)
    for k in tape.T:
        a = a@s['transition'].T
        a[:,:4] += m.eps[k]*np.array(m.p.shock_scales)/m.scale[:4]
        fail |= m.c0.inventory + m.positive_anchor[17]*(a@s['policy'][17])<=0
    require(int(fail.sum())==selected['support']['crossed'],'Stress path definition changed')
    witness = np.array([[next(i for i,t in enumerate(m.eps) if np.array_equal(t,u)) for u in
                        w['free']['signs']]])
    n = PLAN['paths']
    anchor = np.random.default_rng(PLAN['first_seed']).integers(16,size=(n,T))
    more = np.random.default_rng(PLAN['seed']).integers(16,size=(n,T))
    stress = np.vstack((tape[fail],witness,np.repeat(np.arange(1,16,2)[:,None],T,axis=1)))
    return [('anchor',1,anchor)]+[('initial_'+str(k),k,more) for k in PLAN['stocks']]+[('stress',1,stress)]


def summarize(rows,n,T):
    done = [r for r in rows if r['error']=='']
    passed = [r for r in done if r['valid']]
    failed = [r for r in rows if not r['valid']]
    paths = sorted({r['path'] for r in failed})
    def first(r):
        return dict(path=r['path'],t=r['t'],reason=r['error'] or
                    (r['binding'] if r['peak']>PLAN['limit'] else 'margin or settlement'))
    status = dict(requested=n*T,attempted=len(rows),audited=len(done),passed=len(passed),
                  failed_rows=len(failed),failed_paths=paths,domain_stops=len(rows)-len(done),
                  after_stop=n*T-len(rows),first=first(failed[0]) if failed else None,
                  peak=max((r['peak'] for r in done),default=None),
                  settlement=max((r['settlement'] for r in done),default=None),
                  minimum_slack=min((r['floor'] for r in done),default=None),
                  resource=max((abs(r['resource']) for r in done),default=None))
    if T==69 and len(passed)==n*T:
        v = sorted(rows,key=lambda r:(r['path'],r['t']))
        def field(k):
            return np.array([r[k] for r in v]).reshape(n,T)
        def center(k):
            u = np.diff(np.log(field(k)[:,34:]))
            return u-u.mean(axis=1,keepdims=True)
        p,q = center('spot'),center('q')
        norm = np.linalg.norm(p)*np.linalg.norm(q)
        status['descriptive'] = dict(pooled=float(np.sum(p*q)/norm),
            p_leads=float(np.sum(p[:,:-1]*q[:,1:])/norm),q_leads=float(np.sum(q[:,:-1]*p[:,1:])/norm),
            inventory={k:float(np.mean((field(k)/field('q'))[:,34:])) for k in
                       ('physical','inv','earmarked','client')},
            peak_stock=float(np.max(field('physical')/field('q'))),
            peak_order=float(np.max(field('c')/field('q'))),
            min_stock=float(np.min(field('inv'))))
    return status


def evaluate(m,policy,x):
    z = policy(x)
    try:
        checks = list(au.audit(m,x,policy,z))
    except ValueError:
        # Never infer which path failed from its neighbors in a vectorized call.
        checks = []
        for k,u in enumerate(x):
            try:
                r = next(au.audit(m,u[None],policy,{j:a[k:k+1] for j,a in z.items()}))
            except ValueError as exc:
                y = m.successors(u[None],{j:a[k:k+1] for j,a in z.items()})[0]
                f = policy(y)
                r = dict(peak=None,binding='domain',floor=None,inventory=None,settlement=None,
                         resource=None,raw=dict(message=str(exc),successors=y.tolist(),
                         stocks=f['inv'].tolist(),minimum=float(f['inv'].min())))
            checks.append(r)
    return z,checks


def follow(m,f,name,initial,tape,series,direct):
    n,T = tape.shape
    states = np.tile(m.base,(n,1))
    states[:,18] *= initial
    states[:,:4] += m.eps[tape[:,0]]*np.array(m.p.shock_scales)
    ids = np.arange(n)
    samples = []
    for t in range(T):
        if not len(ids):
            break
        z,recs = evaluate(m,f,states)
        keep = []
        for k,r in enumerate(recs):
            why = r['raw'].get('message','')
            okay = (not why and r['floor']>0 and r['peak']<=PLAN['limit']
                    and r['settlement']<=PLAN['settlement'])
            signed = {j:float(z[j][k]) for j in FIELDS}
            samples.append(dict(tag=name,path=int(ids[k]),t=t,sign=int(tape[ids[k],t]),
                                state=json.dumps(states[k].tolist()),**signed,
                                error=why,valid=bool(okay),**r))
            if not why:
                keep.append(k)
            if name=='anchor' and t in PLAN['direct'] and ids[k]==0 and not why:
                value = au.two_step(m,states[k:k+1],f)[0]
                direct.append(dict(t=t,branches=256,absolute=float(abs(value))))
        if t+1<T:
            nxt = m.successors(states,z)
            ids = ids[keep]
            states = nxt[keep,tape[ids,t+1]]
        if (t+1)%24==0:
            print(name,t+1,len(ids),flush=True)
    series.extend(samples)
    return summarize(samples,n,T)


def validate(v):
    check_hashes(v,FILES)
    ref = guard.choose() if v['kind']=='support' else grid.SCOPE['chosen']
    require(v['kind'] in ['support','original'] and v['case']==ref and v['plan']==PLAN,'Policy case')
    require(list(v['weights'])==[str(i) for i in PLAN['orders']],'Orders')
    require(set(v['impact'])=={'T2','T3','T4','T5','T6','T7','R7'},'First month')
    require(set(v['paths'])=={'anchor','initial_0','initial_1','initial_1.5','stress'},'Path set')
    for name,t in {**v['paths'],**v['impact']}.items():
        expected = 16 if name in v['impact'] else PLAN['months']*(
            v['stress_paths'] if name=='stress' else PLAN['paths'])
        require(t['requested']==expected==t['after_stop']+t['attempted'] and
                t['attempted']==t['passed']+t['failed_rows']==t['audited']+t['domain_stops'] and
                bool(t['failed_rows'])==bool(t['failed_paths'])==(t['first'] is not None),'Missing evaluation')
        if not t['failed_rows']:
            require(t['peak']<=PLAN['limit'] and t['settlement']<=PLAN['settlement'] and
                    t['minimum_slack']>0 and t['after_stop']==0,'False acceptance')
    require(v['stress_paths']==next(t['support']['crossed'] for t in read(grid.OUT)['cases']
                              if t['id']==PLAN['grid_case'])+9,'Stress paths')
    good = ([s['t'] for s in v['direct']]==PLAN['direct'] and
            all(s['absolute']<=PLAN['limit'] and s['branches']==256 for s in v['direct']) and
            not (v['impact']['R7']['failed_rows'] or
                 any(t['failed_rows'] for k,t in v['paths'].items() if k!='stress')))
    require(v['ordinary_pass']==good and
            v['joint_pass']==(good and not v['paths']['stress']['failed_rows']),'Joint decision')
    return v


def run(kind,folder,out):
    solver = guard.engine() if kind=='support' else reserved_jets
    out = private_directory(out)
    sig = fingerprints(FILES)
    raw,direct,log = [],[],[]
    paths,impact,weights = {},{},{}
    for n in PLAN['orders']+[7]:
        w = folder/f'order{n}.npz'
        m = solver.load(w)
        weights[str(n)] = digest(w)
        tag = 'R7' if 'T7' in impact else f'T{n}'
        f = base.rat.Frozen(m,tag=='R7')
        impact[tag] = follow(m,f,tag,1,np.arange(16)[:,None],raw,direct)
        print(tag,impact[tag]['peak'],flush=True)
    for group,k,tape in fixed_tapes():
        log.extend(dict(group=group,path=i,initial=k,tape=json.dumps(u.tolist())) for i,u in enumerate(tape))
        paths[group] = follow(m,f,group,k,tape,raw,direct)
        print(group,paths[group]['peak'],paths[group]['failed_paths'],flush=True)
    good = ([s['t'] for s in direct]==PLAN['direct'] and all(s['absolute']<=PLAN['limit'] for s in direct)
            and not (impact['R7']['failed_rows'] or any(t['failed_rows'] for k,t in paths.items() if k!='stress')))
    rec = validate(dict(sha256_lf=sig,plan=PLAN,kind=kind,case=solver.CASE,
                        weights=weights,impact=impact,paths=paths,direct=direct,reexpansion=f.meta,
                        stress_paths=paths['stress']['requested']//PLAN['months'],ordinary_pass=good,
                        joint_pass=good and not paths['stress']['failed_rows']))
    return finish(out,rec,{'observations.csv':raw,'tapes.csv':log})


def combine(original,support):
    a,c = validate(original),validate(support)
    require(a['kind']=='original' and c['kind']=='support' and
            a['local_sha256']['tapes.csv']==c['local_sha256']['tapes.csv'],'Matched tapes')
    return dict(original=a,support=c)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--kind',choices=['original','support'])
    for k in ('folder','out','original','support'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.kind:
        require(a.folder and a.out and not a.publish,'Need coefficients and new output')
        w = run(a.kind,a.folder,a.out)
        print(w['joint_pass'])
    elif a.original or a.support:
        w = combine(read(a.original/'audit.json'),read(a.support/'audit.json'))
        if a.publish:
            write_json(OUT,w)
    else:
        require(not a.publish,'Recompute first')
        print([r['joint_pass'] for r in combine(**read(OUT)).values()])
