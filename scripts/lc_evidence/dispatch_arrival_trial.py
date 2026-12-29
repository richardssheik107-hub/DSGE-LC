"""#815. Four dynamic months with one next-period own-spodumene order per parent."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import dispatch_arrival_preflight as pre, dispatch_pool_trial as prior
from .record import read,fingerprints,digest,require


S, model, audit = pre.S, pre.model, pre.audit
old = prior.old
plain, canonical = pre.plain, pre.canonical
FILES = list(dict.fromkeys([*prior.FILES,*pre.FILES,Path(__file__).resolve()]))
LEVELS, MIN = S['maxlevels'],S['minstep']
T, FIRST, DAYS = pre.T, pre.FIRST, pre.DAYS
next_step, path_for = prior.next_step, prior.path_for
NUMERICAL = prior.NUMERICAL
CONTROL = ('x','v')


def ready(lab):
    pre.trigger()
    home = pre.directory(lab)
    a,b = [read(home/f'probe{e}.json') for e in 'AB']
    require(a==b and a['source']==pre.signature() and a['id']==815 and tuple(a['first'])==FIRST
            and len(a['columns'])==6 and max(a['embedding'].values())<=T
            and all(max(r['errors'])<=T for r in a['columns']),'Signed D and new columns')
    return home,dict(source=canonical(fingerprints(FILES)),probe=canonical(a))


def archive(out,X,V):
    model.layout(X,V)
    with out.open('xb') as f:
        np.savez(f,**{tag+str(j):u for tag,items in zip(CONTROL,(X,V),strict=True)
                      for j,u in enumerate(items)})
    return digest(out)


def read_policy(path,sha):
    X,V = prior.read_policy(path,sha)
    model.layout(X,V)
    return X,V


def solve(out,core,X0,V0,seal):
    controls = model.Arrival(core,0.).seed(X0,V0)
    done,jump = 0.,1.
    tape = []
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/'level00.json').exists(),'No trial restart')
    for j in range(LEVELS):
        if done==1. or jump<MIN:
            break
        level = done+jump
        now = perf_counter()
        record = dict(from_level=done,trial=level,jump=jump,passing=False)
        file = out/f'level{j:02d}.json'
        t = model.Arrival(core,level)
        print('arrival timing',j,done,level,flush=True)
        try:
            rebuilt = t.state(controls)
            X,V,attempt = pre.prev.previous.correct(t,rebuilt,controls)
        except NUMERICAL as exc:
            record.update(reason=f'{type(exc).__name__}: {exc}')
        else:
            measured = t.measure(X,V)
            check = audit.peak(*(x-y for x,y in zip(t.state(V),X,strict=True)))
            record.update(**attempt,limit=float(measured['limit']),states=check,
                          policy=archive(file.with_suffix('.npz'),X,V))
            record['passing'] = bool(max(measured['limit'],check)<=T)
            if record['passing']:
                controls = V
        record.update(seconds=perf_counter()-now)
        old.store(file,plain(dict(input=seal,**record)))
        done,jump = next_step(done,jump,record['passing'])
        print('retained',done,'next',jump,record.get('limit'),record['reason'],flush=True)
        tape.append(digest(file))
    require(tape and canonical(fingerprints(FILES))==seal['source'],'One stable numerical path')
    old.store(out/'solve.json',dict(input=seal,achieved=done,levels=tape))


def load(out,seal,verified=False):
    require(LEVELS==prior.LEVELS and MIN==prior.MIN and T==prior.T,'Unchanged bisection schedule')
    return prior.load(out,seal,verified)


def check(out,core,seal,key):
    trial,best = load(out,seal)
    result = dict(input=seal,solve=digest(out/'solve.json'),achieved=trial['achieved'],passed=False)
    if trial['achieved']==1.:
        X,V = read_policy(*best)
        rows = audit.verify(model.Arrival(core,1.),X,V,key)
        result.update(policy=best[1],checks=rows,passed=bool(len(rows)==2 and all(q['passed'] for q in rows)))
    else:
        result['reason'] = 'No converged policy at full advance posting'
        # Preserve both numerical and economic failure. A sub-target is not scored.
        if best:
            result['last_numerical_anchor'] = best[1]
    require(canonical(fingerprints(FILES))==seal['source'],'Same audit')
    old.store(out/'verify.json',plain(result))
    return result


def sign(core,X,V,stamp,d,k,j,seal):
    require(j==(2 if d=='2026-03' else 1),'Retained target depth')
    embedded = pre.embedding(core,X,V)
    return plain(dict(**stamp,date=d,pair=k,layer=j,control=canonical(seal),embedding=embedded))


def run(lab,edition,pilot=False,lane=None):
    home,stamp = ready(lab)
    require((pilot and lane is None) or (not pilot and lane in range(8)),'Pilot or registered lane')
    if not pilot:
        first = path_for(home,*FIRST)
        seal = read(first/'verify.json')['input']
        require(all(seal[k]==v for k,v in stamp.items()),'Same conditioning trial')
        load(first,seal,True)
    slot = FIRST[1] if pilot else lane
    completed = []
    for d,k,j,core,(X,V),seal,_,key in pre.addresses(lab,edition,slot):
        if d not in DAYS or ((d,k)==FIRST)!=pilot:
            continue
        require(k==slot,'Fixed branches of each calendar')
        state = core.s
        try:
            core.s = X[0][0].copy()
            with pre.base.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                task = sign(core,X,V,stamp,d,k,j,seal)
                out = path_for(home,d,k)
                print(edition,d,k,'signed',flush=True)
                if edition=='A' and not (out/'solve.json').exists():
                    solve(out,core,X,V,task)
                if edition=='B':
                    result = check(out,core,task,key)
                    print(d,k,result['achieved'],result['passed'],flush=True)
                else:
                    print(d,k,load(out,task)[0]['achieved'],flush=True)
                completed.append(d)
        finally:
            core.s = state
        if pilot:
            break
    require(completed==[d for d in DAYS if ((d,slot)==FIRST)==pilot],'No lost cases')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--pilot',action='store_true')
    group.add_argument('--lane',type=int,choices=range(8))
    run(**vars(cli.parse_args()))
