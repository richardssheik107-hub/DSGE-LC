"""#803. Re-clear a fixed five-month pilot, with retained numerical failures."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import dispatch_pool_probe as pre
from .record import read,fingerprints,digest,require


S = pre.S
old = pre.gate.old
model = pre.model
audit = pre.audit
plain,canonical = pre.plain,pre.canonical
FILES = [*pre.FILES,Path(__file__).resolve()]
LEVELS = S['maxlevels']
MIN = S['minstep']
T = pre.T
FIRST = pre.FIRST
DAYS = pre.DAYS
CONTROL = ('x','v')
NUMERICAL = (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError)


def ready(lab):
    pre.trigger()
    home = pre.directory(lab)
    a,b = [read(home/f'probe{e}.json') for e in 'AB']
    require(a==b and a['source']==pre.signature() and a['id']==803 and
            (a['day'],a['pair'])==FIRST and all(q['passed'] for q in a['checks']['reference']),
            'Both signed control and derivative checks')
    for name,n in [('parent',315),('terminal',59)]:
        x = a['checks'][name]
        require(x['columns']==n and max(x['stencil'],x['half'])<=T,'Local reference derivatives')
    return home,dict(source=canonical(fingerprints(FILES)),probe=canonical(a))


def next_step(done,jump,passed):
    """Pure dyadic schedule; no month-specific settings."""
    if passed:
        done += jump
        jump = min(2.*jump,1.-done)
    else:
        jump *= .5
    return done,jump


def archive(out,X,V):
    require(len(X)==len(V)==5 and all(a.shape==(8**j,n) and np.isfinite(a).all()
            for items,n in ((X,27),(V,32)) for j,a in enumerate(items)),'Every finite node')
    with out.open('xb') as f:
        np.savez(f,**{tag+str(j):u for tag,items in zip(CONTROL,(X,V),strict=True) for j,u in enumerate(items)})
    return digest(out)


def read_policy(path,sha):
    require(digest(path)==sha,'Exact saved trial')
    with np.load(path,allow_pickle=False) as q:
        require(q.files==[tag+str(j) for tag in CONTROL for j in range(5)],'Ordered full state and control')
        return tuple([q[tag+str(j)] for j in range(5)] for tag in CONTROL)


def solve(out,core,controls,seal):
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
        with model.installed(core,level) as t:
            print('technology',j,done,level,flush=True)
            try:
                rebuilt = t.state(controls)
                X,V,attempt = pre.previous.correct(t,rebuilt,controls)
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
    path = out/'solve.json'
    result = read(path)
    require(result['input']==seal and 0<len(result['levels'])<=LEVELS,'Same signed inputs')
    done,jump = 0.,1.
    selected = None
    for j,h in enumerate(result['levels']):
        file = out/f'level{j:02d}.json'
        a = read(file)
        require(done<1. and jump>=MIN and digest(file)==h and a['input']==seal and
                (a['from_level'],a['trial'],a['jump'])==(done,done+jump,jump),'Dyadic trial ledger')
        if 'policy' in a:
            npz = file.with_suffix('.npz')
            require(digest(npz)==a['policy'] and a['passing']==(max(a['limit'],a['states'])<=T),
                    'Full attempted solution')
            if a['passing']:
                selected = (npz,a['policy'])
        else:
            require(not a['passing'],'Failed level with no point')
        done,jump = next_step(done,jump,a['passing'])
    require(done==result['achieved'] and (done==1. or jump<MIN or len(result['levels'])==LEVELS),
            'All scheduled steps or recorded numerical stop')
    if verified:
        receipt = read(out/'verify.json')
        require(receipt['input']==seal and receipt['passed'] and receipt['solve']==digest(path)
                and done==1. and receipt['policy']==selected[1],'No incomplete group scoring')
    return result,selected


def check(out,core,seal,key):
    trial,best = load(out,seal)
    result = dict(input=seal,solve=digest(out/'solve.json'),achieved=trial['achieved'],passed=False)
    if trial['achieved']==1.:
        X,V = read_policy(*best)
        with model.installed(core,1.) as t:
            rows = audit.verify(t,X,V,key)
        result.update(policy=best[1],checks=rows,passed=bool(len(rows)==2 and all(q['passed'] for q in rows)))
    else:
        result['reason'] = 'No converged policy at full technology'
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


def path_for(home,d,k):
    return home/d/f'pair{k}'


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
                    solve(out,core,V,task)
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
