"""#721. Iterate #719 on the full four remaining signed openings of #670."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from . import dispatch_feasible_release as feasible
from .record import ROOT, read, require, private_directory, write_json, digest, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_rolling_projected_20261229.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*feasible.FILES, feasible.PUBLIC, REG, Path(__file__).resolve()]))
old, init, parallel = feasible.old, feasible.init, feasible.parallel
canonical = old.parent.canonical
EXCEPTIONS = (ArithmeticError, ValueError, RuntimeWarning, np.linalg.LinAlgError)


def signature():
    return canonical(fingerprints(FILES))


def clock(*text):
    print(datetime.now().isoformat(timespec='seconds'), *text, flush=True)


def controls(path, sha):
    require(digest(path) == sha, 'Original control hash')
    with np.load(path, allow_pickle=False) as f:
        require(len(f.files) == 7, 'Seven layers')
        v = [f['arr_'+str(j)] for j in range(7)]
    require(all(a.shape == (8**j, 32) and a.dtype == np.float64 and np.isfinite(a).all()
                for j, a in enumerate(v)), 'Complete controls')
    return v


def inputs(t, root, k, seed, reg):
    v, header = init.initial(t, seed, reg, init.folder(root,k))
    source = read(root/'runs670'/f'child{k}'/'registration.json')
    prior = read(old.parent.PUBLIC)['children'][k]
    require(source['initial'] == header and prior['warm'] and not prior['passed']
            and header['report']['converged'], 'Exact #670 input')
    first = header['first']
    trials = []
    if k == 4:
        p = root/'step719'
        saved = read(p/'trial.json')
        his = read(feasible.PUBLIC)
        feasible.verify(his)
        require(saved['result']==his and his['decreased'] and his['first']==first and
                read(p/'start.json')['seed']==init.src._array_sha(*v) and
                read(p/'review.json')['trial']==digest(p/'trial.json'), 'Frozen accepted step one')
        v = controls(p/'controls.npz', saved['sha'])
        trials = [his['attempts']]
    x, v = t.init(6,v)
    parallel._layout(t,x,v)
    status = t.measure(x,v)
    expected = trials[-1][-1] if trials else first
    require(all(expected[key]==a for key,a in status.items()), 'Starting merit')
    plan = dict(id=721, child=k, source=signature(), opening=canonical(header), first=first,
                start=init.src._array_sha(*v), reused=trials, current=status)
    return x, v, plan


def search(t, x, v, step, before):
    rows = []
    for i in range(PLAN['backtrack']+1):
        alpha = 2.**(-i)
        try:
            X,V,edits = feasible.trial(t,x,v,step,alpha)
            m = t.measure(X,V)
            require(np.isfinite([m['limit'],m['merit']]).all(), 'Finite trial')
        except EXCEPTIONS as err:
            rows.append(dict(alpha=alpha,error=type(err).__name__))
            continue
        rows.append(dict(alpha=alpha,edits=edits,**m))
        if m['merit'] < before['merit']:
            return X,V,m,rows
        del X,V
    return x,v,before,rows


def save(folder, number, v, status, history, previous):
    file = folder/f'step{number:02d}.npz'
    with file.open('xb') as f:
        np.savez(f,*v)
    item = dict(number=number, sha=digest(file), state=status, history=history, previous=previous)
    write_json(file.with_suffix('.json'),item)
    return item


def trace(row, status):
    rows = row['history']
    require(1<=len(rows)<=11 and [x['alpha'] for x in rows]==[2.**(-i) for i in range(len(rows))]
            and all(x.get('merit',np.inf)>=status['merit'] for x in rows[:-1])
            and rows[-1]['merit']<status['merit'] and
            all(rows[-1][k]==v for k,v in row['state'].items()), 'Original merit descent')


def resume(folder,t,x,v,plan):
    prev = digest(folder/'start.json')
    count = len(plan['reused'])
    status = plan['current']
    latest = None
    files = sorted(folder.glob('step*.json'))
    require(len(files)==len(list(folder.glob('step*.npz'))),'Paired checkpoints')
    for file in files:
        count += 1
        r = read(file)
        require(file.name==f'step{count:02d}.json' and r['number']==count and r['previous']==prev
                and digest(file.with_suffix('.npz'))==r['sha'], 'Ordered checkpoints')
        trace(r,status)
        status,prev,latest = r['state'],digest(file),file
    if latest:
        v = controls(latest.with_suffix('.npz'), r['sha'])
        x,v = t.init(6,v)
        require(status == t.measure(x,v), 'Rebuilt saved iterate')
    require(count<=18, 'Original update budget')
    return x,v,status,prev,count


def iterate(t,base,folder,x,v,plan,workers):
    x,v,status,prev,count = resume(folder,t,x,v,plan)
    clock('begin',plan['child'],count,status['limit'])
    direction = old.log.SchurView(t)
    code, trials, detail = 'iterations', [], ''
    parity = []
    with parallel._single_thread(), parallel._arena(t,6,workers,old.initialize,
                    (Path(base),parallel._signature(t))) as (pool,blocks,size):
        while count < PLAN['iterations'] and status['limit']>PLAN['internal']:
            parallel._layout(t,x,v)
            clock('direction',count+1)
            try:
                step = parallel.deep.backward(pool,direction,blocks,x,v)
            except EXCEPTIONS as error:
                code, detail = 'direction_error', type(error).__name__
                break
            try:
                n = parallel._parity(t,blocks,6,direction.block)
                require(n==12,'Every layer serial comparison')
                parity.append(n)
                X,V,m,rows = search(t,x,v,step,status)
            finally:
                del step
            if m['merit']>=status['merit']:
                code, trials = 'backtrack',rows
                break
            count += 1
            r = save(folder,count,V,m,rows,prev)
            trace(r,status)
            x,v,status,prev = X,V,m,digest(folder/f'step{count:02d}.json')
            clock('accepted',count,rows[-1]['alpha'],m['limit'],rows[-1]['edits'])
            del X,V
    if status['limit']<=PLAN['internal']:
        code = 'internal'
    require(plan['source']==signature(), 'Unchanged algorithm')
    result = dict(child=plan['child'],count=count,last=status,previous=prev,
                  code=code,failed_trials=trials,detail=detail,parity=parity,workers=workers)
    write_json(folder/'end.json',result)
    clock('end',plan['child'],code,count,status['limit'])


def audit(t,folder,x,v,plan):
    x,v,m,prev,count = resume(folder,t,x,v,plan)
    end = read(folder/'end.json')
    require((m,prev,count,plan['child'])==(end['last'],end['previous'],end['count'],end['child']),
            'Original final residual and numbered steps')
    checks = old.parent.solve.guard.verify(t,x,v)
    approved = old.parent.six.review.check_pair(checks,4,old.parent.six.EDGES)
    require(m['limit']==checks[0]['limit'] and sum(row['branches'] for row in checks)==1198368,
            'Two inherited signs, exact final residual')
    receipt = dict(edition='B',last=digest(folder/'end.json'),passed=approved,checks=checks)
    path = folder/'review.json'
    if not path.exists():
        write_json(path,receipt)
    require(read(path)==receipt,'Frozen B replay')
    clock('verified',end['child'],approved,count,m['limit'])


def run(base,root,out,k,action,workers):
    require((PLAN['id'],PLAN['depth'],PLAN['children'],PLAN['iterations'],PLAN['backtrack'],
             PLAN['internal'],PLAN['tol'])==(721,6,[4,5,6,7],18,10,1.e-10,1.e-8) and
            k in PLAN['children'] and not out.resolve().is_relative_to(ROOT), 'Signed experiment')
    folder = out/f'child{k}'
    require(folder.resolve()==out.resolve()/f'child{k}', 'Dedicated output')
    verify = action=='verify'
    t,start,seed,reg = init.source(base,root,k,'B' if verify else 'A')
    with init.six.d5.model.installed(t,'both'),old.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        t.s = start.copy()
        x,v,plan = inputs(t,root,k,seed,reg)
        del seed
        if not verify and not folder.exists():
            write_json(private_directory(folder)/'start.json',plan)
        require(read(folder/'start.json')==plan,'Same initial controls and code')
        if verify:
            audit(t,folder,x,v,plan)
        elif not (folder/'end.json').exists():
            iterate(t,base,folder,x,v,plan,workers)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for a in ('base','root','out'):
        parser.add_argument('--'+a,type=Path,required=True)
    parser.add_argument('--k',type=int,choices=PLAN['children'],required=True)
    parser.add_argument('--action',choices=['run','verify'],required=True)
    parser.add_argument('--workers',type=int,choices=range(1,9),default=5)
    run(**vars(parser.parse_args()))
