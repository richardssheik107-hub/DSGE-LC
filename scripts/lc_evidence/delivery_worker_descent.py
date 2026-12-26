"""#582. Separate globalization diagnostic for numerical failures remaining after #577."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np

from . import delivery_worker_extension as extension
from .record import ROOT, digest, read, check_hashes, fingerprints, require, write_json, private_directory

w = extension.w
REG = ROOT/'references/lc_evidence_delivery_worker_descent_20261226.json'
PLAN = read(REG)
FILES = list(dict.fromkeys([*extension.FILES, REG, Path(__file__).resolve()]))


def rule(a, b, step, alpha):
    return (0. < alpha <= 1. and 0. <= step <= PLAN['step']
            and b['limit'] <= max(w.RAW, PLAN['guard']*a['limit'])
            and 0. <= b['squares'] <= (1.-2.*PLAN['sufficient']*alpha)*a['squares'])


def measure(t, x, v):
    metric = t.measure(x, v)
    squares, binding, masks, columns = [], [], [], []
    for j,(state,u) in enumerate(zip(x,v,strict=True)):
        z = t.allocation(state,u)
        if j == 4:
            r = t.residual(state,u)
            row = w.kkt.LEAF_ROW
        else:
            future = t.allocation(x[j+1],v[j+1])
            r = t.equations(state,z,future,True)
            row = w.kkt.DYNAMIC_ROW
        require(r.shape == (8**j, 32) and np.isfinite(r).all() and
                abs(float(np.max(abs(r)))-metric['score'][j]) <= 1.e-10*max(1.,metric['score'][j]),
                'Original scaled rows including the two pricing equations')
        squares.append(float(np.square(r).sum()/len(r)))
        columns.append(int(np.max(np.abs(r),axis=0).argmax()))
        # The projected row equals normalized slack on a binding face, including ties.
        mask = (r[:,row] == w.kkt.slack(t,z)/t.m.c0.output)
        binding.append(int(mask.sum()))
        masks.append(sha256(np.packbits(mask).tobytes()).hexdigest())
    return dict(**metric, squares=sum(squares), layers=squares, columns=columns,
                worker_faces=binding, masks=masks)


def solve(t, seed):
    x,v = t.init(4,[u.copy() for u in seed])
    trace = [dict(alpha=0., step=0., **measure(t,x,v))]
    reason = 'cap'
    errors = (ArithmeticError, RuntimeWarning, ValueError, np.linalg.LinAlgError)
    with w.fast.accelerated(t):
        for n in range(PLAN['iterations']):
            if trace[-1]['limit'] <= PLAN['internal']:
                reason = 'internal'
                break
            try:
                change = t.eliminate(x,v)
            except errors as exc:
                reason = type(exc).__name__
                break
            for j in range(PLAN['halvings']+1):
                alpha = .5**j
                try:
                    X,V = t.trial(x,v,change,alpha)
                    step = max(float(abs(a[:,:24]-b[:,:24]).max()) for a,b in zip(V,v,strict=True))
                    if step > PLAN['step']:
                        continue
                    q = measure(t,X,V)
                except errors:
                    continue
                if rule(trace[-1],q,step,alpha):
                    x,v = X,V
                    trace.append(dict(alpha=alpha,step=step,**q))
                    print('descent',n,alpha,q['limit'],q['squares'],flush=True)
                    break
            else:
                reason = 'no_step'
                break
            del change
    if trace[-1]['limit'] <= PLAN['internal']:
        reason = 'internal'
    return x,v,trace,reason


def eligible(base,i,m,lane):
    old,prior,path = extension.folders(base,i,m,lane)
    source = read(path/'index.json')
    review = read(path/'review.json')
    check_hashes(source,extension.FILES)
    require(source['id']==577 and source['source']==digest(prior/'index.json') and
            review['first']==digest(path/'index.json'), 'Signed #577 inputs')
    cases = []
    for r,h in zip(source['items'],review['checks'],strict=True):
        d,k = r['day'],r['pair']
        dest = path/d/f'pair{k}'
        a,b = read(dest/'audit.json'),read(dest/'check.json')
        require((d,k) in w.pairs(lane) and r['receipt']==digest(dest/'audit.json')
                and h==digest(dest/'check.json') and w.accepted(a,b['checks'])==b['passed'],
                'Each second-stage candidate accounted for')
        if extension.resolved(a,b)=='numerical':
            cases.append((d,k,r['receipt']))
    require(len(set(cases))==len(cases), 'Unique residual failures')
    return cases


def folder(base,i,m,lane):
    return w.src.path(base/'下降复查582',i,m,lane)


def execute(base,ix,mode,lane,action):
    base = base.resolve()
    require(not base.is_relative_to(ROOT) and PLAN['id']==582, 'Separate diagnostic archive')
    cases = eligible(base,ix,mode,lane)
    output = folder(base,ix,mode,lane)
    require(output.resolve().is_relative_to(base), 'Archive only')
    proof = fingerprints(FILES)
    verify = action=='verify'
    old,prior,after = extension.folders(base,ix,mode,lane)
    if cases:
        t,source,stamp,_,_ = w.src.prepare(base,ix,mode,'B' if verify else 'A')
        require(stamp==read(prior/'index.json')['history'], 'Original measurement and proposal')
    records, checks = [], []
    for d,k,h in cases:
        key,_,v = source(d,k)
        start = old/d/f'pair{k}'
        earlier = prior/d/f'pair{k}'/'audit.json'
        original,_ = w.src.load(t,start,key,False)
        previous = read(earlier)
        require(digest(earlier)==read(after/d/f'pair{k}'/'audit.json')['original']
                and w.key_for(key,original,start)['seed']==previous['seed'] and not previous['preserved']
                and previous['original']==digest(start/'audit.json'), 'Identical #575 initial controls')
        p = output/d/f'pair{k}'
        require(p.resolve().is_relative_to(output.resolve()), 'No redirected trial folder')
        seed = w.arrays(start/'direct.npz',previous['seed'])[1] if previous['seed'] else v
        t.s = w.src.root(t,key,1.)
        meta = dict(day=d, sign=key['sign'], seed=previous['seed'], original=h, preserved=False)
        if not verify and not (p/'audit.json').exists():
            private_directory(p)
            with w.kkt.installed(t), np.errstate(all='raise', under='ignore'):
                X,V,trace,reason = solve(t,seed)
            artifact = w.src.old.a.s.deep.snapshot(p/'worker.npz',X,V)
            write_json(p/'audit.json',dict(**meta,trace=trace,reason=reason,
                                          limit=trace[-1]['limit'],artifact=artifact))
        rec,values = w.load(t,p,key,meta,None,verify)
        trace = rec['trace']
        require(trace[0]['limit']==previous['trace'][0]['limit']
                and 1<=len(trace)<=PLAN['iterations']+1
                and all(rule(a,b,b['step'],b['alpha']) for a,b in zip(trace,trace[1:])),
                'Original start and sufficient decrease at every stored step')
        records.append(dict(day=d,pair=k,receipt=digest(p/'audit.json')))
        if verify:
            with w.kkt.installed(t):
                initial = measure(t,*t.init(4,[u.copy() for u in seed]))
                require(all(initial[k]==trace[0][k] for k in initial), 'Initial full row identity')
                z = measure(t,*values)
                require(all(z[k]==trace[-1][k] for k in z), 'Final original equations')
            verdict = w.review(t,key,rec,values)
            if not (p/'check.json').exists():
                write_json(p/'check.json',verdict)
            require(read(p/'check.json')==verdict,'Independent full-support review')
            checks.append(digest(p/'check.json'))
        print(action,d,k,rec['reason'],rec['limit'],flush=True)
    require(proof==fingerprints(FILES), 'No changes in solver or test')
    seal = dict(id=582,ix=ix,mode=mode,lane=lane,sha256_lf=proof,source=digest(after/'review.json'),
                items=records)
    checks_dir = output/'certified'
    require(checks_dir.resolve().is_relative_to(output.resolve()), 'Local receipt directory')
    dest = checks_dir/'index.json'
    if not verify and not dest.exists():
        private_directory(checks_dir)
        write_json(dest,seal)
    require(read(dest)==seal, 'Retain every signed attempt')
    if verify:
        reviewed = dict(first=digest(dest),checks=checks)
        if not (checks_dir/'review.json').exists():
            write_json(checks_dir/'review.json',reviewed)
        require(read(checks_dir/'review.json')==reviewed,'No changed verdict')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--lane',type=int,choices=(0,1),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    execute(**vars(cli.parse_args()))
