"""#654. Re-initialize every terminal control, then re-solve every equation at depth six."""
from contextlib import contextmanager
import argparse
import hashlib
from pathlib import Path
import numpy as np
from . import dispatch_warm_start as warm, dispatch_uniform_solve as old
from . import live_continuation as continuation
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

REG = ROOT/'references/lc_evidence_dispatch_warm_20261228.json'
FILES = list(dict.fromkeys([*old.FILES,*warm.FILES,*continuation.FILES,REG,Path(__file__).resolve()]))
six,tp = old.six,old.tp


def prepare(base,root,pair,edition):
    require(pair in (4,5) and edition in ('A','B') and read(REG)['id']==654 and
            not root.resolve().is_relative_to(ROOT) and
            (continuation.P['iterations'],continuation.P['backtrack'],continuation.P['internal'])==
            (18,10,warm.TOL),'Same dynamic corrector and private archives')
    stamp = fingerprints(FILES)
    folder = root/'runs636'/f'pair{pair}'
    if pair==4:
        t,key,v,tag = old.previous.prepare(base,root,edition)
    else:
        t,key,v,tag = old.prepare(base,root,pair,edition)
    sha = read(folder/'trial.json')['sha']
    require(tag['source']==digest(root/f'violation637_{pair}.json') and digest(folder/'tree.npz')==sha
            and len(v)==7 and len(v[-1])==8**6 and t.lam==1. and key['sign']==2*pair+1,
            'Authentic original tree, signed cover and full shock scale')
    with six.d5.model.installed(t,'both'),tp.terminal(t),np.errstate(all='raise',under='ignore'):
        x,v = t.init(6,v)
        six.layout(x,v)
        w,report = warm.initialize(t,x[-1],v[-1])
        v = [*v[:-1],w]
        require(report['initial']>=tag['initial_peak']-1.e-12,'Prior projection error found')
        report['control_sha'] = hashlib.sha256(w.tobytes()).hexdigest()
        first = t.measure(x,v)
        require(abs(max(first['raw'][-1],first['score'][-1])-report['limit'])<=1.e-12,
                'Full transition and leaf error agree')
    head = dict(id=654,pair=pair,source=tag['source'],parent_sha=sha,sha256_lf=stamp,
                prior=digest(folder/'review.json'),offending=tag['offending'],derivative=tag['derivative'],
                initialization=report,first=first)
    print('warm',edition,pair,report,'combined',first['limit'],flush=True)
    return t,key,v,head


@contextmanager
def snapshots(t,place,folder):
    """Before each new elimination preserve the prior accepted iterate, never a line-search trial."""
    original = t.eliminate
    def record(x,v):
        j = len(t.trace)-1
        require(0<=j<18 and t.trace[0]['alpha']==0.,'Known solver trace')
        if j==0:
            require(dict(alpha=0.,**read(folder/'registration.json')['first'])==t.trace[0],
                    'Corrector uses the complete initialized tree')
        path = place/f'step{j:02d}.npz'
        with path.open('xb') as f:
            np.savez(f,**{k+str(i):a for k,seq in (('x',x),('v',v)) for i,a in enumerate(seq)})
        write_json(path.with_suffix('.json'),dict(step=j,sha=digest(path),trace=t.trace,
                   source=digest(folder/'registration.json')))
        print('checkpoint',j,t.trace[-1]['limit'],flush=True)
        return original(x,v)
    t.eliminate = record
    try:
        yield
    finally:
        t.eliminate = original


def run(base,root,pair,action,workers):
    require(action in ('run','verify') and workers in range(1,9),'A solve or B review')
    verify = action=='verify'
    folder = root/'runs654'/f'pair{pair}'
    backup = root/'steps654'/f'pair{pair}'
    for d in (folder,backup):
        require(d.resolve()==root.resolve()/d.parent.name/d.name,'Dedicated storage outside repository')
    t,key,v,head = prepare(base,root,pair,'B' if verify else 'A')
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',head)
    require(read(folder/'registration.json')==head,'Exact initial tree replay')
    require(head['initialization']['converged'],'Failed initializer retained, no downstream solve')
    with six.d5.model.installed(t,'both'),tp.terminal(t):
        if not verify and not (folder/'trial.json').exists():
            private_directory(backup)
            with tp.installed(t,base,'both',workers) as counts, snapshots(t,backup,folder):
                six.correct(t,folder,v)
            write_json(folder/'kernel.json',dict(workers=workers,counts=counts))
        del v
        trial = read(folder/'trial.json')
        require(trial['trace'][0]==dict(alpha=0.,**head['first']),'Initial trace independent replay')
        require(read(folder/'kernel.json')['counts']['updates']==len(list(backup.glob('step*.json'))),
                'Every Schur derivative has one saved input')
        for j in range(read(folder/'kernel.json')['counts']['updates']):
            path = backup/f'step{j:02d}.npz'
            require(read(path.with_suffix('.json'))==dict(step=j,sha=digest(path),trace=trial['trace'][:j+1],
                        source=digest(folder/'registration.json')),'Full saved checkpoint sequence')
        result = old.inspect(t,folder,key)
    require(head['sha256_lf']==fingerprints(FILES),'Stable code through both passes')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',result)
    require(read(folder/'audit.json')==result,'Independent reconstruction on all signed branches')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'),passed=result['passed']))
        six.signed(folder,head)
    print('sealed',pair,action,result['passed'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','root'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--pair',type=int,choices=(4,5),required=True)
    p.add_argument('--action',choices=('run','verify'),required=True)
    p.add_argument('--workers',type=int,default=6,choices=range(1,9))
    run(**vars(p.parse_args()))
