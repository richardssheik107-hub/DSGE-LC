"""#670. Roll the first repaired pair, with a new projected terminal layer only."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_renew_prepare as init, dispatch_renew_guard as guard
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

FILES=list(dict.fromkeys([*init.FILES,*guard.FILES,Path(__file__).resolve()]))
six,tp=init.six,init.tp


def inspect(t,folder):
    trial=read(folder/'trial.json')
    six.trace(trial)
    result=dict(trial=digest(folder/'trial.json'),kernel=digest(folder/'kernel.json'))
    require(('error' in trial)!=('sha' in trial),'One result')
    if 'error' in trial:
        return dict(result,passed=False,error=trial['error'])
    x,v=six.load(folder/'tree.npz',trial['sha'])
    checks=guard.verify(t,x,v)
    passed=six.review.check_pair(checks,4,six.EDGES)
    require(checks[0]['limit']==trial['trace'][-1]['limit'],'Full trial repeated')
    return dict(result,passed=passed,checks=checks)


def checkpoints(folder,backup,head):
    trial=read(folder/'trial.json')
    require(trial['trace'][0]==dict(alpha=0.,**head['first']),'Reproduced initialization')
    counts=read(folder/'kernel.json')['counts']
    n=len(list(backup.glob('step*.json')))
    # A failed elimination can have saved its input without returning an update.
    require(n-counts['updates'] in ((0,1) if 'error' in trial else (0,))
            and n==len(list(backup.glob('step*.npz')))
            and n in (len(trial['trace'])-1,len(trial['trace'])) and n<=18
            and (counts['updates']==0 or counts['parity_blocks']==12),'Complete depth-six Schur checkpoints')
    for j in range(n):
        path=backup/f'step{j:02d}.npz'
        require(read(path.with_suffix('.json'))==dict(step=j,sha=digest(path),trace=trial['trace'][:j+1],
                source=digest(folder/'registration.json')),'Bound every accepted Newton input')


def run(base,root,child,action,workers):
    require(action in ('run','verify') and workers in range(1,9),'Solve or independent verification')
    verify=action=='verify'
    folder=root/'runs670'/f'child{child}'
    backup=root/'steps670'/f'child{child}'
    for d in (folder,backup):
        require(d.resolve()==root.resolve()/d.parent.name/d.name,'Dedicated archive')
    stamp=fingerprints(FILES)
    t,opening,seed,registration=init.source(base,root,child,'B' if verify else 'A')
    with six.d5.model.installed(t,'both'),tp.terminal(t):
        t.s=opening.copy()
        with np.errstate(all='raise',under='ignore'):
            v,header=init.initial(t,seed,registration,init.folder(root,child))
        head=dict(id=670,sha256_lf=stamp,initial=header,first=header['first'])
        if not verify and not folder.exists():
            write_json(private_directory(folder)/'registration.json',head)
        require(read(folder/'registration.json')==head,'Signed inherited trial')
        print('interior and terminal',child,action,head['first']['limit'],flush=True)
        if not verify and not (folder/'trial.json').exists():
            private_directory(backup)
            with tp.installed(t,base,'both',workers) as counts,init.src.warm.snapshots(t,backup,folder):
                six.correct(t,folder,v)
            write_json(folder/'kernel.json',dict(workers=workers,counts=counts))
        del v
        checkpoints(folder,backup,head)
        result=inspect(t,folder)
    require(stamp==fingerprints(FILES),'Frozen source at both stages')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',result)
    require(read(folder/'audit.json')==result,'Independent review of the stored continuation')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'),passed=result['passed']))
        six.signed(folder,head)
    print('sealed',child,action,result['passed'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('base','root'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--child',type=int,choices=range(8),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    cli.add_argument('--workers',type=int,choices=range(1,9),default=6)
    run(**vars(cli.parse_args()))
