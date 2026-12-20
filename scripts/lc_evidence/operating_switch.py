"""Run production R7 policies on common release, sustained-switch and fresh tapes.

Only identical sign prefixes from identical initial stocks share an evaluation.
A failed residual remains in the record; a domain stop leaves its tail unvisited.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np

from . import firm_validation as stress, conditional_forks as locked
from .record import (check_hashes,digest,fingerprints,private_directory,
                     read,require,write_csv,write_json)

FILES = list(dict.fromkeys([*stress.FILES,stress.OUT,*locked.FILES,locked.ref.OUT,
                            Path(__file__).resolve()]))
PLAN = dict(names=['O114','R116'],groups=['release_35','release_53','release_61','release_66',
             'new_0','new_1','new_1.5','triples'],kernel=16,source=stress.PLAN,version='R7',
             batch=16,note='Compare on sign tapes only. Each policy starts from its own anchor, '
             'chooses actual production and generates its own future states. No correction.')


def cases():
    original = {k:(b,t) for k,b,t in stress.tapes()}
    return {k:original[k] for k in PLAN['groups']}


def follow(m,f,mod,b,tape,tag):
    n,T = tape.shape
    x = m.base.copy()
    x[18] *= b
    nxt = np.tile(x,(1,16,1))
    nxt[0,:,:4] += m.eps*np.array(m.p.shock_scales)
    prev = [list(range(n))]
    reason = Counter()
    bad,stopped = set(),set()
    rows = []
    total = 0
    for t in range(T):
        if not prev:
            break
        origin,blocks = stress.branches(prev,tape,t)
        current = np.array([nxt[j,s] for j,s in origin])
        keep,prev = [],[]
        for j in range(0,len(blocks),PLAN['batch']):
            g = current[j:j+PLAN['batch']]
            z,a = mod.evaluate(m,f,g)
            children = m.successors(g,z)
            require(len(g)==len(a) and children.shape==(len(g),16,len(x)),'All branches')
            for i,r in enumerate(a):
                ids = blocks[j+i]
                total += len(ids)
                ok = stress.verdict(r)
                stop = bool(r['raw'].get('message'))
                cause = '' if ok else ('domain' if stop else r['binding'] if
                    r['peak']>stress.PLAN['limit'] else 'margin' if r['floor']<=0 else 'settlement')
                if not ok:
                    reason[cause] += len(ids)
                    bad.update(ids)
                rows.append(dict(t=t,paths=json.dumps(ids),state=json.dumps(g[i].tolist(),allow_nan=False),
                       sign=origin[j+i][1],cause=cause,**{k:float(z[k][i]) for k in mod.FIELDS},
                       chosen=float(z['chosen'][i]),**stress.packed(r)))
                if stop:
                    stopped.update(ids)
                    continue
                keep.append(children[i])
                prev.append(ids)
        nxt = np.array(keep)
        if (t+1)%23==0:
            print(tag,t+1,len(rows),len(bad),flush=True)
    valid = [r for r in rows if r['cause']!='domain']
    return dict(requested=n*T,attempted=total,distinct=len(rows),missed=n*T-total,
           failures=sum(reason.values()),failed_nodes=sum(not r['valid'] for r in rows),
           failed_paths=len(bad),stopped=len(stopped),reasons=dict(reason),
           first=next((r['t'] for r in rows if not r['valid']),None),
           peak=max((float(r['peak']) for r in valid),default=None),
           floor=min((float(r['floor']) for r in valid),default=None),
           settlement=max((abs(float(r['settlement'])) for r in valid),default=None)),rows


def run(base,e,name,out,resume):
    file,m,f,mod = locked.open_model(base,e,name)
    require(np.all(m.eps[1::2,3]==1) and np.array_equal(m.prob,np.full(16,1/16)),'Shock coding')
    scope = cases()
    header = dict(sha256_lf=fingerprints(FILES),plan=PLAN,name=name,policy=digest(file),
                  shock=m.eps.tolist(),initial=m.base.tolist(),fields=list(mod.FIELDS),
                  tapes={k:dict(initial=b,signs=t.tolist()) for k,(b,t) in scope.items()})
    if resume:
        require(read(out/'start.json')==header and not (out/'audit.json').exists(),'Resume')
    else:
        private_directory(out)
        write_json(out/'start.json',header)
    results = {}
    start = monotonic()
    for k,(b,tape) in scope.items():
        target = out/(k+'.csv')
        report = target.with_suffix('.json')
        if not report.exists():
            v,rows = follow(m,f,mod,b,tape,k)
            write_csv(target,rows)
            write_json(report,dict(group=k,digest=digest(target),**v))
        v = read(report)
        require(v['group']==k and v['digest']==digest(target),'Records')
        results[k] = v
        print(name,k,v['peak'],v['failures'],round(monotonic()-start,1),flush=True)
    check_hashes(header,FILES)
    require(digest(file)==header['policy'],'Immutable')
    write_json(out/'audit.json',dict(**header,groups=results))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','e','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--name',choices=PLAN['names'],required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
