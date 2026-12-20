"""Antithetic complete histories. Preserve the original four-sign marginal law."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import monotonic

import numpy as np

from . import conditional_forks as forks
from .record import (check_hashes,digest,finish,fingerprints,private_directory,
                     read,require,write_csv,write_json)

FILES = [*forks.FILES,Path(__file__).resolve()]
PLAN = dict(models=forks.PLAN['ids'],seeds=16,horizon=69,seed=202612206301,
            masks=[list(z)+[1] for z in product([1,-1],repeat=3)],initial=1.,
            windows=[[35,63],[37,64]],limit=1.e-8,settle=1.e-12,order='R7',
            note='For each independent history reverse any subset of all demand, materials '
                 'and investment news at every date, retaining collateral. All eight paths '
                 'per group have the specified marginal law. Not eight independent histories.')


def tapes(eps):
    a = np.asarray(eps)
    require(a.shape==(16,4) and len(np.unique(a,axis=0))==16 and np.all(abs(a)==1.),'Kernel')
    rng = np.random.default_rng(PLAN['seed'])
    base = rng.integers(16,size=(PLAN['seeds'],PLAN['horizon']))
    expanded = a[base][:,None]*np.array(PLAN['masks'])[None,:,None]
    index = (expanded[...,None,:]==a).all(axis=-1).argmax(axis=-1)
    require(np.array_equal(a[index],expanded) and np.array_equal(index[:,0],base),'Sign encoding')
    return index


def run(base,e,name,out,resume):
    file,m,f,mod = forks.open_model(base,e,name)
    full = tapes(m.eps)
    header = dict(sha256_lf=fingerprints(FILES),plan=PLAN,model=name,policy=digest(file),
                  eps=m.eps.tolist(),tapes=full.tolist(),scales=list(m.p.shock_scales),
                  rho=list(m.p.shock_persistence),base=m.base.tolist())
    if resume:
        require(read(out/'start.json')==header and not (out/'audit.json').exists(),'Resume')
    else:
        private_directory(out)
        write_json(out/'start.json',header)
    blocks = []
    start = monotonic()
    for i,tape in enumerate(full):
        path = out/f'bundle{i:02}.csv'
        meta = path.with_suffix('.json')
        if not meta.exists():
            data = []
            stat = mod.follow(m,f,'history',PLAN['initial'],tape,data,[])
            for row in data:
                row['raw'] = json.dumps(row['raw'],allow_nan=False)
            write_csv(path,data)
            write_json(meta,dict(id=i,summary=stat,sha256=digest(path)))
        v = read(meta)
        require(v['id']==i and v['sha256']==digest(path),'Bundle consistency')
        blocks.append(v)
        print(name,i,v['summary']['passed'],v['summary']['peak'],round(monotonic()-start,1),flush=True)
    check_hashes(header,FILES)
    require(digest(file)==header['policy'],'Frozen')
    return finish(out,dict(**header,blocks=blocks),{})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--name',choices=PLAN['models'],required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
