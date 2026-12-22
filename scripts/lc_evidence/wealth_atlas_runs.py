"""Frozen three-chart runs, with explicit complete trajectories and disjoint receipts."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import wealth_atlas as atlas, wealth_tail_dual as old_dual
from .record import fingerprints,finish,private_directory,require

FILES = list(dict.fromkeys([*atlas.FILES,*old_dual.FILES,Path(__file__).resolve()]))
PLAN = dict(atlas=atlas.PLAN,months=120,reversals=[34,68],cycle_after=60,interval=6,
            release_prefix=96,release_seed=old_dual.PLAN['seed'],extension_seed=202612231101,
            fresh_seed=202612231102,paths=16,checks=[0,34,59,60,66,68,95,119],
            limit=atlas.runs.PLAN['limit'],settlement=atlas.runs.PLAN['settlement'],
            note='Every sign, no favorable row selection. Extra groups shift the first sign to '
                 '4 before reversing, alternating or releasing. A fresh tape starts at the anchor. '
                 'The supplied old 69 and 96 month tapes remain exact prefixes. All rows retained.')


def tapes():
    P = PLAN
    T = P['months']
    n = P['paths']
    t = np.arange(T)
    constant = np.broadcast_to(np.arange(n)[:,None],(n,T))
    shifted = np.roll(constant,-4,axis=0)
    yield 'constant',constant
    early,late = P['reversals']
    yield 'turn34',np.where(t<early,constant,15-constant)
    yield 'turn68',np.where(t<late,shifted,15-shifted)
    start = P['cycle_after']
    flip = (t>=start)&(((t-start)//P['interval'])%2==0)
    yield 'cycle',np.where(flip,15-shifted,shifted)
    previous = dict(old_dual.tapes())['random60']
    require(previous.shape==(n,P['release_prefix']) and old_dual.PLAN['seed']==P['release_seed'],
            'Release prefix')
    tail = np.random.default_rng(P['extension_seed']).integers(n,size=(n,T-previous.shape[1]))
    yield 'release',np.column_stack([previous,tail])
    yield 'fresh',np.random.default_rng(P['fresh_seed']).integers(n,size=(n,T))


def module(name,tag):
    mod = atlas.runs.module(name)
    mod.PLAN,mod.FILES = PLAN,FILES
    mod.tapes = lambda:[(tag,dict(tapes())[tag])]
    return mod


def run(name,root,old,charts,out,one=None):
    m,rule,meta = atlas.load(name,root,old,charts)
    initial = fingerprints(FILES)
    for tag,tape in tapes():
        if one is not None and tag!=one:
            continue
        directory = out/name/tag
        private_directory(directory)
        mod = module(name,tag)
        op = mod.au.replay()
        op.PLAN = dict(op.PLAN,direct=PLAN['checks'])
        log,direct = [],[]
        result = op.follow(m,rule,'anchor',1.,tape,log,direct)
        report = dict(name=name,policy=meta['primary'],ids=meta,sha256_lf=initial,plan=PLAN,
                      groups={tag:result},direct=direct)
        report['accepted'] = mod.passed(report)
        for row in log:
            row['tag'] = tag
            row['raw'] = json.dumps(row['raw'],allow_nan=False)
            for key in ('forecast','premium','basis'):
                row.setdefault(key,None)
        draws = [dict(tag=tag,path=i,signs=json.dumps(seq.tolist())) for i,seq in enumerate(tape)]
        require(atlas.ids(rule)==meta['tables'] and fingerprints(FILES)==initial,'Modified policy')
        finish(directory,mod.validate(report),{'rows.csv':log,'tapes.csv':draws})
        print(name,tag,result['passed'],tape.size,result['peak'],result['first'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=atlas.centers.PLAN['versions'],required=True)
    cli.add_argument('--one',choices=list(dict(tapes())))
    for key in ('root','old','charts','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    run(**vars(cli.parse_args()))
