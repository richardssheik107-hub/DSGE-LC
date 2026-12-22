"""Targeted boundary tests for the two-center frozen rule, preserving single-center records."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import wealth_tail_blend as blend
from .record import digest,fingerprints,finish,private_directory,require

runs = blend.runs
FILES = [*blend.FILES,Path(__file__).resolve()]
PLAN = dict(name='split',blend=blend.PLAN,base=runs.PLAN,seed=202612231042,
            periods=96,random_from=60,reverse_from=68,
            checks=[0,34,68,95],limit=runs.PLAN['limit'],settlement=runs.PLAN['settlement'],
            note='Use every constant sign, then separate late reversal and random release tapes. '
                 'Direct two-step checks on path zero of every group. No refitting.')


def tapes():
    base = np.broadcast_to(np.arange(16)[:,None],(16,PLAN['periods']))
    # First row of the extra tapes starts at sign 4, to exercise the overlap
    # during a prolonged adverse history. All sign rows remain represented.
    s = np.roll(base,-4,axis=0)
    yield 'matched',base
    alt = s.copy()
    alt[:,PLAN['reverse_from']:] = 15-alt[:,PLAN['reverse_from']:]
    yield 'reverse68',alt
    cut = PLAN['random_from']
    fresh = np.random.default_rng(PLAN['seed']).integers(16,size=(len(s),PLAN['periods']-cut))
    yield 'random60',np.column_stack([s[:,:cut],fresh])


def module():
    mod = runs.module(PLAN['name'])
    mod.PLAN,mod.FILES,mod.tapes = PLAN,FILES,tapes
    return mod


def load(root,old,center):
    mod = module()
    m,path,sha = mod.frozen(PLAN['name'],root/'政策',old)
    other = center/'order6.npz'
    b = blend.centers.engine(PLAN['name']).load(other)
    policy = blend.Dual(runs.wt.Rule(m),runs.wt.Rule(b))
    ids = dict(primary=sha,extra=digest(other),
               tables=[runs.table_signature(p.tables) for p in policy.policies],
               series=[p.meta for p in policy.policies])
    return m,policy,ids


def run(root,old,center,out):
    private_directory(out)
    mod = module()
    op = mod.au.replay()
    op.PLAN = dict(op.PLAN,direct=PLAN['checks'])
    m,policy,ids = load(root,old,center)
    report = dict(name=PLAN['name'],policy=ids['primary'],ids=ids,sha256_lf=fingerprints(FILES),
                  plan=PLAN,groups={},direct=[],additional={})
    log,draws = [],[]
    for tag,tape in tapes():
        samples,probes = [],[]
        result = op.follow(m,policy,'anchor',1.,tape,samples,probes)
        report['groups'][tag] = result
        if tag=='matched':
            report['direct'] = probes
        else:
            report['additional'][tag] = probes
        for row in samples:
            row['tag'] = tag
            row['raw'] = json.dumps(row['raw'],allow_nan=False)
            for key in ('forecast','premium','basis'):
                row.setdefault(key,None)
        log.extend(samples)
        draws.extend(dict(tag=tag,path=i,signs=json.dumps(seq.tolist()))
                     for i,seq in enumerate(tape))
        print(tag,result['passed'],tape.size,result['peak'],result['first'],flush=True)
    report['accepted'] = mod.passed(report)
    require(ids['tables']==[runs.table_signature(p.tables) for p in policy.policies] and
            fingerprints(FILES)==report['sha256_lf'],'Changed during evaluation')
    return finish(out,mod.validate(report),{'rows.csv':log,'tapes.csv':draws})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','old','center','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    run(**vars(cli.parse_args()))
