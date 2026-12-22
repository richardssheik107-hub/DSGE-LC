"""Frozen replay. Input T6 bytes, transformation source and re-expanded tables all signed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import wealth_tail as wt
from .record import (digest,fingerprints,finish,private_directory,read,require)

dr = wt.tail.dr
dp = dr.dp
FILES = list(dict.fromkeys([*wt.tail.FILES,wt.tail.OUT,Path(wt.__file__).resolve(),
                            Path(__file__).resolve()]))
PLAN = dict(names=['split','pool'],base=dp.PLAN,stress=dr.PLAN,
            new_seed=202612230410,new_paths=16,new_months=120,extension=96,
            checks=[0,34,68],limit=dp.PLAN['limit'],settlement=dp.PLAN['settlement'],
            powers=list(wt.rat.POWERS),owners=list(wt.rat.OWNERS),order=6,
            note='R6, same frozen rule every time. First 69 months include all old histories. '
                 'Extra stress months are a separate extrapolation. No resets or clipping. '
                 'Initial probes examined T6 states at indices 0,28,42,56,68 before replay.')


def tapes():
    yield from dp.tapes()
    for tag,old in dr.tapes():
        longer = np.broadcast_to(old[:,-1:],(len(old),PLAN['extension']-old.shape[1]))
        yield ('constant' if tag=='matched' else tag),np.column_stack([old,longer])
    yield 'fresh',np.random.default_rng(PLAN['new_seed']).integers(
        16,size=(PLAN['new_paths'],PLAN['new_months']))


def table_signature(tables):
    h = hashlib.sha256()
    for t in tables:
        h.update(np.array(t.shape,dtype='<i8').tobytes())
        h.update(np.asarray(t,dtype='<f8').tobytes())
    return h.hexdigest()


def module(name):
    require(name in PLAN['names'],'Case')
    mod = dr.driver(name)
    mod.PLAN,mod.FILES,mod.tapes = PLAN,FILES,tapes
    return mod


def run(name,root,old,out):
    private_directory(out)
    mod = module(name)
    op = mod.au.replay()
    m,path,sha = mod.frozen(name,root/'政策',old)
    require(sha==wt.tail.validate(read(wt.tail.OUT))['cases'][name]['policy'],'Old policy')
    rule = wt.Rule(m)
    report = dict(name=name,policy=sha,sha256_lf=fingerprints(FILES),plan=PLAN,
                  series=rule.meta,transformed=table_signature(rule.tables),groups={},direct=[],
                  additional={})
    log,draws = [],[]
    for tag,tape in tapes():
        samples,probes = [],[]
        if tag!='impact':
            op.PLAN = dict(op.PLAN,direct=sorted(set(PLAN['checks']+[tape.shape[1]-1])))
        result = op.follow(m,rule,'impact' if tag=='impact' else 'anchor',1.,tape,samples,probes)
        report['groups'][tag] = result
        if tag=='matched':
            report['direct'] = probes
        elif tag!='impact':
            report['additional'][tag] = probes
        for row in samples:
            row['tag'] = tag
            row['raw'] = json.dumps(row['raw'],allow_nan=False)
            for key in ('forecast','premium','basis'):
                row.setdefault(key,None)
        log.extend(samples)
        draws.extend(dict(tag=tag,path=i,signs=json.dumps(seq.tolist()))
                     for i,seq in enumerate(tape))
        print(name,tag,result['passed'],tape.size,result['peak'],result['first'],flush=True)
    # The inherited check combines matched direct probes and all rows.
    # The final report checks each other direct probe independently as well.
    report['accepted'] = mod.passed(report)
    require(sha==digest(path) and table_signature(rule.tables)==report['transformed'] and
            fingerprints(FILES)==report['sha256_lf'],'Changed during evaluation')
    return finish(out,mod.validate(report),{'rows.csv':log,'tapes.csv':draws})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','old','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--name',choices=PLAN['names'],required=True)
    run(**vars(cli.parse_args()))
