"""Independent tape generation and frozen validation for the globally projected policies."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import feed_projection as pr
from .record import digest, fingerprints, finish, private_directory, require

fp = pr.fp
FILES = [*pr.FILES,Path(__file__).resolve()]
PLAN = dict(projected=pr.PLAN,base=fp.a.driver(6).PLAN,linked='Never update regression or coefficients during evaluation.')


def tapes():
    yield from fp.a.driver(6).tapes()
    require(pr.PLAN['seed'] not in [fp.PLAN['seed'],*fp.PLAN['reserved']],'New seed')
    yield 'holdout',np.random.default_rng(pr.PLAN['seed']).integers(
        16,size=(pr.PLAN['new_paths'],pr.PLAN['new_horizon']))


def row_key(x):
    return np.round(x,11).astype('<f8').tobytes()


def run(root,src,fit,key,out):
    private_directory(out)
    m,f,rec = pr.load_rule(key,fit,root)
    training = src/key/'projection.npz'
    require(digest(training)==rec['sample'],'Training source')
    with np.load(training,allow_pickle=False) as z:
        skip = pr.PLAN['burn']*fp.PLAN['paths']
        signatures = {row_key(x) for x in z['states'][skip:]}
    v = dict(plan=PLAN,key=key,policy=rec['policy'],solution=rec['correction'],
             manifest=digest(fit/key/'metadata.json'),sha256_lf=fingerprints(FILES),
             groups={},direct=[],additional=[],overlap={},metrics=rec['metrics'])
    log,signs = [],[]
    mod = fp.a.driver(6)
    for tag,tape in tapes():
        samples = []
        engine = mod.au.replay()
        check = 'anchor' if tag in ('matched','holdout') else tag
        direct = v['additional' if tag=='holdout' else 'direct']
        group = engine.follow(m,f,check,1.,tape,samples,direct)
        v['overlap'][tag] = sum(row_key(json.loads(row['state'])) in signatures for row in samples)
        for r in samples:
            r['tag'] = tag
            r['raw'] = json.dumps(r['raw'],allow_nan=False)
            for k in ('forecast','basis','premium'):
                r.setdefault(k,None)
        v['groups'][tag] = group
        print(key,tag,group['passed'],tape.size,group['peak'],group['first'],flush=True)
        log.extend(samples)
        signs.extend(dict(tag=tag,path=i,signs=json.dumps(s.tolist())) for i,s in enumerate(tape))
    require(digest(root/key/'order6.npz')==rec['policy'] and digest(fit/key/'rule.npz')==rec['correction'],
            'Frozen input')
    v['original_pass'] = bool(mod.passed(v))
    ok = mod.passed(dict(v,direct=v['additional']))
    v['accepted'] = bool(v['original_pass'] and ok and
        v['groups']['holdout']['passed']==pr.PLAN['new_horizon']*pr.PLAN['new_paths'] and
        not any(v['overlap'].values()))
    return finish(out,v,{'rows.csv':log,'tapes.csv':signs})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','src','fit','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--key',choices=fp.PLAN['cases'],required=True)
    q = p.parse_args()
    run(q.root,q.src,q.fit,q.key,q.out)
