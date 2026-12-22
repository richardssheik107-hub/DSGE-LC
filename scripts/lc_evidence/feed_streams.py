"""Antithetic histories. Flip whole independent sign streams, never switch a term of the model."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import feed_projected_tail as pt
from .record import check_hashes,digest,fingerprints,finish,private_directory,read,require

ft,pa = pt.ft,pt.pa
FILES = [*pt.FILES,Path(__file__).resolve()]
SIGNS = np.array(list(product([-1,1],repeat=3)),dtype=int)
RULES = {k:'projection' if k in pa.fp.PLAN['cases'] else 'T6' for k in ft.a.fj.CASES}
PLAN = dict(rules=RULES,seeds=[202612236101,202612236102],per_seed=8,per_block=4,
            months=69,checks=[0,34,68],order=SIGNS.tolist(),groups=[[0],[1],[2,3]],
            description='Antithetic copies of independent 69-month streams. No resampling or screening. '
                        'Every batch and all probe branches must pass for a design to enter the comparison.')


def tapes():
    for seed in PLAN['seeds']:
        seq = np.random.default_rng(seed).integers(16,size=(PLAN['per_seed'],PLAN['months']))
        switches = (SIGNS<0)@np.array([8,4,3])
        for b in range(0,len(seq),PLAN['per_block']):
            block = seq[b:b+PLAN['per_block']]
            panel = np.bitwise_xor(block[:,None],switches[None,:,None])
            yield str(seed)+'_'+str(b),panel.reshape(-1,PLAN['months'])


def rule(root,key):
    lib = root/'原料随机'
    if RULES[key]=='projection':
        m,f,r = pa.pr.load_rule(key,root/'原料投影政策',lib)
        old = read(root/'原料投影冻结'/key/'audit.json')
        check_hashes(old,pa.FILES)
        require(old['accepted'] and old['policy']==r['policy'] and old['solution']==r['correction'],'Projection')
        return m,f,r['policy'],r['correction']
    m,f,sha = ft.source(lib,key,'T6')
    old = read(root/'原料冻结6'/key/'audit.json')
    require(old['accepted'] and old['policy']==sha,'T6')
    return m,f,sha,None


def run(root,key,out):
    private_directory(out)
    m,f,sha,change = rule(root,key)
    require(np.array_equal(m.eps,np.array(list(product([-1,1],repeat=4)))),'Shock index')
    rec = dict(sha256_lf=fingerprints(FILES),plan=PLAN,key=key,rule=RULES[key],policy=sha,
               correction=change,groups={},probes={})
    paths,rows = [],[]
    for label,tape in tapes():
        engine = ft.a.driver(6).au.replay()
        sample,probe = [],[]
        g = engine.follow(m,f,'anchor',1.,tape,sample,probe)
        rec['groups'][label] = g
        rec['probes'][label] = probe
        for r in sample:
            r.update(tag=label,raw=json.dumps(r['raw'],allow_nan=False))
            for k in ('forecast','basis','premium'):
                r.setdefault(k,None)
        rows.extend(sample)
        paths.extend(dict(tag=label,path=i,signs=json.dumps(v.tolist())) for i,v in enumerate(tape))
        print(key,label,g['passed'],tape.size,g['peak'],g['first'],flush=True)
    require(sha==digest(root/'原料随机'/key/'order6.npz') and
            (not change or change==digest(root/'原料投影政策'/key/'rule.npz')),'Frozen digests')
    return finish(out,rec,{'rows.csv':rows,'tapes.csv':paths})


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--root',type=Path,required=True)
    cmd.add_argument('--key',choices=RULES,required=True)
    cmd.add_argument('--out',type=Path,required=True)
    x = cmd.parse_args()
    run(x.root,x.key,x.out)
