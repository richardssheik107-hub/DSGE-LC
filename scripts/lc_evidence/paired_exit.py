"""Check the linked rule on the same innovation sequences as the unchanged G6 exit."""
import argparse
import gzip
from pathlib import Path

import numpy as np

from . import linked_rule as lr
from .record import VERIFY,digest,fingerprints,private_directory,write_json

FILES=[*lr.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_paired_exit_20261223.json'
PLAN=dict(lr.PLAN,seed=lr.la.PLAN['seed'])


def run(root,src,tail,change,out):
    private_directory(out)
    p=lr.Policy(root,src,tail,change)
    u,norm=p.opening(root)
    with (out/'opening.npz').open('xb') as stream:
        np.savez(stream,layers=u)
    with np.load(out/'opening.npz',allow_pickle=False) as d:
        mat=np.split(d['layers'],[1,9])
    N,H=PLAN['paths'],PLAN['months']
    draws=np.random.default_rng(PLAN['seed']).integers(16,size=(N,H))
    x=np.repeat(p.x0,N,axis=0)
    ix=np.zeros(N,int)
    for t,stage in enumerate(lr.br.jc.case('baseline',3)):
        z=lr.cn.ot.operating(p.m,x,mat[t][ix],*stage)
        x=p.m.successors(x,z)[np.arange(N),draws[:,t]]
        ix=ix*8+draws[:,t]//2
    rec=dict(plan=PLAN,sha256_lf=fingerprints(FILES),fit=digest(change/'fit.json'),
             terminal=digest(tail/'fit.json'),bridge=p.signature,norm=norm,
             opening=digest(out/'opening.npz'),tape=draws.tolist(),dated={})
    failed=np.zeros((H,N),bool)
    archive=out/'nodes.jsonl.gz'
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for t in range(3,H):
            rows,y=p.step(t,x)
            rec['dated'][str(t)]=a=lr.br.stats(rows)
            failed[t]=[not lr.br.rd.score(r)['ok'] for r in rows]
            lr.rr.hr.emit(stream,'paths',t,range(N),x,rows)
            x=y[np.arange(N),draws[:,t]]
            print(t,a['bad'],a['worst'],a['peak'],flush=True)
    rec.update(nodes=digest(archive),first=[int(v.argmax()) if v.any() else None for v in failed.T],
               complete=int((~failed.any(0)).sum()),exit=int((~failed[19:].any(0)).sum()))
    write_json(out/'audit.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','src','tail','change','out']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.base,a.src,a.tail,a.change,a.out)
