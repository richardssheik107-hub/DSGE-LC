"""Audit a second policy on previously visited states. No claim of an updated path."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import tail_diagnosis as td,wider_tail as wt
from .record import VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,write_json

lr=td.lr
FILES=[*wt.FILES,*td.FILES,td.OUT,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_wider_probe_20261223.json'
PLAN=dict(training=wt.PLAN,dates=[20,119],groups=['paired','fresh'],n=1600,
          rule='All prior states. Use the same replacement rule for today and every child.')


def load(m,f,path):
    rec=read(path/'fit.json')
    check_hashes(rec,wt.FILES)
    require(rec['training']==digest(path/'train.npz') and rec['plan']==wt.PLAN and
            rec['correction']==digest(path/'extra.npz'),'New fit')
    with np.load(path/'extra.npz',allow_pickle=False) as d:
        return lr.st.stationary(m,f,d['center'],d['P'],d['beta'])


def run(base,root,out,key):
    private_directory(out)
    m,f=lr.cn.c.load(base/'夜间推进_20261223',lr.rr.hs.PLAN['roles']['reference'])
    src=root/'远期拓展A'
    g=load(m,f,src)
    label,module=('连贯',lr) if key=='fresh' else ('配对',td.ex.pe)
    rows=[*td.rows(root/(label+'B'),read(module.OUT)),
          *td.rows(root/(label+'延伸B'),read(td.ex.OUT)[key])]
    require([(r['t'],r['index']) for r in rows]==[(t,j) for t in range(20,120) for j in range(16)],
            'Full diagnostic panel')
    rec=dict(plan=PLAN,sha256_lf=fingerprints(FILES),fit=digest(src/'fit.json'),group=key,periods={})
    archive=out/'points.jsonl.gz'
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for lo,hi in [(20,60),(60,120)]:
            prev=np.zeros((hi-lo,16),bool)
            now=np.zeros_like(prev)
            stats=[]
            for t in range(lo,hi):
                before=[r['result'] for r in rows[(t-20)*16:(t-19)*16]]
                prev[t-lo]=[not lr.br.rd.score(r)['ok'] for r in before]
                x=np.array([r['x'] for r in before])
                current,_=lr.br.rd.audit(m,g,x)
                now[t-lo]=[not lr.br.rd.score(r)['ok'] for r in current]
                lr.rr.hr.emit(stream,'probe',t,range(16),x,current)
                stats.append(lr.br.stats(current))
            v=dict(n=now.size,original=int(prev.sum()),revised=int(now.sum()),
                   repaired=int((prev&~now).sum()),lost=int((~prev&now).sum()),
                   peak=max(a['peak'] for a in stats),cash=max(a['cash'] for a in stats),
                   slack=min(a['slack'] for a in stats),dates=stats)
            rec['periods'][str(lo)]=v
            print(key,lo,{k:w for k,w in v.items() if k!='dates'},flush=True)
    rec['points']=digest(archive)
    write_json(out/'audit.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=PLAN['groups'],required=True)
    a=p.parse_args()
    run(a.base,a.root,a.out,a.group)
