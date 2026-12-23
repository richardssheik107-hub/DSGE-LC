"""Continue both scheduled cohorts for another 60 months without refitting or reselection."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from . import paired_exit as pe
from .record import VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,write_json

lr=pe.lr
FILES=[*pe.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_extension_20261223.json'
PLAN=dict(seeds={'paired':202612232061,'fresh':202612232062},paths=16,start=60,stop=120,
          limits=[lr.ea.LIMIT,lr.ea.CASH])


def restart(src,m,g,group):
    module=lr if group=='fresh' else pe
    r=read(src/'audit.json')
    check_hashes(r,module.FILES)
    require(r['plan']==module.PLAN and digest(src/'nodes.jsonl.gz')==r['nodes'],'Archived run')
    end=[]
    with gzip.open(src/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            a=json.loads(line)
            if a['tag']=='paths' and a['t']==59:
                require(a['index']==len(end),'No omitted history')
                end.append(a['result'])
    x=np.array([a['x'] for a in end])
    require(x.shape==(16,27),'Terminal states')
    now=g(x)
    for k in ['spot','q','inv','forward','hurry']:
        require(max(abs(now[k]-[e['current'][k] for e in end]))<1.e-12,'Last decision')
    # Use the unused last draw from the parent tape, not a new initial condition.
    state=m.successors(x,now)[np.arange(16),np.array(r['tape'])[:,59]]
    return state,r


def run(root,src,tail,out,group):
    private_directory(out)
    m,f=lr.cn.c.load(root/'夜间推进_20261223',lr.rr.hs.PLAN['roles']['reference'])
    g=lr.st.stationary(m,f,*lr.tr.extra(tail))
    x,parent=restart(src,m,g,group)
    require(parent['terminal']==digest(tail/'fit.json'),'Same frozen tail')
    seed=PLAN['seeds'][group]
    draws=np.random.default_rng(seed).integers(16,size=(16,60))
    rec=dict(plan=PLAN,group=group,sha256_lf=fingerprints(FILES),tape=draws.tolist(),
             parent=digest(src/'audit.json'),terminal=parent['terminal'],dated={})
    archive=out/'nodes.jsonl.gz'
    first=[None]*16
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for t in range(60,120):
            rows,y=lr.br.rd.audit(m,g,x)
            rec['dated'][str(t)]=a=lr.br.stats(rows)
            for j,row in enumerate(rows):
                if not lr.br.rd.score(row)['ok'] and first[j] is None:
                    first[j]=t
            lr.rr.hr.emit(stream,'paths',t,range(16),x,rows)
            x=y[np.arange(16),draws[:,t-60]]
            if a['bad'] or t%10==0:
                print(group,t,a['bad'],a['peak'],flush=True)
    rec.update(first=first,nodes=digest(archive),
               complete=sum(a is None and b is None for a,b in zip(parent['first'],first,strict=True)))
    write_json(out/'audit.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','src','tail','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=PLAN['seeds'],required=True)
    args=p.parse_args()
    run(args.base,args.src,args.tail,args.out,args.group)
