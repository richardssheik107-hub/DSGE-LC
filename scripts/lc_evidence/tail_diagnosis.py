"""Where held-out Euler failures lie relative to the independently fitted continuation cloud."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import extension as ex
from .record import VERIFY,digest,fingerprints,private_directory,read,require,write_json

lr=ex.lr
FILES=[*ex.FILES,ex.OUT,lr.OUT,ex.pe.OUT,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_tail_diagnosis_20261223.json'
PLAN=dict(training=lr.st.PLAN,from_month=20,through=119,
          measures=['outside wealth rectangle','outside any coordinate',
                    'basis leverage exceeds training maximum'],
          periods=[[20,59],[60,119]],labels=['paired','fresh'])


def rows(folder,record):
    path=folder/'nodes.jsonl.gz'
    require(digest(path)==record['nodes'] and record==read(folder/'audit.json'),'History')
    with gzip.open(path,'rt',encoding='utf8') as stream:
        for line in stream:
            a=json.loads(line)
            if a['tag']=='paths' and a['t']>=20:
                yield a


def matrix(src):
    center,P,_=lr.tr.extra(src)
    with np.load(src/'train.npz',allow_pickle=False) as d:
        z=d['X']
    phi=lr.st.pr.basis((z-center)@P)
    U,s,V=np.linalg.svd(phi,full_matrices=False)
    require(s[-1]>s[0]*1.e-10,'Training rank')
    def leverage(x):
        v=lr.st.pr.basis((x-center)@P)@(V.T/s)
        return np.sum(v*v,axis=1)
    ref=np.sum(U*U,axis=1)
    require(np.max(abs(leverage(z)-ref))<1.e-9,'Leverage identity')
    return z.min(0),z.max(0),leverage,float(ref.max())


def evaluate(m,root,src,key,path,out):
    lower,upper,leverage,cut=matrix(src)
    module=lr if key=='fresh' else ex.pe
    a=read(module.OUT)
    b=read(ex.OUT)[key]
    require(a['terminal']==b['terminal']==digest(src/'fit.json'),'Same extension')
    items=[*rows(root/(path+'B'),a),*rows(root/(path+'延伸B'),b)]
    require([(r['t'],r['index']) for r in items]==[(t,j) for t in range(20,120) for j in range(16)],
            'Chronology')
    obs=[d['result'] for d in items]
    states=np.array([q['x'] for q in obs])
    z=lr.st.fp.coordinates(m,states,np.array([q['current']['spot'] for q in obs]),lr.cn.K)
    require(list(lr.cn.K[11:13])==[12,13],'Settled wealth locations')
    outside=(z<lower)|(z>upper)
    h=leverage(z)
    flags=np.column_stack((outside[:,11:13].any(1),outside.any(1),h>cut))
    fail=np.array([not lr.br.rd.score(r)['ok'] for r in obs])
    limit=lr.ea.LIMIT
    causes=dict(bonds=lambda k:k.startswith('E35.'),inventory=lambda k:k=='stock_interior',
                futures=lambda k:k.startswith('E22.'),capital=lambda k:k.startswith(('E14.','E15.')),
                resources=lambda k:k.startswith('E38.'))
    result=dict(reference=cut,periods={})
    for lo,hi in PLAN['periods']:
        w=slice(16*(lo-20),16*(hi-19))
        rows_in=obs[w]
        counts={label:sum(any(select(k) and abs(v)>limit for k,v in r['raw'].items())
                          for r in rows_in) for label,select in causes.items()}
        result['periods'][str(lo)]=dict(n=len(rows_in),bad=int(fail[w].sum()),
             flagged=flags[w].sum(0).tolist(),both=flags[w][fail[w]].sum(0).tolist(),
             failed_axes=outside[w][fail[w]].sum(0).tolist(),causes=counts,
             median=float(np.median(h[w])),high=float(h[w].max()),
             leverage_fail=float(np.median(h[w][fail[w]])) if fail[w].any() else None)
    file=out/(key+'.npz')
    with file.open('xb') as stream:
        np.savez(stream,z=z,flags=flags,h=h,fail=fail,limits=np.vstack((lower,upper)))
    return dict(**result,archive=digest(file))


def run(base,root,out):
    private_directory(out)
    m,_=lr.cn.c.load(base/'夜间推进_20261223',lr.rr.hs.PLAN['roles']['reference'])
    groups={k:evaluate(m,root,root/'远期A',k,name,out)
            for k,name in [('paired','配对'),('fresh','连贯')]}
    write_json(out/'audit.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),groups=groups))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    run(args.base,args.root,args.out)
