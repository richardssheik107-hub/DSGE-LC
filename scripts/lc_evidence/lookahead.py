"""Prespecified shallow look-ahead as a function of state, never of realized children."""
import argparse
import gzip
from pathlib import Path
import numpy as np

from . import bridge_read as br
from .record import VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,write_json

cn,rd,rr,wp,dr,ea=br.cn,br.rd,br.rr,br.wp,br.dr,br.ea
FILES=[*br.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_lookahead_20261223.json'
PLAN=dict(seed=202612232033,months=60,paths=16,join=20,terms=16384,
          depth=[min(max(0,t-4),3,max(0,20-t)) for t in range(20)],
          limit=ea.LIMIT,settlement=ea.CASH)


def initialize(m,f,bank,rules,plan,x):
    dev=cn.rand(m,x,bank,plan['n'],plan['seed'],18)
    rules[20],check=cn.boundary(m,f,cn.layer(bank,20),dev[-1],PLAN['terms'])
    inv={}
    for t in range(5,20):
        r,v,*_=rules[t][0]
        A=cn.residual(m,np.tile(r,(26,1)).astype(complex),
                      v+1.e-20j*np.eye(26),rules[t+1]).imag.T/1.e-20
        inv[t]=np.linalg.inv(A)
    return inv,check


def predict(m,t,x,rules,inv,depth):
    """One chord update relative to the frozen polynomial. Children here
    are internal predictors, not the next-period decisions used for audit."""
    errors=[]
    v=cn.apply(m,x,rules[t],errors)
    if depth==0:
        return v,errors[0]
    z=wp.operating(m,x,v)
    y=m.successors(x,z)
    states=y[:,::2].reshape(-1,m.ns)
    pieces=[predict(m,t+1,states[k:k+128],rules,inv,depth-1)
            for k in range(0,len(states),128)]
    child=wp.operating(m,y.reshape(-1,m.ns),np.repeat(np.vstack([p[0] for p in pieces]),2,axis=0))
    e=cn.c.equations(m,x,z,child,True)
    err=np.maximum(errors[0],np.concatenate([p[1] for p in pieces]).reshape(len(x),8).max(1))
    return v-e@inv[t].T,err


def decision(m,t,x,rules,inv):
    v,err=predict(m,t,x,rules,inv,PLAN['depth'][t])
    z=wp.operating(m,x,v)
    z['settlement_error']=err
    return z


def step(m,f,t,x,rules,inv):
    if t>=20:
        return rd.audit(m,f,x)
    z=decision(m,t,x,rules,inv)
    if t==19:
        return rd.audit(m,f,x,z)
    y=m.successors(x,z)
    u=y.reshape(-1,m.ns)
    # Membership of collateral in a slack pair is verified by the ledger on both copies.
    require(np.array_equal(u[::2,:3],u[1::2,:3]) and
            np.array_equal(u[::2,4:],u[1::2,4:]),'Collateral copies')
    v,err=predict(m,t+1,u[::2],rules,inv,PLAN['depth'][t+1])
    child=wp.operating(m,u,np.repeat(v,2,axis=0))
    child['settlement_error']=np.repeat(err,2)
    rows=list(ea.fa.branches(m,x,z,y,child,dr.detail(m,x,z,None),dr.detail(m,u,child,None)))
    return rows,y


def run(root,src,audit,out):
    private_directory(out)
    prev=br.validate(read(audit/'audit.json'))
    require(prev['opening']==digest(audit/'opening.npz') and prev['fit']==digest(src/'fit.json')
            and prev['design']==digest(src/'plan.json') and
            all(not a['bad'] for a in prev['tree'].values()),'Frozen tree')
    m,f,bank,x0,_,x=cn.family(root,'reference_0',3,'baseline')
    plan=read(src/'plan.json')['plan']
    require((plan['key'],plan['i'],plan['scenario'])==('reference_0',3,'baseline'),'Design')
    rules={}
    for t in range(3,20):
        path=src/f'rule{t}.npz'
        require(read(src/'fit.json')[str(t)]['rule']==digest(path),'Dated policy')
        with np.load(path,allow_pickle=False) as d:
            ids=d['ids']
            rules[t]=(cn.layer(bank,t),cn.sparse_matrix(m,f,ids) if len(ids) else None,
                      d['P'],cn.powers(plan['dims']),d['coef'])
    ea.fa.check_model(m)
    inv,check=initialize(m,f,bank,rules,plan,x)
    with np.load(audit/'opening.npz',allow_pickle=False) as d:
        mat=np.split(d['layers'],[1,9])
    N,H=PLAN['paths'],PLAN['months']
    draws=np.random.default_rng(PLAN['seed']).integers(16,size=(N,H))
    x=np.repeat(x0,N,axis=0)
    ids=np.zeros(N,int)
    for t,stage in enumerate(br.jc.case(plan['scenario'],3)):
        z=cn.ot.operating(m,x,mat[t][ids],*stage)
        x=m.successors(x,z)[np.arange(N),draws[:,t]]
        ids=8*ids+draws[:,t]//2
    rec=dict(plan=PLAN,sha256_lf=fingerprints(FILES),predictor=check,fit=prev['fit'],
             parent=digest(audit/'audit.json'),opening=prev['opening'],tape=draws.tolist(),dated={})
    failed=np.zeros((H,N),bool)
    archive=out/'nodes.jsonl.gz'
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for t in range(3,H):
            rows,y=step(m,f,t,x,rules,inv)
            rec['dated'][str(t)]=a=br.stats(rows)
            failed[t]=[not rd.score(r)['ok'] for r in rows]
            rr.hr.emit(stream,'paths',t,range(N),x,rows)
            x=y[np.arange(N),draws[:,t]]
            print(t,a['bad'],a['worst'],a['peak'],flush=True)
    rec.update(nodes=digest(archive),first=[int(v.argmax()) if v.any() else None for v in failed.T],
               complete=int((~failed.any(0)).sum()),exit=int((~failed[19:].any(0)).sum()))
    write_json(out/'audit.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','src','audit','out']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.base,a.src,a.audit,a.out)
