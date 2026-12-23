"""Recompute the complete 120-month history with a broader, pre-trained continuation."""
import argparse
import gzip
from pathlib import Path
import numpy as np

from . import wider_probe as probe
from .record import VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,write_json

lr,cn=probe.lr,probe.lr.cn
tr,br=lr.tr,lr.br
FILES=[*probe.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_long_rule_20261223.json'
PLAN=dict(previous=tr.PLAN,terminal=probe.PLAN['training'],months=120,paths=16,
          fresh_seed=202612232141,groups=['paired','fresh','additional'],
          design='Re-solve opening and transitions. Keep paired and fresh full tapes. Add new tapes.')


class Wider(lr.Policy):
    def __init__(self,base,root):
        self.m,f,self.x0,self.warm,self.rules,self.plan=br.load(base,root/'过渡A')
        require((self.plan['key'],self.plan['i'],self.plan['scenario'],self.plan['start'])==
                ('reference_0',3,'baseline',10),'Original A')
        m=self.m
        lr.ea.fa.check_model(m)
        tail=root/'远期拓展A'
        self.stationary=probe.load(m,f,tail)
        with np.load(tail/'extra.npz',allow_pickle=False) as d:
            beta=d['beta']
            self.shift={20:(d['center'],d['P'],np.column_stack((beta,np.zeros((len(beta),2)))))}
        source=base/'高库存持续降载_20261223'/'高库存求解D'/'reference_0'/'joint.npz'
        require(digest(source)==read(lr.rr.OUT)['jobs']['reference_0']['policy'],'D')
        with np.load(source,allow_pickle=False) as d:
            bank=[d['curve3_main_'+k] for k in ('state','value','slope','square')]
        x=self.x0
        for stage,u in zip(br.jc.case('baseline',3),np.split(self.warm,[1,9]),strict=True):
            x=cn.ot.parent.next_x(m,x,cn.ot.operating(m,x,u,*stage))
        self.dev=cn.rand(m,x,bank,tr.PLAN['points'],tr.PLAN['seed'],18)
        self.rules[20],self.boundary=cn.boundary(m,f,cn.layer(bank,20),self.dev[-1],16384)
        self.inv={}
        for t in range(5,20):
            r,v,*_=self.rules[t][0]
            A=cn.residual(m,np.tile(r,(26,1)).astype(complex),
                          v+1.e-20j*np.eye(26),self.rules[t+1]).imag.T/1.e-20
            self.inv[t]=np.linalg.inv(A)

    def fit(self,base,root,out):
        private_directory(out)
        rng=np.random.default_rng(tr.PLAN['seed']+1)
        path=out/'bridge.npz'
        log={}
        tables={}
        for t in range(19,2,-1):
            X=self.dev[t-3]
            X=X+.10*(rng.permutation(X)-rng.permutation(X))
            shift,r=tr.transport(self.m,t,self.rules,self.shift[t+1],X)
            log[str(t)]=r
            self.shift[t]=shift
            for name,u in zip(('center','P','beta'),shift,strict=True):
                tables[f'{t}_{name}']=u
        layers,norm=self.opening(base)
        require(max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9,'Opening')
        with path.open('xb') as stream:
            np.savez(stream,layers=layers,**tables)
        write_json(out/'fit.json',dict(sha256_lf=fingerprints(FILES),plan=PLAN,log=log,
                  norm=norm,rule=digest(path),boundary=self.boundary,
                  parent=digest(root/'过渡A/fit.json'),terminal=digest(root/'远期拓展A/fit.json')))

    def restore(self,root,src):
        fit=read(src/'fit.json')
        check_hashes(fit,FILES)
        arch=src/'bridge.npz'
        require(fit['plan']==PLAN and fit['rule']==digest(arch) and
                fit['terminal']==digest(root/'远期拓展A/fit.json') and
                fit['parent']==digest(root/'过渡A/fit.json'),'Frozen wider rule')
        with np.load(arch,allow_pickle=False) as d:
            for t in range(3,20):
                self.shift[t]=[d[f'{t}_{k}'] for k in ('center','P','beta')]
            return np.split(d['layers'],[1,9])


def tapes(key):
    if key=='additional':
        return np.random.default_rng(PLAN['fresh_seed']).integers(16,size=(16,120))
    return np.hstack((read((lr if key=='fresh' else probe.td.ex.pe).OUT)['tape'],
                      read(probe.td.ex.OUT)[key]['tape']))


def audit(policy,root,src,out,key):
    private_directory(out)
    mat=policy.restore(root,src)
    draws=tapes(key)
    N,H=draws.shape
    rec=dict(plan=PLAN,group=key,sha256_lf=fingerprints(FILES),fit=digest(src/'fit.json'),
             tape=draws.tolist(),dated={})
    archive=out/'nodes.jsonl.gz'
    failed=np.zeros((H,N),bool)
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        if key=='additional':
            x3,rec['tree']=lr.opening_audit(policy,mat,stream)
            x=x3[draws[:,:3]@np.array([256,16,1])]
        else:
            ix=np.zeros(N,int)
            x=np.repeat(policy.x0,N,axis=0)
            for t,stage in enumerate(br.jc.case('baseline',3)):
                z=cn.ot.operating(policy.m,x,mat[t][ix],*stage)
                x=policy.m.successors(x,z)[np.arange(N),draws[:,t]]
                ix=ix*8+draws[:,t]//2
        for t in range(3,H):
            rows,y=policy.step(t,x)
            rec['dated'][str(t)]=a=br.stats(rows)
            failed[t]=[not br.rd.score(r)['ok'] for r in rows]
            lr.rr.hr.emit(stream,'paths',t,range(N),x,rows)
            x=y[np.arange(N),draws[:,t]]
            if a['bad'] or t%20==0:
                print(key,t,a['bad'],a['peak'],flush=True)
    rec.update(nodes=digest(archive),first=[int(v.argmax()) if v.any() else None for v in failed.T],
               complete=int((~failed.any(0)).sum()),first60=int((~failed[:60].any(0)).sum()))
    write_json(out/'audit.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--src',type=Path)
    p.add_argument('--group',choices=PLAN['groups'])
    a=p.parse_args()
    policy=Wider(a.base,a.root)
    if a.group:
        audit(policy,a.root,a.src,a.out,a.group)
    else:
        policy.fit(a.base,a.root,a.out)
