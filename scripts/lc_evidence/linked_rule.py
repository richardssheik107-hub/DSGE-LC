"""Test a single, linked high-stock policy from its opening through a corrected G6 exit."""
import argparse
import gzip
from pathlib import Path
import numpy as np

from . import transport as tr,lookahead as la
from .record import (VERIFY,check_hashes,digest,fingerprints,private_directory,
                     read,require,write_json)

br,cn,st=tr.br,tr.cn,tr.st
rr,wp,dr,ea=br.rr,br.wp,br.dr,br.ea
FILES=[*tr.FILES,*la.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_linked_rule_20261223.json'
PLAN=dict(seed=202612232051,paths=16,months=60,join=20,depth=la.PLAN['depth'],
          extra=512,limits=[ea.LIMIT,ea.CASH],opening='reference_0 i3 baseline')


class Policy:
    def __init__(self,root,src,tail,change):
        rec=read(change/'fit.json')
        check_hashes(rec,tr.FILES)
        require(rec['seed_policy']==digest(src/'fit.json') and rec['plan']==tr.PLAN
                and rec['stationary']==digest(tail/'fit.json') and
                rec['rule']==digest(change/'bridge.npz'),'Frozen inputs')
        self.m,f,self.x0,self.warm,self.rules,self.plan=br.load(root,src)
        m=self.m
        ea.fa.check_model(m)
        self.signature=rec['rule']
        bank=[np.stack([self.rules[t][0][j] for t in range(3,20)]) for j in range(4)]
        with np.load(root/'高库存持续降载_20261223'/'高库存求解D'/'reference_0'/'joint.npz',
                     allow_pickle=False) as d:
            bank=[np.vstack((a,d['curve3_main_'+k][17:])) for a,k in
                  zip(bank,('state','value','slope','square'),strict=True)]
        x=self.x0
        for stage,u in zip(br.jc.case('baseline',3),np.split(self.warm,[1,9]),strict=True):
            x=cn.ot.parent.next_x(m,x,cn.ot.operating(m,x,u,*stage))
        dev=cn.rand(m,x,bank,tr.PLAN['points'],tr.PLAN['seed'],18)
        self.rules[20],_=cn.boundary(m,f,cn.layer(bank,20),dev[-1],16384)
        center,P,beta=tr.extra(tail)
        self.stationary=st.stationary(m,f,center,P,beta)
        self.shift={20:(center,P,np.column_stack((beta,np.zeros((len(beta),2)))))}
        with np.load(change/'bridge.npz',allow_pickle=False) as d:
            for t in range(3,20):
                self.shift[t]=[d[f'{t}_{k}'] for k in ('center','P','beta')]
        self.inv={}
        for t in range(5,20):
            r,v,*_=self.rules[t][0]
            A=cn.residual(m,np.tile(r,(26,1)).astype(complex),
                          v+1.e-20j*np.eye(26),self.rules[t+1]).imag.T/1.e-20
            self.inv[t]=np.linalg.inv(A)

    def predict(self,t,x,depth):
        m=self.m
        errors=[]
        v=tr.amended(m,x,cn.apply(m,x,self.rules[t],errors),self.shift[t])
        if depth==0:
            return v,errors[0]
        z=wp.operating(m,x,v)
        y=m.successors(x,z)
        flat=y[:,::2].reshape(-1,m.ns)
        h=32 if t==19 else 128
        blocks=[self.predict(t+1,flat[k:k+h],depth-1) for k in range(0,len(flat),h)]
        w=np.vstack([a for a,_ in blocks])
        child=wp.operating(m,y.reshape(-1,m.ns),np.repeat(w,2,axis=0))
        e=cn.c.equations(m,x,z,child,True)
        err=np.maximum(errors[0],np.concatenate([a for _,a in blocks]).reshape(len(x),8).max(1))
        return v-e@self.inv[t].T,err

    def decide(self,t,x,pairs=False):
        u=x
        if pairs:
            require(np.array_equal(x[::2,:3],x[1::2,:3]) and
                    np.array_equal(x[::2,4:],x[1::2,4:]),'Collateral copies')
            u=x[::2]
        v,err=self.predict(t,u,PLAN['depth'][t])
        if pairs:
            v,err=np.repeat(v,2,axis=0),np.repeat(err,2)
        z=wp.operating(self.m,x,v)
        z['settlement_error']=err
        return z

    def step(self,t,x):
        m=self.m
        if t>=20:
            return br.rd.audit(m,self.stationary,x)
        now=self.decide(t,x)
        if t==19:
            return br.rd.audit(m,self.stationary,x,now)
        y=m.successors(x,now)
        u=y.reshape(-1,m.ns)
        child=self.decide(t+1,u,True)
        return list(ea.fa.branches(m,x,now,y,child,dr.detail(m,x,now,None),
                                    dr.detail(m,u,child,None))),y

    def opening(self,root):
        m=self.m
        key=self.plan['key']
        source=root/'高库存持续降载_20261223'/'高库存求解B'/key/'centred.npz'
        require(digest(source)==read(rr.OUT)['jobs'][key]['parent'],'Opening graph')
        with np.load(source,allow_pickle=False) as d:
            graph=[d['i3_t24_'+k] for k in ('state','control','slope')]
        stages=br.jc.case('baseline',3)
        def tail(y,levels):
            return self.decide(3,y.reshape(-1,m.ns))
        layers=np.split(self.warm,[1,9])
        for j in range(31):
            states,errors,norm=br.ot.evaluate(m,tail,self.x0,stages,layers)
            if (max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9) or j==30:
                break
            if j in (0,2,6,12):
                gains=br.jc.factors(m,graph,stages,states,layers,tail)
            layers=br.jc.update(m,stages,layers,states,errors,gains)
        return np.vstack(layers),norm


def opening_audit(p,mat,stream):
    m,x=p.m,p.x0
    summary={}
    stages=br.jc.case('baseline',3)
    for t in range(3):
        z=cn.ot.operating(m,x,mat[t][ea.groups(t)],*stages[t])
        y=m.successors(x,z)
        u=y.reshape(-1,m.ns)
        if t<2:
            child=cn.ot.operating(m,u,mat[t+1][ea.groups(t+1)],*stages[t+1])
        else:
            child=p.decide(3,u)
        rows=list(ea.fa.branches(m,x,z,y,child,dr.detail(m,x,z,None),dr.detail(m,u,child,None)))
        rr.hr.emit(stream,'tree',t,range(len(rows)),x,rows)
        summary[str(t)]=br.stats(rows)
        x=u
    ids=np.random.default_rng(PLAN['seed']+1).choice(65536,PLAN['extra'],replace=False)
    ids.sort()
    for t,q in [(3,x),(4,None)]:
        rows,children=[],[]
        if t==4:
            q=np.vstack(four)[ids]
        for k in range(0,len(q),64):
            r,y=p.step(t,q[k:k+64])
            rows.extend(r)
            children.append(y.reshape(-1,m.ns))
        if t==3:
            four=children
        rr.hr.emit(stream,'tree' if t==3 else 'sample',t,range(len(rows)),q,rows)
        summary[str(t)]=br.stats(rows)
    return x,summary


def run(root,src,tail,change,out):
    private_directory(out)
    p=Policy(root,src,tail,change)
    u,norm=p.opening(root)
    with (out/'opening.npz').open('xb') as stream:
        np.savez(stream,layers=u)
    with np.load(out/'opening.npz',allow_pickle=False) as d:
        mat=np.split(d['layers'],[1,9])
    N,H=PLAN['paths'],PLAN['months']
    draws=np.random.default_rng(PLAN['seed']).integers(16,size=(N,H))
    rec=dict(plan=PLAN,sha256_lf=fingerprints(FILES),fit=digest(change/'fit.json'),
             terminal=digest(tail/'fit.json'),bridge=p.signature,norm=norm,
             opening=digest(out/'opening.npz'),tape=draws.tolist(),dated={})
    failed=np.zeros((H,N),bool)
    archive=out/'nodes.jsonl.gz'
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        x3,rec['tree']=opening_audit(p,mat,stream)
        print('tree',rec['tree'],flush=True)
        x=x3[draws[:,:3]@np.array([256,16,1])]
        for t in range(3,H):
            rows,y=p.step(t,x)
            rec['dated'][str(t)]=a=br.stats(rows)
            failed[t]=[not br.rd.score(r)['ok'] for r in rows]
            rr.hr.emit(stream,'paths',t,range(N),x,rows)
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
