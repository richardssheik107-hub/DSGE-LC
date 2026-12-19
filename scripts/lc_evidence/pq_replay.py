"""Frozen B accounting on the archived independent simulations. No re-estimation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import datetime

import numpy as np

from . import region_comparison as rc,price_output as po
from .record import HERE,VERIFY,check_hashes,digest,fingerprints,private_directory,read,require,write_json

rp=rc.rp
au=rc.e.au
SPEC=HERE/'pq_scope.json'
PLAN=read(SPEC)
FILES=list(dict.fromkeys([*po.FILES,po.OUT,*rc.FILES,rc.OUT,SPEC,Path(__file__).resolve()]))
OUT=VERIFY/'lc_evidence_pq_replay_20261219.json'
TERMS=['labor','input','load','adjust_now','adjust_next']
VARS=['P','Q','K','Cprev','Ds',*TERMS]
NAMES=rc.e.NAMES[1:]


def initialize(base,root,sig):
    global model,folder,idx,basis
    require(sig==fingerprints(FILES),'Source signature')
    model,info,idx=au.header(base,root,rp.HB)
    folder=root/rp.HB
    basis=rc.e.walsh(model.eps)
    proof=au.validate(read(au.OUT))
    require(info['weights']==PLAN['frozen']==proof['policy'] and proof['accepted'] and
            digest(folder/'index.json')==proof['signature'],'Frozen validation')


def bounded(m,states):
    # Match the checked 16-state online kernel and cap temporary polynomial tables.
    blocks=[m.controls(None,states[i:i+16]) for i in range(0,len(states),16)]
    return {key:np.concatenate([d[key] for d in blocks]) for key in blocks[0]}


def process(job):
    k,g,s,tapes=job
    m=model
    p=m.p
    a,_,bad=au.read_part(folder,idx,k,g,s,tapes,[])
    require(not bad and au.timeline(m,a,tapes)<1e-12,'Path')
    z=au.table(a)
    n,t=tapes.shape
    states=a[:,-17:]
    cur=bounded(m,states)
    succ=m.successors(states,cur)
    errors={}
    def diff(name,x,y):
        errors[name]=float(np.max(np.abs(x-y)))
    for key,field in [('spot','P'),('q','Q'),('m','m'),('capacity','K_e'),('ds','flexible')]:
        diff(key,cur[key],z[field])
    pick=tapes[:,1:].ravel()
    where=np.arange(n*t).reshape(n,t)
    ix=where[:,:-1].ravel()
    nxt=where[:,1:].ravel()
    diff('transition',succ[ix,pick],states[nxt])
    # Evaluate every E09 continuation. Kappa is absent from the real policy
    # on this branch; the public method rechecks full settlement and budgets.
    f=bounded(m,succ.reshape(-1,m.ns))
    def matrix(key):
        return f[key].reshape(n*t,16)
    q=matrix('q')
    spot=matrix('spot')
    sdf=p.beta*(f['consumption'][:,1].reshape(n*t,16)/cur['consumption'][:,1,None])**(-p.gamma[1])
    require(np.min(f['consumption'])>0 and np.min(q)>0 and np.min(spot)>0 and
            np.min(matrix('capacity')-q)>0,'Continuation domain')
    diff('mean_price',spot.mean(axis=1),z['expected_spot'])
    diff('branch_q',q[ix,pick],z['Q'][nxt])
    diff('branch_p',spot[ix,pick],z['P'][nxt])
    diff('pricing',np.mean(sdf*(spot-z['F'][:,None]),axis=1),0.)
    diff('settlement',f['settlement_error'],0.)
    terms=[cur['w']/p.al,z['m'],p.alpha_q*(z['Q']/z['K_e'])**p.nu_q,
           p.adjustment_q*(z['Q']-z['state4']),
           -p.adjustment_q*np.mean(sdf*(q-z['Q'][:,None]),axis=1)]
    diff('E09',sum(terms),z['P'])
    diff('E25',z['flexible']+z['committed'],z['Q'])
    require(max(errors.values())<=rp.PLAN['raw'] and errors['settlement']<=rp.PLAN['settlement'],
            'Branch or replay failure '+str((g,errors)))
    values=np.stack([z['P'],z['Q'],z['K_e'],z['committed'],z['flexible'],*terms],axis=1).reshape(n,t,-1)
    # Log changes relative to the current realized level, then conditional contrasts.
    x=np.log(spot/z['P'][:,None])
    y=np.log(q/z['Q'][:,None])
    coeff=np.stack([x@basis/16,y@basis/16],axis=-1)
    diff('walsh',np.sum(np.prod(coeff,axis=-1),axis=1),np.mean(x*y,axis=1))
    require(errors['walsh']<2.e-17,'Conditional product identity')
    return g,values,coeff.reshape(n,t,16,2),errors


def run(base,root,out,workers):
    sig=fingerprints(FILES)
    receipt=rc.validate(read(rc.OUT))
    require(receipt['passed'],'Policy check')
    loc=private_directory(out)
    tasks=[v for v in rp.benchmark() if v[0]=='random']
    start=datetime.now().astimezone().isoformat()
    print(start,len(tasks),flush=True)
    log={}
    write_json(loc/'design.json',dict(start=start,sha256_lf=sig,plan=PLAN,workers=workers))
    ys=[]
    contrasts=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(base,root,sig)) as pool:
        for job,result in zip(tasks,pool.map(process,tasks),strict=True):
            g,y,v,checks=result
            require(g==job[1] and g==len(log),'Task drift')
            log[str(g)]=checks
            with (loc/f'block_{g:03}.npz').open('xb') as part:
                np.savez(part,values=y,walsh=v,keys=list(checks),errors=list(checks.values()))
            ys.append(y)
            contrasts.append(v)
            if len(log)%16==0:
                print(len(log),datetime.now().isoformat(),flush=True)
    require(fingerprints(FILES)==sig,'Source drift')
    with (loc/'continuation.npz').open('xb') as f:
        np.savez(f,values=np.concatenate(ys),walsh=np.concatenate(contrasts),names=VARS,labels=NAMES)
    write_json(loc/'blocks.json',log)
    v=dict(plan=PLAN,sha256_lf=sig,n=2048,t=rp.T,blocks=len(log),workers=workers,
       maximum={k:max(x[k] for x in log.values()) for k in log['0']},
       archive=digest(loc/'continuation.npz'),details=digest(loc/'blocks.json'),
       start=start,end=datetime.now().astimezone().isoformat())
    validate(v)
    write_json(loc/'audit.json',v)
    return v


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and (v['n'],v['t'],v['blocks'])==(2048,69,128)
           and max(v['maximum'].values())<rp.PLAN['raw'] and v['maximum']['settlement']<=rp.PLAN['settlement']
           and v['maximum']['walsh']<2.e-17,'Archive')
    return v


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--workers',type=int,default=5)
    x=cli.parse_args()
    require(bool(x.base)==bool(x.root)==bool(x.out),'Supply all paths')
    r=run(x.base,x.root,x.out,x.workers) if x.base else read(OUT)
    print(validate(r)['maximum'])
