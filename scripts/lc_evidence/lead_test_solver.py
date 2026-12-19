"""Private local RE sweep with public arrival schedules and conditional forward pricing."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import ordqz
from scipy.optimize import root

from model.dsge.linear_re import solve_linear
from . import pq_grid as g
from .record import (HERE,VERIFY,check_hashes,digest,fingerprints,private_directory,read,
                     require,write_json)

k=g.k
SPEC=HERE/'lead_test_scope.json'
PLAN=read(SPEC)
FILES=[*g.FILES,g.OUT,SPEC,Path(__file__).resolve()]
BASE=k.REFERENCE
LIM=k.LIMITS
T=PLAN['T']
FIELDS=('P','Q','F','C','J')


def cases():
    for s,r,a,key in product(range(len(PLAN['supply'])),range(len(PLAN['persistence'])),
                             PLAN['scales'],PLAN['schedules']):
        if a==1 or r==0:
            yield dict(tag=f's{s}_r{r:02d}_a{a}_{key}',s=s,r=r,a=a,schedule=key)


def parameters(case):
    adj,nu=PLAN['supply'][case['s']]
    ar=tuple(PLAN['persistence'][case['r']])+BASE.shock_persistence[3:]
    scales=(case['a']*BASE.shock_scales[0],*BASE.shock_scales[1:])
    return replace(BASE,adjustment_q=adj,nu_q=nu,shock_persistence=ar,shock_scales=scales)


def queue(m,key):
    """v=(eta_t,...,eta_{t-d+1}) by shock. x includes date-t deliveries."""
    weights=[np.asarray(v,dtype=float)/np.linalg.norm(v)
             for v in [*PLAN['schedules'][key],[1]]]
    d=sum(len(x)-1 for x in weights)
    arrivals=np.zeros((m.ns,d))
    shift=np.zeros((d,d))
    impact=np.zeros((m.ns+d,4))
    start=0
    for j,w in enumerate(weights):
        n=len(w)-1
        gain=m.p.shock_scales[j]/m.scale[j]
        impact[j,j]=gain*w[0]
        if n:
            arrivals[j,start:start+n]=gain*w[1:]
            shift[start:start+n,start:start+n]=np.eye(n,k=-1)
            impact[m.ns+start,j]=1.
            start+=n
    return dict(R=arrivals,S=shift,B=impact,weights=weights)


def augment(sol,q):
    """Backward induction, with the same transition and future announcement coefficients."""
    d=sol['derivatives']
    fx,fy,fxp,fyp,tx,ty=(d[x] for x in ('fx','fy','fxp','fyp','tx','ty'))
    H=sol['policy']
    R,S=q['R'],q['S']
    size=len(S)
    D=fxp+fyp@H
    G=fy+D@ty
    U=np.zeros((len(H),size))
    for _ in range(max(len(x)-1 for x in q['weights'])):
        U=-np.linalg.solve(G,D@R+fyp@U@S)
    n=tx.shape[0]+size
    F=np.hstack([H,U])
    pad=np.zeros((len(H),size))
    FX=np.hstack([fx,pad])
    FXP=np.hstack([fxp,pad])
    TX=np.block([[tx,R],[np.zeros((size,len(tx))),S]])
    TY=np.vstack([ty,np.zeros((size,len(H)))])
    A=TX+TY@F
    gap=float(np.max(abs(FX+fy@F+(FXP+fyp@F)@A)))
    return dict(H=F,A=A,B=q['B'],gap=gap,n=n,
                pencil_a=np.block([[np.eye(n),np.zeros((n,len(H)))],[-FXP,-fyp]]),
                pencil_b=np.block([[TX,TY],[FX,fy]]))


def leading(m,aug):
    # The leading conditional covariance uses only information surprises,
    # not the previously announced part of future deliveries.
    delta=aug['H']@aug['B']
    sdf=-np.asarray(m.p.gamma)[:,None]*delta[7:11]
    spot=m.c0.spot*delta[4]
    cov=sdf@spot
    divide=m.risk_scale**2*m.c0.spot
    return np.array([cov[2]-cov[1],cov[3]-cov[1]])/divide,float(spot@spot)


def schur(aug):
    """Check the expanded graph by ordering the full generalized pencil."""
    n=aug['n']
    def active(a,b):
        return np.abs(a)<=(1+LIM['neutral'])*np.abs(b)
    _,_,a,b,_,z=ordqz(aug['pencil_b'],aug['pencil_a'],sort=active,output='complex')
    require(int(active(a,b).sum())==n and min(abs(a)+abs(b))>1e-12,'Augmented roots')
    graph=np.linalg.solve(z[:n,:n].T,z[n:,:n].T).T
    error=float(np.max(abs(graph-aug['H'])))
    require(error<LIM['linear'],'Independent augmented QZ discrepancy')
    return error


def pulse(m,q,aug):
    """Signed one-sided linear filters. No deterministic zero shock is simulated."""
    x=aug['B']
    path=[]
    realized=np.zeros((4,4))
    gap=0.
    for t in range(T+1):
        exp=np.array([w[t] if t<len(w) else 0. for w in q['weights']])
        realized=np.asarray(m.p.shock_persistence)[:,None]*realized+np.diag(
            np.asarray(m.p.shock_scales)*exp)
        gap=max(gap,float(np.max(abs(realized-x[:4]*m.scale[:4,None]))))
        y=aug['H']@x
        path.append(y[[4,0,5,2,1]].T)
        x=aug['A']@x
    a=np.asarray(path)
    price=float(np.max(abs(a[:-1,:,2]-a[1:,:,0])))
    require(np.isfinite(a).all() and gap<1e-10 and price<1e-10 and
            np.max(abs(a[:,3]))<1e-10,'State, forward or collateral response')
    return a[:T],gap,price


def solve(case):
    m=k.LocalProjection(parameters(case))
    q=queue(m,case['schedule'])
    def evaluate(h):
        sol=solve_linear(m,h)
        aug=augment(sol,q)
        residual,variance=leading(m,aug)
        return residual,variance,sol,aug
    opt=root(lambda h:evaluate(h)[0],np.array([-.10,.05]),tol=1e-9)
    res,var,sol,aug=evaluate(opt.x)
    eigen=np.linalg.eigvals(aug['A'])
    holds=sol['holdings']
    slope=m.c0.spot*(1-m.p.beta*m.p.inventory_survival)+m.p.storage_linear
    margin=m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(holds[2])
    score=dict(optimizer=bool(opt.success),evaluations=int(opt.nfev),qz=schur(aug),
               linear=aug['gap'],portfolio=float(np.max(abs(res))),variance=var,
               slack=float(margin),inventory_gap=float(slope),root=float(max(abs(eigen))),
               neutral=int(np.sum(abs(eigen-1)<LIM['neutral'])),queue=len(q['S']),
               hI=float(holds[0]),hD=float(holds[1]),hF=float(holds[2]))
    require(score['linear']<LIM['linear'] and score['portfolio']<LIM['portfolio']
            and score['neutral']==3 and score['root']<LIM['maximum_root'] and m.anchor['audit']['passed']
            and min(var,slope,margin)>0 and abs(sum(holds))<1e-12,'Local acceptance')
    a,state,price=pulse(m,q,aug)
    gap=None
    if case['r']==0 and case['a']==1 and case['schedule']=='current':
        reference,_=g.impulses(m.p.adjustment_q,m.p.nu_q)
        gap=float(np.max(abs(a[:,:,:3]-reference)))
        require(gap<1e-10,'Original policy mismatch')
    return a,dict(**score,state=state,e17=price,old_gap=gap)


def build(folder):
    g.validate(read(g.OUT))
    sig=fingerprints(FILES)
    jobs=list(cases())
    check=dict(sha256_lf=sig,spec=PLAN,cases=jobs)
    if (folder/'design.json').exists():
        require(read(folder/'design.json')==check and not (folder/'index.json').exists(),
                'Changed design or completed archive')
    else:
        write_json(private_directory(folder)/'design.json',check)
    records=[]
    for i,item in enumerate(jobs):
        path=folder/(item['tag']+'.npy')
        log=path.with_suffix('.json')
        if log.exists():
            row=read(log)
            require(row['case']==item and (not path.exists() if not row['ok'] else
                    row['sha']==digest(path)),'Checkpoint changed')
        else:
            try:
                y,evidence=solve(item)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                row=dict(case=item,ok=False,error=type(exc).__name__,detail=str(exc)[:160])
            else:
                with path.open('xb') as f:
                    np.save(f,y,allow_pickle=False)
                row=dict(case=item,ok=True,checks=evidence,sha=digest(path))
            write_json(log,row)
        records.append(row)
        if not row['ok'] or (i+1)%48==0:
            print(i+1,len(jobs),item['tag'],row.get('detail','ok'),flush=True)
    require(fingerprints(FILES)==sig,'Source drift')
    write_json(folder/'index.json',dict(sha256_lf=sig,design=digest(folder/'design.json'),records=records))
    print('Complete',len(records),sum(not x['ok'] for x in records))


def archived(folder):
    index=read(folder/'index.json')
    check_hashes(index,FILES)
    require(digest(folder/'design.json')==index['design'] and
            read(folder/'design.json')==dict(sha256_lf=fingerprints(FILES),spec=PLAN,cases=list(cases())),
            'Input design')
    for case,row in zip(cases(),index['records'],strict=True):
        path=folder/(case['tag']+'.npy')
        require(row['case']==case and read(path.with_suffix('.json'))==row,'Checkpoint identity')
        array=None
        if row['ok']:
            require(digest(path)==row['sha'],'Filter digest')
            array=np.load(path,allow_pickle=False)
            require(array.shape==(T,4,len(FIELDS)) and np.isfinite(array).all(),'Filter shape')
        yield row,array


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
