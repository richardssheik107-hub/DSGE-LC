"""Two-date liquidation bridge. Joint controls at t=0 and at every t=1 node, B from t=2."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import open_stock as old
from .record import (HERE,check_hashes,digest,fingerprints,private_directory,read,
                     require,write_json)

s=old.s
SCOPE=HERE/'depth_solve_scope.json'
PLAN=read(SCOPE)
FILES=[*old.FILES,old.OUT,SCOPE,Path(__file__).resolve()]
N=16
K=18
H=PLAN['complex_step']
GOAL=PLAN['equation_target']


def peak(a):
    return float(np.max(np.abs(a)))


def bundle(m,x,u):
    pos=m.positive_anchor*u[:,:-2]
    h=u[:,-2:]*m.c0.q
    require(pos.real.min()>0 and (pos[:,0]-x[:,5]).real.min()>0,'First controls left interior')
    return m.recover(x,pos,np.c_[h,-h.sum(axis=1)])


def normalize(m,x):
    a,h,_=m.adjusted(x)
    return np.c_[a/m.positive_anchor,h[:,:2]/m.c0.q]


def terminal(m,x):
    """The basis omits z_kappa. Reuse exact duplicates for polynomial evaluation only."""
    all_x=x.reshape(-1,m.ns)
    # Distinct complex perturbations must stay distinct during differentiation.
    keys=np.delete(all_x,3,axis=1)
    _,ix,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    inv=inv.ravel()
    groups=[m.adjusted(all_x[ix[j:j+8]]) for j in range(0,len(ix),8)]
    a,h=[np.concatenate([z[j] for z in groups])[inv] for j in range(2)]
    require(a.real.min()>0 and (a[:,0]-all_x[:,5]).real.min()>0,'Terminal control left interior')
    return m.recover(all_x,a,h)


def expanded(v,n):
    return {k:z.reshape((n,N)+z.shape[1:]) for k,z in v.items()}


class Bridge:
    def __init__(self,m,x,before):
        self.m=m
        self.x=x
        self.before=before

    def top(self,u):
        # Cast x as well, otherwise m.successors would discard imaginary derivatives.
        x=self.x.astype(u.dtype,copy=False)
        a=s.physical(self.m,x,self.before,u[0])
        nxt=self.m.successors(x,a)[0]
        b=bundle(self.m,nxt,u[1:])
        return self.m.conditions(x,a,expanded(b,1)),nxt,b

    def __call__(self,u):
        top,nxt,b=self.top(u)
        n2=self.m.successors(nxt,b)
        f=terminal(self.m,n2)
        second=self.m.conditions(nxt,b,expanded(f,N)).reshape(N,K)
        result=np.vstack([top,second])
        require(np.isfinite(result).all(),'Undefined system')
        return result

    def jac(self,u):
        """A in the upper-left, B along the top, C down the left and D block diagonal."""
        parent=[]
        diag=[]
        upper=np.zeros((N,K,K))
        for j in range(K):
            q=u.astype(complex)
            q[0,j]+=1j*H
            parent.append(self(q).imag/H)
            q=u.astype(complex)
            q[1:,j]+=1j*H
            diag.append(self(q)[1:].imag/H)
            for i in range(N):
                q=u.astype(complex)
                q[1+i,j]+=1j*H
                upper[i,:,j]=self.top(q)[0].imag/H
        column=np.stack(parent,axis=-1)
        matrix=column[0],upper,column[1:],np.stack(diag,axis=-1)
        return matrix


def product(matrix,direction):
    A,B,C,D=matrix
    head=A@direction[0]+np.einsum('ijk,ik->j',B,direction[1:])
    tail=C@direction[0]+np.einsum('ijk,ik->ij',D,direction[1:])
    return np.vstack([head,tail])


def direction(matrix,r):
    """Eliminate all 16 conditional subtrees without omitting their feedback on date 0."""
    A,B,C,D=matrix
    w=np.linalg.solve(D,np.concatenate([C,r[1:,:,None]],axis=2))
    link,offset=w[:,:,:-1],w[:,:,-1]
    schur=A-np.sum(B@link,axis=0)
    head=np.linalg.solve(schur,-r[0]+np.einsum('ijk,ik->j',B,offset))
    step=np.vstack([head,-offset-link@head])
    return step,dict(linear_error=peak(product(matrix,step)+r),schur_condition=float(np.linalg.cond(schur)),
                     max_child_condition=float(max(np.linalg.cond(D))))


def solve(fn,start):
    u=start.copy()
    r=fn(u)
    report=[dict(iteration=0,top=peak(r[0]),tail=peak(r[1:]),size=peak(r))]
    logs=[]
    rejected=[]
    for j in range(PLAN['max_jacobians']):
        if peak(r)<=GOAL:
            break
        mat=fn.jac(u)
        vec=np.sin(np.arange(u.size)+1.).reshape(u.shape)
        direct=fn(u+1j*H*vec).imag/H
        mismatch=peak(direct-product(mat,vec))/(1+peak(direct))
        require(mismatch<PLAN['direction_tolerance'],'Complex directional derivative')
        logs.append(dict(update=j,directional=mismatch))
        for k in range(PLAN['max_steps_per_jacobian']):
            delta,stats=direction(mat,r)
            for h in range(PLAN['max_halvings']+1):
                trial=u+2.**(-h)*delta
                try:
                    value=fn(trial)
                except (ValueError,OverflowError,ZeroDivisionError,FloatingPointError) as ex:
                    rejected.append(dict(j=j,k=k,h=h,reason=str(ex)))
                    continue
                if peak(value)<peak(r):
                    u,r=trial,value
                    report.append(dict(iteration=len(report),top=peak(r[0]),tail=peak(r[1:]),
                                       size=peak(r),step=peak(delta),halving=h,j=j,k=k,**stats))
                    break
                rejected.append(dict(j=j,k=k,h=h,reason='not improving',peak=peak(value)))
            else:
                break
            if peak(r)<=GOAL:
                break
    return dict(target=peak(r)<=GOAL,controls=u.tolist(),history=report,jacobians=logs,rejections=rejected)


def header(base,root,source):
    prior=old.validate(read(old.OUT))
    info=read(source/'index.json')
    check_hashes(info,s.FILES)
    m,meta=s.rp.policy.load(base,root)
    require(prior['index']==digest(source/'index.json') and
            info['policy']==meta['weights']==prior['policy'] and
            m.nu==K and m.branch_count==N and m.ns==17 and
            s.TOL==PLAN['raw'] and s.SETTLE==PLAN['settlement'],'Frozen design')
    return m,info


def name(draw,ratio):
    return f'{draw}_{round(ratio*10000):04}.json'


def setup(m,source,index,draw,ratio):
    grid=s.DESIGN['center_ratios' if draw is None else 'shock_ratios']
    x,_=s.initial(m,draw)
    before=ratio*m.c0.q
    def archived(r):
        key=f'case_{draw}_{grid.index(r):02d}.json'
        path=source/key
        require(digest(path)==index['files'][key],'One-date input')
        rec=read(path)
        require(rec['ratio']==r and rec['draw']==draw,'One-date state')
        return np.array(rec['attempts'][rec['best']]['vector'])
    origin={}
    if ratio in grid:
        first=archived(ratio)
    else:
        lo=max(r for r in grid if r<ratio)
        hi=min(r for r in grid if r>ratio)
        guess=((hi-ratio)*archived(lo)+(ratio-lo)*archived(hi))/(hi-lo)
        origin=s.solve(m,x,before,guess)
        require(origin['peak'] is not None and origin['peak']<=s.TARGET,'One-date initialization')
        first=np.array(origin['vector'])
    a=s.physical(m,x,before,first)
    nxt=m.successors(x,a)[0]
    return Bridge(m,x,before),np.vstack([first,normalize(m,nxt)]),origin


def grid(stage):
    if stage=='core':
        return [(None,r) for r in PLAN['primary']]
    if stage=='stress':
        return [(None,r) for r in PLAN['center_stress']]+[
            (j,r) for j in PLAN['draws'] for r in PLAN['shock_stress']]
    if stage=='interior':
        return [(None,r) for r in PLAN['center_interior']]
    raise ValueError(stage)


def dump(path,data):
    write_json(path,json.loads(json.dumps(data,allow_nan=False,default=lambda a:a.item())))


def run(base,root,source,out,stage):
    m,index=header(base,root,source)
    sig=fingerprints(FILES)
    dest=private_directory(out)
    files={}
    t=time.monotonic()
    for draw,ratio in grid(stage):
        result=dict(draw=draw,ratio=ratio,stage=stage,sha256_lf=sig,policy=index['policy'])
        try:
            with np.errstate(invalid='raise',over='raise',divide='raise'):
                fn,start,prior=setup(m,source,index,draw,ratio)
                result.update(start=start.tolist(),prior=prior)
                result.update(solve(fn,start))
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError,ZeroDivisionError) as ex:
            result.update(target=False,error=str(ex))
        path=dest/name(draw,ratio)
        dump(path,result)
        files[path.name]=digest(path)
        print(stage,draw,ratio,round(time.monotonic()-t,1),result['target'],result.get('error'),
              [round(x['size'],14) for x in result.get('history',[])],flush=True)
    require(sig==fingerprints(FILES),'Source drift')
    write_json(dest/'index.json',dict(files=files,stage=stage,sha256_lf=sig,policy=index['policy']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','source','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--stage',choices=['core','stress','interior'],required=True)
    args=cli.parse_args()
    run(args.base,args.root,args.source,args.out,args.stage)
