"""Scalar lower-bound, witness and partition replay for only the open #485 cells."""
import numpy as np

from . import delivery_extension_check as old
from . import delivery_movement_check as variation
from .record import require


def support(p,proof):
    A,b,_=old.rebuild(p,np.array([[0.]*8,[1.]*8]))
    n=2*len(p.panel.pos)+16+(0 if p.line=='joint' else (12 if p.direction=='free' else 14))
    A,b=A[:n,:16],b[:n]
    require(len(proof)==16,'All eight rates in both directions')
    low,high=[],[]
    for j,vector in enumerate(proof):
        y=np.array(vector,dtype=np.longdouble)
        require(y.shape==b.shape and y.max()<=0. and np.isfinite(y).all(),'Dual signs')
        gap=y@A
        gap[8+j%8]-=1. if j<8 else -1.
        v=float(y@b-np.maximum(0.,gap).sum())-1.e-10
        if j<8:
            low.append(max(0.,v))
        else:
            high.append(min(1.,-v))
    proof_rates=np.stack((low,high))
    lo,hi=proof_rates
    require(np.all(lo<=hi),'Ordered marginal bounds')
    return proof_rates


def box0(p,c,rates):
    start=[list(z) for z in rates]
    for i in range(len(p.low)):
        distance=(1+i-c.skip)*c.limit
        for j in range(4):
            start[0].append(max(c.anchor[j]-distance,c.lower[j]))
            start[1].append(min(c.anchor[j]+distance,c.upper[j]))
    return np.array(start)


def unstack(p,c,box):
    M,b=variation.rows_of(p,c,box[:,:8])
    n=len(p.low)
    extra=np.zeros((64*n+1,M.shape[1]))
    rhs=np.zeros(len(extra))
    i=0
    for side,target in [(0,0),(0,1),(1,0),(1,1)]:
        for t in range(n):
            for j in range(4):
                for age in range(2):
                    w,batch=16+4*t+j,2*j+age
                    term=16+4*n+8*t+batch
                    factor=-1 if side==target else 1
                    rate=box[target,batch]
                    share=box[side,8+4*t+j]
                    extra[i,term]=factor
                    extra[i,w]=-factor*rate
                    extra[i,8+batch]=-factor*share
                    rhs[i]=-factor*share*rate
                    i+=1
    for level,sign in [(0,-1),(1,1)]:
        for usage in ('share','sold','middle','stored'):
            for t in range(n):
                for j in range(4):
                    w=16+4*t+j
                    term=16+4*n+8*t+2*j
                    share=box[level,8+4*t+j]
                    start=8+2*j
                    if usage=='share':
                        extra[i,w]=sign
                        rhs[i]=sign*share
                    if usage=='sold':
                        extra[i,w]=sign
                        extra[i,term]=-sign
                        extra[i,start]=sign*share
                        rhs[i]=sign*share
                    if usage=='middle':
                        extra[i,term]=sign
                        extra[i,term+1]=-sign
                        extra[i,start]=-sign*share
                        extra[i,start+1]=sign*share
                    if usage=='stored':
                        extra[i,term+1]=sign
                        extra[i,start+1]=-sign*share
                    i+=1
    require(i==len(extra)-1,'Every age and line')
    extra[-1,-1]=1.
    rhs[-1]=c.limit
    return np.vstack([M,extra]),np.r_[b,rhs]


def confirm(p,c,bounds,status,proof):
    errors=[]
    def branch(box,node):
        if node['kind']=='split':
            k=node['column']
            require(type(k) is int and 0<=k<box.shape[1],'Partition coordinate')
            left,right=box.copy(),box.copy()
            left[1,k]=right[0,k]=(box[0,k]+box[1,k])/2
            branch(left,node['left'])
            branch(right,node['right'])
            return
        require(node['kind']=='negative','All leaves certified')
        M,b=unstack(p,c,box)
        y=np.array(node['dual'],dtype=np.longdouble)
        require(y.shape==b.shape and np.isfinite(y).all() and y.max()<=0.,'Signed rows')
        value=float(y@b-np.maximum(y@M,0.).sum())-1.e-10
        errors.append(abs(value-node['margin']))
        require(value>1.e-8 and max(errors)<1.e-9,'Strictly positive separation')
    if status=='excluded':
        branch(box0(p,c,bounds),proof)
        return dict(leaves=len(errors),dual_error=max(errors))
    if status=='possible':
        require(proof['kind']==status,'Actual assignment')
        w=np.array(proof['weights'])
        stats=old.witness(p,proof)
        require(np.all(w>=c.lower-1.e-9) and np.all(w<=c.upper+1.e-9),'Admissible shares')
        full=np.vstack([c.anchor,w[c.skip:]])
        require(all(variation.total_variation(a,b)<=c.limit+1.e-9 for a,b in zip(full,full[1:])),
                'Adjacent limit')
        return stats
    require(status==proof['kind']=='open','Unresolved preserved')
    return {}
