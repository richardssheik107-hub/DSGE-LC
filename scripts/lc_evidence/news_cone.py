"""Variable-block scale, fixed-response covariance feasibility, with two-sided certificates."""
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from .record import close,require

GAP = 5.e-4
LIMIT = 480


def moments(a,corr):
    """A list of centered time by innovation matrices and an observed correlation matrix."""
    count = len(a)
    require(count>=2 and np.asarray(corr).shape==(count,count),'Variables')
    pairs = [(j,j) for j in range(count)]+list(combinations(range(count),2))
    M = np.stack([a[i].T@a[j] for i,j in pairs])
    M = (M+M.transpose(0,2,1))*.5
    V = M[:count].mean(axis=0)
    t = np.asarray([corr[i][j] for i,j in pairs])
    require(np.allclose(t[:count],1.) and max(abs(t))<=1.,'Data normalization')
    return M-t[:,None,None]*V,np.broadcast_to(V,M.shape)


def compose(items):
    """Normalize coordinates, not observations, to make mean window power the identity."""
    H,V = map(np.vstack,zip(*items,strict=True))
    eig = np.linalg.eigvalsh(np.mean(V,axis=0))
    require(eig[0]>eig[-1]*1.e-11,'Resolve common null directions before proceeding')
    S = np.linalg.inv(np.linalg.cholesky(np.mean(V,axis=0))).T
    return S.T@H@S,S.T@V@S,S


def dual(H,V,y):
    """All admissible covariances are PSD, so a positive weighted matrix separates."""
    n = len(H)
    require(len(y)==2*n and min(y)>=0 and abs(sum(y)-1)<1.e-8,'Nonnegative multipliers')
    return (np.einsum('k,kij->ij',y[:n]-y[n:],H),
            np.einsum('k,kij->ij',y[:n]+y[n:],V))


def radius(H,V,W):
    u = np.einsum('kij,ij->k',V,W)
    require(u.min()>1.e-11,'Empty block')
    return float(max(abs(np.einsum('kij,ij->k',H,W))/u))


def verify(items,r):
    H,V,S = compose(items)
    hi,lo = r['upper'],r['lower']
    W = np.asarray(r['witness'])
    require(W.shape==S.shape and np.max(abs(W-W.T))<1.e-13 and
            np.linalg.eigvalsh(W).min()>-1.e-11,'PSD witness')
    close(float(np.trace(W)),1.,1.e-10)
    close(radius(H,V,W),hi,1.e-9)
    require(0<=lo<=hi+1.e-9 and hi-lo<=GAP and 0<=r['calls']<=LIMIT,'Bracket')
    if lo>0:
        A,B = dual(H,V,np.asarray(r['weights']))
        floor = np.linalg.eigvalsh(A-lo*B)[0]
        require(floor>1.e-12,'Uncertified lower bound')
        close(floor,r['minimum'],1.e-10)
    return r


def bounds(items):
    """Bracket the worst entry error after normalizing each block by its own mean power.

    For fixed error d, let B = (+/-H-dV). At a rank-one direction u the inequalities
    have values u'Bu. The master LP mixes directions on the unit sphere. Add the most
    violated eigenvector of its dual. A PSD witness gives an upper bound directly,
    even before the LP is exact. No covariance is installed in a policy.
    """
    H,V,S = compose(items)
    n = S.shape[1]
    W = np.eye(n)/n
    hi,lo = radius(H,V,W),0.
    best,y,floor = W,None,None
    u = np.eye(n)
    D,E = H.diagonal(axis1=1,axis2=2),V.diagonal(axis1=1,axis2=2)
    for tick in range(LIMIT+1):
        if hi-lo<=GAP:
            return verify(items,dict(lower=lo,upper=hi,calls=tick,weights=y,
                                     minimum=floor,witness=best.tolist()))
        d = (hi+lo)/2
        rows = np.vstack([D-d*E,-D-d*E])
        x = linprog(np.r_[np.zeros(len(u)),1.],A_ub=np.c_[rows,-np.ones(len(rows))],
                    b_ub=np.zeros(len(rows)),A_eq=np.r_[np.ones(len(u)),0.][None,:],b_eq=[1.],
                    bounds=[(0.,None)]*len(u)+[(None,None)],method='highs-ds',
                    options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        require(x.success,'Direction LP')
        W = (u.T*np.maximum(x.x[:-1],0.))@u
        W = .5*(W+W.T)/np.trace(W)
        if np.einsum('kij,ij->k',V,W).min()>1.e-11:
            h = radius(H,V,W)
            if h<hi:
                hi,best = h,W
        dual_y = np.maximum(-x.ineqlin.marginals,0.)
        dual_y /= dual_y.sum()
        A,B = dual(H,V,dual_y)
        lam,R = np.linalg.eigh(A-d*B)
        if lam[0]>2.e-11:
            lo,y,floor = d,dual_y.tolist(),float(lam[0])
        elif hi>d+1.e-8:
            z = R[:,lam<-1.e-11].T
            if not len(z):
                z = R[:,:1].T
            u = np.vstack([u,z])
            D = np.c_[D,np.einsum('ri,kij,rj->kr',z,H,z)]
            E = np.c_[E,np.einsum('ri,kij,rj->kr',z,V,z)]
    raise ArithmeticError('Missing numerical bracket')
