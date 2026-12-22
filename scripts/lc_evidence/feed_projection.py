"""One global Galerkin correction to a frozen T6 rule, with no observed moments or validation data."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.linalg import schur,solve

from . import feed_points as fp
from .record import check_hashes, close, digest, fingerprints, private_directory, read, require, write_json

FILES = [*fp.FILES,Path(__file__).resolve()]
PLAN = dict(points=fp.PLAN,dims=[16,12,9,6,4],primary=[8,9,17,4],cutoff=1.e-5,
            solve='One Schur-triangular least-squares step in scaled condition space, at fixed holdings rule. '
                  'Every correction of state degree j<=5 has common risk exponent 8-j if even, 7-j otherwise.',
            original='T6. Reuse all physical and portfolio coefficients. No pointwise root finding.',
            burn=8,new_paths=16,new_horizon=96,seed=202612235172)
DEGREES = [np.array(list(combinations_with_replacement(range(d),i)),int)
           for i,d in enumerate(PLAN['dims'],1)]


def directions(x,g):
    """Build a small basis from current coordinates alone. No future or residual regressors."""
    rms = np.sqrt((x*x).mean(0))
    require(rms.min()>0,'Constant input coordinate')
    raw = np.diag(1./rms)
    cols = []
    for i in PLAN['primary']:
        v = g[i,:-1].copy()
        for q in cols:
            v -= q*np.mean((x@v)*(x@q))
        v /= np.sqrt(np.mean((x@v)**2))
        cols.append(v)
    V = np.column_stack(cols)
    sub = raw-V@((x@V).T@(x@raw)/len(x))
    _,s,u = np.linalg.svd(x@sub,full_matrices=False)
    left = PLAN['dims'][0]-V.shape[1]
    require(s[left-1]>1.e-8*s[0],'Independent features')
    proj = np.column_stack([V,sub@u[:left].T*np.sqrt(len(x))/s[:left]])
    close(abs((x@proj).T@(x@proj)/len(x)-np.eye(proj.shape[1])).max(),0.,1.e-8)
    return proj


def basis(z):
    blocks = [np.ones((len(z),1))]
    for ids in DEGREES:
        a = z[:,ids[:,0]]
        for j in range(1,ids.shape[1]):
            a *= z[:,ids[:,j]]
        blocks.append(a)
    return np.hstack(blocks)


def correction(x,y,res,b,d):
    """For each Schur column solve X a - lambda E[X'] a = target, retaining triangular coupling."""
    norms = np.linalg.norm(x,axis=0)
    require(np.min(norms)>0.,'Zero basis term')
    U,s,V = np.linalg.svd(x/norms,full_matrices=False)
    count = int(np.sum(s>PLAN['cutoff']*s[0]))
    change = (V[:count].T/norms[:,None])/s[:count]
    X,Y = U[:,:count],y@change
    L = -np.linalg.solve(b,d)
    target = -np.linalg.solve(b,res.T).T
    H,Q = schur(L.T,output='complex')
    A = np.zeros((count,len(H)),complex)
    XY,YY = X.T@Y,Y.T@Y
    XT,YT = (z.T@target@Q for z in (X,Y))
    for i,w in enumerate(np.diag(H)):
        gram = np.eye(count)-w*XY-w.conjugate()*XY.T+abs(w)**2*YY
        rhs = XT[:,i]-w.conjugate()*YT[:,i]
        if i:
            rhs += (XY-w.conjugate()*YY)@(A[:,:i]@H[:i,i])
        A[:,i] = solve(gram,rhs,assume_a='her')
    full = A@Q.conj().T
    # For nonreal modes the real component is the policy on real inputs.
    coef = change@full.real
    gap = res+(x@coef)@b.T+(y@coef)@d.T
    return coef,dict(rank=count,width=x.shape[1],largest=float(s[0]),smallest=float(s[count-1]),
                     imaginary=float(abs(full.imag).max()),estimated_step=float(abs(x@coef).max()),
                     before=float(abs(res).max()),after=float(abs(gap).max()),
                     rms_in=float(np.sqrt(np.mean(res**2))),rms_out=float(np.sqrt(np.mean(gap**2))))


def train(key,src,out):
    private_directory(out)
    file = src/key/'projection.npz'
    rec = read(file.with_name('metadata.json'))
    check_hashes(rec,fp.FILES)
    require(rec['key']==key and rec['plan']==PLAN['points'] and rec['sample']==digest(file),'Sample')
    eng = fp.a.fj.engine(key)
    obj = eng.Jets()
    with np.load(file,allow_pickle=False) as z:
        require(np.array_equal(z['tapes'],fp.tapes()),'Training tapes')
        skip = PLAN['burn']*fp.PLAN['paths']
        x,y,r = z['now'][skip:],z['after'][skip:],z['errors'][skip:,fp.KEEP]
    P = directions(x,obj.policy.real[0])
    today = basis(x@P)
    future = np.zeros_like(today)
    for k in range(y.shape[1]):
        future += basis(y[:,k]@P)/y.shape[1]
    beta,metrics = correction(today,future,r,obj.b,obj.d)
    require(np.isfinite(beta).all(),'Finite coefficients')
    dst = out/'rule.npz'
    with dst.open('xb') as f:
        np.savez_compressed(f,proj=P,beta=beta)
    write_json(out/'metadata.json',dict(sha256_lf=fingerprints(FILES),key=key,plan=PLAN,policy=rec['policy'],
                              sample=rec['sample'],correction=digest(dst),metrics=metrics))
    print(metrics,flush=True)


def load_rule(key,src,root):
    m,base,sha = fp.a.load_policy(key,root/key/'order6.npz',6)
    rec = read(src/key/'metadata.json')
    check_hashes(rec,FILES)
    file = src/key/'rule.npz'
    require(sha==rec['policy'] and key==rec['key'] and PLAN==rec['plan'] and
            digest(file)==rec['correction'],'Training signature')
    with np.load(file,allow_pickle=False) as z:
        P,beta = z['proj'],z['beta']
    P.setflags(write=False)
    beta.setflags(write=False)
    class Frozen(base):
        def evaluate(self,z,only_price=False):
            v = super().evaluate(z,only_price)
            a = basis(z[:,:-1]@P)
            if only_price:
                v += a@beta[:,4:5]
            else:
                v[:,:m.npositive] += a@beta
            return v
    return m,Frozen(m,False),rec


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('src','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--key',choices=fp.PLAN['cases'],required=True)
    a = p.parse_args()
    train(a.key,a.src,a.out)
