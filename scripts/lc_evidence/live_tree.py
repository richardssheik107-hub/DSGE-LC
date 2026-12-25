"""Finite conditional equilibrium trees. Keep the leaf boundary explicit."""
import argparse
from pathlib import Path
import time
import numpy as np

from . import live_scale as scale
from .record import ROOT,read,require,fingerprints,write_json,digest,private_directory

DOC = ROOT/'references/lc_evidence_live_tree_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*scale.FILES,DOC,Path(__file__).resolve()]))
STOP = P['stop']
K = 8


class Tree:
    def __init__(self,run,folder,parts,id,closure):
        require(id in P['ids'] and closure in P['closure'],'Not a tree design')
        rec,z = scale.load(folder/str(id%parts),id)
        require(rec['ok'] and rec['index']==0,'Common re-solve')
        self.id,self.closure,self.artifact = id,closure,rec['artifact']
        case = scale.CASES[id]
        self.extra = case[1]!='none'
        m = scale.model(case,scale.settings(run))
        # In the common family no additional slot or input signals are active.
        # Use the vectorized parent directly for each equal-probability branch.
        if self.extra:
            m.base = m.base.core
        else:
            m = m.core
        self.m,self.policy,self.h = m,z['G'],z['h']
        self.nu,self.ns,self.n = m.nu,m.ns,m.npositive
        self.center = scale.s.center(m,self.h)
        self.free = np.array([3,4,7 if closure=='worker' else 10])
        self.fixed = np.setdiff1d(np.arange(m.nu),self.free)
        self.prob = np.ones(K)/K
        require(m.p.shock_persistence[3]>=0 and np.all(m.eps[1::2,3]==1.) and
                np.array_equal(m.eps[::2,:3],m.eps[1::2,:3]) and
                np.array_equal(m.prob,np.ones(16)/16) and np.max(abs(z['G'][:,3]))<1e-10,
                'Pairing only on collateral under a slack constraint')
        self.trace = []

    def start(self,x):
        delta = ((x-self.center)/self.m.scale)@self.policy.T
        return np.column_stack([delta,np.broadcast_to(self.h[:2],(len(x),2))])

    def allocation(self,x,v):
        a = self.m.positive_anchor*np.exp(v[:,:self.n])
        h = np.column_stack((v[:,self.n:],-v[:,self.n:].sum(1)))
        return self.m.recover(x,a,h)

    def move(self,x,z):
        # The all-high collateral branch is the most demanding of every
        # history of twins. Three other independent draws retain all signs.
        return self.m.successors(x,z)[:,1::2]

    def residual(self,x,v,child=None,scaled=True):
        z = self.allocation(x,v)
        if child is None:
            p = self.m.p
            index = (1-z['omega'])*z['p0']**(1-p.epsilon)+z['omega']*z['pb']**(1-p.epsilon)-1
            labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
            base = np.stack([index,labor,z['raw_bond_sum']],1)
            if scaled:
                base /= np.array([1.,self.m.c0.wage,self.m.c0.output])
            # The tangent has zero old-position slope at zero payoff. Carry
            # off-anchor gains on excess positions into the two independent
            # trader wealth states before imposing the leaf approximation.
            cash = x.copy()
            cash[:,12:14] += (x[:,14:16]-self.h[:2])*(z['spot']-x[:,16])[:,None]
            return np.column_stack((base,(v-self.start(cash))[:,self.fixed]))
        y = self.move(x,z)
        future = self.allocation(y.reshape(-1,self.ns),child.reshape(-1,self.nu))
        return self.equations(x,z,future,scaled)

    def equations(self,x,z,future,scaled):
        f = {k:v.reshape(len(x),K,*v.shape[1:]) for k,v in future.items()}
        return self.m.conditions(x,z,f,scaled,self.prob).reshape(len(x),self.nu)

    def state(self,v):
        x = [self.center[None].copy()]
        for a in v[:-1]:
            x.append(self.move(x[-1],self.allocation(x[-1],a)).reshape(-1,self.ns))
        return x

    def init(self,depth,prior=None):
        v = [] if prior is None else list(prior)
        if not v:
            v.append(self.start(self.center[None]))
        x = self.state(v)
        while len(v)<=depth:
            x.append(self.move(x[-1],self.allocation(x[-1],v[-1])).reshape(-1,self.ns))
            v.append(self.start(x[-1]))
        return x,v

    def errors(self,x,v):
        raw,score = [],[]
        for j,(a,u) in enumerate(zip(x,v,strict=True)):
            peak = sup = 0.
            step = 4096 if j==len(v)-1 else 384
            for t in range(0,len(u),step):
                X,U = a[t:t+step],u[t:t+step]
                z = self.allocation(X,U)
                if j==len(v)-1:
                    e = self.residual(X,U)
                    r = e.copy()
                    r[:,1] *= self.m.c0.wage
                    r[:,2] *= self.m.c0.output
                else:
                    sl = slice(t*K,(t+step)*K)
                    child = self.allocation(x[j+1][sl],v[j+1][sl])
                    e = self.equations(X,z,child,True)
                    r = self.equations(X,z,child,False)
                require(np.isfinite(e).all() and np.isfinite(r).all(),'Nonfinite equilibrium')
                peak = max(peak,float(abs(e).max()))
                sup = max(sup,float(abs(r).max()))
            score.append(peak)
            raw.append(sup)
        return dict(raw=raw,score=score,limit=max(*raw,*score))

    def block(self,x,v,child):
        # For each node propagate the full parent (x,v) differential and a
        # final column containing the affine correction at its successors.
        n = len(x)
        k = self.ns+self.nu+1
        step = P['step']
        delta = np.eye(k,k-1)*1j*step
        X = (x[:,None,:]+delta[:,:self.ns]).reshape(n*k,self.ns)
        U = (v[:,None,:]+delta[:,self.ns:]).reshape(n*k,self.nu)
        if child is None:
            r = self.residual(X,U)
        else:
            cv,g,H = child
            z = self.allocation(X,U)
            Y = self.move(X,z)
            dY = Y.imag.reshape(n,k,K,self.ns)
            change = np.einsum('nlbs,nbas->nlba',dY,H)
            change[:,-1] += step*g
            C = cv[:,None]+1j*change
            child_z = self.allocation(Y.reshape(-1,self.ns),C.reshape(-1,self.nu))
            r = self.equations(X,z,child_z,True)
        q = r.reshape(n,k,self.nu)
        rhs = q[:,-1].real
        jac = q.imag.transpose(0,2,1)/step
        matrix = jac[:,:,self.ns:-1]
        target = -np.concatenate([jac[:,:,:self.ns],(rhs+jac[:,:,-1])[:,:,None]],axis=2)
        result = np.linalg.solve(matrix,target)
        return result[:,:,-1],result[:,:,:self.ns]

    def eliminate(self,x,v):
        depth = len(v)-1
        update = [None]*len(v)
        for j in range(depth,-1,-1):
            n = len(v[j])
            g,H = np.empty_like(v[j]),np.empty((n,self.nu,self.ns))
            chunk = 84 if j==depth else 10
            for t in range(0,n,chunk):
                sl = slice(t,min(t+chunk,n))
                next_layer = None
                if j!=depth:
                    next_layer = [a[t*K:sl.stop*K].reshape(sl.stop-t,K,*a.shape[1:])
                                  for a in (v[j+1],*update[j+1])]
                g[sl],H[sl] = self.block(x[j][sl],v[j][sl],next_layer)
            update[j] = g,H
        return update

    def trial(self,x,v,update,alpha):
        xx,vv = [x[0]],[]
        for j,(g,H) in enumerate(update):
            u = v[j]+alpha*g+np.einsum('nas,ns->na',H,xx[-1]-x[j])
            vv.append(u)
            if j+1<len(v):
                xx.append(self.move(xx[-1],self.allocation(xx[-1],u)).reshape(-1,self.ns))
        return xx,vv

    def solve(self,depth,prior=None):
        now = time.perf_counter()
        x,v = self.init(depth,prior)
        r = self.errors(x,v)
        self.trace = [dict(alpha=0.,**r)]
        for it in range(P['iterations']):
            if r['limit']<=STOP['internal']:
                break
            update = self.eliminate(x,v)
            for b in range(P['backtrack']+1):
                alpha = 2.**(-b)
                try:
                    X,V = self.trial(x,v,update,alpha)
                    new = self.errors(X,V)
                except (ValueError,FloatingPointError,RuntimeWarning):
                    continue
                if new['limit']<r['limit']:
                    x,v,r = X,V,new
                    self.trace.append(dict(alpha=alpha,**r))
                    print('Newton',depth,it,alpha,r['limit'],round(time.perf_counter()-now,2),flush=True)
                    break
            else:
                break
            del update
        return x,v
