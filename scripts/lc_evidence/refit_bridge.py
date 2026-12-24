"""Full backward projection of high-stock dated controls on an independent synthetic cloud."""
import argparse
from pathlib import Path
from time import monotonic
from types import FunctionType

import numpy as np

from . import deep_bridge as dp
from .record import (check_hashes,digest,fingerprints,private_directory,read,require,write_json)

rb, lm = dp.rb, dp.lm
cn, tr, lr = rb.cn, rb.tr, lm.lr
FILES = [*dp.FILES,Path(__file__).resolve()]
PLAN = dict(groups=[*dp.PLAN['groups'],'check1','check2'],parent=dp.PLAN,
            seeds={'check1':202612250007,'check2':202612250008},cloud=202612252610,
            train=6144,probe=256,degree=[23,20,18,9,5],sv_cut=1.e-5,fit_cut=1.e-8,
            depth=lr.PLAN['depth'],jitter=.12,
            scope='Backward control levels, not the change from G6. Reuse only the terminal shift. '
                  'A priori cubic coverage with higher terms along gradient directions. All histories.')


def tapes(key):
    if key in PLAN['seeds']:
        return np.random.default_rng(PLAN['seeds'][key]).integers(16,size=(16,120))
    return dp.tapes(key)


def feature(z,grad):
    mean = z.mean(0)
    u,d,w = np.linalg.svd(z-mean,full_matrices=False)
    k = int((d>PLAN['sv_cut']*d[0]).sum())
    require(k>=6,'State support')
    # Whiten only resolved directions, then rotate by sensitivity of the error to the controls.
    _,_,right = np.linalg.svd(grad@(w[:k].T*d[:k]),full_matrices=False)
    P = (w[:k].T*np.sqrt(len(z))/d[:k])@right.T
    dims = [min(q,k) for q in PLAN['degree']]
    P = P[:,:dims[0]]
    B = (z-mean)@P
    np.testing.assert_allclose(B.T@B/len(z),np.eye(dims[0]),atol=1.e-8,rtol=0.)
    return np.vstack([P,-mean@P]),cn.powers(dims),B,dims


class Refit(rb.High):
    def install(self,t,rule):
        self.rules[t] = rule
        # No further difference correction before date 20. Preserve the common online recursion.
        self.shift[t] = [np.zeros(23),np.zeros((23,16)),np.zeros((442,26))]
        if t>=5:
            r,v = rule[0][:2]
            a = cn.residual(self.m,np.tile(r,(26,1)).astype(complex),
                            v+1.e-20j*np.eye(26),self.rules[t+1]).imag.T/1.e-20
            self.inv[t] = np.linalg.inv(a)

    def learn(self,t,x,probe):
        m = self.m
        b,matrix = self.rules[t][:2]
        nxt = self.rules[t+1]
        # For the final predictor include the projected change of stationary exit.
        if t==19:
            u = cn.apply(m,x,self.rules[t])
            trace = []
            for j in range(12):
                err = np.vstack([tr.condition(m,x[k:k+12],u[k:k+12],nxt,self.shift[20])
                                 for k in range(0,len(x),12)])
                trace.append(float(abs(err).max()))
                if trace[-1]<5.e-12:
                    break
                u -= err@self.inv[t].T
        else:
            u,trace = cn.solve_targets(m,x,b,nxt,12)
        z = cn.normalized(m,x,m.base if matrix is not None else b[0],
                          m.c0.spot*(1.+u[:,4]),matrix is not None)
        # The unchanged sparse basis defines the derivative ordering only.
        g = cn.gradient(m,b,matrix,nxt,z)
        P,cols,B,dims = feature(z,g)
        W = cn.phi(B,cols)
        target = u-cn.base(z,b,matrix)
        coef,_,rank,_ = np.linalg.lstsq(W,target,rcond=PLAN['fit_cut'])
        gap = abs(W@coef-target)
        require(np.isfinite(gap).all() and np.isfinite(trace).all(),'Fit failed')
        rule = b,matrix,P,cols,coef
        self.install(t,rule)
        w = cn.apply(m,probe,rule)
        # Independent one-step probe, against predictors only. Never a validation or selection rule.
        e = np.vstack([tr.condition(m,probe[k:k+12],w[k:k+12],nxt,
                                    self.shift[20] if t==19 else None) for k in range(0,len(w),12)])
        return dict(dims=dims,width=W.shape[1],rank=int(rank),steps=trace,
                    physical=float(gap[:,:24].max()),headroom=float(abs(P).max()),
                    positions=float(gap[:,24:].max()),probe_scaled=float(abs(e).max()))

    def fit(self,base,root,parent,out):
        private_directory(out)
        super().restore(root,parent)
        write_json(out/'plan.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),
                   parent=digest(parent/'fit.json'),origin=self.origin))
        _,_,bank,x0,_,x = cn.family(base,'reference_0',3,'baseline')
        np.testing.assert_array_equal(x0,self.x0)
        train = cn.rand(self.m,x,bank,PLAN['train'],PLAN['cloud'],17)
        check = cn.rand(self.m,x,bank,PLAN['probe'],PLAN['cloud']+1,17)
        rng = np.random.default_rng(PLAN['cloud']+2)
        logs = {}
        for t in range(19,2,-1):
            start = monotonic()
            A = train[t-3]
            X = A+PLAN['jitter']*(rng.permutation(A)-rng.permutation(A))
            row = self.learn(t,X,check[t-3])
            path = out/f'rule{t}.npz'
            with path.open('xb') as stream:
                np.savez(stream,P=self.rules[t][2],coef=self.rules[t][4])
            row['hash'] = digest(path)
            logs[str(t)] = row
            print(t,round(monotonic()-start,1),row['dims'],row['rank'],row['steps'][-1],
                  row['physical'],row['probe_scaled'],flush=True)
        layers,norm = self.opening(base)
        require(max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9,'Opening')
        path = out/'layers.npy'
        with path.open('xb') as stream:
            np.save(stream,layers,allow_pickle=False)
        write_json(out/'fit.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),log=logs,
                   source=digest(parent/'fit.json'),lineage=self.origin,opening=norm,
                   archive=digest(path),design=digest(out/'plan.json')))
        print('Opening',norm,flush=True)

    def restore(self,root,src):
        rec = read(src/'fit.json')
        check_hashes(rec,FILES)
        require(rec['source']==digest(self.parent/'fit.json') and rec['lineage']==self.origin and
                rec['archive']==digest(src/'layers.npy') and rec['design']==digest(src/'plan.json')
                and rec['plan']==PLAN,'Frozen input')
        super().restore(root,self.parent)
        for t in range(19,2,-1):
            a = rec['log'][str(t)]
            path = src/f'rule{t}.npz'
            require(a['hash']==digest(path),'Predictor')
            with np.load(path,allow_pickle=False) as bank:
                b,M = self.rules[t][:2]
                self.install(t,(b,M,bank['P'],cn.powers(a['dims']),bank['coef']))
        return np.split(np.load(src/'layers.npy',allow_pickle=False),[1,9])


audit = FunctionType(lm.audit.__code__,dict(vars(lm),tapes=tapes,PLAN=PLAN,FILES=FILES))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','root','old','trial','parent','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--group',choices=PLAN['groups'])
    p.add_argument('--src',type=Path)
    a = p.parse_args()
    policy = Refit(a.base,a.root,a.old,a.trial)
    policy.parent = a.parent
    if a.group:
        audit(policy,a.root,a.src,a.out,a.group)
    else:
        policy.fit(a.base,a.root,a.parent,a.out)
