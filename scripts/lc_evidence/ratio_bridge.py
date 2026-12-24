"""High initial free inventory. Recompute the transition and opening for one frozen R6 exit."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import long_rule as lm, ratio_project as rp
from .record import (check_hashes, digest, fingerprints, private_directory, read, require, write_json)

cn, tr = lm.cn, lm.tr
FILES = list(dict.fromkeys([*lm.FILES, *rp.FILES, Path(__file__).resolve()]))
PLAN = dict(parent=lm.PLAN, terminal=rp.PLAN, dates=[3,20], paths=16, months=120,
            groups=[*lm.PLAN['groups'],'unseen'], seed=202612250004,
            fit='Regress settled control difference R6 minus G6 at training date 20 only. '
                'Transport into 3..19. Re-solve 0..2. Use full R6 from 20 on.',
            threshold=1.e-8, settlement=1.e-12)


def tapes(key):
    require(key in PLAN['groups'],'Registered sample')
    if key=='unseen':
        return np.random.default_rng(PLAN['seed']).integers(16,size=(16,120))
    return lm.tapes(key)


def terminal_shift(m,x,origin,alternative,approx):
    def values(f):
        return np.vstack([cn.c.encode(m,*f.adjusted(x[j:j+32])[:2]) for j in range(0,len(x),32)])
    before,after = values(origin),values(alternative)
    change = after-before
    z = tr.coords(m,x,approx)
    center = z.mean(0)
    P = tr.pr.directions(z-center,m.real[0])
    W = tr.pr.basis((z-center)@P)
    beta,_,rank,_ = np.linalg.lstsq(W,change,rcond=tr.PLAN['cutoff'])
    require(beta.shape==(442,26) and np.isfinite(beta).all() and abs(P).max()<1.e5,'Terminal fit')
    correction = W@beta
    report = dict(rank=int(rank), rows=len(x), columns=len(beta))
    for name,d in [('delta',change),('residual',change-correction),('predictor',approx+correction-after)]:
        report[name] = [float(abs(d[:,:24]).max()),float(abs(d[:,24:]).max())]
    return (center,P,beta),report


class High(lm.Wider):
    def __init__(self,base,root,old,trial):
        # Only the original G6 transition predictors, derivatives and synthetic states are reused.
        super().__init__(base,root)
        self.shift.clear()
        del self.stationary
        m,self.stationary,info = rp.load(base,old,trial,4,'separate')
        for name in ['base','positive_anchor','eps','widths']:
            np.testing.assert_array_equal(getattr(m,name),getattr(self.m,name))
        for name in ['real','hedges']:
            for a,b in zip(getattr(m,name),getattr(self.m,name),strict=True):
                np.testing.assert_array_equal(a,b)
        require(self.m.kI==m.kI and m.k==self.m.k and
                self.rules[20][1] is not None and len(self.dev[-1])==tr.PLAN['points'],'Reference')
        self.origin = dict(terminal=digest(rp.location(trial,4,'separate')/'metadata.json'),
                           rule=info['correction'], polynomial=info['policy'], ratio=info['ratio'],
                           parent=digest(root/'过渡A/fit.json'),design=digest(root/'过渡A/plan.json'))

    def fit(self,base,root,old,trial,out):
        private_directory(out)
        f0 = rp.jp.load(base,old,trial,4,'separate')
        require(f0[2]['policy']==self.origin['polynomial'],'Common economic model')
        x = self.dev[-1]
        self.shift[20],exit_fit = terminal_shift(self.m,x,f0[1],self.stationary,cn.apply(self.m,x,self.rules[20]))
        del f0
        print('terminal',exit_fit,flush=True)
        rng = np.random.default_rng(tr.PLAN['seed']+1)
        log = {}
        for t in range(19,2,-1):
            X = self.dev[t-3]
            X = X+.10*(rng.permutation(X)-rng.permutation(X))
            self.shift[t],log[str(t)] = tr.transport(self.m,t,self.rules,self.shift[t+1],X)
            print(t,log[str(t)],flush=True)
        layers,norm = self.opening(base)
        require(max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9,'Opening')
        file = out/'bridge.npz'
        tables = {f'{t}_{k}':v for t,shift in self.shift.items()
                  for k,v in zip(('center','P','beta'),shift,strict=True)}
        with file.open('xb') as f:
            np.savez(f,layers=layers,**tables)
        write_json(out/'fit.json',dict(plan=PLAN,sha256_lf=fingerprints(FILES),lineage=self.origin,
                   log=log,exit=exit_fit,norm=norm,boundary=self.boundary,rule=digest(file)))
        print('opening',norm,flush=True)

    def restore(self,root,src):
        record = read(src/'fit.json')
        check_hashes(record,FILES)
        file = src/'bridge.npz'
        require(record['plan']==PLAN and record['lineage']==self.origin and
                record['rule']==digest(file) and record['boundary']==self.boundary,'Frozen inputs')
        with np.load(file,allow_pickle=False) as a:
            for t in range(3,21):
                self.shift[t] = [a[f'{t}_{k}'] for k in ('center','P','beta')]
            return np.split(a['layers'],[1,9])


# Preserve the archived node format, all 16 children and the opening census on 'additional'.
audit = FunctionType(lm.audit.__code__,dict(vars(lm),tapes=tapes,PLAN=PLAN,FILES=FILES))


def main():
    p = argparse.ArgumentParser()
    for key in ('base','root','old','trial','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--src',type=Path)
    p.add_argument('--group',choices=PLAN['groups'])
    a = p.parse_args()
    args = a.base,a.root,a.old,a.trial
    policy = High(*args)
    if a.group:
        require(a.src is not None,'Missing frozen rule')
        audit(policy,a.root,a.src,a.out,a.group)
    else:
        policy.fit(*args,a.out)


if __name__=='__main__':
    main()
