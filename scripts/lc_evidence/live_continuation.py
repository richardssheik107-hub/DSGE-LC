"""Shock continuation with a fixed final economic problem. Never count intermediate points as solutions."""
import argparse
import time
from pathlib import Path
import numpy as np
from . import live_cap_run as root,live_cap_book as audit
from .record import ROOT,read,require,write_json,fingerprints,digest,private_directory

DOC = ROOT/'references/lc_evidence_live_continuation_20261225.json'
P = read(DOC)
FILES = [*root.FILES,DOC,Path(audit.__file__).resolve(),Path(__file__).resolve()]


class Continuation(root.cap.Cap):
    def __init__(self,run,local,parts,i,closure):
        super().__init__(run,local,parts,i,closure)
        r = read(local/str(i%parts)/f'p{i:03}.json')
        self.adjust = max(1.,r['variance']/(self.m.risk_scale*self.m.c0.spot)**2)
        self.change = (np.array(self.m.primitive[:2])-.01)*np.array([.25,1.])
        self.lam = 1.

    def move(self,x,z):
        y = super().move(x,z)
        if self.lam!=1.:
            y[:,:,:2] += (self.lam-1.)*self.change*self.m.eps[1::2,:2]
        return y

    def measure(self,x,v):
        # Only the step choice uses the conditional variance factor.
        unscaled,normalized,merit = [],[],[]
        for j,(a,u) in enumerate(zip(x,v,strict=True)):
            raw = actual = criterion = 0.
            terminal = j==len(v)-1
            step = 2048 if terminal else 192
            for k in range(0,len(u),step):
                sl = slice(k,k+step)
                if terminal:
                    e = self.residual(a[sl],u[sl])
                    r = e.copy()
                    r[:,1] *= self.m.c0.wage
                    r[:,2] *= self.m.c0.output
                else:
                    z = self.allocation(a[sl],u[sl])
                    t = slice(k*8,(k+step)*8)
                    later = self.allocation(x[j+1][t],v[j+1][t])
                    e = self.equations(a[sl],z,later,True)
                    r = self.equations(a[sl],z,later,False)
                require(np.isfinite(e).all() and np.isfinite(r).all(),'Finite step')
                actual = max(actual,float(abs(e).max()))
                raw = max(raw,float(abs(r).max()))
                if not terminal:
                    e[:,11:13] /= self.adjust
                criterion = max(criterion,float(abs(e).max()),raw)
            unscaled.append(raw)
            normalized.append(actual)
            merit.append(criterion)
        return dict(raw=unscaled,score=normalized,limit=max(*unscaled,*normalized),merit=max(merit))

    def correct(self,depth,prior):
        self.trace = []
        x,v = self.init(depth,prior)
        status = self.measure(x,v)
        self.trace.append(dict(alpha=0.,**status))
        for it in range(P['iterations']):
            if status['limit']<=P['internal']:
                break
            step = self.eliminate(x,v)
            for j in range(P['backtrack']+1):
                alpha = 2.**(-j)
                try:
                    X,V = self.trial(x,v,step,alpha)
                    trial = self.measure(X,V)
                except (ValueError,ArithmeticError,RuntimeWarning):
                    continue
                if trial['merit']<status['merit']:
                    x,v,status = X,V,trial
                    self.trace.append(dict(alpha=alpha,**status))
                    print('Step',self.id,depth,self.lam,it+1,alpha,status['limit'],flush=True)
                    break
            else:
                break
            del step
        return x,v


def accounts(t,x,v):
    record = []
    for j,u in enumerate(v):
        low,high,pay = np.inf,0.,0.
        failures = 0
        first = None
        for k in range(0,len(u),1024):
            ix = slice(k,k+1024)
            z = t.allocation(x[j][ix],u[ix])
            d = audit.detail(t,x[j][ix],z)
            a,f,s = d['acc'],d['floor'],d['settle']
            high = max(high,float(a.max()))
            low = min(low,float(f.min()))
            pay = max(pay,float(s.max()))
            bad = (a>P['raw'])|(f<=0)|(s>P['settlement'])
            failures += int(bad.sum())
            if bad.any() and first is None:
                first = audit.first(d)
                first['row'] += k
        record.append(dict(peak=high,minimum=low,settlement=pay,bad=failures,first=first))
    return record


def advance(t,where,depth):
    prev = last = None
    h = P['start']
    x0,x1 = 0.,0.
    index = 0
    while x1<1.:
        a = t.lam = min(1.,x1+h)
        sub = private_directory(where/f't{index:03}')
        hint = last if prev is None else [u+(a-x1)/(x1-x0)*(u-v)
                                           for u,v in zip(last,prev,strict=True)]
        row = dict(case=t.id,closure=t.closure,policy=t.artifact,depth=depth,attempt=index,
                   lam=a,origin=x1,previous=x0,adjust=t.adjust,sha256_lf=fingerprints(FILES))
        print('Attempt',t.id,t.closure,depth,index,a,flush=True)
        try:
            with np.errstate(all='raise',under='ignore'):
                x,v = t.correct(depth,hint)
                cap = root.levels(t,x,v)
                levels = accounts(t,x,v)
            nominal = max(t.trace[-1]['limit'],max(q['gap'] for q in cap))<=P['raw']
            accounts_ok = all(q['bad']==0 for q in levels)
            f = sub/'solution.npz'
            with f.open('xb') as handle:
                np.savez_compressed(handle,**{k+str(j):u for k,z in [('x',x),('v',v)] for j,u in enumerate(z)})
            row.update(nominal=nominal,accounts_ok=accounts_ok,active=cap,levels=levels,artifact=digest(f))
        except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as e:
            row.update(nominal=False,accounts_ok=False,error=type(e).__name__,detail=str(e))
        row.update(trace=t.trace,target_passed=a==1. and row['nominal'] and row['accounts_ok'])
        write_json(sub/'audit.json',row)
        print('Saved',t.id,t.closure,depth,index,a,row['nominal'],row['accounts_ok'],flush=True)
        if not row['nominal']:
            h = (a-x1)*.5
            if h<P['smallest']:
                return False
        else:
            x0,x1,prev,last = x1,a,last,v
            h = min(P['largest'],h*(2 if len(t.trace)-1<=5 else 1))
        index += 1
    return row['target_passed']


def job(run,local,out,parts,id,closure,last):
    t = Continuation(run,local,parts,id,closure)
    rootdir = out/f'c{id:03}'/closure
    for depth in P['depths']:
        if depth>last or not advance(t,rootdir/f'd{depth}',depth):
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['run','local','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--id',type=int,choices=P['ids'],nargs='+',required=True)
    p.add_argument('--closure',choices=P['closures'],required=True)
    p.add_argument('--last',type=int,choices=P['depths'],default=5)
    args = vars(p.parse_args())
    for i in args.pop('id'):
        job(id=i,**args)
