"""Stress a simple, post hoc covariance contrast over every start in 240 months."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np

from . import moment_span as ms
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_simple_contrast_20261225.json'
FILES = [*ms.FILES,ms.OUT,Path(__file__).resolve()]
PLAN = dict(coefficients=[0,0,-6,4,6,0,0,0,2,1,0,0,0],starts=[0,218],length=22,
            origin='Post-hoc. Rounded the price, futures and inventory terms of the extended screen. '
                   'Not an independently chosen empirical hypothesis.',
            terms=ms.LABELS,shock='Full 3 by 3 common covariance; no cross-date correlations',
            tolerance=1.e-9)
W = np.array(PLAN['coefficients'])
native = FunctionType(ms.native.__code__,dict(vars(ms),PLAN=dict(ms.PLAN,starts=[218])))


def series(H):
    # At date k the impulse lag of an innovation j months before the final level is j+k-21.
    # One more burn-in date adds one rank contribution, leaving the other terms unchanged.
    lag = np.arange(240)[None,:]+np.arange(-21,1)[:,None]
    L = H[lag.clip(min=0)]*(lag>=0)[:,:,None,None]
    p,q,i,b = [X for X in L.transpose(2,0,1,3)]
    p,q,i,b = np.diff(p,axis=0),np.diff(q,axis=0),np.diff(i,axis=0),b[1:]
    def tensor(x,y):
        a,c = [v-v.mean(0) for v in (x,y)]
        g = np.einsum('tni,tnj->nij',a,c)/(len(x)-1)
        return .5*(g+g.transpose(0,2,1))
    return tensor(p,p),(-6*tensor(p,q)+4*tensor(b,b)+6*tensor(b,p)+2*tensor(i,b)+tensor(i[:-1],q[1:]))


def bound(P,A,market):
    def cumulative(T):
        return T.cumsum(0)[21:]
    B = np.linalg.inv(np.linalg.cholesky(cumulative(P)))
    low = np.linalg.eigvalsh(B@cumulative(A)@B.transpose(0,2,1))[:,0]
    # For each date allow Sigma <= Sigma_j <= r Sigma. Drop the positive part of the
    # extra contribution, giving a sufficient lower bound, not a sharp frontier.
    D = A-market*P
    e,U = np.linalg.eigh(D)
    N = (U*np.maximum(-e[:,None,:],0.))@U.transpose(0,2,1)
    scaledN = B@cumulative(N)@B.transpose(0,2,1)
    penalty = np.linalg.eigvalsh(scaledN)[:,-1]
    require(penalty.min()>0. and np.isfinite(low).all(),'Variance sensitivity')
    return low,1.+(low-market)/penalty


def summary(rows,ref):
    out = {}
    for k,t in [('all',range(219)),('registered',ms.PLAN['starts']),('after20',range(20,219))]:
        active = [r for r in rows if r['start'] in t]
        require(len(active)==24*len(t),'Exhaustive starts')
        worst = min(active,key=lambda r:r['lower'])
        out[k] = dict(n=len(active),worst=worst,
                      gap=float(worst['lower']-ref),sufficient=float(min(r['ratio'] for r in active)),
                      separated=sum(r['lower']>ref+PLAN['tolerance'] for r in active))
    return out


def individual(base,old,trial,limit):
    # The ratio of expected sample moments is not a pointwise inequality.
    v = []
    for g in ('first','fresh','reference'):
        r,z,_ = ms.rm.jc.unpack(trial,4,'separate',g,'ratio')
        ms.rm.jc.provenance(base,old,trial,r)
        require(r['failures']==0 and r['archive']==next(a['archive'] for a in
                read(ms.rm.jc.certificate('ratio'))['cases'] if a['design']==g),'Validated paths')
        for t in ms.PLAN['starts']:
            p = ms.rm.jc.st.mj.model({k:z[k][:,t:t+22] for k in ms.rm.jc.st.COLS},.5)
            j = np.arange(20)
            for i,x in enumerate(p):
                C = ms.moments(x[:,None,:,None],j,j+1)[:,0,0]
                v.append(dict(group=g,t=t,path=i,score=float(W@C/C[0]),p=float(C[0])))
    s = np.array([a['score'] for a in v])
    return v,dict(n=len(v),below=int((s<=limit).sum()),span=[s.min(),np.median(s),s.max()],
                  ratio=float(np.average(s,weights=[a['p'] for a in v])))


def study(a):
    private_directory(a.out)
    prev = ms.validate(read(ms.OUT))
    file = a.source/'operators.npz'
    require(digest(file)==prev['operators'],'Study input')
    with np.load(file,allow_pickle=False) as data:
        markets = {k:[float(v.min()),float(v.max())] for k in ms.PLAN['datasets'] for v in [data[k]@W]}
        native_G = data['raw']
    high = markets['envelope'][1]
    rows = []
    num = 0
    for s in ms.PLAN['factors']:
        for label in ms.PLAN['arms']:
            for h,response in enumerate(native(s,label)):
                P,A = series(response)
                low,ratio = bound(P,A,high)
                for start in ms.PLAN['starts']:
                    G = native_G[num]
                    np.testing.assert_allclose(P[:22+start].sum(0),G[0],atol=1.e-15,rtol=1.e-10)
                    np.testing.assert_allclose(A[:22+start].sum(0),np.einsum('n,nij->ij',W,G),atol=1.e-15,rtol=1.e-10)
                    num += 1
                for t in range(219):
                    rows.append(dict(s=s,label=label,corner=h,start=t,lower=float(low[t]),ratio=float(ratio[t])))
            print(s,label,min(r['lower'] for r in rows),flush=True)
    scores,cases = individual(a.base,a.old,a.trial,high)
    return finish(a.out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),inputs=prev['operators'],scores=markets,
                  tests=summary(rows,high),windows=cases),{'checks.csv':rows,'score.csv':scores})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['windows']['n']==192 and v['inputs']==read(ms.OUT)['operators'],'Coverage')
    for k,n in [('all',5256),('registered',96),('after20',4776)]:
        r = v['tests'][k]
        require(r['n']==n and (r['gap']>PLAN['tolerance'])==(r['separated']==n) and
                abs(r['gap']+v['scores']['envelope'][1]-r['worst']['lower'])<1.e-11,'All starts')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','trial','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    result = validate(study(a))
    print(result['scores'],result['tests'],result['windows'])
    if a.publish:
        write_json(OUT,result)
