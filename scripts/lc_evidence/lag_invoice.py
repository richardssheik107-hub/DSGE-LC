"""Lagged mineral reference prices and the incentive to change free stocks."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import chain_response as cr
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

dt = cr.dt
OUT = VERIFY/'lc_evidence_lag_invoice_20261222.json'
FILES = [*cr.FILES,cr.OUT,Path(__file__).resolve()]
RULES = {'none':[0.,0.,0.,0.], 'spot':[1.,0.,0.,0.], 'forward':[0.,1.,0.,0.],
         'last':[0.,0.,1.,0.], 'two_back':[0.,0.,0.,1.], 'prior_pair':[0.,0.,.5,.5],
         'through_current':[.5,0.,.5,0.]}
PLAN = dict(windows=RULES,adjust=[0.,1.,4.],steps=69,rate=1.,
            note='First-order interaction only. A spot-price index proxy at selected lags, '
                 'not a mine invoice reconstruction. Rate is one relative to m0/P0. All '
                 'settlements are at completion. No new endowment or resource cost of index transfer.')


class Invoice(cr.sl.sa.Adjustment):
    def __init__(self,rule,adjust):
        super().__init__(adjust)
        self.rule = rule
        self.ns += 2
        self.nbasis += 2
        self.center = np.r_[self.center,self.c0.spot,self.c0.spot]
        self.scale = np.r_[self.scale,np.repeat(self.c0.spot*.01,2)]
        self.B = np.zeros((self.ns,4))
        self.B[:4,:] = np.diag(self.p.shock_scales/self.scale[:4])
        # Match the local verification interface by repeating each sign atom.
        self.signs = self.eps = np.repeat(self.eps,2,axis=0)
        self.prob = np.full(32,1/32)
        self.branch_count = 32

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        idx = np.column_stack((z['spot'],z['forward'],x[:,21],x[:,22]))
        L = (idx/self.c0.spot-1.)@np.asarray(RULES[self.rule])*self.p.m_bar
        payment = L*z['q']/z['bond_price']
        z['next_bonds'][:,0] += payment
        z['next_bonds'][:,1] -= payment
        z.update(unit=L,early=np.full_like(L,self.share))
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        v = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        v[:,3] -= a['unit']/(self.c0.spot if scaled else 1.)
        return v.ravel()

    def successors(self,x,z):
        xp = super().successors(x,z)
        xp[:,:,21] = z['spot'][:,None]
        xp[:,:,22] = x[:,21,None]
        return xp


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [(r['rule'],r['adjust']) for r in v['results']]==
            list(product(RULES,PLAN['adjust'])),'Cases')
    for r in v['results']:
        if 'error' in r:
            require(bool(r['error']),'Failure label')
            continue
        t = r['test']
        require(t['neutral']==3 and t['radius']<1.00002 and t['hedge']<1e-7 and
                max(t[k] for k in ['slope','steady','price','gap'])<1e-8 and
                t['variance']>0 and len(r['minimum'])==len(dt.FLOORS)+1,'Solution')
        require(r['support']==(min(r['minimum'].values())>0),'Slack')
        close(r['route']['pq'],sum(r['sources']))
    return v


def run(out):
    private_directory(out)
    prev = cr.validate(read(cr.OUT))['groups']
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),results=[])
    rows = []
    for rule,adjust in product(RULES,PLAN['adjust']):
        r = dict(rule=rule,adjust=adjust)
        v['results'].append(r)
        m = Invoice(rule,adjust)
        try:
            s,test = dt.solve(m)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as err:
            r['error'] = str(err)
            continue
        a,lo,raw = dt.pulses(m,s)
        ref = np.zeros((69,4))
        weights = RULES[rule]
        for j,w in enumerate(weights):
            lag = max(j-1,0)
            ref[lag:] += w*a[:69-lag,4 if j==1 else 0]
        mat = np.zeros_like(ref)
        mat[:,1] = m.p.shock_scales[1]*m.p.shock_persistence[1]**np.arange(69)
        lo['gross_input'] = float(m.p.m_bar*(1.-abs(mat+ref).sum()))
        chain = cr.chain(a)
        if rule=='none' or (adjust==0. and rule in ['spot','forward']):
            k = ('stock' if rule=='none' else 'index')
            code = adjust if rule=='none' else rule+'_1.0'
            benchmark = next(row for row in prev[k] if row['id']==code)['chain']
            for metric in ['now','future','spread','surprise','error_width','serial']:
                close(chain[metric],benchmark[metric],1e-9)
        p,q = dt.changes(a[:,:2],37,64)
        parts = (p*q).reshape(-1,4).sum(0)/(np.linalg.norm(p)*np.linalg.norm(q))
        f = out/f'{rule}_{adjust}.npy'
        np.save(f,a,allow_pickle=False)
        r.update(test={**test,**raw},minimum=lo,support=bool(min(lo.values())>0),
                 chain=chain,sources=parts.tolist(),sha=digest(f),**dt.summary(a))
        rows.append(dict(rule=rule,adjust=adjust,**r['route'],ps=r['stock']['ps'],
                         now=chain['now'],future=chain['future'],free=lo['free']))
        print(rule,adjust,round(r['route']['pq'],3),round(r['stock']['ps'],3),flush=True)
    return finish(out,validate(v),{'invoice.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    r = run(args.out)
    if args.publish:
        write_json(OUT,r)
