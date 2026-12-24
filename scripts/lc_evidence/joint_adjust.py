"""Correlated operating adjustments. Same pure plan and pure stock curvatures as G6."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import stock_refit as sr
from .record import require

fj = sr.fj
FILES = list(dict.fromkeys([*sr.FILES,Path(__file__).resolve()]))
LABELS = {'plus':.5,'minus':-.5,'separate':0.}
FACTORS = [4,1]


class Joint(fj.fa.Materials):
    """e = Q - N_prev, x = I - I_prev. Cross expense lambda*e*x is a resource flow."""
    def __init__(self,case):
        s,label = case['s'],case['label']
        require(s in FACTORS and label in LABELS,'Unregistered alternative')
        with sr.design(s) as key:
            super().__init__(fj.CASES[key]['key'],'joint',True)
        sr.check(self,s)
        self.rho = LABELS[label]
        self.link = self.rho*np.sqrt(self.k*self.kI)
        require(self.k*self.kI>self.link**2,'Adjustment cost must be positive definite')

    def recover(self,x,y,h,loss=None):
        z = super().recover(x,y,h,loss)
        diff = z['inv']-x[:,18]
        surprise = z['q']-x[:,17]
        bill = self.link*diff*surprise
        change = bill/z['bond_price']
        z['next_bonds'][:,1] -= change
        z['next_bonds'][:,3] += change
        z['raw_bond_sum'] -= change
        # The inherited stock Euler row discounts this derivative at both dates.
        z['adjust_deriv'] += self.link*surprise
        z.update(stock_change=diff,extra_plan_mc=self.link*diff,joint_bill=bill,
                 total_adjustment=.5*self.k*surprise**2+z['adjustment']+bill)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        eq = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),26)
        prob = self.prob if probabilities is None else probabilities
        w = self.p.beta*prob*(f['consumption'][:,:,1]/a['consumption'][:,None,1])**(-self.p.gamma[1])
        eq[:,3] -= a['extra_plan_mc']/(self.c0.spot if scaled else 1.)
        eq[:,18] -= (w*f['extra_plan_mc']).sum(1)/(self.k*(self.qref if scaled else 1.))
        return eq.ravel()


def engine(s,label):
    """Private generator, leaving all older factories and policies intact."""
    with sr.design(s) as key:
        e = fj.engine(key)
    e.CASE = dict(s=s,label=label,rho=LABELS[label],source=key)
    e.FILES = FILES
    e.sr = SimpleNamespace(Starts=Joint)
    # Use the existing coordinate projection with the new economic factory.
    configure = FunctionType(fj.configure.__code__,dict(fj.configure.__globals__,model=Joint))
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    require(tuple(e.KEEP[[11,13,14]])==(12,17,18),'Reduced state indices')
    old,child = e.state_terms,e.next_controls

    def terms(m,n,price_only=False):
        ctx = old(m,n,price_only)
        v = e.js.variables(n)
        surprise = ctx['q']-m.base[17]-v[13]*m.widths[17]
        change = ctx['goods']-m.base[18]-v[14]*m.widths[18]
        require(abs(surprise.v[0])+abs(change.v[0])<1.e-12,'Expansion centre')
        surprise.v[0] = change.v[0] = 0.
        bond = m.positive_anchor[6]*(1+e.coefs(m.real,n)[6])
        fee = m.link*surprise*change*bond**(-1)
        ctx['nxt'][11] -= fee/m.widths[12]
        ctx['static'][2] -= fee
        ctx['static'][3] -= m.link*change
        ctx['static'][17] += m.link*surprise
        return ctx

    def continuation(m,n,ctx,eps,portfolio):
        z = child(m,n,ctx,eps,portfolio)
        if not portfolio:
            gamma = m.p.gamma[1]
            w = m.p.beta/8*(1+ctx['current_c'][1])**gamma*(1+z[8])**(-gamma)
            change = m.positive_anchor[17]*(1+z[17])-m.qref-ctx['goods']
            surprise = m.positive_anchor[0]*(1+z[0])-ctx['plan']
            ctx['static'][16] -= w*m.link*change/m.k
            ctx['static'][17] -= w*m.link*surprise
        return z
    e.state_terms,e.next_controls = terms,continuation
    return e


def location(root,s,label):
    return root/'series'/f's{s}_{label}'


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--s',type=int,required=True,choices=FACTORS)
    p.add_argument('--label',choices=LABELS,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--order',type=int,default=6,choices=range(2,7))
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    engine(a.s,a.label).solve(location(a.root,a.s,a.label),a.order,a.resume)
