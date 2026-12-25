"""Factorial experiment on own spodumene lines and arrivals, conditional on interior operation.

One linearization, risk portfolio and Taylor recursion per design. The extra
curvatures are benchmark multiples, never inferred from monthly tonnage.
"""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import joint_adjust as ja
from .record import require

FILES = [*ja.FILES,Path(__file__).resolve()]
CASES = {'line':[2,1],'ore':[1,2],'both':[2,2]}
FIXED = dict(s=4,label='separate',rho=0.,source=ja.sr.key_of(4))


def spec(name):
    line,ore = CASES[name]
    return dict(FIXED,name=name,line=line,ore=ore)


class Supply(ja.Joint):
    def __init__(self,case):
        require(case==spec(case['name']),'Predefined supply technology')
        super().__init__(case)
        b = self.base_model
        require(np.allclose(b.slopes,b.curve,atol=1.e-13,rtol=0.)
                and np.all(b.expo==1.) and self.link==0.,'Benchmark technology')
        self.line,self.ore = case['line'],case['ore']
        b.slopes = b.slopes.copy()
        b.slopes[0] *= self.line
        b.H = float((b.other/b.slopes).sum())
        b.load = float(b.other@(b.expo/b.slopes)/b.H)
        b.dispersion = float(np.sum(b.other*(b.expo-b.load)**2/b.slopes))

    def recover(self,x,y,h,loss=None):
        # Keep rho = P0 log(y) and both original units. Substitute the
        # arrival FOC directly into the parent's *stock* accounting. Then
        # revalue the procurement bill and disclose the actual exogenous loss.
        if loss is None:
            loss = np.zeros((len(x),2))
        a = np.log(y[:,22])
        gap = (1.-1./self.ore)*a
        z = super().recover(x,y,h,loss+np.column_stack((gap,0.*gap)))
        z['raw_loss'] = loss
        delta = -.5*self.feed0[0]*self.kR*gap*a
        flow = delta/z['bond_price']
        for k in ('line_expense','cq','dispatch_cost','raw_cost'):
            z[k] += delta
        z['raw_bond_sum'] -= flow
        z['next_bonds'][:,1] -= flow
        z['next_bonds'][:,3] += flow
        return z


def engine(name):
    e = ja.engine(4,'separate')
    e.CASE,e.FILES = spec(name),FILES
    e.sr = SimpleNamespace(Starts=Supply)
    cfg = ja.fj.configure
    configure = FunctionType(cfg.__code__,dict(cfg.__globals__,model=Supply))
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    old = e.state_terms

    def terms(m,n,price_only=False):
        ctx = old(m,n,price_only)
        if m.ore==1:
            return ctx
        # Recompute the current SC reserve, storage and arrival costs and
        # inventory Euler row. Child pressure has its original units. The
        # parent keeps a reference to the same two ore residuals.
        require(e.KEEP[21]==25 and m.dim==24,'SC reserve')
        y = e.coefs(m.real,n)
        rho = ja.fj.pressure(m,y)[0]
        change = (1./m.ore-1.)*rho/m.kR
        old_end = m.widths[25]*ctx['nxt'][21]
        delta = .5*m.feed0[0]*change*(rho+m.kB*(2.*old_end+change))
        bill = delta*(m.positive_anchor[6]*(1.+y[6]))**(-1)
        ctx['nxt'][11] -= bill/m.widths[12]
        ctx['static'][2] -= bill
        ctx['nxt'][21] += change/m.widths[25]
        ctx['ore'][0] += m.kB*change
        return ctx
    e.state_terms = terms
    return e


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--case',required=True,choices=CASES)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--order',type=int,default=6,choices=range(2,7))
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    engine(a.case).solve(a.root/'series'/a.case,a.order,a.resume)
