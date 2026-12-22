"""Separate synthetic dispatch candidates for the O114 operating equilibrium.

Active equipment is shared in fixed proportions. Conditional on total Q and A,
allocate production across three routes at a common marginal processing cost.
The intensity ceiling and available feed are checked, never clipped.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import stock_adjust as sa
from .record import require

FILES = [*sa.FILES,Path(__file__).resolve()]
ROUTES = ['sc','mica','salt']
SHARES = [.40,.35,.25]   # coarse 2023 proportions, not a measured installed-capacity split
HEADROOM = .875          # synthetic usable fraction at the center, never an estimate
CASES = {
    # route with unit scarcity exposure, second batch, advance, inventory adjustment
    'split': ('none',.25,.25,1.),
    'mica': ('mica',.25,.25,1.),
    'sc': ('sc',.25,.25,1.),
    'fast': ('mica',0.,.25,1.),
    'slow': ('mica',.5,.25,1.),
    'advance': ('mica',.25,.5,1.),
    'joint': ('mica',.5,.5,1.),
}


def design(name):
    route,late,e,k = CASES[name]
    return dict(sa.jets.CASE,advance=e,inventory_factor=k,route=route,second=late,
                weights=SHARES.copy(),headroom=HEADROOM,experiment=name)


class Dispatch(sa.Adjustment):
    def __init__(self,case):
        require(case==design(case['experiment']),'Unknown production design')
        sa.sr.Starts.__init__(self,case)
        require(self.interior and self.ns==21 and self.nu==22,'Interior only')
        self.factor = case['inventory_factor']
        self.kI = self.factor*self.c0.spot/self.c0.q
        self.late = case['second']
        self.route = case['route']
        self.shares = np.array(case['weights'])
        self.exposure = np.array([float(key==self.route) for key in ROUTES])
        self.fraction = float(self.shares@self.exposure)
        self.usable = case['headroom']

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        weights = self.shares*np.exp(-x[:,1,None]*self.exposure)
        avail = weights.sum(axis=1)
        q,a = z['q'],z['active']
        mc = self.p.alpha_q*(q/a)**self.b
        shift = mc*(avail**(-self.b)-1)
        spent = q*shift/(1+self.b)
        transfer = spent/z['bond_price']
        z['next_bonds'][:,1] -= transfer
        z['next_bonds'][:,3] += transfer
        z['raw_bond_sum'] -= transfer
        z['cq'] += spent
        z['line_expense'] += spent
        z['delta_MC'] += shift
        z['activation'] -= self.b*spent/a
        z.update(composite=avail,dispatch_cost=spent,dispatch_mc=shift,
                 batch_new=(1-self.e)*z['due']+self.e*z['due_next']/self.loss,
                 committed_own=(1-self.tau)*((1-self.e)*z['due']+self.e*z['due_next']/self.loss),
                 physical_delivery=z['ds']+z['due'],point_price=z['spot']+self.tau*z['charge'],
                 advance_price=z['spot']-self.share*z['U']+self.tau*z['charge']+self.charge_store)
        z['unassigned'] = q-z['batch_new']
        for k,label in enumerate(ROUTES):
            z['q_'+label] = q*weights[:,k]/avail
            z['feed_'+label] = self.usable*weights[:,k]*a
        return z


def engine(name):
    # Use the independent module from stock_adjust. Its closures reference
    # the same module, so its two-sided inventory Euler terms remain active.
    obj = sa.engine(CASES[name][3])
    obj.CASE = design(name)
    obj.sr = SimpleNamespace(Starts=Dispatch)
    obj.FILES = FILES
    original = obj.state_terms

    def state_terms(m,n,price_only=False):
        ctx = original(m,n,price_only)
        if not m.fraction:
            return ctx
        signal = obj.js.variables(n)[1]*(-m.widths[1])
        avail = 1+m.fraction*(signal.exp()-1)
        q,a = ctx['q'],ctx['active']
        inc = m.p.alpha_q*(q/a)**m.b*(avail**(-m.b)-1)
        cost = q*inc/(1+m.b)
        bond = m.positive_anchor[6]*(1+obj.coefs(m.real,n)[6])
        fee = cost*bond**(-1)
        ctx['nxt'][11] -= fee/m.widths[12]
        ctx['static'][2] -= fee
        ctx['static'][3] -= inc
        ctx['static'][19] -= m.b*cost/a
        return ctx

    obj.state_terms = state_terms
    return obj


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=CASES,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,default=6,choices=range(2,8))
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine(args.name).solve(args.out,args.order,args.resume)
