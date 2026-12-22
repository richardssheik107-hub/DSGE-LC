"""Separate processing pools for customer feed and own production, a new equilibrium."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import route_dispatch as rd
from .record import require

sa = rd.sa
FILES = [*rd.FILES,Path(__file__).resolve()]
TOLL = [.6,.2,.2]  # stress allocation, not company market shares
CASE = dict(rd.design('mica'),dedicated=TOLL.copy())


class Separate(sa.Adjustment):
    def __init__(self,case):
        require(case==CASE,'Separate line design')
        super().__init__(case['inventory_factor'])
        self.shares = np.array(case['weights'])
        self.mix = np.array(case['dedicated'])
        self.usable = case['headroom']
        self.ded = self.tau*self.c0.commitment*(1-self.e+self.e/self.loss)/self.c0.q
        self.other = self.shares-self.ded*self.mix
        require(self.other.min()>0 and min(self.mix)>0 and abs(sum(self.mix)-1)<1.e-12 and
                self.late==case['second'] and self.e==case['advance'],'Allocation')

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        Q,A,T,N = z['q'],z['active'],z['toll'],z['own']
        w = np.broadcast_to(self.other,(len(x),3)).astype(x.dtype,copy=True)
        w[:,1] *= np.exp(-x[:,1])
        cap = w.sum(1)
        mc = self.p.alpha_q*(N/(A*cap))**self.b
        toll_mc = self.p.alpha_q*(T/(A*self.ded))**self.b
        common = self.p.alpha_q*(Q/A)**self.b
        delta = toll_mc-mc
        cost = (N*mc+T*toll_mc-Q*common)/(1+self.b)
        charge = delta*T
        flow = (charge-cost)/z['bond_price']
        z['next_bonds'][:,1] += flow
        z['next_bonds'][:,2] -= charge/z['bond_price']
        z['next_bonds'][:,3] += cost/z['bond_price']
        z['raw_bond_sum'] -= cost/z['bond_price']
        z['fee'] += delta
        z['charge'] += delta
        z['cq'] += cost
        z['line_expense'] += cost
        z['delta_MC'] += mc-common
        z['activation'] -= self.b*cost/A
        batch = T/self.tau
        z.update(seg_fee=delta,dispatch_cost=cost,dispatch_mc=mc-common,
                 batch_new=batch,committed_own=batch-T,unassigned=Q-batch,
                 physical_delivery=z['ds']+z['due'],point_price=z['spot']+self.tau*z['charge'],
                 advance_price=z['spot']-self.share*z['U']+self.tau*z['charge']+self.charge_store,
                 composite=cap+self.ded)
        for i,label in enumerate(rd.ROUTES):
            z['q_'+label] = N*w[:,i]/cap+T*self.mix[i]
            z['feed_'+label] = self.usable*A*(w[:,i]+self.ded*self.mix[i])
            z['toll_'+label] = T*self.mix[i]
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        v = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        # At fixed T only the old quadratic mismatch contributes theta times
        # its derivative. The new fee is not the derivative of that penalty.
        v[:,3] -= self.theta*a['seg_fee']/(self.c0.spot if scaled else 1.)
        return v.ravel()


def engine():
    obj = sa.engine(CASE['inventory_factor'])
    obj.CASE = CASE
    obj.FILES = FILES
    obj.sr = SimpleNamespace(Starts=Separate)
    old_terms,old_next = obj.state_terms,obj.next_controls

    def prices(m,Q,A,T,signal):
        cap = 1-m.ded+m.other[1]*((-signal).exp()-1)
        mc = m.p.alpha_q*((Q-T)/(A*cap))**m.b
        toll_mc = m.p.alpha_q*(T/(A*m.ded))**m.b
        return mc,toll_mc-mc

    def terms(m,n,price_only=False):
        ctx = old_terms(m,n)
        y,v = obj.coefs(m.real,n),obj.js.variables(n)
        Q,A = ctx['q'],ctx['active']
        due = m.base[19]+m.widths[19]*v[15]
        T = m.tau*((1-m.e)*due+m.e/m.loss*ctx['next_due'])
        mc,charge = prices(m,Q,A,T,m.widths[1]*v[1])
        gap = mc-m.p.alpha_q*(Q/A)**m.b
        expense = (Q*gap+T*charge)/(1+m.b)
        bond = m.positive_anchor[6]*(1+y[6])
        inv = bond**(-1)
        ctx['nxt'][11] += (T*charge-expense)*inv/m.widths[12]
        ctx['nxt'][12] -= T*charge*inv/m.widths[13]
        ctx['static'][2] -= expense*inv
        ctx['static'][3] -= gap
        ctx['static'][18] += m.e/m.loss*m.tau*charge
        ctx['static'][19] -= m.b*expense/A
        return ctx

    def controls(m,n,ctx,eps,portfolio):
        z = old_next(m,n,ctx,eps,portfolio)
        if not portfolio:
            def at(i):
                return m.positive_anchor[i]*(1+z[i])
            L2 = (1-m.late)*at(2)+m.late*ctx['c']
            T = m.tau*((1-m.e)*ctx['next_due']+m.e/m.loss*L2)
            material = m.widths[1]*ctx['nxt'][1]+m.risk_scale*eps[1]*ctx['nxt'][-1]
            _,fee = prices(m,at(0),at(19),T,material)
            g = m.p.gamma[2]
            weight = m.p.beta/8*(1+ctx['current_c'][2])**g*(1+z[9])**(-g)
            ctx['static'][18] += (1-m.e)*m.tau*weight*fee
        return z

    require(obj.KEEP[15]==19,'Order coordinate')
    obj.state_terms,obj.next_controls = terms,controls
    return obj


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,choices=range(2,8),default=6)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine().solve(args.out,args.order,args.resume)
