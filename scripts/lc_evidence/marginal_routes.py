"""Three flexible production margins and a dedicated toll pool. Separate synthetic candidates."""
import argparse
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import contract_pool as cp
from .record import require

sa,rd = cp.sa,cp.rd
FILES = [*cp.FILES,Path(__file__).resolve()]
EXPOSURES = {'all':[1.,1.,1.],'rock':[1.,1.,0.],'buffer':[1.,.5,0.],'reverse':[.5,1.,0.]}
SLOPES = {'same':[1.,1.,1.],**{''.join(str(int(2*v)) for v in h):list(h)
                             for h in itertools.permutations([.5,1.,2.])}}
# A priori controls, opposing responsiveness rankings, two alternative procurement arrangements.
# Each number is TWICE the unnormalised slope. Order is spodumene, mica, brine.
MAIN = ['same_all','214_all','124_all','214_rock','124_rock','214_buffer','214_reverse']


def design(name):
    code,expo = name.split('_')
    require(code in SLOPES and expo in EXPOSURES,'Design')
    return dict(sa.jets.CASE,inventory_factor=1.,weights=rd.SHARES.copy(),headroom=rd.HEADROOM,
                second=.25,dedicated=cp.TOLL.copy(),case_name=name,
                relative_slopes=SLOPES[code].copy(),pass_through=EXPOSURES[expo].copy())


class Margins(cp.Separate):
    def __init__(self,case):
        require(case==design(case['case_name']),'Undeclared experiment')
        super().__init__(cp.CASE)
        self.expo = np.array(case['pass_through'])
        self.r0 = float(self.c0.q/self.A)
        self.mc0 = self.p.alpha_q*self.r0**self.b
        self.g0 = self.mc0*self.r0/(1+self.b)
        self.curve = self.b*self.mc0/self.r0
        raw = np.array(case['relative_slopes'])
        # Fix aggregate own-run curvature to the common benchmark.
        self.slopes = raw*(self.other@(1/raw))/(1-self.ded)*self.curve
        self.H = float(np.sum(self.other/self.slopes))
        self.load = float(self.other@(self.expo/self.slopes)/self.H)
        self.dispersion = float(np.sum(self.other*(self.expo-self.load)**2/self.slopes))
        self.mean_load = float(self.other@self.expo)
        require(abs(self.H*self.curve-1+self.ded)<1.e-12 and
                min(self.slopes)>0 and self.r0<self.usable,'Local convex branch')

    def recover(self,x,y,h):
        z = sa.Adjustment.recover(self,x,y,h)
        Q,A,T = z['q'],z['active'],z['toll']
        dm = z['m']-self.p.m_bar
        cost,mc,delta,entry,unit = increments(self,Q,A,T,dm)
        charge = delta*T
        z['next_bonds'][:,1] += (charge-cost)/z['bond_price']
        z['next_bonds'][:,2] -= charge/z['bond_price']
        z['next_bonds'][:,3] += cost/z['bond_price']
        z['raw_bond_sum'] -= cost/z['bond_price']
        z['fee'] += delta
        z['charge'] += delta
        z['cq'] += cost
        z['line_expense'] += cost
        z['delta_MC'] += mc
        z['activation'] += entry
        batch = T/self.tau
        z.update(seg_fee=delta,dispatch_cost=cost,dispatch_mc=mc,
                 batch_new=batch,committed_own=batch-T,unassigned=Q-batch,
                 physical_delivery=z['ds']+z['due'],point_price=z['spot']+self.tau*z['charge'],
                 advance_price=z['spot']-self.share*z['U']+self.tau*z['charge']+self.charge_store,
                 composite=1.+0.*A)
        for i,label in enumerate(rd.ROUTES):
            speed = self.r0+(unit-self.expo[i]*dm)/self.slopes[i]
            z['q_'+label] = self.other[i]*A*speed+T*self.mix[i]
            z['feed_'+label] = self.usable*A*self.shares[i]
            z['toll_'+label] = T*self.mix[i]
        return z


def margins(m,q,a,t,dm):
    ia = a**(-1)
    dev = (q-t)*ia-(1-m.ded)*m.r0
    toll_dev = t*ia/m.ded-m.r0
    unit = dev/m.H+m.load*dm
    charge = m.curve*toll_dev+dm-unit
    return dev,toll_dev,unit,charge


def increments(m,q,a,t,dm):
    """Minimized resource bill net of the common isoelastic processing and input cost."""
    dev,td,unit,fee = margins(m,q,a,t,dm)
    old = m.p.alpha_q*(q*a**(-1))**m.b
    change = (dev**2/(2*m.H)+m.load*dm*dev-.5*m.dispersion*dm**2+
              m.ded*.5*m.curve*td**2+m.mean_load*m.r0*dm)
    new = m.g0*a+m.mc0*(q-m.r0*a)+a*change+dm*t
    cost = new-q*(dm+old/(1+m.b))
    mc = m.mc0+unit-dm-old
    activation = (cost-q*mc-t*fee)*a**(-1)
    return cost,mc,fee,activation,unit


def engine(name):
    case = design(name)
    obj = sa.engine(case['inventory_factor'])
    obj.CASE,obj.FILES,obj.sr = case,FILES,SimpleNamespace(Starts=Margins)
    old_terms,old_next = obj.state_terms,obj.next_controls

    def terms(m,n,price_only=False):
        ctx = old_terms(m,n)
        y,v = obj.coefs(m.real,n),obj.js.variables(n)
        due = m.base[19]+m.widths[19]*v[15]
        t = m.tau*((1-m.e)*due+m.e/m.loss*ctx['next_due'])
        dm = m.p.m_bar*((m.widths[1]*v[1]).exp()-1)
        cost,mc,fee,entry,_ = increments(m,ctx['q'],ctx['active'],t,dm)
        inv = (m.positive_anchor[6]*(1+y[6]))**(-1)
        ctx['nxt'][11] += (t*fee-cost)*inv/m.widths[12]
        ctx['nxt'][12] -= t*fee*inv/m.widths[13]
        ctx['static'][2] -= cost*inv
        ctx['static'][3] -= mc
        ctx['static'][18] += m.e/m.loss*m.tau*fee
        ctx['static'][19] += entry
        return ctx

    def controls(m,n,ctx,eps,portfolio):
        z = old_next(m,n,ctx,eps,portfolio)
        if not portfolio:
            def at(i):
                return m.positive_anchor[i]*(1+z[i])
            due2 = (1-m.late)*at(2)+m.late*ctx['c']
            toll = m.tau*((1-m.e)*ctx['next_due']+m.e/m.loss*due2)
            state = m.widths[1]*ctx['nxt'][1]+m.risk_scale*eps[1]*ctx['nxt'][-1]
            fee = margins(m,at(0),at(19),toll,m.p.m_bar*(state.exp()-1))[-1]
            g = m.p.gamma[2]
            weight = m.p.beta/8*(1+ctx['current_c'][2])**g*(1+z[9])**(-g)
            ctx['static'][18] += (1-m.e)*m.tau*weight*fee
        return z
    require(obj.KEEP[15]==19,'Order coordinate')
    obj.state_terms,obj.next_controls = terms,controls
    return obj


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,choices=range(2,8),default=6)
    cli.add_argument('--resume',action='store_true')
    arg = cli.parse_args()
    engine(arg.name).solve(arg.out,arg.order,arg.resume)
