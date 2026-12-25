"""Six binding line limits. Conditional two-reserve extension of the #371 tree."""
import argparse
from pathlib import Path
from types import FunctionType
import numpy as np

from . import live_tree as t
from .record import ROOT,read,require

DOC = ROOT/'references/lc_evidence_live_cap_20261225.json'
P = read(DOC)
FILES = [*t.FILES,DOC,Path(__file__).resolve()]
ROUTES = ('sc','mica','salt')


def dispatch(m,z,dual):
    """Reallocate the self-operated tonnes holding total tons, toll and activities fixed.

    rho is the shadow charge on ore in salt units. It is already reflected
    in raw_rate. The new multipliers shift the mean and each route's cost.
    """
    lam,psi = dual[:,:3],dual[:,3:]
    a = np.column_stack([z['a_'+k] for k in ROUTES])
    slots = a*m.other
    w = slots/m.slopes
    extra_mc = (w*lam).sum(1)/w.sum(1)
    change = (extra_mc[:,None]-lam)/m.slopes
    rates = z['raw_rate']+change
    own = rates*slots
    toll = z['toll'][:,None]*m.mix
    use = own[:,:2]/m.feed0
    end = z['raw_start']+z['raw_buy']-use
    extra = .5*((m.kR*(z['raw_buy']-1.)**2+m.kB*end**2)*m.feed0).sum(1)
    raw = np.column_stack((z['raw_rho'],np.zeros(len(a))))
    shift = .5*(slots*m.slopes*(change+(z['raw_raise'][:,None]-raw)/m.slopes)**2).sum(1)
    bill = (extra-z['raw_cost'])+(shift-z['raw_dispatch'])
    charge = psi@m.mix-extra_mc
    cash = charge*z['toll']
    bond = z['bond_price']
    z['next_bonds'][:,1] += (cash-bill)/bond
    z['next_bonds'][:,2] -= cash/bond
    z['next_bonds'][:,3] += bill/bond
    z['raw_bond_sum'] -= bill/bond
    for k in ('line_expense','cq','dispatch_cost'):
        z[k] += bill
    for k in ('delta_MC','dispatch_mc'):
        z[k] += extra_mc
    for k in ('seg_fee','charge','fee'):
        z[k] += charge
    for k in ('point_price','advance_price'):
        z[k] += m.tau*charge
    gain = m.usable*(m.other*lam+m.ded*m.mix*psi)/m.shares
    fee = .5*m.other/m.shares*m.slopes*(z['raw_rate']**2-rates**2)-gain
    for j,k in enumerate(ROUTES):
        z['q_'+k] = own[:,j]+toll[:,j]
        z['entry_'+k] += fee[:,j]
    z['activation'] = z['entry_sc']
    slack = np.column_stack([m.usable*slots-own,m.usable*m.ded*m.mix*a-toll])
    z.update(raw_use=use,raw_end=end,raw_cost=extra,raw_dispatch=shift,
             raw_raise=z['raw_raise']+extra_mc,raw_rate=rates,mult=dual,space=slack)
    return z


def equations(z,m):
    price = z['mult']/m.c0.spot
    space = z['space']/(np.r_[m.other,m.ded*m.mix]*m.c0.q)
    return np.where(price.real<space.real,price,space)


class Cap(t.Tree):
    def __init__(self,run,folder,parts,id,closure):
        super().__init__(run,folder,parts,id,'worker')
        require(closure in P['terminal'],'Closure')
        self.closure = closure
        self.nu += 6
        self.clock = self.m.base if self.extra else self.m
        require(self.clock.link==0 and np.allclose(self.clock.expo,1.),'Common exposure')
        require(np.array_equal(self.m.eps[::2,3],-np.ones(8)) and
                np.max(abs(self.policy[:,14:16]))<1.e-10,'Slack pairing and wealth projection')

    def start(self,x):
        return np.column_stack((super().start(x),np.zeros((len(x),6))))

    def allocation(self,x,v):
        z = super().allocation(x,v[:,:-6])
        return dispatch(self.clock,z,v[:,-6:]*self.m.c0.spot)

    def equations(self,x,z,future,scaled):
        # Capacity residuals are normalized here. Absolute slacks, shadow
        # prices and products are additionally audited in physical units.
        f = {k:v.reshape(len(x),8,*v.shape[1:]) for k,v in future.items()}
        base = self.m.conditions(x,z,f,scaled,self.prob).reshape(len(x),self.m.nu)
        return np.column_stack((base,equations(z,self.clock)))

    def residual(self,x,v,child=None,scaled=True):
        if child is not None:
            return super().residual(x,v,child,scaled)
        z = self.allocation(x,v)
        p = self.m.p
        index = (1-z['omega'])*z['p0']**(1-p.epsilon)+z['omega']*z['pb']**(1-p.epsilon)-1
        labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
        base = np.stack([index,labor,z['raw_bond_sum']],1)
        if scaled:
            base /= np.array([1.,self.m.c0.wage,self.m.c0.output])
        cash = x.copy()
        cash[:,12:14] += (x[:,14:16]-self.h[:2])*(z['spot']-x[:,16])[:,None]
        desired = self.start(cash)
        trial = v[:,:-6].copy()
        trial[:,19:22] = desired[:,19:22]
        unbounded = super().allocation(x,trial)
        penalty = v-desired
        if self.closure=='shared':
            penalty[:,8:11] -= penalty[:,7:8]
        for j,k in enumerate(ROUTES,19):
            penalty[:,j] = (z['entry_'+k]-unbounded['entry_'+k])/self.clock.marginal_scale
        return np.column_stack((base,penalty[:,self.fixed],equations(z,self.clock)))


# Keep the same Schur elimination and full step trace, using the new prespecified budget.
Cap.solve = FunctionType(t.Tree.solve.__code__,dict(t.Tree.solve.__globals__,P=P),argdefs=(None,))
