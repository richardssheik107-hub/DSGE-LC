"""CPU fast path for the scaled #480 worker leaf in Tree.block. No method overrides."""
from pathlib import Path

import numpy as np

from . import live_cap, live_credit, plant_decision
from .record import require

FILES = list(dict.fromkeys([*live_credit.FILES,*live_cap.FILES,Path(plant_decision.__file__).resolve(),
                           Path(__file__).resolve()]))


def _target(m,x,goal,z):
    """Only q, U, delta_MC and the three entry values of the virtual allocation.

    The virtual control replaces output and active hours and drops the six
    capacity rents. Its inventory, delivery book and raw purchases are shared.
    Keep the original arithmetic order even where terms cancel algebraically.
    """
    p = m.p
    q = m.positive_anchor[0]*np.exp(goal[:,0])
    hours = m.positive_anchor[19:22]*np.exp(goal[:,19:22])
    K,T = z['capacity'],z['toll']
    prior = p.inventory_survival*x[:,18]
    delivered = q+prior-z['inv']
    early = m.e*z['due_next']/m.loss
    urgency = m.share*(delivered-early)-m.loss*x[:,18]
    U = m.u*np.where(urgency.real>0,urgency,0.)

    # Lines.recover computes q/a directly; Plants.recover then subtracts
    # the old marginal evaluated via q*(a**-1). Do not fold these together.
    a = hours.T
    dm = z['m']-p.m_bar
    new = plant_decision.compute(m,q,K,T,dm,a,x[:,20:23].T)
    delta = p.alpha_q*(q/a[0])**m.b-p.alpha_q*(q/K)**p.nu_q
    old_mc = p.alpha_q*(q*a[0]**(-1))**m.b
    delta += new['mc']-old_mc-dm

    # Materials.recover prices feed on virtual own capacity. Preserve the
    # add/subtract of customer tonnes before dividing by the slot count.
    cap = hours*m.other
    weights = cap/m.slopes
    signal = np.column_stack([z['raw_rho'],np.zeros(len(x))])
    shift = (weights*signal).sum(1)/weights.sum(1)
    delta += shift
    toll = [z['toll_'+key] for key in live_cap.ROUTES]
    old = np.column_stack([own+t-t for own,t in zip(new['own'],toll,strict=True)])/cap
    rates = old+(shift[:,None]-signal)/m.slopes
    fee = .5*m.other/m.shares*m.slopes*(old**2-rates**2)
    entry = [term+fee[:,j] for j,term in enumerate(new['entry'])]
    return q,U,delta,entry


def leaf(t,x,v):
    """Return all 32 scaled residuals for N real or complex #480 leaf rows.

    Use only on the child=None path, with a #441 worker tree. No mutation
    of the tree, input arrays, terminal policy, steps or active-set tests.
    """
    m,p = t.m,t.m.p
    require(x.ndim==2 and x.shape[1]==27 and len(x)>0 and v.shape==(len(x),32) and
            t.closure=='worker' and not t.extra and t.consumption==9 and t.n==24 and
            t.clock is m and m.link==0. and not m.delayed and m.carry and m.storage and
            m.origin==17 and m.l==2,'Scaled common worker leaf with carried feed')
    z = t.allocation(x,v)
    index = (1-z['omega'])*z['p0']**(1-p.epsilon)+z['omega']*z['pb']**(1-p.epsilon)-1
    labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
    clear = np.column_stack([index,labor,z['raw_bond_sum']])
    clear /= np.array([1.,m.c0.wage,m.c0.output])
    cash = x.copy()
    cash[:,12:14] += (x[:,14:16]-t.h[:2])*(z['spot']-x[:,16])[:,None]
    goal = t.start(cash)
    q,U,delta,entry = _target(m,x,goal,z)
    gap = v-goal
    A = x[:,6]+x[:,9:11]@p.ramp_weights
    actual = z['delta_MC']+p.alpha_q*(z['q']/A)**p.nu_q
    target = delta+p.alpha_q*(q/A)**p.nu_q
    d = m.k+p.adjustment_q*(1.+p.beta)
    gap[:,0] = (actual-target+m.share*(z['U']-U)+d*(z['q']-q))/m.c0.spot
    for j,key in enumerate(live_cap.ROUTES):
        gap[:,19+j] = (z['entry_'+key]-entry[j])/m.marginal_scale
    qty = z['inv']/m.qref
    gap[:,17] = np.where(qty.real<gap[:,17].real,qty,gap[:,17])
    out = np.column_stack((clear,gap[:,t.fixed],live_cap.equations(z,m)))
    # The credit wrapper uses exactly the same actual allocation.
    slack = z['next_bonds'][:,2]-p.debt_floors[2]
    out[:,t.consumption] = live_credit.cap(out[:,t.consumption],slack,m.c0.output)
    return out
