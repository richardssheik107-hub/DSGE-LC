"""Independent operating decisions with dedicated toll capacity by technology."""
from copy import copy
from pathlib import Path

import numpy as np

from . import marginal_routes as mr, marginal_screen as ms
from .record import require

FILES = list(dict.fromkeys([*ms.FILES,ms.OUT,Path(__file__).resolve()]))
NAMES = mr.MAIN
LABELS = mr.rd.ROUTES


def weighted(weights,values):
    return sum(float(k)*v for k,v in zip(weights,values,strict=True))


def compute(m,q,K,t,dm,a,prev):
    """Per-technology activity in fleet units. Works for arrays and polynomial series."""
    f,d,w,v = m.other,m.ded,m.shares,m.mix
    cap = weighted(f,a)
    H = weighted(f/m.slopes,a)
    L = weighted(f*m.expo/m.slopes,a)
    unit = (q-t-m.r0*cap+dm*L)*H**(-1)
    rate = [m.r0+(unit-float(lam)*dm)/float(k) for lam,k in zip(m.expo,m.slopes,strict=True)]
    toll = [t*b**(-1)/d for b in a]
    fee = m.curve*(weighted(v,toll)-m.r0)+dm-unit
    outlay = 0.
    rent = 0.
    start,change,own = [],[],[]
    for j in range(3):
        r,b,x = rate[j],toll[j],a[j]
        size = x*K**(-1)
        increment = (x-prev[j])*K**(-1)
        k = float(m.slopes[j])
        g = m.g0+m.mc0*(r-m.r0)+.5*k*(r-m.r0)**2
        h = m.g0+m.mc0*(b-m.r0)+.5*m.curve*(b-m.r0)**2
        hours = m.cscale*size**m.eta/m.eta+.5*m.chi*increment**2
        own.append(float(f[j])*x*r)
        outlay += (float(f[j])*x*g+float(d*v[j])*x*h+
                   dm*float(m.expo[j])*own[-1]+float(w[j])*K*hours)
        rent += float(w[j])*(m.cscale*(1-1/m.eta)*size**m.eta+.5*m.chi*increment**2)
        change.append(m.chi*increment)
        entry = (float(f[j])*(g-r*(m.mc0+k*(r-m.r0)))+
                 float(d*v[j])*(h-b*(m.mc0+m.curve*(b-m.r0))))/float(w[j])
        start.append(entry+m.cscale*size**(m.eta-1)+change[-1])
    return dict(fee=fee,mc=m.mc0+unit,bill=outlay+dm*t,rent=rent,entry=start,
                changing=change,own=own,rate=rate,toll=toll)


def base_terms(m,q,K,a,prev):
    marginal = m.p.alpha_q*(q*a**(-1))**m.b
    rate = a*K**(-1)
    difference = (a-prev)*K**(-1)
    bill = marginal*q/(1+m.b)+K*(m.cscale*rate**m.eta/m.eta+.5*m.chi*difference**2)
    rent = m.cscale*(1-1/m.eta)*rate**m.eta+.5*m.chi*difference**2
    return bill,marginal,rent


class Plants(mr.Margins):
    def __init__(self,name):
        require(name in NAMES,'Technology')
        super().__init__(mr.design(name))
        self.ns += 2
        self.nbasis += 2
        self.nu += 2
        self.npositive += 2
        self.positive_anchor = np.r_[self.positive_anchor,self.A,self.A]
        self.scale = np.r_[self.scale,self.scale[20],self.scale[20]]
        self.center = np.r_[self.center,self.A,self.A]

    def recover(self,x,y,h):
        # The original line is used only as a reference for the cost increment.
        z = mr.sa.Adjustment.recover(self,x,y[:,:20],h)
        q,K,t = z['q'],z['capacity'],z['toll']
        a,prev = y[:,19:22].T,x[:,20:23].T
        dm = z['m']-self.p.m_bar
        new = compute(self,q,K,t,dm,a,prev)
        old,old_mc,old_rent = base_terms(self,q,K,a[0],prev[0])
        delta = new['bill']-old-dm*q
        fee = new['fee']
        pay = fee*t
        z['next_bonds'][:,1] += (pay-delta)/z['bond_price']
        z['next_bonds'][:,2] -= pay/z['bond_price']
        z['next_bonds'][:,3] += delta/z['bond_price']
        z['raw_bond_sum'] -= delta/z['bond_price']
        z['charge'] += fee
        z['fee'] += fee
        z['cq'] += delta
        z['line_expense'] += delta
        mc = new['mc']-old_mc-dm
        z['delta_MC'] += mc
        z['delta_rent'] += new['rent']-old_rent
        z['active'] = weighted(self.shares,a)
        z['activation'],z['changing'] = new['entry'][0],new['changing'][0]
        batch = t/self.tau
        z.update(seg_fee=fee,dispatch_cost=delta,dispatch_mc=mc,dispatch_rent=new['rent']-old_rent,
                 batch_new=batch,committed_own=batch-t,unassigned=q-batch,
                 physical_delivery=z['ds']+z['due'],point_price=z['spot']+self.tau*z['charge'],
                 advance_price=z['spot']-self.share*z['U']+self.tau*z['charge']+self.charge_store,
                 composite=1.+0.*q)
        for j,key in enumerate(LABELS):
            tolled = self.mix[j]*t
            z['a_'+key] = a[j]
            z['q_'+key] = new['own'][j]+tolled
            z['feed_'+key] = self.usable*self.shares[j]*a[j]
            z['toll_'+key] = tolled
            z['entry_'+key],z['change_'+key] = new['entry'][j],new['changing'][j]
        return z

    def successors(self,x,z):
        v = super().successors(x,z)
        for j,key in enumerate(LABELS):
            v[:,:,20+j] = z['a_'+key][:,None]
        return v

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        # The first plant's activity is at the old row, followed by two more activities.
        old = copy(self)
        old.nu,old.npositive = 22,20
        s = super(Plants,old).conditions(x,a,f,scaled,probabilities).reshape(len(x),22)
        prob = self.prob if probabilities is None else probabilities
        w = prob*self.p.beta*(f['consumption'][:,:,1]/a['consumption'][:,None,1])**-self.p.gamma[1]
        extra = [(a['entry_'+k]-np.sum(w*f['change_'+k],axis=1))/(self.marginal_scale if scaled else 1.)
                 for k in LABELS[1:]]
        return np.column_stack([s,*extra]).ravel()
