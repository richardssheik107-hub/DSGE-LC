"""Candidate input procurement with a separate feedstock account for each ore.

Spot material is expensed on use, as in the parent. Extra costs pay for
diversion of arrivals and departures from a target reserve on consignment.
Neither inventory carried for clients nor carbonate stocks enter these accounts.
"""
from pathlib import Path

import numpy as np

from . import queued_availability_path as qa
from .record import close,require

on,pr = qa.on,qa.pr
FILES = list(dict.fromkeys([*pr.FILES,Path(on.__file__).resolve(),Path(qa.__file__).resolve(),
                            *qa.am.FILES,Path(__file__).resolve()]))
ROUTES = on.ROUTES[:2]
MEASURES = [*qa.am.OUTPUT,'earmarked','client','j','toll','physical_delivery','own','ds',
            'a_sc','a_mica','a_salt','point_price','advance_price']
LABELS = MEASURES+['arrivals_sc','arrivals_mica','reserve_sc','reserve_mica',
                  'pressure_sc','pressure_mica','use_sc','use_mica']


class Materials:
    """Two route-specific input prices and optionally two predetermined buffer stocks."""

    def __init__(self,key,family,carry):
        require(key in pr.pq.KEYS and family in qa.FAMILIES and type(carry) is bool,'Feed design')
        m = self.base_model = pr.model(key,family)
        self.storage,self.size = carry,2*int(carry)
        self.ns,self.nu,self.npositive = m.ns+self.size,m.nu+2,m.npositive+2
        self.nbasis = self.ns+1
        self.center = np.r_[m.center,np.zeros(self.size)]
        self.scale = np.r_[m.scale,np.ones(self.size)]
        self.positive_anchor = np.r_[m.positive_anchor,1.,1.]
        self.feed0 = m.other[:2]*m.c0.q
        # Primary quantity units are months of steady own use. A unit change
        # in normalized rush sourcing raises marginal cost by one steady P.
        self.kR = float(m.c0.spot)
        self.kB = self.kR
        require(m.ns==23+2*(family=='joint') and m.npositive==22 and self.npositive==self.nu-2
                and min(self.feed0)>0.,'Plant sizes')

    def __getattr__(self,key):
        return getattr(self.base_model,key)

    def recover(self,x,y,h,loss=None):
        m = self.base_model
        require(x.shape==(len(y),self.ns) and y.shape[1]==self.npositive,'Feed dimensions')
        n = len(x)
        if loss is None:
            loss = np.zeros((n,2))
        require(loss.shape==(n,2),'Supply shock dimensions')
        dtype = np.result_type(x,y,h,loss,float)
        z = m.recover(x[:,:m.ns].astype(dtype,copy=False),y[:,:22],h)
        rho = self.kR*np.log(y[:,22:24])
        signal = np.column_stack([rho,np.zeros(n)])
        a = y[:,19:22]
        cap = a*m.other
        # Equalize augmented marginal costs at the original aggregate Q and T.
        # Given the cost difference, the common increment is a slope-weighted average.
        weights = cap/m.slopes
        u = (weights*signal).sum(1)/weights.sum(1)
        old = np.column_stack([z['q_'+k]-z['toll_'+k] for k in on.ROUTES])/cap
        rates = old+(u[:,None]-signal)/m.slopes
        own = cap*rates
        feed = own[:,:2]/self.feed0
        before = x[:,m.ns:] if self.storage else np.zeros_like(feed)
        receipts = 1.-loss+rho/self.kR
        after = before+receipts-feed if self.storage else np.zeros_like(feed)
        # Independent of the FOC away from equilibrium: in the no-storage
        # case required procurement is exactly use, for all submitted controls.
        if not self.storage:
            receipts = feed
        extra = .5*((self.kR*(receipts-1.+loss)**2+self.kB*after**2)*self.feed0).sum(1)
        # Relative to the cost-minimizing allocation without the input wedge,
        # total own production is fixed and the common first derivative cancels.
        shift = .5*(cap*m.slopes*(rates-old)**2).sum(1)
        bill = extra+shift
        cash = -u*z['toll']
        price = z['bond_price']
        z['next_bonds'][:,1] += (cash-bill)/price
        z['next_bonds'][:,2] -= cash/price
        z['next_bonds'][:,3] += bill/price
        z['raw_bond_sum'] -= bill/price
        for k in ('line_expense','cq','dispatch_cost'):
            z[k] += bill
        for k in ('delta_MC','dispatch_mc'):
            z[k] += u
        for k in ('seg_fee','charge','fee'):
            z[k] -= u
        for k in ('point_price','advance_price'):
            z[k] -= m.tau*u
        # Partial of a*g(q/a) w.r.t. a holding q fixed; route-specific
        # opportunity costs enter via the optimal rate, not as extra cash.
        activation = .5*m.other/m.shares*m.slopes*(old**2-rates**2)
        for j,k in enumerate(on.ROUTES):
            z['q_'+k] = own[:,j]+z['toll_'+k]
            z['entry_'+k] += activation[:,j]
        z['activation'] = z['entry_sc']
        z.update(raw_use=feed,raw_start=before,raw_end=after,raw_loss=loss,raw_buy=receipts,
                 raw_rho=rho,raw_cost=extra,raw_dispatch=shift,raw_raise=u,raw_rate=rates)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        m = self.base_model
        eq = m.conditions(x[:,:m.ns],a,f,scaled,probabilities).reshape(len(x),m.nu)
        if self.storage:
            prob = self.prob if probabilities is None else probabilities
            sdf = self.p.beta*(f['consumption'][:,:,1]/a['consumption'][:,None,1])**-self.p.gamma[1]
            future = np.einsum('bi,bij->bj',sdf*prob,f['raw_rho'])
            r = a['raw_rho']+self.kB*a['raw_end']-future
        else:
            r = a['raw_rho']-self.kR*(a['raw_use']-1.+a['raw_loss'])
        return np.column_stack([eq,r/self.kR if scaled else r]).ravel()

    def successors(self,x,z):
        m = self.base_model
        y = m.successors(x[:,:m.ns],z)
        if not self.storage:
            return y
        return np.concatenate((y,np.broadcast_to(z['raw_end'][:,None],(*y.shape[:2],2))),axis=2)

    def stationary_check(self,sol):
        x = self.center[None].copy()
        h = sol['holdings'][None]
        x[:,self.hslice] = h[:,:2]
        a = self.recover(x,self.positive_anchor[None],h)
        f = {k:v[:,None] for k,v in a.items()}
        e = self.conditions(x,a,f,False,np.ones(1))
        peak = max(abs(e).max(),abs(self.prob@self.successors(x,a)[0]-x).max(),
                   abs(a['raw_use']-1.).max(),abs(a['raw_cost']).max())
        require(peak<1.e-10,'Feed center')
        return float(peak)


def observables(z):
    return np.column_stack([np.log(np.column_stack([z[k] for k in MEASURES])),
                            z['raw_buy'],z['raw_end'],z['raw_rho'],z['raw_use']])


class Access(on.News):
    """Re-select the native portfolio and solve using all feed states at zero risk."""

    def __init__(self,key,family,carry):
        m = self.m = Materials(key,family,carry)
        self.key,self.family = key,family
        sol,self.quality = pr.pc.ms.policy(m)
        q = self.quality
        require(q['neutral']==3 and q['linear']<1.e-8 and q['hedge']<1.e-7 and
                q['slack']>0. and q['radius']<1.00002,'Local solution')
        self.center = m.center.copy()
        self.hedge = sol['holdings'].copy()
        self.center[m.hslice] = self.hedge[:2]
        self.G,self.T = sol['policy'],sol['transition']
        self.width = m.ns+m.npositive
        self.keep = np.r_[0:11,13:m.nu]
        self.factors = {}
        self.J = j = dict(sol['derivatives'])
        j.update(self.differentials())
        self.H = j['fxp']+j['fyp']@self.G
        self.L = j['fy']+self.H@j['ty']
        q['condition'] = float(np.linalg.cond(self.L))
        offset = np.linalg.solve(self.L,-np.column_stack(
            [j['fd']+self.H@j['td'],j['fdp'],j['fyp']]))
        j['release'],j['lag'],j['forecast'] = np.split(offset,[2,4],axis=1)
        self.anchor = self.decode(np.zeros((1,self.width)),np.zeros((1,2)))[1]
        self.origin = observables(self.anchor)[0]

    def decode(self,v,d):
        m = self.m
        x = self.center+m.scale*v[:,:m.ns]
        y = m.positive_anchor*np.exp(v[:,m.ns:])
        return x,m.recover(x,y,np.broadcast_to(self.hedge,(len(x),3)),d)

    def differentials(self):
        n = self.width+2
        v = 1j*qa.STEP*np.eye(n)
        x,z = self.decode(v[:,:-2],v[:,-2:])
        x0,base = self.decode(0.*v[:,:-2],0.*v[:,-2:])
        def block(x,r,t):
            f = {k:u[:,None] for k,u in t.items()}
            e = self.m.conditions(x,r,f,True,np.ones(1))
            return e.imag.reshape(n,-1).T[self.keep]/qa.STEP
        one = block(x,z,base)
        two = block(x0,base,z)
        tr = self.transition(x,z).imag.T/qa.STEP
        y = observables(z).imag.T/qa.STEP
        gap = max(float(abs(a[:,:self.width]-np.column_stack(b)).max())
                  for a,b in ((one,(self.J['fx'],self.J['fy'])),(two,(self.J['fxp'],self.J['fyp'])),
                              (tr,(self.J['tx'],self.J['ty']))))
        close(gap,0.,1.e-10)
        self.quality['derivative'] = gap
        return dict(fd=one[:,-2:],fdp=two[:,-2:],td=tr[:,-2:],obs=y)

    def solve(self,d):
        require(d.ndim==3 and d.shape[2]==2 and np.isfinite(d).all() and
                len(d)>1 and not d[-1].any(),'Finite feed messages')
        m,j = self.m,self.J
        b = np.zeros((*d.shape[:2],m.npositive))
        for i in reversed(range(len(b)-1)):
            b[i] = d[i]@j['release'].T+d[i+1]@j['lag'].T+b[i+1]@j['forecast'].T
        x = np.zeros((*d.shape[:2],m.ns))
        for i in range(len(x)-1):
            x[i+1] = x[i]@self.T.T+b[i]@j['ty'].T+d[i]@j['td'].T
        v = np.concatenate([x,x@self.G.T+b],axis=-1)
        return v,np.concatenate([v,d],axis=-1)@j['obs'].T

    def linear(self,d):
        v,y = self.solve(d[:,None,:])
        return v[:,0],y[:,0]
