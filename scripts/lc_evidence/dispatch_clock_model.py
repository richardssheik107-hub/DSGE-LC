"""Compulsory waiting for release of purchased material. No voluntary holding."""
from pathlib import Path

import numpy as np

from . import dispatch_buffer_model as old
from .record import require

FILES = [*old.FILES,Path(__file__).resolve()]
LAST = 4


def lift(x,v):
    require(len(x)==len(v)==LAST+1,'Fixed D pilot depth')
    return ([np.column_stack((a,np.zeros(len(a)),np.full(len(a),j))) for j,a in enumerate(x)],
            [np.column_stack((b,np.zeros(len(b)))) for b in v])


def release(f,J,h,a):
    return (1.-h)*f+a*J,h*f


def costs(p,J):
    return (p.storage_linear+.5*p.storage_quadratic*J)*J


class Clock(old.Buffer):
    ns,nu = 29,33

    def __init__(self,t,h,entry='empty'):
        super().__init__(t)
        require(entry in ('empty','stationary_entry') and np.isfinite(h) and
                0.<=np.real(h)<=1. and abs(np.imag(h))<1.e-10,'One release fraction')
        self.h,self.entry = h,entry
        self.s = np.r_[t.s,h*(t.m.c0.flexible if entry=='stationary_entry' else 0.),0.]

    def allocation(self,x,v,leaf=None):
        n = len(x)
        require(x.shape==(n,self.ns) and v.shape==(n,self.nu) and
                np.isfinite(x).all() and np.isfinite(v).all(),'One row per decision')
        dtype = np.result_type(x,v,self.h)
        z = self.core.allocation(x[:,:27].astype(dtype,copy=False),v[:,:32].astype(dtype,copy=False))
        last = x[:,28].real>=LAST-.5
        if leaf is not None:
            require((last==leaf).all(),'Dated final treatment')
        h = np.where(last,0.,self.h)
        m,p = self.m,self.m.p
        f,J,pi = z['ds'],x[:,27],z['flex_price']
        d,stock = release(f,J,h,m.loss)
        val = pi*np.exp(v[:,32])
        bill = costs(p,stock)
        require(all(np.isfinite(y).all() and (y.real>0.).all()
                    for y in (f,d,val,z['w'],z['bond_price'],z['picked'])),
                'Positive flexible use and input value')
        rev = val*d/p.alpha_s
        old_rev = pi*f/p.alpha_s
        dr = rev-old_rev
        output_ratio = (rev/old_rev)**p.labor_share*(d/f)**p.alpha_s
        price_ratio = (rev/old_rev)/output_ratio
        factor = output_ratio*price_ratio**p.epsilon
        change_n = p.labor_share*dr/z['w']
        change_all = change_n+z['n0']*(factor-1.)
        worker = z['w']*change_all/z['bond_price']
        buyer = (dr-z['w']*change_n-bill)/z['bond_price']
        bonds = z['next_bonds'].copy()
        bonds[:,0] += worker
        bonds[:,2] += buyer
        bonds[:,3] -= worker+buyer
        shadow = z['queue_shadow']+p.beta*m.loss*m.pickup_r/m.late*p.alpha_c*dr/z['picked']
        return dict(z,nd=z['nd']+change_n, nw=z['nw']+change_all, n0=z['n0']*factor,
                    y0=z['y0']*factor,yb=z['yb']*output_ratio,pb=z['pb']*price_ratio,
                    output=z['output']*factor,next_bonds=bonds,
                    raw_bond_sum=z['raw_bond_sum']+worker+buyer,queue_shadow=shadow,
                    buyer_open=J,buyer_stock=stock,buyer_use=d,buyer_fee=bill,buyer_value=val)

    def move(self,x,z):
        state = super().move(x,z)
        stage = np.broadcast_to(x[:,None,28:29]+1.,state[:,:,:1].shape)
        return np.concatenate((state,stage),axis=2)

    def raw_gap(self,z,future):
        p,h = self.m.p,self.h
        n = len(z['ds'])
        k = future['buyer_value'].size//n
        require(k in (8,16),'Entire native support')
        after = future['consumption'].reshape(n,k,4)[:,:,2]
        prob = self.prob if k==8 else self.m.prob
        m = p.beta*(z['consumption'][:,2,None]/after)**p.gamma[2]*prob
        gradient = p.storage_linear+p.storage_quadratic*z['buyer_stock']
        next_value = np.sum(m*future['buyer_value'].reshape(n,k),axis=1)
        return (z['flex_price']+h*gradient-(1.-h)*z['buyer_value']-self.m.loss*h*next_value)

    def equations(self,x,z,future,scaled=True):
        require(np.all(x[:,28].real<LAST-.5),'Dynamic stages only')
        native = self.core.equations(x[:,:27],z,future,scaled)
        gap = self.raw_gap(z,future)
        return np.column_stack((native,gap/self.m.pref if scaled else gap))

    def residual(self,x,v,child=None,scaled=True):
        if child is not None:
            return super().residual(x,v,child,scaled)
        # At stage four J is used up. Buffer reprojects the debt row once.
        z = self.allocation(x,v,leaf=True)
        out = super().residual(x,v,None,scaled)
        out[:,-1] = (z['flex_price']-z['buyer_value'])/(self.m.pref if scaled else 1.)
        return out

    def measure(self,x,v):
        status = super().measure(x,v)
        raw = float(abs(self.residual(x[-1],v[-1],None,False)).max())
        status['raw'][-1] = raw
        status['limit'] = max(status['limit'],raw)
        status['merit'] = max(status['merit'],raw)
        return status
