"""Target fixed intermediate processing labor, keep D final assembly and cash rules."""
from pathlib import Path

import numpy as np

from . import dispatch_recipe as tech
from .record import require

FILES = [*tech.FILES,Path(__file__).resolve()]
CHANNELS = ('joint','pool','processing')


def coefficients(base,share,c):
    f0,L0,N0,Y0 = base
    require(0.25/0.85<share<1. and min(f0,L0,N0,Y0)>0,'Positive assembly labor and references')
    extra = c*(.25/share-.25)
    return .25+extra,.60-extra,extra*N0/.6


def stages(f,L,pi,w,base,share,b,c):
    """Net conversion labor out of both material margins. Pay wages only once."""
    f0,L0,N0,Y0 = base
    a,n,ell = coefficients(base,share,c)
    U = f+L
    m = np.exp((1.-b)*(.6*np.log(f/f0)+.4*np.log(L/L0))+b*np.log(U/(f0+L0)))
    value = pi/((1.-b)*.6/f+b/U)
    mu = value*((1.-b)*.4/L+b/U)
    nm = ell*m
    R = (value+w*nm)/a
    na = n*R/w
    Y = Y0*m**a*(na/(N0*n/.6))**n
    return na+nm,Y,R,mu,nm,na,m


class Nested(tech.pools.Pool):
    """Same choice and state dimensions, no resetting inherited decisions."""

    def __init__(self,core,h,share,channel='joint'):
        require(channel in CHANNELS and np.isfinite(h) and abs(np.imag(h))<1.e-12
                and 0.<=np.real(h)<=1. and 0.<share<1. and
                (channel=='joint' or np.real(h)<=.004),'Local partial or registered endpoint')
        super().__init__(core,float(h!=0.))
        p = self.m.p
        require((p.alpha_s,p.alpha_c,p.phi,p.epsilon)==(.15,.1,.15,1.5)
                and abs(p.labor_share-.6)<1.e-14,'Original exponents')
        self.path,self.channel,self.share = h,channel,share
        self.norm = tech.anchors(self.m)
        self.a,self.n,self.ell = coefficients(self.norm,share,0. if channel=='pool' else h)

    def allocation(self,x,v):
        h = self.path
        if h==0.:
            return super().allocation(x,v)
        dtype = np.result_type(x,v,h)
        z = self.core.allocation(x.astype(dtype,copy=False),v.astype(dtype,copy=False))
        f,L,pi,w,q = (z[k] for k in ('ds','picked','flex_price','w','bond_price'))
        require(all(np.isfinite(t).all() and t.real.min()>0. for t in (f,L,pi,w,q)),
                'Positive deliveries and prices')
        b = 0. if self.channel=='processing' else h
        c = 0. if self.channel=='pool' else h
        nd,yb,R,mu,nm,na,M = stages(f,L,pi,w,self.norm,self.share,b,c)
        pb = R/yb
        m,p = self.m,self.m.p
        output = yb*pb**p.epsilon/z['omega']
        y0 = (1.-z['omega'])*z['p0']**(-p.epsilon)*output
        n0 = y0/p.a0
        nw = nd+n0+z['q']/p.al
        worker = w*(nw-z['nw'])/q
        buyer = (R-z['pb']*z['yb']-w*(nd-z['nd']))/q
        bonds = z['next_bonds'].copy()
        bonds[:,0] += worker
        bonds[:,2] += buyer
        bonds[:,3] -= worker+buyer
        shadow = z['shadow_due']+p.beta*m.loss*m.pickup_r/m.late*mu
        return dict(z,nd=nd,nw=nw,n0=n0,y0=y0,yb=yb,pb=pb,output=output,
                    next_bonds=bonds,raw_bond_sum=z['raw_bond_sum']+worker+buyer,
                    queue_shadow=shadow,pool_use=f+L,pool_marginal_f=pi,pool_marginal_l=mu,
                    nprocess=nm,nassembly=na,material=M)
