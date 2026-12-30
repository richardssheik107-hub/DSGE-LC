"""Physical recipe with an explicit D limit and no extra shocks."""
from pathlib import Path

import numpy as np

from . import dispatch_recipe as tech
from .record import require

FILES = [*tech.FILES,Path(__file__).resolve()]
CHANNELS = ('full','substitution','units')


def anchors(m,share):
    f,L,N,Y = tech.anchors(m)
    R = m.c0.spot*(f+L)/share
    return f,L,N,Y,.8*(1.-share)*R/m.c0.wage,R/m.c0.price_b


def technology(f,L,price,wage,anchor,b,c,share):
    """Solve intratemporal FOCs without dividing by 1-b at b=1."""
    f0,L0,N0,Y0,N1,Y1 = anchor
    U,nu = f+L,.8
    hf = (1.-b)*.6/f+b/U
    hL = (1.-b)*.4/L+b/U
    v = price/hf
    a = .25+c*(share-.25)
    N = N0*np.exp(c*np.log(N1/N0))
    Y = Y0*np.exp(c*np.log(Y1/Y0))
    lm = (1.-b)*(.6*np.log(f/f0)+.4*np.log(L/L0))+b*np.log(U/(f0+L0))
    A = np.log(v*nu*(1.-a)/(wage*a*N))
    den = 1.-b+nu*b
    ln = ((1.-b)*A+b*lm)/den
    lb = nu*ln
    if abs(b)<1.e-10:
        ly = a*lm+(1.-a)*lb-.5*b*a*(1.-a)*(lm-lb)**2
    else:
        rdiff = b*(lm-nu*A)/den
        ly = lm-(1.-b)/b*np.log1p((1.-a)*np.expm1(rdiff))
    nd = N*np.exp(ln)
    return nd,Y*np.exp(ly),v+wage*nd/nu,v*hL


class Formula(tech.pools.Pool):
    """Intermediate values continue to a single endpoint. No policy selection."""

    def __init__(self,core,h,share,channel='full'):
        require(channel in CHANNELS and np.isfinite(h) and abs(np.imag(h))<1.e-12
                and 0.<=np.real(h)<=1. and 0.<share<1. and
                (channel=='full' or np.real(h)<=.004),'Local partial or registered endpoint')
        super().__init__(core,float(h!=0.))
        p = self.m.p
        require((p.alpha_s,p.alpha_c,p.phi,p.epsilon)==(.15,.1,.15,1.5)
                and abs(p.labor_share-.6)<1.e-14,'Original exponents')
        self.path,self.channel,self.share = h,channel,share
        self.norm = anchors(self.m,share)

    def allocation(self,x,v):
        h = self.path
        if h==0.:
            return super().allocation(x,v)
        dtype = np.result_type(x,v,h)
        z = self.core.allocation(x.astype(dtype,copy=False),v.astype(dtype,copy=False))
        f,L,pi,w,q = (z[k] for k in ('ds','picked','flex_price','w','bond_price'))
        require(all(np.isfinite(t).all() and t.real.min()>0. for t in (f,L,pi,w,q)),
                'Positive deliveries and prices')
        b = 0. if self.channel=='units' else h
        c = 0. if self.channel=='substitution' else h
        nd,yb,R,mu = technology(f,L,pi,w,self.norm,b,c,self.share)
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
                    queue_shadow=shadow,pool_use=f+L,pool_marginal_f=pi,pool_marginal_l=mu)
