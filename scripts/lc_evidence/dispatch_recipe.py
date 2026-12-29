"""#918. A normalized material-labor CES inside the original D buyer.

Both sources of lithium keep the original Cobb-Douglas shares within X.
The final-goods price aggregator and the seller are not changed.
"""
from pathlib import Path

import numpy as np

from . import dispatch_pool_model as pools
from .record import require

FILES = [*pools.FILES,Path(__file__).resolve()]


def anchors(m):
    p = m.p
    f,L,N = m.c0.flexible,m.c0.commitment*(1.-(1.-m.loss)*m.pickup_r),m.c0.labor_d
    y = p.ab*p.fixed_factor**p.phi*N**p.labor_share*f**p.alpha_s*L**p.alpha_c
    require(min(f,L,N,y)>0. and abs(p.labor_share+p.alpha_s+p.alpha_c+p.phi-1.)<1.e-13,
            'Common positive tangent point including delayed pickup loss')
    return f,L,N,y


def ratios(g,r,a,n):
    """Log changes of labor, revenue and output at given f, L, wage and price.

    Pure imaginary infinitesimals only request the analytic r=0 derivative.
    Positive r is reserved for symmetric finite differences about zero.
    """
    b = a+n
    if r==0.:
        zero = np.zeros_like(g)
        return zero,zero,zero
    if np.iscomplexobj(r):
        require(r.real==0. and abs(r.imag)<1.e-12,'Derivative at the Cobb-Douglas limit')
        return r*g,r*n*g/b,r*(n*g+.5*a*n*g*g/b)
    require(-1.<=r<=.002 and abs(r)>=1.e-6,'One endpoint or prescribed diagnostic')
    d = r*g/(1.-r)
    v = np.log1p((n/b)*np.expm1(d))
    return d,v,b*v/r-n*g


class Recipe(pools.Pool):
    """Reuse D order, cash, terminal and Schur machinery, never pool f and L."""

    def __init__(self,core,r):
        # The base flag merely selects native vs revised rows. The pool's
        # technology constants and allocation are never used for r != 0.
        super().__init__(core,float(r!=0.))
        self.r = r
        self.norm = anchors(self.m)

    def allocation(self,x,v):
        if self.r==0.:
            return super().allocation(x,v)
        dtype = np.result_type(x,v,self.r)
        z = self.core.allocation(x.astype(dtype,copy=False),v.astype(dtype,copy=False))
        p = self.m.p
        f0,L0,N0,_ = self.norm
        f,L,pi,w,q = (z[k] for k in ('ds','picked','flex_price','w','bond_price'))
        require(all(np.isfinite(val).all() and val.real.min()>0. for val in (f,L,pi,w,q,z['nd'])),
                'Real positive interior and finite complex perturbations')
        a,n = p.alpha_s+p.alpha_c,p.labor_share
        logx = (p.alpha_s*np.log(f/f0)+p.alpha_c*np.log(L/L0))/a
        g = np.log(z['nd']/N0)-logx
        dN,dR,dY = ratios(g,self.r,a,n)
        prior = z['yb']*z['pb']
        revenue = prior*np.exp(dR)
        nd = z['nd']*np.exp(dN)
        yb = z['yb']*np.exp(dY)
        pb = revenue/yb
        output = yb*pb**p.epsilon/z['omega']
        y0 = (1.-z['omega'])*z['p0']**(-p.epsilon)*output
        n0 = y0/p.a0
        nw = nd+n0+z['q']/p.al
        worker = w*(nw-z['nw'])/q
        buyer = (revenue-prior-w*(nd-z['nd']))/q
        bonds = z['next_bonds'].copy()
        bonds[:,0] += worker
        bonds[:,2] += buyer
        bonds[:,3] -= worker+buyer
        # With Cobb-Douglas inside X, the marginal ratio cancels the
        # outer elasticity. The original queue_shadow is still valid.
        marginal = (p.alpha_c/p.alpha_s)*pi*f/L
        return dict(z,nd=nd,n0=n0,nw=nw,yb=yb,pb=pb,output=output,y0=y0,
                    next_bonds=bonds,raw_bond_sum=z['raw_bond_sum']+worker+buyer,
                    pool_use=f+L,pool_marginal_f=pi,pool_marginal_l=marginal)
