"""#664. A known one-off schedule option, solved jointly from the original opening."""
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_defer_problem as prior, dispatch_defer_derivative as derivative
from .record import ROOT, require, read

REG=ROOT/'references/lc_evidence_dispatch_advance_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,*derivative.FILES,REG,Path(__file__).resolve()]))
PLAN=read(REG)


def map_choice(m,x,xi):
    """Choose a projection face by real part, retain the complex perturbation."""
    cap=(1.-m.e)*(1.-m.late)*x[:,5]/m.qref
    top=xi-cap
    high=np.where(top.real>0.,top,0.)
    low=np.where(xi.real<0.,-xi,0.)
    return xi+low-high,m.pref*high,m.pref*low


def value(m,z,f,prob):
    p=m.p
    unit=lambda a:p.alpha_c*a['pb']*a['yb']/a['picked']-a['point_price']
    n=len(z['q'])
    d=p.beta*(f['consumption'][:,2].reshape(n,-1)/z['consumption'][:,None,2])**-p.gamma[2]
    return unit(z)-(unit(f).reshape(n,-1)*d)@prob


def envelope(m,z,f,prob):
    n=len(z['q'])
    d=m.p.beta*(f['consumption'][:,2].reshape(n,-1)/z['consumption'][:,None,2])**-m.p.gamma[2]
    return (1.-m.late)*(1.-m.e)*((d*f['mu_upper'].reshape(n,-1))@prob)


class Advance(prior.Forest):
    def __init__(self,t,x,v,j,X,V):
        super().__init__(t,x,v,j)
        require(PLAN['id']==664 and PLAN['depth']==4 and len(V)==len(X)==5-j
                and np.array_equal(X[0],x[j]),'Verified surprise starts at the old target')
        self.j=j
        self.start=x[0].copy()
        self.lower=self.start.copy()
        self.lower[:,3]-=2.*t.m.p.shock_scales[3]
        z,f=(prior.Forest.allocation(self,X[i],V[i]) for i in (0,1))
        G,errors=derivative.audit(t,X[0],z,f)
        require(max(errors.values())<=PLAN['tol'],'Original surprise complementarity')
        xi=V[0][:,32]-G/t.m.pref
        u,_,_=map_choice(t.m,X[0],xi)
        np.testing.assert_allclose(u,V[0][:,32],rtol=0.,atol=PLAN['tol'])
        self.seed=[*v[:j],np.column_stack((V[0][:,:32],xi)),*V[1:]]

    def allocation(self,x,v):
        if v.shape[1]!=33:
            return super().allocation(x,v)
        xi=v[:,32]
        u,mu,lo=map_choice(self.m,x,xi)
        z=super().allocation(x,np.column_stack((v[:,:32],u)))
        z.update(xi=xi,mu_upper=mu,mu_lower=lo)
        return z

    def equations(self,x,z,future,scaled,full=False):
        r=super().equations(x,z,future,scaled,full)
        prob=self.m.prob if full else self.inner.prob
        if 'option' in z:
            gap=value(self.m,z,future,prob)+z['mu_upper']-z['mu_lower']
            r[:,32]=gap/(self.m.pref if scaled else 1.)
        if 'option' in future:
            r[:,5]-=envelope(self.m,z,future,prob)/(self.m.c0.spot if scaled else 1.)
        return r

    def init(self,depth,prior):
        require(depth==4 and len(prior)==5,'Recompute the entire tree')
        x=[self.start.copy()]
        for v in prior[:-1]:
            y=self.move(x[-1],self.allocation(x[-1],v))
            x.append(y.reshape(-1,y.shape[-1]))
        return x,list(prior)

    def eliminate(self,x,v):
        from . import dispatch_advance_schur
        return dispatch_advance_schur.eliminate(self,x,v)

    def trial(self,x,v,update,alpha):
        from . import dispatch_advance_schur
        return dispatch_advance_schur.trial(self,x,v,update,alpha)
