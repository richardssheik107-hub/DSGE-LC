"""#793. Optimistic lower bounds on the amount the downstream sector must receive."""
from pathlib import Path
import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
STAGES = ('labor','linked','anchored')
T = 1.e-8


def unit_floor(mu,b,r,slopes):
    """Lower support through the origin for every admissible cell perspective."""
    k = np.r_[slopes,mu*b/r]
    require(min(mu,b,r,k.min())>0. and (2.*r*k>=(1.+b)*mu).all(),'Nonnegative cell bills')
    constant = .5*k*r*r-mu*r*b/(1.+b)
    require(np.min(constant)>=0.,'Nonnegative constant')
    return float(max(0.,np.min(mu-k*r+np.sqrt(2.*k*constant))-1.e-12))


def pressure(z):
    """Consumption floors, ordered as 8 children then 64 grandchildren."""
    beta,gamma = z['beta'],z['gamma'][3]
    c0 = z['parent_cons'][1:]
    require(min(beta,gamma,c0.min())>0.,'Positive elasticities and consumption')
    # Keep the native sixteen-way law even where physical twins are stored once.
    u = (beta*z['native_prob1'].min(axis=-1)/(z['parent_bond']+T))**(1./gamma)
    v = (beta*z['native_prob2'].min(axis=-1)/(z['bond1'][:,None]+T))**(1./gamma)
    F = np.r_[u,(v*u[:,None]).ravel()]
    c = np.vstack([z['cons1'][:,1:],z['cons2'][...,1:].reshape(-1,3)])
    rho = c/c0
    require(np.all(rho[:,2]>=F-1.e-12),'Original F branch transfer')
    rho[:,2] = F
    linked = np.min(rho,axis=1)*max(0.,c0.sum()-2.*T)
    anchored = rho@c0
    require((rho>0.).all() and (linked<=anchored).all(),'Nested costs')
    return np.stack([np.zeros(72),linked,anchored])


def parameters(z,first,second):
    def both(key):
        return np.r_[z[key+'1'],z[key+'2'].ravel()]
    n,h,s = z['alpha_n'],z['epsilon']-1.,z['alpha_s']
    require(n>0. and h>0. and s>0. and n+s<1. and z['alpha_c']>0. and
            z['chi']==z['eta']==z['gamma'][0]==z['costs_proved']==1.
            and min(z['a0'],z['al'],z['A'],z['parent_Q'])>0. and z['flex_k']>=0.,
            'Monthly CES and labor conditions')
    add = unit_floor(z['mu'],z['cell_b'],z['r0'],z['cell_slopes'])
    per = both('material')+add
    fixed = sum(both(k) for k in ('cj','ac','advance_custody','held_bill'))
    omega = both('omega')
    P = both('P')
    require(min(omega.min(),1.-omega.max(),P.min(),both('picked').min(),per.min())>0.
            and fixed.min()>=0. and np.max(per*both('Q')-both('cq'))<=T,
            'Material and contracted costs')
    # Physical shelves in #758 are in units of opening production, unlike #789.
    cap = z['parent_Q']*np.r_[first['toll']+first['installed'].sum(-1),
            (second['toll']+second['installed'].sum(-1)).ravel()]
    lower = np.maximum(both('batch'),both('toll'))
    require(np.min(cap-both('Q'))>=-T and np.min(both('Q')-lower)>=-T,'Bracketing D')
    return dict(n=n,h=h,s=s,t0=np.log(z['a0'])+np.log1p(-omega)/h,
                resource=np.log(omega)/h+np.log(z['A'])+n*np.log(n)
                         +z['alpha_c']*np.log(both('picked')),
                P=P,al=z['al'],k=z['flex_k'],star=z['flex_star'],per=per,base=fixed,
                Q=both('Q'),flex=both('flex'),lo=lower,hi=np.maximum(cap,both('Q')),
                pressure=pressure(z),gamma=add)


def totals(p,f):
    """Upper output and lower wage, using the bracketing side of a monotone index."""
    n,h,s = p['n'],p['h'],p['s']
    require(np.min(f)>0.,'Positive CES argument')
    R = (p['P']+p['k']*np.maximum(f-p['star'],0.))*f/s
    t0 = p['t0']
    tb = (p['resource']-(1.-n)*np.log(R)+s*np.log(f))/n
    low = np.maximum(t0,tb)
    high = low+np.log(2.)/(n*h)
    for _ in range(48):
        m = .5*(low+high)
        more = np.exp(h*(t0-m))+np.exp(n*h*(tb-m))>1.
        low = np.where(more,m,low)
        high = np.where(more,high,m)
    yield_max = R*np.exp(n*h*(high-tb))
    wage_min = np.exp(low)
    labor_max = (yield_max-(1.-n)*R)/wage_min
    return yield_max,wage_min,labor_max


def net(p,f,lo,hi):
    """Max over output at given receipts; clamp the unconstrained stationary point."""
    Y,w,N = totals(p,f)
    a,m = p['al'],p['per']
    q = np.clip(a*(np.sqrt(w/(a*m))-N),lo,hi)
    bill = .5*p['k']*np.maximum(f-p['star'],0.)**2
    return Y-w/(N+q/a)-q*m-p['base']-bill


def intervals(p):
    # Only the 56 nonselected grandchildren keep Q at D. Both Q cases
    # can be inverted once per parent and reused for every comparison.
    lo,hi = np.stack([p['lo'],p['Q']])[:,None,:],np.stack([p['hi'],p['Q']])[:,None,:]
    rhs = p['pressure'][None,:,:]-T
    right = np.broadcast_to(p['flex'],(2,len(STAGES),72)).copy()
    left = np.zeros_like(right)
    require(np.min(net(p,right,lo,hi)-rhs)>=0.,'All original real-resource rows pass')
    for _ in range(40):
        f = .5*(left+right)
        excluded = net(p,f,lo,hi)<rhs
        left = np.where(excluded,f,left)
        right = np.where(excluded,right,f)
    require(left.min()>0. and np.max(net(p,left,lo,hi)-rhs)<0. and
            np.min(net(p,right,lo,hi)-rhs)>=0. and (np.diff(left,axis=1)>=-1.e-12).all()
            and np.min(left[1]-left[0])>=-1.e-12,'Conservative inverse at each level')
    return left,right


def select(floors,s):
    require(floors.shape==(2,3,72) and 0<=s<8,'Two output domains')
    use = floors[1].copy()
    use[:,:8] = floors[0,:,:8]
    cols = slice(8+s*8,16+s*8)
    use[:,cols] = floors[0,:,cols]
    return use
