"""Two locally solved policies, combined before a common inherited-position settlement."""
from pathlib import Path

import numpy as np

from . import wealth_tail_center as centers, wealth_tail_review as review
from .record import close, require

runs = centers.runs
wt = runs.wt
FILES = list(dict.fromkeys([*centers.FILES,*review.FILES,Path(__file__).resolve()]))
PLAN = dict(fraction=centers.SHIFT,interval=[.5,.75],steps=3,coordinate='inherited I bond',
            note='Cubic smoothstep between 1/2 and 3/4 of the way to the low holding center. '
                 'Weight computed from predetermined bond, never from residuals or future shocks.')


def weight(x,start,other):
    require(start>other,'Centers')
    t = (start-x)/(start-other)
    a,b = PLAN['interval']
    u = (t-a)/(b-a)
    return np.where(u<=0,0.,np.where(u>=1,1.,u*u*(3-2*u)))


def mapping(m,x):
    z = np.ones((len(x),m.dim),dtype=x.dtype)
    z[:,:-1] = ((x-m.base)/m.widths)[:,wt.rat.jets.KEEP]
    k = x[:,6]+x[:,9:11]@m.p.ramp_weights
    z[:,5] = m.k0*(1-m.k0/k)/m.widths[6]
    x0 = z[:,11:13].copy()
    return z,x0


class Dual(wt.rat.Frozen):
    def __init__(self,first,second):
        super().__init__(first.m,False)
        a,b = first.m,second.m
        require(a.p==b.p and a.c0.spot==b.c0.spot and
                np.array_equal(a.widths,b.widths),'Common economic settings')
        gap = a.base[12]-b.base[12]
        close(gap*(1-a.p.beta)/a.c0.consumption[1],centers.SHIFT,1.e-12)
        close(a.base[13]-b.base[13],-gap,1.e-12)
        close(a.base[11],b.base[11],1.e-12)
        self.policies = first,second

    def adjusted(self,x):
        a,b = self.policies
        w = weight(x[:,12],a.base[12],b.base[12])
        if np.all(w==0):
            return a.adjusted(x)
        if np.all(w==1):
            return b.adjusted(x)
        specs = []
        for policy,prop in zip(self.policies,(1-w,w)):
            idx = np.flatnonzero(prop>0)
            u = x[idx]
            z,x0 = mapping(policy.m,u)
            specs.append((policy,idx,prop[idx,None],z,x0))
        pr = x[:,self.m.findex].copy()
        # Every trial has the same settlement spot in the two expansions.
        for step in range(PLAN['steps']+1):
            final = step==PLAN['steps']
            next_spot = np.zeros(len(x))
            if final:
                y = np.zeros((len(x),self.npositive))
                h = np.zeros((len(x),3))
            for policy,idx,prop,z,x0 in specs:
                original = policy.base[14:16]
                settled = ((self.m.c0.spot-x[idx,16,None])*original+
                           (pr[idx,None]-x[idx,16,None])*(x[idx,14:16]-original))
                z[:,11:13] = x0+settled/policy.widths[12:14]
                val = policy.evaluate(z,not final)
                if not final:
                    next_spot[idx] += prop[:,0]*self.m.c0.spot*(1+val[:,0])
                else:
                    y[idx] += prop*policy.positive_anchor*(1+val[:,:self.npositive])
                    h[idx,:2] += prop*(original+val[:,self.npositive:])
            if not final:
                pr = next_spot
        h[:,2] = -h[:,:2].sum(1)
        err = np.zeros((len(x),2))
        for policy,idx,_,z,x0 in specs:
            original = policy.base[14:16]
            expected = ((self.m.c0.spot-x[idx,16,None])*original+
                        (y[idx,4,None]-x[idx,16,None])*(x[idx,14:16]-original))
            delta = (z[:,11:13]-x0)*policy.widths[12:14]-expected
            err[idx] = np.maximum(err[idx],abs(delta))
        return y,h,err


def directional(rule,x):
    """Evaluate the scalar rays with a single common settled price at every iteration."""
    a,b = rule.policies
    # The blend is evaluated independently of weight(), via a Hermite basis.
    s = (a.base[12]-x[12])/(a.base[12]-b.base[12])
    u = (s-.5)*4
    share = 0. if u<=0. else 1. if u>=1. else 1-(1-u)**2*(1+2*u)
    prices = [x[a.m.findex]]
    for _ in range(4):
        result = np.zeros(23)
        for policy,prob in zip(rule.policies,(1-share,share)):
            if prob==0:
                continue
            m = policy.m
            z = review.cross.base_coords(m,x)
            z[11:13] += (x[14:16]-m.base[14:16])*(prices[-1]-x[16])/m.widths[12:14]
            v = review.reduce_ray(review.cross.ray(m,z))
            h = m.base[14:16]+v[20:]
            result += prob*np.r_[m.positive_anchor*(1+v[:20]),h,-sum(h)]
        prices.append(result[4])
    return result
