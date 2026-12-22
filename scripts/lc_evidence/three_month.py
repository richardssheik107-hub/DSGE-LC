"""Three-stage demand announcement. All arrivals use the very same dated news."""
import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import queued_policy as qp
from .record import close,require

mn,mr = qp.mn,qp.mr
WEIGHTS = dict(peak=[1,2,1],flat=[1,1,1],early=[3,2,1],late=[1,2,3])
CASES = {f'{k}_{w}_{h}':dict(name=k,arrival=w,norm='sum',inventory=h,
                               revision='locked',known=[],ratio=1.)
         for k in qp.NAMES for h in (4,1) for w in WEIGHTS}
FILES = [*qp.FILES,Path(__file__).resolve()]


def independent():
    # Isolate the longer schedule from the two-date module used by archived runs.
    sp = importlib.util.spec_from_file_location(__package__+'._three_news',mn.__file__)
    module = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(module)
    module.ARRIVALS = WEIGHTS
    return module


class Queued(mr.Margins):
    def __init__(self,case):
        require(case in CASES.values(),'Unknown schedule')
        super().__init__(mr.design(case['name']))
        w = np.asarray(WEIGHTS[case['arrival']],float)
        self.now,self.later,self.end = w/w.sum()
        self.factor = float(case['inventory'])
        self.kI = self.factor*self.c0.spot/self.c0.q
        self.primitive = self.p.shock_scales
        self.p = replace(self.p,shock_scales=(self.now*self.primitive[0],*self.primitive[1:]))
        self.ns += 2
        self.nbasis += 2
        self.scale = np.r_[self.scale,self.scale[0],self.scale[0]]
        self.center = np.r_[self.center,0.,0.]
        require(self.ns==23 and self.primitive[0]==self.risk_scale==.01,'State')

    def successors(self,x,z):
        v = super().successors(x,z)
        news = (x[:,0]-x[:,21])/self.now
        v[:,:,21] = (self.p.shock_persistence[0]*x[:,0]+self.later*news+x[:,22])[:,None]
        v[:,:,22] = (self.end*news)[:,None]
        v[:,:,0] = v[:,:,21]+self.p.shock_scales[0]*self.eps[:,0]
        return v


def basis(eng,n):
    j = eng.js
    require(j.DIM==20 and 9**19<np.iinfo(np.int64).max and n<=8,'Radix')
    for i in range(n+1):
        k = j.digits(i)
        require(len(k)==len(np.unique(k)) and k[-1]==0,'Collision')
        if i:
            parent,last = j.rolling(i)
            require(np.array_equal(j.digits(i-1)[parent]+eng.BASE[last],k) and
                    np.array_equal(j.addresses(1,i-1)[-1],j.locate(k,j.digits(i-1))),'Last exponent')


def initialize(obj,eng):
    m = obj.policy = Queued(eng.CASE)
    v = eng.op.b.op.re.select_portfolio(m)
    sol = v['solution']
    obj.check = m.stationary_check(sol)
    require(v['portfolio_scaled_residual']<1.e-7 and sol['linear_equation_max_residual']<1.e-8,
            'First-order equilibrium')
    d,g = sol['derivatives'],sol['policy']
    obj.b = d['fy']+(d['fxp']+d['fyp']@g)@d['ty']
    obj.d = d['fyp']
    s = -np.asarray(m.p.gamma)[:,None]*g[7:11,12:14]/m.scale[12:14]
    var = v['pricing']['conditional_spot_variance']
    obj.portfolio = (s[2:]-s[1])*var/(m.risk_scale**2*m.c0.spot)
    unit = np.r_[2.,2.,2.,2.,2.,2.,4.,45.,45.,45.,45.,10.,8.,8.,2.,2.,1.5,2.,1.,2.,2.,2.,2.]
    m.base = m.moving_center(v['coefficients'])
    m.widths = m.scale*unit
    m.k0 = m.base[6]+m.base[9:11]@m.p.ramp_weights
    m.dim = eng.js.DIM
    m.hedges,m.prepared = [],None
    pi = np.eye(m.ns)[eng.KEEP]
    pi[5,9:11] = m.p.ramp_weights*m.widths[9:11]/m.widths[6]
    pi[11:13,m.findex] = -m.base[m.hslice]*m.widths[m.findex]/m.widths[m.bslice][1:]
    inj = np.eye(m.ns)[:,eng.KEEP]
    inj[6,8:10] = -pi[5,9:11]
    close(abs(pi@inj-np.eye(len(eng.KEEP))).max(),0.,1.e-12)
    obj.trans = np.eye(m.dim)
    obj.trans[:-1,:-1] = pi@(sol['transition']*unit[None,:]/unit[:,None])@inj
    obj.shock = np.zeros(m.dim)
    obj.shock[:3] = np.array(m.p.shock_scales[:3])/m.widths[:3]
    g = g*unit[None,:]
    close(abs(g-g@inj@pi).max(),0.,1.e-10)
    m.real = [np.column_stack((g@inj,np.zeros(m.npositive)))]
    close(abs(m.real[0][4,11:13]).max(),0.,1.e-12)
    require(np.all(m.eps[::2,:3]==m.eps[1::2,:3]) and
            len(np.unique(m.eps[::2,:3],axis=0))==8,'Branches')
    # Independent solution in original delay coordinates, not via this compact transition.
    _,_,other,quality = independent().solve(eng.CASE['name'],eng.CASE)
    close(abs(np.array(quality['positions'][:2])-m.base[m.hslice]).max(),0.,1.e-8)
    close(float(var),quality['variance'],1.e-12)
    b = np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    c = other['B']
    for _ in range(69):
        close(abs(sol['policy']@b-other['H']@c).max(),0.,1.e-10)
        b = sol['transition']@b
        c = other['A']@c


def engine(key):
    spec = CASES[key]
    eng = mr.engine(spec['name'])
    eng.KEEP = np.r_[eng.KEEP,21,22]
    eng.js.DIM = len(eng.KEEP)+1
    eng.BASE = np.r_[9**np.arange(eng.js.DIM-1,dtype=np.int64),0]
    eng.CASE,eng.FILES = spec,FILES
    eng.sr = SimpleNamespace(Starts=Queued)
    eng.check_keys = lambda n:basis(eng,n)
    eng.Coordinates.__init__ = lambda obj:initialize(obj,eng)
    old,branch = eng.state_terms,eng.next_controls

    def terms(m,n,price_only=False):
        ctx = old(m,n,price_only)
        z = eng.js.variables(n)
        require(m.widths[0]==m.widths[21]==m.widths[22] and eng.KEEP[-1]==22,'Scaling')
        signal = (z[0]-z[-3])/m.now
        amount = ctx['nxt'][0]+m.later*signal+z[-2]
        ctx['nxt'][0] = amount
        ctx['nxt'].insert(-1,amount)
        ctx['nxt'].insert(-1,m.end*signal)
        return ctx

    def next_controls(m,n,ctx,eps,portfolio):
        e = eps.astype(float,copy=True)
        e[0] = m.now*eps[0]
        return branch(m,n,ctx,e,portfolio)
    eng.state_terms,eng.next_controls = terms,next_controls
    return eng


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--key',choices=CASES,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,default=6)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine(args.key).solve(args.out,args.order,args.resume)
