"""Frozen nonlinear equilibrium with one known demand installment.

State 0 is realized log demand; the extra state is its already predictable component.
The four primitive iid signs and primitive standard deviations are unchanged.
"""
import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import marginal_news as mn
from .record import close,require

mr = mn.mr
FILES = [*mn.FILES,Path(__file__).resolve()]
TIMES = ['front','equal','back']
NAMES = ['same_all','214_buffer']
FACTORS = [0,1,4]
NORM = 'sum'
CASES = {f'{name}_{time}_{i}':dict(name=name,arrival=time,norm=NORM,inventory=i,revision='locked',
                                 known=[],ratio=1.) for name in NAMES for time in TIMES for i in FACTORS}


class Queued(mr.Margins):
    def __init__(self,spec):
        require(spec in CASES.values(),'Undeclared timing experiment')
        super().__init__(mr.design(spec['name']))
        weights = np.array(mn.ARRIVALS[spec['arrival']],dtype=float)
        self.now,self.later = weights/weights.sum()
        self.primitive = self.p.shock_scales
        self.factor = float(spec['inventory'])
        self.kI = self.factor*self.c0.spot/self.c0.q
        # Projection/portfolio routines use this field for the direct loading, as does t=0.
        # The balance of the same draw arrives at t+1 through the new predetermined state.
        self.p = replace(self.p,shock_scales=(self.primitive[0]*self.now,*self.primitive[1:]))
        self.center = np.r_[self.center,0.]
        self.scale = np.r_[self.scale,self.scale[0]]
        self.ns += 1
        self.nbasis += 1
        require(self.ns==22 and self.risk_scale==self.primitive[0]==.01,'Dimension')

    def successors(self,x,z):
        v = super().successors(x,z)
        installment = (x[:,0]-x[:,21])*self.later/self.now
        prediction = self.p.shock_persistence[0]*x[:,0]+installment
        v[:,:,21] = prediction[:,None]
        v[:,:,0] = prediction[:,None]+self.eps[:,0]*self.p.shock_scales[0]
        return v


def basis(eng,n):
    j = eng.js
    require(j.DIM==19 and 9**18<np.iinfo(np.int64).max and n<=8,'Radix')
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
    unit = np.r_[2.,2.,2.,2.,2.,2.,4.,45.,45.,45.,45.,10.,8.,8.,2.,2.,1.5,2.,1.,2.,2.,2.]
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
    _,_,other,quality = mn.solve(eng.CASE['name'],eng.CASE)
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
    eng.KEEP = np.r_[eng.KEEP,21]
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
        require(m.widths[0]==m.widths[21] and eng.KEEP[-1]==21,'Scaling')
        amount = ctx['nxt'][0]+m.later/m.now*(z[0]-z[-2])
        ctx['nxt'][0] = amount
        ctx['nxt'].insert(-1,amount)
        return ctx

    def next_controls(m,n,ctx,eps,portfolio):
        e = eps.astype(float,copy=True)
        e[0] = m.now*eps[0]
        return branch(m,n,ctx,e,portfolio)
    eng.state_terms,eng.next_controls = terms,next_controls
    return eng


def frozen_class(eng):
    path = Path(__file__).with_name('operating_ratios.py')
    sp = importlib.util.spec_from_file_location(__package__+'._queued_eval',path)
    rat = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(rat)
    rat.jets,rat.js,rat.INDEX = eng,eng.js,eng.js.DIM-1
    return rat.Frozen


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--key',choices=CASES,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,default=6)
    cli.add_argument('--resume',action='store_true')
    args = cli.parse_args()
    engine(args.key).solve(args.out,args.order,args.resume)
