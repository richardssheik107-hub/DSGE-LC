"""Preannounced demand installments in the equilibrium with three activation Euler equations."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import plant_jet as pj, three_month as tm
from .record import close,require

pd = pj.pd
KEYS = [f'{name}_peak_{h}' for h in [4,1] for name in tm.qp.NAMES]
SOLVE = KEYS[:2]
CASES = {k:dict(tm.CASES[k],technology=pd.mr.design(tm.CASES[k]['name']),plants=pd.LABELS) for k in KEYS}
FILES = list(dict.fromkeys([*pj.FILES,*tm.FILES,Path(__file__).resolve()]))


class PlantQueue(pd.Plants):
    def __init__(self,case):
        require(case in CASES.values(),'Plant calendar design')
        super().__init__(case['name'])
        self.factor = float(case['inventory'])
        self.kI = self.factor*self.c0.spot/self.c0.q
        self.primitive = self.p.shock_scales
        self.now,self.later,self.end = (.25,.50,.25)
        self.p = replace(self.p,shock_scales=(self.now*self.primitive[0],*self.primitive[1:]))
        self.ns += 2
        self.nbasis += 2
        self.center = np.r_[self.center,0.,0.]
        self.scale = np.r_[self.scale,self.scale[:1],self.scale[:1]]
        require(self.ns==25 and self.npositive==22 and self.primitive[0]==self.risk_scale==.01,'State')

    def successors(self,x,z):
        v = super().successors(x,z)
        current = (x[:,0]-x[:,23])/self.now
        known = self.p.shock_persistence[0]*x[:,0]+self.later*current+x[:,24]
        v[:,:,23] = known[:,None]
        v[:,:,24] = (self.end*current)[:,None]
        v[:,:,0] = known[:,None]+self.p.shock_scales[0]*self.eps[:,0]
        return v


def configure(obj,e):
    # Same units and settlement projection as plant_jet. The two extra states
    # have exactly the demand scale. Compare the full and compressed dynamics.
    m = obj.policy = PlantQueue(e.CASE)
    v = e.op.b.op.re.select_portfolio(m)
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
    unit = np.array([2.]*6+[4.]+[45.]*4+[10.,8.,8.,2.,2.,1.5]+[2.]*8)
    m.base = m.moving_center(v['coefficients'])
    m.widths = m.scale*unit
    m.k0 = m.base[6]+m.base[9:11]@m.p.ramp_weights
    m.dim = e.js.DIM
    m.hedges,m.prepared = [],None
    pi = np.eye(m.ns)[e.KEEP]
    pi[5,9:11] = m.p.ramp_weights*m.widths[9:11]/m.widths[6]
    pi[11:13,m.findex] = -m.base[m.hslice]*m.widths[m.findex]/m.widths[m.bslice][1:]
    inj = np.eye(m.ns)[:,e.KEEP]
    inj[6,8:10] = -pi[5,9:11]
    close(abs(pi@inj-np.eye(len(e.KEEP))).max(),0.,1.e-12)
    obj.trans = np.eye(m.dim)
    obj.trans[:-1,:-1] = pi@(sol['transition']*unit[None,:]/unit[:,None])@inj
    obj.shock = np.zeros(m.dim)
    obj.shock[:3] = np.array(m.p.shock_scales[:3])/m.widths[:3]
    close(abs(g*unit-(g*unit)@inj@pi).max(),0.,1.e-10)
    m.real = [np.column_stack(((g*unit)@inj,np.zeros(m.npositive)))]
    close(abs(m.real[0][4,11:13]).max(),0.,1.e-12)
    require(np.all(m.eps[::2,:3]==m.eps[1::2,:3]) and
            len(np.unique(m.eps[::2,:3],axis=0))==8,'Branches')
    u = np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    y = np.eye(m.dim,4)*np.r_[obj.shock[:3],0.]
    for _ in range(69):
        close(abs(g@u-m.real[0]@y).max(),0.,1.e-10)
        u,y = sol['transition']@u,obj.trans@y


def check(e,n):
    # 21 explicit exponents, each at most 7. At fixed degree the last is implicit.
    # 21 octal digits including 0 fit exactly in nonnegative int64.
    require(n<=7 and e.js.DIM==22 and 8**21-1==np.iinfo(np.int64).max,'Basis extent')
    for i in range(n+1):
        d = e.js.digits(i)
        require(len(d)==len(np.unique(d)) and d[-1]==0 and d.min()==0,'Basis collision')
        if i:
            p,k = e.js.rolling(i)
            require(np.array_equal(e.js.digits(i-1)[p]+e.BASE[k],d) and
                    np.array_equal(e.js.addresses(1,i-1)[-1],e.js.locate(d,e.js.digits(i-1))),
                    'Implicit exponent')


def engine(key):
    require(key in SOLVE,'Prespecified nonlinear comparison')
    e = pj.engine(CASES[key]['name'])
    e.KEEP = np.r_[e.KEEP,23,24]
    e.js.DIM = len(e.KEEP)+1
    e.BASE = np.r_[8**np.arange(e.js.DIM-1,dtype=np.int64),0]
    e.CASE,e.FILES = CASES[key],FILES
    e.sr = SimpleNamespace(Starts=PlantQueue)
    e.check_keys = lambda n:check(e,n)
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    old,branch = e.state_terms,e.next_controls

    def terms(m,n,price_only=False):
        ctx = old(m,n,price_only)
        z = e.js.variables(n)
        require(m.widths[0]==m.widths[23]==m.widths[24],'Queue scale')
        raw = (z[0]-z[-3])/m.now
        amount = ctx['nxt'][0]+m.later*raw+z[-2]
        ctx['nxt'][0] = amount
        ctx['nxt'].insert(-1,amount)
        ctx['nxt'].insert(-1,m.end*raw)
        require(len(ctx['nxt'])==m.dim,'Transition')
        return ctx

    def controls(m,n,ctx,eps,portfolio):
        reduced = eps.astype(float,copy=True)
        reduced[0] *= m.now
        return branch(m,n,ctx,reduced,portfolio)
    e.state_terms,e.next_controls = terms,controls
    return e


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--key',choices=SOLVE,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--order',type=int,choices=range(2,7),default=6)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    engine(a.key).solve(a.out,a.order,a.resume)
