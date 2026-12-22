"""Matched stationary comparison of committed and freely chosen toll production.

Net of the material the customer supplies, the relative processing charge is
the derivative of total variable cost with respect to T at fixed Q. At a free
interior allocation, procured and toll output have identical all-in prices.
Quantities of aggregate contractual and flexible sales retain their timing.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import three_month as tm
from .record import close,require

mr = tm.mr
CASES = {name+'_'+label:dict(source=name+'_peak_4',flexible=(label=='free'))
         for name in tm.qp.NAMES for label in ['free','fixed']}
FILES = [*tm.FILES,Path(__file__).resolve()]


def optimum(m,Q,A,dm):
    # g(T)=0. The Hessian of the allocation cost is positive.
    inv = A**(-1)
    slope = m.xi+inv*(m.curve/m.ded+1/m.H)
    incentive = m.xi*m.theta*Q+(Q*inv-(1-m.ded)*m.r0)/m.H+m.curve*m.r0+(m.load-1)*dm
    return incentive*slope**(-1)


class Choice(tm.Queued):
    def __init__(self,spec):
        require(spec in CASES.values(),'Choice design')
        self.flexible = spec['flexible']
        super().__init__(tm.CASES[spec['source']])
        close(self.ded,self.theta,1.e-11)
        require(0.<self.tau<1. and self.xi>0. and self.kI>0.,'Interior steady allocation')

    def recenter(self):
        # Determine the stationary allocation using zero mix gap, then solve
        # again with the true penalty and the resulting stationary T/X.
        original = self.xi
        try:
            self.xi = 0.
            super().recenter()
        finally:
            self.xi = original
        self.tau = self.theta*self.c0.q/(self.c0.commitment*(1-self.e+self.e/self.loss))
        return super().recenter()

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        Q,A,X,t0 = z['q'],z['active'],z['batch_new'],z['toll']
        if not self.flexible:
            return dict(z,fraction=t0/X)
        dm = z['m']-self.p.m_bar
        t = optimum(self,Q,A,dm)
        cost,mc,fee,entry,unit = mr.increments(self,Q,A,t,dm)
        h1,h0 = t-self.theta*Q,t0-self.theta*Q
        charge = self.xi*h1+fee
        delta = cost-z['dispatch_cost']
        penalty = .5*self.xi*(h1*h1-h0*h0)
        payment = t*charge-t0*z['charge']
        inv = 1/z['bond_price']
        z['next_bonds'][:,1] += (payment-delta-penalty)*inv
        z['next_bonds'][:,2] -= payment*inv
        z['next_bonds'][:,3] += (delta+penalty)*inv
        z['raw_bond_sum'] -= (delta+penalty)*inv
        z['cq'] += delta
        z['line_expense'] += delta
        z['extra'] += penalty
        z['delta_MC'] += mc-z['dispatch_mc']
        z['activation'] += entry-mr.increments(self,Q,A,t0,dm)[3]
        share = t/X
        E = self.e*z['due_next']/self.loss
        # Pro rata between the two tranches, not a claim to identify who
        # controls a particular shipment. No change to physical stock.
        z.update(toll=t,own=Q-t,fraction=share,committed_own=X-t,
                 client=share*E,earmarked=(1-share)*E,
                 charge=charge,fee=z['spot']-.5*z['m']+charge,seg_fee=fee,
                 dispatch_cost=cost,dispatch_mc=mc,
                 point_price=z['spot']+share*charge,
                 advance_price=z['spot']+share*charge-self.share*z['U']+self.charge_store)
        for i,name in enumerate(mr.rd.ROUTES):
            r = self.r0+(unit-self.expo[i]*dm)/self.slopes[i]
            z['toll_'+name] = self.mix[i]*t
            z['q_'+name] = self.other[i]*A*r+self.mix[i]*t
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        # Preserve the exact envelope price even in residual checks away from
        # g=0. The base production FOC already subtracts theta*seg_fee.
        raw = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        if self.flexible:
            prob = self.prob if probabilities is None else probabilities
            w = prob*self.p.beta*(f['consumption'][:,:,2]/a['consumption'][:,None,2])**-self.p.gamma[2]
            diff = (a['fraction']-self.tau)*a['charge']*self.e/self.loss
            diff += (1-self.e)*np.sum(w*((f['fraction']-self.tau)*f['charge']),axis=1)
            raw[:,20] += diff/(self.pref if scaled else 1.)
        return raw.ravel()


def configure(obj,e):
    # Same units and settlement projection as three_month. The two extra states
    # have exactly the demand scale. Compare the full and compressed dynamics.
    m = obj.policy = Choice(e.CASE)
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
    unit = np.array([2.]*6+[4.]+[45.]*4+[10.,8.,8.,2.,2.,1.5]+[2.]*6)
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


def engine(key):
    case = CASES[key]
    e = tm.engine(case['source'])
    e.FILES,e.CASE = FILES,case
    e.sr = SimpleNamespace(Starts=Choice)
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    if not case['flexible']:
        return e
    fixed,branch = e.state_terms,e.next_controls

    def terms(m,n,price_only=False):
        ctx = fixed(m,n,price_only)
        q,a = ctx['q'],ctx['active']
        args = e.js.variables(n)
        dm = m.p.m_bar*((args[1]*m.widths[1]).exp()-1.)
        t = optimum(m,q,a,dm)
        due = m.base[19]+m.widths[19]*args[15]
        t0 = m.tau*((1.-m.e)*due+m.e/m.loss*ctx['next_due'])
        cost,mc,fee,entry,_ = mr.increments(m,q,a,t,dm)
        c0,v0,f0,r0,_ = mr.increments(m,q,a,t0,dm)
        h,h0 = t-m.theta*q,t0-m.theta*q
        total = cost-c0+.5*m.xi*(h**2-h0**2)
        g0 = f0+m.xi*h0
        # At the flexible interior solution g is identically zero.
        cash = -t0*g0
        inv = (m.positive_anchor[6]*(1+e.coefs(m.real,n)[6]))**(-1)
        ctx['nxt'][11] += (cash-total)*inv/m.widths[12]
        ctx['nxt'][12] -= cash*inv/m.widths[13]
        for i in (11,12):
            require(abs(ctx['nxt'][i].v[0])<1.e-10,'Steady bond')
            ctx['nxt'][i].v[0] = 0.
        out = ctx['static']
        out[2] -= total*inv
        out[3] += m.theta*m.xi*(t-t0)-(mc-v0)
        out[18] -= m.e/m.loss*m.tau*g0
        out[19] += entry-r0
        return ctx

    def controls(m,n,ctx,eps,portfolio):
        z = branch(m,n,ctx,eps,portfolio)
        if not portfolio:
            def at(j):
                return m.positive_anchor[j]*(1+z[j])
            due = (1-m.late)*at(2)+m.late*ctx['c']
            t0 = m.tau*((1-m.e)*ctx['next_due']+m.e/m.loss*due)
            ore = m.widths[1]*ctx['nxt'][1]+m.risk_scale*eps[1]*ctx['nxt'][-1]
            fee = mr.margins(m,at(0),at(19),t0,m.p.m_bar*(ore.exp()-1.))[-1]
            gamma = m.p.gamma[2]
            weight = m.p.beta/8*(1+ctx['current_c'][2])**gamma*(1+z[9])**(-gamma)
            ctx['static'][18] -= (1-m.e)*m.tau*weight*(fee+m.xi*(t0-m.theta*at(0)))
        return z
    e.state_terms,e.next_controls = terms,controls
    return e


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--key',choices=CASES,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--order',type=int,choices=range(2,7),default=6)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    engine(a.key).solve(a.out,a.order,a.resume)
