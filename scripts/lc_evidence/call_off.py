"""Flexible call-off dates on still-unprocessed parts of a two-lot commitment.

The buyer may call some of the unmade second lot early, or shift the unmade
part of the first lot forward by one month. No change to prepaid deliveries.
The signed net movement is automatically reversed the next month.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import carry_level as cl, stock_refit as sr
from .record import require

FILES = list(dict.fromkeys([*sr.FILES,*cl.FILES,Path(__file__).resolve()]))
FLEX = (0.,.1,1.,10.,100.)
KEEP = np.r_[0:11,13:27]


class CallOff:
    """Negotiated scheduling right. Only the buyer pays the real rescheduling cost."""
    def __init__(self,s,k):
        require(s in sr.FACTORS and k in FLEX,'Only registered settings')
        with sr.design(s) as key:
            self.old = sr.fj.model(sr.fj.CASES[key])
        self.ns,self.npositive,self.nu,self.nbasis = 28,25,27,29
        self.s,self.kappa = s,k
        self.P,self.C = self.old.c0.spot,self.old.c0.commitment
        self.center = np.r_[self.old.center,0.]
        self.scale = np.r_[self.old.scale,self.C*.01]
        self.positive_anchor = np.r_[self.old.positive_anchor,1.]
        self.c0 = self.old.c0

    def __getattr__(self,k):
        return getattr(self.old,k)

    def recover(self,x,y,h):
        n,p = len(x),self.p
        require(x.shape==(n,28) and y.shape==(n,25),'Call-off dimensions')
        shift = self.C*(y[:,24]-1.)
        change = x[:,27]-shift
        promised = x[:,19]
        actual = promised+change
        # Recover the manufacturing batch with unchanged, prepaid E_t.
        # The downstream technology must then use the actual pickup.
        state = x[:,:27].astype(np.result_type(x,y,h,float),copy=True)
        state[:,19] = promised+change/(1-self.e)
        z = self.old.recover(state,y[:,:24],h)
        ratio = (actual/state[:,19])**p.alpha_c
        z['yb'] *= ratio
        z['pb'] /= ratio
        ces = ratio**(1-p.epsilon)
        add = (ces-1)*z['n0']
        z['nw'] += add
        for name in ('output','n0','y0'):
            z[name] *= ces
        expense = .5*self.P/self.C*shift**2/self.kappa if self.kappa else 0.*shift
        wage = add*z['w']
        z['next_bonds'][:,0] += wage/z['bond_price']
        z['next_bonds'][:,2] -= expense/z['bond_price']
        z['next_bonds'][:,3] += (expense-wage)/z['bond_price']
        z['raw_bond_sum'] += (wage-expense)/z['bond_price']
        z.update(due=actual,promised=promised,reschedule=shift,fee_move=expense,
                 physical_delivery=z['ds']+actual,unmade=actual-self.e*promised,
                 surplus=p.alpha_c*z['pb']*z['yb']/actual-z['point_price'],
                 first_left=(1-self.e)*(1-self.late)*x[:,5]-shift,
                 last_left=(1-self.e)*self.late*x[:,5]+shift,
                 outstanding=z['c']+self.late*x[:,5]+shift)
        return z

    def successors(self,x,z):
        children = self.old.successors(x[:,:27],z)
        more = np.broadcast_to(z['reschedule'][:,None,None],(*children.shape[:2],1))
        return np.concatenate([children,more],axis=2)

    def conditions(self,x,z,f,scaled=True,probabilities=None):
        v = self.old.conditions(x[:,:27],z,f,scaled,probabilities).reshape(len(x),26)
        prob = self.prob if probabilities is None else probabilities
        p = self.p
        u = prob*p.beta*(f['consumption'][:,:,2]/z['consumption'][:,None,2])**(-p.gamma[2])
        net = z['surplus']-(u*f['surplus']).sum(1)
        if self.kappa:
            eq = self.P/self.C*z['reschedule']/self.kappa+net
        else:
            eq = self.P/self.C*z['reschedule']
        return np.column_stack([v,eq/self.P if scaled else eq]).ravel()


def station(m,v):
    p = m.p
    y = m.positive_anchor*np.exp(v)
    x = m.center.astype(y.dtype)
    x[4],x[5] = y[0],y[2]
    mature,build,ramp = cl.stationary_queues(y[1],p)
    x[6:11] = np.r_[mature,build,ramp]
    x[14:16] = 0.
    x[16:23] = np.r_[y[5],y[16],y[17]-m.qref,y[2],y[19:22]]
    x[25:27] = (p.beta-1)*m.kR*np.log(y[22:24])/m.kB
    x[27] = m.C*(y[24]-1.)
    z = m.recover(x[None],y[None],np.zeros((1,3)))
    eq = m.conditions(x[None],z,{k:u[:,None] for k,u in z.items()},False,np.ones(1))[KEEP]
    eq[7:10] = z['next_bonds'][0,:3]-x[11:14]
    return x,y,z,eq


def solve(s,k):
    m = CallOff(s,k)
    ans = least_squares(lambda v:station(m,v)[-1],np.zeros(25),jac='cs',gtol=1.e-13,
                        ftol=1.e-13,xtol=1.e-13)
    x,y,z,eq = station(m,ans.x)
    require(ans.success and abs(eq).max()<1.e-10,'Steady state')
    m.center,m.positive_anchor = x,y
    m.c0 = replace(m.c0,spot=y[4],forward=y[5],next_bonds=np.asarray(m.p.anchor_bonds))
    m.hedge_scale = y[0]
    result = cl.re.select_portfolio(m)
    sol = result['solution']
    m.center[m.hslice] = sol['holdings'][:2]
    z = m.recover(x[None],y[None],sol['holdings'][None])
    check = m.conditions(x[None],z,{k:u[:,None] for k,u in z.items()},False,np.ones(1))
    gap = m.prob@m.successors(x[None],z)[0]-x
    roots = abs(sol['closed_eigenvalues'])
    report = dict(s=s,kappa=k,nfev=int(ans.nfev),anchor=float(abs(check).max()),
                  recursion=float(abs(gap).max()),linear=float(sol['linear_equation_max_residual']),
                  portfolio=float(result['portfolio_scaled_residual']),
                  hedge_ok=bool(result['portfolio_solver_success']),holdings=sol['holdings'].tolist(),
                  margin=float(result['zero_risk_anchor_collateral_slack']),
                  variance=float(result['pricing']['conditional_spot_variance']),
                  neutral=int(sum(abs(sol['closed_eigenvalues']-1)<2.e-7)),
                  radius=float(max(roots)),planned_fraction=float(z['reschedule'][0]/z['c'][0]),
                  outlay=float(z['fee_move'][0]),inventory=float(z['inv'][0]/y[0]))
    require(max(report[k] for k in ('anchor','recursion','linear'))<1.e-9 and report['margin']>0 and
            report['portfolio']<1.e-7 and report['variance']>0 and report['neutral']==3 and
            report['radius']<1.00002, 'Local equilibrium')
    return m,sol,report
