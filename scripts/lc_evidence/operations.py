"""Exploratory LC scheduling and early-delivery technology. Never loaded by the canonical model."""
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from model.dsge import linear_re as re
from model.dsge.local_projection import LocalProjection
from model.dsge.steady_state import stationary_queues, stationary_shadows

from . import finite_kernels as kernels
from .record import HERE, require, read, close

SPEC = HERE/'operations_scope.json'
PLAN = read(SPEC)
FILES = [*kernels.FILES,SPEC,Path(__file__).resolve()]


def designs():
    for n,k,u in product(PLAN['notice'],PLAN['plan'],PLAN['rush']):
        yield dict(notice=n,plan=k,rush=u,share=PLAN['share'])
    for n,d in product(PLAN['notice'],PLAN['extra_shares']):
        yield dict(notice=n,plan=PLAN['extra_plan'],rush=PLAN['extra_rush'],share=d)


class Operations(LocalProjection):
    """Reuse production queues/FOCs, replacing only the candidate-specific primitives.

    The first four state entries are the same AR processes. If notice=1, entry
    zero is now tomorrow's demand shifter; an appended lag enters today's utility
    aggregator. Schedule and inherited goods are states. No constraint forces
    any minimum holding. The active set is selected from stationary inequalities.
    """
    def __init__(self,notice,plan,rush,share,parameters=None):
        super().__init__(parameters)
        require(notice in [0,1] and plan>=0 and rush>=0 and 0<share<1,'Technology domain')
        self.notice,self.share = notice,share
        self.qref,self.pref = self.c0.q,self.c0.spot
        self.k = self.pref*plan/self.qref
        self.u = self.pref*rush/(self.qref*share)
        self.origin = self.ns
        self.anchor_check = self.stationary()
        self.ns += 2+notice
        self.npositive += 1+int(self.carry)
        self.nu = self.npositive+2
        self.nbasis = self.ns+1
        self.center = np.r_[self.center,self.c0.q,self.c0.inventory,np.zeros(notice)]
        self.scale = np.r_[self.scale,self.risk_scale*self.qref,self.risk_scale*self.qref,
                           np.full(notice,self.risk_scale)]
        self.positive_anchor = np.r_[self.positive_anchor,self.c0.q]
        if self.carry:
            self.positive_anchor = np.r_[self.positive_anchor,self.c0.inventory]
        self.hedge_scale = self.c0.q

    def stationary(self):
        p = self.p
        a = p.inventory_survival
        def trial(v):
            w,spot,q,j = np.exp(v[:4])
            i = v[4]*self.qref if len(v)>4 else 0.
            k,b,z = stationary_queues(j,p)
            effective = k+z@np.array(p.ramp_weights)
            total = q-(1-a)*i
            y = spot*total/(p.alpha_c+p.alpha_s)
            ds,c = p.alpha_s*y/spot,p.alpha_c*y/spot
            nd = p.labor_share*y/w
            yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*ds**p.alpha_s*c**p.alpha_c
            pb,p0 = y/yb,w/p.a0
            out = yb/(p.omega_bar*pb**-p.epsilon)
            y0 = (1-p.omega_bar)*p0**-p.epsilon*out
            nw = nd+y0/p.a0+q/p.al
            early = max(0.,self.share*total-a*i)
            marginal = self.u*early
            net = spot-self.share*marginal
            cq = p.m_bar*q+p.alpha_q*q*(q/effective)**p.nu_q/(1+p.nu_q)
            cj = j*(p.pj_bar+p.chi_j*j/2+p.congestion*b.sum())
            expenses = cq+cj+p.storage_linear*i+p.storage_quadratic*i*i/2+self.u*early**2/2
            cons = np.array([w*nw,spot*total-w*q/p.al-expenses,p.phi*y,0.])+(1-p.beta)*np.array(p.anchor_bonds)
            rent = p.alpha_q*p.nu_q/(p.nu_q+1)*(q/effective)**(p.nu_q+1)
            wm,wb,wz,vi = stationary_shadows(rent,j,p)
            gap = net+p.storage_linear+p.storage_quadratic*i-a*p.beta*(net+marginal)
            eq = [net-w/p.al-p.m_bar-p.alpha_q*(q/effective)**p.nu_q,
                  (1-p.omega_bar)*p0**(1-p.epsilon)+p.omega_bar*pb**(1-p.epsilon)-1,
                  p.pj_bar+p.chi_j*j+p.congestion*b.sum()-vi,
                  w-p.labor_weight*nw**p.labor_elasticity_power*cons[0]**p.gamma[0]]
            if len(v)>4:
                eq.append(gap)
            state = replace(self.s0,q_prev=q,inventory_prev=i,commitment_prev=c,mature=k,
                            construction=b,ramp=z,old_forward=spot)
            choice = replace(self.c0,q=q,investment=j,flexible=ds,commitment=c,inventory=i,
                consumption=cons,labor_w=nw,labor_d=nd,labor_0=y0/p.a0,wage=w,spot=spot,
                forward=spot,price_0=p0,price_b=pb,output_0=y0,output_b=yb,output=out,wm=wm,wb=wb,wz=wz)
            return np.array(eq),gap,out-cons.sum()-expenses,state,choice,early
        def solve(init):
            v = least_squares(lambda x:trial(x)[0],init,xtol=1e-13,ftol=1e-13,gtol=1e-13)
            require(v.success and np.max(abs(v.fun))<1e-10,'Stationary equalities')
            return v.x
        x0 = solve(np.log([self.c0.wage,self.pref,self.qref,self.c0.investment]))
        first = trial(x0)[1]
        self.carry = bool(first<-1e-10)
        result = solve(np.r_[x0,self.share/3]) if self.carry else x0
        eq,gap,res,self.s0,self.c0,early = trial(result)
        c,s = self.c0,self.s0
        require(gap>=-1e-10 and c.inventory>=0 and c.consumption.min()>0 and abs(res)<1e-10
                and s.mature+np.dot(s.ramp,p.ramp_weights)>c.q and early>0 and
                (c.inventory if self.carry else gap)>1e-10,'Stationary regime')
        self.center = np.r_[s.z,s.q_prev,s.commitment_prev,s.mature,s.construction,s.ramp,
                            s.bonds[:3],s.old_positions[:2],s.old_forward]
        self.positive_anchor = np.r_[c.q,c.investment,c.commitment,c.wage,c.spot,c.forward,
                                    1/c.gross_rate,c.consumption,c.wm,c.wb,c.wz]
        self.anchor = dict(state=s,choice=c,parameters=replace(p,shock_scales=(0.,)*4))
        return dict(start_gap=float(first),gap=float(gap),peak=float(abs(eq).max()),resource=float(res),
                    inventory=float(c.inventory),ratio=float(c.inventory/c.q),consumption=float(c.consumption[1]),
                    output=float(c.q),spot=float(c.spot))

    def recover(self,x,y,h):
        p = self.p
        q = y[:,0]
        inv = y[:,-1] if self.carry else 0*q
        schedule = y[:,11+self.nsh]
        prior = p.inventory_survival*x[:,self.origin+1]
        delivered = q+prior-inv
        # Original recovery takes output as its sales argument. Recompute labor,
        # production spending and all affected budgets with physical production.
        aux = y[:,:11+self.nsh].copy()
        aux[:,0] = delivered
        state = x.copy()
        if self.notice:
            state[:,0] = x[:,-1]
        z = super().recover(state,aux,h)
        urgency = self.share*delivered-prior
        hurry = np.where(urgency.real>0,urgency,0.)
        diff = q-x[:,self.origin]
        storage = p.storage_linear*inv+p.storage_quadratic*.5*inv**2
        extra = (self.k*diff**2+self.u*hurry**2)/2
        cq = z['m']*q+p.alpha_q*q*(q/z['capacity'])**p.nu_q/(1+p.nu_q)+p.adjustment_q*.5*(q-x[:,4])**2
        wage = z['w']*(q-delivered)/p.al
        dcost = cq-z['cq']+extra+storage
        z['next_bonds'][:,0] += wage/z['bond_price']
        z['next_bonds'][:,1] -= (wage+dcost)/z['bond_price']
        z['next_bonds'][:,3] = -z['next_bonds'][:,:3].sum(axis=1)
        z['raw_bond_sum'] -= dcost/z['bond_price']
        z['nw'] += (q-delivered)/p.al
        z.update(q=q,cq=cq,delivered=delivered,inv=inv,planned=schedule,hurry=hurry,
                 storage=storage,extra=extra,U=self.u*hurry,deviation=diff)
        return z

    def successors(self,x,z):
        out = super().successors(x,z)
        out[:,:,self.origin] = z['planned'][:,None]
        out[:,:,self.origin+1] = z['inv'][:,None]
        if self.notice:
            out[:,:,-1] = x[:,0,None]
        return out

    def extras(self,z,f,prob):
        p = self.p
        w = prob*p.beta*(f['consumption'][:,:,1]/z['consumption'][:,None,1])**-p.gamma[1]
        service = f['spot']+(1-self.share)*f['U']
        gap = z['spot']-self.share*z['U']+p.storage_linear+p.storage_quadratic*z['inv']
        gap -= p.inventory_survival*np.sum(w*service,axis=1)
        signal = np.sum(w*(z['planned'][:,None]-f['q']),axis=1)
        return signal,gap

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        base = super().conditions(x,a,f,False,probabilities).reshape(len(x),13+self.nsh)
        base[:,3] -= self.k*a['deviation']+self.share*a['U']
        signal,gap = self.extras(a,f,self.prob if probabilities is None else probabilities)
        cols = [base,signal]
        if self.carry:
            cols.append(gap)
        v = np.column_stack(cols)
        if scaled:
            p = self.p
            scale = np.r_[1,self.c0.wage,self.c0.output,self.c0.spot,p.pj_bar,self.c0.spot,
                          np.full(4,p.beta),self.c0.spot,np.full(2,self.risk_scale**2*self.c0.spot),
                          self.positive_anchor[11:11+self.nsh],self.qref]
            if self.carry:
                scale = np.r_[scale,self.pref]
            v = v/scale
        return v.ravel()

    def stationary_check(self,solution):
        center = self.center.copy()
        center[self.hslice] = solution['holdings'][:2]
        a = self.recover(center[None],self.positive_anchor[None],solution['holdings'][None])
        f = {k:v[:,None,...] for k,v in a.items()}
        e = self.conditions(center[None],a,f,False,np.ones(1))
        expected = self.prob@self.successors(center[None],a)[0]
        peak = max(abs(e).max(),abs(expected-center).max())
        require(peak<1e-10,'Anchor recursion')
        return float(peak)


def solve(z):
    m = Operations(**z)
    h = re.select_portfolio(m)
    s = h['solution']
    eig = s['closed_eigenvalues']
    test = dict(anchor=m.stationary_check(s),linear=float(s['linear_equation_max_residual']),
            hedge=float(h['portfolio_scaled_residual']),neutral=int(np.sum(abs(eig-1)<2e-7)),
            radius=float(np.max(abs(eig))),margin=float(h['zero_risk_anchor_collateral_slack']),
            status=bool(h['portfolio_solver_success']),condition=float(s['graph_condition_number']))
    require(test['linear']<PLAN['linear_limit'] and test['hedge']<PLAN['portfolio_limit'] and
            test['margin']>0 and test['neutral']==3 and test['radius']<1.00002,'Local gate')
    return m,h,test
