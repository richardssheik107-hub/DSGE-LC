"""Physical reservations for two-batch orders. Alternative to batch, not an observation rescale."""
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from model.dsge.steady_state import stationary_queues, stationary_shadows

from . import batch as b
from .record import HERE, read, require

SPEC = HERE/'reserved_scope.json'
SCOPE = read(SPEC)
FILES = [*b.FILES,SPEC,Path(__file__).resolve()]


def designs():
    for advance, second, processing, notice in product(*(SCOPE[k] for k in
            ('advance','second','processing','notice'))):
        yield dict(advance=advance,second=second,processing=processing,notice=notice,routing=1.)


class Reserved(b.Batch):
    """An order designates a fraction of each delivery for production a month early.

    Seller earmarks prepaid B, buyer owns toll output H. Storage uses linear resources.
    Only unassigned inventory is freely available to avoid emergency production.
    """
    def __init__(self,advance,**case):
        super().__init__(**case)
        require(0<=advance<=1,'Advance fraction')
        self.e = advance
        self.loss = self.p.inventory_survival
        self.charge_store = self.p.storage_linear
        self.anchor_check = self.recenter()

    def recenter(self):
        m,p = self,self.p
        a,e,d = self.loss,self.e,self.share
        def trial(v):
            w,P,Q,J,L = np.exp(v[:5])
            I = self.qref*v[5] if len(v)>5 else 0.
            K,bld,ramp = stationary_queues(J,p)
            cap = K+ramp@np.array(p.ramp_weights)
            V = Q-(1-a)*I
            E = e*L/a
            X = (1-e)*L+E
            T = m.tau*X
            early = d*(V-E)-a*I
            R = m.u*max(0.,early)
            mix = T-m.theta*Q
            delta = m.xi*mix
            flex = V-X
            require(flex>0,'Nonpositive flexible input at trial')
            revenue = P*flex/p.alpha_s
            nd = p.labor_share*revenue/w
            yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*flex**p.alpha_s*L**p.alpha_c
            pb,p0 = revenue/yb,w/p.a0
            y = yb/(p.omega_bar*pb**-p.epsilon)
            y0 = (1-p.omega_bar)*p0**-p.epsilon*y
            nw = nd+y0/p.a0+Q/p.al
            cq = p.m_bar*Q+p.alpha_q*Q*(Q/cap)**p.nu_q/(1+p.nu_q)
            cj = J*(p.pj_bar+p.chi_j*J/2+p.congestion*bld.sum())
            cost = (cq+cj+p.storage_linear*I+p.storage_quadratic*I**2/2+
                    (m.u*early**2+m.xi*mix**2)/2)
            bill = P*V+delta*T-d*R*E
            cons = np.array([w*nw,bill-w*Q/p.al-cost,
                             revenue-w*nd-bill-m.charge_store*E,0.])+(1-p.beta)*np.array(p.anchor_bonds)
            rent = p.alpha_q*p.nu_q/(p.nu_q+1)*(Q/cap)**(p.nu_q+1)
            wm,wb,wz,vi = stationary_shadows(rent,J,p)
            net = P-d*R
            gap = net+p.storage_linear+p.storage_quadratic*I-a*p.beta*(net+R)
            eq = [net+m.theta*delta-w/p.al-p.m_bar-p.alpha_q*(Q/cap)**p.nu_q,
                  (1-p.omega_bar)*p0**(1-p.epsilon)+p.omega_bar*pb**(1-p.epsilon)-1,
                  p.pj_bar+p.chi_j*J+p.congestion*bld.sum()-vi,
                  w-p.labor_weight*nw**p.labor_elasticity_power*cons[0]**p.gamma[0],
                  p.beta*(p.alpha_c*revenue/L-(1-e)*(P+m.tau*delta))-
                  e/a*(net+m.tau*delta+m.charge_store)]
            if len(v)>5:
                eq.append(gap)
            s = replace(self.s0,q_prev=Q,inventory_prev=I,commitment_prev=L,mature=K,
                        construction=bld,ramp=ramp,old_forward=P)
            c = replace(self.c0,q=Q,investment=J,flexible=flex,commitment=L,inventory=I,
                    consumption=cons,labor_w=nw,labor_d=nd,labor_0=y0/p.a0,wage=w,spot=P,forward=P,
                    price_0=p0,price_b=pb,output_0=y0,output_b=yb,output=y,wm=wm,wb=wb,wz=wz)
            return np.array(eq),gap,y-cons.sum()-cost-m.charge_store*E,s,c,early,E
        def root(start):
            ans = least_squares(lambda x:trial(x)[0],start,xtol=1e-13,ftol=1e-13,gtol=1e-13)
            require(ans.success and np.max(abs(ans.fun))<1e-10,'Reservation stationarity')
            return ans.x
        ref = self.c0
        start = root(np.log([ref.wage,ref.spot,ref.q,ref.investment,ref.commitment]))
        gap0 = trial(start)[1]
        self.interior = bool(gap0 < -1e-10)
        if self.interior:
            start = root(np.r_[start,.04])
        eq,gap,res,s,c,early,E = trial(start)
        require(early>0 and min(c.consumption)>0 and abs(res)<1e-10 and gap>=-1e-10 and
                (c.inventory if self.interior else gap)>1e-10,'Reservation regime')
        self.s0,self.c0 = s,c
        self.center = np.r_[s.z,s.q_prev,s.commitment_prev,s.mature,s.construction,s.ramp,
                            s.bonds[:3],s.old_positions[:2],s.old_forward,c.q,c.inventory,
                            c.commitment,np.zeros(self.notice)]
        # The positive control is Q_ref+I. A zero-stock branch uses an equality I=0.
        self.positive_anchor = np.r_[c.q,c.investment,c.commitment,c.wage,c.spot,c.forward,
                                    1/c.gross_rate,c.consumption,c.wm,c.wb,c.wz,c.q,
                                    self.qref+c.inventory,self.pref]
        self.hedge_scale = c.q
        self.anchor = dict(state=s,choice=c,parameters=replace(p,shock_scales=(0.,)*4))
        return dict(initial_gap=float(gap0),gap=float(gap),peak=float(abs(eq).max()),resource=float(res),
                    free=float(c.inventory/c.q),reserved=float((1-m.tau)*E/c.q),
                    customer=float(m.tau*E/c.q),total=float((c.inventory+E)/c.q),
                    q=float(c.q),spot=float(c.spot),order=float(c.commitment))

    def recover(self,x,y,h):
        p,a,e,d = self.p,self.loss,self.e,self.share
        L,Cprev = x[:,19],x[:,5]
        due = (1-self.late)*y[:,2]+self.late*Cprev
        E = e*due/a
        X = (1-e)*L+E
        state = x.copy()
        state[:,5] = X
        controls = y[:,:18].copy()
        controls[:,17] -= self.qref
        z = b.op.Operations.recover(self,state,controls,h)
        # Base recovery uses X for technology and order adjustment. Restore L for
        # production and Cprev for order frictions. Flexible volume is V-X throughout.
        ratio = (L/X)**p.alpha_c
        z['yb'] *= ratio
        z['pb'] /= ratio
        change = ratio**(1-p.epsilon)
        wage = (change-1)*z['n0']*z['w']
        z['nw'] += (change-1)*z['n0']
        for k in ('output','n0','y0'):
            z[k] *= change
        T = self.tau*X
        mix = T-self.theta*z['q']
        delta = self.xi*mix
        urgency = d*(z['delivered']-E)-a*x[:,18]
        hurry = np.where(urgency.real>0,urgency,0.)
        R = self.u*hurry
        extra = .5*(self.k*z['deviation']**2+self.u*hurry**2+self.xi*mix**2)
        real = extra-z['extra']
        adjustment = .5*p.adjustment_c*(z['c']-Cprev)**2
        corr = adjustment-z['ac']+self.charge_store*E
        addition = delta*T-d*R*E
        bond = z['bond_price']
        z['next_bonds'][:,0] += wage/bond
        z['next_bonds'][:,1] += (addition-real)/bond
        z['next_bonds'][:,2] -= (addition+corr)/bond
        z['next_bonds'][:,3] = -z['next_bonds'][:,:3].sum(axis=1)
        z['raw_bond_sum'] += (wage-real-corr)/bond
        z.update(ac=adjustment,extra=extra,U=R,hurry=hurry,due=L,due_next=due,own=z['q']-T,
                 earmarked=(1-self.tau)*E,client=self.tau*E,physical=z['inv']+E,toll=T,
                 fee=z['spot']-.5*z['m']+delta,charge=delta,shadow_due=y[:,18]-self.pref)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        raw = b.op.Operations.conditions(self,x,a,f,scaled,probabilities).reshape(len(x),20)
        p,e = self.p,self.e
        prob = self.prob if probabilities is None else probabilities
        w = prob*p.beta*(f['consumption'][:,:,2]/a['consumption'][:,None,2])**-p.gamma[2]
        gain = p.alpha_c*f['pb']*f['yb']/f['due']-(1-e)*(f['spot']+self.tau*f['charge'])
        pre = a['spot']-self.share*a['U']+self.tau*a['charge']+self.charge_store
        gap = a['shadow_due']-np.sum(w*gain,axis=1)+e/self.loss*pre
        order = p.adjustment_c*(a['c']-x[:,5])-(1-self.late)*a['shadow_due']
        order -= np.sum(w*(self.late*f['shadow_due']+p.adjustment_c*(f['c']-a['c'][:,None])),axis=1)
        unit = self.c0.spot if scaled else 1.
        raw[:,3] += self.theta*a['charge']/unit
        raw[:,5] = order/unit
        if not self.interior:
            raw[:,19] = a['inv']/(self.qref if scaled else 1.)
        return np.column_stack([raw,gap/(self.pref if scaled else 1.)]).ravel()
