"""Allocate two-batch deliveries to current, one-month and two-month production cohorts."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.optimize import least_squares

from model.dsge.steady_state import stationary_queues, stationary_shadows
from . import early_schedule as ed
from .record import (VERIFY,read,require,close,check_hashes,fingerprints,finish,private_directory,write_json)

grid = ed.grid
b = grid.rv.b
FILES = [*ed.FILES,ed.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_batch_custody_20261220.json'
SCOPE = dict(advance=[0,.25,.5],second=[.25,.5,.75],immediate=[0,.25,.5,.75,1.],
             processing=.5,routing=1.,notice=0,seed=202612205101,months=69,
             note='Only the second tranche can be finished two months before delivery. '
                  'Each subsequent month charges storage on surviving goods in custody. '
                  'Advance fraction applies to the balance. No fee on past material twice. '
                  'The 75% second-delivery branch is a duration sensitivity, not an estimate.')


def designs():
    for e,l,f in product(SCOPE['advance'],SCOPE['second'],SCOPE['immediate']):
        yield dict(advance=e,second=l,early_second=f,processing=SCOPE['processing'],
                   routing=SCOPE['routing'],notice=SCOPE['notice'])


class Custody(grid.rv.Reserved):
    def __init__(self,early_second,**design):
        require(0<=early_second<=1 and not design['notice'],'Fraction or timing')
        self.rho = early_second
        self.two = early_second*design['second']
        super().__init__(**design)

    def physical(self,L,Cprev,C):
        l,e,a,r,w = self.late,self.e,self.loss,self.rho,self.two
        # L=(1-l)Cprev+l Cprevprev. No recovery by division when l is near zero.
        due = (1-l)*C+l*Cprev
        now = (1-e)*(L-r*(L-(1-l)*Cprev))
        first = (e/a)*(due-w*Cprev)
        second = w*C/a**2
        kept = w*Cprev/a
        return due,now,first,second,kept

    def recenter(self):
        m,p = self,self.p
        a,e,d = self.loss,self.e,self.share
        def trial(v):
            w,P,Q,J,L = np.exp(v[:5])
            I = self.qref*v[5] if len(v)>5 else 0.
            K,bld,ramp = stationary_queues(J,p)
            cap = K+ramp@np.array(p.ramp_weights)
            V = Q-(1-a)*I
            _,ordinary,one,two,kept = m.physical(L,L,L)
            E = one+two
            held = E+kept
            X = ordinary+E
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
                             revenue-w*nd-bill-m.charge_store*held,0.])+(1-p.beta)*np.array(p.anchor_bonds)
            rent = p.alpha_q*p.nu_q/(p.nu_q+1)*(Q/cap)**(p.nu_q+1)
            wm,wb,wz,vi = stationary_shadows(rent,J,p)
            net = P-d*R
            gap = net+p.storage_linear+p.storage_quadratic*I-a*p.beta*(net+R)
            l,r,rate = m.late,m.two,p.beta
            b0 = 1-l+rate*l
            b1 = 1-l+rate*(l-r)
            normal = P+m.tau*delta
            prepaid = net+m.tau*delta+m.charge_store
            du = rate*(p.alpha_c*revenue/L-(1-e)*(1-m.rho)*normal)-e/a*prepaid
            eq = [net+m.theta*delta-w/p.al-p.m_bar-p.alpha_q*(Q/cap)**p.nu_q,
                  (1-p.omega_bar)*p0**(1-p.epsilon)+p.omega_bar*pb**(1-p.epsilon)-1,
                  p.pj_bar+p.chi_j*J+p.congestion*bld.sum()-vi,
                  w-p.labor_weight*nw**p.labor_elasticity_power*cons[0]**p.gamma[0],
                  rate*b0*p.alpha_c*revenue/L-rate*b1*(1-e)*normal-
                  (e*b1/a+r/a**2)*prepaid-rate*r/a*m.charge_store]
            if len(v)>5:
                eq.append(gap)
            s = replace(self.s0,q_prev=Q,inventory_prev=I,commitment_prev=L,mature=K,
                        construction=bld,ramp=ramp,old_forward=P)
            c = replace(self.c0,q=Q,investment=J,flexible=flex,commitment=L,inventory=I,
                    consumption=cons,labor_w=nw,labor_d=nd,labor_0=y0/p.a0,wage=w,spot=P,forward=P,
                    price_0=p0,price_b=pb,output_0=y0,output_b=yb,output=y,wm=wm,wb=wb,wz=wz)
            return np.array(eq),gap,y-cons.sum()-cost-m.charge_store*held,s,c,early,held,du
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
        eq,gap,res,s,c,early,E,du = trial(start)
        require(early>0 and min(c.consumption)>0 and abs(res)<1e-10 and gap>=-1e-10 and
                (c.inventory if self.interior else gap)>1e-10,'Reservation regime')
        self.s0,self.c0 = s,c
        self.center = np.r_[s.z,s.q_prev,s.commitment_prev,s.mature,s.construction,s.ramp,
                            s.bonds[:3],s.old_positions[:2],s.old_forward,c.q,c.inventory,
                            c.commitment,np.zeros(self.notice)]
        # The positive control is Q_ref+I. A zero-stock branch uses an equality I=0.
        self.positive_anchor = np.r_[c.q,c.investment,c.commitment,c.wage,c.spot,c.forward,
                                    1/c.gross_rate,c.consumption,c.wm,c.wb,c.wz,c.q,
                                    self.qref+c.inventory,self.pref+du]
        require(self.pref+du>0,'Shadow encoding')
        self.hedge_scale = c.q
        self.anchor = dict(state=s,choice=c,parameters=replace(p,shock_scales=(0.,)*4))
        return dict(initial_gap=float(gap0),gap=float(gap),peak=float(abs(eq).max()),resource=float(res),
                    free=float(c.inventory/c.q),reserved=float((1-m.tau)*E/c.q),
                    customer=float(m.tau*E/c.q),total=float((c.inventory+E)/c.q),
                    q=float(c.q),spot=float(c.spot),order=float(c.commitment))

    def recover(self,x,y,h):
        p,a,e,d = self.p,self.loss,self.e,self.share
        L,Cprev = x[:,19],x[:,5]
        due,ordinary,one,two,kept = self.physical(L,Cprev,y[:,2])
        E = one+two
        X = ordinary+E
        all_held = E+kept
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
        corr = adjustment-z['ac']+self.charge_store*all_held
        addition = delta*T-d*R*E
        bond = z['bond_price']
        z['next_bonds'][:,0] += wage/bond
        z['next_bonds'][:,1] += (addition-real)/bond
        z['next_bonds'][:,2] -= (addition+corr)/bond
        z['next_bonds'][:,3] = -z['next_bonds'][:,:3].sum(axis=1)
        z['raw_bond_sum'] += (wage-real-corr)/bond
        z.update(ac=adjustment,extra=extra,U=R,hurry=hurry,due=L,due_next=due,own=z['q']-T,
                 earmarked=(1-self.tau)*all_held,client=self.tau*all_held,physical=z['inv']+all_held,toll=T,
                 one=one,two=two,kept=kept,ordinary=ordinary,fresh=X,
                 fee=z['spot']-.5*z['m']+delta,charge=delta,shadow_due=y[:,18]-self.pref)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        raw = b.op.Operations.conditions(self,x,a,f,scaled,probabilities).reshape(len(x),20)
        p,e = self.p,self.e
        prob = self.prob if probabilities is None else probabilities
        w = prob*p.beta*(f['consumption'][:,:,2]/a['consumption'][:,None,2])**-p.gamma[2]
        gain = p.alpha_c*f['pb']*f['yb']/f['due']-(1-e)*(1-self.rho)*(f['spot']+self.tau*f['charge'])
        pre = a['spot']-self.share*a['U']+self.tau*a['charge']+self.charge_store
        gap = a['shadow_due']-np.sum(w*gain,axis=1)+e/self.loss*pre
        order = p.adjustment_c*(a['c']-x[:,5])-(1-self.late)*a['shadow_due']
        # Additional derivative of tomorrow's bill with respect to inherited C, holding L fixed.
        normal1 = f['spot']+self.tau*f['charge']
        pre1 = normal1-self.share*f['U']+self.charge_store
        cost = (1-e)*self.rho*(1-self.late)*normal1-e*self.two/self.loss*pre1
        cost += self.two/self.loss*self.charge_store
        order += self.two/self.loss**2*pre
        order -= np.sum(w*(self.late*f['shadow_due']+p.adjustment_c*(f['c']-
                        a['c'][:,None])-cost),axis=1)
        unit = self.c0.spot if scaled else 1.
        raw[:,3] += self.theta*a['charge']/unit
        raw[:,5] = order/unit
        if not self.interior:
            raw[:,19] = a['inv']/(self.qref if scaled else 1.)
        return np.column_stack([raw,gap/(self.pref if scaled else 1.)]).ravel()

def invoice(m,z):
    normal = z['spot']+m.tau*z['charge']
    pre = normal-m.share*z['U']+m.charge_store
    use = m.p.alpha_c*z['pb']*z['yb']/z['due']
    return normal,pre,use


def independent_order(m,x,z,f,g):
    """Eliminate the shadow. Value, invoice and storage on all 16 x 16 future signs."""
    l,k,e,a,p = m.late,m.two,m.e,m.loss,m.p
    n = len(x)
    def discounts(y,prob,h):
        return p.beta**h*prob*(y['consumption'][:,2].reshape(n,-1)/
                                  z['consumption'][:,None,2])**(-p.gamma[2])
    w = discounts(f,m.prob,1)
    v = discounts(g,np.outer(m.prob,m.prob).ravel(),2)
    _,pre,_ = invoice(m,z)
    normal1,pre1,value1 = invoice(m,f)
    normal2,_,value2 = invoice(m,g)
    now = p.adjustment_c*(z['c']-x[:,5])+pre*(e*(1-l)/a+k/a**2)
    next1 = ((1-l)*(value1-(1-e)*normal1)-(l-k)*e/a*pre1-
             k/a*m.charge_store+p.adjustment_c*(f['c']-np.repeat(z['c'],16)))
    next2 = l*value2-(l-k)*(1-e)*normal2
    return now-(w*next1.reshape(n,-1)).sum(1)-(v*next2.reshape(n,-1)).sum(1)


def audit(m,s,step):
    """Stocks and expenditures checked with persistent batches and independently timed payments."""
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    def rule(x):
        log = ((x-center)/m.scale)@s['policy'].T
        y = m.positive_anchor*np.exp(log)
        return m.recover(x,y,np.tile(s['holdings'],(len(x),1)))
    eps = np.array(m.p.shock_scales)*m.eps
    def successors(x,z):
        n = np.einsum('k,bkj->bj',m.prob,m.successors(x,z))
        pts = np.repeat(n[:,None,:],16,axis=1)
        pts[:,:,:4] += step*eps[None,:,:]
        return pts.reshape(-1,m.ns)
    x = np.tile(center,(16,1))
    x[:,:4] += step*eps
    z = rule(x)
    xf = successors(x,z)
    f = rule(xf)
    xg = successors(xf,f)
    g = rule(xg)
    k = m.two
    l,e,a = m.late,m.e,m.loss
    L,C,C0 = x[:,19],z['c'],x[:,5]
    # Entering stock includes both cohorts due today plus last period's second tranche.
    lag_due2 = m.rho*(L-(1-l)*C0)
    incoming = (e*(L-lag_due2)+lag_due2)/a+k*C0/a**2
    physical = z['q']+a*(x[:,18]+incoming)-z['ds']-L-z['physical']
    bal = z['output']-z['consumption'].sum(1)-sum(z[j] for j in
           ('cq','cj','storage','ac','extra'))-m.charge_store*(z['earmarked']+z['client'])
    next_due = f['ordinary'].reshape(16,16)
    obligation1 = next_due+a*(z['one']+z['kept'])[:,None]-f['due'].reshape(16,16)
    obligation2 = a**2*z['two']-k*C
    direct = independent_order(m,x,z,f,g)
    fut = {j:v.reshape(16,16,*v.shape[1:]) for j,v in f.items()}
    vals = m.conditions(x,z,fut,False).reshape(16,-1)
    df = m.p.beta*(fut['consumption']/z['consumption'][:,None,:])**-np.array(m.p.gamma)
    vals[:,10:13] = np.einsum('k,nks,nk->ns',m.prob,df,fut['spot']-z['forward'][:,None])[:,1:]
    gap = m.extras(z,fut,m.prob)[1]
    cash = np.column_stack((vals,bal,direct,np.minimum(gap,0.) if not m.interior else gap))
    stock = float(np.max(abs(np.column_stack((physical,obligation1,obligation2)))))
    return stock,cash


def bounds(m,s):
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    keys = ['q','free','physical','order','delivery','setup','flexible','headroom','hurry',
            'basic','fee','early_fee','price','own','new','gap','due_now','book','due_next',
            'toll','earmarked','client','one','two','kept','investment']
    def rule(v):
        x = center+m.scale*v
        y = m.positive_anchor*np.exp(s['policy']@v)
        return x,m.recover(x[None],y[None],s['holdings'][None])
    def at(v):
        x,z = rule(v)
        _,f = rule(s['transition']@v)
        gap = m.extras(z,{j:u[:,None] for j,u in f.items()},np.ones(1))[1]
        today = z['ds']+z['ordinary']
        return np.concatenate((z['q'],z['inv'],z['physical'],z['c'],z['due'],
            z['q']-z['toll']-((1-m.tau)*(z['one']+z['two'])),z['ds'],z['capacity']-z['q'],
            z['hurry'],(1-m.share)*today-m.tau*z['ordinary'],z['fee'],z['fee']-m.share*z['U'],
            z['spot']-m.share*z['U'],z['own'],z['fresh'],gap,z['ordinary'],
            z['c']+m.late*x[5],z['due_next'],z['toll'],z['earmarked'],z['client'],
            z['one'],z['two'],z['kept'],z['j']))
    anchor = at(np.zeros(m.ns))
    J = b.op.re.complex_jacobian(at,np.zeros(m.ns))
    B = np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    responses = []
    for _ in range(SCOPE['months']):
        responses.append(J@B)
        B = s['transition']@B
    coef = np.array(responses)
    span = abs(coef).sum((0,2))
    lower = dict(zip(keys,(anchor-span).tolist(),strict=True))
    upper = dict(zip(keys,(anchor+span).tolist(),strict=True))
    relevant = [k for k in keys if k not in ('one','two','kept','physical','earmarked','client',
                                      'gap','free','early_fee','price')]
    relevant.append('free' if m.interior else 'gap')
    if m.two or m.e:
        relevant.extend(['early_fee','price'])
    if m.two:
        relevant.extend(['two','kept'])
    if m.e:
        relevant.append('one')
    minimum = min(lower[k] for k in relevant)
    return dict(lower=lower,upper=upper,minimum=minimum,keys=keys,reason=min(relevant,key=lower.get)),coef


def solve(case):
    m = Custody(**case)
    h = b.op.re.select_portfolio(m)
    s = h['solution']
    eig = s['closed_eigenvalues']
    stats = dict(linear=float(s['linear_equation_max_residual']),radius=float(np.max(abs(eig))),
                 neutral=int(sum(abs(eig-1)<2e-7)),hedge=float(h['portfolio_scaled_residual']),
                 solver=bool(h['portfolio_solver_success']),margin=float(h['zero_risk_anchor_collateral_slack']))
    require(stats['linear']<1e-8 and stats['radius']<1.00002 and stats['neutral']==3 and
            stats['hedge']<1e-7 and stats['margin']>0,'Local branch')
    if not m.two:
        ref = grid.solve({k:v for k,v in case.items() if k!='early_second'})[1]['solution']
        stats['nested'] = float(abs(s['policy']-ref['policy']).max())
        require(stats['nested']<1e-8,'Not nested')
    return m,s,stats


def trial(case):
    m,s,stats = solve(case)
    support,coef = bounds(m,s)
    checks = [audit(m,s,step) for step in (0.,1.e-3,-1.e-3,1.)]
    raw = dict(ledger=max(k for k,_ in checks),stationary=float(abs(checks[0][1]).max()),
               derivative=float(abs((checks[1][1]-checks[2][1])/.002).max()),
               peak=float(abs(checks[3][1]).max()),failed=int(sum(abs(checks[3][1]).max(1)>1e-8)))
    require(raw['stationary']<1e-10 and raw['ledger']<1e-11 and raw['derivative']<1e-8,
            'Check '+str(raw))
    B = np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    loads = []
    for _ in range(69):
        loads.append((s['policy']@B)[[4,0,16]].T)
        B = s['transition']@B
    (p,lag,q,plan,u),_ = ed.pi.expose(np.array(loads))
    return dict(anchor=m.anchor_check,interior=m.interior,support=support,
                test=stats,raw=raw,now=ed.pi.moments(p,q,plan,u)['joint'],
                lag=ed.pi.moments(lag,q,plan,u)['joint']),coef


def validate(v):
    check_hashes(v,FILES)
    require(v['scope']==SCOPE and [c['case'] for c in v['cases']]==list(designs()),'Case list')
    for i,z in enumerate(v['cases']):
        require(z['id']==i,'Order')
        if 'error' in z:
            require(bool(z['error']),'Failure')
            continue
        r,u,t = z['raw'],z['anchor'],z['test']
        require(t['linear']<1e-8 and t['neutral']==3 and t['hedge']<1e-7 and t['radius']<1.00002 and
                t['margin']>0 and u['gap']>=-1e-10 and r['ledger']<1e-11 and r['derivative']<1e-8
                and r['stationary']<1e-10,'Audit')
        close(u['free']+u['reserved']+u['customer'],u['total'])
        close(u['reserved'],u['customer'])
        if z['interior']:
            close(u['gap'],0.)
        else:
            close(u['free'],0.)
        for key in ('now','lag'):
            close(z[key][0],sum(z[key][1:]))
        if not z['case']['early_second']:
            require(t['nested']<1e-8,'Benchmark')
    return v


def run(out):
    private_directory(out)
    sig = fingerprints(FILES)
    records,loads = [],[]
    for j,case in enumerate(designs()):
        try:
            r,ir = trial(case)
            loads.append(dict(id=j,impulse=json.dumps(ir.tolist())))
            records.append(dict(id=j,case=case,**r))
            print(j,r['interior'],round(r['anchor']['total'],4),round(r['support']['minimum'],6),
                  flush=True)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            records.append(dict(id=j,case=case,error=str(exc)))
            print(j,str(exc),flush=True)
    require(sig==fingerprints(FILES),'Source')
    v = validate(dict(sha256_lf=sig,scope=SCOPE,cases=records))
    return finish(out,v,{'loadings.csv':loads})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    r = run(a.out)
    if a.publish:
        write_json(OUT,r)
