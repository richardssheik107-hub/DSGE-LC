"""Choice of active capacity versus throughput per running line, as a separate local experiment."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import root

from . import early_schedule as ed
from .record import (VERIFY,read,require,close,check_hashes,fingerprints,finish,
                     private_directory,write_json)

news = ed.news
lead = news.lead
grid = news.grid
pi = ed.pi
FILES = [*ed.FILES,ed.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_active_lines_20261220.json'
PLAN = dict(seed=202612205001,paths=512,periods=69,lambdas=[.25,.5,.75],adjustment=[0,.25,1,4],
            delay=[0,1],advance=[0,.25],arrivals=['current','three'],normalization='energy',
            note='Dual envelope equals original congestion technology at every static optimum. '
                 'No change to anchor, production friction, shock sizes, risk distribution on news '
                 'or investment queues. Re-solve each branch. No case selected using the market.')


def designs():
    for a,b,c,d,e in product(*(PLAN[k] for k in ('advance','arrivals','lambdas','delay','adjustment'))):
        yield dict(advance=a,schedule=b,elasticity=c,lag=d,friction=e,norm=PLAN['normalization'],scale=1)


class Lines(grid.rv.Reserved):
    def __init__(self,case):
        super().__init__(**dict(grid.SCOPE['chosen'],advance=case['advance']))
        require(self.interior and self.ns==20 and self.nu==21 and not self.notice,'Branch')
        p = self.p
        lam = case['elasticity']
        self.delayed = case['lag']
        require(0<lam<1 and self.delayed in (0,1) and case['friction']>=0,'Choice domain')
        self.b = p.nu_q/(1-lam)
        self.eta = (1+p.nu_q)/lam
        self.cscale = p.alpha_q*self.b/(1+self.b)
        self.K = self.center[6]+self.center[9:11]@p.ramp_weights
        u = (self.c0.q/self.K)**lam
        self.A = self.K*u
        # chi / K divided by second derivative of C wrt A at the stationary point.
        self.chi = case['friction']*self.cscale*(self.b+self.eta)*u**(self.eta-2)
        self.marginal_scale = self.cscale*u**(self.eta-1)
        extra = 1+self.delayed
        self.ns += extra
        self.nbasis += extra
        self.npositive += extra
        self.nu += extra
        self.center = np.r_[self.center,np.full(extra,self.A)]
        self.scale = np.r_[self.scale,np.full(extra,self.risk_scale*self.A)]
        self.positive_anchor = np.r_[self.positive_anchor,self.A,
                                     np.full(self.delayed,self.marginal_scale)]

    def line_cost(self,q,K,A,A0):
        b,eta,H = self.b,self.eta,self.cscale
        k = self.p.alpha_q
        J = self.chi*(A-A0)/K
        u = A/K
        z = q/A
        expense = k/(1+b)*q*z**b+H/eta*K*u**eta+J*(A-A0)/2
        marginal = k*z**b
        entry = H*(u**(eta-1)-z**(b+1))+J
        rent = H*(1-1/eta)*u**eta+J*(A-A0)/(2*K)
        return expense,marginal,entry,rent,J

    def recover(self,x,y,h):
        z = super().recover(x,y[:,:19],h)
        a = y[:,19]
        active = x[:,20] if self.delayed else a
        prev = x[:,20+self.delayed]
        p = self.p
        q,K = z['q'],z['capacity']
        V,mc,decision,rent,J = self.line_cost(q,K,active,prev)
        cq = p.alpha_q*(q/K)**p.nu_q
        extra = V-cq*q/(1+p.nu_q)
        z['cq'] += extra
        z['next_bonds'][:,1] -= extra/z['bond_price']
        z['next_bonds'][:,3] += extra/z['bond_price']
        z['raw_bond_sum'] -= extra/z['bond_price']
        z.update(active=active,chosen=a,line_expense=V,delta_MC=mc-cq,
                 delta_rent=rent-p.nu_q/(1+p.nu_q)*cq*q/K,
                 activation=decision,changing=J)
        if self.delayed:
            z.update(line_shadow=y[:,20]-self.marginal_scale)
        return z

    def successors(self,x,z):
        nxt = super().successors(x,z)
        nxt[:,:,20] = z['chosen'][:,None]
        if self.delayed:
            nxt[:,:,21] = z['active'][:,None]
        return nxt

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        base = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),21)
        base[:,3] -= a['delta_MC']/(self.c0.spot if scaled else 1.)
        factor = np.r_[1.,np.zeros(self.l),self.p.ramp_weights]
        scale = self.positive_anchor[11:11+self.nsh] if scaled else 1.
        base[:,13:13+self.nsh] -= a['delta_rent'][:,None]*factor/scale
        prob = self.prob if probabilities is None else probabilities
        w = prob*self.p.beta*(f['consumption'][:,:,1]/a['consumption'][:,None,1])**-self.p.gamma[1]
        net = a['activation']-np.sum(w*f['changing'],axis=1)
        unit = self.marginal_scale if scaled else 1.
        if self.delayed:
            shadow = net-a['line_shadow']
            entry = np.sum(w*f['line_shadow'],axis=1)
            return np.column_stack((base,entry/unit,shadow/unit)).ravel()
        return np.column_stack((base,net/unit)).ravel()


def solve(case):
    m = Lines(case)
    q = news.queue(m,case)
    def objective(h):
        s = lead.solve_linear(m,h)
        g = lead.augment(s,q)
        r,var = lead.leading(m,g)
        return r,s,g,var
    opt = root(lambda h:objective(h)[0],[-.1,.05],tol=1.e-9)
    r,s,g,var = objective(opt.x)
    eig = s['closed_eigenvalues']
    result = dict(solver=bool(opt.success),hedge=float(max(abs(r))),qz=lead.schur(g),
                linear=g['gap'],radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2.e-7)),
                variance=var,margin=float(m.p.beta*m.c0.next_bonds[3]-
                                m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])))
    require(result['hedge']<1e-7 and max(result['linear'],result['qz'])<1e-8 and
            result['radius']<1.00002 and result['neutral']==3 and min(result['margin'],var)>0,
            'Linear equilibrium')
    return m,q,s,g,result


def line_moments(m,s,g,ir):
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    def values(v):
        x = center+m.scale*v[:m.ns]
        y = m.positive_anchor*np.exp(g['H']@v)
        z = m.recover(x[None],y[None],s['holdings'][None])
        q,A,K = z['q'],z['active'],z['capacity']
        return np.concatenate((np.log(K),np.log(A/K),np.log(q/A),A-q,K-A,z['j']))
    a = values(np.zeros(g['n']))
    J = grid.rv.b.op.re.complex_jacobian(values,np.zeros(g['n']))
    u = g['B']
    series = []
    for _ in range(PLAN['periods']):
        series.append(J@u)
        u = g['A']@u
    arr = np.array(series)
    require(np.max(abs(arr[:,:3].sum(1)-ir[:,:,1]))<1.e-10,'Production accounting')
    support = a[3:]-abs(arr[:,3:]).sum((0,2))
    (p,l,q,plan,miss),gap = pi.expose(ir)
    drops = np.arange(pi.START,pi.END)[:,None]-np.arange(pi.END)
    def diff(t):
        def at(k):
            return np.where((k>=0)[:,:,None],t[k,:3],0.)
        return at(drops)-at(drops-1)
    den = np.sqrt(pi.gram(p,p).trace()*pi.gram(q,q).trace())
    share = [float(pi.gram(p,diff(arr[:,j])).trace()/den) for j in range(3)]
    current = pi.moments(p,q,plan,miss)
    lag = pi.moments(l,q,plan,miss)
    close(sum(share),current['joint'][0])
    return dict(floor=support.tolist(),capacity=share[0],running=share[1],intensity=share[2],
                share=float(m.A/m.K),chi=float(m.chi),forecast=gap,now=current['joint'],
                lag=lag['joint'],by_source=current['by_source'][0],
                tracking=ed.si.agreement(q,plan,p)),arr


def trial(case,tape,refs):
    m,q,s,g,score = solve(case)
    support,physical = news.observations(m,s,g,tape)
    ir = physical[:,[0,1,4]].transpose(0,2,1)
    stats,arr = line_moments(m,s,g,ir)
    if not case['lag'] and not case['friction']:
        key = case['advance'],case['schedule']
        if key not in refs:
            model,_,sol,aug,_ = news.solve(case)
            refs[key] = news.observations(model,sol,aug,tape)[1]
        score['nested'] = float(np.max(abs(physical-refs[key])))
        require(score['nested']<1e-9,'Nesting')
    raw = news.direct(m,q,s,g)
    return dict(test=score,support=support,raw=raw,**stats),np.concatenate(
                   (physical,arr),axis=1)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['market']==pi.target() and
            [r['case'] for r in v['cases']]==list(designs()),'Scope')
    for r in v['cases']:
        if 'error' in r:
            require(bool(r['error']),'Missing reason')
            continue
        t,c = r['test'],r['case']
        require(t['qz']<1e-8 and t['linear']<1e-8 and t['hedge']<1e-7 and t['variance']>0 and
                t['margin']>0 and t['radius']<1.00002 and t['neutral']==3 and
                r['forecast']<1e-10 and 0<r['share']<1,'Local tests')
        if not c['lag'] and not c['friction']:
            require(t['nested']<1e-9,'Instantaneous branch')
        for name in ('now','lag'):
            close(r[name][0],sum(r[name][1:]))
        close(r['capacity']+r['running']+r['intensity'],r['now'][0])
        require(0<=r['raw']['failed']<=16 and r['supported']==(
            min([r['support']['minimum'],*r['floor']])>0),'Local support')
    return v


def run(out):
    private_directory(out)
    sig = fingerprints(FILES)
    rng = np.random.default_rng(PLAN['seed'])
    tape = rng.integers(16,size=(PLAN['paths'],PLAN['periods']))
    rows,tables,refs = [],[],{}
    for j,case in enumerate(designs()):
        try:
            r,pulse = trial(case,tape,refs)
            r['supported'] = bool(min([r['support']['minimum'],*r['floor']])>0)
            tables.append(dict(id=j,impulse=json.dumps(pulse.tolist())))
            rows.append(dict(case=case,**r))
            print(j,round(r['now'][0],5),round(r['lag'][0],5),r['supported'],flush=True)
        except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
            rows.append(dict(case=case,error=str(exc)))
            print(j,'failed',str(exc),flush=True)
    require(sig==fingerprints(FILES),'Source changed')
    v = validate(dict(sha256_lf=sig,plan=PLAN,market=pi.target(),cases=rows))
    return finish(out,v,{'ir.csv':tables})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    r = run(args.out)
    if args.publish:
        write_json(OUT,r)
