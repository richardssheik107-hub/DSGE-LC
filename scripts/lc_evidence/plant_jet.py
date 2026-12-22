"""High-order equilibrium with three separate dynamic activation decisions."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import plant_decision as pd
from .record import close,require

FILES = [*pd.FILES,Path(__file__).resolve()]


def configure(obj,e):
    m = obj.policy = pd.Plants(e.CASE['name'])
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
    unit = np.r_[2.,2.,2.,2.,2.,2.,4.,45.,45.,45.,45.,10.,8.,8.,2.,2.,1.5,2.,1.,2.,2.,2.,2.]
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
    g = g*unit[None,:]
    close(abs(g-g@inj@pi).max(),0.,1.e-10)
    m.real = [np.column_stack((g@inj,np.zeros(m.npositive)))]
    close(abs(m.real[0][4,11:13]).max(),0.,1.e-12)
    require(np.all(m.eps[::2,:3]==m.eps[1::2,:3]) and
            len(np.unique(m.eps[::2,:3],axis=0))==8,'Branches')


def check(e,n):
    require(e.js.DIM==20 and 9**19<np.iinfo(np.int64).max and n<=8,'Radix')
    for i in range(n+1):
        k = e.js.digits(i)
        require(len(k)==len(np.unique(k)) and k[-1]==0,'Collision')
        if i:
            p,last = e.js.rolling(i)
            require(np.array_equal(e.js.digits(i-1)[p]+e.BASE[last],k) and
                    np.array_equal(e.js.addresses(1,i-1)[-1],e.js.locate(k,e.js.digits(i-1))),
                    'Risk power')


def continuation(js,m,n,ctx,eps,portfolio):
    # Same contemporaneous settlement iteration as operating_jets, now evaluating
    # the two extra output rows in the same composition.
    nxt = list(ctx['nxt'])
    for j in range(3):
        nxt[j] = nxt[j]+nxt[-1]*(eps[j]*m.risk_scale/m.widths[j])
    holdings = nxt[11:13]
    if m.hedges:
        for k in range(1,n+1,2):
            if k==1:
                price = sum(c*z.resize(1) for c,z in zip(m.real[0][4],nxt,strict=True))
            else:
                price = js.compose([r[4:5] for r in m.real],nxt,min(k,n-1))[0]
            drift = (m.c0.spot*(1+price)).resize(n)-ctx['f']
            drift.v[0] = 0.
            for j in range(2):
                nxt[11+j] = holdings[j]+ctx['h'][j]*drift/m.widths[12+j]
    rows = [4,8,9,10] if portfolio else [0,2,4,7,8,9,10,11,12,13,14,15,17,18,19,20,21]
    return dict(zip(rows,js.compose([b[rows] for b in m.real],nxt,n),strict=True))


def engine(name):
    require(name in pd.NAMES,'Plant design')
    e = pd.mr.sa.engine(1.)
    e.KEEP = np.r_[e.KEEP,21,22]
    e.js.DIM = len(e.KEEP)+1
    e.BASE = np.r_[9**np.arange(e.js.DIM-1,dtype=np.int64),0]
    e.CASE = dict(name=name,technology=pd.mr.design(name),plants=pd.LABELS)
    e.FILES = FILES
    e.sr = SimpleNamespace(Starts=lambda case:pd.Plants(case['name']))
    e.check_keys = lambda n:check(e,n)
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    old,quant = e.state_terms,e.quantities
    stash = []

    def terms(m,n,price_only=False):
        # Retain the reference first plant for the inherited first Euler row.
        ctx = old(m,n)
        v,y = e.js.variables(n),e.coefs(m.real,n)
        def at(i):
            return m.positive_anchor[i]*(1+y[i])
        a = [at(i) for i in range(19,22)]
        prev = [m.base[j+20]+v[j+16]*m.widths[j+20] for j in range(3)]
        K = m.k0*(1-v[5]*(m.widths[6]/m.k0))**(-1)
        q = ctx['q']
        due = m.base[19]+v[15]*m.widths[19]
        t = m.tau*((1-m.e)*due+m.e/m.loss*ctx['next_due'])
        dm = m.p.m_bar*((m.widths[1]*v[1]).exp()-1)
        new = pd.compute(m,q,K,t,dm,a,prev)
        old_bill,old_mc,old_rent = pd.base_terms(m,q,K,a[0],prev[0])
        cost = new['bill']-old_bill-dm*q
        inv = at(6)**(-1)
        fee = new['fee']
        ctx['nxt'][11] += (t*fee-cost)*inv/m.widths[12]
        ctx['nxt'][12] -= t*fee*inv/m.widths[13]
        for j in (1,2):
            ctx['nxt'].insert(-1,(a[j]-m.A)/m.widths[20+j])
        for term in ctx['nxt']:
            require(abs(term.v[0])<1.e-10,'Shifted anchor')
            term.v[0] = 0.
        out = ctx['static']
        out[2] -= cost*inv
        out[3] -= new['mc']-old_mc-dm
        out[18] += m.e/m.loss*m.tau*fee
        dr = new['rent']-old_rent
        out[11] -= dr
        for j,weight in enumerate(m.p.ramp_weights):
            out[14+j] -= float(weight)*dr
        out[19] = new['entry'][0]
        ctx['extra'] = new['entry'][1:]
        ctx['plants'] = a
        if not price_only:
            stash.append(ctx['extra'])
        return ctx

    def branch(m,n,ctx,eps,portfolio):
        z = continuation(e.js,m,n,ctx,eps,portfolio)
        if not portfolio:
            def at(i):
                return m.positive_anchor[i]*(1+z[i])
            due2 = (1-m.late)*at(2)+m.late*ctx['c']
            t = m.tau*((1-m.e)*ctx['next_due']+m.e/m.loss*due2)
            state = m.widths[1]*ctx['nxt'][1]+m.risk_scale*eps[1]*ctx['nxt'][-1]
            dm = m.p.m_bar*(state.exp()-1)
            a = [at(i) for i in range(19,22)]
            cap = pd.weighted(m.other,a)
            H = pd.weighted(m.other/m.slopes,a)
            L = pd.weighted(m.other*m.expo/m.slopes,a)
            u = (at(0)-t-m.r0*cap+dm*L)*H**(-1)
            toll = pd.weighted(m.mix,[t*b**(-1)/m.ded for b in a])
            fee = m.curve*(toll-m.r0)+dm-u
            def sdf(j):
                g = m.p.gamma[j]
                return m.p.beta/8*(1+ctx['current_c'][j])**g*(1+z[7+j])**(-g)
            w = sdf(1)
            ctx['static'][18] += (1-m.e)*m.tau*sdf(2)*fee
            ctx['static'][17] -= w*m.kI*(at(17)-m.qref-ctx['goods'])
            for j in (1,2):
                ctx['extra'][j-1] -= w*m.chi*(a[j]-ctx['plants'][j])/ctx['kplus']
        return z

    def quantities(m,n):
        require(not stash,'Extra Euler rows')
        main = quant(m,n)
        require(len(stash)==1,'Missing plant terms')
        return np.vstack([main,*[r.v[e.js.block(n)]/m.marginal_scale for r in stash.pop()]])

    e.state_terms,e.next_controls,e.quantities = terms,branch,quantities
    return e


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name',choices=pd.NAMES,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--order',type=int,default=6)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    engine(a.name).solve(a.out,a.order,a.resume)
