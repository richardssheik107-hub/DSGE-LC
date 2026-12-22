"""Native four-innovation stochastic re-solve with costly ore access and optional reserves.

The two extra controls are the exponentials of marginal diversion costs divided
by steady spot. They enter the current allocation, future invoices and, with
storage enabled, the discounted value of inventory available next month.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import feed_access as fa
from .record import close,require

pq = fa.pr.pq
CASES = {key+'_joint_'+str(label):dict(key=key,storage=carry) for key in pq.SOLVE
         for label,carry in [('direct',False),('buffer',True)]}
FILES = list(dict.fromkeys([*fa.FILES,Path(__file__).resolve()]))


def model(case):
    require(case in CASES.values(),'No changes to base calendar or technology')
    return fa.Materials(case['key'],'joint',case['storage'])


def configure(obj,e):
    m = obj.policy = model(e.CASE)
    portfolio = e.op.b.op.re.select_portfolio(m)
    sol = portfolio['solution']
    obj.check = m.stationary_check(sol)
    require(portfolio['portfolio_scaled_residual']<1.e-7 and sol['linear_equation_max_residual']<1.e-8,
            'Portfolio and linear residual')
    d,g = sol['derivatives'],sol['policy']
    obj.b = d['fy']+(d['fxp']+d['fyp']@g)@d['ty']
    obj.d = d['fyp']
    s = -np.asarray(m.p.gamma)[:,None]*g[7:11,12:14]/m.scale[12:14]
    var = portfolio['pricing']['conditional_spot_variance']
    obj.portfolio = (s[2:]-s[1])*var/(m.risk_scale**2*m.c0.spot)
    unit = np.array([2.]*6+[4.]+[45.]*4+[10.,8.,8.,2.,2.,1.5]+[2.]*8+[.02]*m.size)
    m.base = m.center.copy()
    m.base[m.hslice] = sol['holdings'][:2]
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
    obj.shock[:3] = np.asarray(m.p.shock_scales[:3])/m.widths[:3]
    close(abs(g*unit-(g*unit)@inj@pi).max(),0.,1.e-10)
    m.real = [np.column_stack(((g*unit)@inj,np.zeros(m.npositive)))]
    close(abs(m.real[0][4,11:13]).max(),0.,1.e-12)
    require(np.all(m.eps[::2,:3]==m.eps[1::2,:3]) and
            len(np.unique(m.eps[::2,:3],axis=0))==8,'Slack collateral symmetry')
    u = np.eye(m.ns,4)*(np.asarray(m.p.shock_scales)/m.scale[:4])
    y = np.eye(m.dim,4)*np.r_[obj.shock[:3],0.]
    for _ in range(69):
        close(abs(g@u-m.real[0]@y).max(),0.,1.e-10)
        u,y = sol['transition']@u,obj.trans@y


def check(e,n):
    # Integer keys are additive labels, not a direct base expansion. Only
    # degree <= n is used. Check the whole finite set, including risk powers.
    require(n<=7 and e.js.DIM in (22,24) and n*int(e.BASE.max())<np.iinfo(np.int64).max,
            'Safe addressing')
    for i in range(n+1):
        d = e.js.digits(i)
        require(len(d)==len(np.unique(d)) and d.min()==d[-1]==0,'Colliding exponents')
        if i:
            p,k = e.js.rolling(i)
            require(np.array_equal(e.js.digits(i-1)[p]+e.BASE[k],d) and
                    np.array_equal(e.js.addresses(1,i-1)[-1],e.js.locate(d,e.js.digits(i-1))),
                    'Exponent recursion')


def pressure(m,y):
    """Normalize the logarithm of the last two gross controls."""
    def series(t):
        require(abs(t.v[0])<1.e-13,'Log center')
        return m.kR*t.compose_scalar([0.]+[(-1.)**(i+1)/i for i in range(1,t.order+1)])
    return [series(y[j]) for j in [22,23]]


def composed(e,m,n,ctx,eps,portfolio):
    js = e.js
    nxt = list(ctx['nxt'])
    for j in range(3):
        nxt[j] += nxt[-1]*(eps[j]*m.p.shock_scales[j]/m.widths[j])
    wealth = nxt[11:13]
    if m.hedges:
        for k in range(1,n+1,2):
            if k==1:
                price = sum(c*z.resize(1) for c,z in zip(m.real[0][4],nxt,strict=True))
            else:
                price = js.compose([r[4:5] for r in m.real],nxt,min(k,n-1))[0]
            drift = (m.c0.spot*(1+price)).resize(n)-ctx['f']
            drift.v[0] = 0.
            for j in range(2):
                nxt[11+j] = wealth[j]+ctx['h'][j]*drift/m.widths[12+j]
    rows = [4,8,9,10] if portfolio else [0,2,4,7,8,9,10,11,12,13,14,15,17,18,19,20,21,22,23]
    return dict(zip(rows,js.compose([u[rows] for u in m.real],nxt,n),strict=True))


def engine(key):
    case = CASES[key]
    e = pq.pj.engine(pq.CASES[case['key']]['name'])
    e.KEEP = np.r_[e.KEEP,np.arange(23,27 if case['storage'] else 25)]
    e.js.DIM = len(e.KEEP)+1
    e.BASE = np.array([pow(8,i,10**18+3) for i in range(e.js.DIM-1)]+[0],dtype=np.int64)
    e.CASE,e.FILES = case,FILES
    e.sr = SimpleNamespace(Starts=model)
    e.check_keys = lambda n:check(e,n)
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    old,quant = e.state_terms,e.quantities
    raw_equations = []
    weighted = pq.pd.weighted

    def terms(m,n,price_only=False):
        ctx = old(m,n,price_only)
        v,y = e.js.variables(n),e.coefs(m.real,n)
        def at(i):
            return m.positive_anchor[i]*(1+y[i])
        raw = (v[0]-v[19])/m.now
        amount = ctx['nxt'][0]+m.later*raw+v[20]
        ctx['nxt'][0] = amount
        ctx['nxt'].insert(-1,amount)
        ctx['nxt'].insert(-1,m.end*raw)
        a = ctx['plants']
        due = m.base[19]+v[15]*m.widths[19]
        toll = m.tau*((1.-m.e)*due+m.e/m.loss*ctx['next_due'])
        dm = m.p.m_bar*((v[1]*m.widths[1]).exp()-1.)
        rho = pressure(m,y)
        f = m.other/m.slopes
        H = weighted(f,a)
        unit0 = (ctx['q']-toll-m.r0*weighted(m.other,a)+dm*weighted(f*m.expo,a))*H**(-1)
        u = sum(float(f[j])*a[j]*rho[j] for j in range(2))*H**(-1)
        marginal = rho+[0.]
        spending,rows = 0.,[]
        for j in range(3):
            old_rate = m.r0+(unit0-float(m.expo[j])*dm)/float(m.slopes[j])
            change = (u-marginal[j])/float(m.slopes[j])
            rate = old_rate+change
            spending += float(.5*m.other[j]*m.slopes[j])*a[j]*change**2
            act = float(.5*m.other[j]/m.shares[j]*m.slopes[j])*(old_rate**2-rate**2)
            if j==0:
                ctx['static'][19] += act
            else:
                ctx['extra'][j-1] += act
            if j==2:
                continue
            use = float(m.other[j]/m.feed0[j])*a[j]*rate-1.
            buy = rho[j]/m.kR if m.storage else use
            reserve = v[21+j]*m.widths[25+j]+buy-use if m.storage else 0.
            if m.storage:
                ctx['nxt'].insert(-1,reserve/m.widths[25+j])
            spending += float(.5*m.feed0[j])*(m.kR*buy**2+m.kB*reserve**2)
            rows.append((rho[j]+m.kB*reserve) if m.storage else (rho[j]-m.kR*use))
        inv = at(6)**(-1)
        ctx['nxt'][11] -= (toll*u+spending)*inv/m.widths[12]
        ctx['nxt'][12] += toll*u*inv/m.widths[13]
        require(len(ctx['nxt'])==m.dim,'Dimensions')
        for term in ctx['nxt']:
            require(abs(term.v[0])<1.e-10,'Nonzero steady movement')
            term.v[0] = 0.
        out = ctx['static']
        out[2] -= spending*inv
        out[3] -= u
        out[18] -= m.e/m.loss*m.tau*u
        ctx['ore'] = rows
        if not price_only:
            raw_equations.append(rows)
        return ctx

    def branch(m,n,ctx,eps,portfolio):
        z = composed(e,m,n,ctx,eps,portfolio)
        if portfolio:
            return z
        def at(i):
            return m.positive_anchor[i]*(1+z[i])
        def sdf(j):
            g = m.p.gamma[j]
            return m.p.beta/8*(1+ctx['current_c'][j])**g*(1+z[7+j])**(-g)
        a = [at(i) for i in range(19,22)]
        due2 = (1-m.late)*at(2)+m.late*ctx['c']
        t = m.tau*((1-m.e)*ctx['next_due']+m.e/m.loss*due2)
        state = m.widths[1]*ctx['nxt'][1]+m.risk_scale*eps[1]*ctx['nxt'][-1]
        dm = m.p.m_bar*(state.exp()-1)
        f = m.other/m.slopes
        rho = pressure(m,z)
        u = (at(0)-t-m.r0*weighted(m.other,a)+dm*weighted(f*m.expo,a)
             +sum(float(f[i])*a[i]*rho[i] for i in range(2)))*weighted(f,a)**(-1)
        toll = weighted(m.mix,[t*b**(-1)/m.ded for b in a])
        fee = m.curve*(toll-m.r0)+dm-u
        w = sdf(1)
        ctx['static'][18] += (1-m.e)*m.tau*sdf(2)*fee
        ctx['static'][17] -= w*m.kI*(at(17)-m.qref-ctx['goods'])
        for i in (1,2):
            ctx['extra'][i-1] -= w*m.chi*(a[i]-ctx['plants'][i])/ctx['kplus']
        if m.storage:
            for j in range(2):
                ctx['ore'][j] -= w*rho[j]
        return z

    def quantities(m,n):
        require(not raw_equations,'No stale resource rows')
        main = quant(m,n)
        require(len(raw_equations)==1,'Two equations per state')
        return np.vstack([main,*[r.v[e.js.block(n)]/m.kR for r in raw_equations.pop()]])

    e.state_terms,e.next_controls,e.quantities = terms,branch,quantities
    return e


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--key',choices=CASES,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,choices=range(2,7),default=5)
    cli.add_argument('--resume',action='store_true')
    a = cli.parse_args()
    engine(a.key).solve(a.out,a.order,a.resume)
