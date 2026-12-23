"""One dated bottleneck in the frozen G6 economy, with normal early dispatch.

The current controls, including both independent futures positions, are unknown.
The continuation is a specified policy, never a fitted per-branch correction.
"""
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import main_candidate as mc
from .record import require

fa = mc.fa
ROUTES = fa.ROUTES
FILES = [*mc.FILES,mc.OUT,Path(__file__).resolve()]


def load(root,key):
    ref = mc.fw.inputs()[key][0]
    tr = mc.tr
    with tr.settings() if key in tr.KEYS else nullcontext():
        m,f,meta = tr.pr.load_rule(key,root/'原料投影政策',root/'原料随机')
    require(key in mc.ROLES.values() and m.chi>0 and m.storage and
            meta['policy']==ref['policy'] and meta['correction']==ref['frozen'],'G6 signatures')
    return m,f


def split(m,z,a,eff):
    """Solve the monotone scalar allocation problem by exact active-set enumeration."""
    capacity = a*m.other
    regular = a*m.shares*eff
    toll = z['toll'][:,None]*m.mix
    intercept = m.mc0-m.slopes*m.r0+(z['m']-m.p.m_bar)[:,None]*m.expo
    alpha = intercept+np.column_stack([z['raw_rho'],0.*z['q']])
    slope = m.slopes/capacity
    free = regular-toll
    friction = m.chi/(z['capacity'][:,None]*m.shares*eff**2)
    # Shadow prices rise weakly with extra load. Start with no supplementary shifts.
    active = np.zeros_like(a,dtype=bool)
    for _ in range(4):
        v = active*friction
        coeff = 1./(slope+v)
        mu = (z['q']-z['toll']+((alpha-v*free)*coeff).sum(1))/coeff.sum(1)
        own = (mu[:,None]-alpha+v*free)*coeff
        new = own.real>free.real
        if np.array_equal(active,new):
            break
        active = new
    rate = own/capacity
    gap = (own-free)/(m.shares*eff)
    hours = np.where(gap.real>0.,gap,0.)
    wedge = m.chi*hours/(z['capacity'][:,None]*eff)
    require(np.max(abs(alpha+slope*own+wedge-mu[:,None]))<1.e-9,'Marginal allocation')
    return mu,rate,hours,wedge


def recover(m,x,y,h,loss,window):
    """Original budgets and purchases, replacing only the dated operating costs/invoices."""
    require(m.storage,'Reserve versions only')
    n = len(x)
    z = m.recover(x,y,h)
    eff = m.usable*(1.-np.broadcast_to(np.asarray(loss),(n,3)))
    slot = np.broadcast_to(np.asarray(window),(n,))
    require(np.all((eff.real>0.)&(eff.real<=m.usable)) and np.all(slot.real>=0.),'Event size')
    a = y[:,19:22]
    mu,rate,hours,wedge = split(m,z,a,eff)
    cap = a*m.other
    weights = cap/m.slopes
    dm = z['m']-m.p.m_bar
    base = (z['q']-z['toll']-m.r0*cap.sum(1)+dm*(weights@m.expo))/weights.sum(1)
    pre = m.r0+(base[:,None]-dm[:,None]*m.expo)/m.slopes
    shift = .5*(cap*m.slopes*(rate-pre)**2).sum(1)
    reserve = .5*m.chi*((hours**2)@m.shares)/z['capacity']
    use = (cap*rate)[:,:2]/m.feed0
    end = z['raw_start']+z['raw_buy']-use
    feed = .5*((m.kR*(z['raw_buy']-1.)**2+m.kB*end**2)*m.feed0).sum(1)
    cost = shift-z['raw_dispatch']+feed-z['raw_cost']+reserve
    markup = mu-m.mc0-base
    increase = markup-z['raw_raise']
    fee = wedge@m.mix-increase
    activity = (.5*m.other/m.shares*m.slopes*(z['raw_rate']**2-rate**2)
                -m.chi*hours/z['capacity'][:,None])
    for i,k in enumerate(ROUTES):
        z['q_'+k] = cap[:,i]*rate[:,i]+z['toll_'+k]
        z['feed_'+k] = eff[:,i]*m.shares[i]*(a[:,i]+hours[:,i])
        z['entry_'+k] = z['entry_'+k]+activity[:,i]
    z['activation'] = z['entry_sc']
    e = z['client']+z['earmarked']
    urgency = m.share*(z['delivered']-e)-m.loss*x[:,18]-slot
    hurry = np.where(urgency.real>0.,urgency,0.)
    saving = .5*m.u*(z['hurry']**2-hurry**2)
    discount = m.share*(z['U']-m.u*hurry)
    payment = fee*z['toll']+discount*e
    net = cost-saving
    price = z['bond_price']
    z['next_bonds'][:,1] += (payment-net)/price
    z['next_bonds'][:,2] -= payment/price
    z['next_bonds'][:,3] += net/price
    z['raw_bond_sum'] = z['raw_bond_sum']-net/price
    for field in ('line_expense','dispatch_cost','cq'):
        z[field] = z[field]+cost
    for field in ('delta_MC','dispatch_mc'):
        z[field] = z[field]+increase
    for field in ('dispatch_rent','delta_rent'):
        z[field] = z[field]+reserve/z['capacity']
    for field in ('fee','charge','seg_fee'):
        z[field] = z[field]+fee
    z['point_price'] = z['point_price']+m.tau*fee
    z['advance_price'] = z['advance_price']+m.tau*fee+discount
    z.update(extra=z['extra']-saving,U=m.u*hurry,hurry=hurry,window=slot,rush_gap=urgency,
             standby_cost=reserve,temporary=hours,wedge=wedge,availability=eff,raw_end=end,
             raw_use=use,raw_raise=markup,raw_dispatch=shift,raw_rate=rate,raw_cost=feed,
             settlement_error=np.zeros(n))
    return z


def control(m,v):
    levels = m.positive_anchor*(1.+v[:,:24])
    head = m.base[m.hslice]+v[:,24:]
    return levels,np.column_stack([head,-head.sum(1)])


def encode(m,y,h):
    return np.column_stack([y/m.positive_anchor-1.,h[:,:2]-m.base[m.hslice]])


def forward(m,f,x,z):
    nxt = m.successors(x,z)
    return nxt,f(nxt.reshape(-1,m.ns))


def equations(m,x,z,child,scaled=False):
    future = {k:u.reshape(len(x),16,*u.shape[1:]) for k,u in child.items()}
    return m.conditions(x,z,future,scaled).reshape(len(x),26)

def tangent_policy(m,f,degree=3):
    """Low-degree controls only for the Jacobian, never for final levels or expectations."""
    engine = f.adjusted.__globals__['jets']
    blocks = []
    for k in range(1,degree+1):
        blocks.append((engine.js.indices(k),np.vstack([m.real[k-1],m.hedges[k-1]])))

    class Predictor(type(f)):
        def evaluate(self,z,only_price=False):
            ans = 0.
            for powers,table in blocks:
                y = z[:,powers[:,0]]
                for j in range(1,powers.shape[1]):
                    y *= z[:,powers[:,j]]
                a = table[4:5] if only_price else table
                ans = ans + y@a.T
            return ans
    return Predictor(m,False)


def solve(m,f,guess,state,loss,window,start=None):
    """Implicit one-event policy with terminal G6. Eight paired states share collateral-slack controls."""
    from scipy.optimize import root
    x = np.atleast_2d(state)
    require(x.shape==(1,m.ns),'Single state')
    far = abs(x[0,18]-m.base[18])>m.c0.q*.05
    if start is None:
        start = encode(m,*f.adjusted(m.base[None])[:2])[0] if far else encode(m,*guess.adjusted(x)[:2])[0]
    history = []

    def evaluate(v,terminal):
        u = np.tile(x.astype(v.dtype),(len(v),1))
        z = recover(m,u,*control(m,v),loss,window)
        nxt,w = forward(m,terminal,u,z)
        return equations(m,u,z,w,True)

    def residual(v):
        value = evaluate(v[None],f)[0]
        history.append(float(np.max(abs(value))))
        return value

    def jac(v):
        # The exact G6 right-hand side is retained in every accepted/trial residual.
        step = 1.e-20
        return (evaluate(v+1j*step*np.eye(26),guess).imag/step).T

    answer = root(residual,start,jac=None if far else jac,method='hybr',
                  options=dict(xtol=1.e-10,maxfev=100,factor=100. if far else .25))
    return answer.x,dict(ok=bool(answer.success),code=int(answer.status),calls=answer.nfev,
                         jac=getattr(answer,'njev',0),peak=float(np.max(abs(answer.fun))),trace=history)
