"""#409. Physical, resource and envelope checks for priced own ore.

No solution, reallocation or recovery call. The old ledger checks the unchanged
fields, including feed conservation and all six capacity complementarity pairs.
Amounts below use self-operated output, never embedded customer material.
"""
from pathlib import Path

import numpy as np

from . import live_cap_book as base
from .record import require


FILES = [*base.FILES, Path(__file__).resolve()]
ROUTES = base.ROUTES


def production(m, x, z, wedge):
    """Rebuild levels and derivatives from route quantities and factor prices."""
    p = m.p
    a, gross, toll = (np.column_stack([z[name+'_'+k] for k in ROUTES])
                      for name in ('a', 'q', 'toll'))
    own = gross-toll
    K = x[:, 6]+x[:, 9:11]@p.ramp_weights
    lam, psi = np.split(z['mult'], 2, axis=1)
    q, t = z['q'], z['toll']
    r0 = m.c0.q/m.A
    mu = p.alpha_q*r0**m.b
    intercept = mu*r0/(1.+m.b)
    sk = mu*m.b/r0
    reserved = m.ded*m.mix
    slots, service = a*m.other, a*reserved
    rate, rate_t = own/slots, toll/service
    material = p.m_bar*np.exp(x[:, 1])
    extra = np.einsum('ij,ij->i', own, wedge)
    raw = x[:, 25:27]+z['raw_buy']-own[:, :2]/m.feed0
    arrival = .5*((m.kR*(z['raw_buy']-1.)**2 + m.kB*raw**2)@m.feed0)
    shadow = np.column_stack([m.kR*(z['raw_buy']-1.), np.zeros(len(x))])
    # Solve the scalar equality of own marginal costs independently of the
    # submitted allocation. The unpriced benchmark holds Q,T and a fixed.
    h = slots/m.slopes
    normal = (q-t-r0*slots.sum(1))/h.sum(1)
    raised = ((wedge+lam+shadow)*h).sum(1)/h.sum(1)
    common = mu+normal+raised
    benchmark = r0+normal[:, None]/m.slopes
    dispatch = .5*(slots*m.slopes*(rate-benchmark)**2).sum(1)
    own_mc = mu+m.slopes*(rate-r0)+lam+shadow+wedge
    toll_mc = mu+sk*(rate_t-r0)+psi
    differential = toll_mc@m.mix-common

    def variable(u, slopes):
        return intercept+mu*(u-r0)+.5*slopes*(u-r0)**2

    def partial(u, slopes):
        # d[slot * f(y/slot)]/d(slot) holding y fixed. Unit input
        # expenses have no direct derivative with respect to slot size.
        return intercept-mu*r0+.5*slopes*(r0**2-u**2)

    operating = m.cscale*(a/K[:, None])**(m.eta-1.)
    da = a-x[:, 20:23]
    running = a*operating/m.eta+.5*m.chi*da**2/K[:, None]
    bill = (slots*variable(rate,m.slopes)+service*variable(rate_t,sk)).sum(1)
    line = bill+running@m.shares+arrival+extra
    entry = operating+m.chi*da/K[:,None]+(
        m.other*(partial(rate,m.slopes)-m.usable*lam)
        + reserved*(partial(rate_t,sk)-m.usable*psi))/m.shares
    base_mc = p.alpha_q*(q/a[:,0])**m.b
    return dict(extra=extra, material=material, own_mc=own_mc, common=common, seg_fee=differential,
                entry=entry, raw_raise=raised, raw_dispatch=dispatch, raw_cost=arrival,
                line_expense=line, cq=material*q+line+.5*p.adjustment_q*(q-x[:,4])**2,
                dispatch_cost=line-running[:,0]-q*base_mc/(1.+m.b),
                dispatch_mc=common-base_mc, delta_MC=common-p.alpha_q*(q/K)**p.nu_q)


def detail(tree, x, z, wedge):
    """Drop-in node diagnostics for case 6. Accept absent ore_extra only at zero wedge."""
    w = np.asarray(wedge)
    require(not tree.extra and getattr(tree,'id',6)==6 and x.shape==(len(x),27)
            and w.shape==(len(x),3) and np.isrealobj(w) and np.isfinite(w).all()
            and (w[:,2]==0.).all(), 'Case 6 own-only ore expenses with salt unchanged')
    require(('ore_extra' in z and np.shape(z['ore_extra'])==(len(x),))
            or ('ore_extra' not in z and not w.any()), 'Missing or malformed ore expense')
    out = base.detail(tree,x,z)
    err, margin = out['errors'], out['margins']
    m = tree.m
    p = m.p
    d = production(m,x,z,w)
    extra = d['extra']
    err['ledger_ore_extra'] = z.get('ore_extra',0.)-extra
    # The salt line has zero wedge. Its own marginal condition in the
    # original ledger is an independent reference for the common price.
    err['raw_cost_equal'] = d['own_mc'][:,2]-d['common']
    err['ore_resource_shift'] = d['cq']-(z['cq']-err['ledger_cq'])-extra
    for j,k in enumerate(ROUTES):
        err['marginal_'+k] = d['own_mc'][:,j]-d['common']
        err['entry_'+k] = z['entry_'+k]-d['entry'][:,j]
        margin['material_'+k] = d['material']+w[:,j]
    err['ledger_activation'] = z['activation']-d['entry'][:,0]
    for k in ('raw_raise','raw_dispatch','raw_cost','line_expense','cq',
              'dispatch_mc','dispatch_cost','delta_MC','seg_fee'):
        err['ledger_'+k] = z[k]-d[k]

    def expected(k):
        return z[k]-err['ledger_'+k]

    # The processing fee reprices the forgone own output. The customer's
    # material is still paid at the common component of the material price.
    price = z['spot']
    charge = d['seg_fee']+m.xi*(z['toll']-m.theta*z['q'])
    fee = price-.5*d['material']+charge
    point = price+m.tau*charge
    advance = point-m.share*expected('U')+p.storage_linear
    for key, value in dict(charge=charge,fee=fee,point_price=point,advance_price=advance).items():
        err['ledger_'+key] = z[key]-value
    margin['net_fee'] = fee-m.share*expected('U')
    fresh = (1.-m.e)*x[:,19]
    early = m.e*expected('due_next')/p.inventory_survival
    custody = p.storage_linear*early
    receipt = price*z['ds']+point*fresh+advance*early
    direct = price*(z['ds']+(1.-m.tau)*(fresh+early))+fee*m.tau*(fresh+early)
    direct += .5*d['material']*z['toll']-m.share*expected('U')*early
    err['invoice'] = direct+custody-receipt
    costs = d['cq']+expected('cj')+expected('storage')+expected('adjustment')+expected('extra')
    # Long positions earn the change from last period's agreed price.
    payoff = (price-x[:,16])[:,None]*x[:,14:16]
    cash = z['consumption']+z['bond_price'][:,None]*z['next_bonds']
    cash = cash-np.c_[x[:,11:14], -x[:,11:14].sum(1)]
    cash[:,0] -= z['w']*z['nw']
    cash[:,1] += costs+z['w']*z['q']/p.al-direct-payoff[:,0]
    cash[:,2] += z['w']*z['nd']+receipt+expected('ac')-z['pb']*z['yb']-payoff[:,1]
    cash[:,3] += payoff.sum(1)
    for j,k in enumerate('WIDF'):
        err['E33.budget_'+k] = cash[:,j]
    err['bond_ledger'] = z['raw_bond_sum']*z['bond_price']+cash.sum(1)
    err['E38.final_resources_redundant_audit'] = (z['output']-z['consumption'].sum(1)
                                                 -costs-expected('ac')-custody)
    out['acc'] = np.maximum.reduce([abs(v) for v in err.values()])
    out['floor'] = np.minimum.reduce(list(margin.values()))
    require(np.isfinite(out['acc']).all() and np.isfinite(out['floor']).all(), 'Finite physical ledger')
    return out
