"""Independent leaf checks for the dispatch settlement and physical accounts."""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as accounts, live_combined_verify as combined
from .record import require


credit, production = combined.credit, combined.production
peak = combined.peak
FILES = list(dict.fromkeys([*combined.FILES, *accounts.FILES, Path(__file__).resolve()]))


def _static(m, x, y, submitted, ledger):
    """Rebuild the three static rows without the old fixed-receipt technology."""
    p = m.p
    q, w, spot, bond = y[:, 0], y[:, 3], y[:, 4], y[:, 6]
    last_order, due = x[:, 5], x[:, 19]
    old_order = (due-(1.-m.late)*last_order)/m.late
    picked = due-m.pickup_r*last_order+p.inventory_survival*m.pickup_r*old_order
    prepared = m.e*((1.-m.late)*y[:, 2]+m.late*last_order)/p.inventory_survival
    ds = q+p.inventory_survival*x[:,18]-(y[:,17]-m.qref)-prepared-(1.-m.e)*due
    flex_price = spot+m.flex_k*np.maximum(ds-m.c0.flexible, 0.)
    require(min(picked.min(), ds.min(), w.min(), bond.min(), flex_price.min()) > 0.,
            'Positive independently dated production and price arguments')
    turnover = flex_price*ds/p.alpha_s
    nd = p.labor_share*turnover/w
    yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*ds**p.alpha_s*picked**p.alpha_c
    pb = turnover/yb
    p0 = w/p.a0
    omega = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:,0]))
    output = yb*pb**p.epsilon/omega
    y0 = output*(1.-omega)*p0**(-p.epsilon)
    labor = nd+y0/p.a0+q/p.al
    index = (1.-omega)*p0**(1.-p.epsilon)+omega*pb**(1.-p.epsilon)-1.
    supply = w-p.labor_weight*labor**p.labor_elasticity_power*y[:,7]**p.gamma[0]
    # The independent E38 row subtracts the entire dated resource bill from
    # submitted output. Recover its uses, then price independent production.
    uses = submitted['output']-ledger['errors']['E38.final_resources_redundant_audit']
    bonds = (p0*y0+turnover-uses)/bond
    return np.column_stack((index,supply,bonds)), peak(output-uses,submitted['output']-output)


def leaf(t, x, v, z):
    """Retain the original terminal policy and audit the new flow ledger."""
    m = t.m
    require(t.closure == 'worker' and m.npositive == 24 and t.nu == 32
            and np.array_equal(t.fixed,np.delete(np.arange(26),[3,4,7]))
            and 3+list(t.fixed).index(9) == 9, 'Worker control order')
    require(x.shape == (len(v),27) and v.shape == (len(x),32) and len(x) > 0
            and all(np.isrealobj(u) and np.isfinite(u).all() for u in (x,v)),
            'Finite real terminal controls')
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    h = production.target(t,x,y[:,4])
    q = y[:,0]
    target_q = m.positive_anchor[0]*np.exp(h[:,0])
    target_a = m.positive_anchor[19:22]*np.exp(h[:,19:22])
    actual = production.marginal(m,x,y,q,y[:,19:22],dual)
    goal = production.marginal(m,x,y,target_q,target_a,np.zeros_like(dual))
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+curvature*q)-(goal['mc']+goal['credit']+curvature*target_q)
    aerr = actual['entry']-goal['entry']
    desired = np.column_stack((h,np.broadcast_to(t.h[:2],(len(x),2))))
    delta = v[:,:26]-desired
    delta[:,0] = qerr/m.c0.spot
    delta[:,19:22] = aerr/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,h[:,9],accounts.capacity(m,x,z))
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = credit.stock.projected(h[:,17],m.positive_anchor[17],m.qref)

    raw = t.residual(x,v,scaled=False)
    scaled = t.residual(x,v,scaled=True)
    ledger = accounts.detail(t,x,z)
    clear,resource = _static(m,x,y,z,ledger)
    units = np.array([1.,m.c0.wage,m.c0.output])
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    cells = np.minimum(actual['gap']/slots,dual/m.c0.spot)
    fixed = delta[:,t.fixed]
    reported = np.column_stack((clear,fixed,cells))
    normalized = reported.copy()
    normalized[:,:3] /= units
    errors.update(leaf_inventory=credit.stock.validity(z['inv'],gap),
                  leaf_target=peak(z['inv']-inv,v[:,17]-np.maximum(h[:,17],edge)),
                  leaf_holdings=peak(z['h']-t.h),leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:,9]-delta[:,9],scaled[:,9]-delta[:,9]),
                  leaf_raw=peak(raw,reported),leaf_scaled=peak(scaled,normalized),
                  leaf_match=peak(raw-reported,scaled-normalized),
                  leaf_quantity=peak(qerr),leaf_quantity_scaled=peak(delta[:,0]),
                  leaf_activity=peak(aerr),leaf_activity_scaled=peak(delta[:,19:22]),
                  leaf_balance=peak(actual['bill'],goal['bill']),
                  leaf_fee=peak(z['fee']-actual['gross'],z['fee']-m.share*z['U']-actual['net']),
                  leaf_cells=credit.stock.validity(actual['gap'],dual),
                  leaf_resources=peak(resource,clear[:,2],ledger['acc']))
    return errors
