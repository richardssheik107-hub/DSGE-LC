"""Independent dispatch ledger. Use the old invoice calendar and the actual pickup gate.

The worker and downstream borrowing regimes are selected by the tree verifier.
This module keeps the old credit-controls return signature and never edits a tree.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import live_cap_book as book, live_credit_verify as credit
from .record import require

FILES = list(dict.fromkeys([*credit.FILES,*book.FILES,Path(__file__).resolve()]))
peak = credit.peak
REPLACED = ('tech','flex','E33.budget_D','bond_ledger','E38.final_resources_redundant_audit')


def _terms(m,x,z):
    """Invert the two dated lots, without using submitted gate flows or charges."""
    p,r,k = m.p,m.pickup_r,m.flex_k
    a,l = p.inventory_survival,m.late
    require(0.<l<1. and 0.<a<=1. and 0.<=m.e<=1. and 0.<=r<=m.e*(1.-l)
            and np.isfinite(k) and k>=0. and p.storage_linear>=0. and m.c0.flexible>0.,
            'Two contract dates, positive survival and feasible first-lot deferral')
    c1,L = x[:,5],x[:,19]
    c2 = (L-(1.-l)*c1)/l
    # Direct cohort arithmetic. Only last month's first lot can be held now.
    picked = (1.-l-r)*c1+(l+a*r)*c2
    held,old = r*c1,r*c2
    excess = np.maximum(z['ds']-m.c0.flexible,0.)
    price = z['spot']+k*excess
    bill = p.storage_linear*held+.5*k*excess**2
    return c2,picked,held,old,price,bill


def capacity(m,x,z):
    """D consumption at the original borrowing floor, with no second pickup invoice."""
    bill = _terms(m,x,z)[-1]
    return credit.capacity(m,x,z)-bill


def detail(t,x,z):
    """Retain every old cell, fee and settlement check except the five named rows."""
    m,p = t.m,t.m.p
    require(not t.extra and x.shape==(len(x),27),'Original dispatch state layout')
    c2,picked,held,old,price,bill = _terms(m,x,z)
    for name in ('held','held_old','picked','plant_stock','gate_out','flex_price',
                 'dispatch_bill','queue_shadow','shadow_due'):
        values = np.asarray(z[name])
        require(values.shape==(len(x),) and np.isrealobj(values) and np.isfinite(values).all(),
                'One finite real dispatch value per node')
    # Some recoveries omit this legacy field. It is the booked shipment, never
    # the physical gate. If supplied it still has to satisfy the original row.
    legacy = dict(z)
    legacy.setdefault('physical_delivery',z['ds']+x[:,19])
    d = book.detail(t,x,legacy)
    errors = dict(d['errors'])
    require(set(REPLACED)<=errors.keys(),'Original plant ledger rows')
    require(min(z['nd'].min(),z['ds'].min(),picked.min(),z['pb'].min(),z['w'].min())>0.,
            'Positive technology and marginal-value arguments')
    # Old cash rows are uses less income; the aggregate resources row is supply less use.
    corrected = {
        'tech':z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
               z['ds']**p.alpha_s*picked**p.alpha_c,
        'flex':price*z['ds']-p.alpha_s*z['pb']*z['yb'],
        'E33.budget_D':errors['E33.budget_D']+bill,
        'bond_ledger':errors['bond_ledger']+bill,
        'E38.final_resources_redundant_audit':errors['E38.final_resources_redundant_audit']-bill,
    }
    require(tuple(corrected)==REPLACED,'Only the named dispatch rows may replace old entries')
    errors.update(corrected)
    a,l = p.inventory_survival,m.late
    c1,L = x[:,5],x[:,19]
    due_next = (1.-l)*z['c']+l*c1
    stock_old = x[:,18]+m.e*L/a+old
    stock_new = z['inv']+m.e*due_next/a+held
    backlog_old = c1+l*c2+old
    backlog_new = z['c']+l*c1+held
    value = p.alpha_c*z['pb']*z['yb']/picked
    omega = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:,0]))
    # Pickup redistributes the first and second physical receipts. Include
    # storage losses in both the warehouse and outstanding-order identities.
    extra = dict(
        held=z['held']-held,held_old=z['held_old']-old,picked=z['picked']-picked,
        pickup_timing=z['picked']+z['held']-L-a*z['held_old'],
        pickup_bounds=np.maximum.reduce([np.zeros(len(x)),-z['held'],-z['held_old'],
            z['held']-m.e*(1.-l)*c1,z['held_old']-m.e*(1.-l)*c2]),
        flex_price=z['flex_price']-price,dispatch_bill=z['dispatch_bill']-bill,
        plant_stock=z['plant_stock']-stock_new,
        plant_titles=z['plant_stock']-z['physical']-z['held'],
        gate_out=z['gate_out']-z['ds']-picked,
        gate_balance=z['q']+a*stock_old-z['gate_out']-z['plant_stock'],
        order_balance=backlog_old+z['c']-z['picked']-(1.-a)*old-backlog_new,
        queue_shadow=z['queue_shadow']-z['shadow_due']-p.beta*a*m.pickup_r/l*value,
        demand_weight=z['omega']-omega,base_price=z['p0']-z['w']/p.a0,
        demand_b=z['yb']-omega*z['pb']**(-p.epsilon)*z['output'],
        demand_0=z['y0']-(1.-omega)*(z['w']/p.a0)**(-p.epsilon)*z['output'],
        labor_0=z['n0']-z['y0']/p.a0,labor_total=z['nw']-z['nd']-z['n0']-z['q']/p.al)
    require(not errors.keys() & extra.keys(),'Distinct old and new ledger rows')
    errors.update(extra)
    acc = np.maximum.reduce([np.abs(v) for v in errors.values()])
    # Keep these separate so the #422 W-only strict-margin adjustment can
    # recover the exact old minimum. Zero held stock and a zero bill are valid.
    dispatch_margins = dict(order_lag_one=c1,order_lag_two=c2,picked=z['picked'],
                            gate_out=z['gate_out'],plant_stock=z['plant_stock'],
                            flex_price=z['flex_price'])
    strict = np.minimum.reduce(list(dispatch_margins.values()))
    require(np.isfinite(acc).all() and np.isfinite(strict).all(),'Finite dispatch ledger')
    return dict(d,errors=errors,acc=acc,dispatch_margins=dispatch_margins)


def controls(t,x,v):
    """The six #413 outputs. Check all supplied rows without collapsing sign pairs."""
    m = t.m
    require(t.mode in ('near','free') and not t.extra and m.npositive==24 and
            v.shape==(len(x),32) and np.isrealobj(v) and np.isfinite(v).all(),
            'Full real dispatch controls')
    h = np.column_stack([v[:,24:26],-v[:,24:26].sum(1)])
    z = t.allocation(x,v)
    ledger = detail(t,x,z)
    margins = dict(ledger['margins'])
    signed,i,room = (margins.pop(k) for k in ('urgency','inv','debt_D'))
    limit = capacity(m,x,z)
    context = t if t.mode=='near' else SimpleNamespace(m=m,extra=False,volume=np.inf)
    # The second cash proof reads the same real charge through an expense
    # subtotal. No change to the submitted order adjustment or the seller's invoice.
    charges = _terms(m,x,z)[-1]
    errors,margin,wealth,pay = credit.risk.cash(context,x,dict(z,ac=z['ac']+charges))
    if t.mode=='near':
        errors['volume'] = peak(np.maximum(abs(h)-t.volume,0.))
    else:
        del errors['old_limit']
    r = z['hurry']
    early = m.e*((1.-m.late)*z['c']+m.late*x[:,5])/m.p.inventory_survival
    errors.update(
        debt_floor=peak(np.minimum(room,0.),room-credit.slack(m,z)),
        debt_inherited=peak(np.minimum(x[:,11:14]-np.asarray(m.p.debt_floors),0.)),
        credit_cash=peak(limit-z['consumption'][:,2]-z['bond_price']*room),
        ledger=peak(ledger['acc']),position_columns=peak(z['h']-h),
        capacity=peak(np.minimum(z['space'],z['mult']),z['space']*z['mult'],
                      z['mult']-v[:,-6:]*m.c0.spot),
        gross=peak(i+m.qref-m.positive_anchor[17]*np.exp(v[:,17])),
        protected=peak(z['physical']-i-early,z['client']+z['earmarked']-early),
        urgency=peak(signed-credit.base.urgency(m,x,z)),
        rush=peak(r-np.maximum(signed,0.),np.minimum(r,r-signed),r*(r-signed),z['U']-m.u*r),
        no_charge=peak(np.where(signed<=0.,r,0.),np.where(signed<=0.,z['U'],0.)),
        shadow_control=peak(z['shadow_due']+m.pref-m.positive_anchor[18]*np.exp(v[:,18])))
    low = dict(collateral=float(margin.min()),wealth=float(wealth.min()),
               strict=float(np.minimum.reduce(list(margins.values())).min()),
               consumption_cap=float(limit.min()),
               dispatch_strict=float(np.minimum.reduce(list(ledger['dispatch_margins'].values())).min()))
    return z,errors,low,pay,margin,signed
