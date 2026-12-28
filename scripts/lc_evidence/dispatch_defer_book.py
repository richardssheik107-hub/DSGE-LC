"""#658. Independent physical and financial ledger for one-period contract deferral."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_accounts as original
from .record import require


FILES = [*original.FILES, Path(__file__).resolve()]
book, credit, peak = original.book, original.credit, original.peak
EXCLUDED = ('urgency', 'inv', 'debt_D')
NODE_FIELDS = ('due', 'held', 'held_old', 'picked', 'plant_stock', 'gate_out',
               'flex_price', 'dispatch_bill', 'queue_shadow', 'shadow_due')


def _amount(value, n):
    a = np.asarray(value)
    require(a.shape in ((),(n,)) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real deferral tonnes at each node')
    return np.broadcast_to(a,(n,))


def audit(t, x, z):
    """Return absolute residual peaks and strictly positive economic margins.

    The original cash, bond and resource keys retain their definitions.
    Ledger covers the independently rebuilt plant and invoice rows. The
    defer_* keys identify the supplemental quantity, price and credit tests.
    Physical bounds that permit equality are tested as maximum violations.
    """
    x = np.asarray(x)
    require(x.ndim == 2 and x.shape[1:] == (27,) and len(x) and x.dtype.kind in 'fiu'
            and np.isfinite(x).all() and not t.extra and t.mode in ('near','free'),
            'Real common #605 opening states')
    m,p = t.m,t.m.p
    a,l,e,tau = p.inventory_survival,m.late,m.e,m.tau
    require(0. <= e < 1. and 0. <= tau <= 1., 'Positive fraction of unmade contract goods')
    for key in NODE_FIELDS:
        values = np.asarray(z[key])
        require(values.shape == (len(x),) and values.dtype.kind in 'fiu'
                and np.isfinite(values).all(), 'One finite real value per node for '+key)
    current = _amount(z['defer'],len(x))
    backlog = _amount(z['backlog'],len(x))
    shifted = backlog-current
    c1,due = x[:,5],x[:,19]
    c2,undelayed,held,held_old,flex_price,receiving_bill = original._terms(m,x,z)
    picked = undelayed+shifted
    fresh = (1.-e)*due+shifted
    due_next = (1.-l)*z['c']+l*c1
    prepared = e*due_next/a
    batch = fresh+prepared
    plant_old = x[:,18]+e*due/a+held_old
    plant_new = z['inv']+prepared+held
    outstanding_old = due+l*c1+held_old+backlog
    outstanding_new = z['c']+l*c1+held+current
    require(min(picked.min(),z['ds'].min(),z['nd'].min(),z['pb'].min(),z['w'].min())>0.,
            'Positive independently dated input and price arguments')

    # The old plant audit reads (1-e)*L from x19 when it rebuilds newly
    # manufactured, invoiced tonnes. The proxy is never used for cohorts,
    # opening custody, payoff states or the actual plant-gate identity.
    proxy = x.astype(np.result_type(x,shifted,float),copy=True)
    proxy[:,19] = fresh/(1.-e)
    ledger_view = dict(z,due=proxy[:,19],physical_delivery=z['ds']+proxy[:,19])
    ledger = book.detail(t,proxy,ledger_view)
    errors = dict(ledger['errors'])
    require(set(original.REPLACED)<=errors.keys(), 'Original invoice and production rows')
    turnover = z['pb']*z['yb']
    errors.update(tech=z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
                  z['ds']**p.alpha_s*picked**p.alpha_c,
                  flex=flex_price*z['ds']-p.alpha_s*turnover)
    errors['E33.budget_D'] = errors['E33.budget_D']+receiving_bill
    errors['bond_ledger'] = errors['bond_ledger']+receiving_bill
    errors['E38.final_resources_redundant_audit'] = (
        errors['E38.final_resources_redundant_audit']-receiving_bill)
    context = t if t.mode=='near' else SimpleNamespace(m=m,extra=False,volume=np.inf)
    maxima,collateral,wealth,_ = credit.risk.cash(context,proxy,dict(z,ac=z['ac']+receiving_bill))
    maxima = dict(maxima)
    if t.mode=='near':
        maxima['volume'] = peak(np.maximum(abs(z['h'])-t.volume,0.))
    else:
        del maxima['old_limit']
    capacity = credit.capacity(m,proxy,z)-receiving_bill
    slack = credit.slack(m,z)
    margins = dict(ledger['margins'])
    _,_,room = (margins.pop(k) for k in EXCLUDED)
    bound = (1.-e)*(1.-l)
    omega = 1./(1.+(1.-p.omega_bar)/p.omega_bar*np.exp(-x[:,0]))
    maxima.update(
        ledger=peak(*errors.values()),
        defer_due=peak(z['due']-due,z['due_next']-due_next),
        defer_bounds=peak(np.maximum(-current,0.),np.maximum(-backlog,0.),
                        np.maximum(current-bound*c1,0.),np.maximum(backlog-bound*c2,0.),
                        np.maximum(-z['inv'],0.)),
        defer_batch=peak(z['batch_new']-batch,z['toll']-tau*batch,z['committed_own']-(1.-tau)*batch,
                        z['own']-(z['q']-tau*batch),z['unassigned']-(z['q']-batch),
                        z['ds']-(z['q']+a*x[:,18]-z['inv']-batch)),
        defer_pickup=peak(z['picked']-picked,z['held']-held,z['held_old']-held_old,
                         z['picked']+z['held']-due-a*z['held_old']-shifted),
        defer_custody=peak(z['earmarked']-(1.-tau)*prepared,z['client']-tau*prepared,
                          z['physical']-z['inv']-prepared,z['plant_stock']-plant_new,
                          z['plant_stock']-z['physical']-z['held']),
        defer_gate=peak(z['gate_out']-z['ds']-picked,z['q']+a*plant_old-z['gate_out']-z['plant_stock']),
        defer_orders=peak(outstanding_old+z['c']-z['picked']-(1.-a)*held_old-outstanding_new),
        defer_prices=peak(z['flex_price']-flex_price,z['dispatch_bill']-receiving_bill),
        defer_shadow=peak(z['queue_shadow']-z['shadow_due']-p.beta*a*m.pickup_r/l*p.alpha_c*turnover/picked),
        defer_demand=peak(z['omega']-omega,z['p0']-z['w']/p.a0,
                          z['yb']-omega*z['pb']**(-p.epsilon)*z['output'],
                          z['y0']-(1.-omega)*z['p0']**(-p.epsilon)*z['output'],
                          z['n0']-z['y0']/p.a0,z['nw']-z['nd']-z['n0']-z['q']/p.al),
        defer_credit=peak(np.minimum(slack,0.),room-slack,
                          np.minimum(x[:,11:14]-np.asarray(p.debt_floors),0.),
                          capacity-z['consumption'][:,2]-z['bond_price']*slack),
    )
    minima = dict(collateral=float(collateral.min()),wealth=float(wealth.min()),
                  strict=float(np.minimum.reduce(list(margins.values())).min()),
                  consumption_cap=float(capacity.min()),
                  dispatch_strict=float(min(k.min() for k in (c1,c2,picked,plant_new,flex_price,z['gate_out']))))
    require(all(np.isfinite(v) for v in (*maxima.values(),*minima.values())), 'Finite deferral ledger')
    return {k:float(v) for k,v in maxima.items()},minima
