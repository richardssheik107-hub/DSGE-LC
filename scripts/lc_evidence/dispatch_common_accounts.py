"""Independent one-stock buyer ledger for authorized common use on D.

The two sales invoices and the pickup clock are unchanged. Reconstruct physical
receipts from the plant, add surviving buyer inventory, then deduct closing
stock once. Only the caller checks transition, order and storage Euler rows.
"""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as old, live_worker_verify as worker
from .record import require


FILES = list(dict.fromkeys([*old.FILES, *worker.FILES, Path(__file__).resolve()]))
credit, peak = old.credit, old.peak
REPLACED = (*old.REPLACED, 'queue_shadow')

BUYER = ('buyer_open', 'buyer_stock', 'buyer_use', 'buyer_fee',
         'pool_use', 'pool_marginal_f', 'pool_marginal_l')


def _tree(t):
    core = t.core
    require((t.ns,t.nu) == (28,33) and (core.ns,core.nu) == (27,32)
            and core.m is t.m and t.pool.core is core and t.pool.alpha==1.
            and not core.extra and core.mode=='near' and core.m.npositive==24
            and core.m.loss==core.m.p.inventory_survival==.99,
            'One common buyer stock on the original full pooling core')
    return core


def _fee(p, stock):
    require(stock.ndim==1 and np.isrealobj(stock) and np.isfinite(stock).all()
            and (p.storage_linear,p.storage_quadratic)==(.02,.05),
            'One finite balance and the common warehouse fee')
    return (p.storage_linear+.5*p.storage_quadratic*stock)*stock


def capacity(m,x,z):
    """Buyer consumption ceiling at its own borrowing floor."""
    require(x.shape==(len(x),28) and z['buyer_stock'].shape==(len(x),),
            'Original state plus a single buyer balance')
    return old.capacity(m,x[:,:27],z)-_fee(m.p,z['buyer_stock'])


def detail(t,x,z):
    """Reconstruct both receipts, the common technology, titles and cash accounts."""
    core = _tree(t)
    n,m,p = len(x),core.m,core.m.p
    require(n>0 and x.shape==(n,28) and np.isrealobj(x) and np.isfinite(x).all()
            and min(m.qref,m.late)>0. and (p.alpha_s,p.alpha_c)==(.15,.10), 'Finite real common state')
    for key in BUYER:
        v = np.asarray(z.get(key))
        require(v.shape==(n,) and v.dtype.kind=='f' and np.isfinite(v).all(),
                'One finite common buyer value per node for '+key)
    state,J,B = x[:,:27],x[:,27],z['buyer_stock']
    base = old.detail(core,state,z)
    errors = dict(base['errors'])
    a = p.inventory_survival
    # Rebuild the gate from the two old order cohorts and the seller's own ledger.
    past = (x[:,19]-(1.-m.late)*x[:,5])/m.late
    prior = m.pickup_r*past
    held = m.pickup_r*x[:,5]
    picked = (1.-m.late-m.pickup_r)*x[:,5]+(m.late+a*m.pickup_r)*past
    reserve0 = m.e*x[:,19]/a
    reserve = m.e*((1.-m.late)*z['c']+m.late*x[:,5])/a
    fresh = (1.-m.e)*x[:,19]
    plant0 = x[:,18]+reserve0+prior
    plant1 = z['inv']+reserve+held
    f = z['q']+a*x[:,18]-z['inv']-fresh-reserve
    excess = np.maximum(f-m.c0.flexible,0.)
    price = z['spot']+m.flex_k*excess

    use = a*J+f+picked-B
    revenue = z['pb']*z['yb']
    require(min(f.min(),picked.min(),use.min(),revenue.min(),price.min(),z['pool_use'].min(),
                z['buyer_use'].min(),z['pool_marginal_f'].min(),z['pool_marginal_l'].min())>0.,
            'Interior receipts, common use and marginal values')
    r = p.alpha_s+p.alpha_c
    mu = r*revenue/use
    # Allocate total use in the output-maximizing shares, independently of origin.
    scale = (p.alpha_s*use/r)**p.alpha_s*(p.alpha_c*use/r)**p.alpha_c
    fee = _fee(p,B)
    revised = {
        'tech':z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*scale,
        'flex':price*use-r*revenue,
        'E33.budget_D':errors['E33.budget_D']+fee,
        'bond_ledger':errors['bond_ledger']+fee,
        'E38.final_resources_redundant_audit':errors['E38.final_resources_redundant_audit']-fee,
        'queue_shadow':z['queue_shadow']-z['shadow_due']-p.beta*a*m.pickup_r/m.late*mu,
    }
    require(tuple(revised)==REPLACED and set(revised)<=errors.keys(),
            'Only the common use, cash and shadow coordinates replace old rows')
    errors.update(revised)
    bill = p.storage_linear*held+.5*m.flex_k*excess**2
    invoice = z['spot']*f+fresh*z['point_price']+reserve*z['advance_price']
    adjust = .5*p.adjustment_c*(z['c']-x[:,5])**2
    receivable = x[:,13]+x[:,15]*(z['spot']-x[:,16])+revenue
    remaining = receivable-invoice-z['w']*z['nd']-adjust-bill-fee
    controls = z['next_bonds'][:,2]
    extra = dict(
        buyer_fee=z['buyer_fee']-fee,
        buyer_receipts_flex=z['ds']-f,buyer_receipts_contract=z['picked']-picked,
        buyer_dispatch_bill=z['dispatch_bill']-bill,
        buyer_open=z['buyer_open']-J,buyer_use=z['buyer_use']-use,
        pool_use=z['pool_use']-use,pool_gate=z['pool_use']-z['gate_out']-a*J+B,
        buyer_floor=np.minimum(np.minimum(J,B),0.),
        buyer_floor_scaled=np.minimum(np.minimum(J,B),0.)/m.qref,
        pool_marginal_f=z['pool_marginal_f']-mu,pool_marginal_l=z['pool_marginal_l']-mu,
        pool_price=price-mu,pool_elasticity=z['buyer_use']*z['pool_marginal_f']-r*revenue,
        buyer_direct_budget=remaining-z['consumption'][:,2]-z['bond_price']*controls,
        buyer_cash_cap=capacity(m,x,z)-remaining+z['bond_price']*p.debt_floors[2],
        buyer_balance=a*J+z['gate_out']-z['buyer_use']-B,
        joint_material=a*(plant0+J)+z['q']-plant1-B-z['buyer_use'],
        seller_free=a*x[:,18]+z['q']-z['batch_new']-z['ds']-z['inv'],
        seller_owned=z['plant_stock']-z['held']-z['client']-z['inv']-(1.-m.tau)*reserve,
        customer_held=z['plant_stock']-z['inv']-z['earmarked']-m.tau*reserve-held,
    )
    strict = dict(base['dispatch_margins'],buyer_use=use,pool_use=z['pool_use'],
                  pool_marginal_f=z['pool_marginal_f'],pool_marginal_l=z['pool_marginal_l'])
    require(not errors.keys() & extra.keys(),'Separate seller, buyer and title errors')
    errors.update(extra)
    require(all(y.shape==(n,) and np.isfinite(y).all() for y in errors.values()),
            'Finite signed scalar residuals for every node')
    acc = np.maximum.reduce([np.abs(y) for y in errors.values()])
    return dict(base,errors=errors,acc=acc,dispatch_margins=strict)


def controls(t,x,v):
    """Match #772 outputs including signed collateral and the independent cash path."""
    core = _tree(t)
    m = core.m
    require(x.shape==(len(x),28) and v.shape==(len(x),33) and len(x)>0
            and all(np.isrealobj(y) and np.isfinite(y).all() for y in (x,v)),
            'Real buyer and seller controls on all supplied signs')
    state = x[:,:27]
    h = np.column_stack([v[:,24:26],-v[:,24:26].sum(1)])
    z = t.allocation(x,v)
    ledger = detail(t,x,z)
    margins = dict(ledger['margins'])
    signed,I,room = (margins.pop(k) for k in ('urgency','inv','debt_D'))
    limit = capacity(m,x,z)
    B = v[:,32]*m.qref
    charges = old._terms(m,state,z)[-1]+_fee(m.p,B)
    errors,margin,wealth,pay = credit.risk.cash(core,state,dict(z,ac=z['ac']+charges))
    r = z['hurry']
    early = m.e*((1.-m.late)*z['c']+m.late*x[:,5])/m.p.inventory_survival
    errors.update(
        volume=peak(np.maximum(abs(h)-core.volume,0.)),
        debt_floor=peak(np.minimum(room,0.),room-credit.slack(m,z)),
        debt_inherited=peak(np.minimum(x[:,11:14]-np.asarray(m.p.debt_floors),0.)),
        credit_cash=peak(limit-z['consumption'][:,2]-z['bond_price']*room),
        ledger=peak(ledger['acc']),position_columns=peak(z['h']-h),
        capacity=peak(np.minimum(z['space'],z['mult']),z['space']*z['mult'],
                      z['mult']-v[:,26:32]*m.c0.spot),
        gross=peak(I+m.qref-m.positive_anchor[17]*np.exp(v[:,17])),
        protected=peak(z['physical']-I-early,z['client']+z['earmarked']-early),
        urgency=peak(signed-credit.base.urgency(m,state,z)),
        rush=peak(r-np.maximum(signed,0.),np.minimum(r,r-signed),r*(r-signed),z['U']-m.u*r),
        no_charge=peak(np.where(signed<=0.,r,0.),np.where(signed<=0.,z['U'],0.)),
        shadow_control=peak(z['shadow_due']+m.pref-m.positive_anchor[18]*np.exp(v[:,18])),
        buyer_control=peak(z['buyer_stock']-B,z['buyer_stock']/m.qref-v[:,32],
                           np.minimum(B,0.),np.minimum(v[:,32],0.)))
    low = dict(collateral=float(margin.min()),wealth=float(wealth.min()),
               strict=float(np.minimum.reduce(list(margins.values())).min()),
               consumption_cap=float(limit.min()),
               dispatch_strict=float(np.minimum.reduce(list(ledger['dispatch_margins'].values())).min()))
    return z,errors,low,pay,margin,signed


def update_strict(t,x,z,low):
    """Check the worker leaf with the original untightened floor margin."""
    return worker.update_strict(_tree(t),x[:,:27],z,low)
