"""Independent no-transfer ledger for two buyer stocks on the frozen D core.

Only receipts are invoiced. Both buyer uses are reconstructed from quantities.
The joint fee is charged once on total ending stock. Values below are in the
original units. The caller audits order dynamics, propagation and inventory KKT.
"""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as old, live_worker_verify as worker
from .record import require


FILES = list(dict.fromkeys([*old.FILES, *worker.FILES, Path(__file__).resolve()]))
credit, peak = old.credit, old.peak
REPLACED = (*old.REPLACED, 'queue_shadow')
BUYER = ('buyer_open', 'buyer_stock', 'buyer_use', 'buyer_value', 'buyer_fee')
SOURCES = ('flex', 'contract')


def _tree(t):
    tree = t.core
    require((t.ns,t.nu) == (29,34) and (tree.ns,tree.nu) == (27,32)
            and not tree.extra and tree.mode == 'near' and tree.m.npositive == 24
            and getattr(t,'m',tree.m) is tree.m
            and tree.m.loss == tree.m.p.inventory_survival == .99,
            'Two buyer stocks on the installed D core')
    return tree


def _fee(p, stock):
    """One common warehouse. The quadratic term includes the cross product."""
    require(stock.ndim == 2 and stock.shape[1] == 2
            and p.storage_linear >= 0. and p.storage_quadratic >= 0.,
            'Two stock quantities and the original common cost')
    total = stock[:,0]+stock[:,1]
    return p.storage_linear*total+.5*p.storage_quadratic*total**2


def capacity(m,x,z):
    """Maximum buyer consumption with the debt floor and all actual bills."""
    return old.capacity(m,x[:,:27],z)-_fee(m.p,z['buyer_stock'])


def detail(t,x,z):
    """Reconstruct each origin, CES inputs, title, charges and cash accounts."""
    core = _tree(t)
    n,m,p = len(x),core.m,core.m.p
    require(n>0 and x.shape == (n,29) and np.isrealobj(x) and np.isfinite(x).all()
            and m.qref>0. and m.late>0., 'Finite real plant and buyer state')
    for key in BUYER:
        val = np.asarray(z.get(key))
        width = (n,) if key == 'buyer_fee' else (n,2)
        require(val.shape == width and val.dtype.kind == 'f' and np.isfinite(val).all(),
                'Finite real buyer fields with channels in order: '+key)
    state,J,B = x[:,:27],x[:,27:29],z['buyer_stock']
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
    use = a*J+np.column_stack((f,picked))-B
    d,xc = use.T
    revenue = z['pb']*z['yb']
    require(min(f.min(),picked.min(),price.min(),revenue.min(),use.min(),
                z['buyer_use'].min(),z['buyer_value'].min())>0.,
            'Positive receipts, uses and source prices in the interior branch')
    mu = np.column_stack((p.alpha_s*revenue/d,p.alpha_c*revenue/xc))
    fee = _fee(p,B)
    # The old errors are uses less income for cash, supply less use for E38.
    revised = {
        'tech':z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
               d**p.alpha_s*xc**p.alpha_c,
        'flex':price*d-p.alpha_s*revenue,
        'E33.budget_D':errors['E33.budget_D']+fee,
        'bond_ledger':errors['bond_ledger']+fee,
        'E38.final_resources_redundant_audit':errors['E38.final_resources_redundant_audit']-fee,
        'queue_shadow':z['queue_shadow']-z['shadow_due']-p.beta*a*m.pickup_r/m.late*mu[:,1],
    }
    require(tuple(revised) == REPLACED and set(revised)<=errors.keys(),
            'Replace only the two-use and cash identities plus the shadow coordinate')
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
        buyer_price=z['buyer_value'][:,0]-price,
        buyer_direct_budget=remaining-z['consumption'][:,2]-z['bond_price']*controls,
        buyer_cash_cap=capacity(m,x,z)-remaining+z['bond_price']*p.debt_floors[2],
        buyer_balance=a*J.sum(1)+z['gate_out']-z['buyer_use'].sum(1)-B.sum(1),
        joint_material=a*(plant0+J.sum(1))+z['q']-plant1-B.sum(1)-z['buyer_use'].sum(1),
        seller_free=a*x[:,18]+z['q']-z['batch_new']-z['ds']-z['inv'],
        seller_owned=z['plant_stock']-z['held']-z['client']-z['inv']-(1.-m.tau)*reserve,
        customer_held=z['plant_stock']-z['inv']-z['earmarked']-m.tau*reserve-held,
    )
    strict = dict(base['dispatch_margins'])
    for i,(label,receipts) in enumerate(zip(SOURCES,(z['ds'],z['picked']),strict=True)):
        floor = np.minimum(np.minimum(J[:,i],B[:,i]),0.)
        for key,value in (
            ('buyer_open',z['buyer_open'][:,i]-J[:,i]),
            ('buyer_use',z['buyer_use'][:,i]-use[:,i]),
            ('buyer_value',z['buyer_value'][:,i]-mu[:,i]),
            ('buyer_floor',floor),('buyer_floor_scaled',floor/m.qref),
            ('buyer_balance',a*z['buyer_open'][:,i]+receipts-z['buyer_use'][:,i]-B[:,i]),
        ):
            extra[key+'_'+label] = value
        strict['buyer_use_'+label] = use[:,i]
        strict['buyer_value_'+label] = mu[:,i]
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
    require(x.shape==(len(x),29) and v.shape==(len(x),34) and len(x)>0
            and all(np.isrealobj(y) and np.isfinite(y).all() for y in (x,v)),
            'Real buyer and seller controls on all supplied signs')
    state = x[:,:27]
    h = np.column_stack([v[:,24:26],-v[:,24:26].sum(1)])
    z = t.allocation(x,v)
    ledger = detail(t,x,z)
    margins = dict(ledger['margins'])
    signed,I,room = (margins.pop(k) for k in ('urgency','inv','debt_D'))
    limit = capacity(m,x,z)
    B = v[:,32:34]*m.qref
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
        buyer_control=peak(z['buyer_stock']-B,z['buyer_stock']/m.qref-v[:,32:34],
                           np.minimum(B,0.),np.minimum(v[:,32:34],0.)))
    low = dict(collateral=float(margin.min()),wealth=float(wealth.min()),
               strict=float(np.minimum.reduce(list(margins.values())).min()),
               consumption_cap=float(limit.min()),
               dispatch_strict=float(np.minimum.reduce(list(ledger['dispatch_margins'].values())).min()))
    return z,errors,low,pay,margin,signed


def update_strict(t,x,z,low):
    """Check the worker leaf with the original untightened floor margin."""
    return worker.update_strict(_tree(t),x[:,:27],z,low)
