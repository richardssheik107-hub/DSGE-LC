"""#772. Independent physical and financial accounts for the receiving buffer.

Keep the #606 ledger on its native 27 coordinates. The newly received spot
stock is distinct from both contractual pickup and goods held at the plant.
All slack values in controls()[2] must be strictly positive. Buyer inventory
may be zero and has separate raw and scaled nonnegativity checks.
"""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as old, live_worker_verify as worker
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_dispatch_buffer_model_20261229.json'
FILES = list(dict.fromkeys([*old.FILES,*worker.FILES,REG,Path(__file__).resolve()]))
credit, peak = old.credit, old.peak
REPLACED = old.REPLACED
BUYER = ('buyer_open','buyer_stock','buyer_use','buyer_fee')


def _tree(t):
    tree = getattr(t,'core',None)
    if tree is None:
        tree = t.t
    require(t.m is tree.m and (t.ns,t.nu)==(28,33) and (tree.ns,tree.nu)==(27,32)
            and not tree.extra and tree.mode=='near' and tree.m.npositive==24
            and getattr(t,'delta',.99)==tree.m.p.inventory_survival==.99,
            'Original BOTH near-limit tree with one receiving state and control')
    return tree


def _fee(p,stock):
    require(p.storage_linear>=0. and p.storage_quadratic>=0.,'Nonnegative storage schedule')
    return stock*(p.storage_linear+.5*p.storage_quadratic*stock)


def capacity(m,x,z):
    """D consumption at the original debt floor, net of the two distinct bills."""
    return old.capacity(m,x[:,:27],z)-_fee(m.p,z['buyer_stock'])


def detail(t,x,z):
    """Nodewise errors retaining the full upstream and four-agent ledger."""
    core = _tree(t)
    n,m,p = len(x),core.m,core.m.p
    require(n>0 and x.shape==(n,28) and np.isrealobj(x) and np.isfinite(x).all()
            and m.qref>0.,'Finite real plant and buyer state')
    for key in BUYER:
        y = np.asarray(z.get(key))
        require(y.shape==(n,) and y.dtype.kind=='f' and np.isfinite(y).all(),
                'One finite real value per node for '+key)
    state = x[:,:27]
    base = old.detail(core,state,z)
    errors = dict(base['errors'])
    a = p.inventory_survival
    J,B,f = x[:,27],z['buyer_stock'],z['ds']
    use = a*J+f-B
    require(min(use.min(),z['buyer_use'].min())>0.,'Positive flexible input after storage')
    _,picked,held,prior,price,_ = old._terms(m,state,z)
    fee = _fee(p,B)
    # Buyer marginal price is determined by the purchased volume. Turnover
    # values actual flexible use, while the invoice continues to value f.
    revised = {
        'tech':z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
               use**p.alpha_s*picked**p.alpha_c,
        'flex':price*use-p.alpha_s*z['pb']*z['yb'],
        'E33.budget_D':errors['E33.budget_D']+fee,
        'bond_ledger':errors['bond_ledger']+fee,
        'E38.final_resources_redundant_audit':errors['E38.final_resources_redundant_audit']-fee,
    }
    require(tuple(revised)==REPLACED and set(revised)<=errors.keys(),'Replace five old identities only')
    errors.update(revised)
    reserve0 = m.e*x[:,19]/a
    reserve = m.e*((1.-m.late)*z['c']+m.late*x[:,5])/a
    plant0 = x[:,18]+reserve0+prior
    extra = dict(
        buyer_open=z['buyer_open']-J,buyer_use=z['buyer_use']-use,buyer_fee=z['buyer_fee']-fee,
        buyer_floor=np.minimum(np.minimum(J,B),0.),
        buyer_floor_scaled=np.minimum(np.minimum(J,B),0.)/m.qref,
        buyer_balance=a*z['buyer_open']+z['gate_out']-z['picked']-z['buyer_use']-B,
        joint_material=a*(plant0+J)+z['q']-z['plant_stock']-B-z['buyer_use']-picked,
        seller_free=a*x[:,18]+z['q']-z['batch_new']-f-z['inv'],
        seller_owned=z['plant_stock']-z['held']-z['client']-z['inv']-(1.-m.tau)*reserve,
        customer_held=z['plant_stock']-z['inv']-z['earmarked']-m.tau*reserve-held,
    )
    require(not errors.keys() & extra.keys(),'Separate material and custody rows')
    errors.update(extra)
    acc = np.maximum.reduce([np.abs(y) for y in errors.values()])
    require(np.isfinite(acc).all(),'Finite node errors')
    strict = dict(base['dispatch_margins'],buyer_use=use)
    return dict(base,errors=errors,acc=acc,dispatch_margins=strict)


def controls(t,x,v):
    """Return z, residual maxima, strict minima, settlement, collateral, urgency."""
    core = _tree(t)
    m = core.m
    require(x.shape==(len(x),28) and v.shape==(len(x),33) and len(x)>0
            and all(np.isrealobj(y) and np.isfinite(y).all() for y in (x,v)),
            'Real receiving controls on all supplied signs')
    state = x[:,:27]
    h = np.column_stack([v[:,24:26],-v[:,24:26].sum(1)])
    z = t.allocation(x,v)
    ledger = detail(t,x,z)
    margins = dict(ledger['margins'])
    signed,I,room = (margins.pop(k) for k in ('urgency','inv','debt_D'))
    limit = capacity(m,x,z)
    # Independent cash path. Charge storage based on the actual last control,
    # and preserve the old order adjustment and processing invoice.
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
    """For a worker-floor terminal check only, retain every other strict margin."""
    return worker.update_strict(_tree(t),x[:,:27],z,low)
