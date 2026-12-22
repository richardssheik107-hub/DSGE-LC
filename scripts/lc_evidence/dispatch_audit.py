"""Independent quantity, ownership, price, marginal and cash-flow checks for route dispatch."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import route_dispatch as rd, stock_adjust_audit as parent
from .record import require

FILES = list(dict.fromkeys([*parent.FILES,*rd.FILES,Path(__file__).resolve()]))
FIELDS = [*parent.op.FIELDS,'adjustment','batch_new','committed_own','unassigned',
          'physical_delivery','point_price','advance_price','composite','dispatch_mc',
          'dispatch_cost','charge','due_next','delivered',
          *['q_'+k for k in rd.ROUTES],*['feed_'+k for k in rd.ROUTES]]


def detail(m,x,z):
    """Use observed allocation levels. Do not reuse the closed-form aggregate unit cost."""
    q = np.column_stack([z['q_'+k] for k in rd.ROUTES])
    a = z['active'][:,None]
    levels = np.column_stack([z['feed_'+k] for k in rd.ROUTES])
    reachable = a*m.usable*m.shares
    if m.route!='none':
        reachable[:,rd.ROUTES.index(m.route)] *= m.p.m_bar/z['m']
    mc = m.p.alpha_q*(q*m.usable/reachable)**m.b
    outlay = (q*mc).sum(axis=1)/(1+m.b)
    Q = z['q']
    simple = m.p.alpha_q*(Q/z['active'])**m.b
    expense = outlay-Q*simple/(1+m.b)
    order = z['due']
    split = m.late
    incoming = z['c']*(1-split)+split*x[:,5]
    reserve = incoming*m.e/m.loss
    current = (1-m.e)*order
    batch = current+reserve
    toll = z['client']+m.tau*current
    locked = z['earmarked']+(1-m.tau)*current
    free = z['inv']-m.loss*x[:,18]+z['ds']
    # Each tonne is assigned once by production job and once by physical route.
    # No route x ownership proportions are imputed.
    offset = z['point_price']-m.tau*z['charge']
    err = np.maximum.reduce([
        abs(q.sum(axis=1)-Q),abs(levels-reachable).max(1),np.ptp(mc,axis=1),
        abs(z['dispatch_mc']+simple-mc[:,0]),abs(z['dispatch_cost']-expense),
        abs(Q-free-locked-toll),abs(z['unassigned']-free),abs(z['committed_own']-locked),
        abs(z['toll']-toll),abs(z['batch_new']-batch),abs(z['due_next']-incoming),
        abs(z['physical_delivery']-z['ds']-order),abs(offset-z['spot']),
        abs(z['advance_price']-z['point_price']+m.share*z['U']-m.p.storage_linear),
        abs(z['physical_delivery']+z['physical']-Q-m.loss*x[:,18]-m.e*x[:,19]),
        abs(z['point_price']*current+z['advance_price']*reserve
            -(z['spot']*batch+z['charge']*toll+(m.charge_store-m.share*z['U'])*reserve)),
    ])
    floor = np.minimum.reduce([q.min(1),(levels-q).min(1),(a*m.shares-levels).min(1),
                               free,toll,locked,z['point_price'],z['advance_price']])
    return dict(delta=expense,shift=mc[:,0]-simple,entry=-m.b*expense/z['active'],
                error=err,floor=floor)


def audit(m,x,policy,today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    later = m.successors(x,z).reshape(-1,m.ns)
    f = policy(later)
    a,b = detail(m,x,z),detail(m,later,f)
    n = len(m.prob)
    # Recompute all parent conditions with exactly the same child choices.
    def reuse(points):
        require(np.array_equal(points,later),'Transition changed')
        return f

    controls = {k:v.reshape(len(x),n,*v.shape[1:]) for k,v in f.items()}
    system = m.conditions(x,z,controls,False).reshape(len(x),m.nu)
    for j,item in enumerate(parent.audit(m,x,reuse,z)):
        sl = slice(j*n,(j+1)*n)
        r = item['raw'].copy()
        r['E09.production_foc'] -= a['shift'][j]
        r['current_marginal'] -= a['shift'][j]
        # Replace the old absolute maximum before applying the route adjustment.
        old = parent.op.au.cost(m,later[sl],{k:t[sl] for k,t in f.items()})
        r['next_marginal'] = max(abs(f['delta_MC'][sl]-old['marginal']-b['shift'][sl]))
        r['activation'] += a['entry'][j]
        r['E33.budget_I'] += a['delta'][j]
        r['E38.final_resources_redundant_audit'] -= a['delta'][j]
        r['dispatch_now'] = a['error'][j]
        r['dispatch_later'] = max(b['error'][sl])
        r['raw_reduced'] = np.max(abs(system[j]))
        floor = min(item['floor'],a['floor'][j],min(b['floor'][sl]))
        require(np.isfinite([*r.values(),floor]).all(),'Nonfinite route condition')
        key = max(r,key=lambda k:abs(r[k]))
        expected = float(m.prob@f['spot'][sl])
        yield dict(item,forecast=expected,premium=float(expected-z['forward'][j]),
                   basis=float(z['forward'][j]-z['spot'][j]),raw={k:float(v) for k,v in r.items()},peak=float(abs(r[key])),
                   binding=key,floor=float(floor),resource=float(r['E38.final_resources_redundant_audit']))


def replay():
    mod = parent.op.replay()
    mod.au = SimpleNamespace(audit=audit,two_step=parent.op.au.old.two_step)
    mod.FIELDS = FIELDS
    return mod
