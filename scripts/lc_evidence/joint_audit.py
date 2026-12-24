"""Independent operating ledger and plan FOC for joint reshuffling of output and free stock."""
from pathlib import Path

import numpy as np

from . import joint_policy as jp
from .record import require

FILES = [*jp.FILES,Path(__file__).resolve()]
a = jp.fp.a


def detail(m,x,z):
    old = a.detail(m,x,z)
    plan = z['q']-x[:,17]
    move = z['inv']-x[:,18]
    lam = float(getattr(m,'link',0.))
    stock = m.kI*move+lam*plan
    output = m.k*plan+lam*move
    # Compute from independent and shared quadratics, including for the pure control.
    r = float(getattr(m,'rho',0.))
    total = .5*((1-abs(r))*(m.kI*move**2+m.k*plan**2)
                +abs(r)*(np.sqrt(m.k)*plan+np.sign(r)*np.sqrt(m.kI)*move)**2)
    extra = total-.5*(m.k*plan**2+m.kI*move**2)
    err = old['errors']
    err['ledger_adjust_deriv'] = z['adjust_deriv']-stock
    err['deviation_charge'] = extra-z.get('joint_bill',0.)
    err['marginal_output'] = output-m.k*plan-z.get('extra_plan_mc',0.)
    err['adjust_total'] = total-z.get('total_adjustment',total)
    err['bond_ledger'] += extra
    err['E33.budget_I'] += extra
    err['E38.final_resources_redundant_audit'] -= extra
    old['adjust_i'] = stock
    old['net_mc'] += lam*move
    old['error'] = np.maximum.reduce([abs(t) for k,t in err.items() if not k.startswith(('E33','E38'))])
    old['peak'] = np.maximum.reduce([abs(t) for t in err.values()])
    require(total.min()>=0. and np.isfinite(old['peak']).all(),'Finite and convex')
    return old


def check(m,x,z,y,f):
    """The original auditor assumes the plan row is a pure forecast error.

    Present that row in its original units to verify the other 25 identities,
    then check the new FOC directly against the actual solver on every state.
    """
    n = len(x)
    child = {k:v.reshape(n,16,*v.shape[1:]) for k,v in f.items()}
    true = m.conditions(x,z,child,False).reshape(n,26)
    w = m.p.beta*m.prob*(child['consumption'][:,:,1]/z['consumption'][:,None,1])**(-m.p.gamma[1])
    dI = child['inv']-z['inv'][:,None]
    dQ = child['q']-z['planned'][:,None]
    coeff = float(getattr(m,'rho',0.))*np.sqrt(m.kI/m.k)
    plan = -(w*(dQ+coeff*dI)).sum(1)

    class OriginalUnits:
        def __getattr__(self,key):
            return getattr(m,key)

        def conditions(self,x,z,child,scaled):
            require(not scaled,'Raw crosscheck')
            out = true.copy()
            out[:,18] += coeff*(w*dI).sum(1)
            return out.ravel()

    cur = detail(m,x,z)
    nxt = detail(m,y.reshape(-1,27),f)
    reports = a.branches(OriginalUnits(),x,z,y,f,cur,nxt)
    for i,r in enumerate(reports):
        raw = r['raw']
        raw['plan_legacy_check'] = raw['plan_foc']+(w[i]*dQ[i]).sum()
        raw['plan_foc'] = float(plan[i])
        raw['plan_new_check'] = float(plan[i]-true[i,18])
        raw['raw_reduced'] = float(max(abs(true[i])))
        raw['mean_decomposition'] = float(dQ[i].mean()+coeff*dI[i].mean()
                                         +((w[i]/w[i].sum()-1/16)*(dQ[i]+coeff*dI[i])).sum())
        raw['mean_decomposition'] *= float(w[i].sum())
        key = max(raw,key=lambda k:abs(raw[k]))
        r.update(binding=key,peak=float(abs(raw[key])),
                 expected_miss=float(dQ[i].mean()),expected_stock=float(dI[i].mean()),
                 discount_term=float(((w[i]/w[i].sum()-1/16)*(dQ[i]+coeff*dI[i])).sum()),
                 surprise_std=float(dQ[i].std()))
        yield r


def evaluate(m,f,x):
    z = f(x)
    y = m.successors(x,z)
    child = f(y.reshape(-1,27))
    rows = list(check(m,x,z,y,child))
    require(len(rows)==len(x),'Every path audited')
    return a.attach(m,z),y,rows
