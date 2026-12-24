"""Independent timing, quantities and cash ledgers for the two-lot scheduling right."""
from pathlib import Path

import numpy as np

from . import call_off as c
from .record import require

FILES = [*c.FILES, Path(__file__).resolve()]


def detail(m,x,z):
    """Reconcile G6 processing accounts using actual fresh tonnes, check the real book separately."""
    p = m.p
    before,move,book = x[:,27],z['reschedule'],x[:,19]
    picked = book+before-move
    fresh = picked-m.e*book
    # The old production ledger takes a notional schedule, (1-e)*schedule = fresh.
    aux = x[:,:27].copy()
    aux[:,19] = fresh/(1-m.e)
    audit = c.cl.fa.detail(m.old,aux,z)
    r = audit['errors']
    fee = m.P/(2*m.kappa*m.C)*move**2 if m.kappa else move*0.
    r['E33.budget_D'] += fee
    r['E38.final_resources_redundant_audit'] -= fee
    r['bond_ledger'] += fee
    early = m.e*((1-m.late)*z['c']+m.late*x[:,5])/p.inventory_survival
    price = z['spot']+m.tau*z['charge']
    value = p.alpha_c*z['yb']*z['pb']/picked
    omega = 1/(1+(1-p.omega_bar)/p.omega_bar*np.exp(-x[:,0]))
    r.update(promised=z['promised']-book,omega=z['omega']-omega,
             labor=z['nw']-z['nd']-z['q']/p.al-z['n0'],technology=z['y0']-p.a0*z['n0'],
             ces0=z['y0']-(1-omega)*z['p0']**(-p.epsilon)*z['output'],
             cesb=z['yb']-omega*z['pb']**(-p.epsilon)*z['output'],
             price_index=(1-omega)*z['p0']**(1-p.epsilon)+omega*z['pb']**(1-p.epsilon)-1,
             ledger_due=z['due']-picked,ledger_physical_delivery=z['physical_delivery']-picked-z['ds'],
             book=z['outstanding']-(book+m.late*x[:,5]+before+z['c']-picked),
             expense=z['fee_move']-fee,preparation=early+fresh-z['batch_new'],
             total_original=p.inventory_survival*x[:,18]+m.e*book+z['q']-picked-z['ds']-z['physical'],
             due_now=fresh-z['first_left']-((1-m.e)*(book-(1-m.late)*x[:,5])+before),
             unmade=fresh-z['unmade'],reserved=z['last_left']-(1-m.e)*m.late*x[:,5]-move,
             production_b=z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
                          z['ds']**p.alpha_s*picked**p.alpha_c,
             timing_value=z['surplus']-value+price,price=price-z['point_price'])
    floor = np.minimum.reduce([audit['floor'],z['first_left'],z['last_left'],picked,
                               (1-m.e)*(book-(1-m.late)*x[:,5])+before])
    capital = -x[:,11:14].sum(1)-x[:,14:16].sum(1)*(z['spot']-x[:,16])
    return r,np.minimum(floor,capital),value,price


def evaluate(m,x,z,y,f,active=True):
    """Current and all successor ledgers, explicit payoffs and original-scale equilibrium equations."""
    n,p = len(x),m.p
    require(y.shape==(n,16,28),'State dimension')
    r,floor,v,pi = detail(m,x,z)
    child,slack,v1,pi1 = detail(m,y.reshape(-1,28),f)
    w = m.prob[None,:,None]*p.beta*(f['consumption'].reshape(n,16,4)/
                                    z['consumption'][:,None,:])**(-np.asarray(p.gamma))
    discount = lambda h,a:(w[:,:,h]*a.reshape(n,16)).sum(1)
    u = z['reschedule']
    adj = m.P/m.C
    if active and m.kappa:
        gap = v-pi-discount(2,v1-pi1)+adj*u/m.kappa
    else:
        gap = u*adj
    r['date_optimum'] = gap
    r['reverse'] = abs(y[:,:,27]-u[:,None]).max(1)
    r['dates'] = abs(y[:,:,19]-(1-m.late)*z['c'][:,None]-m.late*x[:,5:6]).max(1)
    r['order_value'] = (z['shadow_due']+m.e/p.inventory_survival*(pi-m.share*z['U']+p.storage_linear)
                        -discount(2,v1-(1-m.e)*pi1))
    c1 = f['c'].reshape(n,16)
    r['contract'] = (p.adjustment_c*(z['c']-x[:,5])-(1-m.late)*z['shadow_due']
                     -discount(2,m.late*f['shadow_due'].reshape(n,16)+p.adjustment_c*(c1-z['c'][:,None])))
    r['schedule'] = discount(1,z['planned'][:,None]-f['q'].reshape(n,16))
    for j in (1,2,3):
        r['payoff_'+str(j)] = discount(j,f['spot'].reshape(n,16)-z['forward'][:,None])
    dep = 1-p.depreciation
    known = p.shock_persistence[0]*x[:,0]+2*(x[:,0]-x[:,23])+x[:,24]
    mean = np.column_stack([known,x[:,1:4]*p.shock_persistence[1:],z['q'],z['c'],
                            dep*(x[:,6]+x[:,10]),x[:,8],z['j'],x[:,7],dep*x[:,9],
                            z['next_bonds'][:,:3],z['h'][:,:2],z['forward'],z['planned'],z['inv'],
                            (1-m.late)*z['c']+m.late*x[:,5],z['a_sc'],z['a_mica'],z['a_salt'],
                            known,x[:,0]-x[:,23],x[:,25:27]+z['raw_buy']-z['raw_use'],u])
    transition = y-mean[:,None,:]
    transition[:,:,:4] -= m.eps*p.shock_scales
    r['state_law'] = abs(transition).max((1,2))
    r['positions'] = z['h'].sum(1)
    r['positions_next'] = abs(f['h'].sum(1).reshape(n,16)).max(1)
    r['carry_positions'] = abs(y[:,:,14:16]-z['h'][:,None,:2]).max((1,2))
    r['strike'] = abs(y[:,:,16]-z['forward'][:,None]).max(1)
    realized = f['spot'].reshape(n,16)-y[:,:,16]
    r['settle_zero'] = abs((z['h'][:,None,:]*realized[:,:,None]).sum(2)).max(1)
    future = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    eq = m.conditions(x,z,future,False).reshape(n,27)
    if not active:
        eq[:,-1] = gap
    for j in range(27):
        r['raw_'+str(j)] = eq[:,j]
    for k,a in child.items():
        r['next_'+k] = abs(a.reshape(n,16)).max(1)
    labels = list(r)
    errors = np.stack(list(r.values()),axis=1)
    slack = np.minimum(floor,slack.reshape(n,16).min(1))
    require(np.isfinite(errors).all() and np.isfinite(slack).all(),'Finite audit')
    return errors,labels,slack
