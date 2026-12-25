"""#415. Independent worker closure with E35 and responsive leaf production."""
from itertools import product
from pathlib import Path

import numpy as np

from . import live_credit_verify as credit, live_leaf_verify as production
from .record import require

FILES = list(dict.fromkeys([*credit.FILES, *production.FILES, Path(__file__).resolve()]))
peak, combine, threshold = credit.peak, credit.combine, credit.threshold


def leaf(t, x, v, z):
    """Reprice the actual activity and the simultaneous Q/activity tangent target."""
    m = t.m
    require(t.closure=='worker' and m.npositive==24 and t.nu==32 and
            np.array_equal(t.fixed,np.delete(np.arange(26),[3,4,7])) and
            3+list(t.fixed).index(9)==9, 'Worker control order')
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    h = production.target(t,x,y[:,4])
    q = y[:,0]
    target_q = m.positive_anchor[0]*np.exp(h[:,0])
    target_a = m.positive_anchor[19:22]*np.exp(h[:,19:22])
    actual = production.marginal(m,x,y,q,y[:,19:22],dual)
    goal = production.marginal(m,x,y,target_q,target_a,np.zeros_like(dual))
    # Same inventory, inherited materials and orders in both marginal calculations.
    k = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+k*q)-(goal['mc']+goal['credit']+k*target_q)
    aerr = actual['entry']-goal['entry']
    desired = np.column_stack([h,np.broadcast_to(t.h[:2],(len(x),2))])
    delta = v[:,:26]-desired
    delta[:,0] = qerr/m.c0.spot
    delta[:,19:22] = aerr/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,h[:,9],credit.capacity(m,x,z))
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = credit.stock.projected(h[:,17],m.positive_anchor[17],m.qref)

    # The production/credit/inventory rows have the same scaling in both
    # submissions. Only the three static-market rows change their units.
    raw = t.residual(x,v,scaled=False)
    scaled = t.residual(x,v,scaled=True)
    goods = production.common.independent(m,x,v)
    clear = production.static(m,x,y,q,goods)
    units = np.array([1.,m.c0.wage,m.c0.output])
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    cells = np.minimum(actual['gap']/slots,dual/m.c0.spot)
    fixed = delta[:,t.fixed]
    reported = np.column_stack([clear,fixed,cells])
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
                  leaf_resources=max(goods['static'].values()))
    return errors


def parent(t, x, z, states, choices, terminal):
    """Retain every dynamic #413 test. Never evaluate its older leaf projection."""
    errors,low = credit.parent(t,x,z,states,choices,False)
    if terminal:
        full = credit.stock.old.transition(t.m,x,z,False).reshape(-1,t.ns)
        submitted = np.repeat(choices,2,axis=0)
        require(len(full)==len(submitted)==16*len(x),'Full conditional support')
        combine(errors,leaf(t,full,submitted,t.allocation(full,submitted)))
    return errors,low


def tree(t,x,v):
    """Count E35 hits on stored nodes only and check all conditional children."""
    m = t.m
    require(t.id==6 and t.mode in ('free','near') and t.closure=='worker' and
            not t.extra and t.lam==1. and t.ns==m.ns==27 and t.nu==32 and
            tuple(m.p.debt_floors)==(-.5,-.5,-.5) and m.c0.output>0. and m.p.beta>0. and
            np.array_equal(m.eps,np.array(list(product((-1.,1.),repeat=4)))) and
            np.array_equal(m.prob,np.full(16,1./16.)) and np.array_equal(t.prob,np.full(8,1./8.)) and
            np.array_equal(m.p.shock_scales,np.asarray(m.primitive)*[.25,1.,1.,1.]) and
            m.p.shock_persistence[3]>=0. and m.p.shock_scales[3]>0. and
            peak(t.policy[:,[3,14,15]])<=1.e-10, 'Matched credit tree')
    d = len(v)-1
    require(d>0 and len(x)==d+1,'Dynamic and terminal layers')
    maximum,minimum = dict(initial=peak(t.s-x[0][0])),{}
    counts = [0,0]
    for j,(s,u) in enumerate(zip(x,v,strict=True)):
        require(s.shape==(8**j,t.ns) and u.shape==(8**j,t.nu),'Full tree per layer')
        width = 80 if j<d else 768
        for k in range(0,len(s),width):
            stop = min(k+width,len(s))
            a,b = s[k:stop],u[k:stop]
            z,e,l,*_ = credit.controls(t,a,b)
            counts[int(j==d)] += int((abs(credit.slack(m,z))<=credit.T['raw']).sum())
            combine(maximum,e)
            combine(minimum,l,True)
            if j==d:
                combine(maximum,leaf(t,a,b,z))
            else:
                sl = slice(8*k,8*stop)
                e,l = parent(t,a,z,x[j+1][sl],v[j+1][sl],j+1==d)
                combine(maximum,e)
                combine(minimum,l,True)
    dynamic,terminal = maximum['dynamic_complement'],maximum['leaf_complement']
    return dict(failed={k:w for k,w in maximum.items() if not w<=threshold(k)},
                bad={k:w for k,w in minimum.items() if not w>0.},minimum=min(minimum.values()),
                branches=16*(8**d-1)//7,raw=maximum['raw'],scaled=maximum['scaled'],
                maximum=max(maximum.values()),dynamic_binding=counts[0],leaf_binding=counts[1],
                dynamic_peak=dynamic,leaf_peak=terminal,complementarity=max(dynamic,terminal))
