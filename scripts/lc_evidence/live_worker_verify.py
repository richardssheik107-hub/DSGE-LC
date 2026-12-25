"""#422. Retain #415 in the interior. Only the worker's terminal bond floor can newly bind."""
from itertools import product
from pathlib import Path

import numpy as np

from . import live_combined_verify as old
from .record import require

credit, production = old.credit, old.production
peak, combine, threshold = old.peak, old.combine, old.threshold
FILES = list(dict.fromkeys([*old.FILES, Path(__file__).resolve()]))


def slack(m,z):
    return z['next_bonds'][:,0]-m.p.debt_floors[0]


def strict(margins,room,old_min):
    """Recover all strict conditions before and after dropping exactly the leaf W row."""
    required = {'debt_W','debt_I','debt_D','urgency','inv','net_fee','collateral'}
    require(required<=margins.keys(),'Missing original margin')
    keep = {k:v for k,v in margins.items() if k not in {'urgency','inv','debt_D'}}
    w = keep.pop('debt_W')
    other = np.minimum.reduce(list(keep.values()))
    require(peak(room-w)<=1.e-12 and abs(old_min-float(np.minimum(w,other).min()))<=1.e-12,
            'Original strict screen must agree before changing the worker test')
    return float(other.min())


def update_strict(t,x,z,low):
    margins = credit.risk.book.detail(t,x,z)['margins']
    return dict(low,strict=strict(margins,slack(t.m,z),low['strict']))


def terminal(m,x,z,target):
    """Check the signed F adjustment against the W budget in consumption and bond units."""
    price = z['bond_price']
    resource = x[:,11]+z['nw']*z['w']-price*m.p.debt_floors[0]
    paid = z['consumption'][:,0]
    financier = z['consumption'][:,3]
    reference = m.positive_anchor[10]*np.exp(target)
    require(min(price.min(),financier.min(),reference.min(),m.c0.output)>0.,'Positive scales')
    room = slack(m,z)
    gap = np.log(financier/reference)
    # The independent budget line gives the same minimum as the submitted
    # control row, including when both gaps are positive off equilibrium.
    cash_room = (resource-paid)/price
    row = np.minimum(cash_room/m.c0.output,gap)
    return row,dict(worker_leaf_error=credit.stock.validity(room,gap),
                    worker_leaf_scaled=peak(np.minimum(room/m.c0.output,gap)),
                    worker_cash=peak(room-cash_room),
                    worker_absorption=peak(np.minimum(financier-reference,0.),
                                           np.minimum(resource-paid,0.)))


def leaf(t,x,v,z):
    """Independent #400 production, #413 D ceiling, worker/F projection and six plant pairs."""
    m = t.m
    require(t.closure=='worker' and m.npositive==24 and t.nu==32 and
            np.array_equal(t.fixed,np.delete(np.arange(26),[3,4,7])) and
            list(t.fixed[6:8])==[9,10], 'Terminal owner rows')
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    h = production.target(t,x,y[:,4])
    q = y[:,0]
    target_q = m.positive_anchor[0]*np.exp(h[:,0])
    target_a = m.positive_anchor[19:22]*np.exp(h[:,19:22])
    actual = production.marginal(m,x,y,q,y[:,19:22],dual)
    goal = production.marginal(m,x,y,target_q,target_a,np.zeros_like(dual))
    k = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+k*q)-(goal['mc']+goal['credit']+k*target_q)
    aerr = actual['entry']-goal['entry']
    desired = np.column_stack([h,np.broadcast_to(t.h[:2],(len(x),2))])
    delta = v[:,:26]-desired
    delta[:,0] = qerr/m.c0.spot
    delta[:,19:22] = aerr/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,h[:,9],credit.capacity(m,x,z))
    projection,worker = terminal(m,x,z,h[:,10])
    worker['worker_control'] = peak(projection-np.minimum(slack(m,z)/m.c0.output,delta[:,10]),
                                    y[:,10]-z['consumption'][:,3],y[:,7]-z['consumption'][:,0])
    delta[:,10] = projection
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = credit.stock.projected(h[:,17],m.positive_anchor[17],m.qref)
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
    errors.update(**worker,worker_row=peak(raw[:,10]-projection,scaled[:,10]-projection),
                  leaf_inventory=credit.stock.validity(z['inv'],gap),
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


def parent(t,x,z,states,choices,terminal):
    """Use unchanged dynamic E35 and pricing, including both collateral signs."""
    errors,low = credit.parent(t,x,z,states,choices,False)
    if terminal:
        full = credit.stock.old.transition(t.m,x,z,False).reshape(-1,t.ns)
        submitted = np.repeat(choices,2,axis=0)
        require(len(full)==len(submitted)==16*len(x),'Full conditional support')
        f = t.allocation(full,submitted)
        low = update_strict(t,full,f,low)
        combine(errors,leaf(t,full,submitted,f))
    return errors,low


def tree(t,x,v):
    """Count binding constraints once per saved node, audit all 16 conditional branches."""
    m = t.m
    require(t.id==6 and t.mode in ('free','near') and t.closure=='worker' and
            not t.extra and t.lam==1. and t.ns==m.ns==27 and t.nu==32 and
            tuple(m.p.debt_floors)==(-.5,-.5,-.5) and m.c0.output>0. and m.p.beta>0. and
            np.array_equal(m.eps,np.array(list(product((-1.,1.),repeat=4)))) and
            np.array_equal(m.prob,np.full(16,1./16.)) and np.array_equal(t.prob,np.full(8,1./8.)) and
            np.array_equal(m.p.shock_scales,np.asarray(m.primitive)*[.25,1.,1.,1.]) and
            m.p.shock_persistence[3]>=0. and m.p.shock_scales[3]>0. and
            peak(t.policy[:,[3,14,15]])<=1.e-10,'Unchanged #415 design')
    d = len(v)-1
    require(d>0 and len(x)==d+1,'Dynamic and terminal layers')
    maximum,minimum = dict(initial=peak(t.s-x[0][0])),{}
    counts = [0,0,0]
    for j,(s,u) in enumerate(zip(x,v,strict=True)):
        require(s.shape==(8**j,t.ns) and u.shape==(8**j,t.nu),'Full tree per layer')
        width = 80 if j<d else 768
        for k in range(0,len(s),width):
            stop = min(k+width,len(s))
            a,b = s[k:stop],u[k:stop]
            z,e,l,*_ = credit.controls(t,a,b)
            counts[int(j==d)] += int((abs(credit.slack(m,z))<=credit.T['raw']).sum())
            if j==d:
                counts[2] += int((abs(slack(m,z))<=credit.T['raw']).sum())
                l = update_strict(t,a,z,l)
                combine(maximum,leaf(t,a,b,z))
            combine(maximum,e)
            combine(minimum,l,True)
            if j<d:
                sl = slice(8*k,8*stop)
                e,l = parent(t,a,z,x[j+1][sl],v[j+1][sl],j+1==d)
                combine(maximum,e)
                combine(minimum,l,True)
    dynamic,terminal_peak = maximum['dynamic_complement'],maximum['leaf_complement']
    return dict(failed={k:w for k,w in maximum.items() if not w<=threshold(k)},
                bad={k:w for k,w in minimum.items() if not w>0.},minimum=min(minimum.values()),
                branches=16*(8**d-1)//7,raw=maximum['raw'],scaled=maximum['scaled'],
                maximum=max(maximum.values()),dynamic_binding=counts[0],leaf_binding=counts[1],
                dynamic_peak=dynamic,leaf_peak=terminal_peak,complementarity=max(dynamic,terminal_peak),
                worker_leaf_binding=counts[2],worker_leaf_error=maximum['worker_leaf_error'])
