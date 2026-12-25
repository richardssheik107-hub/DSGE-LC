"""#441. Full timed conditional checks with responsive production and the E35 floor.

Reuse the #415 boundary and the #413 debt and stock accounting. Do not call
their parent/transition functions: those assume the original 1:2:1 queue.
"""
from pathlib import Path

import numpy as np

from . import live_combined_verify as combined, live_timed_verify as timed
from .record import require

credit = combined.credit
risk,stock = credit.risk,credit.stock
peak,combine = credit.peak,credit.combine
FILES = list(dict.fromkeys([*combined.FILES,*timed.FILES,Path(__file__).resolve()]))


def threshold(key):
    # Retain the tighter state tolerance for the extra #385 queue and shock rows.
    return min(credit.threshold(key),timed.threshold(key))


def parent(t,x,z,states,choices,terminal):
    """Inspect all sixteen children before comparing to the eight-way reduction."""
    m,n = t.m,len(x)
    y = timed.transition(t,x,z)
    kept = states.reshape(n,8,t.ns)
    future = y.reshape(-1,m.ns)
    policy = np.repeat(choices,2,axis=0)
    require(len(future)==len(policy)==16*n,'Paired support')
    f,errors,low,pay,margin,_ = credit.controls(t,future,policy)
    delivered = f['spot'].reshape(n,16)-z['forward'][:,None]
    errors.update(
        transfer=peak(pay.reshape(n,16,3)-z['h'][:,None,:]*delivered[:,:,None]),
        inherited=peak(kept[:,:,14:16]-z['h'][:,None,:2],kept[:,:,16]-z['forward'][:,None]),
        stock_link=peak(kept[:,:,18]-z['inv'][:,None]),
        transition=peak(y-m.successors(x,z),y[:,1::2]-kept),
        queue=peak(y[:,1::2,[0,23,24]]-kept[:,:,[0,23,24]]),
        shock=peak((kept[:,:,0]-kept[:,:,23])/m.now-m.primitive[0]*m.eps[None,1::2,0]),
        pair=peak(*(a[::2]-a[1::2] for k,a in f.items() if k!='collateral'),
                  np.maximum(0.,margin[1::2]-margin[::2])))
    if terminal:
        # Includes #400 Q, activation, cell duals, inventory and D consumption.
        combine(errors,combined.leaf(t,future,policy,f))

    values,wedge,discount = risk.pricing(m.p,z,f)
    compressed = {k:a[1::2] for k,a in f.items()}
    eta,credit_raw,credit_scaled,error = credit.debt(m,z,f)
    errors['dynamic_complement'] = error
    bond = z['bond_price'][:,None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:,0,None]/f['consumption'][:,0].reshape(n,16))**m.p.gamma[0]
    errors['bond_foc'] = peak(bond[:,[0,2]],bond[:,1]-eta,z['bond_price']-worker.mean(1))
    errors['valuation'] = peak(values-risk.src.values(m,z,compressed),values-risk.src.values(m,z,f))
    if t.mode=='near':
        prices,position = risk.intervals(z['h'],values,z['forward'],t.volume,t.unit)
        combine(errors,position)
    else:
        errors['free_futures'] = peak(wedge,values-z['forward'][:,None])
    delta,checks = credit.base.carry(t,x,z,future,f,wedge,discount)
    combine(errors,checks)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
    normalized,raw = stock.kkt(z['inv'],delta,m.qref,m.pref)
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(x,z,full,scaled,m.prob).reshape(n,m.nu)
        eq8 = m.conditions(x,z,compact,scaled,t.prob).reshape(n,m.nu)
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        if t.mode=='near':
            eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        submitted = t.equations(x,z,compressed,scaled)
        errors['fold_'+label] = peak(submitted[:,:m.nu]-eq)
        errors[label] = peak(eq,submitted)
    return errors,low


def tree(t,x,v):
    """Same returned diagnostics and layer counts as #415, with the #385 clock."""
    m = t.m
    require(t.ix in (1,3) and t.id==6 and t.mode in ('free','near') and
            not t.extra and t.closure=='worker' and t.consumption==9 and
            t.ns==m.ns==27 and t.nu==32 and m.nu==26 and m.npositive==24 and
            tuple(m.p.debt_floors)==(-.5,-.5,-.5) and m.c0.output>0. and m.p.beta>0.,
            'Fixed arrival tree, production and debt controls')
    center = timed.center(t)
    ix,label,family = timed.timed.alt.CASES[t.ix]
    expected = timed.timed.alt.loading(timed.timed.sc.CASES[ix][-1],label,family)
    require(np.array_equal(m.p.shock_scales,np.asarray(m.primitive)*[m.now,1.,1.,1.]) and
            abs(m.primitive[0]-expected)<=1e-12,'Pre-period energy and timed shock loading')
    d = len(v)-1
    require(d>0 and len(x)==d+1,'Dynamic and terminal layers')
    maximum,minimum = dict(initial=peak(t.s-center,t.s-x[0][0],x[0][0]-center)),{}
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
                combine(maximum,combined.leaf(t,a,b,z))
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
