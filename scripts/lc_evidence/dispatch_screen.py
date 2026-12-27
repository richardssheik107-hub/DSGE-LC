"""#606. Expand every parent to 16 children and audit the changed physical ledger."""
from pathlib import Path
import numpy as np

from . import (dispatch_model as model, dispatch_derivative as derivative,
               dispatch_leaf as leaf, dispatch_accounts as accounts,
               delivery_memory_verify as old, delivery_signed_audit as signed)
from .record import require

FILES = list(dict.fromkeys([*model.FILES,*derivative.FILES,*accounts.FILES,*leaf.FILES,
                           *old.FILES,Path(__file__).resolve()]))
ck, arrival = old.ck, old.arrival
credit,risk,stock,timed = ck.credit,ck.risk,ck.stock,ck.timed
peak,combine = ck.peak,ck.combine


# Adapted from the #441 audit. Use the new accounts even for off-kernel
# negative collateral twins, and independently rebuild both order rows.
def parent(t,x,z,states,choices,terminal):
    """Inspect all sixteen children before comparing to the eight-way reduction."""
    m,n = t.m,len(x)
    y = timed.transition(t,x,z)
    kept = states.reshape(n,8,t.ns)
    future = y.reshape(-1,m.ns)
    policy = np.repeat(choices,2,axis=0)
    require(len(future)==len(policy)==16*n,'Paired support')
    f,errors,low,pay,margin,_ = accounts.controls(t,future,policy)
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
    errors['paid_carry'] = peak(f['held_old'].reshape(n,16)-z['held'][:,None])
    if terminal:
        # Includes #400 Q, activation, cell duals, inventory and D consumption.
        combine(errors,leaf.leaf(t,future,policy,f))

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
        combine(errors,derivative.check(m,x,z,full,eq,scaled))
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


def check_sign(t, x, v, key, sign, fraction):
    m, H = t.m, len(v)-1
    expected = signed._opening(t, key['cover'], sign)
    expected[[0,23]] += key['delta'][0]
    expected[1] += key['delta'][1]
    expected[17] = key['ratio']*m.c0.q
    reserve = m.e*m.c0.commitment/m.loss
    paid = m.pickup_r*m.c0.commitment
    x0 = x[0][0]
    measured = x0[18]+(1.-m.title_excluded*m.tau)*reserve+(1.-m.title_excluded)*paid
    expected[18] = key['cover']*m.c0.q - (1.-m.title_excluded*m.tau)*reserve-(1.-m.title_excluded)*paid
    maximum = dict(initial=peak(t.s-x0, x0-expected, measured-key['cover']*m.c0.q))
    minimum, branches = {}, 0
    for j,(a,b) in enumerate(zip(x,v,strict=True)):
        require(a.shape==(8**j,27) and b.shape==(8**j,32) and
                np.isfinite(a).all() and np.isfinite(b).all(), 'Complete layers')
        width = 768 if j==H else 80
        for i in range(0,len(b),width):
            sl = slice(i,i+width)
            z,e,l,*_ = accounts.controls(t,a[sl],b[sl])
            combine(maximum,e)
            combine(minimum,l,True)
            if j==H:
                combine(maximum,leaf.leaf(t,a[sl],b[sl],z))
                continue
            sub = slice(8*i,8*(i+width))
            y,u = x[j+1][sub],v[j+1][sub]
            e,l = parent(t,a[sl],z,y,u,j+1==H)
            e.update(transition_plan=peak(y[:,17].reshape(-1,8)-z['planned'][:,None]),
                     shock_all=signed._innovation_error(m,a[sl],y))
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
    require(branches==16*(8**H-1)//7 and all(np.isfinite(list(q.values())).all()
            for q in (maximum,minimum)), 'No silent non-finite residual')
    # Apply the original state cutoffs to additional transition identities.
    tol = lambda k: ck.threshold({'transition_plan':'transition','shock_all':'shock',
                                  'paid_carry':'transition'}.get(k,k))
    failed = {k:f for k,f in maximum.items() if f>tol(k)}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    limit = t.measure(x,v)['limit']
    margins = arrival.s.d.margins(t,x,v)
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign, fraction=fraction, branches=branches, passed=bool(ok),
                failed=failed, bad=bad, maxima=maximum, minima=minimum,
                limit=limit, margins=margins)


def verify(t,x,v,key,fraction=1.):
    old.informed._index(key['sign'],range(1,16,2))
    original = t.s
    rows = []
    try:
        for sign in (key['sign'],key['sign']-1):
            state = old.root(t,key['cover'],sign,key['ratio'],key['delta'])
            t.s = model.opening(t.m,state)
            rebuilt = arrival.b.states(t,v)
            for j,(saved,layer) in enumerate(zip(x,rebuilt,strict=True)):
                correction = np.zeros_like(layer)
                if sign != key['sign']:
                    correction[:,3] = 2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                arrival.rr.close(saved-layer,correction,arrival.b.K['state'])
            rows.append(check_sign(t,rebuilt,v,key,sign,fraction))
    finally:
        t.s = original
    return rows
