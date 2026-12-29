"""#803. Check the full D conditional kernel under the new technology.

Reuse the #606 native-sign accounting order and #772 signed opening.
Replace the old source-specific marginal products at both order dates.
"""
from pathlib import Path
import numpy as np

from . import (dispatch_buffer_audit as base, dispatch_pool_accounts as accounts,
               dispatch_pool_model as model, dispatch_pool_local as leaf)
from .record import require


old = base.old
FILES = list(dict.fromkeys([*base.FILES,*accounts.FILES,*model.FILES,*leaf.FILES,
                            Path(__file__).resolve()]))
peak,combine,ck = old.peak,old.combine,old.ck
credit,risk,stock,timed = old.credit,old.risk,old.stock,old.timed


def parent(t,x,v,z,states,choices,terminal):
    """Inspect all sixteen children before comparing to the eight-way reduction."""
    m,n = t.m,len(x)
    y = timed.transition(t.core,x,z)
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

    combine(errors,base.local._production(t.core,x,v,z,states,choices))
    errors['shock_all'] = old.signed._innovation_error(m,x,states)
    errors['transition_plan'] = peak(kept[:,:,17]-z['planned'][:,None])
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
    delta,checks = credit.base.carry(t.core,x,z,future,f,wedge,discount)
    combine(errors,checks)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
    independently = accounts.dynamic(t,x,z,full)
    combine(errors,accounts.dynamic_errors(t,x,z,full))
    errors['holding_direct'] = peak(independently['E18']-delta)
    normalized,raw = stock.kkt(z['inv'],delta,m.qref,m.pref)
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(x,z,full,scaled,m.prob).reshape(n,m.nu)
        # The original source-specific marginal products do not enter.
        for j,k,scale in ((5,'E05',m.c0.spot),(20,'E20',m.pref)):
            eq[:,j] = independently[k]/(scale if scaled else 1.)
        eq8 = m.conditions(x,z,compact,scaled,t.prob).reshape(n,m.nu)
        eq8[:,5],eq8[:,20] = t.order_rows(x,z,compressed,scaled)
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        if t.mode=='near':
            eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        submitted = t.equations(x,z,compressed,scaled)
        complete = np.column_stack((eq,base._cells(m,z)))
        errors['fold_'+label] = peak(submitted-complete)
        errors[label] = peak(complete,submitted)
    return errors,low


def _sign(t, X, V, key, sign):
    m,H = t.m,len(V)-1
    root = X[0][0]
    measured = root[18]+m.e*root[19]/m.loss+m.pickup_r*(root[19]-(1.-m.late)*root[5])/m.late
    maximum = dict(initial=peak(root-t.s,root-base._opening(t,key,sign)[:27],measured-key['cover']*m.c0.q))
    minimum, branches, margins = {}, 0, []
    for j,(a,b) in enumerate(zip(X,V,strict=True)):
        blocks = []
        width = 768 if j==H else 80
        for i in range(0,len(b),width):
            sl = slice(i,i+width)
            z,e,l,*_ = accounts.controls(t,a[sl],b[sl])
            combine(maximum,e)
            combine(minimum,l,True)
            blocks.append((credit.slack(m,z),z['fee']-m.share*z['U'],z['fee'],z['inv']))
            if j==H:
                combine(maximum,leaf.leaf(t,a[sl],b[sl],z))
                continue
            sub = slice(8*i,8*(i+width))
            e,l = parent(t,a[sl],b[sl],z,X[j+1][sub],V[j+1][sub],j+1==H)
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
        margins.append(base._margins(m,j,blocks))
    limit = float(t.measure(X,V)['limit'])
    require(branches==16*(8**H-1)//7 and np.isfinite(limit) and all(
            np.isfinite(list(r.values())).all() for r in (maximum,minimum,*margins)),
            'Every edge and margin checked')
    failed = {k:f for k,f in maximum.items() if f>ck.threshold(base.ALIASES.get(k,k))}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign,fraction=1.,branches=branches,passed=bool(ok),
                failed=failed,bad=bad,maxima=maximum,minima=minimum,limit=limit,margins=margins)


def verify(t, X, V, key):
    """Inside BOTH, audit a complete #803 candidate twice without modifying its controls."""
    old.old.informed._index(key['sign'],range(1,16,2))
    require(t.alpha in (0.,1.) and len(X)==len(V)==5,'Only original and actual technical endpoints')
    for j,(x,v) in enumerate(zip(X,V,strict=True)):
        require(x.shape==(8**j,27) and v.shape==(8**j,32) and
                np.isfinite(x).all() and np.isfinite(v).all(),'No missing branches')
    saved = t.s
    signs = (key['sign'],key['sign']-1)
    rows = []
    try:
        for side,sign in enumerate(signs):
            expected = base._opening(t,key,sign)[:27]
            if not side:
                require(peak(saved-expected,X[0][0]-expected) <= ck.threshold('initial'),
                        'Same pre-shock history, plant titles and receipts')
            t.s = expected
            rebuilt = old.arrival.b.states(t,V)
            for j,(given,layer) in enumerate(zip(X,rebuilt,strict=True)):
                diff = given-layer
                diff[:,3] -= side*2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                old.arrival.rr.close(diff,0.,old.arrival.b.K['state'])
            rows.append(_sign(t,rebuilt,V,key,sign))
    finally:
        t.s = saved
    require(tuple(r['sign'] for r in rows) == signs, 'Both original collateral endpoints')
    return rows
