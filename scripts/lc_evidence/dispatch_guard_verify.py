"""#610. Full 16-way marginal and stock audit with mandatory seller coverage."""
from pathlib import Path
import numpy as np
from . import (dispatch_model as model, dispatch_screen as previous,
               dispatch_guard as guard, dispatch_guard_leaf as leaf, dispatch_guard_kkt as kkt,
               dispatch_accounts as accounts, dispatch_derivative as derivative)
from .record import require

FILES = list(dict.fromkeys([*guard.FILES,*kkt.FILES,*previous.FILES,Path(__file__).resolve()]))
ck,arrival,signed = previous.ck,previous.arrival,previous.signed
credit,risk,timed = ck.credit,ck.risk,ck.timed
combine,peak = ck.combine,ck.peak

# Preserve the #606 support checks. Substitute the lower bound in signed
# physical units *before* aggregating the old complementary validity row.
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
    normalized,raw,updated,slack = kkt.assess(m,x,z,delta)
    checks.update(updated)
    combine(errors,checks)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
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
    return errors,low,slack,delta



def verify(t, X, V, key, fraction=1.):
    m = t.m
    previous.old.informed._layout(X,V)
    original, results = t.s, []
    try:
        for sign in (key['sign'], key['sign']-1):
            raw = previous.old.root(t,key['cover'],sign,key['ratio'],key['delta'])
            t.s = model.opening(m,raw)
            opening = signed._opening(t,key['cover'],sign)
            opening[[0,23]] += key['delta'][0]
            opening[1] += key['delta'][1]
            opening[17] = m.c0.q*key['ratio']
            opening[18] -= m.pickup_r*m.c0.commitment
            require(m.title_excluded==0., 'Seller test uses all on-site finished goods')
            states = arrival.b.states(t,V)
            maximum = {'initial':peak(t.s-opening, states[0][0]-opening,
                np.minimum(t.s[18]-guard.cover(m,t.s[19]),0.))}
            minimum,counts,branches = {},[],0
            for j,(a,b,saved) in enumerate(zip(states,V,X,strict=True)):
                offset = np.zeros_like(a)
                if sign!=key['sign']:
                    offset[:,3] = 2.*m.p.shock_scales[3]*m.p.shock_persistence[3]**j
                arrival.rr.close(saved-a,offset,arrival.b.K['state'])
                width = 768 if j==4 else 80
                touched = positive = 0
                for i in range(0,len(b),width):
                    sl = slice(i,i+width)
                    z,e,l,*_ = accounts.controls(t,a[sl],b[sl])
                    combine(maximum,e)
                    combine(minimum,l,True)
                    if j==4:
                        combine(maximum,leaf.leaf(t,a[sl],b[sl],z))
                        slack = z['inv']-guard.cover(m,z['due_next'])
                    else:
                        sub = slice(i*8,(i+width)*8)
                        y,u = states[j+1][sub],V[j+1][sub]
                        e,l,slack,g = parent(t,a[sl],z,y,u,j==3)
                        e.update(transition_plan=peak(y[:,17].reshape(-1,8)-z['planned'][:,None]),
                                 shock_all=signed._innovation_error(m,a[sl],y))
                        combine(maximum,e)
                        combine(minimum,l,True)
                        branches += len(slack)*16
                        positive += int((g>ck.threshold('raw')).sum())
                    touched += int((abs(slack)<=ck.threshold('raw')).sum())
                counts.append(dict(layer=j,n=len(b),binding=touched,positive=positive if j<4 else None))
            require(branches==9360 and all(np.isfinite(list(r.values())).all() for r in (maximum,minimum)),
                    'Full branch support and finite diagnostics')
            names = dict(transition_plan='transition',shock_all='shock',paid_carry='transition')
            failed = {k:v for k,v in maximum.items() if v>ck.threshold(names.get(k,k))}
            bad = {k:v for k,v in minimum.items() if v<=0.}
            limit = t.measure(states,V)['limit']
            margins = arrival.s.d.margins(t,states,V)
            ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
                r['nonpositive'] or r['over'] for r in margins)
            results.append(dict(sign=sign, fraction=fraction, branches=branches, passed=bool(ok),
                                failed=failed,bad=bad,maxima=maximum,minima=minimum,
                                limit=limit,margins=margins,counts=counts))
    finally:
        t.s = original
    return results
