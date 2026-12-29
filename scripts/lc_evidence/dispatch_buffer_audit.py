"""#772. Independent signed re-expansion for downstream physical inventory."""
from pathlib import Path

import numpy as np

from . import (dispatch_buffer_accounts as accounts, dispatch_buffer_leaf as leaf,
               dispatch_buffer_model as model, dispatch_local_audit as local,
               dispatch_screen as old)
from .record import require


FILES = list(dict.fromkeys([*old.FILES, *local.FILES, *accounts.FILES, *leaf.FILES,
                            *model.FILES, Path(__file__).resolve()]))
peak, combine, ck = old.peak, old.combine, old.ck
credit, risk, stock = old.credit, old.risk, old.stock
ALIASES = dict(transition_plan='transition', shock_all='shock', paid_carry='transition',
               buyer_link='transition', order_carry='transition', buyer_twins='pair')


def _layout(t, X, V, key):
    core, m = t.core, t.m
    old.old.informed._index(key['sign'], range(1, 16, 2))
    require(len(X) == len(V) == 5 and (t.ns, t.nu, t.delta) == (28, 33, .99) and m is core.m and
            (core.ix, core.mode, core.ns, core.nu, core.lam, core.closure, core.extra) ==
            (1, 'near', 27, 32, 1., 'worker', False) and core.clock is m and
            np.array_equal(t.prob, core.prob) and
            (m.e, m.late, m.tau, m.pickup_r, m.title_excluded) == (.25, .25, .5, .09375, 0.) and
            (m.loss, m.p.inventory_survival, m.p.storage_linear, m.p.storage_quadratic) ==
            (.99, .99, .02, .05) and m.flex_k == m.u > 0. and
            min(m.qref, m.pref, core.volume, core.unit) > 0. and
            np.array_equal(m.prob, np.full(16, 1./16)) and
            np.array_equal(core.prob, np.full(8, 1./8)), 'Intact D problem with one buyer store')
    for j,(a,b) in enumerate(zip(X,V,strict=True)):
        for y,width in ((a,28),(b,33)):
            require(y.shape == (8**j,width) and y.dtype == np.float64 and np.isfinite(y).all(),
                    'All original addresses and one buyer coordinate')


def _quote(m, z):
    """Actual use enters production. It is the purchase, not use, that incurs receiving costs."""
    f, use = z['ds'], z['buyer_use']
    price = z['spot']+m.flex_k*np.maximum(f-m.c0.flexible, 0.)
    require(min(f.min(), use.min(), price.min(), z['consumption'][...,2].min()) > 0.,
            'Positive purchases, use, marginal quote and consumption')
    marginal = m.p.alpha_s*z['pb']*z['yb']/use
    return price, peak(price-marginal, price-z['flex_price'])


def buyer(m, z, full, discount):
    """Use the full D kernel in utility units, independently of the compressed solver."""
    p, n = m.p, len(z['buyer_stock'])
    j = z['buyer_stock']
    now, err = _quote(m,z)
    later, err2 = _quote(m,full)
    require(later.shape == (n,16) and discount.shape == (n,16,3), 'Full pricing axes')
    M = p.beta*(z['consumption'][:,None,2]/full['consumption'][:,:,2])**p.gamma[2]
    local_cost = now+p.storage_linear+p.storage_quadratic*j
    savings = p.inventory_survival*M*later
    gap = local_cost-savings.mean(1)
    paired = local_cost-savings[:,1::2].mean(1)
    scaled, raw = stock.kkt(j,gap,m.qref,m.pref)
    q, g = j/m.qref, gap/m.pref
    checks = dict(dispatch_flex=max(err,err2),
                  buyer_kernel=peak(M/16.-discount[:,:,1]),
                  buyer_twins=peak(gap-paired,savings[:,::2]-savings[:,1::2]),
                  buyer_complement=stock.validity(j,gap),
                  buyer_complement_scaled=stock.validity(q,g),
                  buyer_raw=peak(raw),buyer_scaled=peak(scaled))
    return raw, scaled, gap, checks


def _cells(m, z):
    dual = z['mult']/m.c0.spot
    space = z['space']/(m.c0.q*np.r_[m.other,m.ded*m.mix])
    return np.minimum(dual,space)


def _parent(t, x, v, z, states, choices, terminal):
    """Audit each collateral twin before taking a retained branch or conditional mean."""
    core, m, n = t.core, t.m, len(x)
    base = x[:,:27]
    original = old.timed.transition(core,base,z)
    next_j = np.repeat((v[:,32]*m.qref)[:,None],16,axis=1)
    y = np.concatenate((original,next_j[...,None]),axis=2)
    kept = states.reshape(n,8,28)
    future = y.reshape(-1,28)
    policy = np.repeat(choices,2,axis=0)
    require(len(future) == len(policy) == 16*n, 'Both signs at each address')
    f, errors, low, pay, margin, _ = accounts.controls(t,future,policy)
    delivered = f['spot'].reshape(n,16)-z['forward'][:,None]
    errors.update(
        transfer=peak(pay.reshape(n,16,3)-z['h'][:,None,:]*delivered[:,:,None]),
        inherited=peak(kept[:,:,14:16]-z['h'][:,None,:2],kept[:,:,16]-z['forward'][:,None]),
        stock_link=peak(kept[:,:,18]-z['inv'][:,None]),
        transition=peak(original-m.successors(base,z),y[:,1::2]-kept),
        transition_plan=peak(kept[:,:,17]-z['planned'][:,None]),
        queue=peak(y[:,1::2,[0,23,24]]-kept[:,:,[0,23,24]]),
        shock=peak((kept[:,:,0]-kept[:,:,23])/m.now-m.primitive[0]*m.eps[None,1::2,0]),
        shock_all=old.signed._innovation_error(m,base,states[:,:27]),
        pair=peak(*(a[::2]-a[1::2] for k,a in f.items() if k!='collateral'),
                  np.maximum(0.,margin[1::2]-margin[::2])),
        paid_carry=peak(f['held_old'].reshape(n,16)-z['held'][:,None]),
        buyer_link=peak(kept[:,:,27]-z['buyer_stock'][:,None],
                        f['buyer_open'].reshape(n,16)-next_j))
    if terminal:
        combine(errors,leaf.leaf(t,future,policy,f))
    combine(errors,local._production(core,base,v[:,:32],z,states[:,:27],choices[:,:32]))
    values,wedge,discount = risk.pricing(m.p,z,f)
    compressed = {k:a[1::2] for k,a in f.items()}
    eta,credit_raw,credit_scaled,error = credit.debt(m,z,f)
    errors['dynamic_complement'] = error
    bond = z['bond_price'][:,None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:,0,None]/f['consumption'][:,0].reshape(n,16))**m.p.gamma[0]
    errors['bond_foc'] = peak(bond[:,[0,2]],bond[:,1]-eta,z['bond_price']-worker.mean(1))
    errors['valuation'] = peak(values-risk.src.values(m,z,compressed),values-risk.src.values(m,z,f))
    prices,position = risk.intervals(z['h'],values,z['forward'],core.volume,core.unit)
    combine(errors,position)
    delta,checks = credit.base.carry(core,base,z,future[:,:27],f,wedge,discount)
    combine(errors,checks)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
    normalized,raw = stock.kkt(z['inv'],delta,m.qref,m.pref)
    j_raw,j_scaled,gap,checks = buyer(m,z,full,discount)
    errors['buyer_gradient'] = peak(gap-t.raw_gap(z,full),gap-t.raw_gap(z,compressed))
    combine(errors,checks)
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(base,z,full,scaled,m.prob).reshape(n,m.nu)
        # The legacy derivative audit prices the original pickup cohorts and both
        # order rows. Replace only its obsolete assumption that use equals f.
        order = old.derivative.check(m,base,z,full,eq,scaled)
        del order['dispatch_flex']
        combine(errors,order)
        eq8 = m.conditions(base,z,compact,scaled,core.prob).reshape(n,m.nu)
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        complete = np.column_stack((eq,_cells(m,z),j_scaled if scaled else j_raw))
        submitted = t.equations(x,z,compressed,scaled)
        require(submitted.shape == complete.shape == (n,33), 'All dynamic equations')
        errors['fold_'+label] = peak(submitted-complete)
        errors[label] = peak(complete,submitted)
    return errors,low

def _margins(m, j, blocks):
    """Same strict-fee and D borrowing census as #606, using the new cash accounts."""
    debt, net, gross, inv = (np.concatenate(a) for a in zip(*blocks,strict=True))
    tol = old.arrival.s.d.deep.D['raw']
    return dict(month=j,n=len(debt),min_debt=float(debt.min()),net=float(net.min()),
                gross=float(gross.min()),over=int((debt < -tol).sum()),
                binding=int((abs(debt)<=tol).sum()),nonpositive=int((net<=0.).sum()),
                zero=int((abs(inv)<=tol).sum()))


def _opening(t, key, sign):
    m = t.m
    state = old.signed._opening(t.core,key['cover'],sign)
    state[[0,23]] += key['delta'][0]
    state[1] += key['delta'][1]
    state[17] = key['ratio']*m.c0.q
    state[18] -= m.pickup_r*m.c0.commitment
    base = old.old.root(t.core,key['cover'],sign,key['ratio'],key['delta'])
    require(peak(state-old.model.opening(m,base)) <= ck.threshold('initial'), 'Signed D opening')
    return np.r_[state,0.]


def _sign(t, X, V, key, sign):
    m,H = t.m,len(V)-1
    root = X[0][0]
    measured = root[18]+m.e*root[19]/m.loss+m.pickup_r*(root[19]-(1.-m.late)*root[5])/m.late
    maximum = dict(initial=peak(root-t.s,root-_opening(t,key,sign),measured-key['cover']*m.c0.q,root[27]))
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
            e,l = _parent(t,a[sl],b[sl],z,X[j+1][sub],V[j+1][sub],j+1==H)
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
        margins.append(_margins(m,j,blocks))
    limit = float(t.measure(X,V)['limit'])
    require(branches==16*(8**H-1)//7 and np.isfinite(limit) and all(
            np.isfinite(list(r.values())).all() for r in (maximum,minimum,*margins)),
            'Every edge and margin checked')
    failed = {k:f for k,f in maximum.items() if f>ck.threshold(ALIASES.get(k,k))}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign,fraction=1.,branches=branches,passed=bool(ok),
                failed=failed,bad=bad,maxima=maximum,minima=minimum,limit=limit,margins=margins)


def verify(t, X, V, key):
    """Inside BOTH, audit a complete #772 candidate twice without modifying its controls."""
    _layout(t,X,V,key)
    saved = t.s
    signs = (key['sign'],key['sign']-1)
    rows = []
    try:
        for side,sign in enumerate(signs):
            expected = _opening(t,key,sign)
            if not side:
                require(peak(saved-expected,X[0][0]-expected) <= ck.threshold('initial'),
                        'Same pre-shock history, plant titles and empty buyer opening')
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
