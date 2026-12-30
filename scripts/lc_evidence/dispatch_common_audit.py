"""Full nonlinear common-use audit on the original signed #803 support."""
from pathlib import Path

import numpy as np

from . import (dispatch_common_accounts as accounts, dispatch_common_leaf as leaf,
               dispatch_common_model as model, dispatch_local_audit as local,
               dispatch_buffer_audit as buffer, dispatch_screen as old)
from .record import require


FILES = list(dict.fromkeys([*buffer.FILES, *local.FILES, *accounts.FILES, *leaf.FILES,
                            *model.FILES, Path(__file__).resolve()]))
peak, combine, ck = old.peak, old.combine, old.ck
credit, risk, stock = old.credit, old.risk, old.stock
_opening, _margins, _cells = buffer._opening, buffer._margins, buffer._cells
ALIASES = dict(buffer.ALIASES, native='transition', link_order='transition')


def _layout(t, X, V, key):
    buffer._layout(t, X, V, key)
    p = t.m.p
    require(t.level == 1. and t.pool.alpha == 1. and t.pool.core is t.core and
            t.pool.m is t.m and (p.alpha_s, p.alpha_c, p.beta, p.gamma[2]) == (.15, .10, .99, 2.),
            'Original #803 technology and buyer utility with storage fully active')


def _terms(m, z, prior, older, opening):
    """Date invoices by cohorts. Only actual use has a common marginal product."""
    p, a, l, r = m.p, m.loss, m.late, m.pickup_r
    due = (1.-l)*prior+l*older
    X = due-r*prior+a*r*older
    f, stock_now = z['ds'], z['buyer_stock']
    T = f+X+a*opening-stock_now
    require(T.shape == f.shape == z['buyer_use'].shape and
            min(f.min(),X.min(),T.min(),z['consumption'][...,2].min()) > 0.,
            'Strict receipts, production use and buyer consumption')
    mu = (p.alpha_s+p.alpha_c)*z['pb']*z['yb']/T
    extra = np.maximum(f-m.c0.flexible, 0.)
    price = z['spot']+m.flex_k*extra
    point = z['spot']+m.tau*z['charge']
    advance = point-m.share*z['U']+p.storage_linear
    shadow = z['shadow_due']+p.beta*a*r/l*mu
    checks = dict(
        dispatch_pickup=peak(z['picked']-X,z['due']-due,z['held']-r*prior,z['held_old']-r*older),
        dispatch_prices=peak(z['point_price']-point,z['advance_price']-advance,z['flex_price']-price),
        dispatch_costs=peak(z['ac']-.5*p.adjustment_c*(z['c']-prior)**2,
                            z['dispatch_bill']-p.storage_linear*r*prior-.5*m.flex_k*extra**2),
        dispatch_shadow=peak(z['queue_shadow']-shadow),
        dispatch_flex=peak(mu-price,z['pool_marginal_f']-mu,z['pool_marginal_l']-mu),
        buyer_material=peak(z['buyer_use']-T,z['pool_use']-T,z['buyer_open']-opening),
        buyer_fee_book=peak(z['buyer_fee']-(p.storage_linear+.5*p.storage_quadratic*stock_now)*stock_now),
        buyer_nonnegative=peak(np.minimum(opening,0.),np.minimum(stock_now,0.)))
    return mu, point, advance, shadow, checks


def orders(m, x, z, full):
    """Rebuild E05 and E20 with the new material balance at fixed storage."""
    l, r, p, a = m.late, m.pickup_r, m.p, m.loss
    prior, c = x[:,5], z['c']
    older = (x[:,19]-(1.-l)*prior)/l
    now, _, advance, shadow, checks = _terms(m,z,prior,older,x[:,27])
    later, point, _, next_shadow, second = _terms(
        m,full,c[:,None],prior[:,None],z['buyer_stock'][:,None])
    combine(checks,second)
    M = p.beta*(z['consumption'][:,None,2]/full['consumption'][:,:,2])**p.gamma[2]
    change = a*r/l
    queue = shadow+m.e*advance/a-(M*((1.+change)*later-(1.-m.e)*point)).mean(1)
    cost = (r+(1.-l)*change)*later+r*p.storage_linear
    gain = p.adjustment_c*(full['c']-c[:,None])+l*next_shadow
    order = p.adjustment_c*(c-prior)-(1.-l)*shadow+(M*(cost-gain)).mean(1)
    checks.update(E05=peak(order),E05_scaled=peak(order/m.c0.spot),
                  E20=peak(queue),E20_scaled=peak(queue/m.pref))
    return order, queue, now, later, checks


def buyer(m, z, full, discount, now, later):
    """Check one noncontingent store against sixteen utility-weighted uses."""
    j, p, n = z['buyer_stock'], m.p, len(now)
    require(j.shape == now.shape == (n,) and later.shape == (n,16) and
            discount.shape == (n,16,3), 'Native consumption and marginal axes')
    c, cn = z['consumption'][:,2], full['consumption'][:,:,2]
    M = p.beta*(c[:,None]/cn)**p.gamma[2]
    mc = now+p.storage_linear+p.storage_quadratic*j
    saving = p.inventory_survival*M*later
    gap = mc-saving.mean(1)
    direct = (mc/c**2-p.inventory_survival*p.beta*(later/cn**2).mean(1))*c**2
    q, g = j/m.qref, gap/m.pref
    raw, scaled = np.where(q<g,j,gap), np.minimum(q,g)
    checks = dict(buyer_kernel=peak(M/16.-discount[:,:,1]),
                  buyer_twins=peak(gap-(mc-saving[:,1::2].mean(1)),saving[:,::2]-saving[:,1::2]),
                  buyer_utility=peak(gap-direct),
                  buyer_complement=stock.validity(j,gap),
                  buyer_complement_scaled=stock.validity(q,g),
                  buyer_raw=peak(raw),buyer_scaled=peak(scaled))
    return raw, scaled, gap, checks


def _parent(t, x, v, z, states, choices, terminal):
    """Audit each collateral twin before taking a retained branch or conditional mean."""
    core, m, n = t.core, t.m, len(x)
    base = x[:,:27]
    original = old.timed.transition(core,base,z)
    next_j = np.repeat((v[:,32]*m.qref)[:,None],16,axis=1)
    y = np.concatenate((original,next_j[...,None]),axis=2)
    native = t.native(x,z)
    require(native.shape == y.shape == (n,16,28), 'Complete native successor panel')
    kept = states.reshape(n,8,28)
    future = y.reshape(-1,28)
    policy = np.repeat(choices,2,axis=0)
    require(len(future) == len(policy) == 16*n, 'Both signs at each address')
    f, errors, low, pay, margin, _ = accounts.controls(t,future,policy)
    delivered = f['spot'].reshape(n,16)-z['forward'][:,None]
    errors.update(
        native=peak(native-y,t.move(x,z)-y[:,1::2]),
        link_order=peak(native[:,:,5]-z['c'][:,None],
                        native[:,:,19]-((1.-m.late)*z['c']+m.late*x[:,5])[:,None]),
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
    order,queue,now,later,checks = orders(m,x,z,full)
    combine(errors,checks)
    j_raw,j_scaled,gap,checks = buyer(m,z,full,discount,now,later)
    errors['buyer_gradient'] = peak(gap-t.raw_gap(z,full),gap-t.raw_gap(z,compressed))
    combine(errors,checks)
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(base,z,full,scaled,m.prob).reshape(n,m.nu)
        # Rebuild both pooled order rows independently of the model's shadow slots.
        eq[:,5] = order/(m.c0.spot if scaled else 1.)
        eq[:,20] = queue/(m.pref if scaled else 1.)
        eq8 = m.conditions(base,z,compact,scaled,core.prob).reshape(n,m.nu)
        eq8[:,5],eq8[:,20] = t.pool.order_rows(base,z,compressed,scaled)
        raw5,raw20 = t.pool.order_rows(base,z,f,scaled)
        errors['dispatch_order_'+label] = peak(eq[:,5]-raw5,eq[:,20]-raw20)
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        complete = np.column_stack((eq,_cells(m,z),j_scaled if scaled else j_raw))
        submitted = t.equations(x,z,compressed,scaled)
        expanded = t.equations(x,z,f,scaled)
        require(submitted.shape == expanded.shape == complete.shape == (n,33) and
                all(np.isfinite(q).all() for q in (submitted,expanded,complete)), 'All dynamic equations')
        errors['fold_'+label] = peak(submitted-complete,expanded-complete)
        errors[label] = peak(complete,submitted,expanded)
    return errors,low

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
    identity = ('buyer_kernel','buyer_twins','buyer_gradient','buyer_link','buyer_utility',
                'buyer_material','buyer_fee_book','dispatch_flex','dispatch_pickup','dispatch_prices',
                'dispatch_costs','dispatch_shadow','dispatch_order_raw','dispatch_order_scaled',
                'fold_raw','fold_scaled','twins_raw','twins_scaled','leaf_match','leaf_buyer_book')
    def threshold(k):
        original = ck.threshold(ALIASES.get(k,k))
        return min(original,1.e-10) if k in identity else original
    failed = {k:f for k,f in maximum.items() if f>threshold(k)}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign,fraction=1.,branches=branches,passed=bool(ok),
                failed=failed,bad=bad,maxima=maximum,minima=minimum,limit=limit,margins=margins)


def verify(t, X, V, key):
    """Inside BOTH, audit a complete common-storage candidate twice without modifying its controls."""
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
