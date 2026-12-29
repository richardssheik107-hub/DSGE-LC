"""Audit the old #819/#828 marginal book on one supplied collateral root."""
from pathlib import Path

import numpy as np

from . import dispatch_industry_third as third
from .record import ROOT, require

book = third.rows
TOL, EPS, OWNERS = third.TOL, third.EPS, third.OWNERS
peak = third.peak
FILES = list(dict.fromkeys([*third.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_newbook.py']))
SCREEN = book.rows.risk.screen
NEAR = SCREEN.risk


def _layout(t, x, v, j):
    m = t.m
    median = book.strip.live_interest.prior()['near']['median']
    require(type(j) is int and j in (1,2) and len(x) == len(v) == 5
            and (t.ix,t.mode,t.closure,t.extra,t.lam) == (1,'near','worker',False,1.)
            and (m.e,m.late,m.loss,m.pickup_r,m.title_excluded) == (.25,.25,.99,.09375,0.)
            and m.flex_k == m.u and m.c0.spot > 0. and m.c0.q > 0.
            and t.unit > 0. and t.volume > TOL and abs(t.volume/m.c0.q-median) < 1.e-12
            and np.array_equal(m.eps,book.rows.sequence.contingent.SIGNS)
            and np.array_equal(t.prob,np.full(8,1./8.))
            and np.array_equal(m.prob,np.full(16,1./16.)),
            'Original portfolio, accounting, closure and support')
    for d,n in enumerate((1,8,64,512,4096)):
        book.rows.real(x[d],(n,27))
        book.rows.real(v[d],(n,32))
    book.rows.same(book.rows.real(t.s,(27,))-x[0][0])
    sigma = m.p.shock_scales[3]
    require(sigma > 0. and abs(abs(x[0][0,3])-sigma)<=EPS,
            'One original collateral root sign')


def _cash(t, x, v, z):
    """The #819 near cash ledger with signed collateral left available to audit."""
    m,p = t.m,t.m.p
    old = book._positions(x[:,14:16])
    bonds = book._positions(x[:,11:14])
    payoff = (z['spot']-x[:,16])[:,None]*old
    due = (1.-m.late)*z['c']+m.late*x[:,5]
    early = m.e*due/m.loss
    bill = z['spot']*z['ds']+(1.-m.e)*x[:,19]*z['point_price']+early*z['advance_price']
    costs = sum(z[k] for k in ('cq','cj','extra','adjustment','storage'))
    inflow = np.column_stack((z['w']*z['nw'],
                      bill-p.storage_linear*early-costs-z['w']*z['q']/p.al,
                      z['pb']*z['yb']-z['nd']*z['w']-bill-z['ac']-z['dispatch_bill'],
                      np.zeros(len(x))))
    inflow[:,1:] += payoff
    remaining = bonds+inflow-z['consumption']-z['bond_price'][:,None]*z['next_bonds']
    coeff = p.collateral_bar*np.exp(x[:,3])
    quote = m.positive_anchor[4:7]*np.exp(v[:,4:7])
    require(min(quote.min(),x[:,16].min(),z['consumption'].min(),coeff.min()) > 0.,
            'Positive pricing and cash arguments')
    return dict(budget=peak(remaining,z['next_bonds'].sum(1)),
                quote=peak(quote-np.column_stack((z['spot'],z['forward'],z['bond_price']))),
                position=peak(z['h']-book._positions(v[:,24:26]),z['h'].sum(1)),
                bound=peak(z['collateral']-coeff,np.maximum(abs(old)-t.volume,0.),
                           np.maximum(abs(z['h'])-t.volume,0.)),
                payment=peak(payoff.sum(1)), transfer=payoff,
                slack=z['bond_price']*z['next_bonds'][:,3]-coeff*z['spot']*abs(z['h'][:,2]))


def _fold(n, full, saved):
    """#710: pair equality except collateral, and the same retained decisions."""
    require(full.keys()==saved.keys(), 'Common expanded and retained allocation schema')
    errors = []
    for k,a in full.items():
        tail = a.shape[1:]
        pair = book.rows.real(a,(16*n,*tail)).reshape(n,8,2,*tail)
        expected = book.rows.real(saved[k],(8*n,*tail)).reshape(n,8,*tail)
        errors.append(pair[:,:,1]-expected)
        if k != 'collateral':
            errors.append(pair[:,:,0]-pair[:,:,1])
    return peak(*errors)


def _two(t, x, v, z, saved_x, saved_v, saved):
    """Two-book opening with full cash and pricing tests on all immediate edges."""
    m,p,n,L = t.m,t.m.p,len(x),t.volume
    y = book.rows.real(m.successors(x,z),(n,16,27))
    full_x = y.reshape(n*16,27)
    full_v = np.repeat(saved_v,2,axis=0)
    full = t.allocation(full_x,full_v)
    retained = y[:,1::2]
    twins = retained-y[:,::2]
    fold = peak(_fold(n,full,saved),retained-saved_x.reshape(n,8,27),
                twins[:,:,:3],twins[:,:,4:],twins[:,:,3]-2.*p.shock_scales[3],
                y[:,:,17]-z['planned'][:,None])
    weights = third._weights(p,z['consumption'],full['consumption'],m.prob)
    compact = third._weights(p,z['consumption'],saved['consumption'],t.prob)
    mass = weights.sum(1)
    values = lambda a: (weights*a.reshape(n,16,1)).sum(1)/mass
    prices, forwards = (full[k].reshape(n,16) for k in ('spot','forward'))
    near, far = values(prices), values(forwards)
    F,H = z['forward'], far[:,2]
    require(min(F.min(),H.min(),prices.min(),forwards.min())>0.,'Positive real prices')
    d1,d2 = near-F[:,None],far-H[:,None]
    fval = lambda a: (compact*a.reshape(n,8,1)).sum(1)/compact.sum(1)
    fold = peak(fold,near-fval(saved['spot']),far-fval(saved['forward']),
                far-near-fval(saved['forward']-saved['spot']),mass-compact.sum(1))
    near_raw, wedge, sdf = NEAR.pricing(p,z,full)
    price_gap = (weights*(prices-F[:,None])[:,:,None]).sum(1)/mass
    exit_gap = (weights*(forwards-H[:,None])[:,:,None]).sum(1)/mass
    kernel = peak(near-near_raw,d1-price_gap,d2-exit_gap,mass-sdf.sum(1),
                  H-far[:,2])
    h = z['h']
    interval = h-np.clip(h+d1,-L,L)
    regret = L*abs(d1)-h*d1
    q = z['bond_price']
    room = z['next_bonds'][:,2]-p.debt_floors[2]
    physical = np.array([m.c0.spot,m.c0.q,m.c0.q])
    eq,_ = NEAR.intervals(h,near,F,L,t.unit)
    projected = NEAR.src.projected(h,F,near,L,t.unit)
    all_positions, price = NEAR.limit.projection(h+d1/t.unit,L)
    near_error = peak(interval,regret,h.sum(1),mass[:,[0,2]]-q[:,None],
                      np.minimum(room,q-mass[:,1]))
    spot_mean = prices.mean(1)
    cov = ((sdf-sdf.mean(1,keepdims=True))*(prices-spot_mean[:,None])[:,:,None]).sum(1)
    premium = spot_mean[:,None]-near_raw
    cons = full['consumption'].reshape(n,16,4)
    near_checks = dict(pair=peak(prices[:,::2]-prices[:,1::2],cons[:,::2]-cons[:,1::2],
                                spot_mean-prices[:,1::2].mean(1)),
                       valuation=peak(near_raw-NEAR.src.values(m,z,full),
                                      near_raw-NEAR.src.values(m,z,saved),premium+cov/sdf.sum(1),
                                      wedge-sdf.sum(1)*(near_raw-F[:,None])),
                       interval=peak(interval),regret=peak(regret),clearing=abs(h.sum(1)),
                       volume=peak(np.maximum(abs(h)-L,0.)),
                       projected=peak(h-all_positions,t.unit*price),raw=peak(eq,projected),
                       scaled=peak(eq/physical,projected/physical),fold_raw=peak(eq-projected),
                       fold_scaled=peak((eq-projected)/physical))
    gain,vertex,vertex_error = book._support(d1,d2,h,L)
    current,child = _cash(t,x,v,z),_cash(t,full_x,full_v,full)

    def group(a):
        return a.reshape(n,16,*a.shape[1:])

    expected = x[:,3,None]*p.shock_persistence[3]+p.shock_scales[3]*m.eps[:,3]
    payout = (prices-F[:,None])[:,:,None]*h[:,None,:]
    errors = dict(
        near_error=near_error, fold_error=fold, kernel_error=kernel, vertex_error=vertex_error,
        interior_near=abs(price_gap[:,2]), interior_far=abs(exit_gap[:,2]),
        budget_error=peak(current['budget'],group(child['budget']),y[:,:,11:14]-z['next_bonds'][:,None,:3]),
        position_error=peak(current['position'],group(child['position']),y[:,:,14:16]-h[:,None,:2]),
        payment_error=peak(current['payment'],group(child['payment']),group(child['transfer'])-payout),
        quote_error=peak(current['quote'],group(child['quote']),y[:,:,16]-F[:,None],
                         forwards[:,1::2]-saved['forward'].reshape(n,8)),
        bound_error=peak(current['bound'],group(child['bound']),y[:,:,3]-expected,
                         group(full['collateral'])-p.collateral_bar*np.exp(expected)))
    threshold = {key:(TOL if key in ('near_error','budget_error','interior_near','interior_far')
                      else EPS) for key in errors}
    errors.update({'near_'+k:x for k,x in near_checks.items()})
    threshold.update({'near_'+k:SCREEN.ck.threshold(k) for k in near_checks})
    invalid = np.logical_or.reduce([e>threshold[k] for k,e in errors.items()])
    eligible = abs(h[:,2]) < L-TOL
    slack = np.minimum(current['slack'],group(child['slack']).min(1))
    unsupported = (abs(gain)>TOL)|(abs(vertex)>TOL)
    return dict(F=F,H=H,P=z['spot'],d1=d1,d2=d2,weight=weights,y=full_x,child=full,
                child_slack=group(child['slack']).min(1),current_slack=current['slack'],
                eligible_F=eligible,slack=slack,invalid=invalid,owner_out=unsupported,
                supported=eligible & (slack>0.) & ~invalid & ~unsupported.any(1),
                errors=errors,gain=gain,vertex=vertex)


def _three(t, z, first, second, grandchild_v):
    """J uses H' on all sixteen native children, each priced on its own support."""
    m,L,n = t.m,t.volume,len(z['forward'])
    native,child = first['y'],first['child']
    native_y = book.rows.real(m.successors(native,child),(16*n,16,27))
    grandchild = grandchild_v.reshape(n,8,8,32)
    native_v = np.repeat(np.repeat(grandchild,2,axis=1),2,axis=2).reshape(-1,32)
    following = t.allocation(native_y.reshape(-1,27),native_v)
    w = third._weights(m.p,child['consumption'],following['consumption'],m.prob)[:,:,2]
    native_H = ((w*following['forward'].reshape(n*16,16)).sum(1)/w.sum(1)).reshape(n,16)
    native_F = child['forward'].reshape(n,16)
    weight = first['weight']
    third_value = (weight*native_H[:,:,None]).sum(1)/weight.sum(1)
    J = third_value[:,2]
    H = first['H']
    H8,F8 = (second[k].reshape(n,8) for k in ('H','F'))
    raw_shape, checks = third._revaluation(native_F,native_H,H,J,weight[:,:,2])
    folded = child['consumption'][1::2,1:].reshape(n,8,3)**(-np.asarray(m.p.gamma[1:]))
    folded_value = (folded*H8[:,:,None]).sum(1)/folded.sum(1)
    mark = (weight*(native_H-J[:,None])[:,:,None]).sum(1)/weight.sum(1)
    d3 = third_value-J[:,None]
    gains,vertex,vertex_error = third._vertices(first['d1'],first['d2'],d3,z['h'],L)
    pair = np.stack((np.log(F8/H[:,None]),np.log(H8/J[:,None])),axis=2)
    shape = pair[:,:,1]-pair[:,:,0]
    checks.update(
        fold=peak(native_H-np.repeat(H8,2,axis=1),native_F-np.repeat(F8,2,axis=1),
                  folded_value-third_value,raw_shape['u']-np.repeat(shape,2,axis=1)),
        decomp=peak(checks['decomp'],shape.mean(1)-raw_shape['risk']-raw_shape['jensen']),
        kernel=peak(mark-d3,mark[:,2]), vertex=vertex_error)
    invalid = np.logical_or.reduce([x>EPS for x in checks.values()])
    old_out = ~first['supported'] | (~second['supported']).reshape(n,8).any(1)
    eligible = (first['eligible_F'] & (first['slack']>0.) &
                (second['eligible_F'] & (second['slack']>0.)).reshape(n,8).all(1))
    owner_out = (abs(gains)>TOL)|(abs(vertex)>TOL)
    supported = eligible & ~old_out & ~invalid & ~owner_out.any(1)
    return pair, dict(J=J,supported=supported,eligible_F=eligible,invalid=invalid,
                      old_out=old_out,owner_out=owner_out,errors=checks,gain=gains,vertex=vertex,
                      slack=np.minimum(first['slack'],second['slack'].reshape(n,8).min(1)))


def _status(layer):
    ok = layer['supported']
    state = np.where(~layer['eligible_F'] | (layer['slack']<=0.),'unpriced',
                     np.where(layer['invalid'],'invalid',np.where(ok,'supported','unsupported')))
    return dict(n=len(ok),passed=bool(ok.all()),status=state.tolist(),supported=ok.tolist(),
                eligible_F=layer['eligible_F'].tolist(),invalid=layer['invalid'].tolist(),
                old_out=layer['old_out'].tolist() if 'old_out' in layer else None,
                min_collateral=float(layer['slack'].min()),collateral=layer['slack'].tolist(),
                owner_out={k:layer['owner_out'][:,i].tolist() for i,k in enumerate(OWNERS)},
                max_error={k:float(a.max()) for k,a in layer['errors'].items()},
                error={k:a.tolist() for k,a in layer['errors'].items()},
                gain=layer['gain'].tolist(),vertex=layer['vertex'].tolist())


def audit(t, x, v, j):
    """One rooted sign; return JSON-safe original gates and (8**j, 2) candidate moves.

    j is the exit layer. Repricing stays conditional on old near holdings,
    zero added holdings, original collateral and one common gross limit.
    A false support mask keeps the positive quote only as a candidate.
    The caller owns original full economic solutions and information timing.
    """
    _layout(t,x,v,j)
    z = [t.allocation(x[d],v[d]) for d in (j-1,j,j+1)]
    first = _two(t,x[j-1],v[j-1],z[0],x[j],v[j],z[1])
    second = _two(t,x[j],v[j],z[1],x[j+1],v[j+1],z[2])
    moves, third_book = _three(t,z[0],first,second,v[j+1])
    require(np.isfinite(moves).all() and
            all(np.isfinite(a).all() for g in (first,second,third_book) for a in g['errors'].values()),
            'Finite submitted price and audit results')
    return dict(
        passed=bool(third_book['supported'].all()), j=j, collateral_sign=int(np.sign(x[0][0,3])),
        repricing=moves.reshape(8**j,2).tolist(),
        supported=np.repeat(third_book['supported'],8).tolist(),
        opening={**{k:first[k].tolist() for k in ('P','F','H')},'J':third_book['J'].tolist()},
        exit={k:second[k].tolist() for k in ('P','F','H')},
        layers=dict(opening_two=_status(first),exit_two=_status(second),opening_three=_status(third_book)))
