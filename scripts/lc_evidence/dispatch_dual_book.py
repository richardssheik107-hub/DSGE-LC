"""Independent #819/#828 eligibility and two same-code repricings for dual stocks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_industry_newbook as original
from .record import require


third, book, SCREEN, NEAR = original.third, original.book, original.SCREEN, original.NEAR
TOL, EPS, OWNERS, peak = original.TOL, original.EPS, original.OWNERS, original.peak
FILES = list(dict.fromkeys([*original.FILES, Path(__file__).resolve()]))
NS, NU = 29, 34
NS_BASE, NU_BASE = 27, 32
K, NATIVE = 8, 16


def _layout(t, x, v, j):
    """Preserve D's economic layout while accepting the two appended states and controls."""
    require(len(x) == len(v) == 5, 'Original five dated layers')
    for level, (state, control) in enumerate(zip(x, v, strict=True)):
        book.rows.real(state, (K**level, NS))
        book.rows.real(control, (K**level, NU))
    book.rows.same(book.rows.real(t.s, (NS,))-x[0][0])
    core = t.core
    old = SimpleNamespace(**{k:getattr(core, k) for k in (
        'm', 'ix', 'mode', 'closure', 'extra', 'lam', 'prob', 'unit', 'volume')},
        s=t.s[:NS_BASE])
    original._layout(old, [a[:,:NS_BASE] for a in x], [a[:,:NU_BASE] for a in v], j)


def _carry(t, x, v, z):
    """Independently reconstruct goods use and the one common warehouse bill."""
    n = len(x)
    m, p = t.core.m, t.core.m.p
    opened = book.rows.real(z['buyer_open'], (n, 2))
    stock = book.rows.real(z['buyer_stock'], (n, 2))
    use = book.rows.real(z['buyer_use'], (n, 2))
    fee = book.rows.real(z['buyer_fee'], (n,))
    arrivals = np.column_stack((z['ds'],z['picked']))
    total = stock.sum(axis=1)
    return peak(opened-x[:,NS_BASE:], stock-m.qref*v[:,NU_BASE:],
                use-arrivals-p.inventory_survival*opened+stock,
                fee-p.storage_linear*total-.5*p.storage_quadratic*total**2,
                np.minimum(opened, 0.), np.minimum(stock, 0.),
                np.minimum(use, 0.), np.minimum(fee, 0.))


def _successors(t, x, z):
    return book.rows.real(t.native(x,z), (len(x), NATIVE, NS))


def _cash(t, x, v, z):
    """The #819 near cash ledger with signed collateral left available to audit."""
    m,p = t.core.m,t.core.m.p
    old = book._positions(x[:,14:16])
    bonds = book._positions(x[:,11:14])
    payoff = (z['spot']-x[:,16])[:,None]*old
    due = (1.-m.late)*z['c']+m.late*x[:,5]
    early = m.e*due/m.loss
    bill = z['spot']*z['ds']+(1.-m.e)*x[:,19]*z['point_price']+early*z['advance_price']
    costs = sum(z[k] for k in ('cq','cj','extra','adjustment','storage'))
    fee = book.rows.real(z['buyer_fee'], (len(x),))
    inflow = np.column_stack((z['w']*z['nw'],
                      bill-p.storage_linear*early-costs-z['w']*z['q']/p.al,
                      z['pb']*z['yb']-z['nd']*z['w']-bill-z['ac']-z['dispatch_bill']-fee,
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
                bound=peak(z['collateral']-coeff,np.maximum(abs(old)-t.core.volume,0.),
                           np.maximum(abs(z['h'])-t.core.volume,0.)),
                payment=peak(payoff.sum(1)), transfer=payoff,
                slack=z['bond_price']*z['next_bonds'][:,3]-coeff*z['spot']*abs(z['h'][:,2]))


def _two(t, x, v, z, saved_x, saved_v, saved):
    """Two-book opening with full cash and pricing tests on all immediate edges."""
    m,p,n,L = t.core.m,t.core.m.p,len(x),t.core.volume
    y = _successors(t,x,z)
    full_x = y.reshape(n*NATIVE,NS)
    full_v = np.repeat(saved_v,2,axis=0)
    full = t.allocation(full_x,full_v)
    retained = y[:,1::2]
    twins = retained-y[:,::2]
    fold = peak(original._fold(n,full,saved),retained-saved_x.reshape(n,K,NS),
                retained-book.rows.real(t.move(x,z),(n,K,NS)),
                y[:,:,NS_BASE:]-z['buyer_stock'][:,None,:],
                twins[:,:,:3],twins[:,:,4:],twins[:,:,3]-2.*p.shock_scales[3],
                y[:,:,17]-z['planned'][:,None])
    weights = third._weights(p,z['consumption'],full['consumption'],m.prob)
    compact = third._weights(p,z['consumption'],saved['consumption'],t.core.prob)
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
    eq,_ = NEAR.intervals(h,near,F,L,t.core.unit)
    projected = NEAR.src.projected(h,F,near,L,t.core.unit)
    all_positions, price = NEAR.limit.projection(h+d1/t.core.unit,L)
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
                       projected=peak(h-all_positions,t.core.unit*price),raw=peak(eq,projected),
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
        inventory_error=peak(_carry(t,x,v,z),group(_carry(t,full_x,full_v,full)),
                             _carry(t,saved_x,saved_v,saved).reshape(n,K)),
        interior_near=abs(price_gap[:,2]), interior_far=abs(exit_gap[:,2]),
        budget_error=peak(current['budget'],group(child['budget']),y[:,:,11:14]-z['next_bonds'][:,None,:3]),
        position_error=peak(current['position'],group(child['position']),y[:,:,14:16]-h[:,None,:2]),
        payment_error=peak(current['payment'],group(child['payment']),group(child['transfer'])-payout),
        quote_error=peak(current['quote'],group(child['quote']),y[:,:,16]-F[:,None],
                         forwards[:,1::2]-saved['forward'].reshape(n,8)),
        bound_error=peak(current['bound'],group(child['bound']),y[:,:,3]-expected,
                         group(full['collateral'])-p.collateral_bar*np.exp(expected)))
    threshold = {key:(TOL if key in ('near_error','budget_error','interior_near','interior_far','inventory_error')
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
    m,L,n = t.core.m,t.core.volume,len(z['forward'])
    native,child = first['y'],first['child']
    native_y = _successors(t,native,child)
    grandchild = grandchild_v.reshape(n,K,K,NU)
    native_v = np.repeat(np.repeat(grandchild,2,axis=1),2,axis=2).reshape(-1,NU)
    following_x = native_y.reshape(-1,NS)
    following = t.allocation(following_x,native_v)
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
    carried = (native_y[:,:,NS_BASE:]-child['buyer_stock'][:,None,:]).reshape(n,NATIVE,NATIVE,2)
    checks.update(
        fold=peak(native_H-np.repeat(H8,2,axis=1),native_F-np.repeat(F8,2,axis=1),
                  folded_value-third_value,raw_shape['u']-np.repeat(shape,2,axis=1),
                  carried),
        decomp=peak(checks['decomp'],shape.mean(1)-raw_shape['risk']-raw_shape['jensen']),
        kernel=peak(mark-d3,mark[:,2]), vertex=vertex_error)
    checks['inventory'] = peak(_carry(t,following_x,native_v,following).reshape(n,NATIVE**2))
    invalid = np.logical_or.reduce([x>(TOL if key=='inventory' else EPS) for key,x in checks.items()])
    old_out = ~first['supported'] | (~second['supported']).reshape(n,8).any(1)
    eligible = (first['eligible_F'] & (first['slack']>0.) &
                (second['eligible_F'] & (second['slack']>0.)).reshape(n,8).all(1))
    owner_out = (abs(gains)>TOL)|(abs(vertex)>TOL)
    supported = eligible & ~old_out & ~invalid & ~owner_out.any(1)
    return pair, dict(J=J,supported=supported,eligible_F=eligible,invalid=invalid,
                      old_out=old_out,owner_out=owner_out,errors=checks,gain=gains,vertex=vertex,
                      slack=np.minimum(first['slack'],second['slack'].reshape(n,8).min(1)))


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
        layers=dict(opening_two=original._status(first),exit_two=original._status(second),opening_three=original._status(third_book)))


class _OriginalRoot:
    """A signed original root for reversion testing without rebinding the base tree."""

    def __init__(self,t):
        self.core = t.core
        self.s = t.s[:NS_BASE].copy()

    def __getattr__(self,k):
        return getattr(self.core,k)


def zero_reversion(t, x, v, j):
    """Verify the zero-stock audit against the unchanged original book on the same history."""
    _layout(t,x,v,j)
    require(all(not np.any(a[:,NS_BASE:]) and not np.any(b[:,NU_BASE:])
                for a,b in zip(x,v,strict=True)), 'Test the actual zero-stock embedding')
    states, controls = [a[:,:NS_BASE] for a in x], [b[:,:NU_BASE] for b in v]
    actual, expected = audit(t,x,v,j), original.audit(_OriginalRoot(t),states,controls,j)
    differences = []

    def numeric(a,b):
        a,b = np.asarray(a),np.asarray(b)
        require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
                'Comparable original quote coordinates')
        differences.append(float(abs(a-b).max()))

    for layer in (j-1,j,j+1):
        z = t.allocation(x[layer],v[layer])
        numeric(z['buyer_use'], np.column_stack((z['ds'],z['picked'])))
        numeric(z['buyer_fee'], np.zeros(len(x[layer])))
    for k in ('passed','j','collateral_sign','supported'):
        require(actual[k]==expected[k], 'The original quote eligibility must revert')
    numeric(actual['repricing'],expected['repricing'])
    for key in ('opening','exit'):
        require(actual[key].keys()==expected[key].keys(), 'Original same-code legs')
        for name,val in expected[key].items():
            numeric(actual[key][name],val)
    for key,old in expected['layers'].items():
        row = actual['layers'][key]
        for k in ('passed','n','status','supported','eligible_F','invalid','old_out','owner_out'):
            require(row[k]==old[k], 'Original quote, collateral, and owner status')
        for k in ('collateral','min_collateral','gain','vertex'):
            numeric(row[k],old[k])
        for k,val in old['error'].items():
            numeric(row['error'][k],val)
        for name in set(row['error'])-set(old['error']):
            require(name in ('inventory','inventory_error'), 'Only appended stock checks')
            numeric(row['error'][name],np.zeros_like(row['error'][name]))
    result = max(differences)
    require(result<=EPS, 'Same original two-leg readout and row errors at zero stocks')
    return result
