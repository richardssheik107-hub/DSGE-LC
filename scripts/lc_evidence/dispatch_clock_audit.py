"""Independent audit of mandatory buyer release on the original D calendar."""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as accounts, dispatch_buffer_audit as base, dispatch_leaf as baseline
from .record import ROOT, require


old = base.old
peak, combine, ck = old.peak, old.combine, old.ck
credit, risk, stock, timed = old.credit, old.risk, old.stock, old.timed
production = baseline.production
FILES = list(dict.fromkeys([*base.FILES,*accounts.FILES,*baseline.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_clock_audit.py']))
BUYER = ('buyer_open','buyer_stock','buyer_use','buyer_fee','buyer_value')


def _real(a, shape):
    return a.shape==shape and a.dtype.kind=='f' and np.isfinite(a).all()


def _inputs(t, x, v, leaf):
    """Read the purchases from the seller's mass balance and recover u from its control."""
    m,p = t.m,t.m.p
    a,l,r = p.inventory_survival,m.late,m.pickup_r
    require(len(x)>0 and _real(x,(len(x),29)) and _real(v,(len(x),33)) and
            np.isfinite(t.h) and 0.<=t.h<=1., 'Signed real clock states and controls')
    depth = x[:,28]
    require(np.isin(depth,np.arange(5)).all() and (np.all(depth==4) if leaf else np.all(depth<4)),
            'Integer layer and explicit terminal allocation')
    h = 0. if leaf else float(t.h)
    y = m.positive_anchor*np.exp(v[:,:24])
    q,c,w,P,bond = (y[:,i] for i in (0,2,3,4,6))
    due,last = x[:,19],x[:,5]
    older = (due-(1.-l)*last)/l
    held,held_old = r*last,r*older
    L = due-held+a*held_old
    reserve = m.e*((1.-l)*c+l*last)/a
    free = y[:,17]-m.qref
    f = q+a*x[:,18]-free-reserve-(1.-m.e)*due
    excess = np.maximum(f-m.c0.flexible,0.)
    pi = P+m.flex_k*excess
    u = pi*np.exp(v[:,32])
    J0 = x[:,27]
    J = h*f
    d = (1.-h)*f+a*J0
    fee = J*(p.storage_linear+.5*p.storage_quadratic*J)
    bill = p.storage_linear*held+.5*m.flex_k*excess**2
    require(min(f.min(),L.min(),d.min(),u.min(),pi.min(),w.min(),bond.min())>0.,
            'Strictly positive conditional purchases, use, wages and marginal values')
    return y,dict(f=f,L=L,J0=J0,J=J,d=d,pi=pi,u=u,fee=fee,bill=bill,held_old=held_old,
                  reserve=reserve)


def _static(t, x, v, z, leaf):
    """Independently compute allocation, net borrowing capacity and equilibrium cash."""
    m,p = t.m,t.m.p
    y,b = _inputs(t,x,v,leaf)
    q,w,P,bond = (y[:,i] for i in (0,3,4,6))
    cons = y[:,7:11]
    for name in BUYER:
        require(_real(z[name],(len(x),)),'One finite submitted clock field per node')
    turnover = b['u']*b['d']/p.alpha_s
    nd = p.labor_share*turnover/w
    yb = p.ab*p.fixed_factor**p.phi*nd**p.labor_share*b['d']**p.alpha_s*b['L']**p.alpha_c
    pb,p0 = turnover/yb,w/p.a0
    omega = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:,0]))
    output = yb*pb**p.epsilon/omega
    y0 = (1.-omega)*p0**(-p.epsilon)*output
    n0 = y0/p.a0
    nw = nd+n0+q/p.al
    index = (1.-omega)*p0**(1.-p.epsilon)+omega*pb**(1.-p.epsilon)-1.
    supply = w-p.labor_weight*nw**p.labor_elasticity_power*cons[:,0]**p.gamma[0]
    all_use = (cons.sum(1)+p.storage_linear*b['reserve']+b['fee']+b['bill']+
               sum(z[k] for k in ('cq','cj','ac','storage','adjustment','extra')))
    raw_cash = (p0*y0+turnover-all_use)/bond
    point = P+m.tau*z['charge']
    urgency = m.u*np.maximum(m.share*((1.-m.e)*x[:,19]+b['f'])-m.loss*x[:,18],0.)
    advance = point-m.share*urgency+p.storage_linear
    cash_D = (x[:,13]+x[:,15]*(P-x[:,16])+turnover-w*nd-P*b['f']-z['ac']-b['fee']-b['bill']
              -(1.-m.e)*x[:,19]*point-b['reserve']*advance)
    shadow = y[:,18]-m.pref+p.beta*m.loss*m.pickup_r/m.late*p.alpha_c*turnover/b['L']
    plant0 = x[:,18]+m.e*x[:,19]/m.loss+b['held_old']
    wanted = dict(buyer_open=b['J0'],buyer_stock=b['J'],buyer_use=b['d'],buyer_fee=b['fee'],
                  buyer_value=b['u'],ds=b['f'],picked=b['L'],flex_price=b['pi'],dispatch_bill=b['bill'],
                  nd=nd,yb=yb,pb=pb,p0=p0,omega=omega,output=output,y0=y0,n0=n0,nw=nw,queue_shadow=shadow)
    errors = {'clock_'+k:z[k]-v0 for k,v0 in wanted.items()}
    errors.update(tech=z['yb']-yb,flex=p.alpha_s*z['pb']*z['yb']-b['u']*b['d'],
                  labor=w*z['nd']-p.labor_share*z['pb']*z['yb'],
                  buyer_floor=np.minimum(np.minimum(b['J0'],z['buyer_stock']),0.),
                  buyer_balance=m.loss*b['J0']+z['ds']-z['buyer_stock']-z['buyer_use'],
                  joint_material=m.loss*(plant0+b['J0'])+q-z['plant_stock']-z['buyer_stock']-z['buyer_use']-b['L'],
                  clock_cash_W=cons[:,0]+bond*z['next_bonds'][:,0]-x[:,11]-w*nw,
                  clock_cash_D=cons[:,2]+bond*z['next_bonds'][:,2]-cash_D,
                  clock_raw_bond=z['raw_bond_sum']-raw_cash,
                  clock_consumption=np.max(abs(z['consumption']-cons),axis=1))
    clear = np.column_stack((index,supply,raw_cash))
    return errors,clear,cash_D-bond*p.debt_floors[2],output-all_use,b


def detail(t, x, v, z=None, *, leaf=False):
    """Nodewise original ledger plus independently recovered clock material and cash rows."""
    z = t.allocation(x,v,leaf=True) if leaf and z is None else (t.allocation(x,v) if z is None else z)
    rows,clear,limit,resources,b = _static(t,x,v,z,leaf)
    ledger = accounts.detail(t.core,x[:,:27],z)
    errors = dict(ledger['errors'])
    errors['E33.budget_D'] += b['fee']
    errors['bond_ledger'] += b['fee']
    errors['E38.final_resources_redundant_audit'] -= b['fee']
    errors.update(rows)
    acc = np.maximum.reduce([abs(x) for x in errors.values()])
    require(np.isfinite(acc).all(),'Finite signed accounts')
    strict = dict(ledger['dispatch_margins'],buyer_use=b['d'],buyer_value=b['u'],
                  buyer_submitted_use=z['buyer_use'],buyer_submitted_value=z['buyer_value'])
    return dict(ledger,errors=errors,acc=acc,dispatch_margins=strict,clear=clear,limit=limit,
                resources=resources,physical=b)


def _controls(t, x, v, terminal):
    """Read both cash proofs, including the actual receiving and holding costs."""
    m = t.m
    z = t.allocation(x,v,leaf=True) if terminal else t.allocation(x,v)
    ledger = detail(t,x,v,z,leaf=terminal)
    state = x[:,:27]
    margins = dict(ledger['margins'])
    signed,I,room = (margins.pop(k) for k in ('urgency','inv','debt_D'))
    lim,b = ledger['limit'],ledger['physical']
    cash = dict(z,ac=z['ac']+b['bill']+b['fee'])
    errors,margin,wealth,pay = risk.cash(t.core,state,cash)
    h = np.column_stack((v[:,24:26],-v[:,24:26].sum(1)))
    rush = z['hurry']
    early = b['reserve']
    errors.update(ledger=peak(ledger['acc']),position_columns=peak(z['h']-h),
                  volume=peak(np.maximum(abs(h)-t.core.volume,0.)),
                  debt_floor=peak(np.minimum(room,0.),room-credit.slack(m,z)),
                  debt_inherited=peak(np.minimum(x[:,11:14]-np.asarray(m.p.debt_floors),0.)),
                  credit_cash=peak(lim-z['consumption'][:,2]-z['bond_price']*room),
                  capacity=peak(np.minimum(z['space'],z['mult']),z['space']*z['mult'],
                                z['mult']-v[:,26:32]*m.c0.spot),
                  gross=peak(I+m.qref-m.positive_anchor[17]*np.exp(v[:,17])),
                  protected=peak(z['physical']-I-early,z['client']+z['earmarked']-early),
                  urgency=peak(signed-credit.base.urgency(m,state,z)),
                  rush=peak(rush-np.maximum(signed,0.),np.minimum(rush,rush-signed),
                            rush*(rush-signed),z['U']-m.u*rush),
                  no_charge=peak(np.where(signed<=0.,rush,0.),np.where(signed<=0.,z['U'],0.)),
                  shadow_control=peak(z['shadow_due']+m.pref-m.positive_anchor[18]*np.exp(v[:,18])))
    low = dict(collateral=float(margin.min()),wealth=float(wealth.min()),
               strict=float(np.minimum.reduce(list(margins.values())).min()),consumption_cap=float(lim.min()),
               dispatch_strict=float(np.minimum.reduce(list(ledger['dispatch_margins'].values())).min()))
    return z,errors,low,pay,margin,ledger


def _kernel(t, v, future):
    p,m = t.m.p,t.m
    n = len(v)
    size = np.size(future['buyer_use'])//n
    require(size in (8,16),'One complete retained or expanded conditional support')
    prob = t.prob if size==8 else m.prob
    f = {k:future[k].reshape(n,size) for k in ('buyer_use','yb','pb')}
    own = m.positive_anchor[9]*np.exp(v[:,9,None])
    c = future['consumption'].reshape(n,size,4)[:,:,2]
    require(min(c.min(),own.min(),*(a.min() for a in f.values()))>0.,'Positive conditional values')
    marginal = p.alpha_s*f['pb']*f['yb']/f['buyer_use']
    weights = (p.beta*prob)*(own/c)**p.gamma[2]
    return weights,marginal


def buyer(t, x, v, future):
    """Raw extra equation on all siblings, valuing next-period use in utility units."""
    _,b = _inputs(t,x,v,False)
    discount,u_next = _kernel(t,v,future)
    p,h = t.m.p,t.h
    G = p.storage_linear+p.storage_quadratic*b['J']
    return b['pi']+h*G-(1.-h)*b['u']-h*p.inventory_survival*(discount*u_next).sum(1)


def leaf(t, x, v, z=None, ledger=None):
    """Reconstruct the original 32 terminal conditions and the 33rd price condition."""
    core,m = t.core,t.m
    require(core.closure=='worker' and core.consumption==9 and
            np.array_equal(core.fixed,np.delete(np.arange(26),[3,4,7])), 'Original worker terminal rule')
    z = t.allocation(x,v,leaf=True) if z is None else z
    ledger = detail(t,x,v,z,leaf=True) if ledger is None else ledger
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:32]*m.c0.spot
    target = production.target(core,x[:,:27],y[:,4])
    q0 = m.positive_anchor[0]*np.exp(target[:,0])
    a0 = m.positive_anchor[19:22]*np.exp(target[:,19:22])
    now = production.marginal(m,x[:,:27],y,y[:,0],y[:,19:22],dual)
    goal = production.marginal(m,x[:,:27],y,q0,a0,np.zeros_like(dual))
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    quantity = now['mc']+now['credit']-goal['mc']-goal['credit']+curvature*(y[:,0]-q0)
    activation = now['entry']-goal['entry']
    delta = v[:,:26]-np.column_stack((target,np.broadcast_to(core.h[:2],(len(x),2))))
    delta[:,0],delta[:,19:22] = quantity/m.c0.spot,activation/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,target[:,9],ledger['limit'])
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = credit.stock.projected(target[:,17],m.positive_anchor[17],m.qref)
    cells = np.minimum(now['gap']/(m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]),dual/m.c0.spot)
    fixed = delta[:,core.fixed]
    b,clear = ledger['physical'],ledger['clear']
    price = b['pi']-b['u']
    reported = np.column_stack((clear,fixed,cells,price))
    scaled_report = np.column_stack((clear/np.array([1.,m.c0.wage,m.c0.output]),fixed,cells,price/m.pref))
    raw,scaled = (t.residual(x,v,child=None,scaled=s) for s in (False,True))
    require(_real(raw,v.shape) and _real(scaled,v.shape),'All 33 terminal rows')
    errors.update(leaf_raw=peak(raw,reported),leaf_scaled=peak(scaled,scaled_report),
                  leaf_match=peak(raw-reported,scaled-scaled_report),leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:,9]-delta[:,9],scaled[:,9]-delta[:,9]),
                  leaf_inventory=credit.stock.validity(z['inv'],gap),
                  leaf_target=peak(z['inv']-inv,v[:,17]-np.maximum(target[:,17],edge)),
                  leaf_holdings=peak(z['h']-core.h),leaf_quantity=peak(quantity),
                  leaf_quantity_scaled=peak(delta[:,0]),leaf_activity=peak(activation),
                  leaf_activity_scaled=peak(delta[:,19:22]),leaf_balance=peak(now['bill'],goal['bill']),
                  leaf_fee=peak(z['fee']-now['gross'],z['fee']-m.share*z['U']-now['net']),
                  leaf_cells=credit.stock.validity(now['gap'],dual),leaf_resources=peak(ledger['resources']),
                  leaf_clock=peak(price,price/m.pref,v[:,32],z['buyer_stock'],z['buyer_fee'],
                                  z['buyer_use']-b['f']-m.loss*b['J0']),leaf_ledger=peak(ledger['acc']))
    return errors


def _parent(t, x, v, z, ledger, states, choices, terminal):
    m,n,core = t.m,len(x),t.core
    previous = x[:,:27]
    physical = timed.transition(core,previous,z)
    Jnext = np.broadcast_to(ledger['physical']['J'][:,None],(n,16))
    age = np.broadcast_to(x[:,28,None]+1.,(n,16))
    y = np.concatenate((physical,Jnext[:,:,None],age[:,:,None]),axis=2)
    kept = states.reshape(n,8,29)
    future,policy = y.reshape(-1,29),np.repeat(choices,2,axis=0)
    f,errors,low,pay,margin,book = _controls(t,future,policy,terminal)
    payoff = f['spot'].reshape(n,16)-z['forward'][:,None]
    errors.update(transfer=peak(pay.reshape(n,16,3)-z['h'][:,None,:]*payoff[:,:,None]),
                  inherited=peak(kept[:,:,14:16]-z['h'][:,None,:2],kept[:,:,16]-z['forward'][:,None]),
                  transition=peak(physical-m.successors(previous,z),t.move(x,z)-kept,y[:,1::2]-kept),
                  transition_plan=peak(kept[:,:,17]-z['planned'][:,None]),
                  stock_link=peak(kept[:,:,18]-z['inv'][:,None]),
                  queue=peak(y[:,1::2,[0,23,24]]-kept[:,:,[0,23,24]]),
                  shock=peak((kept[:,:,0]-kept[:,:,23])/m.now-m.primitive[0]*m.eps[None,1::2,0]),
                  shock_all=old.signed._innovation_error(m,previous,states[:,:27]),
                  pair=peak(*(a[::2]-a[1::2] for k,a in f.items() if k!='collateral'),
                            np.maximum(0.,margin[1::2]-margin[::2])),
                  paid_carry=peak(f['held_old'].reshape(n,16)-z['held'][:,None]),
                  buyer_link=peak(f['buyer_open'].reshape(n,16)-Jnext,kept[:,:,27]-Jnext[:,1::2],
                                  kept[:,:,28]-age[:,1::2]))
    if terminal:
        combine(errors,leaf(t,future,policy,f,book))
    combine(errors,base.local._production(core,previous,v[:,:32],z,states[:,:27],choices[:,:32]))
    values,wedge,discount = risk.pricing(m.p,z,f)
    compressed = {k:a[1::2] for k,a in f.items()}
    eta,credit_raw,credit_scaled,errors['dynamic_complement'] = credit.debt(m,z,f)
    bond = z['bond_price'][:,None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:,0,None]/f['consumption'][:,0].reshape(n,16))**m.p.gamma[0]
    errors['bond_foc'] = peak(bond[:,[0,2]],bond[:,1]-eta,z['bond_price']-worker.mean(1))
    errors['valuation'] = peak(values-risk.src.values(m,z,compressed),values-risk.src.values(m,z,f))
    prices,position = risk.intervals(z['h'],values,z['forward'],core.volume,core.unit)
    combine(errors,position)
    delta,carry = credit.base.carry(core,previous,z,future[:,:27],f,wedge,discount)
    combine(errors,carry)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
    normalized,raw = stock.kkt(z['inv'],delta,m.qref,m.pref)
    clock = buyer(t,x,v,full)
    D,values_use = _kernel(t,v,full)
    errors.update(buyer_kernel=peak(D-discount[:,:,1]),
                  buyer_twins=peak(clock-buyer(t,x,v,compressed),values_use[:,::2]-values_use[:,1::2]),
                  buyer_raw=peak(clock),buyer_scaled=peak(clock/m.pref))
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(previous,z,full,scaled,m.prob).reshape(n,m.nu)
        order = old.derivative.check(m,previous,z,full,eq,scaled)
        del order['dispatch_flex']
        combine(errors,order)
        eq8 = m.conditions(previous,z,compact,scaled,core.prob).reshape(n,m.nu)
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        clear = ledger['clear']
        eq[:,:3] = clear/np.array([1.,m.c0.wage,m.c0.output]) if scaled else clear
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        expected = np.column_stack((eq,base._cells(m,z),clock/m.pref if scaled else clock))
        submitted = t.equations(x,z,compressed,scaled=scaled)
        require(_real(submitted,(n,33)),'All raw and scaled dynamic equations')
        errors['fold_'+label] = peak(submitted-expected)
        errors[label] = peak(submitted,expected)
    return errors,low


def _opening(t, key, sign, J):
    return np.r_[base._opening(t,key,sign)[:27],J,0.]


def _sign(t, X, V, key, sign):
    m = t.m
    root = X[0][0]
    measured = root[18]+m.e*root[19]/m.loss+m.pickup_r*(root[19]-(1.-m.late)*root[5])/m.late
    maximum = dict(initial=peak(root-t.s,root-_opening(t,key,sign,t.s[27]),measured-key['cover']*m.c0.q))
    minimum,branches,margins = {},0,[]
    for j,(x,v) in enumerate(zip(X,V,strict=True)):
        terminal = j==4
        blocks = []
        width = 768 if terminal else 80
        for i in range(0,len(v),width):
            sl = slice(i,i+width)
            z,e,l,_,_,ledger = _controls(t,x[sl],v[sl],terminal)
            combine(maximum,e)
            combine(minimum,l,True)
            blocks.append((credit.slack(m,z),z['fee']-m.share*z['U'],z['fee'],z['inv']))
            if terminal:
                combine(maximum,leaf(t,x[sl],v[sl],z,ledger))
                continue
            nxt = slice(8*i,8*(i+width))
            e,l = _parent(t,x[sl],v[sl],z,ledger,X[j+1][nxt],V[j+1][nxt],j==3)
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
        margins.append(base._margins(m,j,blocks))
    limit = max(maximum[k] for k in ('raw','scaled','leaf_raw','leaf_scaled'))
    require(branches==9360 and all(np.isfinite(list(q.values())).all() for q in (maximum,minimum,*margins)),
            'Every original edge and all clock rows are present')
    failed = {k:f for k,f in maximum.items() if f>ck.threshold(base.ALIASES.get(k,k))}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    ok = not failed and not bad and limit<=ck.threshold('raw') and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign,fraction=1.,branches=branches,passed=bool(ok),failed=failed,
                bad=bad,maxima=maximum,minima=minimum,limit=limit,margins=margins)


def verify(t, X, V, key):
    """Rebuild two signed roots, preserving the registered inherited buyer stock."""
    m,core = t.m,t.core
    old.old.informed._index(key['sign'],range(1,16,2))
    require(len(X)==len(V)==5 and (t.ns,t.nu)==(29,33) and core.m is m and core.clock is m and
            (core.ix,core.mode,core.ns,core.nu,core.lam,core.closure,core.extra)==(1,'near',27,32,1.,'worker',False) and
            (m.loss,m.p.inventory_survival,m.pickup_r,m.e,m.late,m.tau,m.title_excluded)==(.99,.99,.09375,.25,.25,.5,0.)
            and np.array_equal(m.prob,np.full(16,1./16)) and np.array_equal(t.prob,np.full(8,1./8)) and
            m.flex_k==m.u>0. and np.isfinite(t.h) and 0.<=t.h<=1.,'Original near tree and fixed clock')
    for j,(x,v) in enumerate(zip(X,V,strict=True)):
        require(_real(x,(8**j,29)) and _real(v,(8**j,33)) and (x[:,28]==j).all(),'All dated layers')
    saved = t.s
    require(_real(saved,(29,)) and saved[27]>=0. and saved[28]==0.,'Registered opening stock and layer')
    rows = []
    try:
        for side,sign in enumerate((key['sign'],key['sign']-1)):
            expected = _opening(t,key,sign,saved[27])
            if not side:
                require(peak(saved-expected,X[0][0]-expected)<=ck.threshold('initial'), 'Same signed opening')
            t.s = expected
            rebuilt = old.arrival.b.states(t,V)
            for j,(given,layer) in enumerate(zip(X,rebuilt,strict=True)):
                diff = given-layer
                require((layer[:,28]==j).all(),'Clock advances by one at every transition')
                diff[:,3] -= side*2.*m.p.shock_scales[3]*m.p.shock_persistence[3]**j
                old.arrival.rr.close(diff,0.,old.arrival.b.K['state'])
            rows.append(_sign(t,rebuilt,V,key,sign))
    finally:
        t.s = saved
    return rows
