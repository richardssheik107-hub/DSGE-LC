"""Independent physical-recipe endpoint audit on the four-transition D tree."""
from pathlib import Path

import numpy as np

from . import dispatch_accounts as original, dispatch_buffer_audit as base
from . import dispatch_leaf as original_leaf
from . import dispatch_formula_model as model
from .record import ROOT, require


FILES = list(dict.fromkeys([*base.FILES, *original.FILES, *original_leaf.FILES, *model.FILES,
                            Path(__file__).resolve(),
                            *(ROOT/'tests'/name for name in (
                                'test_lc_dispatch_formula_audit.py','test_lc_dispatch_pool_accounts.py',
                                'test_lc_dispatch_pool_local.py','test_lc_dispatch_accounts.py',
                                'test_lc_dispatch_leaf.py'))]))
old = base.old
peak, combine, ck = old.peak, old.combine, old.ck
credit, risk, stock, timed = old.credit, old.risk, old.stock, old.timed
production = original_leaf.production
SHARE = .5848255649663064


def _array(v, shape):
    return v.shape == shape and v.dtype.kind == 'f' and np.isfinite(v).all()


def _endpoint(t):
    require(t.channel == 'full' and t.path in (0., 1.) and not np.iscomplexobj(t.path)
            and t.share == SHARE and t.alpha == float(t.path),
            'Only the registered exact full-path endpoints can be signed')
    p = t.m.p
    require((p.alpha_s,p.alpha_c,p.phi,p.epsilon) == (.15,.1,.15,1.5)
            and abs(p.labor_share-.6) < 1.e-14, 'Registered D exponents')


def _zero(submitted, native):
    require(submitted.shape == native.shape and submitted.dtype == native.dtype,
            'Original zero endpoint arrays')
    return 0. if submitted.tobytes() == native.tobytes() else max(1.,peak(submitted-native))


def _static(t, x, v, z):
    """Separate direct endpoint production, income and cash from model allocation."""
    _endpoint(t)
    m, p, n = t.m, t.m.p, len(x)
    require(n > 0 and _array(x,(n,27)) and _array(v,(n,32)), 'One real row per original node')
    m,p = t.m,t.m.p
    a,l,hold = m.loss,m.late,m.pickup_r
    y = m.positive_anchor*np.exp(v[:,:24])
    Q,C,w,P,bond = (y[:,i] for i in (0,2,3,4,6))
    cons,last,due = y[:,7:11],x[:,5],x[:,19]
    previous_order = (due-(1.-l)*last)/l
    inventory = m.e*((1.-l)*C+l*last)/a
    f = Q+a*x[:,18]-(y[:,17]-m.qref)-inventory-(1.-m.e)*due
    L = due-hold*last+a*hold*previous_order
    excess = np.maximum(f-m.c0.flexible,0.)
    pi = P+m.flex_k*excess
    require(min(f.min(),L.min(),w.min(),P.min(),bond.min(),pi.min())>0.,
            'Positive receipts, sale and input prices')
    s,c,n = p.alpha_s,p.alpha_c,p.labor_share
    U = f+L
    submitted_n = z['nd']
    require(_array(submitted_n,(len(x),)) and submitted_n.min()>0., 'Positive submitted labor')
    if t.path == 0.:
        revenue = pi*f/s
        N = n*revenue/w
        scale = p.ab*p.fixed_factor**p.phi*f**s*L**c
        product = scale*N**n
        primal = scale*submitted_n**n
        marginal = c*revenue/L
        receipts = s*revenue/f
        labor_value = n*revenue
        technology_balance = submitted_n-N
    else:
        nu = n/(1.-s-c)
        l0 = m.c0.commitment*(1.-(1.-a)*hold)
        u0 = m.c0.flexible+l0
        R1 = m.c0.spot*u0/SHARE
        N1 = nu*(1.-SHARE)*R1/m.c0.wage
        Y1 = R1/m.c0.price_b
        require(min(u0,R1,N1,Y1)>0., 'Positive physical calibration anchors')
        material = U/u0
        N = N1*material**(1./nu)
        product = Y1*material
        labor_end = (submitted_n/N1)**nu
        primal = Y1*np.minimum(material,labor_end)
        revenue = pi*U+w*N/nu
        marginal = receipts = pi
        labor_value = nu*(revenue-pi*U)
        technology_balance = labor_end-material

    pb,p0 = revenue/product,w/p.a0
    omega = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:,0]))
    output = product*pb**p.epsilon/omega
    y0 = (1.-omega)*p0**(-p.epsilon)*output
    nw = N+y0/p.a0+Q/p.al
    point = P+m.tau*z['charge']
    urgency = m.u*np.maximum(m.share*((1.-m.e)*due+f)-a*x[:,18],0.)
    advance = point-m.share*urgency+p.storage_linear
    bill = p.storage_linear*hold*last+.5*m.flex_k*excess**2
    due_shadow = y[:,18]-m.pref
    order_shadow = due_shadow+p.beta*a*hold/l*marginal

    operating = sum(z[k] for k in ('cq','cj','ac','storage','adjustment','extra'))
    expenses = operating+p.storage_linear*inventory+bill
    cash = (x[:,13]+x[:,15]*(P-x[:,16])+revenue-w*N-P*f
            -(1.-m.e)*due*point-inventory*advance-z['ac']-bill)
    raw_cash = (p0*y0+revenue-cons.sum(1)-expenses)/bond
    clear = np.column_stack(((1.-omega)*p0**(1.-p.epsilon)+omega*pb**(1.-p.epsilon)-1.,
                             w-p.labor_weight*nw**p.labor_elasticity_power*cons[:,0]**p.gamma[0],
                             raw_cash))
    wanted = dict(ds=f,picked=L,flex_price=pi,nd=N,yb=product,pb=pb,p0=p0,omega=omega,
                  output=output,y0=y0,n0=y0/p.a0,nw=nw,dispatch_bill=bill,
                  queue_shadow=order_shadow,pool_use=U,pool_marginal_f=receipts,pool_marginal_l=marginal)
    require(all(_array(z[k],(len(x),)) for k in wanted) and _array(z['next_bonds'],(len(x),4))
            and _array(z['consumption'],(len(x),4)) and _array(z['raw_bond_sum'],(len(x),)),
            'Complete finite submitted allocation')
    turnover = z['pb']*z['yb']
    errors = {'formula_'+k:z[k]-value for k,value in wanted.items()}
    expenses_by_recipe = (s+c+n)*turnover
    if t.path == 0.:
        allocated = f*z['pool_marginal_f']+L*z['pool_marginal_l']+w*submitted_n
    else:
        expenses_by_recipe = turnover
        allocated = f*z['pool_marginal_f']+L*z['pool_marginal_l']+w*submitted_n/nu
    if t.path == 0.:
        native = t.core.allocation(x,v)
        errors['zero_allocation'] = max(_zero(z[k],value) for k,value in native.items())
    errors.update(tech=z['yb']-primal,labor=w*submitted_n-labor_value,
                  flex=pi-z['pool_marginal_f'],queue_shadow=z['queue_shadow']-order_shadow,
                  formula_balance=technology_balance,formula_revenue=turnover-revenue,
                  formula_valuation=allocated-expenses_by_recipe,
                  formula_combiner=z['p0']*z['y0']+turnover-z['output']*(1.+clear[:,0]),
                  formula_bond=z['raw_bond_sum']-raw_cash,
                  formula_cash_W=cons[:,0]+bond*z['next_bonds'][:,0]-x[:,11]-w*nw,
                  formula_cash_D=cons[:,2]+bond*z['next_bonds'][:,2]-cash,
                  formula_consumption=np.max(abs(z['consumption']-cons),axis=1))
    return errors,clear,cash-bond*p.debt_floors[2],output-cons.sum(1)-expenses


def static(t, x, v, z=None):
    """Return off-equilibrium endpoint reconstruction errors without requiring market clearing.

    The F cash residual equals minus the unprojected bond clearance off a
    solution because its submitted holding already clears the bond quantity.
    """
    _endpoint(t)
    z = t.allocation(x,v) if z is None else z
    expected, _, _, resources = _static(t,x,v,z)
    ledger = original.detail(t.core,x,z)['errors']
    rows = {**ledger, **expected}
    rows['E33.budget_F'] = ledger['E33.budget_F']+z['bond_price']*z['raw_bond_sum']
    rows['E38.final_resources_redundant_audit'] = ledger['E38.final_resources_redundant_audit']-resources
    return {k:peak(a) for k,a in rows.items()}


def _controls(t, x, v):
    """Use the original collateral ledger and replace the recipe-dependent entries."""
    m = t.m
    z, errors, low, pay, margin, _ = original.controls(t,x,v)
    checks, clear, limit, _ = _static(t,x,v,z)
    book = original.detail(t.core,x,z)
    merged = {**book['errors'], **checks}
    errors['ledger'] = peak(*merged.values())
    errors['credit_cash'] = max(errors['credit_cash'],peak(limit-z['consumption'][:,2]
                                                           -z['bond_price']*credit.slack(m,z)))
    low['dispatch_strict'] = min(low['dispatch_strict'],*(float(z[k].min()) for k in
                                 ('pool_use','pool_marginal_f','pool_marginal_l','nd','yb','pb')))
    low['consumption_cap'] = min(low['consumption_cap'],float(limit.min()))
    return z, errors, low, pay, margin, clear


def _orders(t, x, z, future):
    """Rebuild both buyer equations and the unprojected seller gradient."""
    m, p, n = t.m, t.m.p, len(x)
    cons = future['consumption']
    width = cons.size//(n*4)
    require(width in (8,16) and cons.shape in ((n*width,4),(n,width,4)) and
            np.isfinite(cons).all() and min(cons.min(),z['consumption'].min())>0., 'Complete positive kernel')
    prob = m.prob if width==16 else t.prob
    cons = cons.reshape(n,width,4)
    child = lambda k: future[k].reshape(n,width)
    a,l,hold = m.loss,m.late,m.pickup_r
    c,I = z['c'][:,None],z['inv'][:,None]
    last = x[:,5,None]
    due = (1.-l)*c+l*last
    L = due-hold*c+a*hold*last
    P, f, f0 = child('spot'), child('ds'), z['ds'][:,None]
    pi = P+m.flex_k*np.maximum(f-m.c0.flexible,0.)
    pi0 = z['spot'][:,None]+m.flex_k*np.maximum(f0-m.c0.flexible,0.)
    prior = (x[:,19,None]-(1.-l)*last)/l
    L0 = (1.-l-hold)*last+(l+a*hold)*prior
    require(min(L.min(),L0.min(),pi.min(),pi0.min(),f.min(),f0.min())>0., 'Interior receipt values')
    if t.path == 0.:
        slope = p.alpha_c/p.alpha_s
        future_value, current_value = slope*pi*f/L, slope*pi0*f0/L0
    else:
        future_value, current_value = pi, pi0
    shift = a*hold/l
    current_shadow = z['shadow_due'][:,None]+p.beta*shift*current_value
    next_shadow = child('shadow_due')+p.beta*shift*future_value
    buyer = p.beta*prob*(z['consumption'][:,None,2]/cons[:,:,2])**p.gamma[2]
    producer = p.beta*prob*(z['consumption'][:,None,1]/cons[:,:,1])**p.gamma[1]
    point = P+m.tau*child('charge')
    U = m.u*np.maximum(m.share*((1.-m.e)*x[:,19,None]+f0)-a*x[:,18,None],0.)
    U1 = m.u*np.maximum(m.share*((1.-m.e)*due+f)-a*I,0.)
    advance = z['spot'][:,None]+m.tau*z['charge'][:,None]-m.share*U+p.storage_linear
    income = (1.+shift)*future_value-(1.-m.e)*point
    later = (l*next_shadow+p.adjustment_c*(child('c')-c)
             -(hold+(1.-l)*shift)*future_value-hold*p.storage_linear)
    order = (p.adjustment_c*(c-last)-(1.-l)*current_shadow)[:,0]-(buyer*later).sum(1)
    queue = (current_shadow+m.e*advance/a)[:,0]-(buyer*income).sum(1)
    k = m.factor*m.c0.spot/m.c0.q
    here = z['spot'][:,None]-m.share*U+p.storage_linear+p.storage_quadratic*I+k*(I-x[:,18,None])
    saving = a*(P+(1.-m.share)*U1)+k*(child('inv')-I)
    return order,queue,here[:,0]-(producer*saving).sum(1)


def leaf(t, x, v, z=None):
    """Independently compare all 32 terminal rows, preserving the D boundary."""
    core,m = t.core,t.m
    require(core.closure=='worker' and core.consumption==9 and
            np.array_equal(core.fixed,np.delete(np.arange(26),[3,4,7])), 'Original worker leaf')
    z = t.allocation(x,v) if z is None else z
    checks,clear,limit,resources = _static(t,x,v,z)
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    h = production.target(core,x,y[:,4])
    q,a = m.positive_anchor[0]*np.exp(h[:,0]),m.positive_anchor[19:22]*np.exp(h[:,19:22])
    now = production.marginal(m,x,y,y[:,0],y[:,19:22],dual)
    goal = production.marginal(m,x,y,q,a,np.zeros_like(dual))
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    quantity = now['mc']+now['credit']-goal['mc']-goal['credit']+curvature*(y[:,0]-q)
    activity = now['entry']-goal['entry']
    delta = v[:,:26]-np.column_stack((h,np.broadcast_to(core.h[:2],(len(x),2))))
    delta[:,0],delta[:,19:22] = quantity/m.c0.spot,activity/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,h[:,9],limit)
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = credit.stock.projected(h[:,17],m.positive_anchor[17],m.qref)
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    cells = np.minimum(now['gap']/slots,dual/m.c0.spot)
    fixed = delta[:,core.fixed]
    raw, scaled = (t.residual(x,v,None,s) for s in (False,True))
    require(_array(raw,v.shape) and _array(scaled,v.shape),'Complete raw and scaled leaf rows')
    if t.path == 0.:
        errors['zero_leaf'] = max(_zero(raw,core.residual(x,v,None,False)),
                                  _zero(scaled,core.residual(x,v,None,True)))
    reported = np.column_stack((clear,fixed,cells))
    normalized = np.column_stack((clear/np.array([1.,m.c0.wage,m.c0.output]),fixed,cells))
    errors.update(leaf_raw=peak(reported,raw),leaf_scaled=peak(normalized,scaled),
                  leaf_match=peak(raw-reported,scaled-normalized),leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:,9]-delta[:,9],scaled[:,9]-delta[:,9]),
                  leaf_inventory=credit.stock.validity(z['inv'],gap),
                  leaf_target=peak(z['inv']-inv,v[:,17]-np.maximum(h[:,17],edge)),
                  leaf_holdings=peak(z['h']-core.h),leaf_quantity=peak(quantity),
                  leaf_quantity_scaled=peak(delta[:,0]),leaf_activity=peak(activity),
                  leaf_activity_scaled=peak(delta[:,19:22]),leaf_balance=peak(now['bill'],goal['bill']),
                  leaf_fee=peak(z['fee']-now['gross'],z['fee']-m.share*z['U']-now['net']),
                  leaf_cells=credit.stock.validity(now['gap'],dual),
                  leaf_formula=peak(*checks.values()),leaf_resources=peak(resources,clear[:,2]))
    return errors


def parent(t, x, v, z, clear, states, choices, terminal):
    """Expand all sixteen signs and compare each raw and scaled equation."""
    m,n = t.m,len(x)
    y = timed.transition(t.core,x,z)
    kept = states.reshape(n,8,27)
    future = y.reshape(-1,27)
    policy = np.repeat(choices,2,axis=0)
    f,errors,low,pay,margin,_ = _controls(t,future,policy)
    delivered = f['spot'].reshape(n,16)-z['forward'][:,None]
    errors.update(transfer=peak(pay.reshape(n,16,3)-z['h'][:,None,:]*delivered[:,:,None]),
                  inherited=peak(kept[:,:,14:16]-z['h'][:,None,:2],kept[:,:,16]-z['forward'][:,None]),
                  stock_link=peak(kept[:,:,18]-z['inv'][:,None]),
                  transition=peak(y-m.successors(x,z),y[:,1::2]-kept),
                  queue=peak(y[:,1::2,[0,23,24]]-kept[:,:,[0,23,24]]),
                  shock=peak((kept[:,:,0]-kept[:,:,23])/m.now-m.primitive[0]*m.eps[None,1::2,0]),
                  shock_all=old.signed._innovation_error(m,x,states),
                  pair=peak(*(a[::2]-a[1::2] for k,a in f.items() if k!='collateral'),
                            np.maximum(0.,margin[1::2]-margin[::2])),
                  paid_carry=peak(f['held_old'].reshape(n,16)-z['held'][:,None]),
                  transition_plan=peak(kept[:,:,17]-z['planned'][:,None]))
    if terminal:
        combine(errors,leaf(t,future,policy,f))
    combine(errors,base.local._production(t.core,x,v,z,states,choices))
    values,wedge,discount = risk.pricing(m.p,z,f)
    compressed = {k:a[1::2] for k,a in f.items()}
    eta,credit_raw,credit_scaled,errors['dynamic_complement'] = credit.debt(m,z,f)
    bond = z['bond_price'][:,None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:,0,None]/f['consumption'][:,0].reshape(n,16))**m.p.gamma[0]
    errors['bond_foc'] = peak(bond[:,[0,2]],bond[:,1]-eta,z['bond_price']-worker.mean(1))
    errors['valuation'] = peak(values-risk.src.values(m,z,compressed),values-risk.src.values(m,z,f))
    prices,position = risk.intervals(z['h'],values,z['forward'],t.volume,t.unit)
    combine(errors,position)
    delta,carry = credit.base.carry(t.core,x,z,future,f,wedge,discount)
    combine(errors,carry)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
    order,queue,gradient = _orders(t,x,z,full)
    o8,q8,g8 = _orders(t,x,z,compressed)
    normalized,raw = stock.kkt(z['inv'],delta,m.qref,m.pref)
    errors.update(holding_direct=peak(gradient-delta), order_twins=peak(order-o8,queue-q8,gradient-g8),
                  E05=peak(order), E20=peak(queue), E05_scaled=peak(order/m.c0.spot),
                  E20_scaled=peak(queue/m.pref), E18=peak(np.minimum(z['inv'],gradient)),
                  E18_scaled=peak(normalized),E18_raw=peak(raw),
                  E18_nonnegative=peak(np.minimum(z['inv'],0.),np.minimum(gradient,0.)),
                  E18_product=peak(z['inv']*gradient))
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(x,z,full,scaled,m.prob).reshape(n,m.nu)
        eq8 = m.conditions(x,z,compact,scaled,t.prob).reshape(n,m.nu)
        keep = np.delete(np.arange(m.nu),[5,20])
        errors['twins_'+label] = peak(eq[:,keep]-eq8[:,keep])
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,:3] = clear/np.array([1.,m.c0.wage,m.c0.output]) if scaled else clear
        eq[:,5],eq[:,20] = (order/m.c0.spot,queue/m.pref) if scaled else (order,queue)
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        complete = np.column_stack((eq,base._cells(m,z)))
        submitted = t.equations(x,z,compressed,scaled)
        require(_array(submitted,(n,32)),'All submitted dynamic rows')
        errors['fold_'+label] = peak(submitted-complete)
        if t.path == 0.:
            native = t.core.equations(x,z,compressed,scaled)
            errors['zero_'+label] = _zero(submitted,native)
        errors[label] = peak(complete,submitted)
    return errors,low


def _sign(t, X, V, key, sign):
    m,H = t.m,len(V)-1
    root = X[0][0]
    measured = root[18]+m.e*root[19]/m.loss+m.pickup_r*(root[19]-(1.-m.late)*root[5])/m.late
    maximum = dict(initial=peak(root-t.s,root-base._opening(t,key,sign)[:27],measured-key['cover']*m.c0.q))
    minimum, branches, margins = {},0,[]
    for j,(a,b) in enumerate(zip(X,V,strict=True)):
        blocks = []
        width = 768 if j==H else 80
        for i in range(0,len(b),width):
            sl = slice(i,i+width)
            z,e,l,_,_,clear = _controls(t,a[sl],b[sl])
            combine(maximum,e)
            combine(minimum,l,True)
            blocks.append((credit.slack(m,z),z['fee']-m.share*z['U'],z['fee'],z['inv']))
            if j==H:
                combine(maximum,leaf(t,a[sl],b[sl],z))
                continue
            sub = slice(8*i,8*(i+width))
            e,l = parent(t,a[sl],b[sl],z,clear,X[j+1][sub],V[j+1][sub],j+1==H)
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
        margins.append(base._margins(m,j,blocks))
    limit = float(t.measure(X,V)['limit'])
    require(branches==16*(8**H-1)//7 and np.isfinite(limit) and all(
            np.isfinite(list(r.values())).all() for r in (maximum,minimum,*margins)), 'Complete finite audit')
    failed = {k:f for k,f in maximum.items() if f>ck.threshold(base.ALIASES.get(k,k))}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign,fraction=1.,branches=branches,passed=bool(ok),
                failed=failed,bad=bad,maxima=maximum,minima=minimum,limit=limit,margins=margins)


def verify(t, X, V, key):
    """Audit both root collateral signs, keeping the supplied controls fixed."""
    _endpoint(t)
    old.old.informed._index(key['sign'],range(1,16,2))
    m,core = t.m,t.core
    require(len(X)==len(V)==5 and (t.ns,t.nu)==(27,32) and m is core.m and
            (core.ix,core.mode,core.lam,core.closure,core.extra)==(1,'near',1.,'worker',False) and
            (m.loss,m.pickup_r,m.e,m.late,m.tau,m.title_excluded)==(.99,.09375,.25,.25,.5,0.) and
            m.flex_k==m.u>0. and np.array_equal(m.prob,np.full(16,1./16)) and
            np.array_equal(t.prob,np.full(8,1./8)),
            'Registered full physical recipe and native D boundary')
    for j,(x,v) in enumerate(zip(X,V,strict=True)):
        require(_array(x,(8**j,27)) and _array(v,(8**j,32)), 'Complete signed layers')
    saved = t.s
    rows = []
    try:
        for side,sign in enumerate((key['sign'],key['sign']-1)):
            expected = base._opening(t,key,sign)[:27]
            if not side:
                require(peak(saved-expected,X[0][0]-expected)<=ck.threshold('initial'), 'Signed native opening')
            t.s = expected
            rebuilt = old.arrival.b.states(t,V)
            for j,(given,layer) in enumerate(zip(X,rebuilt,strict=True)):
                diff = given-layer
                diff[:,3] -= side*2.*m.p.shock_scales[3]*m.p.shock_persistence[3]**j
                old.arrival.rr.close(diff,0.,old.arrival.b.K['state'])
            rows.append(_sign(t,rebuilt,V,key,sign))
    finally:
        t.s = saved
    return rows
