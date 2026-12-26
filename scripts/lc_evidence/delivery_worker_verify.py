"""#574. Independent full-support audit of worker debt on the #558 clock.

No solver equation, measure, residual or installation context is used here.
"""
from copy import copy
from pathlib import Path

import numpy as np

from . import delivery_memory_verify as memory, live_worker_verify as worker
from .record import ROOT, require

DOC = ROOT/'references/lc_evidence_delivery_worker_verify_20261226.json'
FILES = list(dict.fromkeys([*memory.FILES,*worker.FILES,ROOT/'model/dsge/residuals.py',
                            DOC,Path(__file__).resolve()]))
H,ck,arrival = memory.H,memory.ck,memory.arrival
informed = memory.informed
credit,risk,stock,production = ck.credit,ck.risk,ck.stock,worker.production
peak,combine = ck.peak,ck.combine
RAW = ck.threshold('raw')


def household(m,x,z):
    """E33 worker cash, both E34 wages and worker borrowing in face and cash units."""
    p = m.p
    c,w,q = z['consumption'][:,0],z['w'],z['bond_price']
    require(min(q.min(),c.min(),z['nd'].min(),z['nw'].min(),m.c0.output,p.beta)>0.,
            'Positive consumption, prices, labor and units')
    room = worker.slack(m,z)
    cash = x[:,11]+w*z['nw']-c
    return dict(worker_budget=peak(cash-q*z['next_bonds'][:,0]),
                worker_face=peak(cash/q-p.debt_floors[0]-room),
                worker_floor=peak(np.minimum(room,0.)),
                worker_inherited=peak(np.minimum(x[:,11]-p.debt_floors[0],0.)),
                worker_labor=peak(w-p.labor_weight*z['nw']**p.labor_elasticity_power*c**p.gamma[0]),
                downstream_labor=peak(w-p.labor_share*z['pb']*z['yb']/z['nd']))


def controls(t,x,v):
    z,errors,low,pay,margin,_ = credit.controls(t,x,v)
    # Check that restoring W exactly recovers the old strict minimum. No change to
    # strict I, fees, consumption, F collateral/wealth or the downstream ceiling.
    low = worker.update_strict(t,x,z,low)
    combine(errors,household(t.m,x,z))
    return z,errors,low,pay,margin


def debt(m,z,f):
    """Original price-unit E35 multiplier from all 16 consumption ratios."""
    c = z['consumption'][:,0,None]
    later = f['consumption'][:,0].reshape(len(c),16)
    require(min(c.min(),later.min(),m.c0.output,m.p.beta)>0.,'Positive worker kernel')
    eta = z['bond_price']-m.p.beta*((c/later)**m.p.gamma[0]).mean(1)
    room = worker.slack(m,z)
    scaled,raw = stock.kkt(room,eta,m.c0.output,m.p.beta)
    return eta,raw,scaled,dict(worker_dynamic_error=stock.validity(room,eta),
                                worker_multiplier=peak(np.minimum(eta,0.)),
                                worker_dynamic_raw=peak(raw),worker_dynamic_scaled=peak(scaled))


def _cells(m,z):
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    require(np.all(slots>0.) and m.c0.spot>0.,'Positive cell scales')
    return np.minimum(z['space']/slots,z['mult']/m.c0.spot)


def _leaf_from_controls(t,x,v,z):
    """Second calculation from the current model accounts and virtual Q, activity targets."""
    m,p = t.m,t.m.p
    cash = x.copy()
    cash[:,12:14] += (x[:,14:16]-t.h[:2])*(z['spot']-x[:,16])[:,None]
    target = ((cash-t.center)/m.scale)@t.policy.T
    virtual = v[:,:24].copy()
    virtual[:,[0,19,20,21]] = target[:,[0,19,20,21]]
    h = np.column_stack([v[:,24:26],-v[:,24:26].sum(1)])
    goal = m.recover(x,m.positive_anchor*np.exp(virtual),h)
    delta = v[:,:26]-np.column_stack([target,np.broadcast_to(t.h[:2],(len(x),2))])
    installed = x[:,6]+x[:,9:11]@p.ramp_weights
    def marginal(a):
        return a['delta_MC']+p.alpha_q*(a['q']/installed)**p.nu_q
    slope = m.k+p.adjustment_q*(1.+p.beta)
    delta[:,0] = (marginal(z)-marginal(goal)+m.share*(z['U']-goal['U'])
                  +slope*(z['q']-goal['q']))/m.c0.spot
    for i,key in enumerate(('entry_sc','entry_mica','entry_salt'),19):
        delta[:,i] = (z[key]-goal[key])/m.marginal_scale
    delta[:,9] = np.maximum(delta[:,9],-credit.slack(m,z)/m.c0.output)
    delta[:,10] = np.minimum(delta[:,10],worker.slack(m,z)/m.c0.output)
    delta[:,17] = np.minimum(delta[:,17],z['inv']/m.qref)
    index = (1-z['omega'])*z['p0']**(1-p.epsilon)+z['omega']*z['pb']**(1-p.epsilon)-1
    labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
    return np.column_stack([index,labor,z['raw_bond_sum'],delta[:,t.fixed],_cells(m,z)])


def leaf(t,x,v,z):
    """Rebuild all 32 rows from #400 accounts, #413 D and #422 W cash at the floor."""
    m = t.m
    require(np.array_equal(t.fixed,np.delete(np.arange(26),[3,4,7])) and
            list(t.fixed[6:8])==[9,10],'Terminal row order')
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    h = production.target(t,x,y[:,4])
    target_q = m.positive_anchor[0]*np.exp(h[:,0])
    target_a = m.positive_anchor[19:22]*np.exp(h[:,19:22])
    q = y[:,0]
    actual = production.marginal(m,x,y,q,y[:,19:22],dual)
    goal = production.marginal(m,x,y,target_q,target_a,np.zeros_like(dual))
    slope = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (actual['mc']+actual['credit']+slope*q)-(goal['mc']+goal['credit']+slope*target_q)
    aerr = actual['entry']-goal['entry']
    delta = v[:,:26]-np.column_stack([h,np.broadcast_to(t.h[:2],(len(x),2))])
    delta[:,0],delta[:,19:22] = qerr/m.c0.spot,aerr/m.marginal_scale
    delta[:,9],errors = credit.terminal(m,z,h[:,9],credit.capacity(m,x,z))
    delta[:,10],checks = worker.terminal(m,x,z,h[:,10])
    combine(errors,checks)
    absorption = np.log(z['consumption'][:,3]/(m.positive_anchor[10]*np.exp(h[:,10])))
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = stock.projected(h[:,17],m.positive_anchor[17],m.qref)
    goods = production.common.independent(m,x,v)
    clear = production.static(m,x,y,q,goods)
    units = np.array([1.,m.c0.wage,m.c0.output])
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    cells = np.minimum(actual['gap']/slots,dual/m.c0.spot)
    fixed = delta[:,t.fixed]
    reported = np.column_stack([clear,fixed,cells])
    raw = _leaf_from_controls(t,x,v,z)
    normalized,scaled = reported.copy(),raw.copy()
    normalized[:,:3] /= units
    scaled[:,:3] /= units
    errors.update(worker_control=peak(y[:,10]-z['consumption'][:,3],y[:,7]-z['consumption'][:,0],
                                      absorption-(v[:,10]-h[:,10])),
                  worker_row=peak(raw[:,10]-delta[:,10]),
                  worker_absorption_sign=peak(np.minimum(absorption,0.)),
                  leaf_inventory=stock.validity(z['inv'],gap),
                  leaf_target=peak(z['inv']-inv,v[:,17]-np.maximum(h[:,17],edge)),
                  leaf_holdings=peak(z['h']-t.h),leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:,9]-delta[:,9]),leaf_raw=peak(raw,reported),
                  leaf_scaled=peak(scaled,normalized),leaf_match=peak(raw-reported,scaled-normalized),
                  leaf_quantity=peak(qerr),leaf_quantity_scaled=peak(delta[:,0]),
                  leaf_activity=peak(aerr),leaf_activity_scaled=peak(delta[:,19:22]),
                  leaf_balance=peak(actual['bill'],goal['bill']),
                  leaf_fee=peak(z['fee']-actual['gross'],z['fee']-m.share*z['U']-actual['net']),
                  leaf_cells=stock.validity(actual['gap'],dual),
                  leaf_resources=max(goods['static'].values()))
    return errors,absorption


def _compact(m,z,eq,scaled):
    """Apply the three complementary pairs to unmodified eight-child model rows."""
    out = eq.copy()
    for i,room,scale,unit in ((6,worker.slack(m,z),m.c0.output,m.p.beta),
                              (8,credit.slack(m,z),m.c0.output,m.p.beta),
                              (19,z['inv'],m.qref,m.pref)):
        gap = eq[:,i]
        bind = room/scale < (gap if scaled else gap/unit)
        out[:,i] = np.where(bind,room/scale if scaled else room,gap)
    return out


def parent(t,x,z,states,choices,terminal):
    """Reconstruct the full conditional support and compare to the reduced model."""
    m,n = t.m,len(x)
    y = ck.timed.transition(t,x,z)
    kept = states.reshape(n,8,t.ns)
    future = y.reshape(-1,m.ns)
    policy = np.repeat(choices,2,axis=0)
    require(len(future)==len(policy)==16*n,'Paired support')
    f,errors,low,pay,margin = controls(t,future,policy)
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
        combine(errors,leaf(t,future,policy,f)[0])

    values,wedge,discount = risk.pricing(m.p,z,f)
    compressed = {k:a[1::2] for k,a in f.items()}
    eta,credit_raw,credit_scaled,error = credit.debt(m,z,f)
    errors['dynamic_complement'] = error
    mu,wraw,wscaled,checks = debt(m,z,f)
    combine(errors,checks)
    bond = z['bond_price'][:,None]-discount.sum(1)
    errors['bond_foc'] = peak(bond[:,[0,2]],bond[:,1]-eta)
    reduced_values = risk.src.values(m,z,compressed)
    errors['valuation'] = peak(values-reduced_values,values-risk.src.values(m,z,f))
    if t.mode=='near':
        prices,position = risk.intervals(z['h'],values,z['forward'],t.volume,t.unit)
        reduced_prices = risk.src.projected(z['h'],z['forward'],reduced_values,t.volume,t.unit)
        combine(errors,position)
    else:
        errors['free_futures'] = peak(wedge,values-z['forward'][:,None])
    delta,checks = credit.base.carry(t,x,z,future,f,wedge,discount)
    combine(errors,checks)
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    compact = {k:a[:,1::2] for k,a in full.items()}
    normalized,raw = stock.kkt(z['inv'],delta,m.qref,m.pref)
    cells = _cells(m,z)
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(x,z,full,scaled,m.prob).reshape(n,m.nu).copy()
        eq8 = m.conditions(x,z,compact,scaled,t.prob).reshape(n,m.nu)
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        errors['worker_e35_'+label] = peak(eq[:,6]-mu/(m.p.beta if scaled else 1.))
        eq[:,6] = wscaled if scaled else wraw
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        reduced = _compact(m,z,eq8,scaled)
        if t.mode=='near':
            units = np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else 1.
            eq[:,10:13] = prices/units
            reduced[:,10:13] = reduced_prices/units
        errors['fold_'+label] = peak(reduced-eq)
        errors[label] = peak(eq,reduced,cells)
    return errors,low,mu


def _opening(t,x,cover,sign,ratio,history):
    m = t.m
    expected = informed.signed._opening(t,cover,sign)
    expected[17] = float(ratio)*float(m.c0.q)
    expected[[0,23]] += history[0]
    expected[1] += history[1]
    innovation = m.eps[sign]*np.asarray(m.p.shock_scales)
    return peak(t.s-x,t.s-expected,x-expected,x[0]-x[23]-innovation[0],
                x[1]-history[1]-innovation[1],
                x[18]+m.e*x[19]/m.loss-cover*m.c0.q)


def _counts(m,x,z,dual,terminal):
    """The terminal second coordinate is a log absorption gap, not a debt price."""
    room = worker.slack(m,z)
    require(room.shape==dual.shape==(len(x),),'One pair per stored node')
    peak(room,dual)
    return dict(worker_nodes=len(x),worker_binding=int((abs(room)<=RAW).sum()),
                worker_over=int((room < -RAW).sum()),
                worker_old_over=int(((x[:,11]-m.p.debt_floors[0]) < -RAW).sum()),
                worker_negative=int((dual < -RAW).sum()),worker_positive=int((dual > RAW).sum()),
                worker_min_slack=float(room.min()),worker_min_gap=float(dual.min()),
                worker_max_gap=float(dual.max()),
                worker_kind='absorption' if terminal else 'multiplier')


def _audit(t,x,v,cover,sign,ratio,history):
    initial = _opening(t,x[0][0],cover,sign,ratio,history)
    maximum,minimum = dict(initial=initial),{}
    branches,plan_error = 0,0.
    margins = arrival.s.d.margins(t,x,v)
    require([(r['month'],r['n']) for r in margins]==[(j,8**j) for j in range(H+1)],
            'Original D, fee and inventory margins at every level')
    for j,(states,choices,row) in enumerate(zip(x,v,margins,strict=True)):
        terminal = j==H
        width = 768 if terminal else 80
        for i in range(0,len(states),width):
            stop = min(i+width,len(states))
            a,b = states[i:stop],choices[i:stop]
            z,errors,low,*_ = controls(t,a,b)
            combine(maximum,errors)
            combine(minimum,low,True)
            if terminal:
                errors,gap = leaf(t,a,b,z)
            else:
                block = slice(8*i,8*stop)
                children = x[j+1][block]
                carried = children[:,17].reshape(len(a),8)
                error = peak(carried-z['planned'][:,None])
                plan_error = max(plan_error,error)
                combine(maximum,dict(transition=error,
                                     shock=informed.signed._innovation_error(t.m,a,children)))
                errors,low,gap = parent(t,a,z,children,v[j+1][block],j+1==H)
                combine(minimum,low,True)
                branches += 16*len(a)
            combine(maximum,errors)
            for key,value in _counts(t.m,a,z,gap,terminal).items():
                if key=='worker_kind':
                    row[key] = value
                elif key.startswith(('worker_max','worker_min')):
                    row[key] = (min if key.startswith('worker_min') else max)(row.get(key,value),value)
                else:
                    row[key] = row.get(key,0)+value
        require(row['worker_nodes']==row['n'],'One worker diagnostic per stored node')
    require(branches==16*(8**H-1)//7,'Original full branch count')
    scan = dict(failed={k:w for k,w in maximum.items() if not w<=ck.threshold(k)},
                bad={k:w for k,w in minimum.items() if not w>0.},minimum=min(minimum.values()),
                raw=maximum['raw'],scaled=maximum['scaled'],initial=initial,branches=branches,
                plan_inherited=plan_error,worker_dynamic_error=maximum['worker_dynamic_error'],
                worker_leaf_error=maximum['worker_leaf_error'],
                worker_dynamic_binding=sum(r['worker_binding'] for r in margins[:-1]),
                worker_leaf_binding=margins[-1]['worker_binding'])
    limit = max(maximum[key] for key in ('raw','scaled','leaf_raw','leaf_scaled'))
    passed = arrival.s.d.accepted(scan,limit) and all(
        not any(r[key] for key in ('nonpositive','over','worker_over','worker_old_over',
                                    'worker_negative')) for r in margins)
    return dict(sign=sign,scan=scan,limit=limit,passed=bool(passed),margins=margins)


def _replay(t,x,v,cover,k,ratio,delta):
    """Yield fresh signed contexts without editing any original state or method."""
    informed._index(k,range(1,16,2))
    informed._layout(x,v)
    history = memory._history(t,delta)
    for sign in (int(k),int(k)-1):
        context = copy(t)
        context.s = memory.root(t,cover,sign,ratio,history)
        rebuilt = arrival.b.states(context,v)
        informed._layout(rebuilt,v)
        for j,(saved,layer) in enumerate(zip(x,rebuilt,strict=True)):
            if sign==k:
                arrival.rr.close(saved,layer,arrival.b.K['state'])
            else:
                difference = np.zeros_like(layer)
                difference[:,3] = 2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                arrival.rr.close(saved-layer,difference,arrival.b.K['state'])
        yield context,rebuilt,sign,history


def verify(t,x,v,cover,k,ratio,delta):
    """Replay both opening collateral signs on private contexts with unchanged policies."""
    return [_audit(context,rebuilt,v,cover,sign,ratio,history)
            for context,rebuilt,sign,history in _replay(t,x,v,cover,k,ratio,delta)]
