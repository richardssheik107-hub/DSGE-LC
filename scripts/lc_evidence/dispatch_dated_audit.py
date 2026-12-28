"""#699. Expand both signs and independently price a dated production adjustment."""
from pathlib import Path
import numpy as np
from . import (dispatch_dated_cost as cost, dispatch_dated_tree as tree, dispatch_screen as screen)
from .dispatch_screen import (derivative, leaf, accounts, signed, old, ck, arrival, credit, risk,
                              stock, timed, peak, combine, model)
from .record import require

FILES=list(dict.fromkeys([*screen.FILES,*cost.FILES,*tree.FILES,Path(__file__).resolve()]))


class Bill:
    """Only the independent expense book reads the month-equivalent lagged quantity."""
    def __init__(self,t,z):
        self.t,self.z=t,z

    def __getattr__(self,k):
        return getattr(self.t,k)

    def allocation(self,x,v):
        return self.z


def controls(t,x,v,i,j,r,install):
    if i!=j:
        return accounts.controls(t,x,v)
    base=t.allocation(x,v)
    with install(t,i,j):
        z=t.allocation(x,v)
    ref=x.copy()
    ref[:,4]*=r
    out=accounts.controls(Bill(t,z),ref,v)
    # Direct quadratic difference, no use of the solver's bill helper.
    q=z['q']
    change=.5*t.m.p.adjustment_q*((q-ref[:,4])**2-(q-x[:,4])**2)
    face=change/z['bond_price']
    debt=base['next_bonds'].copy()
    debt[:,1]-=face
    debt[:,3]+=face
    out[1]['cash_shift']=peak(z['cq']-base['cq']-change,z['next_bonds']-debt,
                               z['raw_bond_sum']-base['raw_bond_sum']+face,
                               *(z[k]-base[k] for k in base
                                 if k not in ('cq','next_bonds','raw_bond_sum')))
    return out


# Maintain #606's full signed audit. The date matters separately for parent
# and descendants. State transitions always see the unmodified physical lag.
def parent(t,x,z,states,choices,terminal,i,j,r,install):
    """Inspect all sixteen children before comparing to the eight-way reduction."""
    m,n = t.m,len(x)
    y = timed.transition(t,x,z)
    kept = states.reshape(n,8,t.ns)
    future = y.reshape(-1,m.ns)
    policy = np.repeat(choices,2,axis=0)
    require(len(future)==len(policy)==16*n,'Paired support')
    f,errors,low,pay,margin,_ = controls(t,future,policy,i+1,j,r,install)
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
    p=m.p
    q=z['q']
    b=r if i==j else 1.
    h=r if i+1==j else 1.
    k=x[:,6]+x[:,9:11]@p.ramp_weights
    sdf=p.beta*(z['consumption'][:,1,None]/full['consumption'][:,:,1])**p.gamma[1]
    current=q-b*x[:,4]
    future_gap=h*(full['q']-h*q[:,None])
    mc=(z['w']/p.al+p.m_bar*np.exp(x[:,1])+p.alpha_q*(q/k)**p.nu_q+z['delta_MC']
        -m.theta*m.xi*(z['toll']-m.theta*q)+m.share*z['U']+m.k*(q-x[:,17])
        +p.adjustment_q*(current-(sdf*future_gap).mean(1)))
    for scaled,label in ((False,'raw'),(True,'scaled')):
        with install(t,i,j):
            eq = m.conditions(x,z,full,scaled,m.prob).reshape(n,m.nu)
            eq8 = m.conditions(x,z,compact,scaled,t.prob).reshape(n,m.nu)
            submitted = t.equations(x,z,compressed,scaled)
        errors['production_'+label] = peak(eq[:,3]-(z['spot']-mc)/(m.c0.spot if scaled else 1.))
        combine(errors,derivative.check(m,x,z,full,eq,scaled))
        errors['twins_'+label] = peak(eq-eq8)
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,8] = credit_scaled if scaled else credit_raw
        eq[:,19] = normalized if scaled else raw
        if t.mode=='near':
            eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        errors['fold_'+label] = peak(submitted[:,:m.nu]-eq)
        errors[label] = peak(eq,submitted)
    return errors,low


def check_sign(t,x,v,key,sign,target,r,install):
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
            z,e,l,*_ = controls(t,a[sl],b[sl],j,target,r,install)
            combine(maximum,e)
            combine(minimum,l,True)
            if j==H:
                combine(maximum,leaf.leaf(t,a[sl],b[sl],z))
                continue
            sub = slice(8*i,8*(i+width))
            y,u = x[j+1][sub],v[j+1][sub]
            e,l = parent(t,a[sl],z,y,u,j+1==H,j,target,r,install)
            e.update(transition_plan=peak(y[:,17].reshape(-1,8)-z['planned'][:,None]),
                     shock_all=signed._innovation_error(m,a[sl],y))
            combine(maximum,e)
            combine(minimum,l,True)
            branches += len(z['q'])*16
    require(branches==16*(8**H-1)//7 and all(np.isfinite(list(q.values())).all()
            for q in (maximum,minimum)), 'No silent non-finite residual')
    # Apply the original state cutoffs to additional transition identities.
    tol = lambda k: ck.threshold({'transition_plan':'transition','shock_all':'shock',
                                  'paid_carry':'transition','production_raw':'raw',
                                  'production_scaled':'scaled','cash_shift':'raw'}.get(k,k))
    failed = {k:f for k,f in maximum.items() if f>tol(k)}
    bad = {k:f for k,f in minimum.items() if f<=0.}
    limit = tree.Dated(t,target,install).measure(x,v)['limit']
    margins=[]
    for i,(a,b) in enumerate(zip(x,v,strict=True)):
        with install(t,i,target):
            margins.append(arrival.s.d.margins(t,[a],[b])[0])
    ok = limit<=ck.threshold('raw') and not failed and not bad and not any(
        r['nonpositive'] or r['over'] for r in margins)
    return dict(sign=sign, branches=branches, passed=bool(ok),
                failed=failed, bad=bad, maxima=maximum, minima=minimum,
                limit=limit, margins=margins)



def verify(t,x,v,key,j,r):
    old.informed._index(key['sign'],range(1,16,2))
    install=cost.schedule(r)
    original=t.s
    results=[]
    try:
        for sign in (key['sign'],key['sign']-1):
            state=old.root(t,key['cover'],sign,key['ratio'],key['delta'])
            t.s=model.opening(t.m,state)
            layers=[t.s[None].copy()]
            for i,u in enumerate(v[:-1]):
                with install(t,i,j):
                    z=t.allocation(layers[i],u)
                    layers.append(t.move(layers[i],z).reshape(-1,27))
            for i,(a,b) in enumerate(zip(x,layers,strict=True)):
                gap=np.zeros_like(a)
                if sign!=key['sign']:
                    gap[:,3]=2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**i
                arrival.rr.close(a-b,gap,arrival.b.K['state'])
            results.append(check_sign(t,layers,v,key,sign,j,r,install))
    finally:
        t.s=original
    maxima,minima={},{}
    for row in results:
        combine(maxima,row['maxima'])
        combine(minima,row['minima'],True)
    return dict(passed=all(row['passed'] for row in results),
                limit=max(row['limit'] for row in results),
                edges=sum(row['branches'] for row in results),
                failed=sorted(set().union(*(row['failed'] for row in results))),
                bad=sorted(set().union(*(row['bad'] for row in results))),
                maxima=maxima,minima=minima,signs=results)
