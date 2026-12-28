"""#689. Audit the contingent planning parent and its original prefix."""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_advance_prefix as prior
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_dispatch_contingent_20261228.json'
FILES = list(dict.fromkeys([*prior.FILES,REG,Path(__file__).resolve()]))
screen, peak, combine, old = prior.screen, prior.peak, prior.combine, prior.old
ARMS = {'demand':0,'material':1}


def _layout(problem, X, V):
    t,j,m = problem.inner,problem.j,problem.m
    require(type(j) is int and j in (1,2) and len(X)==len(V)==5 and m is t.m
            and type(problem.axis) is int and ARMS.get(problem.arm)==problem.axis,
            'Registered date and the designated innovation sign')
    for i,(x,v) in enumerate(zip(X,V,strict=True)):
        old._real(x,(8**i,27))
        old._real(v,(8**i,32+int(i==j-1)))
    old._real(problem.start,(1,27))
    old._real(problem.lower,(1,27))
    require(t.mode=='near' and not t.extra and t.nu==32 and t.lam==1.
            and m.ns==t.ns==27 and m.nu==26 and m.npositive==24
            and m.pickup_r==.09375 and m.e==m.late==.25 and m.flex_k==m.u
            and m.title_excluded==0. and m.qref>0. and m.p.collateral_bar>0.
            and 0.<=m.p.shock_persistence[3]<1. and m.p.shock_scales[3]>0.
            and np.array_equal(m.eps,np.array(list(product((-1.,1.),repeat=4))))
            and np.array_equal(m.prob,np.full(16,1./16)) and np.array_equal(t.prob,np.full(8,.125)),
            'Registered BOTH regime and sixteen original signs')


def _alloc(problem, x, v, menu):
    t = problem.inner
    z,errors,minima,pay,*_ = screen.accounts.controls(t,x,v[:,:32])
    actual = problem.allocation(x,v)
    expected = dict(z,menu=menu) if menu is not None else z
    require(actual.keys()==expected.keys(),'Native allocations, with a menu at the designated parent only')
    differences = [old._real(actual[k],a.shape)-a for k,a in expected.items()]
    combine(errors,dict(menu_allocation=peak(*differences),pair=old._pair(t.m,x,z)))
    return z,actual,errors,minima,pay


def _conditional(m, axis, z, f, plan):
    probability = m.prob
    require(plan.shape==(len(z['planned']),16) and np.isfinite(plan).all(), 'Dated contingent plans')
    sdf = m.p.beta*(z['consumption'][:,None,1]/f['consumption'][:,:,1])**m.p.gamma[1]
    signs = m.eps[:,axis]
    gap = sdf*(plan-f['q'])
    conditional = np.column_stack([(gap[:,mask]@probability[mask])/probability[mask].sum()
                                   for mask in (signs<0.,signs>0.)])
    original = (sdf*(z['planned'][:,None]-f['q']))@probability
    return conditional,original


def _equations(problem, x, z, submitted, future, f, actual, plan):
    """Rebuild the original economic checks and replace only the schedule row."""
    t,m,n = problem.inner,problem.m,len(x)
    risk,credit = screen.risk,screen.credit
    compact = {k:a[1::2] for k,a in actual.items()}
    native_compact = {k:a[1::2] for k,a in f.items()}
    full = {k:a.reshape(n,16,*a.shape[1:]) for k,a in f.items()}
    values,wedge,discount = risk.pricing(m.p,z,f)
    eta,debt_raw,debt_scaled,complement = credit.debt(m,z,f)
    bond = z['bond_price'][:,None]-discount.sum(1)
    worker = m.p.beta*(z['consumption'][:,0,None]/full['consumption'][:,:,0])**m.p.gamma[0]
    errors = dict(dynamic_complement=complement,
                  bond_foc=peak(bond[:,[0,2]],bond[:,1]-eta,z['bond_price']-worker.mean(1)),
                  valuation=peak(values-risk.src.values(m,z,native_compact),values-risk.src.values(m,z,f)))
    prices,position = risk.intervals(z['h'],values,z['forward'],t.volume,t.unit)
    combine(errors,position)
    delta,checks = credit.base.carry(t,x,z,future,f,wedge,discount)
    combine(errors,checks)
    stock_scaled,stock_raw = screen.stock.kkt(z['inv'],delta,m.qref,m.pref)
    space = z['space']/(np.r_[m.other,m.ded*m.mix]*m.c0.q)
    capacity = np.minimum(z['mult']/m.c0.spot,space)
    current_zero = np.zeros_like(z['q'])
    future_zero = np.zeros_like(full['q'])
    order,queue,checks = old._orders(m,x,dict(z,backlog=current_zero,defer=current_zero),
                                    dict(full,backlog=future_zero,defer=future_zero))
    combine(errors,checks)
    conditional,baseline = _conditional(m,problem.axis,z,full,plan)
    menu = 'menu' in submitted
    for scaled,label in ((False,'raw'),(True,'scaled')):
        eq = m.conditions(x,z,full,scaled,m.prob).reshape(n,26).copy()
        scale = m.qref if scaled else 1.
        plan_error = peak(eq[:,18]-baseline/scale)
        combine(errors,dict(dispatch_order=peak(eq[:,5]-order/(m.c0.spot if scaled else 1.)),
                            dispatch_queue=peak(eq[:,20]-queue/(m.pref if scaled else 1.))))
        errors['stock_derivative_'+label] = peak(eq[:,19]-delta/(m.pref if scaled else 1.))
        errors['e35_'+label] = peak(eq[:,8]-eta/(m.p.beta if scaled else 1.))
        eq[:,8] = debt_scaled if scaled else debt_raw
        eq[:,19] = stock_scaled if scaled else stock_raw
        eq[:,10:13] = prices/np.array([m.c0.spot,m.c0.q,m.c0.q]) if scaled else prices
        if menu:
            eq[:,18] = conditional[:,0]/scale
            rebuilt = np.column_stack((eq,capacity,conditional[:,1]/scale))
        else:
            rebuilt = np.column_stack((eq,capacity))
        shape = (n,32+int(menu))
        raw = old._real(problem.equations(x,submitted,actual,scaled,full=True),shape)
        folded = old._real(problem.equations(x,submitted,compact,scaled,full=False),shape)
        schedule = [18,32] if menu else [18]
        errors['menu_plan_'+label] = max(plan_error,peak(raw[:,schedule]-rebuilt[:,schedule],
                                                         folded[:,schedule]-rebuilt[:,schedule]))
        errors['twins_'+label] = peak(raw-folded)
        errors['fold_'+label] = peak(raw-rebuilt,folded-rebuilt)
        errors[label] = peak(raw,folded,rebuilt)
    return errors


def _transition(problem, x, z, menu):
    t,m,n = problem.inner,problem.m,len(x)
    y = old._real(screen.timed.transition(t,x,z),(n,16,27)).copy()
    native = old._real(m.successors(x,z),y.shape)
    error = peak(y-native,y[:,:,17]-z['planned'][:,None])
    if menu is not None:
        y[:,:,17] += menu[:,None]*m.eps[None,:,problem.axis]
    return y,error


def audit(problem, X, V):
    """Return maxima, strict minima, signed counts and the low target state."""
    _layout(problem,X,V)
    t,m,j = problem.inner,problem.m,problem.j
    gap = np.zeros((1,27))
    gap[:,3] = 2.*m.p.shock_scales[3]
    maxima = dict(initial=peak(X[0]-problem.start,X[0]-problem.lower-gap))
    minima = {}
    layer = np.stack((problem.lower,X[0]),axis=1).reshape(2,27)
    parents = 0
    for i in range(j):
        v = np.repeat(V[i],2,axis=0)
        menu = v[:,32]*m.qref if i==j-1 else None
        z,actual,errors,lo,_ = _alloc(problem,layer,v,menu)
        combine(maxima,errors)
        combine(minima,lo,True)
        y,transition = _transition(problem,layer,z,menu)
        kept = y[:,1::2]
        future = y.reshape(-1,27)
        width = V[i+1].shape[1]
        policy = np.repeat(np.repeat(V[i+1],2,axis=0).reshape(-1,16,width),2,axis=0).reshape(-1,width)
        next_menu = policy[:,32]*m.qref if width==33 else None
        f,child,errors,lo,pay = _alloc(problem,future,policy,next_menu)
        combine(maxima,errors)
        combine(minima,lo,True)
        parents += len(V[i])
        next_layer = np.stack((y[::2,::2],y[1::2,1::2]),axis=2).reshape(-1,27)
        gap[:,3] = m.p.shock_persistence[3]*gap[:,3]+2.*m.p.shock_scales[3]
        if menu is not None:
            combine(minima,dict(menu_plan=float(y[:,:,17].min())),True)
        delivered = f['spot'].reshape(len(layer),16)-z['forward'][:,None]
        combine(maxima,dict(
            transition=peak(transition,kept-old._real(problem.move(layer,actual),kept.shape),
                            next_layer[1::2]-X[i+1],next_layer[1::2]-next_layer[::2]-gap),
            transfer=peak(pay.reshape(len(layer),16,3)-z['h'][:,None,:]*delivered[:,:,None]),
            inherited=peak(y[:,:,11:14]-z['next_bonds'][:,None,:3],y[:,:,14:16]-z['h'][:,None,:2],
                           y[:,:,16]-z['forward'][:,None]),
            stock_link=peak(y[:,:,18]-z['inv'][:,None]),
            queue=peak(next_layer[1::2][:,[0,23,24]]-X[i+1][:,[0,23,24]]),
            paid_carry=peak(f['held_old'].reshape(len(layer),16)-z['held'][:,None]),
            shock=peak((kept[:,:,0]-kept[:,:,23])/m.now-m.primitive[0]*m.eps[None,1::2,0],
                       screen.signed._innovation_error(m,layer,kept))))
        combine(maxima,_equations(problem,layer,z,actual,future,f,child,y[:,:,17]))
        layer = next_layer
    require(len(layer)==2*8**j and parents==(8**j-1)//7,'Complete signed prefix and handoff')
    counts = dict(roots=1,depth=j,parents=parents,signed_parents=2*parents,edges=32*parents,leaves=8**j)
    return maxima,minima,counts,layer[::2].copy()
