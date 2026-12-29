"""Independent #803 leaf residual and one-parent derivative checks.

The leaf keeps the original worker policy, with updated current production,
cash and borrowing projection. The derivative probe takes a single real
parent and, optionally, its eight ordered successor controls. No trees or
private data are loaded by either entry point.
"""
from pathlib import Path

import numpy as np

from . import dispatch_leaf as baseline, dispatch_local_observables as active
from . import dispatch_pool_accounts as accounts, dispatch_pool_model as model
from .record import require

FILES = list(dict.fromkeys([*baseline.FILES, *active.FILES, *accounts.FILES, *model.FILES,
                            Path(__file__).resolve()]))
TOL = 1.e-8
credit, production, peak = baseline.credit, baseline.production, baseline.peak


def _leaf_static(t,x,y,z):
    """Reconstruct receipt dates, both marginal products and final-good clearing."""
    m,p = t.m,t.m.p
    q,w,P,bond = y[:,0],y[:,3],y[:,4],y[:,6]
    Cprev,Ldue = x[:,5],x[:,19]
    old_order = (Ldue-(1.-m.late)*Cprev)/m.late
    a = p.inventory_survival
    held = m.pickup_r*Cprev
    L = Ldue-held+a*m.pickup_r*old_order
    reserve = m.e*((1.-m.late)*y[:,2]+m.late*Cprev)/a
    f = q+a*x[:,18]-(y[:,17]-m.qref)-reserve-(1.-m.e)*Ldue
    excess = np.maximum(f-m.c0.flexible,0.)
    pi = P+m.flex_k*excess
    require(min(f.min(),L.min(),w.min(),bond.min(),pi.min())>0.,
            'Interior pooled terminal quantities and prices')

    G = f+L
    s,c,n = p.alpha_s,p.alpha_c,p.labor_share
    alpha = t.alpha
    ef,el,ep = (1.-alpha)*s,(1.-alpha)*c,alpha*(s+c)
    af = ef/f+ep/G
    al = el/L+ep/G
    R = pi/af
    nd = n*R/w
    # Compute the multiplicative technology in logs. Independent of the
    # implementer's allocation and its marginal fields.
    constant = alpha*(s*np.log(s/(s+c))+c*np.log(c/(s+c)))
    yb = p.ab*p.fixed_factor**p.phi*np.exp(n*np.log(nd)+ef*np.log(f)+el*np.log(L)+ep*np.log(G)+constant)
    pb,p0 = R/yb,w/p.a0
    omega = p.omega_bar/(p.omega_bar+(1.-p.omega_bar)*np.exp(-x[:,0]))
    output = yb*pb**p.epsilon/omega
    y0 = (1.-omega)*p0**(-p.epsilon)*output
    N = nd+y0/p.a0+q/p.al

    dispatch_bill = p.storage_linear*held+.5*m.flex_k*excess**2
    expenses = p.storage_linear*reserve+dispatch_bill
    expenses += sum(z[k] for k in ('cq','cj','ac','storage','adjustment','extra'))
    cons = y[:,7:11]
    resources = output-cons.sum(1)-expenses
    index = (1.-omega)*p0**(1.-p.epsilon)+omega*pb**(1.-p.epsilon)-1.
    labor = w-p.labor_weight*N**p.labor_elasticity_power*cons[:,0]**p.gamma[0]
    raw_cash = (R+p0*y0-cons.sum(1)-expenses)/bond
    cash_D = (x[:,13]+x[:,15]*(P-x[:,16])+R-w*nd-P*f
              -(1.-m.e)*Ldue*z['point_price']-reserve*z['advance_price']-z['ac']-dispatch_bill)
    cap = cash_D-bond*p.debt_floors[2]
    shadow = z['shadow_due']+p.beta*a*m.pickup_r/m.late*(R*al)
    checks = dict(
        leaf_pool_inputs=peak(z['ds']-f,z['picked']-L,z['pool_use']-G,z['flex_price']-pi),
        leaf_pool_marginals=peak(z['pool_marginal_f']-R*af,z['pool_marginal_l']-R*al,
                                 z['pool_marginal_f']-pi,z['queue_shadow']-shadow),
        leaf_buyer_technology=peak(z['nd']-nd,z['nw']-N,z['yb']-yb,z['pb']-pb,z['p0']-p0,
                                   z['output']-output,z['y0']-y0,z['n0']-y0/p.a0,z['omega']-omega),
        leaf_pool_budget=peak(z['dispatch_bill']-dispatch_bill,z['raw_bond_sum']-raw_cash,
                              cons[:,2]+bond*z['next_bonds'][:,2]-cash_D,
                              cons[:,0]+bond*z['next_bonds'][:,0]-x[:,11]-w*N),
    )
    ledger = accounts.detail(t,x,z)
    checks['leaf_resources'] = peak(resources,raw_cash,ledger['acc'],
                                     resources-ledger['errors']['E38.final_resources_redundant_audit'])
    return np.column_stack((index,labor,raw_cash)),cap,checks


def leaf(t,x,v,z=None):
    """Report nonnegative raw, scaled and independent terminal errors."""
    core,m = t.core,t.m
    require(t.ns==27 and t.nu==32 and core.closure=='worker' and m.npositive==24
            and core.consumption==9
            and np.array_equal(core.fixed,np.delete(np.arange(26),[3,4,7])),
            'Original #607 worker terminal layout')
    require(len(x)>0 and x.shape==(len(v),27) and v.shape==(len(x),32)
            and all(a.dtype.kind=='f' and np.isfinite(a).all() for a in (x,v)),
            'Finite real terminal levels')
    z = t.allocation(x,v) if z is None else z
    y = m.positive_anchor*np.exp(v[:,:24])
    dual = v[:,26:]*m.c0.spot
    dest = production.target(core,x,y[:,4])
    target_q = m.positive_anchor[0]*np.exp(dest[:,0])
    target_a = m.positive_anchor[19:22]*np.exp(dest[:,19:22])
    current = production.marginal(m,x,y,y[:,0],y[:,19:22],dual)
    target = production.marginal(m,x,y,target_q,target_a,np.zeros_like(dual))
    curvature = m.k+m.p.adjustment_q*(1.+m.p.beta)
    qerr = (current['mc']-target['mc']+current['credit']-target['credit']
            +curvature*(y[:,0]-target_q))
    aerr = current['entry']-target['entry']
    desired = np.column_stack((dest,np.broadcast_to(core.h[:2],(len(x),2))))
    delta = v[:,:26]-desired
    delta[:,0],delta[:,19:22] = qerr/m.c0.spot,aerr/m.marginal_scale
    bases,cap,checks = _leaf_static(t,x,y,z)
    delta[:,9],errors = credit.terminal(m,z,dest[:,9],cap)
    gap = delta[:,17].copy()
    delta[:,17] = np.minimum(gap,z['inv']/m.qref)
    edge,inv = credit.stock.projected(dest[:,17],m.positive_anchor[17],m.qref)
    slots = m.c0.q*np.r_[m.shares-m.ded*m.mix,m.ded*m.mix]
    cells = np.minimum(current['gap']/slots,dual/m.c0.spot)
    fixed = delta[:,core.fixed]
    raw = t.residual(x,v,None,False)
    scaled = t.residual(x,v,None,True)
    units = np.array([1.,m.c0.wage,m.c0.output])
    reported = np.column_stack((bases,fixed,cells))
    normalized = np.column_stack((bases/units,fixed,cells))
    require(raw.shape==scaled.shape==v.shape and np.isfinite(raw).all()
            and np.isfinite(scaled).all(),'Original raw and scaled terminal rows')
    errors.update(checks)
    errors.update(leaf_raw=peak(raw,reported),leaf_scaled=peak(scaled,normalized),
                  leaf_match=peak(raw-reported,scaled-normalized),leaf_fixed=peak(fixed),
                  leaf_row=peak(raw[:,9]-delta[:,9],scaled[:,9]-delta[:,9]),
                  leaf_inventory=credit.stock.validity(z['inv'],gap),
                  leaf_target=peak(z['inv']-inv,v[:,17]-np.maximum(dest[:,17],edge)),
                  leaf_holdings=peak(z['h']-core.h),
                  leaf_quantity=peak(qerr),leaf_quantity_scaled=peak(delta[:,0]),
                  leaf_activity=peak(aerr),leaf_activity_scaled=peak(delta[:,19:22]),
                  leaf_balance=peak(current['bill'],target['bill']),
                  leaf_fee=peak(z['fee']-current['gross'],z['fee']-m.share*z['U']-current['net']),
                  leaf_cells=credit.stock.validity(current['gap'],dual))
    require(all(np.isfinite(e) and e>=0. for e in errors.values()),'Finite nonnegative leaf diagnostics')
    return errors


def jacobian(fn,point,*,step=2.e-5,tol=TOL):
    """Compare complex-step and two fourth-order centered stencils columnwise."""
    point = np.asarray(point)
    require(point.ndim==1 and len(point)>0 and point.dtype.kind=='f' and np.isfinite(point).all()
            and np.isfinite([step,tol]).all() and min(step,tol)>0.,'Finite local probe and tolerances')
    value,face = fn(point[None])
    require(value.ndim==face.ndim==2 and len(value)==len(face)==1
            and np.isfinite(value).all(),'Real baseline outputs and faces')
    axes = np.eye(len(point))

    def trial(d):
        z,selected = fn(point+d*axes)
        require(z.shape==(len(point),value.shape[1]) and np.isfinite(z).all()
                and selected.shape==(len(point),face.shape[1]),'Complete finite local probe')
        require(np.array_equal(selected,np.broadcast_to(face,selected.shape)),
                'Derivative trial crossed a kink or changed the active set')
        return z

    def difference(h):
        return (trial(h)-trial(-h))/(2.*h)

    tiny = 1.e-30
    complex_derivative = trial(1j*tiny).imag/tiny
    a,b,c = (difference(h) for h in (step,step/2.,step/4.))
    error = peak((4.*b-a)/3.-complex_derivative)
    smaller = peak((4.*c-b)/3.-complex_derivative)
    require(max(error,smaller)<=tol, f'Pool local derivative check failed: {error:.3g}, {smaller:.3g}')
    return complex_derivative,dict(columns=len(point),outputs=value.shape[1],stencil=error,half=smaller)


def _probe(t,has_children,rows):
    n = len(rows)
    x,v = rows[:,:27],rows[:,27:59]
    z = t.allocation(x,v)
    cols = ('ds','picked','flex_price','pool_use','pool_marginal_f','pool_marginal_l',
            'nd','nw','n0','pb','yb','y0','output','queue_shadow','raw_bond_sum','next_bonds')
    out = [z[k] for k in cols]
    child_z = None
    faces = []
    if has_children:
        child = rows[:,59:].reshape(n,8,32)
        children = t.move(x,z)
        child_z = t.allocation(children.reshape(-1,27),child.reshape(-1,32))
        out.extend([children.reshape(n,-1),*(child_z[k].reshape(n,-1) for k in cols)])
        faces.extend([child_z[k].real.reshape(n,8)>edge for k,edge in
                      (('ds',t.m.c0.flexible),('hurry',0.))])
    else:
        child = None
    states = {k:a.real for k,a in z.items()}
    future = None if child_z is None else {k:a.real for k,a in child_z.items()}
    faces.extend(active._layer(t,x.real,v.real,states,future).values())
    out.extend(t.residual(x,v,child,scaled) for scaled in (False,True))
    return np.column_stack(out), np.column_stack(faces)


def derivatives(t,x,v,child=None,*,step=2.e-5,tol=TOL):
    """Check all 27 state, 32 parent-control and optional 8x32 child columns."""
    x,v = np.asarray(x),np.asarray(v)
    require(x.shape in ((27,),(1,27)) and v.shape in ((32,),(1,32))
            and all(a.dtype.kind=='f' for a in (x,v)),'One real local parent')
    points = [x.ravel(),v.ravel()]
    if child is not None:
        child = np.asarray(child)
        require(child.shape in ((8,32),(1,8,32)) and child.dtype.kind=='f',
                'Eight separately perturbed successor controls')
        points.append(child.ravel())
    _,report = jacobian(lambda rows:_probe(t,child is not None,rows),
                        np.concatenate(points),step=step,tol=tol)
    return report

