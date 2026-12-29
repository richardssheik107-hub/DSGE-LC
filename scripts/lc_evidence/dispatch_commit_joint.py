"""#791. A joint envelope on all contingent shipments and a certified movement lower bound."""
from pathlib import Path

import numpy as np

from . import (dispatch_commit_purchases as purchase, dispatch_commit_release as release,
               dispatch_commit_summary as prior)
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_dispatch_commit_flex_20261229.json'
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*release.FILES,Path(purchase.__file__).resolve(),
                            REG,Path(__file__).resolve()]))
old = prior.run
base = old.outer
expand = base.expand
D = release.D
OWNER = D+72
JOINT = OWNER+72
DISTANCE = JOINT+56


def bounds(z,first,second,s):
    q1 = first['toll']+first['installed'].sum(-1)
    hi1 = first['flex']+q1-first['q']
    lo1 = -first['free']
    upper1 = hi1-lo1
    upper2 = second['flex']+second['free_floor']+.99*hi1[:,None]
    upper2[s] += second['toll'][s]+second['installed'][s].sum(-1)-second['q'][s]
    return tuple(a*z['Q'] for a in (upper1,upper2,lo1,hi1))


def positive(y,x,lo,hi):
    """Vectorized valid lower and upper lines for U for all 72 siblings."""
    require(np.isfinite([lo,hi]).all() and (hi>lo).all(),'Service domain')
    c = np.eye(1,y.shape[1],y.shape[1]-1)[0]
    sec = (np.maximum(hi,0.)-np.maximum(lo,0.))/(hi-lo)
    top = y-sec[:,None]*x-(np.maximum(lo,0.)-sec*lo)[:,None]*c
    return np.vstack((-y,x-y,top))


def bundle(z,first,second,s,t,box,band):
    b = release.system(first,second,box,'installed',s,t)
    u1,u2,low1,high1 = bounds(z,first,second,s)
    a,d,u,k = (z[n] for n in ('loss','share','u','k_stock'))
    require(z['free']>base.TOL and a==.99 and np.min(u1-z['flex1'])>=-1.e-11
            and np.min(u2-z['flex2'])>=-1.e-11,'Positive holding and capacity')
    f1,f2,v1,v2 = (expand(b[key],OWNER)*z['Q'] for key in ('f1','f2','v1','v2'))
    unit = np.eye(OWNER)
    e = unit[-1]
    U = unit[D-1:-1]
    coeff = np.r_[u*(d*z['q_point1']-a*z['free']),
                  (u*(d*z['q_point2']-a*z['free1'][:,None])).ravel()]
    F = np.vstack((f1,f2.reshape(64,OWNER)))
    x = coeff[:,None]*e+u*d*F
    x[8:] -= u*a*np.repeat(v1,8,axis=0)
    lo = coeff.copy()
    hi = coeff+u*d*np.r_[u1,u2.ravel()]
    lo[8:] -= u*a*np.repeat(high1,8)
    hi[8:] -= u*a*np.repeat(low1,8)
    service = positive(U,x,lo,hi)
    m = z['prob']*z['M_I']
    n = z['prob1']*z['M_I1']
    du = U[:8]-z['U1'][:,None]*e
    du2 = U[8:].reshape(8,8,-1)-z['U2'][...,None]*e
    # Differences around D. Current and descendant losses occur only once.
    g = z['E18']*e-m@(a*(1.-d)*du+k*v1)
    future = a*(1.-d)*du2+k*(v2-v1[:,None,:])
    g1 = (z['E181'][:,None]*e-d*du+(z['storage_quadratic']+k)*v1
          -np.einsum('ij,ijk->ik',n,future))
    tau = base.TOL*min(1.,z['pref'])
    eps = base.TOL*min(1.,z['qref'])
    cap = (z['P1']+z['storage_linear']-k*z['free']-a*(n*z['P2']).sum(1)
           +(z['storage_quadratic']+k+k*n.sum(1))*eps)
    owner = np.vstack((g-tau*e,-g-tau*e,-g1-tau*e,g1-np.maximum(cap,tau)[:,None]*e))
    w = purchase.lines(z,np.maximum(u1,z['flex1']),np.maximum(u2,z['flex2']))
    unit = np.eye(JOINT)
    V = unit[OWNER-1:-1]
    one = unit[-1]
    flex = expand(F,JOINT)
    lines = [V-w['hi_slope'][:,None]*flex-w['hi_constant'][:,None]*one]
    for m1,m2 in zip(w['lo_slope'].T,w['lo_constant'].T,strict=True):
        lines.append(m1[:,None]*flex+m2[:,None]*one-V)
    root = base.order.identity(z)
    xi = (root['xi']*one-w['coef']@(V-w['original'][:,None]*one)
          -w['service']@expand(du,JOINT))
    lines.extend([xi-root['tol']*one,-xi-root['tol']*one])
    other = np.arange(8)!=s
    delta = (b['f2'][other]-second['flex'][other,:,None]*b['head'][-1]).reshape(56,D)
    physical = expand(b['rows'],OWNER)
    return dict(system=b,baseline=np.vstack((physical,service,owner)),buyer=np.vstack(lines),
                band=band@b['head'],other=delta)


def constraints(z,band,joint):
    x = z['baseline']
    if band:
        x = np.vstack((x,expand(z['band'],OWNER)))
    if joint:
        return np.vstack((expand(x,JOINT),z['buyer']))
    return x


def objective(z,rows):
    change = expand(z['other'],DISTANCE)
    epigraph = np.eye(DISTANCE)[JOINT-1:-1]
    return np.vstack([expand(rows,DISTANCE),change-epigraph,-change-epigraph]),epigraph.mean(0)


def nonlinear(z,b,x):
    h = np.r_[x[:D-1],1.]
    q1,f1,q2,f2 = (z['Q']*(b[k]@h) for k in ('q1','f1','q2','f2'))
    a,d,u = z['loss'],z['share'],z['u']
    I = a*z['free']+q1-z['batch1']-f1
    J = a*I[:,None]+q2-z['batch2']-f2
    U = u*np.maximum(d*(z['q_point1']+f1)-a*z['free'],0.)
    W = u*np.maximum(d*(z['q_point2']+f2)-a*I[:,None],0.)
    audit = old.exact
    g = audit._carry(z,z['free'],z['free_prev'],z['U'],z['P'],I,U,z['P1'],z['prob']*z['M_I'])
    g1 = audit._carry(z,I,z['free'],U,z['P1'],J,W,z['P2'],z['prob1']*z['M_I1'])
    ans = audit._seller(z,np.r_[z['free'],I],np.r_[g,g1])
    ans.update(audit._buyer(z,f1,f2,z['U'],U))
    floor = min(f1.min(),f2.min())
    err = max(0.,-float(floor),-float(I.min()),-float(J.min()),
              float((z['batch1']-q1).max()),float((z['batch2']-q2).max()))
    ans.update(flow_error=err,flow_ok=bool(err<=base.TOL),min_flex=float(floor),
               boundary=bool(floor<=base.TOL))
    require(np.isfinite([err,ans['xi'],ans['g_error']]).all(),'Original nonlinear margins')
    return ans
