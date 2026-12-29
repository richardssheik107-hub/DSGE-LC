"""#792. Conditional seller and purchase margins on the same physical witness."""
from pathlib import Path

import numpy as np

from . import (dispatch_commit_comparison as comparison, dispatch_commit_children as child,
               dispatch_commit_check as audit, dispatch_commit_flows as stock)
from .record import require, ROOT


seq = comparison.seq
mod = seq.mod
D = mod.D
REG = ROOT/'references/lc_evidence_dispatch_commit_inner_20261229.json'
FILES = list(dict.fromkeys([*comparison.FILES,comparison.PUBLIC,*child.FILES,*audit.FILES,
                            *stock.FILES,REG,Path(__file__).resolve()]))
TOL = 1.e-8


def lower_bound(z):
    """Positive stocks follow from E18 >= -tau, U1,U2,I2 >= 0.

    The coefficient multiplying ending free stock in E18 is positive.
    All displayed inventories are in original model units.
    """
    k, a, d = z['k_stock'], z['loss'], z['share']
    n = z['prob1']*z['M_I1']
    require(k>0. and 0.<a<=1. and 0.<=d<=1. and z['storage_quadratic']>=0. and
            np.min(n)>0. and min(z['qref'],z['pref'])>0., 'Monotone carry terms')
    tau = TOL*min(1.,z['pref'])
    zero = z['P1']+z['storage_linear']-k*z['free']-a*(n*z['P2']).sum(1)
    return (-tau-zero)/(z['storage_quadratic']+k*(1.+n.sum(1)))


def values(z):
    return np.concatenate([mod.base.order._value(z,z['flex'+k],k).ravel() for k in ('1','2')])


def conditional(z,du,dv):
    a = child.changes(z)
    e = np.eye(1,du.shape[1],du.shape[1]-1)[0]
    lines = a['constant'][:,None]*e+a['U1'][:,None]*du[:8]
    lines += (a['U2'].ravel()[:,None]*du[8:]+a['V2'].ravel()[:,None]*dv[8:]).reshape(8,8,-1).sum(1)
    return lines,a['tol']


def hull(z,b,band,extended):
    r = mod.constraints(b,band,True)
    if not extended:
        return r
    eye = np.eye(mod.JOINT)
    U = eye[D-1:mod.OWNER-1]
    V = eye[mod.OWNER-1:-1]
    du = U-np.r_[z['U1'],z['U2'].ravel()][:,None]*eye[-1]
    dv = V-values(z)[:,None]*eye[-1]
    lines,t = conditional(z,du,dv)
    return np.vstack((r,lines-t[:,None]*eye[-1],-lines-t[:,None]*eye[-1]))


def coefficients(z,b):
    a,d,u,k = (z[x] for x in ('loss','share','u','k_stock'))
    low = min(z['free'],np.min(lower_bound(z)))
    require(low>TOL*max(1.,z['qref']),'Interior E18 implied by this calibrated sample')
    p = b['system']
    F = z['Q']*np.vstack((p['f1'],p['f2'].reshape(64,D)))
    e = np.eye(D)[-1]
    v1 = z['Q']*p['v1']
    v2 = z['Q']*p['v2']
    I = z['free1'][:,None]*e+v1
    demand = np.r_[z['q_point1'],z['q_point2'].ravel()]
    entering = np.vstack((np.tile(z['free']*e,(8,1)),np.repeat(I,8,axis=0)))
    U = u*(d*(demand[:,None]*e+F)-a*entering)
    P = np.r_[z['P1'],z['P2'].ravel()]
    scale = (z['alpha_c']/z['alpha_s'])/np.r_[z['picked1'],z['picked2'].ravel()]
    identity = mod.base.order.identity(z)
    w,wa = mod.base.order._weights(z)
    r,l = z['pickup_r'],z['late']
    coef = np.r_[(1.-l-r)*w,((l+a*r)*w[:,None]*wa).ravel()]
    service = (l*z['advance_share']*d/a)*w
    m,n = z['prob']*z['M_I'],z['prob1']*z['M_I1']
    g = z['E18']*e-k*(m@v1)
    g1 = (z['E181'][:,None]*e+(z['storage_quadratic']+k)*v1
          -k*np.einsum('ij,ijk->ik',n,v2-v1[:,None,:]))
    G = np.vstack((g,g1,identity['xi']*e))
    L = np.zeros((10,72))
    L[0,:8] = -a*(1.-d)*m
    L[1:9,:8] = -d*np.eye(8)
    L[1:9,8:] = -a*(1.-d)*np.repeat(np.eye(8),8,axis=1)*n.ravel()
    L[9,:8] = -service
    R = np.zeros_like(L)
    R[9] = -coef
    c = child.changes(z)
    A,B = np.zeros((8,72)),np.zeros((8,72))
    A[:,:8] = c['U1'][:,None]*np.eye(8)
    A[:,8:] = np.repeat(np.eye(8),8,axis=1)*c['U2'].ravel()
    B[:,8:] = np.repeat(np.eye(8),8,axis=1)*c['V2'].ravel()
    L,R = np.vstack((L,A)),np.vstack((R,B))
    G = np.vstack((G,c['constant'][:,None]*e))
    G -= (L@np.r_[z['U1'],z['U2'].ravel()]+R@values(z))[:,None]*e
    return dict(F=F,G=G,L=L,R=R,U=U,price=P,scale=scale,k=z['flex_k'],star=z['flex_star'],
                tol=c['tol'],low=float(low),e=e)


def margins(c,x,tangent=False):
    """Return original values or a 92-column tangent exact at x, including intercept."""
    f = c['F']@x
    u = c['U']@x
    delta = np.maximum(f-c['star'],0.)
    unit = c['price']+c['k']*delta
    if not tangent:
        return c['G']@x+c['L']@np.maximum(u,0.)+c['R']@(c['scale']*unit*f)
    active = c['k']*(f>c['star'])
    v = c['scale'][:,None]*((unit+active*f)[:,None]*c['F']
                            -(active*f**2)[:,None]*c['e'])
    return c['G']+c['L']@((u>0.)[:,None]*c['U'])+c['R']@v


def replay(z,first,second,box,truth,s,t,band,b,c,x):
    b0 = b['system']
    p = stock.audit(first,second,box,s,t,truth,x,band)
    q,f,q2,f2 = (z['Q']*p[k] for k in ('q1','f1','q2','f2'))
    h = audit.direct(z,s,q,f,q2,f2)
    i = z['free1']+z['Q']*p['v1']
    H = child.direct(z,f,f2,i)
    raw = np.r_[h['g_parent'],h['g_first'],h['xi'],H]
    discrepancy = float(np.max(np.abs(raw-margins(c,x))))
    require(discrepancy<=1.e-9,'Independent levels, cashflows and tangent primitives')
    violation = float(max(0.,np.max(b0['rows']@x),np.max(b['band']@x) if band else 0.))
    primary = p['ok'] and h['local_ok'] and not h['boundary'] and violation<=1.e-9
    continued = primary and np.all(abs(H)<=c['tol'])
    return dict(physical=bool(p['ok']),violation=violation,replay=float(p['violation']),
                difference=discrepancy,stock=h['g_error'],min_flex=h['min_flex'],
                parent=h['xi'],parent_tol=h['xi_tol'],next=float(np.max(abs(H))),
                next_ratio=float(np.max(abs(H)/c['tol'])),primary=bool(primary),
                continued=bool(continued),movement=float(np.mean(abs(b['other']@x))),
                child=H.tolist(),g=raw[:9].tolist())
