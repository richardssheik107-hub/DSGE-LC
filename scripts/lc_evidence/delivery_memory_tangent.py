"""#557. Local moments of one signed d4 tree at fixed future innovations."""
from itertools import product
from pathlib import Path

import numpy as np

from . import live_arrival as source, live_arrival_verify as verify
from .record import ROOT, read, require

DOC = ROOT/'references/lc_evidence_delivery_memory_tangent_20261226.json'
P = read(DOC)
timed = verify.timed
FILES = list(dict.fromkeys([*source.FILES,*verify.FILES,DOC,Path(__file__).resolve()]))
STEP,STATE,DERIV = P['step'],P['state_tolerance'],P['derivative_tolerance']
NUM,DEN = (16,5),(0,4)


def close(a,b,tolerance,label):
    a,b = np.asarray(a),np.asarray(b)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.max(abs(a-b))<=tolerance,label)


def layout(t,x,v,j,update):
    require(j in (1,2) and isinstance(j,(int,np.integer)) and not isinstance(j,(bool,np.bool_))
            and len(x)==len(v)==len(update)==5 and t.lam==1. and not t.extra,
            'One unmodified d4 law and a registered score layer')
    require(np.array_equal(t.prob,np.full(8,.125)) and np.array_equal(t.m.prob,np.full(16,.0625))
            and np.array_equal(t.m.eps,np.asarray(list(product((-1.,1.),repeat=4)))),
            'Fixed sign order and equal weights')
    for k,(s,u,(g,H)) in enumerate(zip(x,v,update,strict=True)):
        n = 8**k
        require(s.shape==(n,27) and u.shape==g.shape==(n,32) and H.shape==(n,32,27)
                and all(np.isrealobj(a) for a in (s,u,g,H)),'Tree and Schur dimensions')
        if k<=j:
            require(all(np.isfinite(a).all() for a in (s,u,g,H)),'Finite prefix')
    require(abs(x[0][0,3]-t.m.p.shock_scales[3])<=STATE,'High-collateral opening')


def observed(z):
    values = np.column_stack([z[k] for k in ('planned','forward','q','spot')])
    require(np.isfinite(values).all() and values.real.min()>0,'Positive allocation levels')
    return np.log(values[:,:2]/values[:,2:])


def propagate(t,state,control,dx,du,next_state,next_control,H):
    """Verify the directional transition and the homogeneous parent equation."""
    X,U = state+1j*STEP*dx,control+1j*STEP*du
    z = t.allocation(X,U)
    Y = t.move(X,z)
    other = timed.transition(t,X,z)[:,1::2]
    close(Y.real,other.real,STATE,'Independent timed transition')
    close(Y.imag/STEP,other.imag/STEP,STATE,'Independent timed transition derivative')
    Y = Y.reshape(-1,27)
    close(Y.real,next_state,STATE,'Child levels and order')
    dy = Y.imag/STEP
    dv = np.einsum('nas,ns->na',H,dy)
    W = next_control+1j*STEP*dv
    residual = t.equations(X,z,t.allocation(Y,W),True)
    require(residual.shape==control.shape and np.isfinite(residual).all() and
            np.max(abs(residual.imag/STEP))<=DERIV,'Homogeneous scaled parent residual derivative')
    return observed(z),dy,dv


def tangent(t,x,v,j,update):
    """Return two mean log ratios and their 2x2 Jacobian (demand, materials).

    The caller supplies the elimination at this exact iterate. Its affine g is
    not a sensitivity. Local derivatives hold the solver's active faces fixed.
    """
    layout(t,x,v,j,update)
    anchor = np.asarray(t.m.positive_anchor)
    require(anchor.shape==(24,) and np.isfinite(anchor).all() and anchor.min()>0,
            'Original positive-control anchors')
    u = v[j-1]
    base = (np.log(anchor[list(NUM)])-np.log(anchor[list(DEN)]))+u[:,NUM]-u[:,DEN]
    J = np.empty((2,2))
    for col,positions in enumerate(((0,23),(1,))):
        dx = np.zeros_like(x[0],dtype=float)
        dx[0,list(positions)] = 1.
        du = np.einsum('nas,ns->na',update[0][1],dx)
        for k in range(j):
            values,dy,dv = propagate(t,x[k],v[k],dx,du,x[k+1],v[k+1],update[k+1][1])
            if k==j-1:
                direct = du[:,NUM]-du[:,DEN]
                close(values.real,base,STATE,'Log-level identity by node')
                close(values.imag/STEP,direct,STATE,'Log-derivative identity by node')
                J[:,col] = direct.mean(axis=0)
            dx,du = dy,dv
    return base.mean(axis=0),J
