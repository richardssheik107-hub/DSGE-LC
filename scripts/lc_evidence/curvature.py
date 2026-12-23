"""Local, dated second derivatives of the implicit stochastic decision map.

Preserve exact nonlinear settlement before evaluating the graph. The pricing
coordinate has a scalar quadratic equation. Use the root connected to zero.
Interior Euler accuracy is evaluated separately on independent branch states.
"""
from pathlib import Path
import numpy as np

from . import settled_read as br
from .record import require

st,wp,hw,hr = br.st,br.wp,br.sb.hw,br.hr
ot = st.ot
FILES = [*br.FILES,Path(__file__).resolve()]
# Collateral only affects slack. Inherited h and F enter via the exact cash transfer.
KEEP = np.r_[0:3,4:14,17:27]
I,J = np.triu_indices(len(KEEP))
DIAG = I==J
PLAN = dict(axes=KEEP.tolist(),step=.0001,probe_dates=[3,4],stop=24,
            feedback='Second order in cash-adjusted states. Static CES index via wages.',
            jacobian='Complex-step. Symmetric directional second differences along tangent controls.')


def dec(m,x,centre,diagnostics=None):
    ref,v,H,C = centre
    dx = x-ref
    a = m.c0.spot
    initial = a*(1.+v[4])
    dx[:,12:14] += hw.relative_cash(x,ref,np.full(len(x),initial))
    z = dx[:,KEEP]/m.widths[KEEP]
    d = np.zeros_like(z)
    d[:,11:13] = a*(x[:,14:16]-ref[14:16])/m.widths[12:14]
    Hp,Q = H[4],C[4]
    const = z@Hp+(z[:,I]*z[:,J])@Q
    slope = d@Hp+(z[:,I]*d[:,J]+z[:,J]*d[:,I])@Q
    square = (d[:,I]*d[:,J])@Q
    den = 1.-slope
    disc = den**2-4.*square*const
    require(disc.real.min()>0. and den.real.min()>0.,'Local price root')
    move = 2.*const/(den+np.sqrt(disc))
    z += d*move[:,None]
    u = v+z@H.T+(z[:,I]*z[:,J])@C.T
    result = st.budget_graph(m,x,u,'wage')
    if diagnostics is not None:
        op = wp.operating(m,x,result)
        actual = x-ref
        actual[:,12:14] += hw.relative_cash(x,ref,op['spot'])
        du = actual[:,KEEP]/m.widths[KEEP]
        implied = v+du@H.T+(du[:,I]*du[:,J])@C.T
        raw,net,resources = hw.budgets(m,x,op)
        diagnostics.append(dict(n=len(x),cash=hw.peak((du-z)[:,11:13]*m.widths[12:14]),
            map_error=hw.peak(implied-u),budgets=hw.peak(raw),settlements=hw.peak(net),
            resources=hw.peak(resources),min_consumption=float(op['consumption'].min())))
    return result


def local(m,centres,t,diagnostics=None):
    centre = tuple(a[t] for a in centres)
    def control(x):
        return dec(m,x,centre,diagnostics)
    def tail(y,levels):
        u = y.reshape(-1,m.ns)
        return wp.operating(m,u,control(u))
    return control,tail


def fit(m,ref,initial,other,step):
    # Coefficients are in normalized coordinates, not in tons or monetary units.
    def residual(x,u):
        z = wp.operating(m,x,u)
        y = m.successors(x,z).reshape(-1,m.ns)
        future = wp.operating(m,y,dec(m,y,other))
        return st.c.equations(m,x,z,future,True)
    k = len(KEEP)
    E = np.eye(m.ns)[KEEP]*m.widths
    v = initial.copy()
    eps = 1.e-20
    states = ref+1j*eps*np.vstack([np.zeros((1+m.nu,m.ns)),E])
    guide = 1j*eps*np.eye(1+m.nu+k,m.nu,k=-1)
    for j in range(8):
        F = residual(states,v+guide)
        A = F[1:m.nu+1].imag.T/eps
        f = F[0].real
        if hw.peak(f)<1.e-11:
            break
        v -= np.linalg.solve(A,f)
    require(hw.peak(f)<1.e-11,'Reference solve')
    H = np.linalg.solve(A,-F[1+m.nu:].imag.T/eps)
    # The diagonal direction is one unit, mixed directions are e_i+e_j.
    D = np.eye(k)[I]+np.eye(k)[J]
    D[DIAG] *= .5
    delta = step*D
    plus = residual(ref+delta@E,v+delta@H.T)
    minus = residual(ref-delta@E,v-delta@H.T)
    rhs = (plus+minus-2.*f)/(2.*step**2)
    Q = np.linalg.solve(A,-rhs.T)
    diag = Q[:,DIAG]
    Q[:,~DIAG] -= diag[:,I[~DIAG]]+diag[:,J[~DIAG]]
    return (ref,v,H,Q),dict(peak=hw.peak(f),steps=j,correction=hw.peak(v-initial),
                             slope=hw.peak(H),curvature=hw.peak(Q))


def centres(m,graph,step):
    X,V,H = graph
    T = PLAN['stop']
    require(m.ns==27 and len(X)==T+1 and np.min(m.widths[KEEP])>0.,'State axes')
    target = (X[-1],V[-1],H[-1][:,KEEP]*m.widths[KEEP],np.zeros((m.nu,len(I))))
    saved = [target]
    logs = {}
    for t in range(T-1,2,-1):
        target,logs[str(t)] = fit(m,X[t],V[t],target,step)
        saved.append(target)
    # Store only dates 3,...,T. No fabricated coefficients for dates 0,1,2.
    return [np.stack(b) for b in zip(*saved[::-1],strict=True)],logs


def rule(m,bank,t,diagnostics=None):
    require(3<=t<=PLAN['stop'],'Forecast date')
    return local(m,bank,t-3,diagnostics)
