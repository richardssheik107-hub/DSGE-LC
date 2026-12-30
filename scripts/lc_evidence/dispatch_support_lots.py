"""#981. Level-flow LP for flexible delivery months under fixed two-cohort contracts."""
import numpy as np
from scipy.optimize import linprog

from .record import require

A = .99
EPS = 1.e-8
VARIANTS = ('open','no_old','restored')
OBJECTIVES = ('gross','add','cut')


def layout(n):
    size = 6*n+n*(n+1)
    eye = np.eye(size)
    return *eye[:6*n].reshape(6,n,size),eye[6*n:].reshape(n+1,n,size)


def conditions(v,bands,variant):
    """A lot in row i, column j is measured *before* losses (in due-month units)."""
    n = len(v)
    require(n in (2,3) and variant in VARIANTS and bands.shape==(n,2,2),'Fixed dynamic horizons')
    q,s,s0,x,f,i0,w0,w,reserve,batch,f0 = v.T
    lo,hi = bands[:,0],bands[:,1]
    Y,I,W,add,cut,K,D = layout(n)
    # The opening backlog is assigned to dates of actual release, not added to physical stock.
    i,j = np.indices((n+1,n))
    delivered = np.einsum('ij,ijk->jk',A**np.maximum(0,j+1-i),D)+add
    first = np.eye(n)[0]
    opening = i0[0]
    rhs,b = [],[]
    def le(M,r):
        rhs.extend(np.atleast_2d(M))
        b.extend(np.atleast_1d(r))
    def eq(M,r):
        le(M,r)
        le(-M,-np.asarray(r))
    le(D[0].sum(0),0. if variant=='no_old' else opening)
    eq(D[1:].sum(1)+K+cut,f)
    le(W,2*w)
    le(-Y,-batch)
    if variant=='restored':
        le(K,np.zeros(n))
        eq(W[-1],w[-1])
    prev = np.eye(n,k=-1)
    eq(I-A*prev@I-Y+delivered,-batch+A*opening*first)
    # The current and previous stock and output are one continuous sequence of levels.
    for idx,(array,r,initial) in enumerate(((Y,np.zeros(n),1.),(I+W,reserve,s0[0]))):
        lag = prev@array
        base = prev@r+initial*first
        le(array-hi[:,idx,None]*lag,hi[:,idx]*base-r)
        le(lo[:,idx,None]*lag-array,r-lo[:,idx]*base)
    # Unshipped commitments are earmarked only from their original due date onwards.
    for t in range(1,n+1):
        weights = A**np.arange(t-1,-1,-1)
        held = weights@(K[:t]+D[1:t+1,t:].sum(1))
        held += A**t*D[0,t:].sum(0)
        le(held-I[t-1],0.)
    # All variables have finite physical upper bounds, used to certify a dual lower bound.
    qmax = max(1.,float(np.max(hi[:,0].cumprod())))
    smax = s0[0]*max(1.,float(np.max(hi[:,1].cumprod())))
    cap = float(1.+qmax+smax+max(float(f.max()),float(2*w.max()),float(opening)))
    obj = np.array([(add+cut).sum(0),add.sum(0),cut.sum(0)])
    return np.asarray(rhs),np.asarray(b),obj,cap


def slack_model(M,r,cap):
    return np.column_stack((M,-np.ones(len(r)))),np.eye(M.shape[1]+1)[-1],max(cap,1.+abs(r).max())


def check(M,r,c,cap,z,u):
    """Use any nonpositive multipliers and minimize the Lagrangian over a box."""
    require(np.isfinite(z).all() and np.isfinite(u).all(),'Finite certificate')
    gap = float(max(0.,(M@z-r).max(),z.max()-cap,-z.min()))
    u = np.minimum(u,0.)
    value = float(c@z)
    low = float(r@u+cap*np.minimum(0.,c-u@M).sum())
    require(max(gap,abs(value-low))<=EPS,'Primal and dual bounds')
    return value,max(low,0.),gap


def physical(v,bands,variant,z):
    """Rebuild the total factory balance and each lot at each date, independently."""
    n = len(v)
    y,inv,w,add,cut,end = z[:6*n].reshape(6,n)
    assign = z[6*n:].reshape(n+1,n)
    prev_q,prev_s,prev_w = 1.,v[0,2],v[0,6]
    retained = v[0,5]
    error = max(0.,-z.min(),assign[0].sum()-(retained if variant!='no_old' else 0.))
    if variant=='restored':
        error = max(error,float(end.max()),abs(w[-1]-v[-1,7]))
    for j in range(n):
        q,s,s0,x,f,i0,w0,w1,reserve,batch,_ = v[j]
        picked = x+w1-A*w0-w[j]+A*prev_w
        shipped = sum(assign[i,j]*A**max(0,j+1-i) for i in range(n+1))+add[j]
        closing = inv[j]+reserve+w[j]
        lower,upper = bands[j]*[prev_q,prev_s]
        # Row j+1 is due today. Goods taken early are no longer at the plant.
        unpaid = sum(A**(j+1-i)*(assign[i,j+1:].sum()+(end[i-1] if i else 0.))
                     for i in range(j+2))
        error = max(error,unpaid-inv[j],w[j]-2*w1,batch-y[j],-picked,
                    abs(assign[j+1].sum()+cut[j]+end[j]-f),
                    abs(y[j]+A*prev_s-picked-shipped-closing),
                    abs(A*retained+y[j]-batch-shipped-inv[j]),
                    max(lower-[y[j],closing]),max([y[j],closing]-upper))
        retained,prev_q,prev_s,prev_w = inv[j],y[j],closing,w[j]
    require(error<=EPS,'Dated lot and ownership verification')
    return float(error)


def optimum(M,r,c,cap):
    return linprog(c,A_ub=M,b_ub=r,bounds=(0.,cap),method='highs-ds',
                   options={'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})


def solve(v,bands,variant):
    M,r,c,cap = conditions(v,bands,variant)
    n = M.shape[1]
    # Position zero identifies phase I (-1), solved target (1), or zero by containment (0).
    answer = np.zeros((3,n+2+len(r)))
    for k in range(3):
        row = optimum(M,r,c[k],cap)
        if k==0 and row.status==2:
            G,h,big = slack_model(M,r,cap)
            alt = optimum(G,r,h,big)
            require(alt.success and check(G,r,h,big,alt.x,alt.ineqlin.marginals)[1]>EPS,
                    'Infeasible cannot be a numerical refusal')
            answer[0] = np.r_[-1.,alt.x,alt.ineqlin.marginals]
            break
        require(row.success,'Unresolved LP '+str(row.message))
        value,lower,err = check(M,r,c[k],cap,row.x,row.ineqlin.marginals)
        physical(v,bands,variant,row.x)
        answer[k] = np.r_[1.,row.x,0.,row.ineqlin.marginals]
        if k==0 and value<=EPS:
            break
    return answer


def replay(v,bands,variant,cert):
    M,r,c,cap = conditions(v,bands,variant)
    n = M.shape[1]
    require(cert.shape==(3,n+2+len(r)),'Complete LP records')
    if cert[0,0]==-1:
        require(not cert[1:].any(),'No quantity from failed ledger')
        G,h,big = slack_model(M,r,cap)
        val,low,err = check(G,r,h,big,cert[0,1:n+2],cert[0,n+2:])
        require(low>EPS,'Positive slack required')
        return None,1,err,abs(val-low)
    values = np.zeros((3,2))
    runs,error,width = 0,0.,0.
    for j,item in enumerate(cert):
        if item[0]==0.:
            require(j>0 and values[0,1]<=EPS and not item.any(),'Only trivial secondary objective')
            values[j,1] = values[0,1]
            continue
        require(item[0]==1 and item[n+1]==0.,'Saved solution flag')
        z = item[1:n+1]
        optimum_value,lo,err = check(M,r,c[j],cap,z,item[n+2:])
        values[j] = lo,optimum_value
        width = max(width,abs(optimum_value-lo))
        error = max(error,err,physical(v,bands,variant,z))
        runs += 1
    require(values[0,1]+EPS>=values[1:,0].sum(),'Do not add optima as if jointly attained')
    return values,runs,error,width
