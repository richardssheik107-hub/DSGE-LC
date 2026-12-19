"""Exact sign diagnostics for the same-date grade comparison. No time series stored here."""
from itertools import product
import numpy as np

from .record import close, require


def center(x):
    return np.asarray(x)-np.mean(x,axis=0)


def terms(p,q):
    """The last statistic is the price-first minus output-first lag product."""
    a,b=center(p),center(q)
    return np.stack([np.sum(a*b,axis=0),
                     np.sum(a[:-1]*b[1:]-a[1:]*b[:-1],axis=0)])


def metrics(p,q):
    x,y=center(p),center(q)
    norm=np.linalg.norm(x)*np.linalg.norm(y)
    require(norm>0,'No constant growth')
    lag=float(x[:-1]@y[1:]/norm)
    reverse=float(x[1:]@y[:-1]/norm)
    z=terms(p,q)/norm
    close(z[1],lag-reverse,1e-12)
    return dict(corr=float(z[0]),price_first=lag,quantity_first=reverse,
                order=float(z[1]),slope=float(x@y/(y@y)))


def mixture(p,q):
    """Exact correlation and direction extrema over every fixed log-grade mix.

    Inputs are (battery,industrial) in growth columns, then a quantity growth vector.
    """
    u,a=center(p).T
    b=u-a
    v=center(q)
    A,B,C,D,E=a@v,b@v,a@a,a@b,b@b
    point=np.clip(-D/E,0,1) if E else 0.
    require(np.linalg.norm(a+point*b)>1e-10 and v@v>0,'Constant price/volume')
    weights=[0.,1.]
    if B*D-A*E!=0:
        w=(A*D-B*C)/(B*D-A*E)
        if 0.<w<1.:
            weights.append(float(w))
    scores=[metrics(a+w*b,q)['corr'] for w in weights]
    ends=terms(p,q[:,None])/(np.linalg.norm(u)*np.linalg.norm(v))
    return dict(min_corr=min(scores),max_corr=max(scores),argmin=weights[np.argmin(scores)],
                argmax=weights[np.argmax(scores)],min_same=float(min(ends[0])),
                max_same=float(max(ends[0])),min_order=float(min(ends[1])),
                max_order=float(max(ends[1])))


def linear(q):
    """Adjoint of within-window differences, demeaning and lag contrast."""
    n=len(q)
    D=np.diff(np.eye(n+1),axis=0)
    x=center(q)
    lag=np.r_[x[1:],0.]-np.r_[0.,x[:-1]]
    return np.stack([D.T@x,D.T@center(lag)])


def pooled(vertices,q,scale):
    """Months by grade/timing vertices in log real prices. Common weights only."""
    coeff=linear(q)/scale
    score=coeff@vertices
    close(float(np.max(abs(score-terms(np.diff(vertices,axis=0),q[:,None])/scale))),0.,1.e-10)
    gaps=np.ptp(vertices,axis=1)**2/8
    possible_low=score.min(axis=1)+np.minimum(coeff,0)@gaps
    possible_high=score.max(axis=1)+np.maximum(coeff,0)@gaps
    exact_low=np.sum(np.where(coeff>0,vertices.min(axis=1),vertices.max(axis=1))*coeff,axis=1)
    exact_high=np.sum(np.where(coeff>0,vertices.max(axis=1),vertices.min(axis=1))*coeff,axis=1)
    lo,hi=np.maximum(exact_low,possible_low),np.minimum(exact_high,possible_high)
    require(np.all(lo<=score.min(axis=1)+1e-10) and np.all(hi>=score.max(axis=1)-1e-10),
            'Arithmetic envelope does not contain pure schedules')
    return dict(n=vertices.shape[1],log_min=score.min(axis=1).tolist(),
                log_max=score.max(axis=1).tolist(),arithmetic_lower=lo.tolist(),
                arithmetic_upper=hi.tolist(),vary_min=exact_low.tolist(),vary_max=exact_high.tolist())


def box(p,q,rate=False):
    """Global extrema of two unnormalized centered products, with attaining paths.

    p contains log level pairs. q contains log levels or log growth pairs.
    Fixing first and last levels determines each mean growth. A printed-rate
    variable is already a growth so its demeaning correction uses the first
    and last price changes. Fixing those also needs only four binary choices.
    A DP indexed by the previous two vertices then sums the local objective.
    """
    n=len(p)-1
    require(n>=3 and p.shape==(n+1,2) and q.shape==(n+1-int(rate),2)
            and np.all(p[:,1]>=p[:,0]) and np.all(q[:,1]>=q[:,0]),'Level boxes')
    table=np.array(list(product([0,1],repeat=4)))
    P=np.broadcast_to(p[:,[0,0,1,1]],(16,n+1,4)).copy()
    if rate:
        q=np.vstack([np.zeros((1,2)),q])
    Q=np.broadcast_to(q[:,[0,1,0,1]],P.shape).copy()
    slots=[(P,p,0),(P,p,n)]+([(P,p,1),(P,p,n-1)] if rate else [(Q,q,0),(Q,q,n)])
    for idx,(target,source,j) in enumerate(slots):
        target[:,j,:]=source[j,table[:,idx],None]
    def step(z):
        d=z[:,1:,None,:]-z[:,:-1,:,None]
        return d-(z[:,n,0]-z[:,0,0])[:,None,None,None]/n
    a=step(P)
    if rate:
        b=np.broadcast_to(Q[:,1:,None,:],a.shape)
        shift=(a[:,0,0,0]-a[:,-1,0,0])[:,None,None]/n
    else:
        b=step(Q)
        shift=0.
    trials=[]
    for k,sign in product([0,1],[1.,-1.]):
        reward=lambda t:sign*b[:,t]*(a[:,t] if k==0 else -shift)
        prev=reward(0)
        trace=[]
        for t in range(1,n):
            candidate=prev[:,:,:,None]+reward(t)[:,None,:,:]
            if k:
                candidate+=sign*(a[:,t-1,:,:,None]*b[:,t,None,:,:]
                                   -b[:,t-1,:,:,None]*a[:,t,None,:,:])
            trace.append(candidate.argmax(axis=1))
            prev=candidate.max(axis=1)
        i,h,j=np.unravel_index(np.argmax(prev),prev.shape)
        rev=[int(j),int(h)]
        for back in reversed(trace):
            rev.append(int(back[i,rev[-1],rev[-2]]))
        path=rev[::-1]
        x=P[i,np.arange(n+1),path]
        y=Q[i,np.arange(n+1),path]
        value=float(terms(np.diff(x),y[1:] if rate else np.diff(y))[k])
        close(value,float(sign*prev.max()),1.e-10)
        trials.append(dict(stat=k,side='upper' if sign>0 else 'lower',value=value,
                           prices=x.tolist(),quantities=(y[1:] if rate else y).tolist()))
    return trials
