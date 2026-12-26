"""Check #481 certificates in raw levels, without importing a solver."""
import numpy as np

from .record import require

ROUTES = ('sc','mica','salt','recycle')


def witness(p,proof,strict=True):
    """Replay every historical and subsequent production lot at both ages."""
    a = p.panel
    s = np.array(proof['rates'],float).reshape(2,4,2)
    w = np.array(proof['weights'],float)
    n = len(p.low)
    require(w.shape==(n,4) and np.isfinite(w).all() and np.isfinite(s).all(), 'Finite assignments')
    violations = [-w.min(),max(abs(w.sum(1)-1.)),-s.min(),s.max()-1.,(s[:,:,1]-s[:,:,0]).max()]
    if p.proxy is not None:
        violations.append(max(abs(w[0]-p.proxy)))
    for j,line in enumerate(ROUTES):
        shift = s[1,j]-s[0,j]
        if p.line not in ('joint',line):
            violations.append(max(abs(shift)))
        elif p.direction!='free':
            violations.append(max(shift if p.direction=='down' else -shift))
    # A single vector of cohort shares must supply both age contributions.
    L,U = p.fixed
    amounts = []
    for source,new,q,bound in [(a.low_flow,p.low,a.qlo,L),(a.high_flow,p.high,a.qhi,U)]:
        batches = np.vstack([source,w*new[:,None]])
        curves = np.where(np.arange(len(batches))[:,None,None] < a.split_at,s[0],s[1])
        held = np.sum(curves*batches[:,:,None],axis=1)
        stock = held[:,0].copy()
        stock[1:] += held[:-1,1]
        amounts.append(np.r_[stock[a.pos],stock[len(source):]]+bound*np.r_[q,new])
    high = np.r_[a.hi,p.measured]
    low = np.r_[a.lo,p.measured]
    mass_error = max(0.,max(amounts[0]-high),max(low-amounts[1]))
    ok = max(violations)<=1.e-9 and mass_error<=1.e-5
    if strict:
        require(ok,'Invalid common survival or route allocation witness')
        return dict(error=float(mass_error),fraction=float(max(0.,max(violations))))
    return ok


def rebuild(p,box):
    """Separate scalar construction of the inequalities used for a dual proof."""
    a = p.panel
    L,U = p.fixed
    n = len(p.low)
    dim = 17+12*n
    matrix,targets = [],[]
    def put(target,*terms):
        row = np.zeros(dim)
        for col,value in terms:
            row[col] += value
        matrix.append(row)
        targets.append(target)
    def weight(i,j):
        return 16+4*i+j
    def amount(i,j,k):
        return 16+4*n+8*i+2*j+k
    for X,Q,limit,obs,sign in [(a.low_flow,a.qlo,L,a.hi,1.),(a.high_flow,a.qhi,U,a.lo,-1.)]:
        for i,t in enumerate(a.pos):
            terms = [(8*int(t-k>=a.split_at)+2*j+k,sign*X[t-k,j]/Q[i])
                     for j in range(4) for k in (0,1)]
            put(sign*(obs[i]/Q[i]-limit),*terms)
    for start in range(0,16,2):
        put(1.,(start,1.))
        put(0.,(start,-1.),(start+1,1.))
    if p.line!='joint':
        chosen = ROUTES.index(p.line)
        for sign in (1.,-1.):
            for j in range(8):
                if j//2!=chosen:
                    put(0.,(j,-sign),(j+8,sign))
        if p.direction!='free':
            sign = 1. if p.direction=='down' else -1.
            for j in (2*chosen,2*chosen+1):
                put(0.,(j,-sign),(j+8,sign))
    for limits,sign in ((box[1],1.),(box[0],-1.)):
        for j in range(8):
            put(sign*limits[j],(8+j,sign))
    for sign in (1.,-1.):
        for i in range(n):
            put(sign,*[(weight(i,j),sign) for j in range(4)])
    if p.proxy is not None:
        for sign in (1.,-1.):
            for j in range(4):
                put(sign*p.proxy[j],(weight(0,j),sign))
    for edge,sign in ((box[0],-1.),(box[1],1.)):
        for complement in (False,True):
            for i in range(n):
                for j in range(4):
                    for k in (0,1):
                        r = 2*j+k
                        value = sign*edge[r]
                        if complement:
                            put(value,(8+r,sign),(amount(i,j,k),-sign),(weight(i,j),value))
                        else:
                            put(0.,(amount(i,j,k),sign),(weight(i,j),-value))
    for complement in (False,True):
        for i in range(n):
            for j in range(4):
                if complement:
                    put(0.,(9+2*j,1.),(8+2*j,-1.),(amount(i,j,1),-1.),(amount(i,j,0),1.))
                else:
                    put(0.,(amount(i,j,1),1.),(amount(i,j,0),-1.))
    for X,q,f,sign in ((a.low_flow,p.low,L,1.),(a.high_flow,p.high,U,-1.)):
        for i in range(n):
            terms = [(amount(i,j,0),sign) for j in range(4)]
            for j in range(4):
                if i:
                    terms.append((amount(i-1,j,1),sign*q[i-1]/q[i]))
                else:
                    terms.append((9+2*j,sign*X[-1,j]/q[i]))
            put(sign*(p.measured[i]/q[i]-f),*terms,(-1,-1.))
    bound = np.ones(dim)
    bound[-1] = 2.+U+max(p.measured/p.low)+max(max(p.high),a.high_flow[-1].sum())/min(p.low)
    return np.array(matrix),np.array(targets),bound


def review(task,state,evidence):
    seen = []
    def one(box,node):
        kind = node['kind']
        if kind=='partition':
            j = node['column']
            require(0<=j<8,'Rate coordinate')
            left,right = box.copy(),box.copy()
            left[1,j] = right[0,j] = (box[0,j]+box[1,j])*.5
            one(left,node['left'])
            one(right,node['right'])
            return
        require(kind in ('margin','empty'),'Certified rejection at every leaf')
        A,b,upper = rebuild(task,box)
        v = np.array(node['dual'],dtype=np.longdouble)
        require(v.shape==b.shape and np.isfinite(v).all() and v.max()<=0.,'Nonpositive dual')
        gap = v@A
        gap[-1] -= float(kind=='margin')
        value = v@b-np.maximum(gap,0.)@upper-1.e-10
        require(value>1.e-7 and abs(value-node['lower'])<=1.e-8,'Separation with bound correction')
        seen.append(float(value))
    if state=='possible':
        require(evidence['kind']=='possible','Witness supplied')
        return witness(task,evidence)
    if state=='open':
        require(evidence['kind']=='open','No answer record')
        return dict(unresolved=True)
    require(state=='excluded','Certificate class')
    one(np.stack([np.zeros(8),np.ones(8)]),evidence)
    return dict(leaves=len(seen),smallest=min(seen))
