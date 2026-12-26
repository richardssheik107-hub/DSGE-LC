"""Scalar checks of #485 movement inequalities and binary certificates."""
import numpy as np

from .delivery_extension_check import rebuild, witness
from .record import require


def rows_of(p,c,box):
    base,b,_ = rebuild(p,box)
    n = len(p.low)
    k = n-c.skip
    base_width = base.shape[1]-1
    total = base_width+12*k+1
    H = np.zeros((len(b)+8*n+13*k,total))
    H[:len(b),:base_width] = base[:,:-1]
    rhs = np.zeros(len(H))
    rhs[:len(b)] = b
    q = len(b)
    for sign,target in [(1,c.upper),(-1,c.lower)]:
        for i in range(n):
            for r in range(4):
                H[q,16+4*i+r] = sign
                rhs[q] = sign*target[r]
                q += 1
    def row(t,r,a):
        w = 16+4*t+r
        s0 = 16+4*n+8*t+2*r
        return [[(w,1.),(s0,-1.)],[(s0,1.),(s0+1,-1.)],[(s0+1,1.)]][a]
    for i in range(k):
        t = i+c.skip
        for r in range(4):
            for a in range(3):
                for j,v in row(t,r,a):
                    H[q,j] += v
                if i:
                    for j,v in row(t-1,r,a):
                        H[q,j] -= v
                else:
                    # Reference composition (known June or July); its two rates are variable.
                    s = 8+2*r
                    ref = c.anchor[r]
                    if a==0:
                        H[q,s] += ref
                        rhs[q] = ref
                    elif a==1:
                        H[q,s] -= ref
                        H[q,s+1] += ref
                    else:
                        H[q,s+1] -= ref
                H[q,base_width+12*i+3*r+a] = -1.
                q += 1
    for i in range(k):
        H[q,base_width+12*i:base_width+12*(i+1)] = 1.
        H[q,-1] = -1.
        q += 1
    require(q==len(H),'All scalar lifting rows')
    return H,rhs


def total_variation(a,b):
    # A distinct formulation: one minus their maximum matched probability.
    return 1.-sum(min(x,y) for x,y in zip(a,b,strict=True))


def check(task,c,answer):
    error=duality=0.
    def visit(node,box):
        nonlocal duality
        if node['kind']=='partition':
            j = node['column']
            require(type(j) is int and 0<=j<8,'Single bound coordinate')
            left,right = box.copy(),box.copy()
            left[1,j] = right[0,j] = sum(box[:,j])/2
            return min(visit(node['left'],left),visit(node['right'],right))
        if node['kind']=='zero':
            return 0.
        require(node['kind'] in ('margin','empty'),'Finite dual type')
        M,rhs = rows_of(task,c,box)
        y = np.asarray(node['dual'],dtype=np.longdouble)
        require(len(y)==len(rhs) and np.isfinite(y).all() and y.max()<=0.,'Dual signs')
        defect = y@M
        defect[-1] -= int(node['kind']=='margin')
        # A feasible exact lifted witness, if present, has unit upper bounds.
        value = float(y@rhs-np.maximum(defect,0.).sum())-1.e-10
        duality=max(duality,abs(value-node['lower']))
        require(duality<=1.e-8 and value>1.e-7,'Recalculated separation')
        return value if node['kind']=='margin' else float('inf')
    lo = visit(answer['bound'],np.array([[0.]*8,[1.]*8]))
    require((answer['lower'] is None and np.isinf(lo)) or
            (answer['lower'] is not None and abs(lo-answer['lower'])<1.e-8),'Whole box covered')
    hi = float('inf')
    if answer['witness'] is not None:
        proof = answer['witness']
        error = witness(task,proof)['error']
        w = np.asarray(proof['weights'])
        require(np.all((w>=c.lower-1.e-10)&(w<=c.upper+1.e-10)),'Historical range')
        path = np.vstack((c.anchor,w[c.skip:]))
        hi = max([0.,*(total_variation(a,b) for a,b in zip(path,path[1:]))])
        require(abs(hi-answer['upper'])<1.e-9 and lo<=hi+1.e-7,'Witness movement')
    else:
        require(answer['upper'] is None,'Finite upper requires proof')
    if answer['state']=='excluded':
        require(lo>c.limit+1.e-7,'Certified threshold exceeded')
    elif answer['state']=='possible':
        require(hi<=c.limit+1.e-9,'Matched assignment')
    else:
        require(answer['state']=='open' and lo<=c.limit+1.e-7 and hi>=c.limit,'Unresolved bracket')
    return error,duality
