"""Bounds for two correlations from the SAME observed inventory.

Coordinates are shared across all supplied paths and windows. No fitting.
A box supplies a bound, an actual finite offset supplies a witness.
"""
from collections import deque

import numpy as np

from .record import require

PRECISION = 1.e-4
GUARD = 2.e-9
LIMIT = 50000
FINITE = 1.e-8


def center(a):
    """Last two dimensions are paths and dates. Center each path separately."""
    return a-a.mean(axis=-1,keepdims=True)


def norm(a):
    return np.sqrt((a*a).sum(axis=(-2,-1)))


def endpoints(a):
    return a[...,:-1],a[...,1:]


def slope(w0,w1,a,y):
    # d/da [Delta log(1+a*w)/a]. At a=0 the quotient has a removable pole.
    diff = w1-w0
    if a>=1/1024:
        return (diff/((1+a*w1)*(1+a*w0))-y)/a
    # Divide the differences of powers by w1-w0 without subtracting close
    # values. |w| <= 1; the omitted series is < 6e-15 * |diff|.
    u,z = a*w0,a*w1
    return diff*(-(w1+w0)/2 + (2/3)*a*(w1*w1+w0*(w1+w0))
                 - .75*(w1*z*z+w0*(z*z+z*u+u*u))
                 + .8*(w1*z**3+w0*(z**3+z*z*u+z*u*u+u**3))
                 - (5/6)*(w1*z**4+w0*(z**4+z**3*u+z*z*u*u+z*u**3+u**4)))


def motion(w,a):
    w0,w1 = endpoints(w)
    diff = w1-w0
    return diff if a==0 else np.log1p(a*diff/(1+a*w0))/a


class Geometry:
    """Rectangularise I + lambda*L + B for 0<=lambda<=1, B>=0.

    Normalize free and total to 1+u,1+v by centers c,d shared by ALL
    panels. Write w = u + r*(v-u), C=(1-lambda)*c+lambda*d,
    r=lambda*d/C, a=C/(C+B). The scaled inventory is 1+a*w.
    """
    def __init__(self,panels):
        # Each panel is a tuple of (spot, route output, free, locked) levels.
        # Shorter panels and smaller batches are zero padded AFTER centering
        # the exogenous controls. For stock changes, use a separate mask.
        require(len(panels)>0,'No panels')
        for p,q,i,l in panels:
            require(p.ndim==2 and p.shape[0]>0 and p.shape[1]>=3 and
                    all(z.shape==p.shape and np.isfinite(z).all() and z.min()>0
                        for z in [p,q,i,l]),'Nonpositive, unpaired or incomplete input')
        self.panels = panels
        def mid(seq):
            return .5*(min(x.min() for x in seq)+max(x.max() for x in seq))
        self.c = mid([i for _,_,i,_ in panels])
        self.d = mid([i+l for _,_,i,l in panels])
        n = len(panels)
        rows = max(v[0].shape[0] for v in panels)
        cols = max(v[0].shape[1] for v in panels)
        self.u = np.zeros((n,rows,cols))
        self.drift = np.zeros_like(self.u)
        self.sel = np.zeros((n,rows,cols-1))
        self.ref = np.zeros((2,*self.sel.shape))
        self.width = np.zeros((n,1,1))
        for j,(p,q,i,l) in enumerate(panels):
            h,b = i.shape
            self.width[j] = b-1
            self.sel[j,:h,:b-1] = 1.
            self.u[j,:h,:b] = i/self.c-1
            self.drift[j,:h,:b] = (i+l)/self.d-i/self.c
            z = center(np.diff(np.log(np.stack([p,q])),axis=2))
            scale = norm(z)
            require(min(scale)>1.e-12,'Flat price or output')
            self.ref[:,j,:h,:b-1] = z/scale[:,None,None]
        require(max(abs(self.u).max(),abs(self.u+self.drift).max())<1.-1.e-6,
                'Inventory too close to zero for double precision')
        d0,d1 = endpoints(self.drift)
        self.maxd = np.maximum(abs(d0),abs(d1))
        self.dd = d1-d0

    def scaled(self,lam,base):
        require(0<=lam<=1 and base>=0 and np.isfinite(base),'Physical mask')
        C = (1-lam)*self.c+lam*self.d
        return float(lam*self.d/C),float(C/(C+base))

    def physical(self,r,a):
        require(0<=r<=1 and 0<a<=1,'Finite bottom required')
        lam = r*self.c/(r*self.c+(1-r)*self.d)
        return float(lam),float(((1-lam)*self.c+lam*self.d)*(1-a)/a)

    def centered(self,y):
        return self.sel*(y-(self.sel*y).sum(-1,keepdims=True)/self.width)

    def product(self,v):
        # Pair price and output with the same normalized stock vector.
        return (self.ref*v).sum(axis=(-2,-1)).T.ravel()

    def point(self,r,a):
        require(0<=r<=1 and 0<=a<=1,'Outside square')
        y = self.centered(motion(self.u+r*self.drift,a))
        s = norm(y)
        require(min(s)>1.e-12,'Constant inventory statistic')
        return self.product(y/s[:,None,None])

    def direct(self,lam,base):
        """Independent calculation in original units with no padded periods."""
        require(0<=lam<=1 and base>=0 and np.isfinite(base),'Physical mask')
        answers = []
        for p,q,i,l in self.panels:
            y = center(np.log1p((np.diff(i)+lam*np.diff(l))/(i[:,:-1]+lam*l[:,:-1]+base)))
            for h in [p,q]:
                x = center(np.log(h[:,1:]/h[:,:-1]))
                answers.append(float((x*y).sum()/norm(x)/norm(y)))
        return np.array(answers)

    def enclosure(self,mid,radius):
        """Affine enclosure c+G*h+[-err,err], for |h| <= radius.

        For w on the segment between each pair of levels and D=dw/dr,
        y=Delta w * integral(1/(1+a*w)). Bound Hessian entries inside
        the integral, then apply path centering, a contraction in l2.
        """
        r,a = mid
        dr,da = radius
        w = self.u+r*self.drift
        w0,w1 = endpoints(w)
        y0 = motion(w,a)
        y = self.centered(y0)
        gr = self.centered(np.diff(self.drift/(1+a*w),axis=-1))
        ga = self.centered(slope(w0,w1,a,y0))
        s = norm(y)
        require(min(s)>1.e-12,'Constant inventory statistic')
        t = y/s[:,None,None]
        c = self.product(t)
        def deriv(g):
            h = g/s[:,None,None]
            return self.product(h-(t*h).sum(axis=(-2,-1))[:,None,None]*t)
        G = np.stack([deriv(gr),deriv(ga)],axis=1)
        # |w|<=W, |D|<=H, |Delta w|<=U and 1/(1+a*w)<=inv throughout.
        lower = w-dr*abs(self.drift)
        bottom = np.minimum((a-da)*lower,(a+da)*lower)
        inv = 1./(1+np.minimum(*endpoints(bottom)))
        W = np.maximum(*endpoints(abs(w)+dr*abs(self.drift)))
        H = self.maxd
        A = a+da
        U = abs(w1-w0)+dr*abs(self.dd)
        brr = 2*A*H*inv**2*(abs(self.dd)+A*U*H*inv)
        bra = inv**2*(abs(self.dd)*W+U*H*(1+A*W)*inv)
        baa = 2*U*W*W*inv**3
        mr,ma = .5*dr*dr*brr,.5*da*da*baa
        rem = norm((mr+dr*da*bra+ma)*self.sel)/s
        u,v = dr*gr,da*ga
        # Norm of any linear combination attains its maximum at a corner.
        ratio = np.maximum(norm(u+v),norm(u-v))/s+rem
        good = ratio<1.
        # Let z be the perturbed normalized vector, b its length relative
        # to s. The remainder of normalization is (1-b)(z-t) plus
        # b*(<t,z>-1)*t. Use (1-b)^2 + b*||z-t||^2 <= ratio^2.
        err = np.full(len(s),np.inf)
        err[good] = (rem[good]+.5*ratio[good]**2*(1.+1./np.sqrt(1.-ratio[good]))+GUARD)
        # A nonpositive norm lower bound triggers subdivision, even if
        # all of the statistical objectives would otherwise be pruned.
        step = np.array([max((norm(z)+norm(e*self.sel))/s) for z,e in [(u,mr),(v,ma)]])
        return c,G,np.repeat(err,2),step,float(min((1.-ratio)*s))


class Objectives:
    """Simultaneously minimize joint max errors and each signed coordinate."""
    def __init__(self,target,masks,pad=None):
        self.target = np.asarray(target,dtype=float)
        self.masks = np.asarray(masks,dtype=bool)
        require(self.target.ndim==self.masks.ndim==2 and
                self.target.shape[1]==self.masks.shape[1]>=2 and
                len(self.target)>0 and len(self.masks)>0 and self.masks.any(1).all() and
                np.isfinite(self.target).all() and abs(self.target).max()<=1.,'Targets')
        # Common-mask sensitivity: the largest deviation from two targets
        # equals the deviation from their midpoint plus their half-distance.
        self.pad = np.zeros_like(self.target) if pad is None else np.asarray(pad,dtype=float)
        require(self.pad.shape==self.target.shape and (self.pad>=0).all() and
                (abs(self.target)+self.pad<=1.+1.e-14).all(),'Target radii')
        self.njoint = len(self.target)*len(self.masks)
        self.k = self.target.shape[1]
        self.i,self.j = np.triu_indices(self.k,1)
        self.pairs = self.masks[:,self.i]&self.masks[:,self.j]

    def select(self,dist,mask):
        # For each target take all listed subproblems, in target-major order.
        return np.where(mask[None,:,:],dist[:,None,:],0.).max(axis=2).ravel()

    def evaluate(self,c):
        value = self.select(abs(self.target-c)+self.pad,self.masks)
        return np.concatenate([value,c,-c])

    def lower(self,c,G,err,radius):
        """Support directions for the infinity norm; no interval independence.

        On two arbitrary coordinates i,j take weights proportional to
        (G[j,h],-G[i,h]). This kills one nuisance direction exactly in
        real arithmetic. Penalize both remaining slopes, including roundoff.
        """
        e = c-self.target
        width = abs(G)@radius+err
        singles = self.select(np.maximum(abs(e)-width,0.)+self.pad,self.masks)
        joint = singles
        i,j = self.i,self.j
        for h in range(2):
            if not radius[h]:
                continue
            b,d = G[j,h],-G[i,h]
            norm1 = abs(b)+abs(d)
            scale = np.where(norm1>0,norm1,1.)
            b,d = b/scale,d/scale
            spread = abs(b)*err[i]+abs(d)*err[j]+abs(b[:,None]*G[i]+d[:,None]*G[j])@radius
            dist = abs(e[:,i]*b+e[:,j]*d)-spread+abs(b)*self.pad[:,i]+abs(d)*self.pad[:,j]
            joint = np.maximum(joint,self.select(dist,self.pairs))
        return np.concatenate([joint,np.maximum(-1.,c-width),np.maximum(-1.,-c-width)])


def solve(model,obj,offset=True,precision=PRECISION):
    """Bisect a covering of the whole rectangle; never discard unsolved boxes."""
    require(1.e-7<=precision<.1 and obj.k==2*len(model.panels),'Dimensions or precision')
    n = obj.njoint+2*obj.k
    best = np.full(n,np.inf)
    lower = np.full(n,np.inf)
    chosen = np.zeros((n,2))
    def sample(r,a,c=None):
        if a<FINITE:
            a,c = FINITE,None
        v = obj.evaluate(model.point(r,a) if c is None else c)
        better = v<best
        chosen[better] = [r,a]
        best[better] = v[better]
    for r in [0.,model.scaled(.5,0.)[0],1.]:
        for a in ([1.,.5,FINITE] if offset else [1.]):
            sample(r,a)
    queue = deque([(0,np.array([.5,.5 if offset else 1.]),np.array([.5,.5 if offset else 0.]))])
    count,depth = 0,0
    norm_floor = np.inf
    while queue:
        level,mid,radius = queue.popleft()
        count += 1
        depth = max(depth,level)
        require(count<=LIMIT and depth<=70,'Unresolved boxes')
        c,G,err,step,floor = model.enclosure(mid,radius)
        sample(*mid,c)
        if floor>1.e-12:
            low = obj.lower(c,G,err,radius)
            if max(best-low)<=precision-2*GUARD:
                lower = np.minimum(lower,low)
                norm_floor = min(norm_floor,floor)
                continue
        k = int(np.argmax(step))
        if not radius[k]:
            k = 1-k
        radius = radius.copy()
        radius[k] *= .5
        require(radius[k]>1.e-14,'Subdivision limit')
        for d in [-1.,1.]:
            child = mid.copy()
            child[k] += d*radius[k]
            # Edge optima need real boundary candidates as well as interiors.
            j = 1-k
            if radius[j]:
                for anchor in [0.,1.]:
                    if abs(mid[j]-anchor)==radius[j]:
                        entry = child.copy()
                        entry[j] = anchor
                        sample(*entry)
            queue.append((level+1,child,radius))
    witnesses = np.array([model.physical(*coord) for coord in chosen])
    # Direct physical check avoids division by a previous pair's log growth.
    checked = {}
    for j,point in enumerate(witnesses):
        pair = tuple(point)
        if pair not in checked:
            checked[pair] = obj.evaluate(model.direct(*point))
        require(abs(checked[pair][j]-best[j])<GUARD,'Witness mismatch')
        best[j] = checked[pair][j]
    require(np.isfinite(best).all() and np.isfinite(lower).all() and
            min(best-lower)>=-GUARD and max(best-lower)<=precision and
            0.<norm_floor<np.inf and count%2==1,'Invalid certificate')
    return dict(lower=np.minimum(lower,best),upper=best,witness=witnesses,
                boxes=count,depth=depth,norm_floor=float(norm_floor))
