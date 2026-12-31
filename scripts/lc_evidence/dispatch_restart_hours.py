"""Outer support cut for a continuous interval of hours, conditional producer only."""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from argparse import ArgumentParser
from pathlib import Path
from . import dispatch_industry_routes as routes
from . import dispatch_restart_joint as joint
from .dispatch_restart_joint import capacity,solve,structure,rowscale,evaluate
from .record import ROOT,VERIFY,read,write_json,require,fingerprints

REG=ROOT / 'references/lc_evidence_dispatch_restart_hours_20261231.json'
PUBLIC=VERIFY / REG.name
TEST=ROOT / 'tests/test_lc_dispatch_restart_hours.py'
FILES=list(dict.fromkeys([*joint.FILES,joint.PUBLIC,*routes.FILES,REG,Path(__file__).resolve(),TEST]))
HALF=(.5,5.)
REFINE=-.01
TOL=1/1024


def signature():
    spec=read(REG)
    require((spec['id'],spec['parent'],spec['arm'],spec['pair'],spec['days'],spec['march'],
             spec['reference'],spec['branching'],spec['terminal_width'],spec['group_refine'],
             tuple(spec['half_tonnes']),spec['band'],spec['identity'],spec['tolerance'])==
            (1012,1011,'original',0,[19,28],31,30,8,TOL,REFINE,HALF,.01,1e-10,1e-8),
            'Registered conditions')
    joint.verify(read(joint.PUBLIC))
    return joint.supply.RUN.canonical(fingerprints(FILES))


def observation(lab,ed):
    gate=joint.supply.gate
    levels=gate.source.printed.levels(lab.parent.parent,ed,gate.source.DAYS)
    p=np.array([levels[d] for d in gate.paths.TREE]).reshape(2,2,2,2)
    # Shared February Q means interval intersection needs all three ratios.
    lo=p[1,0,1,0]-p[1,0,1,1]
    hi=p[1,0,1,0]+p[1,0,1,1]
    cumulative=np.array([lo/(p[0,0,0,0]+p[0,0,0,1]),
                         hi/(p[0,0,0,0]-p[0,0,0,1])])*np.exp([-.02,.02])
    panel=routes.load(lab)[0]['single29']
    q=np.asarray(panel['q'])[[panel['month'].index(d) for d in gate.paths.TREE]]
    require(np.all(q>max(HALF)) and 0<cumulative[0]<cumulative[1], 'Positive disclosed endpoints')
    return cumulative,[composition(q,h) for h in HALF]


def composition(q,h):
    return float(np.log((q[1,0]-h)/(q[0,0]+h))-np.log((q[1,2]+h)/(q[0,2]-h)))


def clock(days):
    return np.repeat([days/30,31/30],[8,64])[:,None]

def inside(a,b,c,L,U,cumulative):
    # L and U in equivalent days; the unobserved h is common across all February children.
    require(19<=L<U<=28 and 0<cumulative[0]<cumulative[1],'Physical range')
    zhi,zlo=30/L,30/U
    z=.5*(zlo+zhi)
    d=30/z
    capacity(b,a,clock(d))
    x=solve(b,a)
    require(x.valid and 0<=x.merit<joint.TARGET,'Conditional solution required')
    merit=x.merit
    weights=np.r_[b.prob,np.repeat(b.prob*b.fwd,8)*c.prob]
    # Keep the solved controls unchanged. Construct a separate strictly feasible comparison point.
    e=np.maximum.reduce((x.A*a.h,x.y/(b.usable*b.other),
                        np.broadcast_to(a.T[:,None]/(b.usable*b.ded),x.A.shape)))+1.e-13
    ref=np.column_stack((x.y,e/a.h,x.E)).ravel()
    x=evaluate(b,a,ref,np.maximum(x.l,0.))
    x.solver_merit=merit
    require(min(np.min(x.slack),np.min(x.A),np.min(x.buy),np.min(x.y),np.min(1+x.E))>0,
            'Feasible comparison point')
    e=x.A*a.h
    # x must be feasible also at every point of the interval (the calendar cap can change).
    require(np.min(a.K[:,None]*clock(L)-e)>0.,'Installed cap over interval')
    J=sp.csc_matrix((a.x0.size,a.x0.size))
    def add(w,D):
        nonlocal J
        J=J+D.T@rowscale(w,D)
    post=np.r_[np.zeros(8),np.ones(64)]
    add(weights*b.adjustment_q, a.Q-a.prev@a.Q)
    add(weights*(b.xi*b.theta**2+b.adjustment_q*post*a.fwd),a.Q)
    add(weights*b.k,a.Q-a.plan@a.Q)
    add(weights[:,None]*b.feed0*b.kR,a.db)
    add(weights[:,None]*b.feed0*b.kB,a.B)
    # Effective activation e=h*A. Drop the entire Feb -> Mar adjustment square.
    part=(1.-post)/a.K+post*a.E_K
    add((weights*part*b.chi)[:,None]*b.shares/clock(U)**2,a.L)
    # Perspective Bregman term at x on one side; drop toll and all remaining nonnegative terms.
    R=a.Y-rowscale(x.y/e,a.L)
    e_cap=clock(U)*a.K[:,None]
    # Symmetric divergence: exact factor (1/e1 + e0/e1**2), minimized at e_cap.
    add(weights[:,None]*b.slopes/(2*b.other)*(1/e_cap+e/e_cap**2),R)
    add(weights[:,None]*a.st*b.ded*b.mix*(a.T[:,None]/(e*b.ded))**2/(2.)*(1/e_cap+e/e_cap**2),a.L)
    # Weighted KKT residual. Start with the archived primal solution of the local problem.
    # Only the physical cap e<=hK changes; its multiplier is zero here.
    invtime=np.column_stack((np.ones_like(e),1./(a.h+np.zeros_like(e)),np.broadcast_to(b.feed0,x.E.shape)))
    r0=(x.crit.reshape(72,8)*invtime*weights[:,None]).ravel()
    phi=np.zeros((72,3,5))
    s=weights[:,None]*b.shares
    front=(b.cscale*(e[:8]/b.K[:,None])**(b.eta-1.))
    side=b.chi*e[:8]*(1./b.K+b.E_K)[:,None]
    slope=-b.chi*(b.A0/b.K[:,None]+a.eaa[:8]+a.kid[:8]@x.A)
    require(b.eta==4 and weights.min()>0, 'Positive weights and degree')
    phi[:8,:,1]=s[:8]*(slope+2*z*side+4*z**3*front)
    phi[:8,:,2]=s[:8]*(side+6*z*z*front)
    phi[:8,:,3]=s[:8]*(4*z*front)
    phi[:8,:,4]=s[:8]*front
    phi[8:,:,1]=-s[8:]*b.chi*np.repeat(e[:8],8,axis=0)/c.K[:,None]/a.h[8:]
    # At an active toll limit the dual certificate may absorb the time move if it stays nonnegative.
    half=.5*(zhi-zlo)
    growth=half**np.arange(5)
    bound=(np.abs(phi[:8])@growth)/(weights[:8,None]*b.usable*b.ded*b.mix)
    toll=x.l.reshape(2,72,3)[1,:8]
    movable=toll>bound+1.e-10
    phi[:8][movable]=0.
    poly=a.L.T@phi.reshape(-1,5)
    poly[:,0]=r0
    # A posteriori objective/error bound for approximate complementarity.
    l=x.l.reshape(2,72,3)
    slack=x.slack.reshape(2,72,3)
    require(np.min(l)>=0 and np.min(slack)>=0,'Comparison slack and prices')
    charge=2*np.sum(weights[None,:,None]*l*slack)+1.e-16
    require(np.isfinite(charge) and 0<=charge<1e-8,'Complementarity charge')
    # Coordinate bounds on q via one solve per right hand side.
    lu=splu(J.tocsc())
    rhs=np.column_stack((a.Q.T.toarray(),poly))
    dual=lu.solve(rhs)
    err=np.max(np.abs(J@dual-rhs))
    require(np.isfinite(err) and err<1e-9,'Linear residual')
    # ||dy||² <= 2||R||² + 2 max(y/e)^2 ||de||² gives a lower spectral bound.
    alpha=np.min(weights[:,None]*b.slopes/(2*b.other)*(1/e_cap+e/e_cap**2))
    beta=np.min((weights*part*b.chi)[:,None]*b.shares/clock(U)**2)
    gamma=np.min(weights[:,None]*b.feed0*b.kB)
    lmin=min(alpha/2,beta/(1+2*np.max(x.y/e)**2),gamma)
    require(lmin>0,'Definite curvature')
    errors=np.linalg.norm(J@dual-rhs,axis=0)+1e-13
    V=a.Q@dual[:,:72]
    W=a.Q@dual[:,72:]
    Z=poly.T@dual[:,72:]
    half=.5*(zhi-zlo)
    growth=half**np.arange(5)
    norm=(np.sqrt(np.maximum(np.diag(Z),0.)+np.linalg.norm(poly,axis=0)*errors[72:]/lmin)+1e-13)@growth
    # delta'J delta <= -r' delta + charge, complete the square.
    def distance(A):
        shift=A@W
        rownorm=np.sqrt(3.*np.sum(A**2,axis=1))
        move=(np.abs(shift)@growth)+rownorm*(growth@errors[72:])/lmin
        upper=(A@V*A).sum(1)+rownorm*(np.abs(A)@errors[:72])/lmin
        width=(np.sqrt(np.maximum(upper,0.))+1e-12)*np.sqrt(norm*norm+4*charge)
        return .5*(move+width)+1e-9
    prev=np.eye(72)[:8].repeat(8,axis=0)
    now=np.eye(72)[8:]
    comp=np.vstack([prev,-prev,now-prev*c.qband[0],prev*c.qband[1]-now,now,-now])
    wanted=np.r_[np.full(64,b.q0[0]*b.qband[0]),np.full(64,-b.q0[0]*b.qband[1]),np.zeros(128),
                 np.full(64,b.q0[0]*cumulative[0]),np.full(64,-b.q0[0]*cumulative[1])]
    deficits=wanted-comp@x.Q
    radius=distance(comp)
    gap=(deficits-radius).reshape(6,-1)
    need=deficits.reshape(6,-1)
    # A componentwise bound on actual output in each technology.
    ta=weights[:,None]*b.slopes/(2*b.other)*(1/e_cap+e/e_cap**2)
    tb=(weights*part*b.chi)[:,None]*b.shares/clock(U)**2
    spread=.5*(norm+np.sqrt(norm*norm+4*charge))
    x.dy=np.sqrt(1./ta+(x.y/e)**2/tb)*spread+1e-9
    require(np.isfinite(np.r_[x.dy.ravel(),gap.ravel(),radius,norm]).all(),'Finite bounds')
    return d,x,gap,need,radius,norm,charge,err

def tree(a,b,c,cumulative,L=19.,U=28.,tol=TOL):
    todo=[(L,U)]
    leaves=[]
    calls=0
    while todo:
        left,right=todo.pop()
        d,r,gap,need,width,norm,charge,err=inside(a,b,c,left,right,cumulative)
        calls+=1
        possible=gap.max(0)<=0.
        witness=need.max(0)<=-1.e-10
        safe=(need+width.reshape(6,-1)).max(0)<-1.e-10
        if (safe&~witness).any() or (witness&~possible).any():raise ValueError('Contradictory signs')
        block=route(b,a,r,possible)
        if (np.any(possible&~safe) or block>REFINE) and right-left>tol:
            todo.extend(((d,right),(left,d)))
            continue
        if np.any(possible):
            require(np.isfinite(block),'Unresolved route denominator')
        leaves.append((left,right,d,possible,witness,safe,r,err))
    return leaves,calls

def route(b,a,r,mask):
    if not np.any(mask):
        return -np.inf
    qty=r.y+a.T[:,None]*b.mix
    lower,upper=qty-r.dy,qty+r.dy
    if not np.all(lower>0):
        return np.inf
    up=upper[8:,0]/np.repeat(lower[:8,0],8)
    down=lower[8:,2]/np.repeat(upper[:8,2],8)
    return float(np.max(np.log(up[mask]/down[mask])))



def bands(intervals):
    result=[]
    for l,u in sorted(intervals):
        require(l<u,'Interval length')
        if result and l<=result[-1][1]:
            result[-1][1]=max(result[-1][1],u)
        else:
            result.append([l,u])
    return result


def publish_bands(intervals,outer):
    # Round outwards on possible cells, inwards on uniform witnesses.
    low,high=(np.floor,np.ceil) if outer else (np.ceil,np.floor)
    pairs=[(float(low(10*l)/10),float(high(10*r)/10)) for l,r in bands(intervals)]
    return bands((l,r) for l,r in pairs if r>l)


def summarize(a,b,leaves,calls,industry):
    require(leaves and calls==2*len(leaves)-1,'Full binary tree')
    outer=[]
    inner=[]
    line=[]
    addr=set()
    live=set()
    last=19.
    peak=linear=0.
    for left,right,mid,p,w,s,r,err in leaves:
        require(left==last and left<mid<right and right<=28,'Contiguous coverage')
        require(np.all((~s|w)&(~w|p)),'Nested decisions')
        require(np.array_equal(p,s) or right-left<=TOL,'Final width')
        last=right
        peak=max(peak,r.solver_merit)
        linear=max(linear,float(err))
        if np.any(p):
            outer.append((left,right))
            addr.update(np.flatnonzero(p))
            line.append(route(b,a,r,p))
        if np.any(s):
            inner.append((left,right))
            live.update(np.flatnonzero(s))
    require(last==28 and live<=addr and np.all(np.isfinite(line)),'Completed time search')
    target=max(line,default=None)
    return dict(intervals=len(leaves),centers=calls,
                outer=publish_bands(outer,True),inner=publish_bands(inner,False),
                possible=len(addr),supported=len(live),possible_cells=len(outer),
                solver=peak,linear=linear,
                relative_negative=bool(target is not None and target<0),
                positive=[x>0 for x in industry],
                separate=[bool(target is not None and x-target>.02) for x in industry])


def evaluate_case(data,cumulative,industry):
    b,c=[joint.supply.read_case(data,'original',j) for j in (1,2)]
    a=structure(b,c)
    leaves,n=tree(a,b,c,cumulative)
    return summarize(a,b,leaves,n,industry)


def examine(lab,ed):
    src=signature()
    data=joint.supply.extract(lab,ed)
    cum,obs=observation(lab,ed)
    result=evaluate_case(data,cum,obs)
    require(signature()==src,'Source unchanged')
    return dict(id=1012,code=src,result=result)


def verify(out):
    require(out['id']==1012 and out['code']==signature(),'Source')
    z=out['result']
    require(z['centers']==2*z['intervals']-1 and 0<z['possible_cells']<=z['intervals'] and
            0<z['supported']<=z['possible']<=64 and
            0<=z['solver']<joint.TARGET and 0<=z['linear']<1e-9,'Coverage and precision')
    for name in ('inner','outer'):
        curves=z[name]
        require(len(curves)==2 and curves==bands(curves)
                and all(19<=l<r<=28 for l,r in curves),'Separated supports')
    require(all(lo<=i<j<=hi for (lo,hi),(i,j) in zip(z['outer'],z['inner'],strict=True)),
            'Public support order')
    require(z['relative_negative'] and z['positive']==z['separate']==[True,True],
            'Separate route implication')
    return True


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.lab:
        out=examine(args.lab,'A')
        require(out==examine(args.lab,'B'),'Both archives')
    else:
        out=read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'New result')
        write_json(PUBLIC,out)
    require(out==read(PUBLIC),'Signed result')
    print('1012 verified')
