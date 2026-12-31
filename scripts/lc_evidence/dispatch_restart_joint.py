"""A two-month conditional production problem. Keep archived state prices, not a new equilibrium."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

from . import dispatch_restart_supply as supply
from .record import ROOT, VERIFY, read, write_json, require, fingerprints

REG = ROOT / 'references/lc_evidence_dispatch_restart_joint_20261231.json'
PUBLIC = VERIFY / REG.name
TEST = ROOT / 'tests/test_lc_dispatch_restart_joint.py'
FILES = list(dict.fromkeys([*supply.FILES, supply.PUBLIC, REG, Path(__file__).resolve(), TEST]))
ARMS = supply.ARMS
TIMES = [[1.,1.],[28/30,31/30]]
EPS, TOL, TARGET = 1.e-10, 1.e-8, 1.e-11


def signature():
    s = read(REG)
    require((s['id'],s['parent'],s['root'],s['pair'],s['rows'],s['time']) ==
            (1011,1008,'2026-03',0,[8,64],TIMES) and
            (s['identity'],s['tolerance'],s['internal'],s['band'])==(EPS,TOL,TARGET,.01),
            'Declared pair and clocks only')
    supply.verify(read(supply.PUBLIC))
    return supply.RUN.canonical(fingerprints(FILES))


def rowscale(c,m):
    return sp.diags(np.ravel(c),format='csr')@m

def structure(b,c):
    """Eight February nodes with a unique parent and 64 March children, no monthly restart."""
    n=72
    a=SimpleNamespace()
    for k in ('K','A','A0','E_Q','E_A','E_K','E_R','q0','q','P','T','fwd','prob','wage',
              'cost','origin','ore','free0','stock','H','S','X','r','dual','P0','S0'):
        setattr(a,k,np.concatenate((getattr(b,k),getattr(c,k)),axis=0))
    a.prev=sp.csr_matrix((np.ones(64),(8+np.arange(64),np.arange(64)//8)),shape=(n,n))
    a.plan=sp.block_diag([np.broadcast_to(p,(8,8)) for p in a.prob.reshape(-1,8)],format='csr')
    a.child=rowscale(a.fwd,a.prev.T)@sp.diags(a.prob)
    a.q_start=a.q0-a.prev@a.q
    a.a_start=a.A0-a.prev@a.A
    a.eqa=a.E_Q-a.child@a.q
    a.eaa=a.E_A-a.child@(a.A/a.K[:,None])
    a.era=a.E_R-a.child@a.ore
    a.kid=(sp.diags(a.fwd)@a.prev.T@sp.diags(a.prob/a.K)).tocsr()
    a.inherited=b.origin
    a.own=a.r*a.A*b.other
    a.ending=a.origin+1.+a.ore/b.kR-a.own[:,:2]/b.feed0
    a.b_start=a.origin-a.prev@a.ending
    a.spot=a.P.copy()
    a.exog=a.wage/b.al+a.cost
    a.x0=np.column_stack((a.own,a.A,a.ending)).ravel()
    nvar=len(a.x0)
    eye=sp.eye(nvar,format='csr')
    ii=np.arange(nvar).reshape(n,8)
    a.Y=eye[ii[:,:3].ravel()]
    a.L=eye[ii[:,3:6].ravel()]
    a.B=eye[ii[:,6:].ravel()]
    a.Q=sum(eye[ii[:,j]] for j in range(3))
    a.P3=sp.eye(n,format='csr')
    a.repeat=sp.kron(a.P3,np.ones((3,1)),format='csr')
    a.map2=sp.kron(a.P3,np.eye(3)[:2],format='csr')
    a.db=a.B-sp.kron(a.prev,sp.eye(2))@a.B+rowscale(np.tile(1/b.feed0,n),a.map2@a.Y)
    a.dr=b.kR*a.db
    a.de=(sp.eye(2*n)-sp.kron(a.child,sp.eye(2)))@a.dr+b.kB*a.B
    a.dc=sp.kron(sp.diags(1/a.K+a.E_K)-sp.diags(1/a.K)@a.prev-a.kid,sp.eye(3))@a.L
    a.dq=(b.k*(a.P3-a.plan)+b.adjustment_q*(sp.diags(1+a.fwd)-a.prev-a.child)
          +b.theta**2*b.xi*a.P3)@a.Q
    # check exact transmission of capital and ore stocks
    require(max(np.max(abs(z)) for z in (a.q_start[8:],a.a_start[8:],a.b_start[8:],
        a.eqa[:8],a.eaa[:8],a.era[:8],a.plan@a.q-a.H,a.E_K[:8]-a.child[:8]@(1/a.K)))<EPS, "Inheritance, ore, schedules and continuation")
    return a

def capacity(b,a,h):
    h=np.broadcast_to(h,(72,1))
    require(np.min(h)>0 and np.min(b.usable*b.ded*h[:,0]*a.K-a.T)>0,"Time and dedicated feasibility")
    a.h=h
    a.C=sp.vstack((a.Y-rowscale(b.usable*h*b.other,a.L),
                   -rowscale(b.usable*h*b.ded*b.mix,a.L)),format='csr')
    a.d=np.r_[np.zeros(3*72),(-a.T[:,None]*b.mix).ravel()]
    a.mu=b.alpha_q*b.r0**b.b
    a.st=a.mu*b.b/b.r0
    a.pivot=a.mu*b.r0/(1+b.b)-a.mu*b.r0

def evaluate(b,a,x,l,jac=False):
    X=x.reshape(-1,8)
    y,A,E=X[:,:3],X[:,3:6],X[:,6:]
    Q=y.sum(1)+a.T
    H=a.plan@Q
    B=a.b_start+a.prev@E
    buy=E-B+y[:,:2]/b.feed0
    rho=b.kR*(buy-1.)
    earning=a.era+a.child@rho
    gap=rho+b.kB*E-earning
    last=a.a_start+a.prev@A
    future=a.eaa+a.kid@A
    rate=y/(a.h*A*b.other)
    tr=a.T[:,None]/(b.ded*a.h*A)
    load=A/a.K[:,None]
    activation=(b.cscale*load**(b.eta-1.)+
                b.chi*((A-last)/a.K[:,None]+a.E_K[:,None]*A-future))
    entry=(activation*b.shares+a.h*b.other*(a.pivot+.5*b.slopes*(b.r0**2-rate**2))
           +a.h*b.ded*b.mix*(a.pivot+.5*a.st*(b.r0**2-tr**2)))
    rush=b.share*(Q-a.stock)-(1-b.share)*.99*a.free0
    marginal=(a.mu+a.exog-a.spot+b.u*b.share*np.maximum(rush,0.)
              +b.theta*b.xi*(b.theta*Q-a.T)+b.k*(Q-H)+
              b.adjustment_q*((1.+a.fwd)*Q-a.q_start-a.prev@Q-a.eqa-a.child@Q))
    prod=marginal[:,None]+b.slopes*(rate-b.r0)+np.column_stack((rho,np.zeros(len(Q))))
    crit=np.column_stack((prod,entry,gap)).ravel()+a.C.T@l
    s=a.d-a.C@x
    merit=max(np.max(abs(crit)),np.max(abs(np.minimum(l,10*s))))
    out=SimpleNamespace(Q=Q,H=H,A=A,y=y,E=E,B=B,buy=buy,rho=rho,slack=s,l=l,crit=crit,
                merit=float(merit),P=a.spot,rate=rate,tr=tr)
    if jac:
        dP=a.dq+rowscale((rush>0)*b.u*b.share**2,a.Q)
        drate=rowscale(1/(a.h*b.other*A),a.Y)-rowscale(rate/A,a.L)
        dp=a.repeat@dP+rowscale(np.broadcast_to(b.slopes,rate.shape),drate)+a.map2.T@a.dr
        slope=(b.cscale*(b.eta-1)*load**(b.eta-2)/a.K[:,None]*b.shares
               +a.h*b.ded*b.mix*a.st*tr**2/A)
        dl=(rowscale(slope,a.L)+rowscale(np.broadcast_to(b.shares,A.shape)*b.chi,a.dc)
            -rowscale(a.h*b.other*b.slopes*rate,drate))
        out.J=(a.Y.T@dp+a.L.T@dl+a.B.T@a.de).tocsr()
    return out

def solve(b,a,guess=None):
    x=a.x0.copy() if guess is None else np.column_stack((guess.y,guess.A,guess.E)).ravel()
    l=np.r_[a.dual[:,:3].ravel(),a.dual[:,3:].ravel()] if guess is None else guess.l.copy()
    log=[]
    for it in range(36):
        v=evaluate(b,a,x,l,True)
        v.log=log
        if v.merit<TARGET:
            v.valid=bool(min(v.y.min(),v.buy.min(),1.+v.E.min(),(a.K[:,None]-v.A).min(),
                      (v.Q+.99*a.S0-a.S-a.X).min())>0)
            return v
        active=l>10*v.slack
        C=a.C[active]
        J=sp.bmat([[v.J,C.T],[C,None]],format='csc')
        rhs=np.r_[-v.crit+a.C[~active].T@l[~active],v.slack[active]]
        step=spsolve(J,rhs)
        dx=step[:x.size]
        dl=-l.copy()
        dl[active]=step[x.size:]
        for j in range(21):
            h=2.**-j
            u=evaluate(b,a,x+h*dx,l+h*dl)
            if u.A.min()>0 and u.merit<v.merit*(1.-h*1.e-6):
                x+=h*dx
                l+=h*dl
                log.append((float(v.merit),int(active.sum()),h))
                break
        else:break
    raise RuntimeError(('convergence',log,v.merit))

def hours(pair):
    return np.repeat(pair,[8,64])[:,None]


def diagnostics(a, b, v):
    t=v.Q[:8]
    q=v.Q[8:]
    flow=v.Q+.99*a.S0-a.S
    weights=np.r_[b.prob,np.repeat(b.prob*b.fwd,8)*a.prob[8:]]
    require(np.min(weights)>0 and v.valid and np.min(flow-a.X)>0,'Interior checks')
    require(np.min(v.slack)>=-TOL and np.min(v.l)>=-TOL and
            np.max(abs(v.l*v.slack))<TOL, 'Six slots')
    e=a.h*v.A
    own=v.y
    paired=(v.B[8:]-v.E[:8].repeat(8,axis=0),v.H-a.plan@v.Q,
            np.ptp(v.H.reshape(-1,8),axis=1),v.y.sum(1)+a.T-v.Q,
            v.E-v.B-v.buy+own[:,:2]/b.feed0,
            e*b.other*v.rate-own,e*b.ded*v.tr-a.T[:,None])
    joint=max(float(np.max(abs(u))) for u in paired)
    # Production rows in price units, weighted entry rows, ore in shadow-price units.
    scale=np.r_[np.full(3,b.P0[0]),b.shares*b.chi,[b.kR,b.kR]]
    scaled=max(float(np.max(abs(v.crit.reshape(-1,8))/scale)),float(np.max(abs(np.minimum(v.l,v.slack)))))
    require(max(scaled,v.merit)<=TOL and joint<=EPS,'Conditional residuals')
    return dict(accepted=len(v.log),backtracks=sum(int(round(-np.log2(t[2]))) for t in v.log),
                raw=float(v.merit),scaled=scaled,identity=joint,
                binding=int((v.l>TOL).sum()), min_asset=float(min((1+v.E).min(),v.buy.min())),
                feb=supply.range_pair(t/a.q0[:8]),mar=supply.range_pair(q/t.repeat(8)),
                log_daily=supply.range_pair(100*np.log(q/t.repeat(8)*28/31)),
                march_plan=supply.range_pair(v.H[8:]/t.repeat(8)),
                gate_out=supply.range_pair(flow[8:]/flow[:8].repeat(8)))


def check_pair(data,arm):
    b,c=(supply.read_case(data,arm,j) for j in (1,2))
    a=structure(b,c)
    capacity(b,a,hours(TIMES[0]))
    x=solve(b,a)
    before=diagnostics(a,b,x)
    require(before['accepted']==0,'No polishing archived states')
    # Test recovery from a perturbed dispatch, without editing the archived solution.
    start=SimpleNamespace(y=x.y*.99,A=x.A*.99,E=x.E.copy(),l=x.l.copy())
    r=solve(b,a,start)
    diagnostics(a,b,r)
    gap=max(float(np.max(abs(u-v))) for u,v in
            ((r.Q,a.q),(r.y,a.own),(r.A,a.A),(r.H,a.H),(r.rho,a.ore),(r.E,a.ending)))
    require(gap<EPS,'Recovery of D-state controls')
    capacity(b,a,hours(TIMES[1]))
    after=diagnostics(a,b,solve(b,a))
    return dict(original=before, recovery=gap, days=after,
                feb_high=bool(after['feb'][0]>b.qband[1]),
                march_low=bool(c.qband[0]>after['mar'][1]))


def examine(lab,ed):
    seal=signature()
    data=supply.extract(lab,ed)
    out={arm:check_pair(data,arm) for arm in ARMS}
    require(seal==signature(),'Unchanged source')
    return dict(id=1011,code=seal,arms=out)


def verify(z):
    require(z['id']==1011 and z['code']==signature() and tuple(z['arms'])==ARMS,'Registered results')
    for r in z['arms'].values():
        require(0<=r['recovery']<EPS and r['original']['accepted']==0
                and r['days']['accepted']>0 and r['feb_high'] and r['march_low'],
                'Fallback and both calendar misses')
        for q in (r['original'],r['days']):
            require(0<=q['raw']<=TARGET and 0<=q['scaled']<=TOL and 0<=q['identity']<=EPS
                    and q['min_asset']>0 and q['binding']==0 and q['backtracks']>=0,
                    'All accounts and no active capacities')
            for k in ('feb','mar','gate_out','march_plan'):
                lo,hi=q[k]
                require(0<lo<=hi and np.isfinite(hi),'Positive and ordered support')
            require(np.max(abs(100*np.log(np.array(q['mar'])*28/31)-q['log_daily']))<EPS,
                    'Monthly and daily agreement')
        require(r['original']['log_daily'][1]<0<r['days']['log_daily'][1],
                'Daily sign check')
    return True


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.lab:
        out=examine(args.lab,'A')
        require(out==examine(args.lab,'B'),'Both editions')
    else:
        out=read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'First summary only')
        write_json(PUBLIC,out)
    require(out==read(PUBLIC),'Frozen results')
    print('1011 verified')
