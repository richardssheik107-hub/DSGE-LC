"""#1015. Synthetic local rank of the conditional D production problem, no estimation."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags, kron
from scipy.sparse.linalg import spsolve

from . import dispatch_restart_hours as hours
from .record import digest, fingerprints, read, require, write_json

joint = hours.joint
HERE = Path(__file__).resolve().parents[2]
REG = HERE / 'references/lc_evidence_dispatch_restart_rank_20261231.json'
PUBLIC = HERE / 'docs/validation' / REG.name
TEST = HERE / 'tests/test_lc_dispatch_restart_rank.py'
OWN = (REG, Path(__file__).resolve(), TEST)
PARENTS = [*hours.FILES, hours.PUBLIC]
FILES = list(dict.fromkeys([*PARENTS, *OWN]))
DAYS = (20, 28)
W = np.array([[1., .5], [1., 0.], [1., -.5]])
SHIFT = np.array([.01, 0., -.01])
STEPS = (.1, .01, .001, .0001)
EPS, TOL = 1.e-10, 1.e-8
SPECS = ((2, 2), (2, 3), (3, 2), (3, 3), (3, 4))
INWARD = np.array([[-.5, 1., 0.], [-.5, -1., 0.], [0., 0., 1.]])


def signature():
    s = read(REG)
    require((s['id'],s['parent'],s['clock'],s['root'],s['arm'],s['pair'],s['nodes'],
             tuple(s['february']),s['march'],s['reference'],s['days_map'],s['slots'],
             s['march_toll_shift'],tuple(s['steps']),s['identity'],s['tolerance'],
             s['internal'],s['rank_tol'],s['band']) ==
            (1015,1011,1012,'2026-03','original',0,[8,64],DAYS,31,30,W.tolist(),
             [.6,.2,.2],SHIFT.tolist(),STEPS,EPS,TOL,joint.TARGET,EPS,.01), 'Registered design')
    hours.verify(read(hours.PUBLIC))
    records = fingerprints(PARENTS)
    records.update({p.relative_to(HERE).as_posix():digest(p,True) for p in OWN})
    return joint.supply.RUN.canonical(records)


def norm(x):
    return float(np.max(abs(x)))


def close(x,y):
    require(norm(np.asarray(x)-y)<EPS,'Inherited quantities and schedule')


def span(x):
    return [float(np.min(x)),float(np.max(x))]


def design(b,params):
    """Fixed slot vector b.mix. Move March order allocations, never physical capacity."""
    theta=np.asarray(params)
    require(theta.shape==(3,) and np.isfinite(theta).all(),'Three finite shifts')
    h=np.broadcast_to(31./30.,(72,3)).astype(np.result_type(theta,float))
    h[:8]=W@theta[:2]/30.
    mix=np.broadcast_to(b.mix,h.shape).astype(h.dtype)
    mix[8:]+=theta[2]*SHIFT
    require(min(h.real.min(),mix.real.min())>0.,'Positive times and orders')
    close(mix.sum(1),1.)
    return h,mix


class Block:
    """Eliminate ore balances, ore prices, production and plans from the local KKT."""
    def __init__(self,b,c):
        z=joint.structure(b,c)
        self.z,self.b=z,b
        I=np.eye(72)
        B,F,H=z.prev.toarray(),z.child.toarray(),z.plan.toarray()
        wt=np.r_[b.prob,np.repeat(b.prob*b.fwd,8)*c.prob]
        close(F*wt[:,None],B.T*wt[None,:])
        close(H*wt[:,None],H.T*wt[None,:])
        require(min(wt)>0.,'Positive discount weights')
        self.weights=np.tile(np.repeat(wt,3),2)
        self.stock=I+B
        lhs=I-F+b.kB/b.kR*self.stock
        self.rho0=np.linalg.solve(lhs,z.era-b.kB*self.stock@(z.b_start+1.))
        self.slope=np.linalg.solve(lhs,b.kB*self.stock)
        self.ore=kron(csr_matrix(self.slope),diags(np.r_[1./b.feed0,0.]),format='csr')
        self.mu=b.alpha_q*b.r0**b.b
        self.fixed=self.mu*b.r0*(1/(1+b.b)-1)
        self.st=self.mu*b.b/b.r0
        self.cap=b.chi*(np.diag(1./z.K+z.E_K)-np.diag(1./z.K)@B-F@np.diag(1./z.K))
        self.common=b.adjustment_q*(np.diag(1.+z.fwd)-B-F)+b.k*(I-H)+b.xi*b.theta**2*I
        self.x0=np.r_[z.own.ravel(),z.A.ravel()]
        self.entry=kron(csr_matrix(self.cap),diags(b.shares),format='csr')

    def geometry(self,x,h,mix):
        b,z=self.b,self.z
        y,A=x.reshape(2,72,3)
        q=y.sum(1)+z.T
        r=y/(h*A*b.other)
        t=z.T[:,None]*mix/(h*A*b.ded*b.mix)
        rho=self.rho0+self.slope@(y[:,:2]/b.feed0)
        buy=1.+rho/b.kR
        end=self.stock@(z.b_start+buy-y[:,:2]/b.feed0)
        rush=b.share*(q-z.stock)-(1.-b.share)*.99*z.free0
        return y,A,q,r,t,rho,buy,end,rush

    def system(self,x,h,mix,face=None):
        b,z=self.b,self.z
        y,A,q,r,t,rho,_,_,rush=self.geometry(x,h,mix)
        base=self.mu+z.exog-z.P+b.u*b.share*np.maximum(rush,0.)
        base+=self.common@q-b.adjustment_q*(z.q_start+z.eqa)-b.theta*b.xi*z.T
        own=base[:,None]+b.slopes*(r-b.r0)
        own[:,:2]+=rho
        cost=self.cap@A-b.chi*(z.a_start/z.K[:,None]+z.eaa)
        cost+=b.cscale*(A/z.K[:,None])**(b.eta-1.)
        g=b.shares*cost+h*(b.other*(self.fixed+.5*b.slopes*(b.r0**2-r**2))
                           +b.ded*b.mix*(self.fixed+.5*self.st*(b.r0**2-t**2)))
        slack=A-z.T[:,None]*mix/(b.ded*b.mix*b.usable*h)
        if face is not None:
            return np.r_[own.ravel(),np.where(face,slack,g).ravel()]
        active=g>slack
        crit=np.r_[own.ravel(),np.minimum(g,slack).ravel()]
        dq=self.common+np.diag(b.u*b.share**2*(rush>0.))
        yy=kron(csr_matrix(dq),np.ones((3,3)),format='csr')+self.ore+diags((b.slopes/(h*b.other*A)).ravel())
        ya=diags((-b.slopes*r/A).ravel())
        d1=h*(b.other*b.slopes*r*r+b.ded*b.mix*self.st*t*t)/A
        d2=b.shares*(b.eta-1.)*b.cscale*(A/z.K[:,None])**(b.eta-2.)/z.K[:,None]
        aa=self.entry+diags((d1+d2).ravel())
        full=bmat([[yy,ya],[ya,aa]],format='csc')
        mask=np.r_[np.zeros(216),active.ravel()]
        J=diags(1.-mask)@full+diags(mask)
        return crit,J.tocsc(),active,g

    def solve(self,h,mix,start=None):
        x=self.x0.copy() if start is None else start.copy()
        for _ in range(16):
            crit,J,active,g=self.system(x,h,mix)
            if norm(crit)<2.e-13:
                break
            x-=spsolve(J,crit)
        else:
            raise RuntimeError('Local KKT did not converge')
        z,b=self.z,self.b
        y,A,q,r,t,rho,buy,end,rush=self.geometry(x,h,mix)
        require(min(y.min(),A.min(),buy.min(),(1.+end).min(),(z.K[:,None]-A).min(),
                    (b.usable-r).min(),rush.min(),(q+.99*z.S0-z.S-z.X).min())>TOL,
                'Unexpected binding face')
        slack=(b.usable-t)*h*A*b.ded*b.mix
        price=g/(h*b.ded*b.mix*b.usable)
        dual=np.where(active,price,0.)
        raw=max(norm(crit),norm(np.minimum(price,slack)),norm(dual*slack),
                norm(rho+b.kB*end-z.era-z.child@rho))
        scaled=max(norm(crit[:216])/b.P0[0],norm((g-h*b.ded*b.mix*b.usable*dual)/(b.chi*b.shares)),
                   norm((rho+b.kB*end-z.era-z.child@rho)/b.kR),norm(np.minimum(dual,slack)))
        require(max(raw,scaled)<TOL and not active[8:].any() and
                slack[~active].min()>TOL and np.all(price[active]>TOL),'Stationarity and strict faces')
        close(end-z.b_start-z.prev@end,buy-y[:,:2]/b.feed0)
        close((z.plan@q)[8:],(z.child@q)[:8].repeat(8)/z.fwd[:8].repeat(8))
        return SimpleNamespace(x=x,J=J,face=active,q=q,A=A,y=y,end=end,rho=rho,raw=raw,
                               scaled=scaled,mix=mix,slack=slack,dual=dual)


def observables(model,x,mix):
    z=model.z
    lines=x[:216].reshape(72,3)+z.T[:,None]*mix
    q=lines.sum(1)
    f=q[:8].repeat(8)
    growth=np.log(lines[8:]/lines[:8].repeat(8,axis=0))
    return np.column_stack((np.log(f/z.q0[:8].repeat(8)),np.log(q[8:]/f),
                            growth[:,0]-growth[:,2],growth[:,1]-growth[:,2]))


def tangent(model,theta,point):
    eps=1.e-24
    result=[]
    for direction in np.eye(3):
        h,mix=design(model.b,theta+1j*eps*direction)
        rhs=-model.system(point.x,h,mix,point.face).imag/eps
        dx=spsolve(point.J,rhs)
        close(point.J@dx,rhs)
        result.append(observables(model,point.x+1j*eps*dx,mix).imag/eps)
    return np.stack(result,axis=2)


def displacement(J,inward=False):
    """Mask a +1 order shift with two time shifts, in unweighted log units."""
    X,y=J[:,:2],-J[:,2]
    u=np.linalg.lstsq(X,y,rcond=None)[0]
    if inward and u[0]+abs(u[1])/2>0.:
        options=[]
        for v in INWARD[:2,:2]:
            d=X@v
            options.append(v*max(0.,float(d@y)/float(d@d)))
        u=min(options,key=lambda candidate:np.linalg.norm(X@candidate-y))
    return u,float(np.linalg.norm(X@u-y))


def stats(J):
    """No stacking of histories. Wide matrices include an explicit zero singular value."""
    n,k,p=J.shape
    require(p in (2,3) and 2<=k<=4 and n>0 and np.isfinite(J).all(),'Observation block')
    s=np.linalg.svd(J,compute_uv=False)
    rank=np.sum(s>EPS,axis=1)
    small=s[:,-1] if k>=p else np.zeros(n)
    out=dict(rank=[int(rank.min()),int(rank.max())],smin=span(small),smax=span(s[:,0]))
    if np.all(rank==p):
        out['condition']=span(s[:,0]/small)
        out['median']=float(np.median(s[:,0]/small))
        unit=J/np.linalg.norm(J,axis=1,keepdims=True)
        vals=np.linalg.svd(unit,compute_uv=False)
        out['unit_columns']=span(vals[:,0]/vals[:,-1])
    else:
        out['condition']=None
    return out


def describe(J,endpoint):
    require(J.shape==(64,4,3),'All 8x8 addresses')
    result={}
    for p,k in SPECS:
        d=J[:,:k,:p]
        means=d.reshape(8,8,k,p).mean(axis=1)
        item=stats(d)
        item['parents']=stats(means)['condition']
        item['mean']=stats(means.mean(axis=0,keepdims=True))['condition']
        if p==3 and k>=3:
            a,b=d[:,:,1],d[:,:,2]
            item['cosine']=span((a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1))
            for mode in (False,True) if endpoint else (False,):
                offsets=[displacement(u,mode) for u in d]
                residual=np.array([z for _,z in offsets])
                c,r=np.array([v for v,_ in offsets]).T
                item['inward' if mode else 'offset']=dict(common=span(c),relative=span(r),
                    remaining=span(residual),relative_norm=span(residual/np.linalg.norm(b,axis=1)))
        if (p,k)==(3,4):
            # Orthonormal log contrasts of the three process growth rates.
            helm=d.copy()
            helm[:,2]=d[:,2]/np.sqrt(2.)
            helm[:,3]=(2.*d[:,3]-d[:,2])/np.sqrt(6.)
            item['orthogonal']=stats(helm)['condition']
        result[f'p{p}_m{k}']=item
    return result


def original(model,b,c):
    """Match the reference on equal, unit times before changing either direction."""
    h=np.ones((72,3))
    mix=np.broadcast_to(b.mix,h.shape)
    r=model.solve(h,mix,.99*model.x0)
    z=model.z
    error=max(norm(r.q-z.q),norm(r.y-z.own),norm(r.A-z.A),norm(z.plan@r.q-z.H),
              norm(r.rho-z.ore),norm(r.end-z.ending))
    require(error<EPS,'Recovery of 1011')
    return error


def check_point(model,b,c,day):
    center=np.array([day,0.,0.])
    z=joint.structure(b,c)
    joint.capacity(b,z,hours.clock(day))
    old=joint.solve(b,z)
    require(old.valid and old.merit<joint.TARGET,'Parent on the same continuous clock')
    point=model.solve(*design(b,center))
    reference=max(norm(point.q-old.Q),norm(point.A-old.A),norm(point.y-old.y),
                  norm(point.end-old.E),norm(point.rho-old.rho),norm(point.dual.ravel()-old.l[216:]),
                  norm(model.z.plan@point.q-old.H))
    require(reference<EPS,'Static and dynamic agreement at the parent point')
    J=tangent(model,center,point)
    raw,scaled=point.raw,point.scaled
    def test(theta):
        nonlocal raw,scaled
        u=model.solve(*design(b,theta),start=point.x)
        require(np.array_equal(u.face,point.face),'Toll switch in derivative check')
        raw,scaled=max(raw,u.raw),max(scaled,u.scaled)
        return observables(model,u.x,u.mix)
    v=observables(model,point.x,point.mix)
    checks=[]
    for size in STEPS:
        finite=np.stack([(test(center+size*dirn)-test(center-size*dirn))/(2.*size)
                         for dirn in np.eye(3)],axis=2)
        one=max(norm((-3*v+4*test(center+size*dirn)-test(center+2*size*dirn))/(2.*size)-J@dirn)
                for dirn in INWARD)
        gap=max(norm(np.linalg.svd(finite[:,:k,:p],compute_uv=False)-
                     np.linalg.svd(J[:,:k,:p],compute_uv=False)) for p,k in SPECS)
        checks.append([norm(finite-J),one,gap])
    return dict(parent=float(reference),raw=raw,scaled=scaled,checks=checks,
                binding=point.face[:8].sum(0).tolist(),inactive=float(point.slack[~point.face].min()),
                active=float(point.dual[point.face].min()) if point.face.any() else None,
                contrast=[span(J[:,2,i]) for i in range(3)],statistics=describe(J,day==28))


def calculate(data):
    b,c=(joint.supply.read_case(data,'original',j) for j in (1,2))
    close(b.mix,[.6,.2,.2])
    close(c.mix,b.mix)
    close(b.other+b.ded*b.mix,b.shares)
    model=Block(b,c)
    return dict(recovery=original(model,b,c),points=[check_point(model,b,c,day) for day in DAYS])


def examine(lab,edition):
    code=signature()
    data=joint.supply.extract(lab,edition)
    result=calculate(data)
    require(code==signature(),'Unchanged sources')
    out=dict(id=1015,code=code,result=result)
    out['seal']=joint.supply.RUN.canonical(out)
    return out


def verify(out):
    require(out['id']==1015 and out['code']==signature() and
            out['seal']==joint.supply.RUN.canonical({k:v for k,v in out.items() if k!='seal'}),
            'Signed synthetic diagnostics')
    result=out['result']
    require(0<=result['recovery']<EPS and len(result['points'])==2,'Origin and clocks')
    for d,point in zip(DAYS,result['points'],strict=True):
        checks=np.array(point['checks'])
        require(checks.shape==(len(STEPS),3) and np.min(checks)>=0. and
                np.max(checks[-2:])<TOL and 0<=point['raw']<TOL and
                0<=point['scaled']<TOL and 0<=point['parent']<EPS,'Residuals and derivatives')
        require(point['binding']==([8,8,8] if d==20 else [0,0,0]) and point['inactive']>TOL
                and (point['active']>TOL if d==20 else point['active'] is None),'Local faces')
        s=point['statistics']
        require(set(s)=={f'p{p}_m{k}' for p,k in SPECS},'All comparisons')
        for p,k in SPECS:
            r=s[f'p{p}_m{k}']
            require(r['rank']==[min(p,k)]*2 and 0<=r['smin'][0]<=r['smin'][1]<=r['smax'][1],
                    'Reported singular values')
            if p>k:
                require(r['condition'] is None and r['smin']==[0.,0.],'Unobservable direction')
                continue
            require(r['smin'][0]>EPS and 1<=r['condition'][0]<=r['median']<=r['condition'][1] and
                    r['parents'] and r['mean'],'Finite per-history rank')
            if p==3:
                require(-1.<=r['cosine'][0]<=r['cosine'][1]<0. and ('inward' in r)==(d==28)
                        and 0<=r['offset']['relative_norm'][0]<=r['offset']['relative_norm'][1]<=1.,
                        'Opposing columns and endpoint check')
        require(s['p2_m3']['condition'][1]<s['p2_m2']['condition'][0] and
                s['p2_m3']['smin'][0]>s['p3_m4']['smin'][1]>s['p3_m3']['smin'][1],
                'Distinguish known and unknown order allocations')
    return True


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.lab:
        result=examine(args.lab,'A')
        require(result==examine(args.lab,'B'),'Independent archived editions')
    else:
        result=read(PUBLIC)
    verify(result)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'First verified summary only')
        write_json(PUBLIC,result)
    require(result==read(PUBLIC),'Frozen result')
    print('1015 verified')
