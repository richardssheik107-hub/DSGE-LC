"""January support and fixed February-March paths on the two #997 diagnostics."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_dual_report as pilot
from .record import ROOT, VERIFY, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_dual_support_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [*pilot.FILES,pilot.PUBLIC,REG,Path(__file__).resolve()]
RUN = pilot.run
DAYS = RUN.DIAGNOSTIC
MARKS = pilot.quotes.MARKS
ARMS = ('original','dual')
T = .01
EPS = 1.e-10


def signature():
    plan = read(REG)
    require((plan['id'],plan['prior'],tuple(plan['roots']),plan['pair'],plan['tolerance'],
             plan['band'])==(999,997,DAYS,0,1.e-8,T),'Retrospective fixed pilot')
    return RUN.canonical(fingerprints(FILES))


def target(u,v):
    # A=log(H_Jan/P_Jan), B=log(J_Jan/P_Jan).
    return np.array([u[0]+u[3]-u[4], u[0]+v[0]+v[3]-v[4]-u[5]])


def lp(cost,ineq,rhs,equality,values):
    opt = linprog(cost,A_ub=ineq,b_ub=rhs,A_eq=equality,b_eq=values,bounds=(0.,None),
                  method='highs',options={'primal_feasibility_tolerance':1.e-10,
                                          'dual_feasibility_tolerance':1.e-10})
    require(opt.status in (0,2),'Do not count LP uncertainty as economic exclusion')
    return opt


def levels_feasible(logs,u,v,t,extra=0.):
    """Independent unreduced level ratios. Each realized price can vary inside its band."""
    matrix = np.exp(logs)
    n = len(matrix)
    basis = np.eye(n+7)
    p2,p3,f2,h2,j2,f3,h3 = basis[:7]
    h1,j1 = matrix.T@basis[7:]
    rows = []
    caps = []
    def near(y,x,a,tol=t):
        for s in (1,-1):
            mult = np.exp(a+s*tol)
            rows.append(s*(y-mult*x) if x is not None else s*y)
            caps.append(0. if x is not None else s*mult)
    near(p2,None,u[0])
    near(p3,p2,v[0])
    near(f2,p2,u[3])
    near(f3,p3,v[3])
    near(f2,h1,u[4],t+extra)
    near(h2,j1,u[5],t+extra)
    near(f3,h2,v[4])
    near(h3,j2,v[5])
    # The last leg has a free starting point here, fixed only in paths().
    return lp(np.zeros(n+7),rows,caps,[basis[7:].sum(0),j2],[1.,1.]).success


def hull(points):
    """Monotone chain in levels, including a singleton and collinear data."""
    ordered = sorted(set(map(tuple,points)))
    require(ordered and np.isfinite(points).all() and np.min(points)>0.,'Finite positive quotes')
    if len(ordered)<=2:
        return np.asarray(ordered)
    def chain(rows):
        seq = []
        for x,y in rows:
            while len(seq)>1:
                a,b = seq[-2]
                c,d = seq[-1]
                if (c-a)*(y-b)>(d-b)*(x-a):
                    break
                seq.pop()
            seq.append((x,y))
        return seq
    return np.asarray(chain(ordered)[:-1]+chain(reversed(ordered))[:-1])


def intersects(p,centre,r,s,spread=None):
    """Clip by the two marginal log intervals and one shared-error interval."""
    a,b = centre
    specs = [(1.,0.,np.exp(a+r)),(-1.,0.,-np.exp(a-r)),
             (0.,1.,np.exp(b+s)),(0.,-1.,-np.exp(b-s))]
    if spread is not None:
        specs.extend([(-np.exp(b-a+spread),1.,0.),(np.exp(b-a-spread),-1.,0.)])
    for x,y,cap in specs:
        z = p[:,0]*x+p[:,1]*y-cap
        if min(z)>2.e-13:
            return False
        if max(z)<=2.e-13:
            continue
        keep = z<=2.e-13
        active = []
        for i in range(len(p)):
            if keep[i]!=keep[i-1]:
                t = np.clip(z[i-1]/(z[i-1]-z[i]),0.,1.)
                active.append((1.-t)*p[i-1]+t*p[i])
            if keep[i]:
                active.append(p[i])
        p = np.array(active)
    return True


def minimum(p,centre,bands):
    def test(x):
        return intersects(p,centre,*bands(x))
    if test(0.):
        return 0.
    lo,hi = 0.,1.
    require(test(hi),'Exceeded bound search')
    for i in range(44):
        m = (lo+hi)*.5
        if test(m):
            hi = m
        else:
            lo = m
    return float(hi)


def outer(logs,u,v):
    a = target(u,v)
    p = hull(np.exp(logs))
    marginal = np.maximum(np.maximum(logs.min(0)-a,a-logs.max(0))-[3*T,5*T],0.)
    shift = minimum(p,a,lambda z:(3*T+z,5*T+z,6*T+2*z))
    width = minimum(p,a,lambda z:(3*z,5*z,6*z))
    for t,e in ((width,0.),(T,shift)):
        require(levels_feasible(logs,u,v,t+1.e-8,e) and
                (t<=1.e-7 or (t==T and e==0.) or not levels_feasible(logs,u,v,t-1.e-7,e)),
                'Independent unreduced LP brackets the computed boundary')
    require((shift<=EPS)==levels_feasible(logs,u,v,T),'Same admission on the closed band')
    return dict(single=marginal.tolist(),shift=shift,width=width,possible=shift<=EPS)


def paths(logs,a,b,u,v):
    """Fixed model futures and the same two addresses for both months. Never mix extrema."""
    p = hull(np.exp(logs))
    # An arbitrary common January weighting. February level quotes themselves are frozen.
    need = [minimum(p,q-u[4:],lambda t:(t,t)) for q in logs]
    same_code = np.maximum(np.array(need)[:,None],abs(b[:,:,4:]-v[4:]).max(2))
    def compare(i):
        return np.maximum(abs(a[:,i]-u[i]).max(1)[:,None],abs(b[:,:,i]-v[i]).max(2))
    stock_flow = compare([1,2])
    price = compare([0,3])
    # If monthly spots can move, keep February's true spot error common to March.
    x = (logs[:,0]-u[0]-u[3])[:,None]
    y = b[:,:,0]+b[:,:,3]+a[:,0,None]-u[0]-v[0]-v[3]
    floating = np.maximum(np.maximum(abs(x)/2,abs(y)/3),abs(y-x)/3)
    full = np.maximum(np.maximum(price,stock_flow),same_code)
    fixed = np.maximum(np.maximum(price,stock_flow),compare([4,5]))
    out = {}
    for k,z in [('free_spot',floating),('price',price),('material',stock_flow),
                ('codes',same_code),('price_codes',np.maximum(price,same_code)),
                ('joint',full),('actual_weights',fixed)]:
        require(z.shape==(8,8) and np.isfinite(z).all(),'Every two-month history')
        out[k] = dict(width=float(z.min()),hits=int((z<=T+EPS).sum()))
    return out

def arm(doc,key,truth):
    one,two = [doc[key][str(j)] for j in (1,2)]
    a = np.asarray(one['rows'])
    b = np.asarray(two['rows']).reshape(8,8,6)
    require(a.shape==(8,6) and one['financial'] and two['financial'],'Two priced layers')
    z = one['books'][0]
    logs = np.log(np.array([z['exit']['F'],z['exit']['H']]).T/z['opening']['P'][0])
    initial = np.log(np.array([z['opening']['H'][0],z['opening']['J'][0]])/z['opening']['P'][0])
    march = a[:,0,None]+b[:,:,0]+b[:,:,3]
    require(np.max(abs(a[:,0]+a[:,3]-logs[:,0]))<=EPS and
            np.max(abs(logs-a[:,4:]-initial))<=EPS and
            np.max(abs(march-logs[:,1,None]-b[:,:,4]))<=EPS and
            np.min(logs[:,1]-march.min(1))>=-EPS and
            np.min(march.max(1)-logs[:,1])>=-EPS,'Same three maturities in level prices')
    relaxed = np.column_stack((np.tile(logs[:,0],2),np.r_[march.min(1),march.max(1)]))
    out = {}
    for mark in MARKS:
        u,v = [np.asarray(truth[d][mark][0]) for d in DAYS]
        out[mark] = dict(january=outer(logs,u,v),two_levels=outer(relaxed,u,v),
                         paths=paths(logs,a,b,u,v))
    return out


def summarize(lab):
    prior = read(pilot.PUBLIC)
    pilot.verify(prior)
    paths = [RUN.folder(lab,d)/'verify.json' for d in RUN.DAYS]
    require(RUN.canonical([digest(p) for p in paths])==prior['private'],'Four signed records')
    _,truth,sa = pilot.quotes.archive(lab,'A')
    _,second,sb = pilot.quotes.archive(lab,'B')
    require(RUN.canonical([sa,sb])==prior['observations'],'Dated #873 observations')
    table = {}
    for d in DAYS:
        for m in MARKS:
            pilot.quotes.same(truth[d][m][0],second[d][m][0],'Double archive')
        doc = read(RUN.folder(lab,d)/'verify.json')
        pilot.check_signs(doc,d)
        table[d] = {k:arm(doc,k,truth) for k in ARMS}
    return dict(id=999,code=signature(),cases=table)


def verify(s):
    require(s['code']==signature() and s['id']==999 and tuple(s['cases'])==DAYS,'Fixed cohort')
    def gate(b):
        require(0<=b['shift']<=1 and len(b['single'])==2 and
                0<=min(b['single'])<=max(b['single'])<=b['shift']+EPS and
                0<=b['width']<=1 and (b['width']<=T+EPS)==b['possible']==(b['shift']<=EPS),
                'Single, joint and width tests')
    for tree in s['cases'].values():
        require(tuple(tree)==ARMS,'Both arms')
        for row in tree.values():
            require(tuple(row)==MARKS,'Both marks')
            for view in row.values():
                x,y,z = view['january'],view['two_levels'],view['paths']
                gate(x)
                gate(y)
                require(y['shift']<=x['shift']+EPS and y['width']<=x['width']+EPS,
                        'Local pricing changes can only enlarge the set')
                for k in ('free_spot','price','material','codes','price_codes','joint','actual_weights'):
                    r = z[k]
                    require(np.isfinite(r['width']) and r['width']>=0. and
                            type(r['hits']) is int and 0<=r['hits']<=64 and
                            (r['width']<=T+EPS)==(r['hits']>0),'All fixed histories')
                for i,j in (('free_spot','price'),('price','price_codes'),('codes','price_codes'),
                            ('price_codes','joint'),('material','joint'),('joint','actual_weights')):
                    require(z[i]['hits']>=z[j]['hits'] and z[i]['width']<=z[j]['width']+EPS,
                            'Nested same-address restrictions')
                require(x['width']<=z['price_codes']['width']+EPS,'Outer relaxation')
    return True


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('--lab',type=lambda t:Path(t).resolve())
    arg.add_argument('--publish',action='store_true')
    opts = arg.parse_args()
    out = summarize(opts.lab) if opts.lab else read(PUBLIC)
    verify(out)
    if opts.publish:
        require(opts.lab and not PUBLIC.exists(),'No overwriting a previous record')
        write_json(PUBLIC,out)
    require(out==read(PUBLIC),'Frozen pilot')
    print('Validated',out['id'],out['code'])
