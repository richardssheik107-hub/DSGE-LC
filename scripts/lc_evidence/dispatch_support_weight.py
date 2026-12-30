"""#985. Test a free demand weight at fixed wage and non-lithium output, February only."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import dispatch_support_balance as prev
from .record import ROOT, VERIFY, require, read, fingerprints, digest, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_weight_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_weight.py']))
EPS,E,SEAL = prev.EPS,prev.E,prev.SEAL
ref,feb = prev.ref,prev.feb


def signature():
    r = read(REG)
    require(r['id']==985 and r['threshold']==EPS and r['identity']==E and
            r['denominators']==prev.ELIGIBLE,'Fixed buyer scope')
    prev.verify(read(prev.PUBLIC))
    return SEAL(fingerprints(FILES))


def h(b,v,t,x):
    return b*(v**1.2*t**1.125*x**(-.05)-1.)-(v*t-1.)


def envelope(b,V,T,L):
    """Independent box, two edges with constant t and two edges with constant v."""
    require(min(b,V[0],L[0])>0 and T[0]>=0 and all(x[1]>=x[0] for x in (V,T,L)),'Buyer domain')
    vals = [h(b,v,t,x) for v in V for t in T for x in L]
    for x in L:
        a = b*x**(-.05)
        for v in V:
            t = (1./(1.125*a*v**.2))**8
            if T[0]<=t<=T[1]:
                vals.append(h(b,v,t,x))
        for t in T:
            if t==0.:
                continue
            v = (1./(1.2*a*t**.125))**5
            if V[0]<=v<=V[1]:
                vals.append(h(b,v,t,x))
    return float(min(vals)),float(max(vals))


def second(b,V,T,L,steps=12):
    """Enclose the same values by grouping revenue and subdividing marginal prices."""
    out = []
    for lo,hi in zip(np.linspace(*V,steps+1)[:-1],np.linspace(*V,steps+1)[1:],strict=True):
        rl,rh = lo*T[0],hi*T[1]
        low,high = b*lo**.075*L[1]**(-.05),b*hi**.075*L[0]**(-.05)
        root = max(rl,min(rh,(1./(1.125*low))**8))
        out.append((low*root**1.125-root+1.-b,
                    max(high*r**1.125-r+1.-b for r in (rl,rh))))
    return min(r[0] for r in out),max(r[1] for r in out)


def blocks(lab,ed):
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Same controls')
    base,root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    result = {d:[] for d in feb.TREE}
    par = read(feb.demand.buyer.PUBLIC)['parameters']
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d not in result:
            continue
        require(ref.canonical(seal)==signed[d,k]['inputs']['seal'] and key['sign']==2*k+1,'Same address')
        with ref.control.model.installed(t,'both'):
            require(feb.demand.buyer.parameters(t.m)==par,'Reference prices')
            u = t.allocation(x[1],v[1])
            values = np.column_stack([u[q] for q in
                ('ds','picked','spot','flex_price','w','y0','pb','omega','yb','nd')])
            require(np.all(values>0.) and (values[:,7]<1.).all(),'Positive original conditions')
            result[d].append(np.repeat(values,64,axis=0))
    return {k:np.vstack(v) for k,v in result.items()}


def equations(z,levels,par):
    f,x,spot,pi,w,y0,pb,omega,yb,n = z
    p0 = w/par['a0']
    power = par['epsilon']
    prod = par['ab']*par['H']**par['phi']*n**par['n']*f**par['s']*x**.10
    residuals = [pi-spot-par['k']*max(f-par['star'],0.),n*w-.6*pb*yb,
                 pi*f-.15*pb*yb,yb-prod,
                 yb/y0-omega/(1.-omega)*(pb/p0)**(-power),
                 (1.-omega)*p0**(1.-power)+omega*pb**(1.-power)-1.]
    if levels is not None:
        residuals.extend([w-levels[4],y0-levels[5]])
    return float(max(abs(v) for v in residuals))


def effective(v,f,params):
    return v+params['k']*max(f-params['star'],0.)


def witness(points,basis,params,v,band,units):
    """Only convex combinations within one same-address physical polytope."""
    H,k = prev.volume_terms(v)
    b = np.sqrt(basis[6])
    def levels(z,P):
        f,x = (H[5:7]@z+k[5:7])*units
        pi = effective(P,f,params)
        return f,x,pi
    def residual(z,P):
        f,x,pi = levels(z,P)
        return h(b,pi/basis[3],f/basis[0],x/basis[1])
    scores = [(residual(z,p),i) for i,(z,p) in enumerate(points) if levels(z,p)[0]>E]
    if not scores or min(scores)[0]>0. or max(scores)[0]<0.:
        return None
    z0,p0 = points[min(scores)[1]]
    z1,p1 = points[max(scores)[1]]
    def at(t):
        return (1.-t)*z0+t*z1,(1.-t)*p0+t*p1
    t = brentq(lambda t:residual(*at(t)),0.,1.,xtol=1.e-14)
    z,p = at(t)
    prev.lp.physical(v,band,'open',z)
    require(abs(z[9:15]).max()<=EPS,'Unchanged flexible business')
    f,x,pi = levels(z,p)
    w,y0 = basis[4:6]
    rev = pi*f/.15
    n = .6*rev/w
    yb = params['ab']*params['H']**params['phi']*n**.6*f**.15*x**.10
    pb = rev/yb
    odds = yb/y0*(pb/(w/params['a0']))**1.5
    omega = odds/(1.+odds)
    new = np.array([f,x,p,pi,w,y0,pb,omega,yb,n])
    err = equations(new,basis,params)
    shift = np.log(odds*(1.-basis[7])/basis[7])
    require(0.<omega<1. and np.isfinite(new).all() and err<EPS and
            abs(shift-(1.2*np.log(pi/basis[3])+1.125*np.log(f/basis[0])-.05*np.log(x/basis[1])))<EPS,
            'Independent CES normalization and changed log odds')
    return dict(indices=[min(scores)[1],max(scores)[1]],weight=float(t),error=err,change=float(shift))


def test_row(z,fbound,xbound,pbound,units,params,vertices,v,band):
    f,x,P,pi,w,y0,pb,omega,yb,n = z
    base = equations(z,None,params)
    require(base<E,'Original static block at actual scale')
    # Outward guards apply to all input bounds, including the marginal price kink.
    flo = max(0.,units*fbound[0]-EPS)
    fhi = units*fbound[1]+EPS
    X = (units*xbound+np.array([-EPS,EPS]))/x
    V = (effective(pbound[0]-EPS,flo,params)/pi,effective(pbound[1]+EPS,fhi,params)/pi)
    T = flo/f,fhi/f
    b = np.sqrt(pb)
    low,high = envelope(b,V,T,X)
    a,c = second(b,V,T,X)
    require(a<=low+E and c>=high-E,'Separate revenue enclosure')
    guard = EPS+base*(1.+b+1./(omega*(1.-omega)))
    sign = 'high' if low>guard else 'low' if high< -guard else 'unknown'
    saved = None
    if sign=='unknown':
        saved = witness([(u,p) for u in vertices for p in pbound],z,params,v,band,units)
        if saved is not None:
            sign = 'witness'
    value = max(0.,low-guard,-high-guard)
    if value>0. and a<=EPS and c>=-EPS:
        # Subdivide both inputs to cross-check a strict sign; uncertainty remains if it is tiny.
        for steps in (8,32,128):
            lo2,hi2 = np.inf,-np.inf
            grid = np.linspace(*T,steps+1)
            for t0,t1 in zip(grid[:-1],grid[1:],strict=True):
                lo,hi = second(b,V,(t0,t1),X,steps)
                lo2,hi2 = min(lo2,lo),max(hi2,hi)
            if lo2>0. or hi2<0.:
                break
        a,c = lo2,hi2
    if sign in ('high','low') and not (a>guard if sign=='high' else c< -guard):
        sign = 'unknown'
    return dict(status=sign,margin=float(value),base=base,other=[float(a),float(c)],detail=saved)

def trial(lab,public,tree,tag,idx,data,price,original,params):
    name = tree+'_'+tag
    v = data[tree]
    band = data[tag]
    z = original[tree]
    scale = price[tree][:,0]
    initial = price[tree][:,1]
    feb.book.eq(v[:,0,4]*scale,z[:,0])
    feb.book.eq(v[:,0,3]*scale,z[:,1])
    feb.book.eq(price[tree][:,2],z[:,2])
    p = initial[:,None]*np.exp(price['spot'][0]+np.array([-1.,1.])*feb.demand.B)
    with np.load(prev.home(lab)/(name+'.npz'),allow_pickle=False) as w:
        require(np.array_equal(idx,w['address']),'All eligible historical addresses')
        levels = w['levels']
        vertices = np.stack([w['c'+str(i)][:,1:31] for i in range(22)],axis=1)
        require((w['Z'][:,0,1]<0).all() and len(idx)==public['results'][name]['n'],'Known index gap')
    result = [test_row(z[i],levels[j,5],levels[j,6],p[i],scale[i],params,vertices[j],v[i],band)
              for j,i in enumerate(idx)]
    counts = {k:sum(x['status']==k for x in result) for k in ('high','low','unknown','witness')}
    rejected = [x['margin'] for x in result if x['status'] in ('high','low')]
    found = [x['detail'] for x in result if x['detail'] is not None]
    meta = dict(n=len(idx),counts=counts,margin=min(rejected,default=None),
                original=max(x['base'] for x in result),
                static=max((x['error'] for x in found),default=None),
                direction=sum(int(x['change']<0.) for x in found))
    return meta,dict(address=idx.tolist(),outcomes=result)


def compute(lab,publish):
    code = signature()
    upstream = read(prev.PUBLIC)
    root = prev.home(lab)
    original = blocks(lab,'A')
    require(feb.route.hash_inputs(original)==feb.route.hash_inputs(blocks(lab,'B')),'Signed original D')
    data,ids = prev.proof_inputs(lab)
    saved = [digest(root/'prices.npz')]+[digest(root/(t+'_'+k+'.npz')) for t,k in prev.GROUPS]
    require(SEAL(saved)==upstream['private'],'Archived physical extrema and prices')
    with np.load(root/'prices.npz',allow_pickle=False) as raw:
        price = dict(raw.items())
    params = read(feb.demand.buyer.PUBLIC)['parameters']
    report,records = {},{}
    for t,k in prev.GROUPS:
        name = t+'_'+k
        report[name],records[name] = trial(lab,upstream,t,k,ids[name],data,price,original,params)
    private = root.parent/'weight985.json'
    if publish and not private.exists():
        write_json(private,records)
    require(code==signature() and read(private)==records,'Full unchanged conditional replay')
    out = dict(id=985,code=code,private=SEAL(records),results=report)
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==985 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Original buyer audit')
    for (t,k),n in zip(prev.GROUPS,prev.ELIGIBLE,strict=True):
        u = r['results'][t+'_'+k]
        c = u['counts']
        require(min(c.values())>=0 and sum(c.values())==u['n']==n and
                u['original']<=E and 0<=u['direction']<=c['witness'] and
                (u['static']<EPS if c['witness'] else u['static'] is None) and
                (u['margin']>0. if c['high']+c['low'] else u['margin'] is None),'Complete ledger')
    return [q['counts'] for q in r['results'].values()]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Full private evidence')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Stored review')
