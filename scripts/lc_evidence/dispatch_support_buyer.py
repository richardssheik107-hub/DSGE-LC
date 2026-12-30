"""#982. Simultaneous spot, pickup and buyer optimality restrictions on the signed D openings."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import (dispatch_support_pickup as book, dispatch_bridge_curve as curve,
               dispatch_recipe_identity as buyer)
from .record import ROOT, VERIFY, read, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_buyer_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*book.FILES,book.PUBLIC,*curve.FILES,curve.PUBLIC,
                            *buyer.FILES,buyer.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_buyer.py']))
SEAL,DAYS,EPS,B,A = book.a.SEAL,book.a.DAYS,book.TOL,curve.B,book.A
KINDS = ('display','hybrid')
PRICES = ('spot','close','settle')
STEPS = ('entry','ledger','parent_span','index','ces')
eq = book.eq


def signature():
    z = read(REG)
    require(z['id']==982 and tuple(z['tests'])==STEPS and tuple(z['prices'])==PRICES and
            tuple(z['physical'])==KINDS and z['tol']==EPS and z['band']==B,'Fixed buyer test')
    book.verify(read(book.PUBLIC))
    curve.verify(read(curve.PUBLIC))
    buyer.verify(read(buyer.PUBLIC))
    return SEAL(fingerprints(FILES))


def joins(lab,ed,old,bank):
    ref = buyer.ref
    signed = ref.book(lab,ed)
    params = read(buyer.PUBLIC)['parameters']
    levels = buyer.load(lab,ed)
    p = {d:[] for d in DAYS}
    study = lab.parent.parent
    source = ref.signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',ed,0,1)
    for expected,item in zip(ref.PAIRS,source,strict=True):
        d,k,j,t,(x,v),seal,_,_ = item
        require((d,k)==expected and ref.canonical(seal)==signed[d,k]['inputs']['seal'],'Original D')
        with ref.control.model.installed(t,'both'):
            require(buyer.parameters(t.m)==params,'Same technologies and overage price')
            u = t.allocation(x[j],v[j])
            row = np.column_stack([u['ds'],u['picked'],u['spot'],u['flex_price'],x[j][:,0],u['w'],u['y0']])
            p[d].append(row)
    panels = {}
    for d,parts in p.items():
        z = np.vstack(parts)
        fixed = old['first'+d]
        require(len(z)==len(fixed)==len(bank[d][d]) and len(z)%8==0,'All siblings')
        Z,e,_ = buyer.identity(np.stack((z,z),axis=1),params)
        require(abs(e).max()<=EPS,'Level equation for every original address')
        eq(z[:,0],np.exp(fixed[:,8])*fixed[:,12])
        eq(z[:,1],fixed[:,14])
        eq(z[:,2],fixed[:,23])
        eq(z[:,4:6],fixed[:,[19,21]])
        eq(z[:,[0,1]]/fixed[:,12:13],bank[d][d][:,[4,3]])
        if d in buyer.book.DAYS:
            i = buyer.book.DAYS.index(d)
            lo,hi = levels['offset'][i:i+2]
            eq(z.repeat(8,axis=0),levels['x'][lo:hi,0])
            eq(Z[:,0].repeat(8),levels['Z'][lo:hi,0])
        panels[d] = (z,Z[:,0])
    return params,panels


def prices(row,observed,mark):
    price = row[:,23]
    origin = row[:,24]
    e = observed-row[:,:6]
    lo,hi = e[:,0]-B,e[:,0]+B
    if mark!='spot':
        lo = np.maximum(lo,e[:,4]-e[:,3]-2*B)
        hi = np.minimum(hi,e[:,4]-e[:,3]+2*B)
        require(np.array_equal(lo<=hi,abs(e[:,4]-e[:,3]-e[:,0])<=3*B),'#959 first leg')
        enter = row[:,0]+row[:,3]-row[:,4]
        eq(enter,enter[::8].repeat(8))
        shift = enter+observed[4]-observed[3]
        eq(lo,np.maximum(observed[0]-B,shift-2*B)-row[:,0])
        eq(hi,np.minimum(observed[0]+B,shift+2*B)-row[:,0])
    eq(np.log(price/origin),row[:,0])
    return price*np.exp(lo),price*np.exp(hi)


def rhs(price,f,x,params):
    k,star = params['k'],params['star']
    pi = price+k*np.maximum(0.,f-star)
    return 1.2*np.log(pi)+1.125*np.log(f)-.05*np.log(x)


def price_of(t,f,pi,k,star):
    return pi/t-k*max(0.,t*f-star)


def invert(P,f,pi,k,star):
    """Monotone price inversion, retaining the possible flexible-input surcharge."""
    t = pi/P
    if f*t>star:
        g = P-k*star
        t = 2*pi/(g+np.sqrt(g*g+4*pi*k*f))
    check = brentq(lambda u:price_of(u,f,pi,k,star)-P,min(.5*t,star/(2*f)),2*pi/P+1.,
                   xtol=1.e-14,rtol=1.e-14)
    require(abs(t-check)<=EPS and abs(price_of(t,f,pi,k,star)-P)<=EPS,'Independent inverse')
    return t


def strong(row,lo,hi,p0,p1,scale,pi,params):
    """Exact conditional CES block only, at an existing opening."""
    q,s,r,x,f,i0,w0,w,reserve,batch,_ = row
    require(x>w>0. and scale>0. and f>0.,'Protected contract remains positive')
    yl,yh = max(lo[0],batch),hi[0]
    sl,sh = lo[1]*r,hi[1]*r
    if p0>p1 or yl>yh or sh<reserve:
        return None
    k,star = params['k'],params['star']
    fh = yh+A*r-reserve-w-x
    # Match both purchase revenue and physical production of the downstream good.
    low = max(invert(p1,f*scale,pi,k,star),(x/(x+w))**(2/3))
    ceiling = max(x-w,x+w+reserve-sh)
    high = min(invert(p0,f*scale,pi,k,star),(x/ceiling)**(2/3),fh/f)
    if high<low:
        return None
    gl,gh = yl+A*r-sh,yh+A*r-sl
    def gate(t):
        return f*t+x*t**(-1.5)
    mid = min(high,max(low,(1.5*x/f)**.4))
    tail = max((low,high),key=gate)
    if gate(mid)>gh or gate(tail)<gl:
        return None
    if gate(mid)>=gl:
        t = mid
    elif gate(tail)<=gh:
        t = tail
    else:
        t = brentq(lambda u:gate(u)-.5*(gl+gh),min(mid,tail),max(mid,tail),xtol=1.e-14)
    pick = x*t**(-1.5)
    paid = x+w-pick
    stock = max(sl,reserve+paid,yl+A*r-gate(t))
    production = stock+gate(t)-A*r
    P = price_of(t,f*scale,pi,k,star)
    unit = P+k*max(0.,t*f*scale-star)
    require(max(sl-stock,stock-sh,reserve+paid-stock,-paid,paid-2*w,yl-production,
                production-yh,p0-P,P-p1,abs(unit*t-pi),abs(t**.15*(pick/x)**.10-1.),
                abs(stock-paid-reserve-(A*i0+production-batch-f*t)))<=EPS,
            'All CES witnesses, inventory and price constraints')
    return [float(z) for z in (t,P,production,paid,stock)]


def inspect(v,lo,hi,price,Z,panel,cost,params):
    n = len(v)
    q,s,r,x,f,i0,w0,w,reserve,batch,_ = v.T
    scale,pi = panel[:,12],cost[:,3]
    p0,p1 = price
    sl,sh = r*lo[1],r*hi[1]
    yl = np.maximum(lo[0],batch)
    maxpaid = np.minimum(2*w,sh-reserve)
    fmin = yl+A*r-sh-x-w
    fmax = hi[0]+A*r-np.maximum(sl,reserve+maxpaid)-x-w+maxpaid
    entry = p0<=p1
    feasible = (yl<=hi[0])&(maxpaid>=0.)&(fmax>0.)
    ledger = entry&feasible
    low,high,_ = book.bounds(v,lo,hi,'fixed')
    eq(low[feasible]+f[feasible],np.maximum(0.,fmin[feasible]))
    eq(high[feasible]+f[feasible],fmax[feasible])
    original = rhs(panel[:,23],f*scale,x*scale,params)
    zd = rhs(p0,np.where(fmin>0.,fmin,1.)*scale,(x+w)*scale,params)-original
    zd = np.where(fmin>0.,zd,-np.inf)
    zu = rhs(p1,np.maximum(fmax,EPS)*scale,(x+w-maxpaid)*scale,params)-original
    base = Z.reshape(-1,8)
    left = base.min(1).repeat(8)-Z
    right = base.max(1).repeat(8)-Z
    require((zd[ledger]<=zu[ledger]+EPS).all(),'Index range')
    free = ledger&(zd<=right+EPS)&(zu>=left-EPS)
    keep = ledger&(zd<=EPS)&(zu>=-EPS)
    strong_rows = [strong(v[i],lo,hi,p0[i],p1[i],scale[i],pi[i],params) for i in range(n)]
    ces = np.array([r is not None for r in strong_rows])
    flags = np.column_stack((entry,ledger,free,keep,ces))
    require((np.diff(flags.astype(int),axis=1)<=0).all(),'Nested necessary conditions')
    def movement(L,H):
        if not ledger.any():
            return None
        d = np.maximum(0.,np.maximum(zd-H,L-zu))
        k = int(np.argmin(np.where(ledger,d,np.inf)))
        return dict(minimum=float(d[k]),address=k,
                    sign='flat' if d[k]<=EPS else 'up' if (zd[ledger]>H[ledger]).all()
                    else 'down' if (zu[ledger]<L[ledger]).all() else 'split')
    return dict(counts=flags.sum(0).tolist(),n=n,passed=flags.any(0).tolist(),
                index=movement(np.zeros(n),np.zeros(n)),span=movement(left,right),
                strong=strong_rows,flags=flags.astype(int).tolist())

def aggregate(rows):
    flags = np.array([x['passed'] for x in rows])
    result = dict(months=flags.sum(0).tolist(),early=flags[:8].sum(0).tolist(),
                  late=flags[8:].sum(0).tolist(),paths=np.array([x['counts'] for x in rows]).sum(0).tolist())
    for key in ('span','index'):
        terms = [x[key] for x in rows if x[key] is not None]
        result[key] = dict(peak=max((x['minimum'] for x in terms),default=None),
                           directions={k:sum(v['sign']==k for v in terms) for k in ('flat','up','down','split')})
    result['march'] = [dict(steps=rows[DAYS.index(d)]['passed'],
                            index=None if rows[DAYS.index(d)]['index'] is None else
                            rows[DAYS.index(d)]['index']['minimum']) for d in ('2025-03','2026-03')]
    return result


def edition(lab,ed):
    old,actual,_ = curve.prior.original(lab,ed)
    bank,obs = book.books(lab,ed)
    params,panels = joins(lab,ed,old,bank)
    cases,results = {},{}
    for label in KINDS:
        cases[label],results[label] = {},{}
        for mark in PRICES:
            table = {}
            for d in DAYS:
                levels,Z = panels[d]
                row = old['first'+d]
                p = prices(row,actual[d]['close' if mark=='spot' else mark],mark)
                lo,hi = book.limits(obs[d],label)
                table[d] = inspect(bank[d][d],lo,hi,p,Z,row,levels,params)
                if mark!='spot':
                    require((np.asarray(table[d]['flags'])<=cases[label]['spot'][d]['flags']).all(),
                            'Additional quote conditions only restrict')
            require(sum(r['n'] for r in table.values())==1856,'Original support')
            cases[label][mark] = table
            results[label][mark] = aggregate(list(table.values()))
    return results,cases


def verify(out):
    require(out['id']==982 and out['code']==signature() and len(out['private'])==64 and
            SEAL({k:v for k,v in out.items() if k!='sha'})==out['sha'],'Signed comparison')
    for k in KINDS:
        for m in PRICES:
            z = out['results'][k][m]
            for section,n in zip(('months','paths','early','late'),(22,1856,8,14),strict=True):
                arr = z[section]
                require(n>=arr[0] and arr==sorted(arr,reverse=True) and arr[-1]>=0 and
                        len(arr)==len(STEPS),'Nested screens')
            expected = 22 if m=='spot' else read(curve.PUBLIC)['results']['D'][m]['full']['enlarged']
            require(z['months'][0]==expected and
                    (np.array(z['months'])==np.array(z['early'])+z['late']).all(),'Same price exclusions')
            for key,idx in (('span',2),('index',3)):
                q = z[key]['directions']
                require(sum(q.values())==z['months'][1] and q['flat']==z['months'][idx],
                        'Only price-compatible cases receive an index comparison')
    return {m:r['months'] for m,r in out['results']['display'].items()}


def compute(lab,publish):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private volume and buyer data')
    code = signature()
    views = [edition(lab,ed) for ed in 'AB']
    require(views[0]==views[1] and code==signature(),'Same signed physical and price restrictions')
    for ed,(_,private) in zip('AB',views,strict=True):
        f = lab/'结构续验_20261230/库存端点'/f'buyer_link{ed}.json'
        if publish and not f.exists():
            write_json(f,private)
        require(read(f)==private,'All branch results')
    status = dict(id=982,code=code,results=views[0][0],private=SEAL(views[0][1]))
    return dict(status,sha=SEAL(status))


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda v:Path(v).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Original inputs required')
    result = compute(args.lab,args.publish) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    require(read(PUBLIC)==result,'Exact receipt')
